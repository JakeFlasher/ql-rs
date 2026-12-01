//! TR-BDF2 time-stepping, forward Fokker–Planck operators, risk-neutral density
//! calculators (`BsmRnd`, `CevRnd`, `SquareRootCirRnd`, `HestonRnd`,
//! `LocalVolFokkerPlanck1dRnd`), and 2D Heston-SLV FDM leverage calibration and pricing.

use crate::{AdiScheme, PdeError, SinhGrid1D};
use ql_ad::Real;
use ql_math::{brent_solve, inv_norm_cdf_f64, norm_cdf, norm_pdf};
use ql_models::{Complex, HestonParams};

/// Optimal Bank–Coughran–Fichtner–Grosse–Rose–Smith (1985) TR-BDF2 splitting parameter
/// $\alpha = 2 - \sqrt{2}$, which minimizes local truncation error and equates the
/// diagonal implicit shift $\frac{\alpha}{2} = \frac{1-\alpha}{2-\alpha}$ of both stages.
pub const TRBDF2_DEFAULT_ALPHA: f64 = 2.0 - std::f64::consts::SQRT_2;

// -----------------------------------------------------------------------------
// Special functions: lgamma, regularized incomplete gamma, non-central chi^2,
// and adaptive Gauss-Lobatto quadrature.
// -----------------------------------------------------------------------------

pub(crate) fn lgamma_f64(z: f64) -> f64 {
    const G: f64 = 607.0 / 128.0;
    const C: [f64; 15] = [
        0.999_999_999_999_997_1,
        57.156_235_665_862_92,
        -59.597_960_355_475_49,
        14.136_097_974_741_746,
        -0.491_913_816_097_620_2,
        3.399_464_998_481_189e-5,
        4.652_362_892_704_858e-5,
        -9.837_447_530_487_956e-5,
        1.580_887_032_249_125e-4,
        -2.102_644_417_241_048_8e-4,
        2.174_396_181_152_126_5e-4,
        -1.643_181_065_367_639e-4,
        8.441_822_398_385_275e-5,
        -2.619_083_840_158_140_8e-5,
        3.689_918_265_953_162_5e-6,
    ];
    if z < 0.5 {
        let s = (std::f64::consts::PI * z).sin();
        if s <= 0.0 {
            return f64::INFINITY;
        }
        return std::f64::consts::PI.ln() - s.ln() - lgamma_f64(1.0 - z);
    }
    let zm1 = z - 1.0;
    let mut sum = C[0];
    for (i, &c) in C.iter().enumerate().skip(1) {
        sum += c / (zm1 + i as f64);
    }
    let t = zm1 + G + 0.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (zm1 + 0.5) * t.ln() - t + sum.ln()
}

pub(crate) fn gamma_p_and_q(a: f64, x: f64) -> (f64, f64) {
    if !(a.is_finite() && x.is_finite() && a > 0.0 && x >= 0.0) {
        return (f64::NAN, f64::NAN);
    }
    if x == 0.0 {
        return (0.0, 1.0);
    }
    if a > 1e7 {
        // Temme / Wilson-Hilferty uniform normal asymptotic for extreme shape.
        let z = ((x / a).cbrt() - (1.0 - 1.0 / (9.0 * a))) * (3.0 * a.sqrt());
        let p = norm_cdf(z);
        return (p, norm_cdf(-z));
    }
    let log_pref = a * x.ln() - x - lgamma_f64(a);
    if log_pref < -745.0 {
        return if x < a { (0.0, 1.0) } else { (1.0, 0.0) };
    }
    if x < a + 1.0 {
        let mut ap = a;
        let mut term = 1.0 / a;
        let mut sum = term;
        for _ in 0..10_000 {
            ap += 1.0;
            term *= x / ap;
            sum += term;
            if term.abs() <= sum.abs() * 1e-16 {
                break;
            }
        }
        let p = (sum * log_pref.exp()).clamp(0.0, 1.0);
        (p, 1.0 - p)
    } else {
        let tiny = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / tiny;
        let mut d = 1.0 / b.max(tiny);
        let mut h = d;
        for i in 1..=10_000 {
            let fi = i as f64;
            let an = -fi * (fi - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < tiny {
                d = tiny;
            }
            c = b + an / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() <= 1e-16 {
                break;
            }
        }
        let q = (h * log_pref.exp()).clamp(0.0, 1.0);
        (1.0 - q, q)
    }
}

#[inline]
pub(crate) fn gamma_p(a: f64, x: f64) -> f64 {
    gamma_p_and_q(a, x).0
}

pub(crate) fn gamma_p_inv(a: f64, q: f64) -> f64 {
    if q <= 0.0 {
        return 0.0;
    }
    if q >= 1.0 {
        return f64::INFINITY;
    }
    let mut x = if a > 0.25 {
        let z = inv_norm_cdf_f64(q);
        let w = 1.0 - 1.0 / (9.0 * a) + z / (3.0 * a.sqrt());
        if w > 0.05 {
            a * w * w * w
        } else {
            ((q.ln() + lgamma_f64(a + 1.0)) / a).exp().max(1e-300)
        }
    } else {
        ((q.ln() + lgamma_f64(a + 1.0)) / a).exp().max(1e-300)
    };
    let mut lo = 0.0_f64;
    let mut hi = (a + 10.0 * (a.max(1.0)).sqrt()).max(x * 2.0 + 1.0);
    while gamma_p(a, hi) < q && hi < 1e300 {
        lo = hi;
        hi *= 2.0;
    }
    x = x.clamp(lo.max(1e-300), hi);
    let lg = lgamma_f64(a);
    for _ in 0..64 {
        let (p, q_comp) = gamma_p_and_q(a, x);
        let err = if q <= 0.5 { p - q } else { (1.0 - q) - q_comp };
        if err.abs() <= 1e-15 * q.min(1.0 - q).max(1e-300) {
            break;
        }
        if err < 0.0 {
            lo = lo.max(x);
        } else {
            hi = hi.min(x);
        }
        let log_pdf = (a - 1.0) * x.ln() - x - lg;
        let pdf = log_pdf.exp();
        if pdf > 0.0 && pdf.is_finite() {
            let ratio = err / pdf;
            let dlog_pdf = (a - 1.0) / x - 1.0;
            let denom = (1.0 - 0.5 * ratio * dlog_pdf).clamp(0.2, 5.0);
            let cand = x - ratio / denom;
            if cand > lo && cand < hi {
                x = cand;
            } else {
                x = 0.5 * (lo + hi);
            }
        } else {
            x = 0.5 * (lo + hi);
        }
        if (hi - lo) <= 4.0 * f64::EPSILON * (1.0 + x) {
            break;
        }
    }
    x
}

pub(crate) fn nc_chi2_pdf(df: f64, ncp: f64, x: f64) -> f64 {
    if !(df.is_finite() && ncp.is_finite() && x.is_finite() && df > 0.0 && ncp >= 0.0) {
        return f64::NAN;
    }
    if x <= 0.0 {
        return if x == 0.0 && df == 2.0 {
            0.5 * (-0.5 * ncp).exp()
        } else {
            0.0
        };
    }
    if ncp == 0.0 {
        let a = 0.5 * df;
        let z = 0.5 * x;
        return 0.5 * ((a - 1.0) * z.ln() - z - lgamma_f64(a)).exp();
    }
    let half_df = 0.5 * df;
    let half_l = 0.5 * ncp;
    let half_x = 0.5 * x;
    let prod = ncp * x;
    if prod > 1e14 {
        // Bessel I_{nu/2-1}(sqrt(lambda x)) asymptotic: exact Gaussian-Bessel saddle.
        let s = prod.sqrt();
        let nu = half_df - 1.0;
        let log_bessel =
            s - 0.5 * (2.0 * std::f64::consts::PI * s).ln() - (4.0 * nu * nu - 1.0) / (8.0 * s);
        let log_res =
            -std::f64::consts::LN_2 - (half_x + half_l) + 0.5 * nu * (x / ncp).ln() + log_bessel;
        return if log_res < -745.0 { 0.0 } else { log_res.exp() };
    }
    // Exact joint mode j* of w_j * g_j where ratio t_{j+1}/t_j = (ncp*x) / (4*(j+1)*(df/2 + j)).
    let disc = ((half_df - 1.0) * (half_df - 1.0) + prod).sqrt();
    let j_star = ((-half_df - 1.0 + disc) * 0.5).floor().max(0.0) as usize;
    let jf = j_star as f64;
    let log_t_star = -half_l + jf * half_l.ln() - lgamma_f64(jf + 1.0) - std::f64::consts::LN_2
        + (half_df + jf - 1.0) * half_x.ln()
        - half_x
        - lgamma_f64(half_df + jf);
    if log_t_star < -745.0 {
        return 0.0;
    }
    let t_star = log_t_star.exp();
    let mut sum = t_star;
    let mut term = t_star;
    for j in (j_star..).take(200_000) {
        let jf = j as f64;
        term *= prod / (4.0 * (jf + 1.0) * (half_df + jf));
        sum += term;
        if term <= sum * 1e-16 {
            break;
        }
    }
    let mut term = t_star;
    let mut j = j_star;
    while j > 0 {
        let jf = (j - 1) as f64;
        term *= (4.0 * (jf + 1.0) * (half_df + jf)) / prod;
        sum += term;
        j -= 1;
        if term <= sum * 1e-16 {
            break;
        }
    }
    sum
}

pub(crate) fn nc_chi2_cdf(df: f64, ncp: f64, x: f64) -> f64 {
    if !(df.is_finite() && ncp.is_finite() && x.is_finite() && df > 0.0 && ncp >= 0.0) {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if ncp == 0.0 {
        return gamma_p(0.5 * df, 0.5 * x);
    }
    if ncp > 2e6 || df + ncp > 1e7 {
        // Sankaran (1963) 3-cumulant normal transformation (exact to <1e-11 for large ncp).
        let k1 = df + ncp;
        let k2 = 2.0 * (df + 2.0 * ncp);
        let k3 = 8.0 * (df + 3.0 * ncp);
        let h = 1.0 - (2.0 * k1 * k3) / (3.0 * k2 * k2);
        let p = k2 / (2.0 * k1 * k1);
        let m = (h - 1.0) * (1.0 - 3.0 * h);
        let ratio = (x / k1).powf(h);
        let num = ratio - (1.0 + h * p * (h - 1.0 - 0.5 * (2.0 - h) * m * p));
        let den = h * (2.0 * p).sqrt() * (1.0 + 0.5 * m * p);
        return norm_cdf(num / den);
    }
    // Benton & Krishnamoorthy (2003) bidirectional summation from the Poisson mode k = floor(ncp/2).
    let half_l = 0.5 * ncp;
    let half_x = 0.5 * x;
    let half_df = 0.5 * df;
    let k = half_l.floor() as usize;
    let kf = k as f64;
    let w_k = (-half_l + kf * half_l.ln() - lgamma_f64(kf + 1.0)).exp();
    let a_k = half_df + kf;
    let p_k = gamma_p(a_k, half_x);
    // g_term(a) = half_x^a * exp(-half_x) / Gamma(a + 1), so P(a + 1, z) = P(a, z) - g_term(a).
    let log_g_k = a_k * half_x.ln() - half_x - lgamma_f64(a_k + 1.0);
    let mut g_fwd = if log_g_k < -745.0 { 0.0 } else { log_g_k.exp() };

    let mut sum = w_k * p_k;
    let mut w_fwd = w_k;
    let mut p_fwd = p_k;
    let mut w_sum = w_k;
    for i in 1..=200_000 {
        let j = k + i;
        let jf = j as f64;
        w_fwd *= half_l / jf;
        p_fwd = (p_fwd - g_fwd).max(0.0);
        let a_prev = half_df + (j - 1) as f64;
        if g_fwd > 0.0 {
            g_fwd *= half_x / (a_prev + 1.0);
        } else {
            let lg = (a_prev + 1.0) * half_x.ln() - half_x - lgamma_f64(a_prev + 2.0);
            if lg > -745.0 {
                g_fwd = lg.exp();
            }
        }
        sum += w_fwd * p_fwd;
        w_sum += w_fwd;
        if w_fwd * (1.0 - w_sum).max(w_fwd) < 1e-16 && j as f64 > half_l + 8.0 * half_l.sqrt() {
            break;
        }
        if w_fwd < 1e-17 && p_fwd <= 1.0 {
            break;
        }
    }

    let mut w_bwd = w_k;
    let mut p_bwd = p_k;
    let log_g_bwd0 = (a_k - 1.0) * half_x.ln() - half_x - lgamma_f64(a_k);
    let mut g_bwd = if log_g_bwd0 < -745.0 {
        0.0
    } else {
        log_g_bwd0.exp()
    };
    for j in (0..k).rev() {
        let jf = j as f64;
        w_bwd *= (jf + 1.0) / half_l;
        p_bwd = (p_bwd + g_bwd).min(1.0);
        sum += w_bwd * p_bwd;
        w_sum += w_bwd;
        if j > 0 {
            let a_curr = half_df + jf;
            if g_bwd > 0.0 {
                g_bwd *= a_curr / half_x;
            } else {
                let lg = (a_curr - 1.0) * half_x.ln() - half_x - lgamma_f64(a_curr);
                if lg > -745.0 {
                    g_bwd = lg.exp();
                }
            }
        }
        if w_bwd < 1e-17 {
            break;
        }
    }
    let _ = w_sum;
    sum.clamp(0.0, 1.0)
}

pub(crate) fn nc_chi2_quantile(df: f64, ncp: f64, q: f64) -> f64 {
    if q <= 0.0 {
        return 0.0;
    }
    if q >= 1.0 {
        return f64::INFINITY;
    }
    if ncp == 0.0 {
        return 2.0 * gamma_p_inv(0.5 * df, q);
    }
    let k1 = df + ncp;
    let k2 = 2.0 * (df + 2.0 * ncp);
    let k3 = 8.0 * (df + 3.0 * ncp);
    let h = 1.0 - (2.0 * k1 * k3) / (3.0 * k2 * k2);
    let p = k2 / (2.0 * k1 * k1);
    let m = (h - 1.0) * (1.0 - 3.0 * h);
    let z = inv_norm_cdf_f64(q);
    let base = 1.0
        + h * p * (h - 1.0 - 0.5 * (2.0 - h) * m * p)
        + z * h * (2.0 * p).sqrt() * (1.0 + 0.5 * m * p);
    let mut x = if base > 0.05 && h.abs() > 1e-4 {
        k1 * base.powf(1.0 / h)
    } else {
        (k1 + z * k2.sqrt()).max(1e-8)
    };
    let sd = k2.sqrt();
    let mut lo = (x * 0.25).min((k1 - 8.0 * sd).max(0.0));
    let mut hi = (x * 2.0 + 1.0).max(k1 + 8.0 * sd);
    while lo > 0.0 && nc_chi2_cdf(df, ncp, lo) > q {
        hi = lo;
        lo *= 0.25;
        if lo < 1e-300 {
            lo = 0.0;
            break;
        }
    }
    while nc_chi2_cdf(df, ncp, hi) < q && hi < 1e300 {
        lo = hi;
        hi *= 2.0;
    }
    x = x.clamp(lo, hi);
    for _ in 0..64 {
        let c = nc_chi2_cdf(df, ncp, x);
        let err = c - q;
        if err.abs() <= 1e-13 * q.min(1.0 - q).max(1e-15) {
            break;
        }
        if err < 0.0 {
            lo = lo.max(x);
        } else {
            hi = hi.min(x);
        }
        let pdf = nc_chi2_pdf(df, ncp, x);
        if pdf > 0.0 && pdf.is_finite() {
            let cand = x - err / pdf;
            if cand > lo && cand < hi {
                x = cand;
            } else {
                x = 0.5 * (lo + hi);
            }
        } else {
            x = 0.5 * (lo + hi);
        }
        if (hi - lo) <= 4.0 * f64::EPSILON * (1.0 + x) {
            break;
        }
    }
    x
}

/// Adaptive 4-point Gauss–Lobatto with 7-point Kronrod-Lobatto error estimator
/// (Gander & Gautschi 2000, matching QuantLib `GaussLobattoIntegral`).
pub(crate) fn adaptive_gauss_lobatto<F: Fn(f64) -> f64>(
    f: &F,
    a: f64,
    b: f64,
    abs_tol: f64,
    max_evals: usize,
) -> f64 {
    const ALPHA: f64 = 0.816_496_580_927_726; // sqrt(2/3)
    const BETA: f64 = 0.447_213_595_499_957_9; // 1/sqrt(5)

    #[allow(clippy::too_many_arguments)]
    fn step<F: Fn(f64) -> f64>(
        f: &F,
        a: f64,
        b: f64,
        fa: f64,
        fb: f64,
        tol: f64,
        evals: &mut usize,
        max_evals: usize,
        depth: usize,
    ) -> f64 {
        let h = 0.5 * (b - a);
        let m = 0.5 * (a + b);
        let y_ma = f(m - ALPHA * h);
        let y_mb = f(m - BETA * h);
        let y_m = f(m);
        let y_pb = f(m + BETA * h);
        let y_pa = f(m + ALPHA * h);
        *evals += 5;

        let i2 = (h / 6.0) * (fa + fb + 5.0 * (y_mb + y_pb));
        let i1 = (h / 1470.0)
            * (77.0 * (fa + fb) + 432.0 * (y_ma + y_pa) + 625.0 * (y_mb + y_pb) + 672.0 * y_m);

        if (i1 - i2).abs() <= tol || *evals >= max_evals || depth >= 32 || m - h == m {
            return i1;
        }

        let sub_tol = (tol / 6.0).max(f64::EPSILON * i1.abs());
        step(
            f,
            a,
            m - ALPHA * h,
            fa,
            y_ma,
            sub_tol,
            evals,
            max_evals,
            depth + 1,
        ) + step(
            f,
            m - ALPHA * h,
            m - BETA * h,
            y_ma,
            y_mb,
            sub_tol,
            evals,
            max_evals,
            depth + 1,
        ) + step(
            f,
            m - BETA * h,
            m,
            y_mb,
            y_m,
            sub_tol,
            evals,
            max_evals,
            depth + 1,
        ) + step(
            f,
            m,
            m + BETA * h,
            y_m,
            y_pb,
            sub_tol,
            evals,
            max_evals,
            depth + 1,
        ) + step(
            f,
            m + BETA * h,
            m + ALPHA * h,
            y_pb,
            y_pa,
            sub_tol,
            evals,
            max_evals,
            depth + 1,
        ) + step(
            f,
            m + ALPHA * h,
            b,
            y_pa,
            fb,
            sub_tol,
            evals,
            max_evals,
            depth + 1,
        )
    }

    if b == a {
        return 0.0;
    }
    let fa = f(a);
    let fb = f(b);
    let mut evals = 2usize;
    step(
        f,
        a,
        b,
        fa,
        fb,
        abs_tol.max(1e-15),
        &mut evals,
        max_evals.max(32),
        0,
    )
}

// -----------------------------------------------------------------------------
// 1. TR-BDF2 Scheme (1D Tridiagonal & 2D ADI Operators)
// -----------------------------------------------------------------------------

/// Row-aligned 1D tridiagonal spatial operator $(L u)_i = l_i u_{i-1} + d_i u_i + u_i u_{i+1} + b_i$,
/// where $b_i$ carries any inhomogeneous boundary/source forcing.
#[derive(Clone, Debug, PartialEq)]
pub struct TridiagOp1D<T: Real = f64> {
    pub lower: Vec<T>,
    pub diag: Vec<T>,
    pub upper: Vec<T>,
    pub forcing: Vec<T>,
}

impl<T: Real> TridiagOp1D<T> {
    pub fn new(n: usize) -> Self {
        Self {
            lower: vec![T::zero(); n],
            diag: vec![T::zero(); n],
            upper: vec![T::zero(); n],
            forcing: vec![T::zero(); n],
        }
    }

    pub fn len(&self) -> usize {
        self.diag.len()
    }

    pub fn is_empty(&self) -> bool {
        self.diag.is_empty()
    }

    pub fn apply_into(&self, u: &[T], out: &mut [T]) {
        let n = self.len();
        if n == 0 {
            return;
        }
        if n == 1 {
            out[0] = self.diag[0] * u[0] + self.forcing[0];
            return;
        }
        out[0] = self.diag[0] * u[0] + self.upper[0] * u[1] + self.forcing[0];
        for i in 1..n - 1 {
            out[i] = self.lower[i] * u[i - 1]
                + self.diag[i] * u[i]
                + self.upper[i] * u[i + 1]
                + self.forcing[i];
        }
        out[n - 1] =
            self.lower[n - 1] * u[n - 2] + self.diag[n - 1] * u[n - 1] + self.forcing[n - 1];
    }

    /// Solve $(I - s L_{\text{hom}}) x = \text{rhs} + s \cdot \text{forcing}$ via Thomas algorithm.
    pub fn solve_implicit(
        &self,
        rhs: &[T],
        s: T,
        include_forcing: bool,
        out: &mut [T],
        c_scratch: &mut [T],
    ) {
        let n = self.len();
        if n == 0 {
            return;
        }
        let f0 = if include_forcing {
            rhs[0] + s * self.forcing[0]
        } else {
            rhs[0]
        };
        let d0 = T::one() - s * self.diag[0];
        c_scratch[0] = if n > 1 {
            (-s * self.upper[0]) / d0
        } else {
            T::zero()
        };
        out[0] = f0 / d0;
        for i in 1..n {
            let a_i = -s * self.lower[i];
            let b_i = T::one() - s * self.diag[i];
            let c_i = if i + 1 < n {
                -s * self.upper[i]
            } else {
                T::zero()
            };
            let r_i = if include_forcing {
                rhs[i] + s * self.forcing[i]
            } else {
                rhs[i]
            };
            let den = b_i - a_i * c_scratch[i - 1];
            c_scratch[i] = c_i / den;
            out[i] = (r_i - a_i * out[i - 1]) / den;
        }
        for i in (0..n.saturating_sub(1)).rev() {
            out[i] -= c_scratch[i] * out[i + 1];
        }
    }
}

/// Callback trait for 2D ADI operators $L = A_0 + A_1 + A_2$ used by [`TrBdf2Stepper`].
pub trait AdiOperator2D {
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Evaluate $A_0 u, A_1 u, A_2 u$ at time $t$.
    fn apply_parts(&self, t: f64, u: &[f64], a0: &mut [f64], a1: &mut [f64], a2: &mut [f64]);
    /// Solve $(I - s A_{\text{dir}}(t)) \text{out} = \text{rhs}$ for `dir` $\in \{1, 2\}$.
    fn solve_direction(&self, dir: usize, t: f64, s: f64, rhs: &[f64], out: &mut [f64]);
    /// Optional post-solve boundary enforcement (no-op by default).
    fn enforce_boundaries(&self, _t: f64, _u: &mut [f64]) {}
}

/// Bank et al. (1985) / QuantLib `TrBDF2Scheme` L-stable 2nd-order Trapezoidal + BDF2 stepper.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrBdf2Stepper {
    /// Intermediate trapezoidal sub-step fraction $\alpha \in (0, 1)$, default $2 - \sqrt{2}$.
    pub alpha: f64,
    /// Relative residual tolerance for 2D ADI-preconditioned BiCGSTAB in the BDF2 stage.
    pub rel_tol: f64,
    /// Maximum BiCGSTAB iterations in 2D when $A_0 \ne 0$.
    pub max_iter: usize,
}

impl Default for TrBdf2Stepper {
    fn default() -> Self {
        Self {
            alpha: TRBDF2_DEFAULT_ALPHA,
            rel_tol: 1e-10,
            max_iter: 64,
        }
    }
}

impl TrBdf2Stepper {
    pub fn new(alpha: f64) -> Result<Self, PdeError> {
        if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
            return Err(PdeError::InvalidParameters(
                "TR-BDF2 alpha must lie in (0, 1)",
            ));
        }
        Ok(Self {
            alpha,
            ..Self::default()
        })
    }

    /// Advance $\frac{du}{d\tau} = L(\tau) u$ from $\tau_0$ to $\tau_0 + \Delta t$ for a 1D
    /// tridiagonal operator (supports both autonomous and time-dependent operators in `T: Real`).
    pub fn step_1d_with<T: Real, F>(
        &self,
        u: &mut [T],
        t0: f64,
        dt: T,
        mut build_op: F,
    ) -> Result<(), PdeError>
    where
        F: FnMut(f64, &mut TridiagOp1D<T>),
    {
        if !self.alpha.is_finite()
            || self.alpha <= 0.0
            || self.alpha >= 1.0
            || !dt.val().is_finite()
        {
            return Err(PdeError::InvalidParameters(
                "invalid TR-BDF2 step parameters",
            ));
        }
        let n = u.len();
        if n == 0 {
            return Ok(());
        }
        let alpha_t = T::from_f64(self.alpha);
        let half_alpha_dt = dt * T::from_f64(0.5 * self.alpha);
        let beta_dt = dt * T::from_f64((1.0 - self.alpha) / (2.0 - self.alpha));
        let t_star = t0 + self.alpha * dt.val();
        let t_next = t0 + dt.val();

        let mut op = TridiagOp1D::new(n);
        let mut lu0 = vec![T::zero(); n];
        let mut rhs_tr = vec![T::zero(); n];
        let mut u_star = vec![T::zero(); n];
        let mut c_scratch = vec![T::zero(); n];

        // Stage 1: Trapezoidal step over [t0, t0 + alpha * dt].
        build_op(t0, &mut op);
        op.apply_into(u, &mut lu0);
        for i in 0..n {
            rhs_tr[i] = u[i] + half_alpha_dt * lu0[i];
        }
        build_op(t_star, &mut op);
        op.solve_implicit(&rhs_tr, half_alpha_dt, true, &mut u_star, &mut c_scratch);

        // Stage 2: BDF2 step from (u^n, u^*) to u^{n+1}.
        let c_star = T::from_f64(1.0 / (self.alpha * (2.0 - self.alpha)));
        let c_old = T::from_f64(
            ((1.0 - self.alpha) * (1.0 - self.alpha)) / (self.alpha * (2.0 - self.alpha)),
        );
        let _ = alpha_t;
        for i in 0..n {
            rhs_tr[i] = c_star * u_star[i] - c_old * u[i];
        }
        build_op(t_next, &mut op);
        op.solve_implicit(&rhs_tr, beta_dt, true, u, &mut c_scratch);
        Ok(())
    }

    /// Convenience 1D autonomous TR-BDF2 step $\frac{du}{d\tau} = L u$.
    pub fn step_1d<T: Real>(
        &self,
        u: &mut [T],
        dt: T,
        op: &TridiagOp1D<T>,
    ) -> Result<(), PdeError> {
        if !self.alpha.is_finite()
            || self.alpha <= 0.0
            || self.alpha >= 1.0
            || !dt.val().is_finite()
        {
            return Err(PdeError::InvalidParameters(
                "invalid TR-BDF2 step parameters",
            ));
        }
        let n = u.len();
        if n != op.len() {
            return Err(PdeError::InvalidGrid);
        }
        if n == 0 {
            return Ok(());
        }
        let half_alpha_dt = dt * T::from_f64(0.5 * self.alpha);
        let beta_dt = dt * T::from_f64((1.0 - self.alpha) / (2.0 - self.alpha));
        let mut lu0 = vec![T::zero(); n];
        let mut rhs = vec![T::zero(); n];
        let mut u_star = vec![T::zero(); n];
        let mut c_scratch = vec![T::zero(); n];

        op.apply_into(u, &mut lu0);
        for i in 0..n {
            rhs[i] = u[i] + half_alpha_dt * lu0[i];
        }
        op.solve_implicit(&rhs, half_alpha_dt, true, &mut u_star, &mut c_scratch);

        let c_star = T::from_f64(1.0 / (self.alpha * (2.0 - self.alpha)));
        let c_old = T::from_f64(
            ((1.0 - self.alpha) * (1.0 - self.alpha)) / (self.alpha * (2.0 - self.alpha)),
        );
        for i in 0..n {
            rhs[i] = c_star * u_star[i] - c_old * u[i];
        }
        op.solve_implicit(&rhs, beta_dt, true, u, &mut c_scratch);
        Ok(())
    }

    /// Advance a 2D ADI operator $\frac{du}{d\tau} = (A_0 + A_1 + A_2) u$ from $t_0$ to $t_0 + \Delta t$
    /// using a Craig–Sneyd trapezoidal predictor over $\alpha \Delta t$ followed by ADI-preconditioned
    /// BiCGSTAB on the BDF2 stage $(I - \beta L) u^{n+1} = f$ (matching QuantLib `TrBDF2Scheme`).
    /// Returns the number of BiCGSTAB iterations performed.
    pub fn step_2d_adi<O: AdiOperator2D>(
        &self,
        op: &O,
        u: &mut [f64],
        t0: f64,
        dt: f64,
    ) -> Result<usize, PdeError> {
        if !self.alpha.is_finite()
            || self.alpha <= 0.0
            || self.alpha >= 1.0
            || !dt.is_finite()
            || !self.rel_tol.is_finite()
            || self.rel_tol <= 0.0
        {
            return Err(PdeError::InvalidParameters("invalid 2D TR-BDF2 parameters"));
        }
        let n = op.len();
        if u.len() != n {
            return Err(PdeError::InvalidGrid);
        }
        if n == 0 {
            return Ok(0);
        }

        let h_tr = self.alpha * dt;
        let t_star = t0 + h_tr;
        let t_next = t0 + dt;
        let beta = (1.0 - self.alpha) / (2.0 - self.alpha) * dt;

        // Stage 1: 2nd-order Craig-Sneyd trapezoidal step over h_tr = alpha * dt.
        let mut a0 = vec![0.0; n];
        let mut a1 = vec![0.0; n];
        let mut a2 = vec![0.0; n];
        let mut y0 = vec![0.0; n];
        let mut tmp = vec![0.0; n];
        let mut y1 = vec![0.0; n];
        let mut y2 = vec![0.0; n];
        let mut a0_y2 = vec![0.0; n];
        let mut a1_y2 = vec![0.0; n];
        let mut a2_y2 = vec![0.0; n];

        op.apply_parts(t0, u, &mut a0, &mut a1, &mut a2);
        for k in 0..n {
            y0[k] = u[k] + h_tr * (a0[k] + a1[k] + a2[k]);
            tmp[k] = y0[k] - 0.5 * h_tr * a1[k];
        }
        op.solve_direction(1, t_star, 0.5 * h_tr, &tmp, &mut y1);
        for k in 0..n {
            tmp[k] = y1[k] - 0.5 * h_tr * a2[k];
        }
        op.solve_direction(2, t_star, 0.5 * h_tr, &tmp, &mut y2);
        op.enforce_boundaries(t_star, &mut y2);

        op.apply_parts(t_star, &y2, &mut a0_y2, &mut a1_y2, &mut a2_y2);
        let mut u_star = vec![0.0; n];
        for k in 0..n {
            let dl = (a0_y2[k] - a0[k]) + (a1_y2[k] - a1[k]) + (a2_y2[k] - a2[k]);
            tmp[k] = y0[k] + 0.5 * h_tr * dl - 0.5 * h_tr * a1_y2[k];
        }
        op.solve_direction(1, t_star, 0.5 * h_tr, &tmp, &mut y1);
        for k in 0..n {
            tmp[k] = y1[k] - 0.5 * h_tr * a2_y2[k];
        }
        op.solve_direction(2, t_star, 0.5 * h_tr, &tmp, &mut u_star);
        op.enforce_boundaries(t_star, &mut u_star);

        // Stage 2: BDF2 right-hand side f = (u^* - (1-alpha)^2 u^n) / (alpha*(2-alpha)).
        let c_star = 1.0 / (self.alpha * (2.0 - self.alpha));
        let c_old = ((1.0 - self.alpha) * (1.0 - self.alpha)) / (self.alpha * (2.0 - self.alpha));
        let mut f_rhs = vec![0.0; n];
        for k in 0..n {
            f_rhs[k] = c_star * u_star[k] - c_old * u[k];
        }

        // Preconditioned BiCGSTAB solving A(x) = x - beta * L(t_next) x = f_rhs,
        // with ADI preconditioner M^{-1}(r) = (I - beta A_2)^{-1} (I - beta A_1)^{-1} r.
        let apply_a =
            |x: &[f64], out: &mut [f64], w0: &mut [f64], w1: &mut [f64], w2: &mut [f64]| {
                op.apply_parts(t_next, x, w0, w1, w2);
                for k in 0..n {
                    out[k] = x[k] - beta * (w0[k] + w1[k] + w2[k]);
                }
            };
        let precond = |r_in: &[f64], out: &mut [f64], mid: &mut [f64]| {
            op.solve_direction(1, t_next, beta, r_in, mid);
            op.solve_direction(2, t_next, beta, mid, out);
        };

        // Initial guess x = M^{-1} f_rhs (already O(dt^2) accurate!).
        let mut x = vec![0.0; n];
        precond(&f_rhs, &mut x, &mut tmp);
        let rhs_norm = dot(&f_rhs, &f_rhs).sqrt().max(1e-30);

        let mut ax = vec![0.0; n];
        apply_a(&x, &mut ax, &mut a0, &mut a1, &mut a2);
        let mut r = vec![0.0; n];
        for k in 0..n {
            r[k] = f_rhs[k] - ax[k];
        }
        let r_norm0 = dot(&r, &r).sqrt();
        if r_norm0 <= self.rel_tol * rhs_norm {
            u.copy_from_slice(&x);
            op.enforce_boundaries(t_next, u);
            return Ok(0);
        }

        let r_hat = r.clone();
        let mut p = vec![0.0; n];
        let mut v = vec![0.0; n];
        let mut p_hat = vec![0.0; n];
        let mut s_vec = vec![0.0; n];
        let mut s_hat = vec![0.0; n];
        let mut t_vec = vec![0.0; n];
        let mut rho_prev = 1.0_f64;
        let mut alpha_bcg = 1.0_f64;
        let mut omega_bcg = 1.0_f64;
        let mut iters = 0usize;

        for iter in 1..=self.max_iter.max(1) {
            iters = iter;
            let rho = dot(&r_hat, &r);
            if rho.abs() < 1e-60 {
                break;
            }
            if iter == 1 {
                p.copy_from_slice(&r);
            } else {
                let beta_bcg = (rho / rho_prev) * (alpha_bcg / omega_bcg);
                for k in 0..n {
                    p[k] = r[k] + beta_bcg * (p[k] - omega_bcg * v[k]);
                }
            }
            precond(&p, &mut p_hat, &mut tmp);
            apply_a(&p_hat, &mut v, &mut a0, &mut a1, &mut a2);
            let rhat_v = dot(&r_hat, &v);
            if rhat_v.abs() < 1e-60 {
                break;
            }
            alpha_bcg = rho / rhat_v;
            for k in 0..n {
                s_vec[k] = r[k] - alpha_bcg * v[k];
            }
            if dot(&s_vec, &s_vec).sqrt() <= self.rel_tol * rhs_norm {
                for k in 0..n {
                    x[k] += alpha_bcg * p_hat[k];
                }
                break;
            }
            precond(&s_vec, &mut s_hat, &mut tmp);
            apply_a(&s_hat, &mut t_vec, &mut a0, &mut a1, &mut a2);
            let tt = dot(&t_vec, &t_vec);
            if tt < 1e-60 {
                for k in 0..n {
                    x[k] += alpha_bcg * p_hat[k];
                }
                break;
            }
            omega_bcg = dot(&t_vec, &s_vec) / tt;
            for k in 0..n {
                x[k] += alpha_bcg * p_hat[k] + omega_bcg * s_hat[k];
                r[k] = s_vec[k] - omega_bcg * t_vec[k];
            }
            if dot(&r, &r).sqrt() <= self.rel_tol * rhs_norm || omega_bcg.abs() < 1e-60 {
                break;
            }
            rho_prev = rho;
        }

        u.copy_from_slice(&x);
        op.enforce_boundaries(t_next, u);
        Ok(iters)
    }
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

// -----------------------------------------------------------------------------
// Conservative Scharfetter-Gummel / Chang-Cooper 1D Fokker-Planck Operator
// -----------------------------------------------------------------------------

/// Evaluates $v \cdot B(z)$ where $B(z) = \frac{z}{e^z - 1}$ is the Bernoulli function
/// and $z = \frac{2 h \mu}{v}$, smoothly handling BOTH $z \to 0$ and $v \to 0^+$:
/// $\lim_{v \to 0^+} v B(2 h \mu / v) = 2 h \max(-\mu, 0)$.
#[inline]
fn v_bernoulli_peclet(v: f64, two_h_mu: f64) -> f64 {
    let v_pos = v.max(0.0);
    if v_pos <= 1e-18 * two_h_mu.abs().max(1.0) {
        return (-two_h_mu).max(0.0);
    }
    let z = two_h_mu / v_pos;
    if z.abs() < 1e-4 {
        v_pos * (1.0 - 0.5 * z + (z * z) / 12.0 - (z * z * z * z) / 720.0)
    } else if z > 40.0 {
        two_h_mu * (-z).exp()
    } else if z < -40.0 {
        -two_h_mu
    } else {
        two_h_mu / z.exp_m1()
    }
}

/// Dual finite-volume cell widths $\Delta x_i$ on $x_0 < x_1 < \dots < x_{n-1}$:
/// $\Delta x_0 = \frac{1}{2}(x_1 - x_0)$, $\Delta x_i = \frac{1}{2}(x_{i+1} - x_{i-1})$,
/// $\Delta x_{n-1} = \frac{1}{2}(x_{n-1} - x_{n-2})$.
/// Notice $\sum_i \Delta x_i = x_{n-1} - x_0$ and $\sum_i p_i \Delta x_i$ equals the exact
/// composite trapezoidal integral of $(x_i, p_i)$.
pub(crate) fn dual_cell_widths(nodes: &[f64]) -> Vec<f64> {
    let n = nodes.len();
    let mut dx = vec![0.0; n];
    if n < 2 {
        if n == 1 {
            dx[0] = 1.0;
        }
        return dx;
    }
    dx[0] = 0.5 * (nodes[1] - nodes[0]);
    for i in 1..n - 1 {
        dx[i] = 0.5 * (nodes[i + 1] - nodes[i - 1]);
    }
    dx[n - 1] = 0.5 * (nodes[n - 1] - nodes[n - 2]);
    dx
}

/// Build the conservative 1D Fokker–Planck operator
/// $\frac{\partial p}{\partial t} = -\frac{\partial}{\partial x}(\mu p) + \frac{1}{2}\frac{\partial^2}{\partial x^2}(v p)$
/// with zero-flux boundaries $J_{-1/2} = J_{n-1/2} = 0$:
/// - Exact column conservation $\sum_i \Delta x_i L_{ij} = 0$ to machine precision,
/// - Unconditional M-matrix positivity ($L_{i,i\pm 1} \ge 0$, $L_{i,i} \le 0$ for all $h, \mu, v \ge 0$),
/// - 2nd-order $O(\Delta x^2)$ accuracy on smooth stretched grids.
pub(crate) fn build_conservative_fp_1d(
    nodes: &[f64],
    dx: &[f64],
    drift: &[f64],
    variance: &[f64],
    op: &mut TridiagOp1D<f64>,
) {
    let n = nodes.len();
    op.lower.fill(0.0);
    op.diag.fill(0.0);
    op.upper.fill(0.0);
    op.forcing.fill(0.0);
    for i in 0..n - 1 {
        let h = nodes[i + 1] - nodes[i];
        let inv_2h = 0.5 / h;
        // Face flux J_{i+1/2} = f_left * p_i - f_right * p_{i+1}, with f_left >= 0, f_right >= 0.
        let f_left = inv_2h * v_bernoulli_peclet(variance[i], -2.0 * h * drift[i]);
        let f_right = inv_2h * v_bernoulli_peclet(variance[i + 1], 2.0 * h * drift[i + 1]);

        // Cell i receives -J_{i+1/2} / dx[i]; cell i+1 receives +J_{i+1/2} / dx[i+1].
        op.diag[i] -= f_left / dx[i];
        op.upper[i] += f_right / dx[i];
        op.lower[i + 1] += f_left / dx[i + 1];
        op.diag[i + 1] -= f_right / dx[i + 1];
    }
}

// -----------------------------------------------------------------------------
// 2. Unified RiskNeutralDensity Trait & Concrete Calculators
// -----------------------------------------------------------------------------

/// Unified risk-neutral terminal density interface matching QuantLib `RiskNeutralDensityCalculator`.
pub trait RiskNeutralDensity {
    /// Probability density $p(x, t)$ at state $x$ and horizon $t > 0$.
    fn pdf(&self, x: f64, t: f64) -> f64;
    /// Cumulative distribution $P(X_t \le x)$ at state $x$ and horizon $t > 0$.
    fn cdf(&self, x: f64, t: f64) -> f64;
    /// Quantile $x$ solving $P(X_t \le x) = p$ for $p \in (0, 1)$ and horizon $t > 0$.
    fn invcdf(&self, p: f64, t: f64) -> f64;
}

/// Black–Scholes–Merton log-spot risk-neutral density (`BSMRNDCalculator`, state $x = \ln S_t$).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BsmRnd {
    pub spot: f64,
    pub rate: f64,
    pub div: f64,
    pub sigma: f64,
}

impl BsmRnd {
    pub fn new(spot: f64, rate: f64, div: f64, sigma: f64) -> Result<Self, PdeError> {
        if ![spot, rate, div, sigma].iter().all(|v| v.is_finite()) || spot <= 0.0 || sigma <= 0.0 {
            return Err(PdeError::InvalidParameters(
                "BsmRnd requires spot > 0 and sigma > 0",
            ));
        }
        Ok(Self {
            spot,
            rate,
            div,
            sigma,
        })
    }

    #[inline]
    fn params(&self, t: f64) -> (f64, f64) {
        let sd = self.sigma * t.sqrt();
        let mean = self.spot.ln() + (self.rate - self.div - 0.5 * self.sigma * self.sigma) * t;
        (mean, sd)
    }
}

impl RiskNeutralDensity for BsmRnd {
    fn pdf(&self, x: f64, t: f64) -> f64 {
        if !(x.is_finite() && t.is_finite() && t > 0.0) {
            return f64::NAN;
        }
        let (mean, sd) = self.params(t);
        norm_pdf((x - mean) / sd) / sd
    }

    fn cdf(&self, x: f64, t: f64) -> f64 {
        if !(x.is_finite() && t.is_finite() && t > 0.0) {
            return f64::NAN;
        }
        let (mean, sd) = self.params(t);
        norm_cdf((x - mean) / sd)
    }

    fn invcdf(&self, p: f64, t: f64) -> f64 {
        if !(p.is_finite() && t.is_finite() && p > 0.0 && p < 1.0 && t > 0.0) {
            return f64::NAN;
        }
        let (mean, sd) = self.params(t);
        mean + sd * inv_norm_cdf_f64(p)
    }
}

/// Constant Elasticity of Variance (CEV) forward density (`CEVRNDCalculator`,
/// $dF_t = \alpha F_t^\beta dW_t$, state $f = F_t \ge 0$).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CevRnd {
    pub f0: f64,
    pub alpha: f64,
    pub beta: f64,
}

impl CevRnd {
    pub fn new(f0: f64, alpha: f64, beta: f64) -> Result<Self, PdeError> {
        if ![f0, alpha, beta].iter().all(|v| v.is_finite()) || f0 <= 0.0 || alpha <= 0.0 {
            return Err(PdeError::InvalidParameters(
                "CevRnd requires f0 > 0 and alpha > 0",
            ));
        }
        Ok(Self { f0, alpha, beta })
    }

    #[inline]
    fn is_lognormal(&self) -> bool {
        (self.beta - 1.0).abs() < 1e-7
    }

    #[inline]
    fn delta(&self) -> f64 {
        (1.0 - 2.0 * self.beta) / (1.0 - self.beta)
    }

    #[inline]
    fn transform_x(&self, f: f64) -> f64 {
        let omb = 1.0 - self.beta;
        let denom = self.alpha * omb;
        f.powf(2.0 * omb) / (denom * denom)
    }

    #[inline]
    fn inv_transform_x(&self, x: f64) -> f64 {
        let omb = 1.0 - self.beta;
        let denom = self.alpha * omb;
        (x * denom * denom).powf(1.0 / (2.0 * omb))
    }

    /// Probability mass absorbed at $F_t = 0$ by time $t$ ($> 0$ for $\beta < 1$, $0$ for $\beta \ge 1$).
    pub fn mass_at_zero(&self, t: f64) -> f64 {
        if !(t.is_finite() && t > 0.0) {
            return f64::NAN;
        }
        if self.is_lognormal() || self.beta > 1.0 {
            return 0.0;
        }
        let delta = self.delta();
        let x0 = self.transform_x(self.f0);
        gamma_p_and_q(1.0 - 0.5 * delta, x0 / (2.0 * t)).1
    }
}

impl RiskNeutralDensity for CevRnd {
    fn pdf(&self, f: f64, t: f64) -> f64 {
        if !(f.is_finite() && t.is_finite() && t > 0.0) {
            return f64::NAN;
        }
        if f <= 0.0 {
            return 0.0;
        }
        if self.is_lognormal() {
            let sd = self.alpha * t.sqrt();
            let mean = self.f0.ln() - 0.5 * sd * sd;
            return norm_pdf((f.ln() - mean) / sd) / (f * sd);
        }
        let delta = self.delta();
        let x0 = self.transform_x(self.f0);
        let y = self.transform_x(f);
        if delta < 2.0 {
            nc_chi2_pdf(4.0 - delta, y / t, x0 / t) / t * 2.0 * (1.0 - self.beta) * y / f
        } else {
            nc_chi2_pdf(delta, x0 / t, y / t) / t * 2.0 * (self.beta - 1.0) * y / f
        }
    }

    fn cdf(&self, f: f64, t: f64) -> f64 {
        if !(f.is_finite() && t.is_finite() && t > 0.0) {
            return f64::NAN;
        }
        if f <= 0.0 {
            return self.mass_at_zero(t);
        }
        if self.is_lognormal() {
            let sd = self.alpha * t.sqrt();
            let mean = self.f0.ln() - 0.5 * sd * sd;
            return norm_cdf((f.ln() - mean) / sd);
        }
        let delta = self.delta();
        let x0 = self.transform_x(self.f0);
        let y = self.transform_x(f);
        if delta < 2.0 {
            (1.0 - nc_chi2_cdf(2.0 - delta, y / t, x0 / t)).clamp(0.0, 1.0)
        } else {
            (1.0 - nc_chi2_cdf(delta, x0 / t, y / t)).clamp(0.0, 1.0)
        }
    }

    fn invcdf(&self, q: f64, t: f64) -> f64 {
        if !(q.is_finite() && t.is_finite() && q > 0.0 && q < 1.0 && t > 0.0) {
            return f64::NAN;
        }
        if self.is_lognormal() {
            let sd = self.alpha * t.sqrt();
            let mean = self.f0.ln() - 0.5 * sd * sd;
            return (mean + sd * inv_norm_cdf_f64(q)).exp();
        }
        let delta = self.delta();
        if delta >= 2.0 {
            let x0 = self.transform_x(self.f0);
            let q_chi = nc_chi2_quantile(delta, x0 / t, 1.0 - q);
            return self.inv_transform_x((q_chi * t).max(1e-300));
        }
        let m0 = self.mass_at_zero(t);
        if q <= m0 {
            return 0.0;
        }
        // Bracket cdf(f, t) = q for beta < 1 and polish with Brent + Newton.
        let local_sd = self.alpha * self.f0.powf(self.beta) * t.sqrt();
        let z = inv_norm_cdf_f64(q);
        let mut guess = (self.f0 + z * local_sd).max(self.f0 * 0.1).max(1e-12);
        let mut lo = (guess * 0.25).max(1e-14);
        let mut hi = guess * 2.0 + local_sd;
        while lo > 1e-300 && self.cdf(lo, t) > q {
            hi = lo;
            lo *= 0.25;
        }
        if self.cdf(lo, t) > q {
            lo = 0.0;
        }
        while self.cdf(hi, t) < q && hi < 1e200 {
            lo = hi;
            hi *= 2.0;
        }
        guess = brent_solve(|f| self.cdf(f, t) - q, lo, hi, 1e-12, 128).unwrap_or(0.5 * (lo + hi));
        for _ in 0..8 {
            let err = self.cdf(guess, t) - q;
            let pdf = self.pdf(guess, t);
            if err.abs() < 1e-13 || pdf <= 0.0 || !pdf.is_finite() {
                break;
            }
            let cand = guess - err / pdf;
            if cand > lo && cand < hi {
                guess = cand;
            } else {
                break;
            }
        }
        guess
    }
}

/// Cox–Ingersoll–Ross / Feller square-root process density (`SquareRootProcessRNDCalculator`,
/// $dv_t = \kappa(\theta - v_t)dt + \sigma\sqrt{v_t}dW_t$, state $v \ge 0$).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SquareRootCirRnd {
    pub v0: f64,
    pub kappa: f64,
    pub theta: f64,
    pub sigma: f64,
}

impl SquareRootCirRnd {
    pub fn new(v0: f64, kappa: f64, theta: f64, sigma: f64) -> Result<Self, PdeError> {
        if ![v0, kappa, theta, sigma].iter().all(|v| v.is_finite())
            || v0 < 0.0
            || kappa <= 0.0
            || theta <= 0.0
            || sigma <= 0.0
        {
            return Err(PdeError::InvalidParameters(
                "SquareRootCirRnd requires v0 >= 0 and kappa, theta, sigma > 0",
            ));
        }
        Ok(Self {
            v0,
            kappa,
            theta,
            sigma,
        })
    }

    #[inline]
    fn df_and_scale(&self, t: f64) -> (f64, f64, f64) {
        let d = 4.0 * self.kappa / (self.sigma * self.sigma);
        let df = d * self.theta;
        let kt = self.kappa * t;
        let one_m_e = -(-kt).exp_m1();
        let e = (-kt).exp();
        let k = d / one_m_e;
        let ncp = k * self.v0 * e;
        (df, k, ncp)
    }

    pub fn stationary_pdf(&self, v: f64) -> f64 {
        if !(v.is_finite() && v > 0.0) {
            return if v == 0.0 { 0.0 } else { f64::NAN };
        }
        let alpha = 2.0 * self.kappa * self.theta / (self.sigma * self.sigma);
        let beta = alpha / self.theta;
        (alpha * beta.ln() + (alpha - 1.0) * v.ln() - beta * v - lgamma_f64(alpha)).exp()
    }

    pub fn stationary_cdf(&self, v: f64) -> f64 {
        if !v.is_finite() {
            return f64::NAN;
        }
        if v <= 0.0 {
            return 0.0;
        }
        let alpha = 2.0 * self.kappa * self.theta / (self.sigma * self.sigma);
        let beta = alpha / self.theta;
        gamma_p(alpha, beta * v)
    }

    pub fn stationary_invcdf(&self, q: f64) -> f64 {
        if !(q.is_finite() && q > 0.0 && q < 1.0) {
            return f64::NAN;
        }
        let alpha = 2.0 * self.kappa * self.theta / (self.sigma * self.sigma);
        let beta = alpha / self.theta;
        gamma_p_inv(alpha, q) / beta
    }
}

impl RiskNeutralDensity for SquareRootCirRnd {
    fn pdf(&self, v: f64, t: f64) -> f64 {
        if !(v.is_finite() && t.is_finite() && t > 0.0) {
            return f64::NAN;
        }
        if v <= 0.0 {
            return 0.0;
        }
        if self.kappa * t > 55.0 {
            return self.stationary_pdf(v);
        }
        let (df, k, ncp) = self.df_and_scale(t);
        nc_chi2_pdf(df, ncp, v * k) * k
    }

    fn cdf(&self, v: f64, t: f64) -> f64 {
        if !(v.is_finite() && t.is_finite() && t > 0.0) {
            return f64::NAN;
        }
        if v <= 0.0 {
            return 0.0;
        }
        if self.kappa * t > 55.0 {
            return self.stationary_cdf(v);
        }
        let (df, k, ncp) = self.df_and_scale(t);
        nc_chi2_cdf(df, ncp, v * k)
    }

    fn invcdf(&self, q: f64, t: f64) -> f64 {
        if !(q.is_finite() && t.is_finite() && q > 0.0 && q < 1.0 && t > 0.0) {
            return f64::NAN;
        }
        if self.kappa * t > 55.0 {
            return self.stationary_invcdf(q);
        }
        let (df, k, ncp) = self.df_and_scale(t);
        nc_chi2_quantile(df, ncp, q) / k
    }
}

/// Heston log-spot risk-neutral density (`HestonRNDCalculator`, state $x = \ln S_t$)
/// via Little-Heston-Trap Fourier inversion on $u(z) = -\ln(z)/c_\infty \in [0, \infty)$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HestonRnd {
    pub spot: f64,
    pub rate: f64,
    pub div: f64,
    pub params: HestonParams<f64>,
    pub integration_eps: f64,
    pub max_evals: usize,
}

impl HestonRnd {
    pub fn new(
        spot: f64,
        rate: f64,
        div: f64,
        params: HestonParams<f64>,
    ) -> Result<Self, PdeError> {
        if ![
            spot,
            rate,
            div,
            params.v0,
            params.kappa,
            params.theta,
            params.sigma_v,
            params.rho,
        ]
        .iter()
        .all(|v| v.is_finite())
            || spot <= 0.0
            || params.v0 < 0.0
            || params.kappa < 0.0
            || params.theta < 0.0
            || params.sigma_v < 0.0
            || params.rho.abs() >= 1.0
        {
            return Err(PdeError::InvalidParameters("invalid HestonRnd parameters"));
        }
        Ok(Self {
            spot,
            rate,
            div,
            params,
            integration_eps: 1e-9,
            max_evals: 10_000,
        })
    }

    #[inline]
    fn c_inf(&self, t: f64) -> f64 {
        let ratio = if self.params.sigma_v > 1e-8 {
            ((1.0 - self.params.rho * self.params.rho).sqrt() / self.params.sigma_v)
                .clamp(1e-4, 10.0)
        } else {
            10.0
        };
        (ratio * (self.params.v0 + self.params.kappa * self.params.theta * t)).max(1e-6)
    }
}

impl RiskNeutralDensity for HestonRnd {
    fn pdf(&self, x: f64, t: f64) -> f64 {
        if !(x.is_finite() && t.is_finite() && t > 0.0) {
            return f64::NAN;
        }
        let log_ret = x - self.spot.ln();
        let c_inf = self.c_inf(t);
        let integrand = |z: f64| -> f64 {
            if z <= f64::EPSILON {
                return 0.0;
            }
            if z >= 1.0 {
                return 1.0 / c_inf;
            }
            let u = -z.ln() / c_inf;
            let cf = self
                .params
                .char_func_unit_spot(Complex::from_real(u), self.rate, self.div, t);
            let phase = Complex::new(0.0, -u * log_ret).exp();
            (cf * phase).re / (z * c_inf)
        };
        let val = adaptive_gauss_lobatto(
            &integrand,
            0.0,
            1.0,
            0.1 * self.integration_eps,
            self.max_evals,
        ) / std::f64::consts::PI;
        val.max(0.0)
    }

    fn cdf(&self, x: f64, t: f64) -> f64 {
        if !(x.is_finite() && t.is_finite() && t > 0.0) {
            return f64::NAN;
        }
        let log_ret = x - self.spot.ln();
        let c_inf = self.c_inf(t);
        let mean_var = if (self.params.kappa * t).abs() < 1e-6 {
            self.params.v0 * t
        } else {
            self.params.theta * t
                + (self.params.v0 - self.params.theta)
                    * (-(-self.params.kappa * t).exp_m1() / self.params.kappa)
        };
        let limit_at_u0 = ((self.rate - self.div) * t - 0.5 * mean_var - log_ret) / c_inf;
        let integrand = |z: f64| -> f64 {
            if z <= f64::EPSILON {
                return 0.0;
            }
            if z >= 1.0 - 1e-14 {
                return limit_at_u0;
            }
            let u = -z.ln() / c_inf;
            let cf = self
                .params
                .char_func_unit_spot(Complex::from_real(u), self.rate, self.div, t);
            let phase = Complex::new(0.0, -u * log_ret).exp();
            -(cf * phase).im / (u * z * c_inf)
        };
        let integral = adaptive_gauss_lobatto(
            &integrand,
            0.0,
            1.0,
            0.1 * self.integration_eps,
            self.max_evals,
        );
        (0.5 + integral / std::f64::consts::PI).clamp(0.0, 1.0)
    }

    fn invcdf(&self, p: f64, t: f64) -> f64 {
        if !(p.is_finite() && t.is_finite() && p > 0.0 && p < 1.0 && t > 0.0) {
            return f64::NAN;
        }
        let exp_var = if (self.params.kappa * t).abs() < 1e-6 {
            self.params.v0
        } else {
            self.params.theta
                + (self.params.v0 - self.params.theta) * (-(-self.params.kappa * t).exp_m1())
                    / (self.params.kappa * t)
        }
        .max(1e-8);
        let bsm = BsmRnd {
            spot: self.spot,
            rate: self.rate,
            div: self.div,
            sigma: exp_var.sqrt(),
        };
        let mut guess = bsm.invcdf(p, t);
        let step = (exp_var * t).sqrt().max(0.02);
        let mut lo = guess - 2.0 * step;
        let mut hi = guess + 2.0 * step;
        while self.cdf(lo, t) > p {
            hi = lo;
            lo -= 2.0 * step;
        }
        while self.cdf(hi, t) < p {
            lo = hi;
            hi += 2.0 * step;
        }
        guess = brent_solve(
            |x| self.cdf(x, t) - p,
            lo,
            hi,
            0.1 * self.integration_eps,
            100,
        )
        .unwrap_or(0.5 * (lo + hi));
        for _ in 0..4 {
            let err = self.cdf(guess, t) - p;
            let pdf = self.pdf(guess, t);
            if err.abs() <= 0.05 * self.integration_eps || pdf <= 0.0 {
                break;
            }
            let cand = guess - err / pdf;
            if cand > lo && cand < hi {
                guess = cand;
            }
        }
        guess
    }
}

/// 1D Fokker–Planck forward PDE risk-neutral density calculator (`LocalVolRNDCalculator`,
/// state $x = \ln S_t$) using conservative Scharfetter–Gummel / Chang–Cooper fluxes and
/// TR-BDF2 + Rannacher time-stepping so $\sum_i p_i \Delta x_i = 1$ and $p_i \ge 0$ hold at every slice.
#[derive(Clone, Debug, PartialEq)]
pub struct LocalVolFokkerPlanck1dRnd {
    pub spot: f64,
    pub rate: f64,
    pub div: f64,
    pub times: Vec<f64>,
    pub x_nodes: Vec<f64>,
    pub cell_widths: Vec<f64>,
    /// Density slices `slices[m][i]` at `times[m]` ($m = 0 \dots N_t$).
    pub slices: Vec<Vec<f64>>,
    /// Exact piecewise-quadratic cumulative mass `cdf_slices[m][i]` at `x_nodes[i]`.
    cdf_slices: Vec<Vec<f64>>,
}

impl LocalVolFokkerPlanck1dRnd {
    #[allow(clippy::too_many_arguments)]
    pub fn new<LV>(
        spot: f64,
        rate: f64,
        div: f64,
        max_time: f64,
        local_vol: LV,
        nx: usize,
        nt: usize,
    ) -> Result<Self, PdeError>
    where
        LV: Fn(f64, f64) -> f64,
    {
        if ![spot, rate, div, max_time].iter().all(|v| v.is_finite())
            || spot <= 0.0
            || max_time <= 0.0
        {
            return Err(PdeError::InvalidParameters(
                "LocalVolFokkerPlanck1dRnd requires spot > 0 and max_time > 0",
            ));
        }
        if nx < 15 || nt < 2 {
            return Err(PdeError::InvalidGrid);
        }
        let lv0 = local_vol(0.0, spot);
        if !lv0.is_finite() || lv0 <= 0.0 {
            return Err(PdeError::InvalidParameters(
                "non-positive initial local vol",
            ));
        }
        let x0 = spot.ln();
        // Probe representative vol scale across maturity to size the conservative domain cleanly.
        let mut max_lv = lv0;
        for q in [-2.0_f64, -1.0, 0.0, 1.0, 2.0] {
            let s_probe = (x0 + (rate - div) * max_time + q * lv0 * max_time.sqrt()).exp();
            let v_probe = local_vol(0.5 * max_time, s_probe);
            if v_probe.is_finite() && v_probe > max_lv {
                max_lv = v_probe;
            }
        }
        let half_span = (6.5 * max_lv * max_time.sqrt() + ((rate - div) * max_time).abs()).max(0.5);
        let center_end = x0 + (rate - div - 0.5 * lv0 * lv0) * 0.5 * max_time;
        let x_min = x0.min(center_end) - half_span;
        let x_max = x0.max(center_end) + half_span;
        let scale = (0.15 * lv0 * max_time.sqrt()).max(0.05);
        let grid = SinhGrid1D::new(nx, x_min, x_max, x0, scale);
        let x_nodes = grid.nodes;
        let cell_widths = dual_cell_widths(&x_nodes);

        // Initialize discrete Dirac delta at x0 on dual cells so sum_i p_i * dx_i == 1 and E[x] == x0.
        let mut p = vec![0.0; nx];
        let upper = x_nodes.partition_point(|&nd| nd < x0).clamp(1, nx - 1);
        let lower = upper - 1;
        let w_up = ((x0 - x_nodes[lower]) / (x_nodes[upper] - x_nodes[lower])).clamp(0.0, 1.0);
        let w_lo = 1.0 - w_up;
        p[lower] = w_lo / cell_widths[lower];
        p[upper] = w_up / cell_widths[upper];

        // Exponentially refined time grid near t = 0 + uniform coverage up to max_time.
        let dt_base = max_time / nt as f64;
        let mut times = Vec::with_capacity(nt + 4);
        times.push(0.0);
        // Split first two intervals into Rannacher quarter-steps for smooth Green's startup.
        let first_steps = [0.25 * dt_base, 0.5 * dt_base, 0.75 * dt_base, dt_base];
        for &ts in &first_steps {
            if ts < max_time {
                times.push(ts);
            }
        }
        for m in 2..=nt {
            times.push(if m == nt {
                max_time
            } else {
                m as f64 * dt_base
            });
        }

        let spot_nodes: Vec<f64> = x_nodes.iter().map(|&x| x.exp()).collect();
        let mut slices = Vec::with_capacity(times.len());
        slices.push(p.clone());

        let stepper = TrBdf2Stepper::default();
        let mut op = TridiagOp1D::new(nx);
        let mut drift = vec![0.0; nx];
        let mut variance = vec![0.0; nx];
        let mut p_next = vec![0.0; nx];
        let mut c_scratch = vec![0.0; nx];

        for m in 1..times.len() {
            let t_prev = times[m - 1];
            let t_curr = times[m];
            let dt = t_curr - t_prev;
            if m <= 4 {
                // Backward Euler Rannacher startup steps preserve M-matrix non-negativity
                // and exact discrete mass from the singular Dirac initial state.
                let t_mid = 0.5 * (t_prev + t_curr);
                for i in 0..nx {
                    let lv = local_vol(t_mid, spot_nodes[i]).max(1e-6);
                    variance[i] = lv * lv;
                    drift[i] = rate - div - 0.5 * variance[i];
                }
                build_conservative_fp_1d(&x_nodes, &cell_widths, &drift, &variance, &mut op);
                op.solve_implicit(&p, dt, false, &mut p_next, &mut c_scratch);
                for val in &mut p_next {
                    *val = val.max(0.0);
                }
                std::mem::swap(&mut p, &mut p_next);
            } else {
                stepper.step_1d_with(&mut p, t_prev, dt, |tau, op_t| {
                    for i in 0..nx {
                        let lv = local_vol(tau, spot_nodes[i]).max(1e-6);
                        variance[i] = lv * lv;
                        drift[i] = rate - div - 0.5 * variance[i];
                    }
                    build_conservative_fp_1d(&x_nodes, &cell_widths, &drift, &variance, op_t);
                })?;
                for val in &mut p {
                    *val = val.max(0.0);
                }
            }
            // Renormalize only floating-point roundoff (~1e-16) to keep CDF endpoint exact 1.0.
            let mass: f64 = p
                .iter()
                .zip(cell_widths.iter())
                .map(|(pi, dxi)| pi * dxi)
                .sum();
            if mass > 0.0 && (mass - 1.0).abs() < 1e-6 {
                for val in &mut p {
                    *val /= mass;
                }
            }
            slices.push(p.clone());
        }

        let cdf_slices = slices
            .iter()
            .map(|sl| build_trapezoidal_cdf(&x_nodes, sl))
            .collect();

        Ok(Self {
            spot,
            rate,
            div,
            times,
            x_nodes,
            cell_widths,
            slices,
            cdf_slices,
        })
    }

    /// Discrete probability mass $\sum_i p_i \Delta x_i$ at stored slice `idx`.
    pub fn slice_mass(&self, idx: usize) -> f64 {
        self.slices[idx]
            .iter()
            .zip(self.cell_widths.iter())
            .map(|(p, dx)| p * dx)
            .sum()
    }

    /// Minimum nodal density $\min_i p_i$ at stored slice `idx`.
    pub fn slice_min_density(&self, idx: usize) -> f64 {
        self.slices[idx]
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
    }

    fn interpolated_slice(&self, t: f64, out_p: &mut [f64], out_cdf: &mut [f64]) {
        let t_clamped = t.clamp(self.times[1], *self.times.last().unwrap());
        let upper = self
            .times
            .partition_point(|&ti| ti < t_clamped)
            .clamp(1, self.times.len() - 1);
        let lower = upper - 1;
        let dt = self.times[upper] - self.times[lower];
        let w = if dt > 0.0 {
            ((t_clamped - self.times[lower]) / dt).clamp(0.0, 1.0)
        } else {
            1.0
        };
        for i in 0..self.x_nodes.len() {
            out_p[i] = (1.0 - w) * self.slices[lower][i] + w * self.slices[upper][i];
            out_cdf[i] = (1.0 - w) * self.cdf_slices[lower][i] + w * self.cdf_slices[upper][i];
        }
    }
}

fn build_trapezoidal_cdf(x: &[f64], p: &[f64]) -> Vec<f64> {
    let n = x.len();
    let mut cdf = vec![0.0; n];
    for i in 0..n - 1 {
        cdf[i + 1] = cdf[i] + 0.5 * (p[i] + p[i + 1]) * (x[i + 1] - x[i]);
    }
    if cdf[n - 1] > 0.0 {
        let inv = 1.0 / cdf[n - 1];
        for c in &mut cdf {
            *c *= inv;
        }
    }
    cdf
}

fn eval_piecewise_linear_pdf(x_nodes: &[f64], p: &[f64], x: f64) -> f64 {
    let n = x_nodes.len();
    if x <= x_nodes[0] || x >= x_nodes[n - 1] {
        return 0.0;
    }
    let i = x_nodes
        .partition_point(|&xi| xi <= x)
        .saturating_sub(1)
        .min(n - 2);
    let w = (x - x_nodes[i]) / (x_nodes[i + 1] - x_nodes[i]);
    (1.0 - w) * p[i] + w * p[i + 1]
}

fn eval_piecewise_quad_cdf(x_nodes: &[f64], p: &[f64], cdf_nodes: &[f64], x: f64) -> f64 {
    let n = x_nodes.len();
    if x <= x_nodes[0] {
        return 0.0;
    }
    if x >= x_nodes[n - 1] {
        return 1.0;
    }
    let i = x_nodes
        .partition_point(|&xi| xi <= x)
        .saturating_sub(1)
        .min(n - 2);
    let h = x_nodes[i + 1] - x_nodes[i];
    let dx = x - x_nodes[i];
    let slope = (p[i + 1] - p[i]) / h;
    (cdf_nodes[i] + dx * (p[i] + 0.5 * slope * dx)).clamp(0.0, 1.0)
}

fn eval_piecewise_quad_invcdf(x_nodes: &[f64], p: &[f64], cdf_nodes: &[f64], q: f64) -> f64 {
    let n = x_nodes.len();
    if q <= 0.0 {
        return x_nodes[0];
    }
    if q >= 1.0 {
        return x_nodes[n - 1];
    }
    let i = cdf_nodes
        .partition_point(|&ci| ci < q)
        .saturating_sub(1)
        .min(n - 2);
    let dc = (q - cdf_nodes[i]).max(0.0);
    let seg_mass = cdf_nodes[i + 1] - cdf_nodes[i];
    if seg_mass <= 0.0 {
        return x_nodes[i];
    }
    let h = x_nodes[i + 1] - x_nodes[i];
    let slope = (p[i + 1] - p[i]) / h;
    let disc = (p[i] * p[i] + 2.0 * slope * dc).max(0.0).sqrt();
    let denom = p[i] + disc;
    let dx = if denom > 0.0 {
        (2.0 * dc / denom).clamp(0.0, h)
    } else {
        h * (dc / seg_mass).clamp(0.0, 1.0)
    };
    x_nodes[i] + dx
}

impl RiskNeutralDensity for LocalVolFokkerPlanck1dRnd {
    fn pdf(&self, x: f64, t: f64) -> f64 {
        if !(x.is_finite()
            && t.is_finite()
            && t > 0.0
            && t <= *self.times.last().unwrap() * (1.0 + 1e-12))
        {
            return f64::NAN;
        }
        if t < self.times[1] {
            // Short-time Gaussian asymptotic before the first grid slice (QuantLib LocalVolRNDCalculator).
            let m1 = self
                .x_nodes
                .iter()
                .zip(self.slices[1].iter())
                .zip(self.cell_widths.iter())
                .map(|((&xi, &pi), &dxi)| xi * pi * dxi)
                .sum::<f64>();
            let var1 = self
                .x_nodes
                .iter()
                .zip(self.slices[1].iter())
                .zip(self.cell_widths.iter())
                .map(|((&xi, &pi), &dxi)| (xi - m1) * (xi - m1) * pi * dxi)
                .sum::<f64>();
            let lv0 = (var1 / self.times[1]).max(1e-8).sqrt();
            return BsmRnd {
                spot: self.spot,
                rate: self.rate,
                div: self.div,
                sigma: lv0,
            }
            .pdf(x, t);
        }
        let n = self.x_nodes.len();
        let mut p_interp = vec![0.0; n];
        let mut cdf_interp = vec![0.0; n];
        self.interpolated_slice(t, &mut p_interp, &mut cdf_interp);
        eval_piecewise_linear_pdf(&self.x_nodes, &p_interp, x)
    }

    fn cdf(&self, x: f64, t: f64) -> f64 {
        if !(x.is_finite()
            && t.is_finite()
            && t > 0.0
            && t <= *self.times.last().unwrap() * (1.0 + 1e-12))
        {
            return f64::NAN;
        }
        if t < self.times[1] {
            let m1 = self
                .x_nodes
                .iter()
                .zip(self.slices[1].iter())
                .zip(self.cell_widths.iter())
                .map(|((&xi, &pi), &dxi)| xi * pi * dxi)
                .sum::<f64>();
            let var1 = self
                .x_nodes
                .iter()
                .zip(self.slices[1].iter())
                .zip(self.cell_widths.iter())
                .map(|((&xi, &pi), &dxi)| (xi - m1) * (xi - m1) * pi * dxi)
                .sum::<f64>();
            let lv0 = (var1 / self.times[1]).max(1e-8).sqrt();
            return BsmRnd {
                spot: self.spot,
                rate: self.rate,
                div: self.div,
                sigma: lv0,
            }
            .cdf(x, t);
        }
        let n = self.x_nodes.len();
        let mut p_interp = vec![0.0; n];
        let mut cdf_interp = vec![0.0; n];
        self.interpolated_slice(t, &mut p_interp, &mut cdf_interp);
        eval_piecewise_quad_cdf(&self.x_nodes, &p_interp, &cdf_interp, x)
    }

    fn invcdf(&self, q: f64, t: f64) -> f64 {
        if !(q.is_finite()
            && t.is_finite()
            && q > 0.0
            && q < 1.0
            && t > 0.0
            && t <= *self.times.last().unwrap() * (1.0 + 1e-12))
        {
            return f64::NAN;
        }
        if t < self.times[1] {
            let m1 = self
                .x_nodes
                .iter()
                .zip(self.slices[1].iter())
                .zip(self.cell_widths.iter())
                .map(|((&xi, &pi), &dxi)| xi * pi * dxi)
                .sum::<f64>();
            let var1 = self
                .x_nodes
                .iter()
                .zip(self.slices[1].iter())
                .zip(self.cell_widths.iter())
                .map(|((&xi, &pi), &dxi)| (xi - m1) * (xi - m1) * pi * dxi)
                .sum::<f64>();
            let lv0 = (var1 / self.times[1]).max(1e-8).sqrt();
            return BsmRnd {
                spot: self.spot,
                rate: self.rate,
                div: self.div,
                sigma: lv0,
            }
            .invcdf(q, t);
        }
        let n = self.x_nodes.len();
        let mut p_interp = vec![0.0; n];
        let mut cdf_interp = vec![0.0; n];
        self.interpolated_slice(t, &mut p_interp, &mut cdf_interp);
        eval_piecewise_quad_invcdf(&self.x_nodes, &p_interp, &cdf_interp, q)
    }
}

// -----------------------------------------------------------------------------
// 3. Heston-SLV 2D Forward Fokker–Planck ADI Calibration & Backward ADI Pricer
// -----------------------------------------------------------------------------

/// Configuration for Ren–Madan–Qian / QuantLib `HestonSLVFDMModel` 2D forward Fokker–Planck
/// leverage calibration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HestonSlvFdmConfig {
    pub nx: usize,
    pub nv: usize,
    pub nt: usize,
    pub rannacher_steps: usize,
    pub predictor_corrector_steps: usize,
    /// Tail probability cutoff $\epsilon$: outside $[F_X^{-1}(\epsilon), F_X^{-1}(1-\epsilon)]$
    /// the leverage function is extrapolated flat to avoid $0/0$ tail noise.
    pub leverage_prob_eps: f64,
    pub mixing_factor: f64,
    pub scheme: AdiScheme,
}

impl Default for HestonSlvFdmConfig {
    fn default() -> Self {
        Self {
            nx: 81,
            nv: 41,
            nt: 60,
            rannacher_steps: 2,
            predictor_corrector_steps: 2,
            leverage_prob_eps: 1e-4,
            mixing_factor: 1.0,
            scheme: AdiScheme::HundsdorferVerwer,
        }
    }
}

/// Calibrated Heston-SLV leverage surface $L(t, S)$ and forward Fokker–Planck diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub struct HestonSlvFdmCalibration {
    pub spot: f64,
    pub rate: f64,
    pub div: f64,
    pub expiry: f64,
    pub heston: HestonParams<f64>,
    pub mixing_factor: f64,
    pub times: Vec<f64>,
    pub log_spot_grid: Vec<f64>,
    pub spot_grid: Vec<f64>,
    pub v_grid: Vec<f64>,
    /// Calibrated leverage slices `leverage_slices[m][i] = L(times[m], spot_grid[i])`.
    pub leverage_slices: Vec<Vec<f64>>,
    /// Terminal joint density $p(T, x_i, v_j)$ of length `nx * nv`.
    pub terminal_density: Vec<f64>,
    /// Terminal marginal log-spot density $p_X(T, x_i) = \int p(T, x_i, v) dv$.
    pub marginal_log_spot_density: Vec<f64>,
    /// Terminal conditional variance $\mathbb{E}[v_T \mid S_T = S_i]$ at each $x_i$.
    pub conditional_variance_terminal: Vec<f64>,
    /// Total terminal 2D probability mass $\sum_{i,j} p(T, x_i, v_j) \Delta x_i \Delta v_j$.
    pub total_mass: f64,
}

impl HestonSlvFdmCalibration {
    /// Bilinear interpolation of $L(t, S)$ in $(t, \ln S)$ with flat clamping outside domain.
    pub fn leverage(&self, t: f64, spot: f64) -> f64 {
        let nx = self.log_spot_grid.len();
        let nt = self.times.len();
        if nx == 0 || nt == 0 {
            return 1.0;
        }
        let x = spot.max(1e-12).ln();
        let ix = self
            .log_spot_grid
            .partition_point(|&xi| xi <= x)
            .saturating_sub(1)
            .min(nx.saturating_sub(2));
        let wx = if nx > 1 && self.log_spot_grid[ix + 1] > self.log_spot_grid[ix] {
            ((x - self.log_spot_grid[ix]) / (self.log_spot_grid[ix + 1] - self.log_spot_grid[ix]))
                .clamp(0.0, 1.0)
        } else {
            0.0
        };
        let t_clamped = t.clamp(self.times[0], self.times[nt - 1]);
        let it = self
            .times
            .partition_point(|&ti| ti <= t_clamped)
            .saturating_sub(1)
            .min(nt.saturating_sub(2));
        let wt = if nt > 1 && self.times[it + 1] > self.times[it] {
            ((t_clamped - self.times[it]) / (self.times[it + 1] - self.times[it])).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let l0 = if nx > 1 {
            (1.0 - wx) * self.leverage_slices[it][ix] + wx * self.leverage_slices[it][ix + 1]
        } else {
            self.leverage_slices[it][0]
        };
        if nt == 1 {
            return l0;
        }
        let l1 = if nx > 1 {
            (1.0 - wx) * self.leverage_slices[it + 1][ix]
                + wx * self.leverage_slices[it + 1][ix + 1]
        } else {
            self.leverage_slices[it + 1][0]
        };
        (1.0 - wt) * l0 + wt * l1
    }
}

#[allow(clippy::too_many_arguments)]
fn fp_slv_sweep_x(
    rhs: &[f64],
    out: &mut [f64],
    x_nodes: &[f64],
    dx: &[f64],
    v_nodes: &[f64],
    rate: f64,
    div: f64,
    lev_x: &[f64],
    s: f64,
    op1d: &mut TridiagOp1D<f64>,
    drift_buf: &mut [f64],
    var_buf: &mut [f64],
    col_rhs: &mut [f64],
    col_sol: &mut [f64],
    c_scratch: &mut [f64],
) {
    let nx = x_nodes.len();
    let nv = v_nodes.len();
    for j in 0..nv {
        let vj = v_nodes[j];
        for i in 0..nx {
            let l2v = lev_x[i] * lev_x[i] * vj;
            var_buf[i] = l2v;
            drift_buf[i] = rate - div - 0.5 * l2v;
            col_rhs[i] = rhs[i * nv + j];
        }
        build_conservative_fp_1d(x_nodes, dx, drift_buf, var_buf, op1d);
        op1d.solve_implicit(col_rhs, s, false, col_sol, c_scratch);
        for i in 0..nx {
            out[i * nv + j] = col_sol[i];
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn fp_slv_sweep_z(
    rhs: &[f64],
    out: &mut [f64],
    nx: usize,
    z_nodes: &[f64],
    dz: &[f64],
    v_nodes: &[f64],
    kappa: f64,
    theta: f64,
    mixed_sigma: f64,
    s: f64,
    op1d: &mut TridiagOp1D<f64>,
    drift_buf: &mut [f64],
    var_buf: &mut [f64],
    c_scratch: &mut [f64],
) {
    let nv = z_nodes.len();
    let kt_m_half = kappa * theta - 0.5 * mixed_sigma * mixed_sigma;
    let s2 = mixed_sigma * mixed_sigma;
    for j in 0..nv {
        let inv_v = 1.0 / v_nodes[j];
        drift_buf[j] = kt_m_half * inv_v - kappa;
        var_buf[j] = s2 * inv_v;
    }
    build_conservative_fp_1d(z_nodes, dz, drift_buf, var_buf, op1d);
    for i in 0..nx {
        let r_row = &rhs[i * nv..(i + 1) * nv];
        let o_row = &mut out[i * nv..(i + 1) * nv];
        op1d.solve_implicit(r_row, s, false, o_row, c_scratch);
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_leverage_from_joint_density<LV: Fn(f64, f64) -> f64>(
    p: &[f64],
    spot_grid: &[f64],
    dx: &[f64],
    v_grid: &[f64],
    dv: &[f64],
    t: f64,
    exact_uncond_v: f64,
    prob_eps: f64,
    local_vol: &LV,
    lev_out: &mut [f64],
    cond_var_out: &mut [f64],
    marg_out: &mut [f64],
) {
    let nx = spot_grid.len();
    let nv = v_grid.len();
    // Enforce exact CIR tower-property identity E[E[v_t | S_t]] == theta + (v0 - theta) exp(-kappa t)
    // to eliminate O(dz^2) exp(z) quadrature bias on stretched log-variance grids.
    let mut disc_ev = 0.0;
    let mut disc_mass = 0.0;
    for i in 0..nx {
        let dxi = dx[i];
        for j in 0..nv {
            let w = p[i * nv + j].max(0.0) * dv[j] * dxi;
            disc_mass += w;
            disc_ev += v_grid[j] * w;
        }
    }
    let v_corr = if disc_ev > 1e-18 && disc_mass > 1e-12 && exact_uncond_v > 0.0 {
        (exact_uncond_v / (disc_ev / disc_mass)).clamp(0.85, 1.15)
    } else {
        1.0
    };

    let mut cum_mass = 0.0;
    let mut lo_valid = 0usize;
    let mut hi_valid = nx - 1;
    let mut found_lo = false;

    for i in 0..nx {
        let mut p_int = 0.0;
        let mut vp_int = 0.0;
        for j in 0..nv {
            let pij = p[i * nv + j].max(0.0);
            let w = pij * dv[j];
            p_int += w;
            vp_int += v_grid[j] * w;
        }
        marg_out[i] = p_int;
        let prev_cum = cum_mass;
        cum_mass += p_int * dx[i];
        if !found_lo && cum_mass >= prob_eps {
            lo_valid = i;
            found_lo = true;
        }
        if prev_cum <= 1.0 - prob_eps {
            hi_valid = i;
        }
        let cond_v = if p_int > 1e-18 && vp_int > 0.0 {
            v_corr * (vp_int / p_int)
        } else {
            exact_uncond_v
        };
        cond_var_out[i] = cond_v;
        let lv = local_vol(t, spot_grid[i]).max(1e-6);
        lev_out[i] = (lv / cond_v.max(1e-12).sqrt()).clamp(0.01, 50.0);
    }

    if lo_valid > hi_valid {
        lo_valid = nx / 2;
        hi_valid = nx / 2;
    }
    let l_lo = lev_out[lo_valid];
    let l_hi = lev_out[hi_valid];
    for val in &mut lev_out[..lo_valid] {
        *val = l_lo;
    }
    for val in &mut lev_out[hi_valid + 1..] {
        *val = l_hi;
    }
}

/// Calibrate the Heston-SLV leverage surface $L(t, S) = \sigma_{\text{Dupire}}(t, S) / \sqrt{\mathbb{E}[v_t \mid S_t = S]}$
/// via 2D forward Fokker–Planck ADI evolution (Ren–Madan–Qian 2007 / QuantLib `HestonSLVFDMModel`).
pub fn calibrate_heston_slv_fdm<LV>(
    spot: f64,
    rate: f64,
    div: f64,
    expiry: f64,
    heston: &HestonParams<f64>,
    local_vol: LV,
    cfg: &HestonSlvFdmConfig,
) -> Result<HestonSlvFdmCalibration, PdeError>
where
    LV: Fn(f64, f64) -> f64,
{
    if ![
        spot,
        rate,
        div,
        expiry,
        heston.v0,
        heston.kappa,
        heston.theta,
        heston.sigma_v,
        heston.rho,
        cfg.mixing_factor,
        cfg.leverage_prob_eps,
    ]
    .iter()
    .all(|v| v.is_finite())
        || spot <= 0.0
        || expiry <= 0.0
        || heston.v0 <= 0.0
        || heston.kappa <= 0.0
        || heston.theta <= 0.0
        || heston.sigma_v < 0.0
        || heston.rho.abs() >= 1.0
        || cfg.mixing_factor <= 0.0
        || cfg.leverage_prob_eps <= 0.0
        || cfg.leverage_prob_eps >= 0.49
    {
        return Err(PdeError::InvalidParameters(
            "invalid Heston-SLV FDM parameters",
        ));
    }
    if cfg.nx < 15 || cfg.nv < 9 || cfg.nt < 4 {
        return Err(PdeError::InvalidGrid);
    }

    let nx = cfg.nx;
    let nv = cfg.nv;
    let nt = cfg.nt;
    let mixed_sigma = (cfg.mixing_factor * heston.sigma_v).max(1e-6);

    let lv0 = local_vol(0.0, spot);
    if !lv0.is_finite() || lv0 <= 0.0 {
        return Err(PdeError::InvalidParameters(
            "non-positive Dupire local vol at spot",
        ));
    }

    // Build concentrated log-spot and log-variance (z = ln v) grids (matching QuantLib FdmSquareRootFwdOp::Log,
    // which keeps p_xz(t, x, z) = v * p(t, x, v) smooth and exponentially decaying at both z -> +-infty
    // even when Feller 2*kappa*theta < sigma_v^2 is violated!).
    let x0 = spot.ln();
    let v_ref = heston.v0.max(heston.theta).max(lv0 * lv0);
    let half_span_x = (6.0 * v_ref.sqrt() * expiry.sqrt() + ((rate - div) * expiry).abs()).max(0.6);
    let x_grid = SinhGrid1D::new(
        nx,
        x0 - half_span_x,
        x0 + half_span_x,
        x0,
        (0.18 * v_ref.sqrt() * expiry.sqrt()).max(0.05),
    );
    let log_spot_grid = x_grid.nodes.clone();
    let spot_grid: Vec<f64> = log_spot_grid.iter().map(|&x| x.exp()).collect();
    let dx = dual_cell_widths(&log_spot_grid);

    let cir_rnd = SquareRootCirRnd::new(heston.v0, heston.kappa, heston.theta, mixed_sigma)?;
    let v_upper = (cir_rnd.invcdf(1.0 - 1e-6, expiry) * 1.5)
        .max(heston.v0 * 8.0)
        .max(heston.theta * 8.0)
        .max(0.35);
    let v_lower = cir_rnd
        .invcdf(1e-6, expiry)
        .min(heston.v0 * 1e-4)
        .min(heston.theta * 1e-4)
        .clamp(1e-7, 1e-4);
    let z0 = heston.v0.ln();
    let z_sinh = SinhGrid1D::new(nv, v_lower.ln(), v_upper.ln(), z0, 0.5);
    let z_grid = z_sinh.nodes;
    let dz = dual_cell_widths(&z_grid);
    let v_grid: Vec<f64> = z_grid.iter().map(|&z| z.exp()).collect();
    let dv = dual_cell_widths(&v_grid);

    let l0 = (lv0 / heston.v0.sqrt()).clamp(0.01, 50.0);
    let ix0 = log_spot_grid
        .partition_point(|&xi| xi < x0)
        .clamp(1, nx - 2);
    let dx0 = dx[ix0];
    let dz0 = dz[z_grid.partition_point(|&zj| zj < z0).clamp(1, nv - 2)];

    // Short-time Green's step t1 (QuantLib FdmHestonGreensFct::Gaussian in (x, z = ln v))
    // sized so the initial bivariate Gaussian spans >= 1.25 grid cells in both x and z.
    let dt_base = expiry / nt as f64;
    let t1_x = 1.6 * (dx0 / (l0 * heston.v0.sqrt()).max(1e-4)).powi(2);
    let t1_z = 1.6 * (dz0 / (mixed_sigma / heston.v0.sqrt()).max(1e-4)).powi(2);
    let t1 = t1_x.max(t1_z).clamp(2e-4 * expiry, 0.35 * dt_base);

    let mut times = Vec::with_capacity(nt + 5);
    times.push(0.0);
    times.push(t1);
    let rann = cfg.rannacher_steps.max(1);
    for s_idx in 1..=rann {
        let t_sub = t1 + (s_idx as f64 / rann as f64) * (dt_base - t1);
        if t_sub > *times.last().unwrap() + 1e-12 && t_sub < expiry {
            times.push(t_sub);
        }
    }
    for m in 2..=nt {
        let tm = if m == nt { expiry } else { m as f64 * dt_base };
        if tm > *times.last().unwrap() + 1e-12 {
            times.push(tm);
        }
    }

    // Initialize p_xz(t1, x_i, z_j) via correlated bivariate Gaussian Green's function at t1.
    let mut p = vec![0.0; nx * nv];
    let mean_x1 = x0 + (rate - div - 0.5 * l0 * l0 * heston.v0) * t1;
    let mean_z1 = z0
        + ((heston.kappa * heston.theta - 0.5 * mixed_sigma * mixed_sigma) / heston.v0
            - heston.kappa)
            * t1;
    let sd_x1 = (l0 * (heston.v0 * t1).sqrt()).max(0.9 * dx0);
    let sd_z1 = (mixed_sigma * (t1 / heston.v0).sqrt()).max(0.9 * dz0);
    let om_rho2 = (1.0 - heston.rho * heston.rho).max(1e-4);
    let mut init_mass = 0.0;
    for i in 0..nx {
        let ux = (log_spot_grid[i] - mean_x1) / sd_x1;
        for j in 0..nv {
            let uz = (z_grid[j] - mean_z1) / sd_z1;
            let quad = (ux * ux - 2.0 * heston.rho * ux * uz + uz * uz) / (2.0 * om_rho2);
            let val = if quad > 700.0 { 0.0 } else { (-quad).exp() };
            p[i * nv + j] = val;
            init_mass += val * dx[i] * dz[j];
        }
    }
    if init_mass > 0.0 {
        let inv_m = 1.0 / init_mass;
        for val in &mut p {
            *val *= inv_m;
        }
    }

    let exact_ev = |t_val: f64| -> f64 {
        heston.theta + (heston.v0 - heston.theta) * (-heston.kappa * t_val).exp()
    };

    let mut leverage_slices = Vec::with_capacity(times.len());
    leverage_slices.push(vec![l0; nx]);
    let mut lev_curr = vec![l0; nx];
    let mut lev_mid = vec![l0; nx];
    let mut cond_var = vec![heston.v0; nx];
    let mut marg_x = vec![0.0; nx];
    compute_leverage_from_joint_density(
        &p,
        &spot_grid,
        &dx,
        &v_grid,
        &dz,
        t1,
        exact_ev(t1),
        cfg.leverage_prob_eps,
        &local_vol,
        &mut lev_curr,
        &mut cond_var,
        &mut marg_x,
    );
    leverage_slices.push(lev_curr.clone());

    let n2 = nx * nv;
    let mut a0 = vec![0.0; n2];
    let mut a1 = vec![0.0; n2];
    let mut a2 = vec![0.0; n2];
    let mut a0_y2 = vec![0.0; n2];
    let mut a1_y2 = vec![0.0; n2];
    let mut a2_y2 = vec![0.0; n2];
    let mut y0 = vec![0.0; n2];
    let mut tmp = vec![0.0; n2];
    let mut y1 = vec![0.0; n2];
    let mut y2 = vec![0.0; n2];
    let mut pn = vec![0.0; n2];

    let n_max = nx.max(nv);
    let mut op1d_x = TridiagOp1D::new(nx);
    let mut op1d_v = TridiagOp1D::new(nv);
    let mut drift_buf = vec![0.0; n_max];
    let mut var_buf = vec![0.0; n_max];
    let mut col_in = vec![0.0; nx];
    let mut col_out = vec![0.0; nx];
    let mut c_scratch = vec![0.0; n_max];

    let pc_iters = cfg.predictor_corrector_steps.max(1);
    let hv_theta = 1.0 - 0.5 * std::f64::consts::SQRT_2;

    for m in 2..times.len() {
        let t_prev = times[m - 1];
        let t_curr = times[m];
        let h = t_curr - t_prev;
        let lev_prev = &leverage_slices[m - 1];

        pn.copy_from_slice(&p);
        for pc in 0..pc_iters {
            let t_probe = if pc == 0 {
                0.5 * (t_prev + t_curr)
            } else {
                t_curr
            };
            compute_leverage_from_joint_density(
                &pn,
                &spot_grid,
                &dx,
                &v_grid,
                &dz,
                t_probe,
                exact_ev(t_probe),
                cfg.leverage_prob_eps,
                &local_vol,
                &mut lev_curr,
                &mut cond_var,
                &mut marg_x,
            );
            for i in 0..nx {
                lev_mid[i] = 0.5 * (lev_prev[i] + lev_curr[i]);
            }

            let use_rannacher = m < 2 + rann;
            let th = if use_rannacher { 1.0 } else { hv_theta };
            let step_scheme = if use_rannacher {
                AdiScheme::Douglas
            } else {
                cfg.scheme
            };
            let lev_stage0: &[f64] = if matches!(step_scheme, AdiScheme::Douglas) {
                &lev_mid
            } else {
                lev_prev
            };

            apply_fp_slv_general(
                &p,
                &log_spot_grid,
                &dx,
                &z_grid,
                &dz,
                &v_grid,
                (
                    rate,
                    div,
                    heston.kappa,
                    heston.theta,
                    mixed_sigma,
                    heston.rho,
                ),
                lev_stage0,
                (&mut a0, &mut a1, &mut a2),
                (&mut op1d_x, &mut op1d_v),
                (&mut drift_buf, &mut var_buf, &mut col_in, &mut col_out),
            );

            for k in 0..n2 {
                y0[k] = p[k] + h * (a0[k] + a1[k] + a2[k]);
                tmp[k] = y0[k] - th * h * a1[k];
            }
            fp_slv_sweep_x(
                &tmp,
                &mut y1,
                &log_spot_grid,
                &dx,
                &v_grid,
                rate,
                div,
                &lev_curr,
                th * h,
                &mut op1d_x,
                &mut drift_buf[..nx],
                &mut var_buf[..nx],
                &mut col_in,
                &mut col_out,
                &mut c_scratch[..nx],
            );
            for k in 0..n2 {
                tmp[k] = y1[k] - th * h * a2[k];
            }
            fp_slv_sweep_z(
                &tmp,
                &mut y2,
                nx,
                &z_grid,
                &dz,
                &v_grid,
                heston.kappa,
                heston.theta,
                mixed_sigma,
                th * h,
                &mut op1d_v,
                &mut drift_buf[..nv],
                &mut var_buf[..nv],
                &mut c_scratch[..nv],
            );

            match step_scheme {
                AdiScheme::Douglas => pn.copy_from_slice(&y2),
                _ => {
                    apply_fp_slv_general(
                        &y2,
                        &log_spot_grid,
                        &dx,
                        &z_grid,
                        &dz,
                        &v_grid,
                        (
                            rate,
                            div,
                            heston.kappa,
                            heston.theta,
                            mixed_sigma,
                            heston.rho,
                        ),
                        &lev_curr,
                        (&mut a0_y2, &mut a1_y2, &mut a2_y2),
                        (&mut op1d_x, &mut op1d_v),
                        (&mut drift_buf, &mut var_buf, &mut col_in, &mut col_out),
                    );
                    match step_scheme {
                        AdiScheme::CraigSneyd => {
                            for k in 0..n2 {
                                tmp[k] = y0[k] + 0.5 * h * (a0_y2[k] - a0[k]) - th * h * a1[k];
                            }
                        }
                        AdiScheme::ModifiedCraigSneyd => {
                            for k in 0..n2 {
                                let dl =
                                    (a0_y2[k] - a0[k]) + (a1_y2[k] - a1[k]) + (a2_y2[k] - a2[k]);
                                tmp[k] = y0[k] + th * h * (a0_y2[k] - a0[k]) + (0.5 - th) * h * dl
                                    - th * h * a1[k];
                            }
                        }
                        AdiScheme::HundsdorferVerwer => {
                            for k in 0..n2 {
                                let dl =
                                    (a0_y2[k] - a0[k]) + (a1_y2[k] - a1[k]) + (a2_y2[k] - a2[k]);
                                tmp[k] = y0[k] + 0.5 * h * dl - th * h * a1_y2[k];
                            }
                        }
                        AdiScheme::Douglas => unreachable!(),
                    }
                    fp_slv_sweep_x(
                        &tmp,
                        &mut y1,
                        &log_spot_grid,
                        &dx,
                        &v_grid,
                        rate,
                        div,
                        &lev_curr,
                        th * h,
                        &mut op1d_x,
                        &mut drift_buf[..nx],
                        &mut var_buf[..nx],
                        &mut col_in,
                        &mut col_out,
                        &mut c_scratch[..nx],
                    );
                    match step_scheme {
                        AdiScheme::HundsdorferVerwer => {
                            for k in 0..n2 {
                                tmp[k] = y1[k] - th * h * a2_y2[k];
                            }
                        }
                        AdiScheme::CraigSneyd | AdiScheme::ModifiedCraigSneyd => {
                            for k in 0..n2 {
                                tmp[k] = y1[k] - th * h * a2[k];
                            }
                        }
                        AdiScheme::Douglas => unreachable!(),
                    }
                    fp_slv_sweep_z(
                        &tmp,
                        &mut pn,
                        nx,
                        &z_grid,
                        &dz,
                        &v_grid,
                        heston.kappa,
                        heston.theta,
                        mixed_sigma,
                        th * h,
                        &mut op1d_v,
                        &mut drift_buf[..nv],
                        &mut var_buf[..nv],
                        &mut c_scratch[..nv],
                    );
                }
            }
        }

        // Clamp minuscule negative mixed-term ripples in deep tails and rescale total mass to 1.
        let mut mass = 0.0;
        for i in 0..nx {
            for j in 0..nv {
                let val = pn[i * nv + j].max(0.0);
                pn[i * nv + j] = val;
                mass += val * dx[i] * dz[j];
            }
        }
        if mass > 0.0 {
            let inv_m = 1.0 / mass;
            for val in &mut pn {
                *val *= inv_m;
            }
        }
        compute_leverage_from_joint_density(
            &pn,
            &spot_grid,
            &dx,
            &v_grid,
            &dz,
            t_curr,
            exact_ev(t_curr),
            cfg.leverage_prob_eps,
            &local_vol,
            &mut lev_curr,
            &mut cond_var,
            &mut marg_x,
        );
        p.copy_from_slice(&pn);
        leverage_slices.push(lev_curr.clone());
    }

    // Map terminal log-variance density p_xz(T, x_i, z_j) to v-space density p(T, x_i, v_j)
    // preserving cell mass p_{i,j} dx_i dv_j = p_xz_{i,j} dx_i dz_j identically.
    let mut terminal_density = vec![0.0; n2];
    let mut total_mass = 0.0;
    for i in 0..nx {
        for j in 0..nv {
            let pv = p[i * nv + j] * dz[j] / dv[j];
            terminal_density[i * nv + j] = pv;
            total_mass += pv * dx[i] * dv[j];
        }
    }

    Ok(HestonSlvFdmCalibration {
        spot,
        rate,
        div,
        expiry,
        heston: *heston,
        mixing_factor: cfg.mixing_factor,
        times,
        log_spot_grid,
        spot_grid,
        v_grid,
        leverage_slices,
        terminal_density,
        marginal_log_spot_density: marg_x,
        conditional_variance_terminal: cond_var,
        total_mass,
    })
}

#[allow(clippy::too_many_arguments)]
fn apply_fp_slv_general(
    p: &[f64],
    x_nodes: &[f64],
    dx: &[f64],
    z_nodes: &[f64],
    dz: &[f64],
    v_nodes: &[f64],
    params: (f64, f64, f64, f64, f64, f64),
    lev_x: &[f64],
    outs: (&mut [f64], &mut [f64], &mut [f64]),
    ops: (&mut TridiagOp1D<f64>, &mut TridiagOp1D<f64>),
    bufs: (&mut [f64], &mut [f64], &mut [f64], &mut [f64]),
) {
    let (rate, div, kappa, theta, mixed_sigma, rho) = params;
    let (a0, a1, a2) = outs;
    let (op_x, op_v) = ops;
    let (drift_buf, var_buf, col_in, col_out) = bufs;
    let nx = x_nodes.len();
    let nv = z_nodes.len();
    a0.fill(0.0);
    a1.fill(0.0);
    a2.fill(0.0);

    for j in 0..nv {
        let vj = v_nodes[j];
        for i in 0..nx {
            let l2v = lev_x[i] * lev_x[i] * vj;
            var_buf[i] = l2v;
            drift_buf[i] = rate - div - 0.5 * l2v;
            col_in[i] = p[i * nv + j];
        }
        build_conservative_fp_1d(x_nodes, dx, &drift_buf[..nx], &var_buf[..nx], op_x);
        op_x.apply_into(col_in, col_out);
        for i in 0..nx {
            a1[i * nv + j] = col_out[i];
        }
    }

    let kt_m_half = kappa * theta - 0.5 * mixed_sigma * mixed_sigma;
    let s2 = mixed_sigma * mixed_sigma;
    for j in 0..nv {
        let inv_v = 1.0 / v_nodes[j];
        drift_buf[j] = kt_m_half * inv_v - kappa;
        var_buf[j] = s2 * inv_v;
    }
    build_conservative_fp_1d(z_nodes, dz, &drift_buf[..nv], &var_buf[..nv], op_v);
    for i in 0..nx {
        op_v.apply_into(&p[i * nv..(i + 1) * nv], &mut a2[i * nv..(i + 1) * nv]);
    }

    // In (x, z = ln v), d<x, z>_t = rho * mixed_sigma * L(t, e^x) dt (v^{1/2} * v^{-1/2} == 1!).
    let corr_scale = 0.25 * rho * mixed_sigma;
    if corr_scale.abs() > 0.0 {
        for i in 0..nx - 1 {
            for j in 0..nv - 1 {
                let q00 = lev_x[i] * p[i * nv + j];
                let q10 = lev_x[i + 1] * p[(i + 1) * nv + j];
                let q01 = lev_x[i] * p[i * nv + j + 1];
                let q11 = lev_x[i + 1] * p[(i + 1) * nv + j + 1];
                let phi = corr_scale * (q00 + q10 + q01 + q11);
                a0[i * nv + j] += phi / (dx[i] * dz[j]);
                a0[(i + 1) * nv + j] -= phi / (dx[i + 1] * dz[j]);
                a0[i * nv + j + 1] -= phi / (dx[i] * dz[j + 1]);
                a0[(i + 1) * nv + j + 1] += phi / (dx[i + 1] * dz[j + 1]);
            }
        }
    }
}

/// Backward 2D Heston-SLV ADI pricer for European / American vanilla options using
/// a calibrated [`HestonSlvFdmCalibration`] leverage surface (matching QuantLib `FdmHestonOp` + `leverageFct`).
#[allow(clippy::too_many_arguments)]
pub fn price_heston_slv_fdm_vanilla(
    cal: &HestonSlvFdmCalibration,
    strike: f64,
    expiry: f64,
    is_call: bool,
    american: bool,
    nx: usize,
    nv: usize,
    nt: usize,
) -> Result<f64, PdeError> {
    price_heston_slv_fdm_internal(
        cal, strike, expiry, is_call, american, None, None, 0.0, None, nx, nv, nt,
    )
}

/// Backward 2D Heston-SLV ADI pricer for single- or double-barrier options using
/// a calibrated [`HestonSlvFdmCalibration`] leverage surface.
#[allow(clippy::too_many_arguments)]
pub fn price_heston_slv_fdm_barrier(
    cal: &HestonSlvFdmCalibration,
    option: &ql_instruments::BarrierOption,
    expiry: f64,
    nx: usize,
    nv: usize,
    nt: usize,
) -> Result<f64, PdeError> {
    if !expiry.is_finite()
        || expiry < 0.0
        || !option.strike.is_finite()
        || option.strike <= 0.0
        || !option.barrier.is_finite()
        || option.barrier <= 0.0
        || !option.rebate.is_finite()
    {
        return Err(PdeError::InvalidParameters(
            "invalid SLV barrier option inputs",
        ));
    }
    let eps = 1e-12 * option.barrier.max(1.0);
    let is_call = option.option_type.is_call();
    match option.barrier_type {
        ql_instruments::BarrierType::DownAndOut => {
            if cal.spot <= option.barrier + eps {
                return Ok(option.rebate);
            }
            price_heston_slv_fdm_internal(
                cal,
                option.strike,
                expiry,
                is_call,
                false,
                Some(option.barrier),
                None,
                option.rebate,
                None,
                nx,
                nv,
                nt,
            )
        }
        ql_instruments::BarrierType::UpAndOut => {
            if cal.spot >= option.barrier - eps {
                return Ok(option.rebate);
            }
            price_heston_slv_fdm_internal(
                cal,
                option.strike,
                expiry,
                is_call,
                false,
                None,
                Some(option.barrier),
                option.rebate,
                None,
                nx,
                nv,
                nt,
            )
        }
        ql_instruments::BarrierType::DownAndIn => {
            if cal.spot <= option.barrier + eps {
                return price_heston_slv_fdm_vanilla(
                    cal,
                    option.strike,
                    expiry,
                    is_call,
                    false,
                    nx,
                    nv,
                    nt,
                );
            }
            let vanilla = price_heston_slv_fdm_vanilla(
                cal,
                option.strike,
                expiry,
                is_call,
                false,
                nx,
                nv,
                nt,
            )?;
            let do_zero = price_heston_slv_fdm_internal(
                cal,
                option.strike,
                expiry,
                is_call,
                false,
                Some(option.barrier),
                None,
                0.0,
                None,
                nx,
                nv,
                nt,
            )?;
            let rebate_survival = if option.rebate != 0.0 {
                price_heston_slv_fdm_internal(
                    cal,
                    option.strike,
                    expiry,
                    is_call,
                    false,
                    Some(option.barrier),
                    None,
                    0.0,
                    Some(option.rebate),
                    nx,
                    nv,
                    nt,
                )?
            } else {
                0.0
            };
            Ok((vanilla - do_zero).max(0.0) + rebate_survival)
        }
        ql_instruments::BarrierType::UpAndIn => {
            if cal.spot >= option.barrier - eps {
                return price_heston_slv_fdm_vanilla(
                    cal,
                    option.strike,
                    expiry,
                    is_call,
                    false,
                    nx,
                    nv,
                    nt,
                );
            }
            let vanilla = price_heston_slv_fdm_vanilla(
                cal,
                option.strike,
                expiry,
                is_call,
                false,
                nx,
                nv,
                nt,
            )?;
            let uo_zero = price_heston_slv_fdm_internal(
                cal,
                option.strike,
                expiry,
                is_call,
                false,
                None,
                Some(option.barrier),
                0.0,
                None,
                nx,
                nv,
                nt,
            )?;
            let rebate_survival = if option.rebate != 0.0 {
                price_heston_slv_fdm_internal(
                    cal,
                    option.strike,
                    expiry,
                    is_call,
                    false,
                    None,
                    Some(option.barrier),
                    0.0,
                    Some(option.rebate),
                    nx,
                    nv,
                    nt,
                )?
            } else {
                0.0
            };
            Ok((vanilla - uo_zero).max(0.0) + rebate_survival)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn price_heston_slv_fdm_internal(
    cal: &HestonSlvFdmCalibration,
    strike: f64,
    expiry: f64,
    is_call: bool,
    american: bool,
    lower_barrier: Option<f64>,
    upper_barrier: Option<f64>,
    rebate: f64,
    terminal_rebate: Option<f64>,
    nx_in: usize,
    nv_in: usize,
    nt_in: usize,
) -> Result<f64, PdeError> {
    if !strike.is_finite()
        || strike <= 0.0
        || !expiry.is_finite()
        || expiry < 0.0
        || expiry > cal.expiry * (1.0 + 1e-8)
    {
        return Err(PdeError::InvalidParameters(
            "invalid SLV pricing strike or expiry",
        ));
    }
    if nx_in < 11 || nv_in < 7 || nt_in < 2 {
        return Err(PdeError::InvalidGrid);
    }
    if expiry == 0.0 {
        if let Some(tr) = terminal_rebate {
            return Ok(tr);
        }
        return Ok(if is_call {
            (cal.spot - strike).max(0.0)
        } else {
            (strike - cal.spot).max(0.0)
        });
    }

    let nx = nx_in;
    let nv = nv_in;
    let nt = nt_in;
    let p = &cal.heston;
    let mixed_sigma = cal.mixing_factor * p.sigma_v;
    let rate = cal.rate;
    let div = cal.div;

    let focus_x = strike.ln();
    let span_x = (*cal.log_spot_grid.last().unwrap() - cal.log_spot_grid[0]) * 0.5;
    let x_min = lower_barrier.map_or(cal.spot.ln().min(focus_x) - span_x, f64::ln);
    let x_max = upper_barrier.map_or(cal.spot.ln().max(focus_x) + span_x, f64::ln);
    let xg = SinhGrid1D::new(
        nx,
        x_min,
        x_max,
        focus_x.clamp(x_min + 1e-4, x_max - 1e-4),
        0.15,
    );
    let vg = SinhGrid1D::new(
        nv,
        0.0,
        *cal.v_grid.last().unwrap(),
        p.v0.max(0.01),
        (0.12 * p.v0).max(0.005),
    );
    let spot_nodes: Vec<f64> = xg.nodes.iter().map(|&x| x.exp()).collect();

    // Symmetric S-space cell-averaged terminal payoff around strike (zero exp(x) Jensen bias).
    let mut u = vec![0.0; nx * nv];
    let mut intrinsic = vec![0.0; nx];
    for i in 0..nx {
        let s = spot_nodes[i];
        intrinsic[i] = if is_call {
            (s - strike).max(0.0)
        } else {
            (strike - s).max(0.0)
        };
        let pay = if i == 0 && lower_barrier.is_some() || i == nx - 1 && upper_barrier.is_some() {
            rebate
        } else if let Some(tr) = terminal_rebate {
            tr
        } else if i == 0 || i == nx - 1 {
            intrinsic[i]
        } else {
            let hs = (s - spot_nodes[i - 1])
                .min(spot_nodes[i + 1] - s)
                .max(1e-14);
            let sl = s - 0.5 * hs;
            let sr = s + 0.5 * hs;
            if is_call {
                let a = sl.max(strike);
                if sr <= strike {
                    0.0
                } else {
                    (0.5 * (sr + a) - strike) * (sr - a) / hs
                }
            } else {
                let b = sr.min(strike);
                if sl >= strike {
                    0.0
                } else {
                    (strike - 0.5 * (sl + b)) * (b - sl) / hs
                }
            }
        };
        for j in 0..nv {
            u[i * nv + j] = pay;
        }
    }

    // Backward rollback from t = expiry down to t = 0 with Hundsdorfer-Verwer ADI + Rannacher startup.
    let dt_base = expiry / nt as f64;
    let mut step_sizes = Vec::with_capacity(nt + 2);
    step_sizes.push((0.5 * dt_base, true));
    step_sizes.push((0.5 * dt_base, true));
    for _ in 1..nt {
        step_sizes.push((dt_base, false));
    }

    let n2 = nx * nv;
    let mut a0 = vec![0.0; n2];
    let mut a1 = vec![0.0; n2];
    let mut a2 = vec![0.0; n2];
    let mut a0_y2 = vec![0.0; n2];
    let mut a1_y2 = vec![0.0; n2];
    let mut a2_y2 = vec![0.0; n2];
    let mut y0 = vec![0.0; n2];
    let mut tmp = vec![0.0; n2];
    let mut y1 = vec![0.0; n2];
    let mut y2 = vec![0.0; n2];
    let mut lev_slice = vec![1.0; nx];
    let mut op_x = TridiagOp1D::new(nx);
    let mut op_v = TridiagOp1D::new(nv);
    let mut col_rhs = vec![0.0; nx];
    let mut col_sol = vec![0.0; nx];
    let mut c_scratch = vec![0.0; nx.max(nv)];

    let hv_theta = 1.0 - 0.5 * std::f64::consts::SQRT_2;
    let mut t_phys = expiry;

    for &(h, is_rannacher) in &step_sizes {
        let t_next = (t_phys - h).max(0.0);
        let tau_next = expiry - t_next;
        let df_r = (-rate * tau_next).exp();
        let df_q = (-div * tau_next).exp();
        let bc_low = if lower_barrier.is_some() {
            rebate
        } else if let Some(tr) = terminal_rebate {
            tr * df_r
        } else if is_call {
            0.0
        } else if american {
            (strike - spot_nodes[0]).max(0.0)
        } else {
            (strike * df_r - spot_nodes[0] * df_q).max(0.0)
        };
        let bc_high = if upper_barrier.is_some() {
            rebate
        } else if let Some(tr) = terminal_rebate {
            tr * df_r
        } else if is_call {
            (spot_nodes[nx - 1] * df_q - strike * df_r).max(0.0)
        } else {
            0.0
        };

        for i in 0..nx {
            lev_slice[i] = cal.leverage(t_phys, spot_nodes[i]);
        }
        slv_bwd_apply(
            &u,
            &xg,
            &vg,
            rate,
            div,
            p.kappa,
            p.theta,
            mixed_sigma,
            p.rho,
            &lev_slice,
            &mut a0,
            &mut a1,
            &mut a2,
        );

        let th = if is_rannacher { 1.0 } else { hv_theta };
        for k in 0..n2 {
            y0[k] = u[k] + h * (a0[k] + a1[k] + a2[k]);
            tmp[k] = y0[k] - th * h * a1[k];
        }

        for i in 0..nx {
            lev_slice[i] = cal.leverage(t_next, spot_nodes[i]);
        }
        slv_bwd_sweep_x(
            &tmp,
            &mut y1,
            &xg,
            &vg,
            rate,
            div,
            &lev_slice,
            th * h,
            (bc_low, bc_high),
            &mut op_x,
            &mut col_rhs,
            &mut col_sol,
            &mut c_scratch[..nx],
        );
        for k in 0..n2 {
            tmp[k] = y1[k] - th * h * a2[k];
        }
        slv_bwd_sweep_v(
            &tmp,
            &mut y2,
            nx,
            &vg,
            rate,
            p.kappa,
            p.theta,
            mixed_sigma,
            th * h,
            (bc_low, bc_high),
            &mut op_v,
            &mut c_scratch[..nv],
        );

        if is_rannacher {
            u.copy_from_slice(&y2);
        } else {
            slv_bwd_apply(
                &y2,
                &xg,
                &vg,
                rate,
                div,
                p.kappa,
                p.theta,
                mixed_sigma,
                p.rho,
                &lev_slice,
                &mut a0_y2,
                &mut a1_y2,
                &mut a2_y2,
            );
            for k in 0..n2 {
                let dl = (a0_y2[k] - a0[k]) + (a1_y2[k] - a1[k]) + (a2_y2[k] - a2[k]);
                tmp[k] = y0[k] + 0.5 * h * dl - th * h * a1_y2[k];
            }
            slv_bwd_sweep_x(
                &tmp,
                &mut y1,
                &xg,
                &vg,
                rate,
                div,
                &lev_slice,
                th * h,
                (bc_low, bc_high),
                &mut op_x,
                &mut col_rhs,
                &mut col_sol,
                &mut c_scratch[..nx],
            );
            for k in 0..n2 {
                tmp[k] = y1[k] - th * h * a2_y2[k];
            }
            slv_bwd_sweep_v(
                &tmp,
                &mut u,
                nx,
                &vg,
                rate,
                p.kappa,
                p.theta,
                mixed_sigma,
                th * h,
                (bc_low, bc_high),
                &mut op_v,
                &mut c_scratch[..nv],
            );
        }

        if american {
            for i in 1..nx - 1 {
                let ex = intrinsic[i];
                for j in 0..nv {
                    u[i * nv + j] = u[i * nv + j].max(ex);
                }
            }
        }
        t_phys = t_next;
    }

    Ok(interp_quadratic_2d(
        &xg.nodes,
        &vg.nodes,
        &u,
        cal.spot.ln(),
        p.v0,
    ))
}

#[allow(clippy::too_many_arguments)]
fn slv_bwd_apply(
    u: &[f64],
    xg: &SinhGrid1D,
    vg: &SinhGrid1D,
    rate: f64,
    div: f64,
    kappa: f64,
    theta: f64,
    mixed_sigma: f64,
    rho: f64,
    lev_x: &[f64],
    a0: &mut [f64],
    a1: &mut [f64],
    a2: &mut [f64],
) {
    let nx = xg.nodes.len();
    let nv = vg.nodes.len();
    a0.fill(0.0);
    a1.fill(0.0);
    a2.fill(0.0);
    let half_r = 0.5 * rate;
    let half_sv2 = 0.5 * mixed_sigma * mixed_sigma;
    let rho_sv = rho * mixed_sigma;

    for i in 1..nx - 1 {
        let l_i = lev_x[i];
        let l2 = l_i * l_i;
        let xa = [xg.first_minus[i], xg.first_zero[i], xg.first_plus[i]];
        for j in 0..nv {
            let id = i * nv + j;
            let v = vg.nodes[j];
            let eff_v = l2 * v;
            let mu_x = rate - div - 0.5 * eff_v;
            a1[id] = (mu_x * xg.first_minus[i] + 0.5 * eff_v * xg.second_minus[i])
                * u[(i - 1) * nv + j]
                + (mu_x * xg.first_zero[i] + 0.5 * eff_v * xg.second_zero[i] - half_r) * u[id]
                + (mu_x * xg.first_plus[i] + 0.5 * eff_v * xg.second_plus[i]) * u[(i + 1) * nv + j];

            if j == 0 {
                let dv0 = vg.nodes[1] - vg.nodes[0];
                a2[id] = kappa * (theta - v) * (u[i * nv + 1] - u[id]) / dv0 - half_r * u[id];
            } else if j == nv - 1 {
                let dvm = vg.nodes[nv - 1] - vg.nodes[nv - 2];
                let mu_v = kappa * (theta - v);
                if mu_v < 0.0 {
                    a2[id] = mu_v * (u[id] - u[i * nv + nv - 2]) / dvm - half_r * u[id];
                } else {
                    a2[id] = -half_r * u[id];
                }
            } else {
                let mu_v = kappa * (theta - v);
                let diff_v = half_sv2 * v;
                a2[id] = (mu_v * vg.first_minus[j] + diff_v * vg.second_minus[j])
                    * u[i * nv + j - 1]
                    + (mu_v * vg.first_zero[j] + diff_v * vg.second_zero[j] - half_r) * u[id]
                    + (mu_v * vg.first_plus[j] + diff_v * vg.second_plus[j]) * u[i * nv + j + 1];
            }

            if j > 0 && j < nv - 1 {
                let va = [vg.first_minus[j], vg.first_zero[j], vg.first_plus[j]];
                let cross = rho_sv * l_i * v;
                for (di, &wx) in xa.iter().enumerate() {
                    for (dj, &wv) in va.iter().enumerate() {
                        a0[id] += cross * wx * wv * u[(i + di - 1) * nv + j + dj - 1];
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn slv_bwd_sweep_x(
    rhs: &[f64],
    out: &mut [f64],
    xg: &SinhGrid1D,
    vg: &SinhGrid1D,
    rate: f64,
    div: f64,
    lev_x: &[f64],
    s: f64,
    bc: (f64, f64),
    op_x: &mut TridiagOp1D<f64>,
    col_rhs: &mut [f64],
    col_sol: &mut [f64],
    c_scratch: &mut [f64],
) {
    let nx = xg.nodes.len();
    let nv = vg.nodes.len();
    let half_r = 0.5 * rate;
    let y1_bc0 = bc.0 * (1.0 + s * half_r);
    let y1_bc1 = bc.1 * (1.0 + s * half_r);
    for j in 0..nv {
        let v = vg.nodes[j];
        op_x.lower[0] = 0.0;
        op_x.diag[0] = 0.0;
        op_x.upper[0] = 0.0;
        col_rhs[0] = y1_bc0;
        for i in 1..nx - 1 {
            let eff_v = lev_x[i] * lev_x[i] * v;
            let mu_x = rate - div - 0.5 * eff_v;
            op_x.lower[i] = mu_x * xg.first_minus[i] + 0.5 * eff_v * xg.second_minus[i];
            op_x.diag[i] = mu_x * xg.first_zero[i] + 0.5 * eff_v * xg.second_zero[i] - half_r;
            op_x.upper[i] = mu_x * xg.first_plus[i] + 0.5 * eff_v * xg.second_plus[i];
            col_rhs[i] = rhs[i * nv + j];
        }
        op_x.lower[nx - 1] = 0.0;
        op_x.diag[nx - 1] = 0.0;
        op_x.upper[nx - 1] = 0.0;
        col_rhs[nx - 1] = y1_bc1;
        op_x.solve_implicit(col_rhs, s, false, col_sol, c_scratch);
        for i in 0..nx {
            out[i * nv + j] = col_sol[i];
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn slv_bwd_sweep_v(
    rhs: &[f64],
    out: &mut [f64],
    nx: usize,
    vg: &SinhGrid1D,
    rate: f64,
    kappa: f64,
    theta: f64,
    mixed_sigma: f64,
    s: f64,
    bc: (f64, f64),
    op_v: &mut TridiagOp1D<f64>,
    c_scratch: &mut [f64],
) {
    let nv = vg.nodes.len();
    let half_r = 0.5 * rate;
    let half_sv2 = 0.5 * mixed_sigma * mixed_sigma;
    for j in 0..nv {
        out[j] = bc.0;
        out[(nx - 1) * nv + j] = bc.1;
    }
    let dv0 = vg.nodes[1] - vg.nodes[0];
    op_v.lower[0] = 0.0;
    op_v.diag[0] = -kappa * (theta - vg.nodes[0]) / dv0 - half_r;
    op_v.upper[0] = kappa * (theta - vg.nodes[0]) / dv0;
    for j in 1..nv - 1 {
        let v = vg.nodes[j];
        let mu_v = kappa * (theta - v);
        let diff_v = half_sv2 * v;
        op_v.lower[j] = mu_v * vg.first_minus[j] + diff_v * vg.second_minus[j];
        op_v.diag[j] = mu_v * vg.first_zero[j] + diff_v * vg.second_zero[j] - half_r;
        op_v.upper[j] = mu_v * vg.first_plus[j] + diff_v * vg.second_plus[j];
    }
    let dvm = vg.nodes[nv - 1] - vg.nodes[nv - 2];
    let mu_top = kappa * (theta - vg.nodes[nv - 1]);
    if mu_top < 0.0 {
        op_v.lower[nv - 1] = -mu_top / dvm;
        op_v.diag[nv - 1] = mu_top / dvm - half_r;
    } else {
        op_v.lower[nv - 1] = 0.0;
        op_v.diag[nv - 1] = -half_r;
    }
    op_v.upper[nv - 1] = 0.0;

    for i in 1..nx - 1 {
        op_v.solve_implicit(
            &rhs[i * nv..(i + 1) * nv],
            s,
            false,
            &mut out[i * nv..(i + 1) * nv],
            c_scratch,
        );
    }
}

pub(crate) fn interp_quadratic_2d(
    x_nodes: &[f64],
    y_nodes: &[f64],
    u: &[f64],
    x: f64,
    y: f64,
) -> f64 {
    let nx = x_nodes.len();
    let ny = y_nodes.len();
    let ix = x_nodes.partition_point(|&nd| nd < x).clamp(1, nx - 2);
    let xm = x_nodes[ix - 1];
    let x0 = x_nodes[ix];
    let xp = x_nodes[ix + 1];
    let lx_m = (x - x0) * (x - xp) / ((xm - x0) * (xm - xp));
    let lx_0 = (x - xm) * (x - xp) / ((x0 - xm) * (x0 - xp));
    let lx_p = (x - xm) * (x - x0) / ((xp - xm) * (xp - x0));

    if ny < 3 {
        let jy = y_nodes
            .partition_point(|&nd| nd < y)
            .saturating_sub(1)
            .min(ny.saturating_sub(2));
        let wy = if ny > 1 && y_nodes[jy + 1] > y_nodes[jy] {
            ((y - y_nodes[jy]) / (y_nodes[jy + 1] - y_nodes[jy])).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let v0 =
            lx_m * u[(ix - 1) * ny + jy] + lx_0 * u[ix * ny + jy] + lx_p * u[(ix + 1) * ny + jy];
        if ny == 1 {
            return v0;
        }
        let v1 = lx_m * u[(ix - 1) * ny + jy + 1]
            + lx_0 * u[ix * ny + jy + 1]
            + lx_p * u[(ix + 1) * ny + jy + 1];
        return (1.0 - wy) * v0 + wy * v1;
    }

    let jy = y_nodes.partition_point(|&nd| nd < y).clamp(1, ny - 2);
    let ym = y_nodes[jy - 1];
    let y0 = y_nodes[jy];
    let yp = y_nodes[jy + 1];
    let ly_m = (y - y0) * (y - yp) / ((ym - y0) * (ym - yp));
    let ly_0 = (y - ym) * (y - yp) / ((y0 - ym) * (y0 - yp));
    let ly_p = (y - ym) * (y - y0) / ((yp - ym) * (yp - y0));

    let mut row_vals = [0.0; 3];
    for (q, rv) in row_vals.iter_mut().enumerate() {
        let jj = jy + q - 1;
        *rv = lx_m * u[(ix - 1) * ny + jj] + lx_0 * u[ix * ny + jj] + lx_p * u[(ix + 1) * ny + jj];
    }
    ly_m * row_vals[0] + ly_0 * row_vals[1] + ly_p * row_vals[2]
}
