//! Exact Fourier-radial and damped-wing valuation for 1 or 2 unfinished
//! stochastic Heston sampled squared-log returns alongside arbitrary booked history.
use super::{E, Result, VarianceTransformOptions, checked, w};
use ql_ad::{Real, ScaledJetCoeff as Wide, TapeScope, sum_products};
use ql_math::quadrature::gauss_legendre;
use ql_math::scaled_math::scaled_exp;
use ql_models::{Complex, HestonJointLogReturnCf};
use std::f64::consts::{EULER_GAMMA, FRAC_1_SQRT_2, PI};
use std::sync::LazyLock;

#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    (s, (a - (s - v)) + (b - v))
}

#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    (p, a.mul_add(b, -p))
}

#[inline]
fn dd_add(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let (s, e) = two_sum(a.0, b.0);
    two_sum(s, e + a.1 + b.1)
}

#[inline]
fn dd_mul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let (p, e) = two_prod(a.0, b.0);
    two_sum(p, a.0.mul_add(b.1, a.1.mul_add(b.0, e)))
}

#[inline]
fn dd_div_f64(a: (f64, f64), b: f64) -> (f64, f64) {
    let q0 = a.0 / b;
    let (p, e) = two_prod(q0, b);
    let rem = (a.0 - p) - e + a.1;
    two_sum(q0, rem / b)
}

fn bessel_jn_dd(n: usize, x: f64) -> f64 {
    let h = (0.5 * x, 0.0);
    let h2 = dd_mul(h, h);
    let neg_y = (-h2.0, -h2.1);
    let init = match n {
        0 => 1.0,
        1 => 1.0,
        2 => 0.5,
        _ => unreachable!(),
    };
    let mut term = (init, 0.0);
    let mut sum = term;
    for k in 1..=54_usize {
        term = dd_div_f64(dd_mul(term, neg_y), (k * (n + k)) as f64);
        sum = dd_add(sum, term);
        if k >= 6 && term.0.abs() <= 1e-34 * sum.0.abs() {
            break;
        }
    }
    let scaled = match n {
        0 => sum,
        1 => dd_mul(sum, h),
        2 => dd_mul(sum, h2),
        _ => unreachable!(),
    };
    scaled.0 + scaled.1
}

#[inline]
fn hankel_pq(mu: f64, z: f64) -> (f64, f64) {
    let mut p = 1.0;
    let mut q = 0.0;
    let mut a = 1.0;
    for m in 0..14_usize {
        let k1 = (2 * m + 1) as f64;
        let odd1 = 2.0 * k1 - 1.0;
        let k2 = (2 * m + 2) as f64;
        let odd2 = 2.0 * k2 - 1.0;
        let a_odd = a * (mu - odd1 * odd1) * z / k1;
        let a_even = a_odd * (mu - odd2 * odd2) * z / k2;
        if m.is_multiple_of(2) {
            q += a_odd;
            p -= a_even;
        } else {
            q -= a_odd;
            p += a_even;
        }
        a = a_even;
        if a_odd.abs() + a_even.abs() < 1e-17 {
            break;
        }
    }
    (p, q)
}

/// Simultaneous Bessel `(J_0(x), J_1(x), J_2(x))` for `x >= 0.0`.
pub(super) fn bessel_j012(x: f64) -> (f64, f64, f64) {
    if x == 0.0 {
        return (1.0, 0.0, 0.0);
    }
    if x <= 16.0 {
        return (bessel_jn_dd(0, x), bessel_jn_dd(1, x), bessel_jn_dd(2, x));
    }
    let z = 1.0 / (8.0 * x);
    let (sx, cx) = x.sin_cos();
    let c0 = FRAC_1_SQRT_2 * (cx + sx);
    let s0 = FRAC_1_SQRT_2 * (sx - cx);
    let amp = (2.0 / (PI * x)).sqrt();
    let (p0, q0) = hankel_pq(0.0, z);
    let (p1, q1) = hankel_pq(4.0, z);
    let (p2, q2) = hankel_pq(16.0, z);
    (
        amp * (p0 * c0 - q0 * s0),
        amp * (p1 * s0 + q1 * c0),
        amp * (-p2 * c0 + q2 * s0),
    )
}

#[inline]
fn active_ad<T: Real>(x: T) -> bool {
    x.has_nonzero_derivative_lanes()
}

#[inline]
fn lift1<T: Real>(x: T, val: f64, d1: f64, d2: f64) -> T {
    if !active_ad(x) {
        return T::from_f64(val);
    }
    T::lift_jet2_fn(&[x], val, |_| w(d1), |_, _| w(d2))
}

#[inline]
fn k1_minus_inv_f64(t: f64) -> f64 {
    if t < 1e-4 {
        let ln_half = (0.5 * t).ln() + EULER_GAMMA;
        let t2 = t * t;
        0.5 * t * (ln_half - 0.5) + (t * t2 / 16.0) * (ln_half - 1.25)
    } else {
        ql_math::modified_bessel_k(1.0, t) - 1.0 / t
    }
}

#[inline]
fn x_k1_f64(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else if x < 1e-6 {
        let ln_half = (0.5 * x).ln() + EULER_GAMMA;
        let x2 = x * x;
        1.0 + 0.5 * x2 * (ln_half - 0.5) + (x2 * x2 / 16.0) * (ln_half - 1.25)
    } else {
        x * ql_math::modified_bessel_k(1.0, x)
    }
}

fn x_k1_real<T: Real>(x: T) -> T {
    let xv = x.val();
    if xv <= 1e-6 {
        if xv == 0.0 {
            return T::one();
        }
        let ln_half = (x * 0.5).ln() + EULER_GAMMA;
        let x2 = x * x;
        T::one() + x2 * (ln_half - 0.5) * 0.5 + x2 * x2 * (ln_half - 1.25) / 16.0
    } else {
        x * ql_math::modified_bessel_k(1.0, x)
    }
}

/// Tail integral `(2 * a / pi) * \int_{a * u_cut}^\infty K_1(t) / t dt` for `a > 0, u_cut > 0`,
/// with exact closed-form first and second derivatives wrt `a`.
fn k1_tail_integral<T: Real>(a: T, u_cut: f64) -> Result<T> {
    let av = a.val();
    let x = av * u_cut;
    if !x.is_finite() || av <= 0.0 || u_cut <= 0.0 {
        return Err(E::Numerical);
    }
    if x > 700.0 {
        return Ok(T::zero());
    }
    let gl32 = gauss_legendre(32);
    // Compute I_high(m) = \int_m^\infty K_1(t) / t dt for m = x.max(2.0)
    let m = x.max(2.0);
    let mut i_high = 0.0_f64;
    for (&node, &wt) in gl32.nodes().iter().zip(gl32.weights()) {
        let om = 1.0 - node;
        if om <= 1e-15 {
            continue;
        }
        let y = 6.0 * (1.0 + node) / om;
        let jac = 12.0 / (om * om);
        let t = m + y;
        let k1_t = ql_math::modified_bessel_k(1.0, t);
        i_high += wt * jac * k1_t / t;
    }

    let (val, d1, d2) = if x >= 2.0 {
        let i_x = i_high;
        let k1_x = ql_math::modified_bessel_k(1.0, x);
        let k0_x = ql_math::modified_bessel_k(0.0, x);
        (
            (2.0 / PI) * av * i_x,
            (2.0 / PI) * (i_x - k1_x),
            (2.0 * u_cut / PI) * k0_x,
        )
    } else {
        // On [x, 2], \int_x^2 K_1(t)/t dt = (1/x - 1/2) + \int_{\sqrt{x}}^{\sqrt{2}} 2 (K_1(s^2) - s^{-2}) / s ds
        let lo_s = x.sqrt();
        let hi_s = 2.0_f64.sqrt();
        let mid_s = 0.5 * (lo_s + hi_s);
        let half_s = 0.5 * (hi_s - lo_s);
        let mut reg = 0.0_f64;
        for (&node, &wt) in gl32.nodes().iter().zip(gl32.weights()) {
            let s = mid_s + half_s * node;
            let t = s * s;
            reg += wt * half_s * 2.0 * k1_minus_inv_f64(t) / s;
        }
        let c_reg = i_high - 0.5 + reg;
        // a * I(a * u_cut) = 1 / u_cut + a * c_reg (free of 1/x overflow!)
        let val = (2.0 / PI) * (1.0 / u_cut + av * c_reg);
        // I(x) - K_1(x) = c_reg - (K_1(x) - 1/x) (free of 1/x - 1/x cancellation!)
        let d1 = (2.0 / PI) * (c_reg - k1_minus_inv_f64(x));
        let k0_x = if x < 1e-6 {
            -((0.5 * x).ln() + EULER_GAMMA)
        } else {
            ql_math::modified_bessel_k(0.0, x)
        };
        let d2 = (2.0 * u_cut / PI) * k0_x;
        (val, d1, d2)
    };
    checked(lift1(a, val, d1, d2))
}

struct PanelBasis12 {
    nodes: [f64; 12],
    weights: [f64; 12],
    bary: [f64; 12],
    p10: [f64; 12],
    p11: [f64; 12],
}

fn legendre_p(n: usize, x: f64) -> f64 {
    let mut p0 = 1.0;
    let mut p1 = x;
    for k in 2..=n {
        let p2 = ((2 * k - 1) as f64 * x * p1 - (k - 1) as f64 * p0) / k as f64;
        p0 = p1;
        p1 = p2;
    }
    p1
}

static BASIS_12: LazyLock<PanelBasis12> = LazyLock::new(|| {
    let gl = gauss_legendre(12);
    let mut nodes = [0.0; 12];
    let mut weights = [0.0; 12];
    let mut bary = [0.0; 12];
    let mut p10 = [0.0; 12];
    let mut p11 = [0.0; 12];
    nodes.copy_from_slice(gl.nodes());
    weights.copy_from_slice(gl.weights());
    for j in 0..12_usize {
        let sign = if j.is_multiple_of(2) { 1.0 } else { -1.0 };
        bary[j] = sign * ((1.0 - nodes[j] * nodes[j]) * weights[j]).sqrt();
        p10[j] = legendre_p(10, nodes[j]);
        p11[j] = legendre_p(11, nodes[j]);
    }
    PanelBasis12 {
        nodes,
        weights,
        bary,
        p10,
        p11,
    }
});

impl PanelBasis12 {
    #[inline]
    fn lagrange_at(&self, x: f64) -> [f64; 12] {
        let mut out = [0.0; 12];
        for j in 0..12 {
            if (x - self.nodes[j]).abs() < 1e-14 {
                out[j] = 1.0;
                return out;
            }
        }
        let mut sum = 0.0;
        for j in 0..12 {
            let wj = self.bary[j] / (x - self.nodes[j]);
            out[j] = wj;
            sum += wj;
        }
        let inv = 1.0 / sum;
        for v in &mut out {
            *v *= inv;
        }
        out
    }

    #[inline]
    fn trailing_modes(&self, vals: &[f64; 12]) -> f64 {
        let mut s10 = 0.0;
        let mut s11 = 0.0;
        for j in 0..12 {
            s10 += self.weights[j] * self.p10[j] * vals[j];
            s11 += self.weights[j] * self.p11[j] * vals[j];
        }
        2.3 * (s10.abs() + s11.abs())
    }
}

struct RadialPanel<T> {
    u_lo: f64,
    u_hi: f64,
    re_vals: [T; 12],
    omb_u2_vals: [T; 12],
    max_abs_re: f64,
    ang_err_re: f64,
}

pub(super) struct SampledHestonLaw<T: Real> {
    pub cf: HestonJointLogReturnCf<T>,
    pub raw_ey2: Vec<T>,
    pub has_zero_slot_variance: bool,
}

pub(super) struct SampledHestonEngine<'a, T: Real> {
    law: &'a SampledHestonLaw<T>,
    g: f64,
    opt: VarianceTransformOptions,
    atom: Option<T>,
    s_cont: T,
    elliptic: (f64, f64),
    has_param_ad: bool,
    has_strike_ad: bool,
    r_hint: f64,
    panels: Vec<RadialPanel<T>>,
    next_width: f64,
    pub used: usize,
}

impl<'a, T: Real> SampledHestonEngine<'a, T> {
    pub fn new(
        law: &'a SampledHestonLaw<T>,
        g: Wide,
        r_hint: f64,
        has_strike_ad: bool,
        opt: VarianceTransformOptions,
    ) -> Result<Self> {
        let dim = law.cf.dimension();
        let g = g.to_f64();
        if (dim != 1 && dim != 2) || !g.is_finite() || g <= 0.0 {
            return Err(E::Numerical);
        }
        if law.cf.active_absorbing_birth() || law.has_zero_slot_variance {
            return Err(E::BoundaryRisk);
        }
        let atom = match law.cf.joint_zero_variance_atom() {
            Some(p) => Some(checked(p)?),
            None => None,
        };
        let s_cont = match atom {
            Some(p) => checked(T::one() - p)?,
            None => T::one(),
        };
        let elliptic = if dim == 2 {
            let s1 = law.raw_ey2[0].val().max(1e-30).sqrt();
            let s2 = law.raw_ey2[1].val().max(1e-30).sqrt();
            (s1, s2)
        } else {
            (1.0, 1.0)
        };
        let has_param_ad = law.raw_ey2.iter().any(|x| active_ad(*x))
            || law.cf.shifts().iter().any(|x| active_ad(*x));
        let q0: f64 = law.raw_ey2.iter().map(|x| x.val().max(0.0)).sum();
        let shift_max = law
            .cf
            .shifts()
            .iter()
            .map(|s| s.val().abs())
            .fold(0.0_f64, f64::max);
        let y_scale = q0.sqrt().max(shift_max).max(1e-3);
        let init_width = (1.8 / y_scale).clamp(0.5, 8.0);
        Ok(Self {
            law,
            g,
            opt,
            atom,
            s_cont,
            elliptic,
            has_param_ad,
            has_strike_ad,
            r_hint: if r_hint.is_finite() && r_hint > 0.0 {
                r_hint
            } else {
                0.0
            },
            panels: Vec::new(),
            next_width: init_width,
            used: 0,
        })
    }

    #[inline]
    fn eval_ln_cf_1d(
        &mut self,
        cf: &HestonJointLogReturnCf<T>,
        z: Complex<T>,
    ) -> Result<Complex<T>> {
        if self.used >= self.opt.max_evaluations {
            return Err(E::WorkLimit);
        }
        self.used += 1;
        let v = cf.ln_char_func(&[z]);
        checked(v.re)?;
        checked(v.im)?;
        Ok(v)
    }

    #[inline]
    fn eval_ln_cf_2d(&mut self, z1: Complex<T>, z2: Complex<T>) -> Result<Complex<T>> {
        if self.used >= self.opt.max_evaluations {
            return Err(E::WorkLimit);
        }
        self.used += 1;
        let v = self.law.cf.ln_char_func(&[z1, z2]);
        checked(v.re)?;
        checked(v.im)?;
        Ok(v)
    }

    /// Evaluate continuous `(Re phi_cont, (s_cont - Re phi_cont) / u^2)` at a single point.
    #[inline]
    fn cont_point(&self, ln_phi: Complex<T>, phase_atom: Option<T>, u: f64) -> Result<(T, T)> {
        let exp_re = ln_phi.re.exp();
        let half_im = ln_phi.im * 0.5;
        let sin_half = half_im.sin();
        let re_full = checked(exp_re * ln_phi.im.cos())?;
        let one_minus_full = checked(-ln_phi.re.exp_m1() + exp_re * (sin_half * sin_half * 2.0))?;
        let u2 = u * u;
        if let (Some(p), Some(ph)) = (self.atom, phase_atom) {
            let re_cont = checked(re_full - p * ph.cos())?;
            let sh = (ph * 0.5).sin();
            let s_minus_cont = checked(one_minus_full - p * (sh * sh * 2.0))?;
            Ok((re_cont, checked(s_minus_cont / u2)?))
        } else {
            Ok((re_full, checked(one_minus_full / u2)?))
        }
    }

    fn eval_node_1d(&mut self, u: f64) -> Result<(T, T)> {
        let ln_phi = self.eval_ln_cf_1d(&self.law.cf, Complex::from_f64(u, 0.0))?;
        let ph = self.atom.map(|_| self.law.cf.shifts()[0] * u);
        self.cont_point(ln_phi, ph, u)
    }

    fn eval_angular_rule_2d(&mut self, u: f64, n_theta: usize, delta: f64) -> Result<(T, T)> {
        let (raw_s1, raw_s2) = self.elliptic;
        let base_ratio = raw_s1 / raw_s2;
        let (s1, s2, isotropic) = if (0.67..=1.5).contains(&base_ratio) {
            (1.0, 1.0, true)
        } else {
            (base_ratio.clamp(1.0 / 24.0, 24.0), 1.0, false)
        };
        let shifts = self.law.cf.shifts();
        let mut sum_re = T::zero();
        let mut sum_omb = T::zero();
        let inv_n = 1.0 / (n_theta as f64);
        for k in 0..n_theta {
            let psi = ((k as f64) + delta) * PI * inv_n;
            let (sp, cp) = psi.sin_cos();
            let (ct, st, jac) = if isotropic {
                (cp, sp, 1.0)
            } else {
                let d2 = (s2 * cp) * (s2 * cp) + (s1 * sp) * (s1 * sp);
                let d = d2.sqrt();
                (s2 * cp / d, s1 * sp / d, (s1 * s2) / d2)
            };
            let u1 = u * ct;
            let u2 = u * st;
            let ln_phi =
                self.eval_ln_cf_2d(Complex::from_f64(u1, 0.0), Complex::from_f64(u2, 0.0))?;
            let ph = self.atom.map(|_| shifts[0] * u1 + shifts[1] * u2);
            let (re_c, omb_c) = self.cont_point(ln_phi, ph, u)?;
            sum_re += re_c * jac;
            sum_omb += omb_c * jac;
        }
        Ok((checked(sum_re * inv_n)?, checked(sum_omb * inv_n)?))
    }

    fn eval_node_2d(&mut self, u: f64, wu: f64, r_env: f64, node_tol: f64) -> Result<(T, T, f64)> {
        let z = r_env * u;
        let bessel_env = (0.25 * z).min((2.0 / (PI * z.max(1e-9))).sqrt());
        let mut env_re = self.g * 2.0 * r_env * r_env * bessel_env / u;
        if self.has_strike_ad {
            let sq = (2.0 / (PI * z.max(1e-9))).sqrt().min(1.0);
            env_re = env_re.max(r_env * sq * 1e-2);
            if T::needs_second_order() {
                env_re = env_re.max(u * sq / (2.0 * self.g) * 1e-4);
            }
        }
        let env_omb = self.g.sqrt() / (1.0 + 0.05 * u);

        let mut n = if self.has_param_ad { 8_usize } else { 4_usize };
        let (mut t_re, mut t_omb) = self.eval_angular_rule_2d(u, n, 0.0)?;
        let mut prev_re_diff: Option<f64> = None;
        let mut prev_omb_diff: Option<f64> = None;
        loop {
            let (m_re, m_omb) = self.eval_angular_rule_2d(u, n, 0.5)?;
            let b_re = checked((t_re + m_re) * 0.5)?;
            let b_omb = checked((t_omb + m_omb) * 0.5)?;
            let d_re = 0.5 * (t_re.val() - m_re.val()).abs();
            let d_omb = 0.5 * (t_omb.val() - m_omb.val()).abs();
            let est_re = if let Some(prev) = prev_re_diff
                && n >= 16
                && d_re < 1e-5
                && prev < 1e-3
                && d_re < 0.2 * prev
            {
                d_re * 0.1
            } else {
                d_re.max(prev_re_diff.map_or(0.0, |p| p * 1e-3))
            };
            let est_omb = if let Some(prev) = prev_omb_diff
                && n >= 16
                && d_omb < 1e-5
                && prev < 1e-3
                && d_omb < 0.2 * prev
            {
                d_omb * 0.1
            } else {
                d_omb.max(prev_omb_diff.map_or(0.0, |p| p * 1e-3))
            };
            let weighted_re = est_re * wu * env_re;
            let weighted_omb = est_omb * wu * env_omb;
            if weighted_re <= node_tol && weighted_omb <= node_tol {
                return Ok((b_re, b_omb, est_re * wu));
            }
            if n >= 4096 {
                return Err(E::Numerical);
            }
            prev_re_diff = Some(d_re);
            prev_omb_diff = Some(d_omb);
            t_re = b_re;
            t_omb = b_omb;
            n *= 2;
        }
    }

    fn build_panel(
        &mut self,
        u_lo: f64,
        u_hi: f64,
        r_env: f64,
        tol: f64,
        depth: usize,
    ) -> Result<()> {
        let basis = &*BASIS_12;
        let width = u_hi - u_lo;
        let mid = 0.5 * (u_lo + u_hi);
        let half = 0.5 * width;
        let mut re_vals = [T::zero(); 12];
        let mut omb_u2_vals = [T::zero(); 12];
        let mut re_f64 = [0.0; 12];
        let mut omb_f64 = [0.0; 12];
        let mut max_abs_re = 0.0_f64;
        let mut ang_err_re = 0.0_f64;
        let dim = self.law.cf.dimension();
        let node_tol = (tol * 0.015).max(1e-16);

        for j in 0..12 {
            let u = mid + half * basis.nodes[j];
            let wu = half * basis.weights[j];
            let (re_v, omb_v, er) = if dim == 1 {
                let (r, o) = self.eval_node_1d(u)?;
                (r, o, 0.0)
            } else {
                self.eval_node_2d(u, wu, r_env, node_tol)?
            };
            re_vals[j] = re_v;
            omb_u2_vals[j] = omb_v;
            re_f64[j] = re_v.val();
            omb_f64[j] = omb_v.val();
            max_abs_re = max_abs_re.max(re_v.val().abs());
            ang_err_re += er;
        }

        let u_mid_eff = mid.max(1e-6);
        let z_mid = r_env * u_mid_eff;
        let ker_scale = if dim == 1 {
            self.g
                * (4.0 / PI)
                * (r_env * r_env * r_env / 3.0).min((1.0 + z_mid) / u_mid_eff.powi(3))
        } else {
            let b_env = (0.25 * z_mid).min((2.0 / (PI * z_mid.max(1e-9))).sqrt());
            self.g * 2.0 * r_env * r_env * b_env / u_mid_eff
        };
        let mode_re = basis.trailing_modes(&re_f64) * (0.5 * width) * ker_scale;
        let mode_omb = basis.trailing_modes(&omb_f64) * (0.5 * width) * self.g.sqrt();
        let ang_floor_re = 8.0 * ang_err_re * ker_scale;
        if ((mode_re > (tol * 0.15).max(ang_floor_re)) || mode_omb > tol * 0.15)
            && depth < 4
            && width > 1e-4 * (1.0 + u_lo)
        {
            self.build_panel(u_lo, mid, r_env, tol, depth + 1)?;
            self.build_panel(mid, u_hi, r_env, tol, depth + 1)?;
            return Ok(());
        }

        self.panels.push(RadialPanel {
            u_lo,
            u_hi,
            re_vals,
            omb_u2_vals,
            max_abs_re,
            ang_err_re,
        });
        Ok(())
    }

    fn extend_panels_until(
        &mut self,
        r_env: f64,
        tol: f64,
        tail_done: impl Fn(&RadialPanel<T>, usize) -> bool,
    ) -> Result<f64> {
        let q0: f64 = self.law.raw_ey2.iter().map(|x| x.val().max(0.0)).sum();
        let r_ref = r_env.max(self.r_hint).max(q0.sqrt()).max(0.05);
        let shifts = self.law.cf.shifts();
        let active_max_du = |u_lo: f64| -> f64 {
            let mut sh = 0.0_f64;
            let mut min_s_idx = 0_usize;
            let mut min_s = f64::INFINITY;
            for (j, &s_j) in shifts.iter().enumerate() {
                let sd_j = self.law.raw_ey2[j].val().max(1e-30).sqrt();
                if sd_j < min_s {
                    min_s = sd_j;
                    min_s_idx = j;
                }
                if u_lo * sd_j < 35.0 {
                    sh = sh.max(s_j.val().abs());
                }
            }
            sh = sh.max(shifts[min_s_idx].val().abs());
            if sh > 1e-6 { 5.5 / sh } else { f64::INFINITY }
        };

        let mut consecutive_ok = 0_usize;
        for (idx, p) in self.panels.iter().enumerate() {
            if tail_done(p, idx) {
                consecutive_ok += 1;
            } else {
                consecutive_ok = 0;
            }
        }
        if self.panels.len() >= 4 && consecutive_ok >= 2 {
            return Ok(self.panels.last().unwrap().u_hi);
        }

        loop {
            let u_lo = self.panels.last().map_or(0.0, |p| p.u_hi);
            let max_du = active_max_du(u_lo);
            let width = self.next_width.min(max_du);
            let u_hi = u_lo + width;
            if !u_hi.is_finite() {
                return Err(E::Numerical);
            }
            let prev_len = self.panels.len();
            self.build_panel(u_lo, u_hi, r_ref, tol, 0)?;
            self.next_width = (self.next_width * 1.4).min(active_max_du(u_hi));
            for (idx, panel) in self.panels.iter().enumerate().skip(prev_len) {
                if tail_done(panel, idx) {
                    consecutive_ok += 1;
                } else {
                    consecutive_ok = 0;
                }
            }
            if self.panels.len() >= 4 && consecutive_ok >= 2 {
                return Ok(self.panels.last().unwrap().u_hi);
            }
        }
    }

    pub fn volatility(&mut self, mean: T, known_ann: T) -> Result<(T, T)> {
        if mean.val() < 0.0 || known_ann.val() < 0.0 {
            return Err(E::Numerical);
        }
        if mean.val() == 0.0 {
            if active_ad(mean) {
                return Err(E::BoundaryRisk);
            }
            return Ok((T::zero(), T::zero()));
        }
        let root = mean.sqrt();
        let dim = self.law.cf.dimension();
        if self.s_cont.val() == 0.0 && !active_ad(self.s_cont) {
            return Ok((root, T::zero()));
        }
        let known_zero = known_ann.val() == 0.0;
        if known_zero && active_ad(known_ann) && (dim == 1 || T::needs_second_order()) {
            return Err(E::BoundaryRisk);
        }

        let a_raw = if known_zero {
            T::zero()
        } else {
            checked((known_ann / self.g).sqrt())?
        };
        let a_val = a_raw.val();
        let q0: f64 = self.law.raw_ey2.iter().map(|x| x.val().max(0.0)).sum();
        let tol = self.opt.absolute_tolerance + self.opt.relative_tolerance * root.val();
        let sqrt_g = self.g.sqrt();

        let u_cut = self.extend_panels_until(q0.sqrt().max(a_val), tol, |p, idx| {
            idx >= 2
                && sqrt_g * (-a_val * p.u_hi).exp() * p.max_abs_re / p.u_hi.max(1e-12)
                    <= tol * 0.015
        })?;

        let basis = &*BASIS_12;
        let gl16 = gauss_legendre(16);
        let a_has_ad = !known_zero && active_ad(known_ann);
        let mut integral = T::zero();
        let mut integral_b_for_a0_ad = T::zero();
        let a_zero_first_order_2d = known_zero && active_ad(known_ann) && dim == 2;

        for p in &self.panels {
            if p.u_lo >= u_cut {
                break;
            }
            let width = p.u_hi - p.u_lo;
            let half = 0.5 * width;
            if known_zero {
                let mut sum_p = T::zero();
                let mut sum_b = T::zero();
                for j in 0..12 {
                    let wj = half * basis.weights[j];
                    sum_p += p.omb_u2_vals[j] * wj;
                    if a_zero_first_order_2d {
                        sum_b += p.re_vals[j] * wj;
                    }
                }
                integral += if dim == 1 { sum_p * (2.0 / PI) } else { sum_p };
                if a_zero_first_order_2d {
                    integral_b_for_a0_ad += sum_b;
                }
            } else {
                let use_quad_origin = dim == 1 && p.u_lo == 0.0;
                let n_sub = if use_quad_origin {
                    ((a_val * width) / 1.0).ceil().max(3.0) as usize
                } else {
                    ((a_val * width) / 1.5).ceil().max(2.0) as usize
                };
                if n_sub > 16_384 {
                    return Err(E::WorkLimit);
                }
                let sub_span = if use_quad_origin { 1.0 } else { width };
                let sub_w = sub_span / (n_sub as f64);
                if !a_has_ad {
                    let mut w_int = [0.0_f64; 12];
                    for s_i in 0..n_sub {
                        let sa =
                            (if use_quad_origin { 0.0 } else { p.u_lo }) + (s_i as f64) * sub_w;
                        let smid = sa + 0.5 * sub_w;
                        let shalf = 0.5 * sub_w;
                        for (&xn, &wn) in gl16.nodes().iter().zip(gl16.weights()) {
                            let (u_q, w_q) = if use_quad_origin {
                                let t_q = smid + shalf * xn;
                                (width * t_q * t_q, shalf * wn * 2.0 * width * t_q)
                            } else {
                                (smid + shalf * xn, shalf * wn)
                            };
                            let x_rel = (2.0 * u_q - (p.u_lo + p.u_hi)) / width;
                            let ell = basis.lagrange_at(x_rel);
                            let au = a_val * u_q;
                            let ker = if dim == 1 {
                                (2.0 / PI) * x_k1_f64(au)
                            } else {
                                (1.0 + au) * (-au).exp()
                            };
                            for m in 0..12 {
                                w_int[m] += w_q * ell[m] * ker;
                            }
                        }
                    }
                    for m in 0..12 {
                        integral += p.omb_u2_vals[m] * w_int[m];
                    }
                } else {
                    for s_i in 0..n_sub {
                        let sa =
                            (if use_quad_origin { 0.0 } else { p.u_lo }) + (s_i as f64) * sub_w;
                        let smid = sa + 0.5 * sub_w;
                        let shalf = 0.5 * sub_w;
                        for (&xn, &wn) in gl16.nodes().iter().zip(gl16.weights()) {
                            let (u_q, w_q) = if use_quad_origin {
                                let t_q = smid + shalf * xn;
                                (width * t_q * t_q, shalf * wn * 2.0 * width * t_q)
                            } else {
                                (smid + shalf * xn, shalf * wn)
                            };
                            let x_rel = (2.0 * u_q - (p.u_lo + p.u_hi)) / width;
                            let ell = basis.lagrange_at(x_rel);
                            let mut omb_q = T::zero();
                            for m in 0..12 {
                                omb_q += p.omb_u2_vals[m] * ell[m];
                            }
                            let au = a_raw * u_q;
                            let ker = if dim == 1 {
                                x_k1_real(au) * (2.0 / PI)
                            } else {
                                (T::one() + au) * (-au).exp()
                            };
                            integral += ker * omb_q * w_q;
                        }
                    }
                }
            }
        }

        let rem_cont = if known_zero {
            if dim == 1 {
                self.s_cont * (2.0 / (PI * u_cut))
            } else {
                let base_rem = self.s_cont / u_cut;
                if a_zero_first_order_2d {
                    base_rem + (known_ann / (2.0 * self.g)) * integral_b_for_a0_ad
                } else {
                    base_rem
                }
            }
        } else if dim == 1 {
            self.s_cont * k1_tail_integral(a_raw, u_cut)?
        } else {
            self.s_cont * (-a_raw * u_cut).exp() / u_cut
        };

        let atom_term = if let Some(p0) = self.atom {
            let mut q_atom = known_ann / self.g;
            for &sh in self.law.cf.shifts() {
                q_atom += sh * sh;
            }
            if q_atom.val() == 0.0 {
                if active_ad(q_atom) {
                    return Err(E::BoundaryRisk);
                }
                T::zero()
            } else {
                p0 * q_atom.sqrt()
            }
        } else {
            T::zero()
        };

        let v_raw = checked(atom_term + self.s_cont * a_raw + integral + rem_cont)?;
        let v_ann = checked(v_raw * sqrt_g)?;
        if v_ann.val() < 0.0 || v_ann.val() > root.val() + tol {
            return Err(E::Numerical);
        }
        Ok((root, checked(v_ann - root)?))
    }

    fn floor_radial_with_err(&mut self, h_ann: T) -> Result<(T, f64)> {
        let h_raw_val = h_ann.val() / self.g;
        let r_val = h_raw_val.sqrt();
        if !r_val.is_finite() || r_val <= 0.0 {
            return Err(E::Numerical);
        }
        let dim = self.law.cf.dimension();
        let q0: f64 = self.law.raw_ey2.iter().map(|x| x.val().max(0.0)).sum();
        let scale_rate = h_ann.val().min(self.g * q0).max(1e-12);
        let tol = self.opt.absolute_tolerance + self.opt.relative_tolerance * scale_rate;
        let strike_ad = active_ad(h_ann);
        let strike_ad2 = strike_ad && T::needs_second_order();
        let g = self.g;

        let u_cut = self.extend_panels_until(r_val, tol, |p, idx| {
            if idx < 2 {
                return false;
            }
            let u = p.u_hi.max(1e-12);
            let tail_fl = if dim == 1 {
                g * (4.0 / PI) * r_val / (u * u) * p.max_abs_re
            } else {
                g * 2.0 * r_val.powf(1.5) * (2.0 / PI).sqrt() / u.sqrt() * p.max_abs_re
            };
            let tail_d1 = if strike_ad {
                if dim == 1 {
                    (2.0 / PI) * p.max_abs_re * 1e-2
                } else {
                    r_val.sqrt() * (2.0 / (PI * u)).sqrt() * p.max_abs_re * 1e-2
                }
            } else {
                0.0
            };
            let tail_d2 = if strike_ad2 {
                if dim == 1 {
                    p.max_abs_re / (PI * g * r_val) * 1e-4
                } else {
                    (u / (PI * r_val)).sqrt() / (2.0 * g) * p.max_abs_re * 1e-4
                }
            } else {
                0.0
            };
            tail_fl.max(tail_d1).max(tail_d2) <= tol * 0.015
        })?;

        let basis = &*BASIS_12;
        let gl16 = gauss_legendre(16);
        let mut total = T::zero();
        let mut est_err_sq = 0.0_f64;
        let mut max_re_at_cut = 0.0_f64;

        for p in &self.panels {
            if p.u_lo >= u_cut {
                break;
            }
            max_re_at_cut = p.max_abs_re;
            let width = p.u_hi - p.u_lo;
            let n_osc = ((r_val * width) / (0.6 * PI)).ceil().max(2.0) as usize;
            if n_osc > 32_768 {
                return Err(E::WorkLimit);
            }
            let sub_w = width / (n_osc as f64);
            let mut v0 = [0.0_f64; 12];
            let mut v1 = [0.0_f64; 12];
            let mut v2 = [0.0_f64; 12];

            for s_i in 0..n_osc {
                let sa = p.u_lo + (s_i as f64) * sub_w;
                let smid = sa + 0.5 * sub_w;
                let shalf = 0.5 * sub_w;
                for (&xn, &wn) in gl16.nodes().iter().zip(gl16.weights()) {
                    let u_q = smid + shalf * xn;
                    let w_q = shalf * wn;
                    let x_rel = (2.0 * u_q - (p.u_lo + p.u_hi)) / width;
                    let ell = basis.lagrange_at(x_rel);
                    let z = r_val * u_q;
                    let (k0, k1, k2) = if dim == 1 {
                        let k0 = if z < 1e-2 {
                            let z2 = z * z;
                            self.g
                                * (4.0 / PI)
                                * r_val.powi(3)
                                * (1.0 / 3.0
                                    + z2 * (-1.0 / 30.0
                                        + z2 * (1.0 / 840.0
                                            + z2 * (-1.0 / 45_360.0 + z2 / 3_991_680.0))))
                        } else {
                            let (sz, cz) = z.sin_cos();
                            self.g * (4.0 / PI) * (sz - z * cz) / (u_q * u_q * u_q)
                        };
                        let k1 = if z < 1e-2 {
                            let z2 = z * z;
                            (2.0 / PI)
                                * r_val
                                * (1.0
                                    + z2 * (-1.0 / 6.0
                                        + z2 * (1.0 / 120.0
                                            + z2 * (-1.0 / 5040.0 + z2 / 362_880.0))))
                        } else {
                            (2.0 / PI) * z.sin() / u_q
                        };
                        let k2 = z.cos() / (PI * self.g * r_val);
                        (k0, k1, k2)
                    } else {
                        let (j0, j1, j2) = bessel_j012(z);
                        let k0 = if z < 1e-2 {
                            let z2 = z * z;
                            self.g
                                * 0.25
                                * h_raw_val
                                * h_raw_val
                                * u_q
                                * (1.0 + z2 * (-1.0 / 12.0 + z2 * (1.0 / 384.0 - z2 / 23_040.0)))
                        } else {
                            2.0 * h_ann.val() * j2 / u_q
                        };
                        let k1 = r_val * j1;
                        let k2 = 0.5 * u_q * j0 / self.g;
                        (k0, k1, k2)
                    };
                    for m in 0..12 {
                        let we = w_q * ell[m];
                        v0[m] += we * k0;
                        if strike_ad {
                            v1[m] += we * k1;
                            if strike_ad2 {
                                v2[m] += we * k2;
                            }
                        }
                    }
                }
            }

            let mut panel_sum = T::zero();
            for m in 0..12 {
                let wm = lift1(h_ann, v0[m], v1[m], v2[m]);
                panel_sum += wm * p.re_vals[m];
            }
            total += panel_sum;

            let u_mid = (0.5 * (p.u_lo + p.u_hi)).max(1e-6);
            let z_mid = r_val * u_mid;
            let k_env = if dim == 1 {
                self.g * (4.0 / PI) * (r_val.powi(3) / 3.0).min((1.0 + z_mid) / u_mid.powi(3))
            } else {
                let b_env = (0.25 * z_mid).min((2.0 / (PI * z_mid.max(1e-9))).sqrt());
                self.g * 2.0 * h_raw_val * b_env / u_mid
            };
            let p_err = p.ang_err_re * k_env;
            est_err_sq += p_err * p_err;
        }
        let u_end = u_cut.max(1e-12);
        let rem_tail = if dim == 1 {
            self.g * (4.0 / PI) * r_val / (u_end * u_end) * max_re_at_cut
        } else {
            self.g * 2.0 * r_val.powf(1.5) * (2.0 / PI).sqrt() / u_end.sqrt() * max_re_at_cut
        };
        let est_err = est_err_sq.sqrt() + rem_tail;

        if let Some(p0) = self.atom {
            let mut q_atom = T::zero();
            for &sh in self.law.cf.shifts() {
                q_atom += sh * sh;
            }
            let diff = checked(h_ann - q_atom * self.g)?;
            if diff.val() == 0.0 && active_ad(diff) {
                return Err(E::BoundaryRisk);
            }
            if diff.val() > 0.0 {
                total = checked(total + p0 * diff)?;
            }
        }

        let total = clamp_small_negative(total, tol)?;
        Ok((total, est_err))
    }

    /// Fast scalar 1D marginal floor `g * E[(h_ann / g - Y^2)^+]` for 2D marginal bound checks.
    fn scalar_floor_1d(
        &mut self,
        cf_1d: &HestonJointLogReturnCf<T>,
        ey2_raw: f64,
        h_ann_val: f64,
    ) -> Result<f64> {
        if h_ann_val <= 0.0 {
            return Ok(0.0);
        }
        let r_val = (h_ann_val / self.g).sqrt();
        let atom_p = cf_1d
            .joint_zero_variance_atom()
            .map(|p| p.val())
            .unwrap_or(0.0);
        let mu0 = cf_1d.shifts()[0].val();
        let basis = &*BASIS_12;
        let gl16 = gauss_legendre(16);
        let max_du = if mu0.abs() > 1e-6 {
            5.5 / mu0.abs()
        } else {
            f64::INFINITY
        };
        let y_sc = ey2_raw.max(1e-16).sqrt().max(mu0.abs()).max(1e-3);
        let mut width = (1.8 / y_sc).clamp(0.5, 8.0);
        let mut u_lo = 0.0_f64;
        let mut total = 0.0_f64;
        let tol = self.opt.absolute_tolerance + self.opt.relative_tolerance * h_ann_val;
        let mut consecutive_ok = 0_usize;

        loop {
            let w_cur = width.min(max_du);
            let u_hi = u_lo + w_cur;
            if !u_hi.is_finite() {
                return Err(E::Numerical);
            }
            let mid = 0.5 * (u_lo + u_hi);
            let half = 0.5 * w_cur;
            let mut re_f = [0.0_f64; 12];
            let mut max_abs = 0.0_f64;
            for j in 0..12 {
                let u = mid + half * basis.nodes[j];
                let lcf = self.eval_ln_cf_1d(cf_1d, Complex::from_f64(u, 0.0))?;
                let re_full = lcf.re.val().exp() * lcf.im.val().cos();
                let re_c = re_full - atom_p * (mu0 * u).cos();
                re_f[j] = re_c;
                max_abs = max_abs.max(re_c.abs());
            }
            let n_osc = ((r_val * w_cur) / (0.6 * PI)).ceil().max(2.0) as usize;
            if n_osc > 32_768 {
                return Err(E::WorkLimit);
            }
            let sub_w = w_cur / (n_osc as f64);
            for s_i in 0..n_osc {
                let sa = u_lo + (s_i as f64) * sub_w;
                let smid = sa + 0.5 * sub_w;
                let shalf = 0.5 * sub_w;
                for (&xn, &wn) in gl16.nodes().iter().zip(gl16.weights()) {
                    let u_q = smid + shalf * xn;
                    let w_q = shalf * wn;
                    let x_rel = (2.0 * u_q - (u_lo + u_hi)) / w_cur;
                    let ell = basis.lagrange_at(x_rel);
                    let mut rq = 0.0_f64;
                    for m in 0..12 {
                        rq += ell[m] * re_f[m];
                    }
                    let z = r_val * u_q;
                    let k0 = if z < 1e-2 {
                        let z2 = z * z;
                        self.g
                            * (4.0 / PI)
                            * r_val.powi(3)
                            * (1.0 / 3.0 + z2 * (-1.0 / 30.0 + z2 * (1.0 / 840.0 - z2 / 45_360.0)))
                    } else {
                        let (sz, cz) = z.sin_cos();
                        self.g * (4.0 / PI) * (sz - z * cz) / u_q.powi(3)
                    };
                    total += w_q * k0 * rq;
                }
            }
            u_lo = u_hi;
            width = (width * 1.45).min(max_du);
            let tail = self.g * (4.0 / PI) * r_val / (u_lo * u_lo) * max_abs;
            if tail <= tol * 0.02 {
                consecutive_ok += 1;
            } else {
                consecutive_ok = 0;
            }
            if consecutive_ok >= 2 {
                break;
            }
        }
        if atom_p > 0.0 {
            let d_atom = h_ann_val - self.g * mu0 * mu0;
            if d_atom > 0.0 {
                total += atom_p * d_atom;
            }
        }
        Ok(total.max(0.0))
    }

    /// Scalar 1D marginal wing `g * E[(Y_j^2 - h_ann / g)^+]` in `Wide` units.
    fn scalar_marginal_wing_1d(
        &mut self,
        cf_1d: &HestonJointLogReturnCf<T>,
        ey2_raw: f64,
        h_ann_val: f64,
    ) -> Result<Wide> {
        if h_ann_val <= 0.0 {
            return Ok(w((self.g * ey2_raw - h_ann_val).max(0.0)));
        }
        let ey2_ann = self.g * ey2_raw.max(0.0);
        if h_ann_val <= 2.2 * ey2_ann.max(1e-12) {
            let fl = self.scalar_floor_1d(cf_1d, ey2_raw, h_ann_val)?;
            let cap_par = fl + (ey2_ann - h_ann_val);
            if cap_par > 0.05 * (h_ann_val - ey2_ann).max(0.0) {
                return Ok(w(cap_par.max(0.0)));
            }
        }
        let (fac, val) = self.direct_wing_1d_cf(cf_1d, T::from_f64(h_ann_val))?;
        Ok(fac * val.val().max(0.0))
    }

    /// Direct damped positive wing `g * E[(Y_slot^2 - h_ann / g)^+]` returned as `(scale, val)`
    /// on a Riccati-pole-verified linear-log exponential moment strip.
    fn direct_wing_1d_cf(
        &mut self,
        cf_1d: &HestonJointLogReturnCf<T>,
        h_ann: T,
    ) -> Result<(Wide, T)> {
        let h_raw = h_ann.val() / self.g;
        let r_val = h_raw.sqrt();
        if !r_val.is_finite() || r_val <= 0.0 {
            return Err(E::Numerical);
        }
        let atom_1d = match cf_1d.joint_zero_variance_atom() {
            Some(p) => Some(checked(p)?),
            None => None,
        };
        let mu_atom = cf_1d.shifts()[0];
        let strike_ad = active_ad(h_ann);
        let strike_ad2 = strike_ad && T::needs_second_order();
        let shift_abs = mu_atom.val().abs();

        let mut wing_parts: [(f64, T); 2] = [(f64::NEG_INFINITY, T::zero()); 2];
        let basis = &*BASIS_12;
        let gl16 = gauss_legendre(16);
        let al_cap = (300.0 / (r_val + shift_abs).max(0.1)).min(512.0);

        for (idx_s, s_sign) in [1.0_f64, -1.0_f64].into_iter().enumerate() {
            // 1. Bracket critical moment alpha_max > 0 without crossing a Riccati pole.
            let mut hi = 1.0_f64.min(al_cap);
            if cf_1d.has_real_moment(0, s_sign * hi) {
                while hi * 2.0 <= al_cap && cf_1d.has_real_moment(0, s_sign * hi * 2.0) {
                    hi *= 2.0;
                }
                if hi * 2.0 <= al_cap && !cf_1d.has_real_moment(0, s_sign * hi * 2.0) {
                    let (mut lo_b, mut hi_b) = (hi, hi * 2.0);
                    for _ in 0..40 {
                        let mid = 0.5 * (lo_b + hi_b);
                        if cf_1d.has_real_moment(0, s_sign * mid) {
                            lo_b = mid;
                        } else {
                            hi_b = mid;
                        }
                    }
                    hi = lo_b * 0.90;
                }
            } else {
                let (mut lo_b, mut hi_b) = (0.0_f64, hi);
                for _ in 0..44 {
                    let mid = 0.5 * (lo_b + hi_b);
                    if cf_1d.has_real_moment(0, s_sign * mid) {
                        lo_b = mid;
                    } else {
                        hi_b = mid;
                    }
                }
                hi = lo_b * 0.90;
            }
            if !hi.is_finite() || hi <= 0.0 || !cf_1d.has_real_moment(0, s_sign * hi) {
                return Err(E::Numerical);
            }

            // 2. Detached saddle search minimizing Re ln phi(-i*s*alpha) - alpha*r - ln(alpha).
            let eval_obj = |s_eng: &mut Self, al: f64| -> Result<(f64, f64)> {
                TapeScope::probe(|| {
                    let z0 = Complex::from_f64(0.0, -s_sign * al);
                    let lcf = s_eng.eval_ln_cf_1d(cf_1d, z0)?;
                    let c0 = if let Some(p0) = atom_1d {
                        let full = lcf.exp() - (mu_atom * (s_sign * al)).exp() * p0;
                        if full.re.val() <= 0.0 {
                            return Ok((f64::INFINITY, f64::NEG_INFINITY));
                        }
                        full.re.val().ln()
                    } else {
                        lcf.re.val()
                    };
                    let obj = c0 - al * r_val - al.ln();
                    Ok((obj, c0))
                })
            };

            let (mut lo_a, mut hi_a) = (hi * 1e-5, hi);
            let mut c0_best = f64::NEG_INFINITY;
            let mut alpha_best = 0.5 * (lo_a + hi_a);
            let mut obj_best = f64::INFINITY;
            for _ in 0..32 {
                let m1 = lo_a + (hi_a - lo_a) / 3.0;
                let m2 = hi_a - (hi_a - lo_a) / 3.0;
                let (o1, c1) = eval_obj(self, m1)?;
                let (o2, c2) = eval_obj(self, m2)?;
                if o1 < obj_best {
                    obj_best = o1;
                    alpha_best = m1;
                    c0_best = c1;
                }
                if o2 < obj_best {
                    obj_best = o2;
                    alpha_best = m2;
                    c0_best = c2;
                }
                if o1 == f64::INFINITY && o2 == f64::INFINITY {
                    lo_a = m1;
                } else if o1 <= o2 {
                    hi_a = m2;
                } else {
                    lo_a = m1;
                }
            }
            if !obj_best.is_finite() || c0_best == f64::NEG_INFINITY {
                wing_parts[idx_s] = (f64::NEG_INFINITY, T::zero());
                continue;
            }
            let alpha = alpha_best;
            let base = c0_best - alpha * r_val;

            // 3. Per-panel phase-flattened 12-pt barycentric CF + 16-pt scalar oscillatory kernel,
            // with step size adapting directly to Re/Im variation of ln phi across each panel.
            let delta_u = (1e-3 * alpha).clamp(1e-5, 1e-2);
            let sigma_u0 = TapeScope::probe(|| -> Result<f64> {
                let lcf_d = self
                    .eval_ln_cf_1d(cf_1d, Complex::from_f64(s_sign * delta_u, -s_sign * alpha))?;
                Ok(if let Some(p0) = atom_1d {
                    let full_d = (lcf_d - T::from_f64(c0_best)).exp();
                    let a_re = (mu_atom.val() * (s_sign * alpha) - c0_best).exp();
                    let a_im = mu_atom.val() * (s_sign * delta_u);
                    let cd_re = full_d.re.val() - p0.val() * a_re * a_im.cos();
                    let cd_im = full_d.im.val() - p0.val() * a_re * a_im.sin();
                    let curv =
                        (-2.0 * cd_re.hypot(cd_im).max(1e-30).ln() / (delta_u * delta_u)).max(1e-8);
                    (1.0 / curv.sqrt()).clamp(0.15, 500.0)
                } else {
                    let curv = (2.0 * (c0_best - lcf_d.re.val()) / (delta_u * delta_u)).max(1e-8);
                    (1.0 / curv.sqrt()).clamp(0.15, 500.0)
                })
            })?;

            let mut step = (0.7 * sigma_u0).min(alpha.max(0.2) * 0.9).max(0.1);
            let mut u_lo = 0.0_f64;
            let mut sum = T::zero();
            let mut acc0 = 0.0_f64;
            let mut acc1 = 0.0_f64;
            let mut acc2 = 0.0_f64;
            let mut scale0 = 2.0 * self.g * (1.0 + alpha * r_val) / (alpha * alpha * alpha * PI);
            let mut scale1 = 1.0 / (alpha * PI);
            let mut scale2 = 1.0 / (2.0 * self.g * r_val * PI);
            let rel_tol = self.opt.relative_tolerance.clamp(1e-13, 1e-10);
            let mut consecutive_done = 0_usize;

            loop {
                let u_hi = u_lo + step;
                if !u_hi.is_finite() {
                    return Err(E::Numerical);
                }
                let mid = 0.5 * (u_lo + u_hi);
                let half = 0.5 * step;
                let mut u_nodes = [0.0_f64; 12];
                let mut lcf_nodes = [Complex::<T>::zero(); 12];
                for j in 0..12 {
                    let u = mid + half * basis.nodes[j];
                    u_nodes[j] = u;
                    let z = Complex::from_f64(s_sign * u, -s_sign * alpha);
                    lcf_nodes[j] = self.eval_ln_cf_1d(cf_1d, z)?;
                }

                let span_re = (lcf_nodes[0].re.val() - lcf_nodes[11].re.val()).abs();
                let span_im2 = (lcf_nodes[0].im.val()
                    - (lcf_nodes[5].im.val() + lcf_nodes[6].im.val())
                    + lcf_nodes[11].im.val())
                .abs();
                let peak_ln = lcf_nodes[0].re.val().max(lcf_nodes[11].re.val()) - c0_best;
                if peak_ln > -36.0 && step > 1e-3 && (span_re > 7.5 || span_im2 > 2.2) {
                    step *= 0.5;
                    continue;
                }

                let omega_p = if atom_1d.is_some() {
                    s_sign * mu_atom.val()
                } else {
                    (lcf_nodes[11].im.val() - lcf_nodes[0].im.val()) / (u_nodes[11] - u_nodes[0])
                };
                let freq_rem = r_val - omega_p;

                let mut phi_re_nodes = [T::zero(); 12];
                let mut phi_im_nodes = [T::zero(); 12];
                let mut max_phi_mod = 0.0_f64;
                for j in 0..12 {
                    let u = u_nodes[j];
                    let du_mid = u - mid;
                    let lcf = lcf_nodes[j];
                    let phi_tilde = if let Some(p0) = atom_1d {
                        let full = (lcf - Complex::from_f64(c0_best, omega_p * du_mid)).exp();
                        let a_re = (mu_atom * (s_sign * alpha) - T::from_f64(c0_best)).exp();
                        let a_im = mu_atom * (s_sign * u) - T::from_f64(omega_p * du_mid);
                        let atom_cf = Complex::new(a_re * a_im.cos(), a_re * a_im.sin()) * p0;
                        full - atom_cf
                    } else {
                        (lcf - Complex::from_f64(c0_best, omega_p * du_mid)).exp()
                    };
                    phi_re_nodes[j] = checked(phi_tilde.re)?;
                    phi_im_nodes[j] = checked(phi_tilde.im)?;
                    max_phi_mod = max_phi_mod.max(phi_tilde.re.val().hypot(phi_tilde.im.val()));
                }

                let scale_zeta = alpha.hypot(u_lo).max(1e-6);
                let n_osc = ((freq_rem.abs() * step) / (0.6 * PI))
                    .max(step / (0.8 * scale_zeta))
                    .ceil()
                    .max(2.0) as usize;
                if n_osc > 32_768 {
                    return Err(E::WorkLimit);
                }
                let sub_w = step / (n_osc as f64);
                let mut vr0 = [0.0_f64; 12];
                let mut vr1 = [0.0_f64; 12];
                let mut vr2 = [0.0_f64; 12];
                let mut vi0 = [0.0_f64; 12];
                let mut vi1 = [0.0_f64; 12];
                let mut vi2 = [0.0_f64; 12];

                for s_i in 0..n_osc {
                    let sa = u_lo + (s_i as f64) * sub_w;
                    let smid = sa + 0.5 * sub_w;
                    let shalf = 0.5 * sub_w;
                    for (&xn, &wn) in gl16.nodes().iter().zip(gl16.weights()) {
                        let u_q = smid + shalf * xn;
                        let w_q = (shalf * wn) / PI;
                        let x_rel = (2.0 * u_q - (u_lo + u_hi)) / step;
                        let ell = basis.lagrange_at(x_rel);

                        let phase_q = r_val * u_q - omega_p * (u_q - mid);
                        let (su, cu) = phase_q.sin_cos();
                        let eu = Complex::from_f64(cu, -su);
                        let zeta = Complex::from_f64(alpha, u_q);
                        let zeta2 = zeta * zeta;
                        let zeta3 = zeta2 * zeta;
                        let v0_c = eu
                            * (Complex::from_f64(1.0 + alpha * r_val, u_q * r_val)
                                * (2.0 * self.g))
                            / zeta3;
                        let v1_c = if strike_ad {
                            -(eu / zeta)
                        } else {
                            Complex::zero()
                        };
                        let v2_c = if strike_ad2 {
                            eu / (2.0 * self.g * r_val)
                        } else {
                            Complex::zero()
                        };

                        for m in 0..12 {
                            let we = w_q * ell[m];
                            vr0[m] += we * v0_c.re;
                            vi0[m] += we * v0_c.im;
                            if strike_ad {
                                vr1[m] += we * v1_c.re;
                                vi1[m] += we * v1_c.im;
                                if strike_ad2 {
                                    vr2[m] += we * v2_c.re;
                                    vi2[m] += we * v2_c.im;
                                }
                            }
                        }
                    }
                }

                let mut panel_sum = T::zero();
                for m in 0..12 {
                    let pr_v = phi_re_nodes[m].val();
                    let pi_v = phi_im_nodes[m].val();
                    acc0 += pr_v * vr0[m] - pi_v * vi0[m];
                    if strike_ad {
                        acc1 += pr_v * vr1[m] - pi_v * vi1[m];
                        if strike_ad2 {
                            acc2 += pr_v * vr2[m] - pi_v * vi2[m];
                        }
                    }
                    let kr = lift1(h_ann, vr0[m], vr1[m], vr2[m]);
                    let ki = lift1(h_ann, vi0[m], vi1[m], vi2[m]);
                    panel_sum += phi_re_nodes[m] * kr - phi_im_nodes[m] * ki;
                }
                scale0 = scale0.max(acc0.abs());
                scale1 = scale1.max(acc1.abs());
                scale2 = scale2.max(acc2.abs());
                sum = checked(sum + panel_sum)?;
                u_lo = u_hi;

                let z_end = alpha.hypot(u_lo);
                let done0 =
                    max_phi_mod * (2.0 * self.g * (1.0 + z_end * r_val) / z_end.powi(3)) * step
                        / PI
                        <= rel_tol * scale0.max(1e-30) * 0.05;
                let done1 = !strike_ad
                    || max_phi_mod * (1.0 / z_end) * step / PI
                        <= rel_tol * scale1.max(1e-30) * 0.05;
                let done2 = !strike_ad2
                    || max_phi_mod * (1.0 / (2.0 * self.g * r_val)) * step / PI
                        <= rel_tol * scale2.max(1e-30) * 0.05;
                if done0 && done1 && done2 {
                    consecutive_done += 1;
                } else {
                    consecutive_done = 0;
                }
                if consecutive_done >= 2 {
                    break;
                }
                let grow = if span_re > 1e-3 {
                    (4.5 / span_re).clamp(0.75, 1.65)
                } else {
                    1.65
                };
                step = (step * grow).min(alpha.hypot(u_lo) * 0.9);
            }
            wing_parts[idx_s] = (base, sum);
        }

        let base_max = wing_parts[0].0.max(wing_parts[1].0);
        let mut combined = T::zero();
        let fac = if base_max.is_finite() {
            for &(b, val) in &wing_parts {
                if b.is_finite() {
                    let rel = (b - base_max).exp();
                    combined = checked(combined + val * rel)?;
                }
            }
            scaled_exp(w(base_max))
        } else {
            w(1.0)
        };

        if let Some(p0) = atom_1d {
            let atom_pay = checked(mu_atom * mu_atom * self.g - h_ann)?;
            if atom_pay.val() == 0.0 && active_ad(atom_pay) {
                return Err(E::BoundaryRisk);
            }
            if atom_pay.val() > 0.0 {
                let inv_fac = (w(1.0) / fac).to_f64();
                if !inv_fac.is_finite() {
                    let unscaled = checked(combined * fac.to_f64() + p0 * atom_pay)?;
                    return Ok((w(1.0), clamp_small_negative(unscaled, 1e-13)?));
                }
                combined = checked(combined + p0 * atom_pay * inv_fac)?;
            }
        }

        let combined = clamp_small_negative(
            combined,
            self.opt.relative_tolerance.min(1e-10) * combined.val().abs().max(1.0),
        )?;
        Ok((fac, combined))
    }

    pub fn option_price(
        &mut self,
        is_cap: bool,
        gaps: &[super::Term<T>],
        gap: T,
        h_ann: T,
        cash_face: Wide,
    ) -> Result<Vec<super::Term<T>>> {
        if h_ann.val() < 0.0 {
            return Ok(if is_cap { gaps.to_vec() } else { Vec::new() });
        }
        if h_ann.val() == 0.0 {
            if active_ad(h_ann) {
                return Err(E::BoundaryRisk);
            }
            return Ok(if is_cap { gaps.to_vec() } else { Vec::new() });
        }

        let dim = self.law.cf.dimension();
        if dim == 1 {
            let ey2_ann = self.g * self.law.raw_ey2[0].val().max(0.0);
            if !is_cap {
                let (fl, _) = self.floor_radial_with_err(h_ann)?;
                return Ok(vec![(w(1.0), [fl, T::one()])]);
            }
            if gap.val() >= 0.0 {
                let (fl, _) = self.floor_radial_with_err(h_ann)?;
                let mut out = vec![(w(1.0), [fl, T::one()])];
                super::signed(&mut out, gaps, 1.0);
                return Ok(out);
            }
            if h_ann.val() <= 2.2 * ey2_ann.max(1e-12) {
                let (fl, fl_err) = self.floor_radial_with_err(h_ann)?;
                let mut cand = vec![(w(1.0), [fl, T::one()])];
                super::signed(&mut cand, gaps, 1.0);
                let cap_par: T = checked(sum_products(&cand))?;
                let par_err = fl_err + 16.0 * f64::EPSILON * (fl.val().abs() + gap.val().abs());
                if cap_par.val() > 0.05 * (-gap.val()) && par_err <= self.opt.absolute_tolerance {
                    return Ok(cand);
                }
            }
            let (fac, wing) = self.direct_wing_1d_cf(&self.law.cf, h_ann)?;
            return Ok(vec![(fac, [wing, T::one()])]);
        }

        // 2D (m = 2)
        let (fl, fl_err) = self.floor_radial_with_err(h_ann)?;
        if !is_cap {
            return Ok(vec![(w(1.0), [fl, T::one()])]);
        }
        if gap.val() >= 0.0 {
            let mut out = vec![(w(1.0), [fl, T::one()])];
            super::signed(&mut out, gaps, 1.0);
            return Ok(out);
        }

        // For H > E[Q] (gap < 0), compute exact 1D marginal wings W_1(H), W_2(H) and
        // upper bound W_1(alpha*H) + W_2((1-alpha)*H) with alpha = E[Y_1^2] / E[Y_1^2 + Y_2^2].
        let m0 = self.law.cf.marginal(0);
        let m1 = self.law.cf.marginal(1);
        let e1 = self.law.raw_ey2[0].val().max(0.0);
        let e2 = self.law.raw_ey2[1].val().max(0.0);
        let h_v = h_ann.val();
        let mut marginal = |m: &HestonJointLogReturnCf<T>, e, h| {
            TapeScope::probe(|| self.scalar_marginal_wing_1d(m, e, h))
        };
        let w1_wide = marginal(&m0, e1, h_v)?;
        let w2_wide = marginal(&m1, e2, h_v)?;
        let w1_rate = w1_wide.to_f64().max(0.0);
        let w2_rate = w2_wide.to_f64().max(0.0);
        let lower_wing = w1_rate.max(w2_rate);
        let cash_lower = (w1_wide * cash_face)
            .to_f64()
            .max((w2_wide * cash_face).to_f64())
            .max(0.0);

        let alpha = if e1 + e2 > 0.0 {
            (e1 / (e1 + e2)).clamp(1e-6, 1.0 - 1e-6)
        } else {
            0.5
        };
        let u1_wide = marginal(&m0, e1, alpha * h_v)?;
        let u2_wide = marginal(&m1, e2, (1.0 - alpha) * h_v)?;
        let upper_wing = (u1_wide.to_f64().max(0.0) + u2_wide.to_f64().max(0.0)).max(lower_wing);
        let cash_upper = ((u1_wide * cash_face).to_f64().max(0.0)
            + (u2_wide * cash_face).to_f64().max(0.0))
        .max(cash_lower);

        // OTM 2D Cap via parity, guarded against cancellation by exact 1D marginal lower/upper bounds.
        let mut cand = vec![(w(1.0), [fl, T::one()])];
        super::signed(&mut cand, gaps, 1.0);
        let cap_par = checked(sum_products(&cand))?;
        let par_err = fl_err + 32.0 * f64::EPSILON * (fl.val().abs() + gap.val().abs());
        let rate_tol = self.opt.absolute_tolerance
            + self.opt.relative_tolerance * upper_wing.max(cap_par.val().max(0.0));
        let cash_par_err = (w(par_err) * cash_face).to_f64();

        // If parity lost nearly all significant digits while marginal wings prove positive cash, reject.
        if par_err > rate_tol
            || (cash_upper > 1e-6
                && cash_par_err > 1e-5
                && (cap_par.val() <= 4.0 * par_err
                    || (cash_lower > 1e-6 && par_err > 0.1 * lower_wing)))
        {
            return Err(E::Numerical);
        }

        if cap_par.val() < lower_wing - rate_tol || cap_par.val() > upper_wing + rate_tol {
            return Err(E::Numerical);
        }

        if cap_par.val() < 0.0 {
            if cash_upper <= 1e-7 && cap_par.val() >= -rate_tol {
                let zeroed = if active_ad(cap_par) {
                    cap_par - T::from_f64(cap_par.val())
                } else {
                    T::zero()
                };
                return Ok(vec![(w(1.0), [zeroed, T::one()])]);
            }
            return Err(E::Numerical);
        }

        Ok(cand)
    }
}

fn clamp_small_negative<T: Real>(ans: T, tol: f64) -> Result<T> {
    let ans = checked(ans)?;
    if ans.val() >= 0.0 {
        Ok(ans)
    } else if ans.val() >= -tol {
        Ok(if active_ad(ans) {
            ans - T::from_f64(ans.val())
        } else {
            T::zero()
        })
    } else {
        Err(E::Numerical)
    }
}
