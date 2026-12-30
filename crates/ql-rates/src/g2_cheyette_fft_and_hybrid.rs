//! Two-factor G2++ Gaussian backward FFT/Bluestein convolution for Bermudan rate
//! options and Cheyette--CIR stochastic-volatility rate smile via a Fourier-cosine expansion.

use crate::g2::OuPair;
use ql_ad::{Real, TapeScope};
use ql_math::{
    correlated_difference_std_dev, cos_put_vk_phasor_unscaled, cos_put_vk_zero_unscaled,
    ou_moments::mean_reverting_weights, scaled_math::log_ratio,
};
use ql_models::{Complex, CosHestonEngine, HestonParams};
use ql_vol::{black76_greeks, implied_black_vol};
use std::f64::consts::PI;
use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum G2FftError {
    InvalidInput(&'static str),
    ConvolutionFailed,
}
impl fmt::Display for G2FftError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for G2FftError {}

#[derive(Clone, Debug, PartialEq)]
pub struct G2BermudanFftSpec<T: Real = f64> {
    pub forward: T,
    pub strike: T,
    pub maturity: T,
    pub exercise_times: Vec<T>,
    pub mean_reversion_a: T,
    pub mean_reversion_b: T,
    pub sigma_a: T,
    pub sigma_b: T,
    pub correlation: T,
    pub grid_size: usize,
    pub grid_width: T,
    pub discount: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct G2BermudanFftReport<T: Real = f64> {
    pub price: T,
    pub exercise_probability: Vec<T>,
    pub grid_size: usize,
    /// True when the exercise grid required a fractional Fourier transition.
    pub used_bluestein: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CheyetteCirSmileSpec<T: Real = f64> {
    pub forward: T,
    pub strike: T,
    pub maturity: T,
    pub rate_vol: T,
    pub variance_mean_reversion: T,
    pub variance_long_run: T,
    pub variance_vol_of_vol: T,
    pub correlation: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CheyetteCirSmileReport<T: Real = f64> {
    pub price: T,
    pub implied_volatility: T,
    pub delta: T,
    pub gamma: T,
}

// ---------------------------------------------------------------------------
// Generic <T: Real> 1D radix-2 Cooley-Tukey FFT and Bluestein Chirp-Z FrFT
// ---------------------------------------------------------------------------

#[inline]
fn cis<T: Real>(theta: T) -> Complex<T> {
    Complex::new(theta.cos(), theta.sin())
}

/// In-place radix-2 Cooley-Tukey FFT on a power-of-2 slice (`inverse = false` uses `-2*pi*i`).
fn radix2_fft_in_place<T: Real>(buf: &mut [Complex<T>], inverse: bool) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    if n <= 1 {
        return;
    }
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle = sign * (2.0 * PI) / (len as f64);
        // Twiddle factors depend on the grid only.
        let w_len = Complex::new(angle.cos(), angle.sin());
        for start in (0..n).step_by(len) {
            let mut w = Complex::<f64>::one();
            for k in 0..half {
                let u = buf[start + k];
                let z = buf[start + k + half];
                let v = Complex::new(z.re * w.re - z.im * w.im, z.re * w.im + z.im * w.re);
                buf[start + k] = u + v;
                buf[start + k + half] = u - v;
                w = w * w_len;
            }
        }
        len <<= 1;
    }
    if inverse {
        let inv_n = 1.0 / n as f64;
        for slot in buf.iter_mut() {
            *slot = Complex::new(slot.re * inv_n, slot.im * inv_n);
        }
    }
}

/// Precomputed chirp tables for a 1D Bluestein Chirp-Z Transform:
/// `Y[k] = sum_{n=0}^{in_len-1} a[n] * exp(i * 2 * pi * alpha * n * k)`, `k = 0..out_len`.
struct BluesteinPlan<T: Real> {
    in_len: usize,
    out_len: usize,
    fft_len: usize,
    chirp: Vec<Complex<T>>,
    kernel_fft: Vec<Complex<T>>,
}

impl<T: Real> BluesteinPlan<T> {
    fn new(in_len: usize, out_len: usize, alpha: T) -> Self {
        let fft_len = (in_len + out_len - 1).next_power_of_two();
        let pi_alpha = alpha * PI;
        let chirp: Vec<_> = (0..in_len.max(out_len))
            .map(|j| cis(pi_alpha * ((j * j) as f64)))
            .collect();
        let mut kernel = vec![Complex::zero(); fft_len];
        kernel[0] = Complex::one();
        for (j, z) in chirp.iter().enumerate().skip(1) {
            let c = z.conj();
            if j < out_len {
                kernel[j] = c;
            }
            if j < in_len {
                kernel[fft_len - j] = c;
            }
        }
        radix2_fft_in_place(&mut kernel, false);
        Self {
            in_len,
            out_len,
            fft_len,
            chirp,
            kernel_fft: kernel,
        }
    }

    fn execute(&self, input: &[Complex<T>], out: &mut [Complex<T>], scratch: &mut [Complex<T>]) {
        debug_assert_eq!(input.len(), self.in_len);
        debug_assert_eq!(out.len(), self.out_len);
        debug_assert_eq!(scratch.len(), self.fft_len);
        for n in 0..self.in_len {
            scratch[n] = input[n] * self.chirp[n];
        }
        for slot in &mut scratch[self.in_len..self.fft_len] {
            *slot = Complex::zero();
        }
        radix2_fft_in_place(scratch, false);
        for i in 0..self.fft_len {
            scratch[i] = scratch[i] * self.kernel_fft[i];
        }
        radix2_fft_in_place(scratch, true);
        for k in 0..self.out_len {
            out[k] = scratch[k] * self.chirp[k];
        }
    }
}

// ---------------------------------------------------------------------------
// 2D G2++ Gaussian Backward Convolution & Forward Survival Density Engine
// ---------------------------------------------------------------------------

/// Smooth softplus `eps * ln(1 + exp(x / eps))` that preserves exponential decay
/// at negative infinity (so residuals vanish at all grid boundaries) and C^inf AD smoothness.
#[inline]
fn softplus_pos<T: Real>(x: T, eps: T) -> T {
    if eps.val() <= 0.0 {
        return x.max_val(T::zero());
    }
    let z = x / eps;
    if z.val() > 35.0 {
        x
    } else if z.val() < -35.0 {
        eps * z.exp()
    } else {
        eps * z.exp().ln_1p()
    }
}

#[inline]
fn smooth_indicator<T: Real>(x: T, eps: T) -> T {
    if eps.val() <= 0.0 {
        return if x.val() > 0.0 { T::one() } else { T::zero() };
    }
    let z = x / eps;
    if z.val() > 35.0 {
        T::one()
    } else if z.val() < -35.0 {
        z.exp()
    } else {
        T::one() / (T::one() + (-z).exp())
    }
}

struct G2Date<T> {
    time: T,
    factors: OuPair<T>,
    x: T,
    y: T,
    sd: T,
}

impl<T: Real> G2Date<T> {
    fn new(s: &G2BermudanFftSpec<T>, time: T) -> Self {
        let a = s.mean_reversion_a;
        let b = s.mean_reversion_b;
        let remaining = (s.maturity - time).max_val(T::zero());
        let factors = OuPair::new(a, b, s.correlation, time);
        let (x, y) = factors.average_loadings(a, b, s.sigma_a, s.sigma_b, s.correlation, remaining);
        let sd = correlated_difference_std_dev(x, y, T::zero());
        Self {
            time,
            factors,
            x,
            y,
            sd,
        }
    }
}

struct G2Transition<T: Real> {
    lambda_x: T,
    lambda_y: T,
    shear: T,
    cov_xx: T,
    cov_yy: T,
    cov_xy: T,
    rate_sd: T,
}

impl<T: Real> G2Transition<T> {
    fn new(s: &G2BermudanFftSpec<T>, prev: &G2Date<T>, next: &G2Date<T>) -> Self {
        let dt = next.time - prev.time;
        let a = s.mean_reversion_a;
        let b = s.mean_reversion_b;
        let step = OuPair::new(a, b, s.correlation, dt);
        let rx = step.x / next.factors.x;
        let y = step.y / next.factors.y;
        let ax = (-a * dt).exp();
        let by = (-b * dt).exp();
        let decay_gap = if a.val() <= b.val() {
            -ax * ((a - b) * dt).exp_m1()
        } else {
            by * ((b - a) * dt).exp_m1()
        };
        // The deterministic transition in the two orthogonal frames is
        // triangular. Apply its off-diagonal phase between the two FFTs.
        let shear = (s.correlation * decay_gap + ax * prev.factors.shift - by * next.factors.shift)
            * (prev.factors.y / next.factors.x);
        let ry = (step.shift - next.factors.shift) * (step.y / next.factors.x);
        Self {
            lambda_x: ax * (prev.factors.x / next.factors.x),
            lambda_y: by * (prev.factors.y / next.factors.y),
            shear,
            cov_xx: rx * rx + ry * ry,
            cov_yy: y * y,
            cov_xy: ry * y,
            rate_sd: correlated_difference_std_dev(
                next.x * rx,
                next.x * ry + next.y * y,
                T::zero(),
            ),
        }
    }
}

fn centered_frequencies<T: Real>(m: usize, delta: T) -> Vec<T> {
    let half_m = m / 2;
    let d_omega = T::from_f64(2.0 * PI / (m as f64)) / delta;
    (0..m)
        .map(|u| d_omega * ((u as isize - half_m as isize) as f64))
        .collect()
}

/// Center the zero frequency with (-1)^(i+j) and pad the grid before the 2D FFT.
fn centered_spectrum<T: Real>(r_grid: &[T], n: usize, m: usize) -> Vec<Complex<T>> {
    let mut spec = vec![Complex::zero(); m * m];
    for i in 0..n {
        let sign_i = if i & 1 == 0 { 1.0 } else { -1.0 };
        for j in 0..n {
            let sign = if j & 1 == 0 { sign_i } else { -sign_i };
            spec[i * m + j] = Complex::from_real(r_grid[i * n + j] * sign);
        }
    }
    let mut row_buf = vec![Complex::zero(); m];
    for i in 0..n {
        let row = &mut spec[i * m..(i + 1) * m];
        radix2_fft_in_place(row, false);
    }
    for j in 0..m {
        for i in 0..m {
            row_buf[i] = spec[i * m + j];
        }
        radix2_fft_in_place(&mut row_buf, false);
        for i in 0..m {
            spec[i * m + j] = row_buf[i];
        }
    }

    spec
}

// Backward expectations and forward densities differ only in the sign
// of the translation phase in the Gaussian multiplier.
fn apply_transition<T: Real>(
    spec: &mut [Complex<T>],
    omegas: &[T],
    shift: T,
    trans: &G2Transition<T>,
) {
    let m = omegas.len();
    let dx = (T::one() - trans.lambda_x) * shift;
    let dy = (T::one() - trans.lambda_y) * shift;
    let shift_x: Vec<Complex<T>> = omegas.iter().map(|&om| cis(om * dx)).collect();
    let shift_y: Vec<Complex<T>> = omegas.iter().map(|&om| cis(om * dy)).collect();
    for u in 0..m {
        let ox = omegas[u];
        let sx = shift_x[u];
        let cxx_ox2 = trans.cov_xx * ox * ox;
        let two_cxy_ox = trans.cov_xy * ox * 2.0;
        for v in 0..m {
            let oy = omegas[v];
            let quad = cxx_ox2 + (two_cxy_ox + trans.cov_yy * oy) * oy;
            let gauss = (-quad * 0.5).exp();
            spec[u * m + v] = spec[u * m + v] * (sx * shift_y[v]) * gauss;
        }
    }
}

/// 2D backward Gaussian convolution via padded 2D FFT + separable 1D Bluestein Chirp-Z FrFT:
/// Apply the triangular shift between the y and x transforms.
fn convolve_2d_backward_bluestein<T: Real>(
    r_grid: &[T],
    n: usize,
    m: usize,
    w: T,
    delta: T,
    trans: &G2Transition<T>,
) -> Vec<T> {
    let mut spec = centered_spectrum(r_grid, n, m);
    let omega = centered_frequencies(m, delta);
    apply_transition(&mut spec, &omega, w, trans);
    // Separable 1D Bluestein FrFT along y (m -> n), then along x (m -> n).
    let plan_y = BluesteinPlan::new(m, n, trans.lambda_y / (m as f64));
    let plan_x = BluesteinPlan::new(m, n, trans.lambda_x / (m as f64));
    let mut scratch = vec![Complex::zero(); plan_y.fft_len];

    let post_y: Vec<Complex<T>> = (0..n)
        .map(|q| cis(-trans.lambda_y * (PI * q as f64)))
        .collect();
    let post_x: Vec<Complex<T>> = (0..n)
        .map(|p| cis(-trans.lambda_x * (PI * p as f64)))
        .collect();

    let mut mid = vec![Complex::zero(); m * n];
    let mut col_out = vec![Complex::zero(); n];
    for u in 0..m {
        plan_y.execute(&spec[u * m..(u + 1) * m], &mut col_out, &mut scratch);
        for q in 0..n {
            mid[u * n + q] =
                col_out[q] * post_y[q] * cis(omega[u] * trans.shear * (delta * (q as f64) - w));
        }
    }

    let inv_m2 = T::from_f64(1.0 / ((m * m) as f64));
    let mut col_in = vec![Complex::zero(); m];
    let mut out = vec![T::zero(); n * n];
    for q in 0..n {
        for u in 0..m {
            col_in[u] = mid[u * n + q];
        }
        plan_x.execute(&col_in, &mut col_out, &mut scratch);
        for p in 0..n {
            out[p * n + q] = (col_out[p] * post_x[p]).re * inv_m2;
        }
    }
    out
}

/// Integrate the first exercise premium against independent standard normals.
fn expectation_at_origin_2d_fft<T: Real>(r_grid: &[T], n: usize, m: usize, w: T, delta: T) -> T {
    let spec = centered_spectrum(r_grid, n, m);
    let shift: Vec<_> = centered_frequencies(m, delta)
        .into_iter()
        .map(|om| cis(om * w) * (-om * om * 0.5).exp())
        .collect();
    let mut total = T::zero();
    for u in 0..m {
        for v in 0..m {
            total += (spec[u * m + v] * (shift[u] * shift[v])).re;
        }
    }
    total / ((m * m) as f64)
}

/// Forward Chapman-Kolmogorov density propagation via separable 1D Bluestein FrFT + 2D IFFT:
/// pushes surviving density `f_surv` from `t_k` to `t_{k+1}` on the standardized N x N grid.
fn propagate_density_forward_2d_bluestein<T: Real>(
    f_surv: &[T],
    n: usize,
    m: usize,
    w: T,
    delta: T,
    trans: &G2Transition<T>,
) -> Vec<T> {
    // Transform the surviving density at scaled frequencies.
    let plan_y = BluesteinPlan::new(n, m, -trans.lambda_y / (m as f64));
    let plan_x = BluesteinPlan::new(n, m, -trans.lambda_x / (m as f64));
    let mut scratch = vec![Complex::zero(); plan_y.fft_len];

    let pre_y: Vec<Complex<T>> = (0..n)
        .map(|j| cis(trans.lambda_y * (PI * j as f64)))
        .collect();
    let pre_x: Vec<Complex<T>> = (0..n)
        .map(|i| cis(trans.lambda_x * (PI * i as f64)))
        .collect();

    // Transpose the backward sweeps and conjugate the shear phase.
    let omega = centered_frequencies(m, delta);
    let mut mid = vec![Complex::zero(); n * m];
    let mut input = vec![Complex::zero(); n];
    let mut col_out = vec![Complex::zero(); m];
    for j in 0..n {
        for i in 0..n {
            input[i] = pre_x[i] * f_surv[i * n + j];
        }
        plan_x.execute(&input, &mut col_out, &mut scratch);
        for u in 0..m {
            mid[u * n + j] =
                col_out[u] * pre_y[j] * cis(-omega[u] * trans.shear * (delta * (j as f64) - w));
        }
    }
    let mut spec = vec![Complex::zero(); m * m];
    for u in 0..m {
        plan_y.execute(
            &mid[u * n..(u + 1) * n],
            &mut spec[u * m..(u + 1) * m],
            &mut scratch,
        );
    }
    apply_transition(&mut spec, &omega, -w, trans);
    // Invert the transform and undo the centering.
    for u in 0..m {
        radix2_fft_in_place(&mut spec[u * m..(u + 1) * m], true);
    }
    for v in 0..n {
        for u in 0..m {
            col_out[u] = spec[u * m + v];
        }
        radix2_fft_in_place(&mut col_out, true);
        for u in 0..n {
            spec[u * m + v] = col_out[u];
        }
    }

    let mut out = vec![T::zero(); n * n];
    for p in 0..n {
        let sign_p = if p & 1 == 0 { 1.0 } else { -1.0 };
        for q in 0..n {
            let sign = if q & 1 == 0 { sign_p } else { -sign_p };
            out[p * n + q] = (spec[p * m + q].re * sign).max_val(T::zero());
        }
    }
    out
}

fn gaussian_probability<T: Real>(gap: T, sd: T) -> T {
    if sd.val() == 0. || (gap.val() / sd.val()).abs() > 80. {
        if gap.val() > 0. { T::one() } else { T::zero() }
    } else {
        (gap / sd).norm_cdf()
    }
}

// For two exercise dates condition on the forecast of the terminal rate.
// In that frame the two payoffs are (g + p X + q Y)+ and (g + v X + u Z)+,
// for independent standard normals X,Y,Z. Only X needs quadrature.
fn two_exercise<T: Real>(
    gap: T,
    first: &G2Date<T>,
    last: &G2Date<T>,
    step: &G2Transition<T>,
) -> Result<(T, T, T), G2FftError> {
    let vx = last.x * step.lambda_x;
    let vy = last.y * step.lambda_y + last.x * step.shear;
    let v = correlated_difference_std_dev(vx, vy, T::zero());
    let u = step.rate_sd;
    let call = |d, sd| ql_vol::bachelier_price(d, T::zero(), sd, T::one(), T::one(), true);
    let european = call(gap, last.sd);
    if v.val() == 0. {
        let extra = gap - european;
        let exercise = gaussian_probability(extra, first.sd);
        return Ok((
            european + call(extra, first.sd),
            exercise,
            gaussian_probability(-extra, first.sd) * gaussian_probability(gap, u),
        ));
    }
    let nx = vx / v;
    let ny = vy / v;
    let p = first.x * nx + first.y * ny;
    let transverse = first.x * ny - first.y * nx;
    let boundary = |x: T| {
        let m = gap + v * x;
        if m.val() > 0. {
            (p - v) * x - call(-m, u)
        } else {
            gap + p * x - call(m, u)
        }
    };
    let rank_one = transverse.val().abs() <= first.sd.val() * 1e-14;
    let q = if rank_one {
        T::zero()
    } else {
        transverse.abs()
    };
    // The boundary is concave. Split its two monotone pieces where the
    // exercise probabilities turn over, including narrow transition layers.
    let mut breaks = vec![-40., 40.];
    if p.val() > 0. && p.val() < v.val() {
        let peak = (u.val() * ql_math::inv_norm_cdf_f64(p.val() / v.val()) - gap.val()) / v.val();
        if peak.abs() < 40. {
            breaks.insert(1, peak);
        }
    }
    let c = T::from_f64;
    let mut cuts: Vec<T> = (-10..=10).map(|k| c((4 * k) as f64)).collect();
    for h in [-10., 0., 10.] {
        let x = (h * u.val() - gap.val()) / v.val();
        if x.abs() < 40. {
            cuts.push(c(x));
        }
    }
    let (mut value, mut early, mut late) = (european, T::zero(), T::zero());
    for ends in breaks.windows(2) {
        let lo = ends[0];
        let hi = ends[1];
        let eval = |x: f64| TapeScope::probe(|| boundary(c(x)).val());
        let (a, b) = (eval(lo), eval(hi));
        for z in [-10., -4., 0., 4., 10.] {
            if rank_one && z != 0. {
                continue;
            }
            let target = q.val() * z;
            if a.min(b) < target && target < a.max(b) {
                let root = if rank_one {
                    // A deterministic crossing moves with the inputs.
                    ql_math::brent_solve_ad_analytic(
                        boundary,
                        |x| {
                            let d = (gap + v * x) / u;
                            (
                                p - v * d.norm_cdf(),
                                -v.val() * (v.val() / u.val()) * d.val().norm_pdf(),
                            )
                        },
                        lo,
                        hi,
                        0.,
                        128,
                    )
                } else {
                    ql_math::brent_solve(|x| eval(x) - target, lo, hi, 0., 128).map(c)
                }
                .map_err(|_| G2FftError::ConvolutionFailed)?;
                if rank_one && T::needs_second_order() && transverse.has_nonzero_derivative_lanes()
                {
                    // Infinitesimal independent variance smooths a sharp
                    // crossing. Its price curvature is the density of the
                    // exercise advantage at zero (probabilities use its slope).
                    let x = root.val();
                    let d = (gap.val() + v.val() * x) / u.val();
                    let stop_slope = p.val() - v.val() * d.norm_cdf();
                    let q_slope = d.norm_pdf() * (v.val() / u.val());
                    let drift = x - v.val() / stop_slope * q_slope;
                    let movement = (transverse - transverse.val()) / stop_slope;
                    let mass = movement * movement * (x.norm_pdf() * 0.5);
                    value += mass * stop_slope.abs();
                    early += mass * (drift * stop_slope.signum());
                    late += mass * ((q_slope - drift * d.norm_cdf()) * stop_slope.signum());
                }
                cuts.push(root);
            }
        }
    }
    cuts.sort_by(|x, y| x.val().total_cmp(&y.val()));
    let rule = ql_math::quadrature::gauss_legendre(24);
    for pair in cuts.windows(2) {
        let half = (pair[1] - pair[0]) * 0.5;
        let mid = pair[0] + half;
        for (&node, &w) in rule.nodes().iter().zip(rule.weights()) {
            let x = mid + half * node;
            let density = half * x.norm_pdf() * w;
            let d = boundary(x);
            value += density * call(d, q);
            let stop = gaussian_probability(d, q);
            early += density * stop;
            let wait = if rank_one {
                T::one() - stop
            } else {
                gaussian_probability(-d, q)
            };
            late += density * wait * gaussian_probability(gap + v * x, u);
        }
    }
    Ok((value, early, late))
}

/// Price a 2-factor G2++ Bermudan rate option by Gaussian backward convolution
/// (2D padded FFT + separable Bluestein Chirp-Z FrFT on standardized OU coordinates)
/// and forward survival-conditioned exercise probability propagation.
/// One exercise uses a European formula and two use conditional normal
/// integration. Three or more dates use the grid unless waiting is optimal
/// by the martingale property.
/// The discount applies once to all exercise dates. The grid calculation
/// smooths the exercise decision at one ten-thousandth of the rate deviation.
pub fn try_price_g2_bermudan_fft<T: Real>(
    s: &G2BermudanFftSpec<T>,
) -> Result<G2BermudanFftReport<T>, G2FftError> {
    TapeScope::rollback_on_err(|| {
        let scalars = [
            s.forward,
            s.strike,
            s.maturity,
            s.mean_reversion_a,
            s.mean_reversion_b,
            s.sigma_a,
            s.sigma_b,
            s.correlation,
            s.grid_width,
            s.discount,
        ];
        if scalars.iter().any(|x| !x.all_lanes_finite())
            || s.forward.val() <= 0.0
            || s.strike.val() <= 0.0
            || s.maturity.val() <= 0.0
            || s.mean_reversion_a.val() < 0.0
            || s.mean_reversion_b.val() < 0.0
            || s.sigma_a.val() < 0.0
            || s.sigma_b.val() < 0.0
            || s.correlation.val().abs() >= 1.0
            || s.grid_size < 4
            || s.grid_size > 512
            || s.grid_width.val() <= 0.0
            || s.discount.val() < 0.0
            || s.exercise_times.is_empty()
        {
            return Err(G2FftError::InvalidInput("invalid G2 specification"));
        }
        for (idx, &t) in s.exercise_times.iter().enumerate() {
            if !t.all_lanes_finite() || t.val() <= 0.0 || t.val() > s.maturity.val() + 1e-12 {
                return Err(G2FftError::InvalidInput("invalid exercise time"));
            }
            if idx > 0 && t.val() <= s.exercise_times[idx - 1].val() {
                return Err(G2FftError::InvalidInput(
                    "exercise times must be strictly increasing",
                ));
            }
        }

        let n_ex = s.exercise_times.len();
        let last = n_ex - 1;
        let gap = s.forward - s.strike;

        // Deterministic limit: both factor volatilities are zero.
        if s.sigma_a.val() == 0.0 && s.sigma_b.val() == 0.0 {
            let intrinsic = s.discount * gap.max_val(T::zero());
            if !intrinsic.all_lanes_finite() {
                return Err(G2FftError::ConvolutionFailed);
            }
            let mut probs = vec![T::zero(); n_ex];
            if s.forward.val() > s.strike.val() {
                probs[0] = T::one();
            }
            return Ok(G2BermudanFftReport {
                price: intrinsic,
                exercise_probability: probs,
                grid_size: s.grid_size,
                used_bluestein: false,
            });
        }

        // With no mean reversion the rate is a martingale. Convexity
        // makes waiting for the last date optimal at every state.
        let martingale_factor = |speed: T, sigma: T| speed.val() == 0. || sigma.val() == 0.;
        if n_ex == 1
            || (martingale_factor(s.mean_reversion_a, s.sigma_a)
                && martingale_factor(s.mean_reversion_b, s.sigma_b))
        {
            let sd = G2Date::new(s, s.exercise_times[last]).sd;
            let price = ql_vol::bachelier_price(gap, T::zero(), sd, T::one(), s.discount, true);
            let prob = gaussian_probability(gap, sd);
            if !price.all_lanes_finite() || !prob.all_lanes_finite() {
                return Err(G2FftError::ConvolutionFailed);
            }
            let mut exercise_probability = vec![T::zero(); n_ex];
            exercise_probability[last] = prob;
            return Ok(G2BermudanFftReport {
                price,
                exercise_probability,
                grid_size: s.grid_size,
                used_bluestein: false,
            });
        }

        let dates: Vec<_> = s
            .exercise_times
            .iter()
            .map(|&t| G2Date::new(s, t))
            .collect();
        let terminal = &dates[last];
        if n_ex == 2 {
            let step = G2Transition::new(s, &dates[0], terminal);
            let (value, early, late) = two_exercise(gap, &dates[0], terminal, &step)?;
            let price = s.discount * value;
            if ![price, early, late].iter().all(Real::all_lanes_finite) {
                return Err(G2FftError::ConvolutionFailed);
            }
            let early = early.min_val(T::one());
            return Ok(G2BermudanFftReport {
                price,
                exercise_probability: vec![early, late.min_val(T::one() - early)],
                grid_size: s.grid_size,
                used_bluestein: false,
            });
        }
        let n = s.grid_size;
        let m = (2 * n).next_power_of_two();
        let w = s.grid_width;
        let delta = (w * 2.0) / ((n - 1) as f64);
        let nodes: Vec<T> = (0..n).map(|i| -w + delta * (i as f64)).collect();

        let mut stopping = vec![vec![(T::zero(), T::zero()); n * n]; last];

        // Propagate only the premium over waiting until the final date.
        // The exact terminal European removes the payoff kink from the FFT.
        let mut premium = vec![T::zero(); n * n];
        for k in (0..last).rev() {
            let today = &dates[k];
            let to_last = G2Transition::new(s, today, terminal);
            if k + 1 < last {
                let step = G2Transition::new(s, today, &dates[k + 1]);
                premium = convolve_2d_backward_bluestein(&premium, n, m, w, delta, &step);
            }
            let eps = today.sd * 1e-4;
            let scale_x = terminal.x * to_last.lambda_x;
            let scale_y = terminal.y * to_last.lambda_y + terminal.x * to_last.shear;
            for (i, &x) in nodes.iter().enumerate() {
                for (j, &y) in nodes.iter().enumerate() {
                    let idx = i * n + j;
                    let mean = gap + scale_x * x + scale_y * y;
                    let european = ql_vol::bachelier_price(
                        mean,
                        T::zero(),
                        to_last.rate_sd,
                        T::one(),
                        T::one(),
                        true,
                    );
                    let carry = premium[idx].max_val(T::zero());
                    let advantage = gap + today.x * x + today.y * y - european - carry;
                    premium[idx] = carry + softplus_pos(advantage, eps);
                    let indicator = smooth_indicator(advantage, eps);
                    stopping[k][idx] = (
                        indicator,
                        indicator * gaussian_probability(mean, to_last.rate_sd),
                    );
                }
            }
        }
        let base = ql_vol::bachelier_price(gap, T::zero(), terminal.sd, T::one(), T::one(), true);
        let excess = expectation_at_origin_2d_fft(&premium, n, m, w, delta);
        let price = s.discount * (base + excess.max_val(T::zero()));

        // Forward survival pass. Subtract the final in-the-money probability
        // already accounted for by each earlier stopping event.
        let mut terminal_prob = gaussian_probability(gap, terminal.sd);
        let mut weights: Vec<_> = nodes.iter().map(|&x| x.norm_pdf()).collect();
        let norm = weights.iter().copied().fold(T::zero(), |a, b| a + b);
        if norm.val() <= 0. {
            return Err(G2FftError::ConvolutionFailed);
        }
        for weight in &mut weights {
            *weight /= norm;
        }
        let mut survival = vec![T::zero(); n * n];
        for i in 0..n {
            for j in 0..n {
                survival[i * n + j] = weights[i] * weights[j];
            }
        }
        let mut probs = Vec::with_capacity(n_ex);
        let mut remaining = T::one();
        for k in 0..last {
            let mut pk = T::zero();
            let mut missed = T::zero();
            for (idx, mass) in survival.iter_mut().enumerate() {
                let (e, joint) = stopping[k][idx];
                pk += *mass * e;
                missed += *mass * joint;
                *mass *= T::one() - e;
            }
            terminal_prob -= missed;
            pk = pk.max_val(T::zero()).min_val(remaining);
            remaining -= pk;
            probs.push(pk);
            if k + 1 < last {
                let step = G2Transition::new(s, &dates[k], &dates[k + 1]);
                survival = propagate_density_forward_2d_bluestein(&survival, n, m, w, delta, &step);
                let mass = survival.iter().copied().fold(T::zero(), |a, b| a + b);
                if mass.val() > 0. {
                    let scale = remaining / mass;
                    for p in &mut survival {
                        *p *= scale;
                    }
                }
            }
        }
        probs.push(terminal_prob.max_val(T::zero()).min_val(remaining));
        if !price.all_lanes_finite() || probs.iter().any(|p| !p.all_lanes_finite()) {
            return Err(G2FftError::ConvolutionFailed);
        }

        Ok(G2BermudanFftReport {
            price,
            exercise_probability: probs,
            grid_size: s.grid_size,
            used_bluestein: true,
        })
    })
}

pub fn price_g2_bermudan_fft<T: Real>(
    s: &G2BermudanFftSpec<T>,
) -> Result<G2BermudanFftReport<T>, G2FftError> {
    try_price_g2_bermudan_fft(s)
}

impl<T: Real> CheyetteCirSmileReport<T> {
    fn checked(self) -> Result<Self, G2FftError> {
        if [self.price, self.implied_volatility, self.delta, self.gamma]
            .iter()
            .all(Real::all_lanes_finite)
        {
            Ok(self)
        } else {
            Err(G2FftError::ConvolutionFailed)
        }
    }
}

/// Price a Cheyette--CIR forward rate call by the Fourier-cosine method.
/// The rate volatility is the initial standard deviation, whereas the
/// long-run level is a variance. Implied volatility is quoted in Black units.
/// The method uses a cumulant window and checks spectral decay on that window.
pub fn try_price_cheyette_cir_smile<T: Real>(
    s: &CheyetteCirSmileSpec<T>,
) -> Result<CheyetteCirSmileReport<T>, G2FftError> {
    TapeScope::rollback_on_err(|| {
        let scalars = [
            s.forward,
            s.strike,
            s.maturity,
            s.rate_vol,
            s.variance_mean_reversion,
            s.variance_long_run,
            s.variance_vol_of_vol,
            s.correlation,
        ];
        if scalars.iter().any(|x| !x.all_lanes_finite())
            || s.forward.val() <= 0.0
            || s.strike.val() <= 0.0
            || s.maturity.val() <= 0.0
            || s.rate_vol.val() < 0.0
            || s.variance_mean_reversion.val() < 0.0
            || s.variance_long_run.val() < 0.0
            || s.variance_vol_of_vol.val() < 0.0
            || s.correlation.val().abs() >= 1.0
        {
            return Err(G2FftError::InvalidInput(
                "invalid Cheyette-CIR specification",
            ));
        }

        let f = s.forward;
        let k = s.strike;
        let t = s.maturity;
        let kappa = s.variance_mean_reversion;
        let theta = s.variance_long_run;
        let xi = s.variance_vol_of_vol;
        let passive_zero = |x: T| x.val() == 0. && !x.has_nonzero_derivative_lanes();

        // When variance is deterministic, integrate the two nonnegative
        // contributions separately. Do not square a tiny initial volatility.
        if passive_zero(xi)
            || (passive_zero(s.rate_vol) && (passive_zero(kappa) || passive_zero(theta)))
        {
            let (initial, drift) = mean_reverting_weights(kappa * t);
            let vol = if passive_zero(kappa) {
                s.rate_vol
            } else if passive_zero(theta) {
                s.rate_vol * initial.sqrt()
            } else if theta.val() > 0. && drift.val() > 0. {
                correlated_difference_std_dev(
                    s.rate_vol * initial.sqrt(),
                    theta.sqrt() * drift.sqrt(),
                    T::zero(),
                )
            } else {
                (s.rate_vol * s.rate_vol * initial + theta * drift).sqrt()
            };
            let (price, delta, gamma) = if vol.val() == 0. {
                let gap = f - k;
                (
                    ql_vol::black76_undiscounted(f, k, vol, t, true),
                    if gap.val() > 0. { T::one() } else { T::zero() },
                    T::zero(),
                )
            } else {
                let (price, delta, gamma, ..) = black76_greeks(f, k, vol, t, T::one(), true);
                (price, delta, gamma)
            };
            return CheyetteCirSmileReport {
                price,
                delta,
                gamma,
                implied_volatility: vol,
            }
            .checked();
        }

        let params = HestonParams {
            v0: s.rate_vol * s.rate_vol,
            kappa,
            theta,
            sigma_v: xi,
            rho: s.correlation,
        };
        let engine = CosHestonEngine {
            n_terms: 65536,
            l_trunc: 20.,
        };
        let (a, b) = engine.log_return_window(&params, T::zero(), T::zero(), t);
        let width = b - a;
        let strike_log = log_ratio(k, f);
        if !params.is_valid() || !width.all_lanes_finite() || width.val() <= 0. {
            return Err(G2FftError::ConvolutionFailed);
        }
        if strike_log.val() <= a.val() || strike_log.val() >= b.val() {
            return CheyetteCirSmileReport {
                price: (f - k).max_val(T::zero()),
                implied_volatility: T::zero(),
                delta: if f.val() > k.val() {
                    T::one()
                } else {
                    T::zero()
                },
                gamma: T::zero(),
            }
            .checked();
        }

        // Integrate the dimensionless put, the cash digital and the density
        // in one pass. The n=0 Fourier coefficient has half weight.
        let lower = a - strike_log;
        let em1 = lower.exp_m1();
        let mut put = cos_put_vk_zero_unscaled(lower, em1) * 0.5;
        let mut cash = -lower * 0.5;
        let mut density = T::from_f64(0.5);
        let mut converged = false;
        for n in 1..=engine.n_terms {
            let om = T::from_f64(n as f64 * PI) / width;
            let cf = params.char_func_unit_spot(Complex::from_real(om), T::zero(), T::zero(), t);
            let coefficient = (cf * cis(-om * a)).re;
            let phase = cis(-om * lower);
            put += coefficient * cos_put_vk_phasor_unscaled(em1, om, phase.re, phase.im);
            cash += coefficient * (phase.im / om);
            density += coefficient * phase.re;
            // Gamma depends directly on the density. A small option price
            // coefficient alone cannot establish that the series has decayed.
            if n % 32 == 0 && cf.re.val().hypot(cf.im.val()) < 1e-19 {
                converged = true;
                break;
            }
        }
        if !converged {
            return Err(G2FftError::ConvolutionFailed);
        }
        let norm = T::from_f64(2.) / width;
        let put_value = k * (put * norm);
        let gap = f - k;
        let price = put_value + gap;
        let delta = T::one() - (k / f) * ((cash - put) * norm);
        let gamma = (k / f) * (density * norm) / f;
        let call = gap.val() <= 0.;
        let premium = if call { price } else { put_value };
        let implied_volatility =
            implied_black_vol(f, k, t, premium, call).map_err(|_| G2FftError::ConvolutionFailed)?;
        CheyetteCirSmileReport {
            price,
            implied_volatility,
            delta,
            gamma,
        }
        .checked()
    })
}
