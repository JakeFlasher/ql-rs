//! Two-factor G2++ Gaussian backward FFT/Bluestein convolution for Bermudan rate
//! options and Cheyette--CIR stochastic-volatility rate smile via exact COS Fourier pricing.

use ql_ad::{Real, TapeScope, try_ift_lift_1d};
use ql_math::ou_moments::decay_ratio;
use ql_models::{Complex, HestonParams};
use ql_vol::{OptionletModel, black76_undiscounted};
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
        let w_len = Complex::new(T::from_f64(angle.cos()), T::from_f64(angle.sin()));
        for start in (0..n).step_by(len) {
            let mut w = Complex::one();
            for k in 0..half {
                let u = buf[start + k];
                let v = buf[start + k + half] * w;
                buf[start + k] = u + v;
                buf[start + k + half] = u - v;
                w = w * w_len;
            }
        }
        len <<= 1;
    }
    if inverse {
        let inv_n = T::from_f64(1.0 / n as f64);
        for slot in buf.iter_mut() {
            *slot = *slot * inv_n;
        }
    }
}

/// Precomputed chirp tables for a 1D Bluestein Chirp-Z Transform:
/// `Y[k] = sum_{n=0}^{in_len-1} a[n] * exp(i * 2 * pi * alpha * n * k)`, `k = 0..out_len`.
struct BluesteinPlan<T: Real> {
    in_len: usize,
    out_len: usize,
    fft_len: usize,
    chirp_in: Vec<Complex<T>>,
    chirp_out: Vec<Complex<T>>,
    kernel_fft: Vec<Complex<T>>,
}

impl<T: Real> BluesteinPlan<T> {
    fn new(in_len: usize, out_len: usize, alpha: T) -> Self {
        let fft_len = (in_len + out_len - 1).next_power_of_two();
        let pi_alpha = alpha * PI;
        let mut chirp_in = Vec::with_capacity(in_len);
        for n in 0..in_len {
            let n2 = (n * n) as f64;
            chirp_in.push(cis(pi_alpha * n2));
        }
        let mut chirp_out = Vec::with_capacity(out_len);
        for k in 0..out_len {
            let k2 = (k * k) as f64;
            chirp_out.push(cis(pi_alpha * k2));
        }
        let mut kernel = vec![Complex::zero(); fft_len];
        kernel[0] = Complex::one();
        let max_lag = in_len.max(out_len);
        for j in 1..max_lag {
            let c = cis(-pi_alpha * ((j * j) as f64));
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
            chirp_in,
            chirp_out,
            kernel_fft: kernel,
        }
    }

    fn execute(&self, input: &[Complex<T>], out: &mut [Complex<T>], scratch: &mut [Complex<T>]) {
        debug_assert_eq!(input.len(), self.in_len);
        debug_assert_eq!(out.len(), self.out_len);
        debug_assert_eq!(scratch.len(), self.fft_len);
        for n in 0..self.in_len {
            scratch[n] = input[n] * self.chirp_in[n];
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
            out[k] = scratch[k] * self.chirp_out[k];
        }
    }
}

// ---------------------------------------------------------------------------
// 2D G2++ Gaussian Backward Convolution & Forward Survival Density Engine
// ---------------------------------------------------------------------------

#[inline]
fn bachelier_call_from_diff<T: Real>(diff: T, std_dev: T) -> T {
    if std_dev.val() <= 1e-14 {
        return diff.max_val(T::zero());
    }
    let d = diff / std_dev;
    diff * d.norm_cdf() + std_dev * d.norm_pdf()
}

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

struct G2Transition<T: Real> {
    lambda_x: T,
    lambda_y: T,
    cov_xx: T,
    cov_yy: T,
    cov_xy: T,
}

/// Exact OU standardized transition from `t_prev` to `t_next`:
/// `x~(t_next) = lambda_x * x~(t_prev) + eps_x`,
/// `y~(t_next) = lambda_y * y~(t_prev) + eps_y`,
/// completely independent of `(sigma_a, sigma_b)` so the 1F limit `sigma_b -> 0` is smooth.
fn g2_standardized_transition<T: Real>(
    a: T,
    b: T,
    rho: T,
    t_prev: T,
    t_next: T,
) -> G2Transition<T> {
    let dt = t_next - t_prev;
    let da_prev = t_prev * decay_ratio(a * (t_prev * 2.0));
    let da_next = t_next * decay_ratio(a * (t_next * 2.0));
    let db_prev = t_prev * decay_ratio(b * (t_prev * 2.0));
    let db_next = t_next * decay_ratio(b * (t_next * 2.0));
    let da_dt = dt * decay_ratio(a * (dt * 2.0));
    let db_dt = dt * decay_ratio(b * (dt * 2.0));
    let dab_dt = dt * decay_ratio((a + b) * dt);

    let lambda_x = (-a * dt).exp() * (da_prev / da_next).sqrt();
    let lambda_y = (-b * dt).exp() * (db_prev / db_next).sqrt();
    let cov_xx = da_dt / da_next;
    let cov_yy = db_dt / db_next;
    let cov_xy = rho * dab_dt / (da_next * db_next).sqrt();
    G2Transition {
        lambda_x,
        lambda_y,
        cov_xx,
        cov_yy,
        cov_xy,
    }
}

/// 2D backward Gaussian convolution via padded 2D FFT + separable 1D Bluestein Chirp-Z FrFT:
/// computes `E[R(lambda_x * x_p + eps_x, lambda_y * y_q + eps_y)]` on the N x N grid.
#[allow(clippy::too_many_arguments)]
fn convolve_2d_backward_bluestein<T: Real>(
    r_grid: &[T],
    n: usize,
    m: usize,
    w: T,
    delta: T,
    trans: &G2Transition<T>,
) -> Vec<T> {
    let half_m = m / 2;
    let d_omega = T::from_f64(2.0 * PI / (m as f64)) / delta;
    let omegas: Vec<T> = (0..m)
        .map(|u| d_omega * ((u as isize - half_m as isize) as f64))
        .collect();

    // Step 1: Forward 2D radix-2 FFT of (-1)^(i+j) * R[i, j] padded to m x m.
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

    // Step 2: Multiply by exact 2D Gaussian characteristic function and combined shift phase
    // exp(+i * omega_u * (1 - lambda_x) * W + i * omega_v * (1 - lambda_y) * W).
    let shift_x: Vec<Complex<T>> = omegas
        .iter()
        .map(|&om| cis(om * ((T::one() - trans.lambda_x) * w)))
        .collect();
    let shift_y: Vec<Complex<T>> = omegas
        .iter()
        .map(|&om| cis(om * ((T::one() - trans.lambda_y) * w)))
        .collect();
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

    // Step 3: Separable 1D Bluestein FrFT along y (m -> n), then along x (m -> n).
    let plan_y = BluesteinPlan::new(m, n, trans.lambda_y / (m as f64));
    let plan_x = BluesteinPlan::new(m, n, trans.lambda_x / (m as f64));
    let mut scratch_y = vec![Complex::zero(); plan_y.fft_len];
    let mut scratch_x = vec![Complex::zero(); plan_x.fft_len];

    let post_y: Vec<Complex<T>> = (0..n)
        .map(|q| cis(-trans.lambda_y * (PI * q as f64)))
        .collect();
    let post_x: Vec<Complex<T>> = (0..n)
        .map(|p| cis(-trans.lambda_x * (PI * p as f64)))
        .collect();

    let mut mid = vec![Complex::zero(); m * n];
    let mut col_out = vec![Complex::zero(); n];
    for u in 0..m {
        plan_y.execute(&spec[u * m..(u + 1) * m], &mut col_out, &mut scratch_y);
        for q in 0..n {
            mid[u * n + q] = col_out[q] * post_y[q];
        }
    }

    let inv_m2 = T::from_f64(1.0 / ((m * m) as f64));
    let mut col_in = vec![Complex::zero(); m];
    let mut out = vec![T::zero(); n * n];
    for q in 0..n {
        for u in 0..m {
            col_in[u] = mid[u * n + q];
        }
        plan_x.execute(&col_in, &mut col_out, &mut scratch_x);
        for p in 0..n {
            out[p * n + q] = (col_out[p] * post_x[p]).re * inv_m2;
        }
    }
    out
}

/// Evaluate `E[R(x~(t_0), y~(t_0))]` at origin `(0, 0)` from the N x N grid at `t_0`
/// using the exact 2D Fourier integral (non-singular for all `|rho_0| < 1` and `sigma_b -> 0`).
fn expectation_at_origin_2d_fft<T: Real>(
    r_grid: &[T],
    n: usize,
    m: usize,
    w: T,
    delta: T,
    rho_0: T,
) -> T {
    let half_m = m / 2;
    let d_omega = T::from_f64(2.0 * PI / (m as f64)) / delta;
    let omegas: Vec<T> = (0..m)
        .map(|u| d_omega * ((u as isize - half_m as isize) as f64))
        .collect();

    let mut spec = vec![Complex::zero(); m * m];
    for i in 0..n {
        let sign_i = if i & 1 == 0 { 1.0 } else { -1.0 };
        for j in 0..n {
            let sign = if j & 1 == 0 { sign_i } else { -sign_i };
            spec[i * m + j] = Complex::from_real(r_grid[i * n + j] * sign);
        }
    }
    for i in 0..n {
        radix2_fft_in_place(&mut spec[i * m..(i + 1) * m], false);
    }
    let mut col_buf = vec![Complex::zero(); m];
    for j in 0..m {
        for i in 0..m {
            col_buf[i] = spec[i * m + j];
        }
        radix2_fft_in_place(&mut col_buf, false);
        for i in 0..m {
            spec[i * m + j] = col_buf[i];
        }
    }

    let shift: Vec<Complex<T>> = omegas.iter().map(|&om| cis(om * w)).collect();
    let mut total = T::zero();
    for u in 0..m {
        let ox = omegas[u];
        let sx = shift[u];
        let ox2 = ox * ox;
        let two_rho_ox = rho_0 * ox * 2.0;
        for v in 0..m {
            let oy = omegas[v];
            let gauss = (-(ox2 + (two_rho_ox + oy) * oy) * 0.5).exp();
            total += (spec[u * m + v] * (sx * shift[v])).re * gauss;
        }
    }
    total / ((m * m) as f64)
}

/// Forward Chapman-Kolmogorov density propagation via separable 1D Bluestein FrFT + 2D IFFT:
/// pushes surviving density `f_surv` from `t_k` to `t_{k+1}` on the standardized N x N grid.
#[allow(clippy::too_many_arguments)]
fn propagate_density_forward_2d_bluestein<T: Real>(
    f_surv: &[T],
    n: usize,
    m: usize,
    w: T,
    delta: T,
    trans: &G2Transition<T>,
) -> Vec<T> {
    let half_m = m / 2;
    let d_omega = T::from_f64(2.0 * PI / (m as f64)) / delta;
    let omegas: Vec<T> = (0..m)
        .map(|u| d_omega * ((u as isize - half_m as isize) as f64))
        .collect();

    // Step 1: Forward 2D Bluestein FrFT of f_surv at scaled frequencies (-lambda_x * omega, -lambda_y * omega).
    let plan_y = BluesteinPlan::new(n, m, -trans.lambda_y / (m as f64));
    let plan_x = BluesteinPlan::new(n, m, -trans.lambda_x / (m as f64));
    let mut scratch_y = vec![Complex::zero(); plan_y.fft_len];
    let mut scratch_x = vec![Complex::zero(); plan_x.fft_len];

    let pre_y: Vec<Complex<T>> = (0..n)
        .map(|j| cis(trans.lambda_y * (PI * j as f64)))
        .collect();
    let pre_x: Vec<Complex<T>> = (0..n)
        .map(|i| cis(trans.lambda_x * (PI * i as f64)))
        .collect();

    let mut mid = vec![Complex::zero(); n * m];
    let mut row_in = vec![Complex::zero(); n];
    let mut row_out = vec![Complex::zero(); m];
    for i in 0..n {
        for j in 0..n {
            row_in[j] = pre_y[j] * f_surv[i * n + j];
        }
        plan_y.execute(&row_in, &mut row_out, &mut scratch_y);
        mid[i * m..(i + 1) * m].copy_from_slice(&row_out);
    }

    let mut spec = vec![Complex::zero(); m * m];
    let mut col_in = vec![Complex::zero(); n];
    let mut col_out = vec![Complex::zero(); m];
    for v in 0..m {
        for i in 0..n {
            col_in[i] = mid[i * m + v] * pre_x[i];
        }
        plan_x.execute(&col_in, &mut col_out, &mut scratch_x);
        for u in 0..m {
            spec[u * m + v] = col_out[u];
        }
    }

    // Step 2: Multiply by exact 2D Gaussian CF and combined phase exp(-i * omega * (1 - lambda) * W).
    let shift_x: Vec<Complex<T>> = omegas
        .iter()
        .map(|&om| cis(-om * ((T::one() - trans.lambda_x) * w)))
        .collect();
    let shift_y: Vec<Complex<T>> = omegas
        .iter()
        .map(|&om| cis(-om * ((T::one() - trans.lambda_y) * w)))
        .collect();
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

    // Step 3: Standard 2D radix-2 IFFT back to grid nodes (includes 1/m^2).
    for u in 0..m {
        radix2_fft_in_place(&mut spec[u * m..(u + 1) * m], true);
    }
    let mut col_buf = vec![Complex::zero(); m];
    for v in 0..n {
        for u in 0..m {
            col_buf[u] = spec[u * m + v];
        }
        radix2_fft_in_place(&mut col_buf, true);
        for u in 0..n {
            spec[u * m + v] = col_buf[u];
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

/// Price a 2-factor G2++ Bermudan rate option by exact 2D Gaussian backward convolution
/// (2D padded FFT + separable Bluestein Chirp-Z FrFT on standardized OU coordinates)
/// and forward survival-conditioned exercise probability propagation.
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
        let a = s.mean_reversion_a;
        let b = s.mean_reversion_b;
        let sa = s.sigma_a;
        let sb = s.sigma_b;
        let rho = s.correlation;
        let disc = s.discount;

        // Co-terminal yield loadings w_a(t_k) = B(a, T - t_k)/(T - t_k), w_b(t_k) = B(b, T - t_k)/(T - t_k)
        // and standardized factor scales s_x(t_k), s_y(t_k) so R(t_k) = F + coeff_x * x~ + coeff_y * y~.
        let mut coeff_x = Vec::with_capacity(n_ex);
        let mut coeff_y = Vec::with_capacity(n_ex);
        let mut rho_t = Vec::with_capacity(n_ex);
        let mut rate_std = Vec::with_capacity(n_ex);
        for &tk in &s.exercise_times {
            let rem = (s.maturity - tk).max_val(T::zero());
            let wa = decay_ratio(a * rem);
            let wb = decay_ratio(b * rem);
            let da = tk * decay_ratio(a * (tk * 2.0));
            let db = tk * decay_ratio(b * (tk * 2.0));
            let dab = tk * decay_ratio((a + b) * tk);
            let cx = wa * sa * da.sqrt();
            let cy = wb * sb * db.sqrt();
            let rk = rho * dab / (da * db).sqrt();
            let var_r = (cx * cx + cy * cy + cx * cy * rk * 2.0).max_val(T::zero());
            coeff_x.push(cx);
            coeff_y.push(cy);
            rho_t.push(rk);
            rate_std.push(var_r.sqrt());
        }

        // Deterministic limit: both factor volatilities are zero.
        if sa.val() == 0.0 && sb.val() == 0.0 {
            let intrinsic = disc * (s.forward - s.strike).max_val(T::zero());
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

        // Single-exercise option: exact closed-form 2F G2++ Gaussian (Bachelier) price & exercise prob.
        if n_ex == 1 {
            let diff = s.forward - s.strike;
            let sd = rate_std[0];
            let price = disc * bachelier_call_from_diff(diff, sd);
            let prob = if sd.val() <= 1e-14 {
                if diff.val() > 0.0 {
                    T::one()
                } else {
                    T::zero()
                }
            } else {
                (diff / sd).norm_cdf()
            };
            if !price.all_lanes_finite() || !prob.all_lanes_finite() {
                return Err(G2FftError::ConvolutionFailed);
            }
            return Ok(G2BermudanFftReport {
                price,
                exercise_probability: vec![prob],
                grid_size: s.grid_size,
                used_bluestein: !s.grid_size.is_power_of_two(),
            });
        }

        let n = s.grid_size;
        let m = (2 * n).next_power_of_two();
        let w = s.grid_width;
        let delta = (w * 2.0) / ((n - 1) as f64);
        let nodes: Vec<T> = (0..n).map(|i| -w + delta * (i as f64)).collect();

        // Precompute exact OU standardized transitions between adjacent exercise dates.
        let mut transitions = Vec::with_capacity(n_ex - 1);
        for k in 0..(n_ex - 1) {
            transitions.push(g2_standardized_transition(
                a,
                b,
                rho,
                s.exercise_times[k],
                s.exercise_times[k + 1],
            ));
        }

        // Store exercise indicators e_k(i, j) in [0, 1] during backward sweep for forward survival pass.
        let mut ex_indicators = vec![vec![T::zero(); n * n]; n_ex];

        // Last exercise date k = n_ex - 1: terminal continuation excess R_{n_ex - 1} == 0 identically.
        let last = n_ex - 1;
        let eps_last = (rate_std[last] * 1e-4).max_val(T::from_f64(1e-12));
        for i in 0..n {
            for j in 0..n {
                let gap =
                    (s.forward - s.strike) + coeff_x[last] * nodes[i] + coeff_y[last] * nodes[j];
                ex_indicators[last][i * n + j] = smooth_indicator(gap, eps_last);
            }
        }

        let mut r_next = vec![T::zero(); n * n];
        let mut has_r_next = false;

        // Backward induction from k = n_ex - 2 down to 0.
        for k in (0..last).rev() {
            let tr = &transitions[k];
            let cx_next = coeff_x[k + 1];
            let cy_next = coeff_y[k + 1];
            // Exact conditional standard deviation of R(t_{k+1}) given (x~(t_k), y~(t_k)).
            let step_var = (cx_next * cx_next * tr.cov_xx
                + cy_next * cy_next * tr.cov_yy
                + cx_next * cy_next * tr.cov_xy * 2.0)
                .max_val(T::zero());
            let step_sd = step_var.sqrt();

            // Exact 2D Bluestein FFT convolution of continuation excess R_{k+1} (vanishes on all 4 edges).
            let conv_r = if has_r_next {
                convolve_2d_backward_bluestein(&r_next, n, m, w, delta, tr)
            } else {
                vec![T::zero(); n * n]
            };

            let eps_k = (disc * rate_std[k] * 1e-4).max_val(T::from_f64(1e-12));
            let mut r_curr = vec![T::zero(); n * n];
            let base_diff = s.forward - s.strike;
            let scale_x_cond = cx_next * tr.lambda_x;
            let scale_y_cond = cy_next * tr.lambda_y;

            for (i, &xi) in nodes.iter().enumerate() {
                for (j, &yj) in nodes.iter().enumerate() {
                    let idx = i * n + j;
                    // Exact analytical conditional Bachelier expectation of h_{k+1} + FFT-convolved excess.
                    let cond_mean_diff = base_diff + scale_x_cond * xi + scale_y_cond * yj;
                    let cont_val =
                        disc * bachelier_call_from_diff(cond_mean_diff, step_sd) + conv_r[idx];
                    let ex_val =
                        disc * (base_diff + coeff_x[k] * xi + coeff_y[k] * yj).max_val(T::zero());
                    let excess = cont_val - ex_val;
                    r_curr[idx] = softplus_pos(excess, eps_k);
                    // Exercise when ex_val > cont_val (and ex_val > 0).
                    let ex_ind = smooth_indicator(-excess, eps_k)
                        * smooth_indicator(
                            base_diff + coeff_x[k] * xi + coeff_y[k] * yj,
                            (rate_std[k] * 1e-4).max_val(T::from_f64(1e-12)),
                        );
                    ex_indicators[k][idx] = ex_ind;
                }
            }
            r_next = r_curr;
            has_r_next = true;
        }

        // Final step from t_0 back to origin t = 0:
        // V(0, 0) = E[h_0(x~(t_0), y~(t_0))] (exact closed-form Bachelier) + E[R_0(x~(t_0), y~(t_0))] (2D FFT).
        let base_t0 = disc * bachelier_call_from_diff(s.forward - s.strike, rate_std[0]);
        let excess_t0 = expectation_at_origin_2d_fft(&r_next, n, m, w, delta, rho_t[0]);
        let price = (base_t0 + excess_t0).max_val(T::zero());

        // Forward survival-conditioned exercise probability propagation.
        let r0 = rho_t[0];
        let one_m_r02 = (T::one() - r0 * r0).max_val(T::from_f64(1e-14));
        let inv_norm = T::one() / (T::from_f64(2.0 * PI) * one_m_r02.sqrt());
        let mut density = vec![T::zero(); n * n];
        let mut mass0 = T::zero();
        let d2 = delta * delta;
        for i in 0..n {
            let xi = nodes[i];
            for j in 0..n {
                let yj = nodes[j];
                let q = (xi * xi - r0 * xi * yj * 2.0 + yj * yj) / (one_m_r02 * 2.0);
                let val = inv_norm * (-q).exp();
                density[i * n + j] = val;
                mass0 += val;
            }
        }
        let mass_scale = mass0 * d2;
        if mass_scale.val() > 0.0 {
            for v in &mut density {
                *v /= mass_scale;
            }
        }

        let mut probs = Vec::with_capacity(n_ex);
        let mut remaining_mass = T::one();
        for k in 0..n_ex {
            let mut pk = T::zero();
            let mut surv = vec![T::zero(); n * n];
            let mut surv_mass = T::zero();
            for idx in 0..(n * n) {
                let f_val = density[idx];
                let e_val = ex_indicators[k][idx];
                pk += f_val * e_val * d2;
                let s_val = f_val * (T::one() - e_val);
                surv[idx] = s_val;
                surv_mass += s_val * d2;
            }
            pk = pk.max_val(T::zero()).min_val(remaining_mass);
            remaining_mass = (remaining_mass - pk).max_val(T::zero());
            probs.push(pk);

            if k + 1 < n_ex {
                let mut next_density =
                    propagate_density_forward_2d_bluestein(&surv, n, m, w, delta, &transitions[k]);
                // Preserve exact surviving mass across discrete boundary truncation.
                let mut next_mass = T::zero();
                for &v in &next_density {
                    next_mass += v * d2;
                }
                if next_mass.val() > 1e-14 && surv_mass.val() > 1e-14 {
                    let ratio = surv_mass / next_mass;
                    for v in &mut next_density {
                        *v *= ratio;
                    }
                }
                density = next_density;
            }
        }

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

// ---------------------------------------------------------------------------
// Cheyette--CIR Stochastic-Volatility Rate Smile (Exact Heston/CIR COS + IFT)
// ---------------------------------------------------------------------------

/// Dimensionless CIR Riccati integrals needed for the exact second log-return cumulant `c2`.
fn cir_c2_integrals<T: Real>(x: T) -> (T, T, T, T) {
    if x.val().abs() < 1.0 {
        let mut g1 = T::zero();
        let mut h1 = T::zero();
        let mut g11 = T::zero();
        let mut h11 = T::zero();
        let mut power_over_fact = T::one();
        let mut two_pow = 8.0;
        for n in 0..=24 {
            let n1 = (n + 1) as f64;
            let n2 = (n + 2) as f64;
            let n3 = (n + 3) as f64;
            let n4 = (n + 4) as f64;
            let t_g1 = power_over_fact / n2;
            let t_g11 = power_over_fact * ((two_pow - 2.0 * n3) / (n1 * n2 * n3));
            g1 += t_g1;
            h1 += t_g1 / n3;
            g11 += t_g11;
            h11 += t_g11 / n4;
            power_over_fact *= -x / n1;
            two_pow *= 2.0;
        }
        (g1, h1, g11, h11)
    } else {
        let e = (-x).exp();
        let x2 = x * x;
        let x3 = x2 * x;
        let x4 = x3 * x;
        let g1 = (T::one() - (T::one() + x) * e) / x2;
        let h1 = (x - 2.0 + (x + 2.0) * e) / x3;
        let g11 = (T::one() - e * e - x * e * 2.0) / x3;
        let h11 = (x - 2.5 + (T::one() + x) * e * 2.0 + e * e * 0.5) / x4;
        (g1, h1, g11, h11)
    }
}

fn cheyette_cir_return_window<T: Real>(p: &HestonParams<T>, t: T, l_trunc: f64) -> (T, T) {
    let x = p.kappa * t;
    let decay = decay_ratio(x);
    let (g1, h1, g11, h11) = cir_c2_integrals(x);
    let mean_var = t * if x.val().abs() < 1.0 {
        p.v0 + (p.theta - p.v0) * x * (decay - g1)
    } else {
        p.theta + (p.v0 - p.theta) * decay
    };
    let c1 = -mean_var * 0.5;
    let c2 = mean_var - p.rho * p.sigma_v * t * t * (p.v0 * g1 + x * p.theta * h1)
        + p.sigma_v * p.sigma_v * t * t * t * (p.v0 * g11 + x * p.theta * h11) * 0.25;
    // Smooth Heston fourth-cumulant envelope (Fang--Oosterlee 2008 scaling, units of var^2).
    let sig2_t = p.sigma_v * p.sigma_v * t;
    let c4_proxy = c2 * c2 * 0.25 + mean_var * sig2_t * (mean_var + sig2_t * t) * 0.5;
    let var = if c2.val() > 0.0 {
        c2
    } else {
        T::from_f64(1e-12)
    };
    let width = T::from_f64(l_trunc) * (var + c4_proxy.sqrt()).sqrt();
    (c1 - width, c1 + width)
}

/// Invert Black-76 call price to implied volatility with exact 1st- and 2nd-order AD via IFT.
fn black76_implied_vol_ad<T: Real>(
    forward: T,
    strike: T,
    maturity: T,
    price: T,
) -> Result<T, G2FftError> {
    let f0 = forward.val();
    let k0 = strike.val();
    let t0 = maturity.val();
    let p0 = price.val();
    let intrinsic = (f0 - k0).max(0.0);
    if p0 <= intrinsic + 1e-15 * f0.max(k0) {
        return Ok(T::zero());
    }
    let sigma0 = OptionletModel::ShiftedLognormal { shift: 0.0 }
        .implied_vol(f0, k0, t0, p0, true)
        .map_err(|_| G2FftError::ConvolutionFailed)?;
    if !forward.has_nonzero_derivative_lanes()
        && !strike.has_nonzero_derivative_lanes()
        && !maturity.has_nonzero_derivative_lanes()
        && !price.has_nonzero_derivative_lanes()
    {
        return Ok(T::from_f64(sigma0));
    }
    let sqrt_t = maturity.sqrt();
    let st = T::from_f64(sigma0) * sqrt_t;
    let d1 = ((forward / strike).ln() + st * st * 0.5) / st;
    let d2 = d1 - st;
    let vega = forward * sqrt_t * d1.norm_pdf();
    if !vega.all_lanes_finite() || vega.val() <= 1e-18 * f0 {
        return Ok(T::from_f64(sigma0));
    }
    let vomma = vega.val() * d1.val() * d2.val() / sigma0;
    try_ift_lift_1d(
        sigma0,
        |sig| black76_undiscounted(forward, strike, sig, maturity, true) - price,
        vega,
        vomma,
    )
    .map_err(|_| G2FftError::ConvolutionFailed)
}

/// Price a Cheyette--CIR stochastic-volatility forward rate option via exact Heston/CIR
/// characteristic-function COS expansion in `<T: Real>`, returning exact price, IFT Black
/// implied volatility, and exact term-by-term Fourier delta and gamma.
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
        let v0 = s.rate_vol * s.rate_vol;
        let kappa = s.variance_mean_reversion;
        let theta = s.variance_long_run;
        let xi = s.variance_vol_of_vol;
        let rho = s.correlation;

        // Deterministic Black-76 limit when vol-of-vol is passively zero or variance vanishes.
        let passive_zero_xi = xi.val() == 0.0 && !xi.has_nonzero_derivative_lanes();
        let zero_var = v0.val() == 0.0
            && !s.rate_vol.has_nonzero_derivative_lanes()
            && ((kappa.val() == 0.0 && !kappa.has_nonzero_derivative_lanes())
                || (theta.val() == 0.0 && !theta.has_nonzero_derivative_lanes()));
        if passive_zero_xi || zero_var {
            let x = kappa * t;
            let w0 = decay_ratio(x);
            let avg_var = (theta + (v0 - theta) * w0).max_val(T::zero());
            if avg_var.val() <= 1e-28 {
                let diff = f - k;
                let price = diff.max_val(T::zero());
                let delta = if diff.val() > 0.0 {
                    T::one()
                } else {
                    T::zero()
                };
                return Ok(CheyetteCirSmileReport {
                    price,
                    implied_volatility: T::zero(),
                    delta,
                    gamma: T::zero(),
                });
            }
            let vol = avg_var.sqrt();
            let vt = vol * t.sqrt();
            let d1 = ((f / k).ln() + avg_var * t * 0.5) / vt;
            let d2 = d1 - vt;
            let price = f * d1.norm_cdf() - k * d2.norm_cdf();
            let delta = d1.norm_cdf();
            let gamma = d1.norm_pdf() / (f * vt);
            return Ok(CheyetteCirSmileReport {
                price,
                implied_volatility: vol,
                delta,
                gamma,
            });
        }

        let params = HestonParams {
            v0,
            kappa,
            theta,
            sigma_v: xi,
            rho,
        };
        let (a0, b0) = cheyette_cir_return_window(&params, t, 12.0);
        let width = b0 - a0;
        let x_k = (k / f).ln();

        // Outside the return window, density is exponentially negligible; use exact boundary limits.
        if x_k.val() <= a0.val() {
            let price = f - k;
            return Ok(CheyetteCirSmileReport {
                price,
                implied_volatility: T::zero(),
                delta: T::one(),
                gamma: T::zero(),
            });
        }
        if x_k.val() >= b0.val() {
            return Ok(CheyetteCirSmileReport {
                price: T::zero(),
                implied_volatility: T::zero(),
                delta: T::zero(),
                gamma: T::zero(),
            });
        }

        const N_TERMS: usize = 256;
        let two_over_w = T::from_f64(2.0) / width;
        let exp_a0 = a0.exp();
        let k_over_f = k / f;
        let dx = x_k - a0;

        let mut put = T::zero();
        let mut chi_sum = T::zero();
        let mut pdf_xk = T::zero();

        for n in 0..N_TERMS {
            let om = T::from_f64(n as f64 * PI) / width;
            let cf = params.char_func_unit_spot(Complex::from_real(om), T::zero(), T::zero(), t);
            let phase_a = cis(-om * a0);
            let mut a_n = two_over_w * (cf * phase_a).re;
            if n == 0 {
                a_n = a_n * 0.5;
            }

            let theta_n = om * dx;
            let cos_t = theta_n.cos();
            let sin_t = theta_n.sin();

            let (chi_n, psi_n) = if n == 0 {
                (k_over_f - exp_a0, dx)
            } else {
                let inv_denom = T::one() / (T::one() + om * om);
                let chi = (k_over_f * (cos_t + om * sin_t) - exp_a0) * inv_denom;
                let psi = sin_t / om;
                (chi, psi)
            };

            put += a_n * (k * psi_n - f * chi_n);
            chi_sum += a_n * chi_n;
            pdf_xk += a_n * cos_t;
        }

        let price = (put + f - k).max_val(T::zero());
        let delta = T::one() - chi_sum;
        let gamma = (k / (f * f)) * pdf_xk;
        let implied_volatility = black76_implied_vol_ad(f, k, t, price)?;

        if ![price, implied_volatility, delta, gamma]
            .iter()
            .all(Real::all_lanes_finite)
        {
            return Err(G2FftError::ConvolutionFailed);
        }

        Ok(CheyetteCirSmileReport {
            price,
            implied_volatility,
            delta,
            gamma,
        })
    })
}
