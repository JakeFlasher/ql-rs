use crate::short_rate::decay_integral_ratio;
use crate::{Complex, CosHestonEngine, HestonParams};
use ql_ad::Real;
use ql_curves::YieldTermStructure;
use ql_math::quadrature::gauss_legendre;

/// Piecewise-constant Heston parameters on a single time segment `[t_k, t_{k+1})`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PtdHestonPiece<T: Real = f64> {
    pub theta: T,
    pub kappa: T,
    pub sigma_v: T,
    pub rho: T,
}

impl<T: Real> PtdHestonPiece<T> {
    pub fn from_heston(p: &HestonParams<T>) -> Self {
        Self {
            theta: p.theta,
            kappa: p.kappa,
            sigma_v: p.sigma_v,
            rho: p.rho,
        }
    }
}

/// Piecewise Time-Dependent Heston model (Mikhailov & Nögel 2003; Elices 2007;
/// QuantLib `PiecewiseTimeDependentHestonModel` / `AnalyticPTDHestonEngine`).
///
/// `time_grid` holds strictly increasing knots `0 = t_0 < t_1 < ... < t_M` and
/// `pieces` holds `M` constant-parameter slices on `[t_k, t_{k+1})`, with flat
/// right-extrapolation of the last slice if `expiry > t_M`.
#[derive(Clone, Debug, PartialEq)]
pub struct PiecewiseTimeDependentHestonModel<T: Real = f64> {
    pub v0: T,
    pub time_grid: Vec<f64>,
    pub pieces: Vec<PtdHestonPiece<T>>,
}

/// Exact single-segment backward Heston Riccati step `(D_new, C_inc)` for
/// `dD/ds = -0.5*(z^2 + i*z) - (kappa - i*rho*sigma*z)*D + 0.5*sigma^2*D^2`,
/// `dC/ds = kappa*theta*D` over duration `tau` starting from `d_prev` at `s = 0`.
#[inline]
pub(super) fn ptd_riccati_step<T: Real>(
    piece: &PtdHestonPiece<T>,
    tau: T,
    z: Complex<T>,
    d_prev: Complex<T>,
) -> (Complex<T>, Complex<T>) {
    let i = Complex::i();
    if z.re.val() == 0.0
        && (z.im.val() == 0.0 || z.im.val() == -1.0)
        && !z.re.has_nonzero_derivative_lanes()
        && !z.im.has_nonzero_derivative_lanes()
    {
        let speed = piece.kappa + piece.rho * piece.sigma_v * z.im;
        let x = speed * tau;
        let l = tau * decay_integral_ratio(x);
        let u = d_prev * (l * piece.sigma_v * piece.sigma_v * 0.5);
        let one = Complex::one() - u;
        let ratio = if u.re.val().hypot(u.im.val()) < 0.05 {
            (1..=14)
                .rev()
                .fold(Complex::from_f64(1. / 15., 0.), |a, j| {
                    a * u + T::from_f64(1. / j as f64)
                })
        } else {
            -one.ln() / u
        };
        return (
            d_prev * (-x).exp() / one,
            d_prev * (l * piece.kappa * piece.theta) * ratio,
        );
    }
    let sig_abs = piece.sigma_v.val().abs();
    let z_norm = z.re.val().hypot(z.im.val());
    let d_norm = d_prev.re.val().hypot(d_prev.im.val());
    if sig_abs == 0.0
        || (sig_abs < 1e-11 && sig_abs * (z_norm + d_norm.sqrt()) <= 1e-2)
        || (!piece.sigma_v.has_nonzero_derivative_lanes()
            && sig_abs <= 1e-6
            && sig_abs * (z_norm + d_norm.sqrt()) <= 1e-2)
    {
        return crate::heston_small_sigma_step(
            piece.kappa,
            piece.theta,
            piece.sigma_v,
            piece.rho,
            tau,
            z,
            d_prev,
        );
    }
    let psi_z = z * z + i * z;
    let xi = Complex::from_real(piece.kappa) - i * piece.rho * piece.sigma_v * z;
    ptd_riccati_forcing_step(piece, tau, psi_z, xi, d_prev)
}

/// One affine step with constant forcing −psi_z/2 and linear decay xi.
pub(crate) fn ptd_riccati_forcing_step<T: Real>(
    piece: &PtdHestonPiece<T>,
    tau: T,
    psi_z: Complex<T>,
    xi: Complex<T>,
    d_prev: Complex<T>,
) -> (Complex<T>, Complex<T>) {
    let sig2 = piece.sigma_v * piece.sigma_v;

    // Joint small-|xi*tau| and small-sigma Taylor integration of the Riccati ODE,
    // generalizing HestonParams' origin series to arbitrary incoming D_prev.
    let xi_tau_norm = xi.re.val().hypot(xi.im.val()) * tau.val().abs();
    let nonlinear_norm = (psi_z.re.val().hypot(psi_z.im.val())
        + d_prev.re.val().hypot(d_prev.im.val()).powi(2))
        * (sig2 * tau * tau).val().abs();
    if xi_tau_norm < 0.08 && nonlinear_norm < 0.005 {
        let mut b = [Complex::zero(); 18];
        b[0] = d_prev;
        for n in 0..17 {
            let mut square = Complex::zero();
            for j in 0..=n {
                square = square + b[j] * b[n - j];
            }
            let forcing = if n == 0 {
                -psi_z * T::from_f64(0.5)
            } else {
                Complex::zero()
            };
            b[n + 1] = (forcing - xi * b[n] + square * (sig2 * 0.5)) * (tau / (n + 1) as f64);
        }
        let mut d_new = Complex::zero();
        let mut integral = Complex::zero();
        for (n, coeff) in b.into_iter().enumerate() {
            d_new = d_new + coeff;
            integral = integral + coeff / T::from_f64((n + 1) as f64);
        }
        return (d_new, integral * (piece.kappa * piece.theta * tau));
    }

    let d2 = xi * xi + Complex::from_real(sig2) * psi_z;
    let d_tau_2 = d2 * (tau * tau);
    if d_tau_2.re.val().hypot(d_tau_2.im.val()) < 1e-3 {
        const INV_EVEN_FACT: [f64; 8] = [
            1.0,
            1.0 / 2.0,
            1.0 / 24.0,
            1.0 / 720.0,
            1.0 / 40_320.0,
            1.0 / 3_628_800.0,
            1.0 / 479_001_600.0,
            1.0 / 87_178_291_200.0,
        ];
        const INV_ODD_FACT: [f64; 8] = [
            1.0,
            1.0 / 6.0,
            1.0 / 120.0,
            1.0 / 5_040.0,
            1.0 / 362_880.0,
            1.0 / 39_916_800.0,
            1.0 / 6_227_020_800.0,
            1.0 / 1_307_674_368_000.0,
        ];
        let q = d_tau_2 * T::from_f64(0.25);
        let mut c0 = Complex::from_f64(INV_EVEN_FACT[7], 0.0);
        let mut s0 = Complex::from_f64(INV_ODD_FACT[7], 0.0);
        for m in (0..7).rev() {
            c0 = c0 * q + T::from_f64(INV_EVEN_FACT[m]);
            s0 = s0 * q + T::from_f64(INV_ODD_FACT[m]);
        }
        let half_tau = tau * 0.5;
        let x = xi * half_tau;
        let s_tilde = s0 * half_tau;
        let psi_tilde = c0 + (xi - d_prev * sig2) * s_tilde;
        let d_num_tilde = d_prev * (c0 - xi * s_tilde) - psi_z * s_tilde;
        let d_new = d_num_tilde / psi_tilde;

        let q0 = x * x;
        let c_inc = if q0.re.val().hypot(q0.im.val()) < 0.02 {
            let delta_q = psi_z * (half_tau * half_tau);
            let mut dc = Complex::zero();
            let mut ds = Complex::zero();
            let mut q_pows = [Complex::one(); 7];
            let mut q0_pows = [Complex::one(); 7];
            for k in 1..7 {
                q_pows[k] = q_pows[k - 1] * q;
                q0_pows[k] = q0_pows[k - 1] * q0;
            }
            for m in 1..=7 {
                let mut pm = Complex::zero();
                for k in 0..m {
                    pm = pm + q_pows[k] * q0_pows[m - 1 - k];
                }
                dc = dc + pm * T::from_f64(INV_EVEN_FACT[m]);
                ds = ds + pm * T::from_f64(INV_ODD_FACT[m]);
            }
            let u = (-x).exp() * (delta_q * (dc + x * ds) - d_prev * s_tilde);
            let sig2_u = u * sig2;
            if sig2_u.re.val().hypot(sig2_u.im.val()) < 0.01 {
                let mut log1p_over_y = Complex::one();
                let mut power = Complex::one();
                for m in 1..=12 {
                    power = power * (-sig2_u);
                    log1p_over_y = log1p_over_y + power / T::from_f64((m + 1) as f64);
                }
                u * log1p_over_y * (piece.kappa * piece.theta * T::from_f64(-2.0))
            } else {
                (xi * tau - psi_tilde.ln() * T::from_f64(2.0)) * (piece.kappa * piece.theta / sig2)
            }
        } else {
            (xi * tau - psi_tilde.ln() * T::from_f64(2.0)) * (piece.kappa * piece.theta / sig2)
        };
        return (d_new, c_inc);
    }

    // Compute Ch = (1 + e^{-d*tau})/2 and S = (1 - e^{-d*tau})/(2*d) with Re(d) >= 0.
    let mut d = d2.sqrt();
    if d.re.val() < 0.0 {
        d = -d;
    }
    let ed = (-d * tau).exp();
    let one = Complex::one();
    let ch = (one + ed) * T::from_f64(0.5);
    let s_kernel = (one - ed) / (d * T::from_f64(2.0));

    let dot = xi.re.val() * d.re.val() + xi.im.val() * d.im.val();
    // Exact (xi - d) / sigma^2 without catastrophic cancellation as sigma -> 0.
    let xi_minus_d_over_sig2 = if dot >= 0.0 {
        -psi_z / (xi + d)
    } else {
        (xi - d) / sig2
    };
    let xi_minus_d = xi_minus_d_over_sig2 * sig2;

    // Psi_+ = (1 - g_t e^{-d*tau}) / (1 - g_t) = Ch + (xi - sigma^2 D_prev) * S
    //       = 1 + sigma^2 * W,  with W = ((xi - d)/sigma^2 - D_prev) * S.
    let w = (xi_minus_d_over_sig2 - d_prev) * s_kernel;
    let sig2_w = w * sig2;
    let psi_plus = ch + (xi - d_prev * sig2) * s_kernel;

    // Numerator of D_new: D_prev*(Ch - xi*S) - psi_z*S = D_prev*(e^{-d*tau} + (d - xi)*S) - psi_z*S.
    let d_num = d_prev * (ed - xi_minus_d * s_kernel) - psi_z * s_kernel;
    let d_new = d_num / psi_plus;

    let c_inc = if sig2_w.re.val().hypot(sig2_w.im.val()) < 0.01 {
        let mut log1p_over_x = Complex::one();
        let mut power = Complex::one();
        for m in 1..=12 {
            power = power * (-sig2_w);
            log1p_over_x = log1p_over_x + power / T::from_f64((m + 1) as f64);
        }
        (xi_minus_d_over_sig2 * tau - w * log1p_over_x * T::from_f64(2.0))
            * (piece.kappa * piece.theta)
    } else {
        (xi_minus_d * tau - psi_plus.ln() * T::from_f64(2.0)) * (piece.kappa * piece.theta / sig2)
    };

    (d_new, c_inc)
}

impl<T: Real> PiecewiseTimeDependentHestonModel<T> {
    pub fn try_new(
        v0: T,
        time_grid: Vec<f64>,
        pieces: Vec<PtdHestonPiece<T>>,
    ) -> Result<Self, &'static str> {
        let model = Self {
            v0,
            time_grid,
            pieces,
        };
        model.validate()?;
        Ok(model)
    }

    /// Check the CIR domain and the strict parameter grid of this model.
    pub fn validate(&self) -> Result<(), &'static str> {
        let Self {
            v0,
            time_grid,
            pieces,
        } = self;
        if !v0.all_lanes_finite() || v0.val() < 0.0 {
            return Err("PTD Heston requires finite nonnegative v0");
        }
        if time_grid.len() < 2 || pieces.len() + 1 != time_grid.len() {
            return Err(
                "PTD Heston requires time_grid.len() >= 2 and pieces.len() == time_grid.len() - 1",
            );
        }
        if time_grid.iter().any(|t| !t.is_finite()) || time_grid[0].abs() > 1e-14 {
            return Err("PTD Heston time_grid must start at 0.0 with finite knots");
        }
        if time_grid.windows(2).any(|w| w[1] <= w[0]) {
            return Err("PTD Heston time_grid must be strictly increasing");
        }
        for p in pieces {
            if [p.theta, p.kappa, p.sigma_v, p.rho]
                .iter()
                .any(|x| !x.all_lanes_finite())
                || p.theta.val() < 0.0
                || p.kappa.val() < 0.0
                || p.sigma_v.val() < 0.0
                || p.rho.val().abs() > 1.0
            {
                return Err("invalid PTD Heston piece parameters");
            }
        }
        Ok(())
    }

    pub fn new(v0: T, time_grid: Vec<f64>, pieces: Vec<PtdHestonPiece<T>>) -> Self {
        Self::try_new(v0, time_grid, pieces).expect("valid PTD Heston parameters")
    }

    pub fn from_constant(params: &HestonParams<T>, time_grid: Vec<f64>) -> Self {
        let n = time_grid.len().saturating_sub(1);
        Self::new(
            params.v0,
            time_grid,
            vec![PtdHestonPiece::from_heston(params); n],
        )
    }

    pub fn piece_at(&self, t: f64) -> PtdHestonPiece<T> {
        let n = self.pieces.len();
        if t <= self.time_grid[0] {
            return self.pieces[0];
        }
        let idx = self.time_grid[..n]
            .partition_point(|&knot| knot <= t)
            .saturating_sub(1)
            .min(n - 1);
        self.pieces[idx]
    }

    /// Collect active `(begin, end, piece_idx)` segments covering `[0, expiry]`.
    /// When `expiry` exceeds the last grid knot, the final piece is extrapolated flat.
    fn active_segments(&self, expiry: T) -> Vec<(T, T, usize)> {
        let t_val = expiry.val();
        if t_val <= 0.0 {
            return Vec::new();
        }
        let n = self.pieces.len();
        let mut segs = Vec::with_capacity(n + 1);
        for k in 0..n {
            let b = self.time_grid[k];
            if b >= t_val {
                break;
            }
            let e_knot = self.time_grid[k + 1];
            let end_t = if t_val <= e_knot {
                expiry
            } else {
                T::from_f64(e_knot)
            };
            segs.push((T::from_f64(b), end_t, k));
        }
        let last_knot = *self.time_grid.last().unwrap_or(&0.0);
        if t_val > last_knot {
            segs.push((T::from_f64(last_knot), expiry, n - 1));
        }
        segs
    }

    /// Log-characteristic function of zero-drift log-return (matching
    /// `QuantLib::AnalyticPTDHestonEngine::lnChF(z, T)`).
    pub fn ln_char_func_zero_rate(&self, z: Complex<T>, expiry: T) -> Complex<T> {
        if expiry.val() <= 0.0 {
            return Complex::zero();
        }
        let segs = self.active_segments(expiry);
        let mut d = Complex::zero();
        let mut c = Complex::zero();
        for &(begin, end, idx) in segs.iter().rev() {
            let tau = end - begin;
            let (d_new, c_inc) = ptd_riccati_step(&self.pieces[idx], tau, z, d);
            d = d_new;
            c = c + c_inc;
        }
        d * self.v0 + c
    }

    pub fn char_func_zero_rate(&self, z: Complex<T>, expiry: T) -> Complex<T> {
        self.ln_char_func_zero_rate(z, expiry).exp()
    }

    pub fn char_func_unit_spot(&self, u: Complex<T>, rate: T, div: T, expiry: T) -> Complex<T> {
        let i = Complex::i();
        (i * u * (rate - div) * expiry + self.ln_char_func_zero_rate(u, expiry)).exp()
    }

    pub fn char_func_with_curves(
        &self,
        u: Complex<T>,
        r_curve: &impl YieldTermStructure<T>,
        q_curve: &impl YieldTermStructure<T>,
        expiry: f64,
    ) -> Complex<T> {
        let i = Complex::i();
        let df_r = r_curve.discount_factor(expiry);
        let df_q = q_curve.discount_factor(expiry);
        let log_fwd_ratio = (df_q / df_r).ln();
        (i * u * log_fwd_ratio + self.ln_char_func_zero_rate(u, T::from_f64(expiry))).exp()
    }

    /// Prepare a reusable conditional joint log-return characteristic function
    /// evaluator for ordered, non-overlapping return windows `[start_j, end_j]`
    /// observed from `t_obs` (`0 <= t_obs <= start_0 < end_0 <= ...`) given
    /// `V_{t_obs} = v_obs` under the cash measure.
    pub fn prepare_joint_log_returns(
        &self,
        t_obs: f64,
        v_obs: T,
        intervals: &[HestonLogReturnInterval<T>],
    ) -> Result<HestonJointLogReturnCf<T>, &'static str> {
        self.validate()?;
        if !t_obs.is_finite() || t_obs < 0.0 || !v_obs.all_lanes_finite() || v_obs.val() < 0.0 {
            return Err("joint Heston log-return CF requires finite nonnegative t_obs and v_obs");
        }
        let mut shifts = Vec::with_capacity(intervals.len());
        let mut spans: Vec<(f64, f64, Option<usize>)> = Vec::with_capacity(2 * intervals.len() + 1);
        let mut cursor = t_obs;
        for (j, iv) in intervals.iter().enumerate() {
            if !iv.start.is_finite() || !iv.end.is_finite() || !iv.log_shift.all_lanes_finite() {
                return Err("non-finite Heston log-return interval or log_shift");
            }
            if iv.start < cursor || iv.end <= iv.start {
                return Err(
                    "Heston log-return intervals must be ordered, non-overlapping, and >= t_obs",
                );
            }
            if iv.start > cursor {
                spans.push((cursor, iv.start, None));
            }
            spans.push((iv.start, iv.end, Some(j)));
            shifts.push(iv.log_shift);
            cursor = iv.end;
        }
        let mut slabs = Vec::new();
        for (a, b, slot) in spans {
            let i0 = self.time_grid.partition_point(|&k| k <= a);
            let i1 = self.time_grid.partition_point(|&k| k < b);
            let mut left = a;
            for &knot in self.time_grid[i0..i1].iter().chain(std::iter::once(&b)) {
                let dt = knot - left;
                if dt > 0.0 {
                    slabs.push(JointReturnSlab {
                        piece: self.piece_at(left),
                        dt,
                        slot,
                    });
                }
                left = knot;
            }
        }
        Ok(HestonJointLogReturnCf {
            v_obs,
            shifts,
            slabs,
        })
    }

    /// Conditional joint log-characteristic function
    /// `ln E[exp(i * sum_j u_j Y_j) | V_{t_obs} = v_obs]` under the cash measure.
    pub fn ln_joint_log_return_char_func(
        &self,
        t_obs: f64,
        v_obs: T,
        intervals: &[HestonLogReturnInterval<T>],
        freqs: &[Complex<T>],
    ) -> Result<Complex<T>, &'static str> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let cf = self.prepare_joint_log_returns(t_obs, v_obs, intervals)?;
            cf.try_ln_char_func(freqs)
        })
    }

    /// Conditional joint characteristic function
    /// `E[exp(i * sum_j u_j Y_j) | V_{t_obs} = v_obs]` under the cash measure.
    pub fn joint_log_return_char_func(
        &self,
        t_obs: f64,
        v_obs: T,
        intervals: &[HestonLogReturnInterval<T>],
        freqs: &[Complex<T>],
    ) -> Result<Complex<T>, &'static str> {
        ql_ad::TapeScope::rollback_on_err(|| {
            Ok(self
                .ln_joint_log_return_char_func(t_obs, v_obs, intervals, freqs)?
                .exp())
        })
    }

    /// Exact expected integrated variance `E[\int_0^T v_t dt]` across the piecewise grid.
    pub fn expected_integrated_variance(&self, expiry: T) -> T {
        if expiry.val() <= 0.0 {
            return T::zero();
        }
        let segs = self.active_segments(expiry);
        let mut ev = self.v0;
        let mut total = T::zero();
        for &(begin, end, idx) in &segs {
            let tau = end - begin;
            let p = &self.pieces[idx];
            let kt = p.kappa * tau;
            let decay = decay_integral_ratio(kt);
            total += tau * (p.theta + (ev - p.theta) * decay);
            ev = p.theta + (ev - p.theta) * (-kt).exp();
        }
        total
    }

    /// Exact first two cumulants `(c1, c2)` of `ln(S_T / S_0)` across the piecewise grid.
    /// Reduces identically to constant-parameter Heston cumulants when pieces coincide.
    pub fn log_return_cumulants_c1_c2(&self, rate: T, div: T, expiry: T) -> (T, T) {
        let t = expiry.max_val(T::from_f64(1e-8));
        let segs = self.active_segments(t);
        // Backward Riccati sensitivity coefficients of `i*u` and `u^2`:
        // D(u) = i*d1*u + d2*u^2 + O(u^3), C(u) = i*c1_c*u + c2_c*u^2 + O(u^3).
        // Riccati ODE:
        //   d1' = -0.5 - kappa*d1
        //   d2' = -0.5 - kappa*d2 - rho*sigma*d1 - 0.5*sigma^2*d1^2
        //   c1' = kappa*theta*d1,  c2' = kappa*theta*d2
        let mut d1 = T::zero();
        let mut d2 = T::zero();
        let mut c1_c = T::zero();
        let mut c2_c = T::zero();
        let gl16 = gauss_legendre(16);
        for &(begin, end, idx) in segs.iter().rev() {
            let tau = end - begin;
            let p = &self.pieces[idx];
            let x = p.kappa * tau;
            let e = (-x).exp();
            let decay = decay_integral_ratio(x);
            let [g1, _, _, _, _, _] = crate::heston::cir_riccati_integrals(x);

            let int_d1 = d1 * tau * decay - tau * tau * g1 * 0.5;
            let d1_next = d1 * e - tau * decay * 0.5;

            // Exact variation-of-constants integration via 16-pt Gauss-Legendre on [0, tau]:
            // d2'(s) + kappa * d2(s) = f2(s), where f2(s) = -0.5 + rho*sigma*d1(s) - 0.5*sigma^2*d1(s)^2
            let mut int_exp_f2 = T::zero();
            let mut int_double_f2 = T::zero();
            for (&node, &weight) in gl16.nodes().iter().zip(gl16.weights().iter()) {
                let s = tau * (0.5 * (1.0 + node));
                let w_s = tau * (0.5 * weight);
                let rem = tau - s;
                let ks = p.kappa * s;
                let d1_s = d1 * (-ks).exp() - s * decay_integral_ratio(ks) * 0.5;
                let f2_s = -T::from_f64(0.5)
                    - p.rho * p.sigma_v * d1_s
                    - p.sigma_v * p.sigma_v * d1_s * d1_s * 0.5;
                let krem = p.kappa * rem;
                int_exp_f2 += (-krem).exp() * f2_s * w_s;
                int_double_f2 += rem * decay_integral_ratio(krem) * f2_s * w_s;
            }
            let d2_next = d2 * e + int_exp_f2;
            let int_d2 = d2 * tau * decay + int_double_f2;

            c1_c += p.kappa * p.theta * int_d1;
            c2_c += p.kappa * p.theta * int_d2;
            d1 = d1_next;
            d2 = d2_next;
        }
        let c1 = (rate - div) * t + c1_c + self.v0 * d1;
        let c2 = -(c2_c + self.v0 * d2) * 2.0;
        (c1, c2)
    }

    /// Exact first, second, and fourth cumulants `(c1, c2, c4)` of `ln(S_T / S_0)` across the
    /// piecewise grid via an exact degree-4 backward Riccati `TaylorPoly5` propagation in $w = i u$.
    /// Smooth at $\kappa = 0$ and $\sigma_v = 0$ across `f64`, `Dual`, `Dual2`, and `TapeVar`.
    fn log_return_cumulants_c1_c2_c4(&self, rate: T, div: T, expiry: T) -> (T, T, T) {
        #[derive(Copy, Clone)]
        struct Poly5<U: Real>([U; 5]);
        impl<U: Real> Poly5<U> {
            fn zero() -> Self {
                Self([U::zero(); 5])
            }
            fn constant(c0: U) -> Self {
                let mut a = [U::zero(); 5];
                a[0] = c0;
                Self(a)
            }
            fn scale(self, s: U) -> Self {
                Self(self.0.map(|x| x * s))
            }
            fn add(self, r: Self) -> Self {
                Self(std::array::from_fn(|i| self.0[i] + r.0[i]))
            }
            fn sub(self, r: Self) -> Self {
                Self(std::array::from_fn(|i| self.0[i] - r.0[i]))
            }
            fn mul(self, r: Self) -> Self {
                let mut o = [U::zero(); 5];
                for i in 0..5 {
                    let a = self.0[i];
                    for j in 0..(5 - i) {
                        o[i + j] += a * r.0[j];
                    }
                }
                Self(o)
            }
            fn inv(self) -> Self {
                let inv0 = U::one() / self.0[0];
                let mut o = [U::zero(); 5];
                o[0] = inv0;
                for m in 1..5 {
                    let mut acc = U::zero();
                    for j in 1..=m {
                        acc += self.0[j] * o[m - j];
                    }
                    o[m] = -acc * inv0;
                }
                Self(o)
            }
            fn sqrt_pos(self) -> Self {
                let s0 = self.0[0].sqrt();
                let inv_2s0 = U::from_f64(0.5) / s0;
                let mut o = [U::zero(); 5];
                o[0] = s0;
                for m in 1..5 {
                    let mut conv = U::zero();
                    for j in 1..m {
                        conv += o[j] * o[m - j];
                    }
                    o[m] = (self.0[m] - conv) * inv_2s0;
                }
                Self(o)
            }
            fn exp(self) -> Self {
                let e0 = self.0[0].exp();
                let mut o = [U::zero(); 5];
                o[0] = U::one();
                for m in 1..5 {
                    let mut acc = U::zero();
                    for j in 1..=m {
                        acc += self.0[j] * o[m - j] * (j as f64);
                    }
                    o[m] = acc / (m as f64);
                }
                Self(o).scale(e0)
            }
            fn ln_one_plus_zero(self) -> Self {
                let mut o = [U::zero(); 5];
                for m in 1..5 {
                    let mut acc = U::zero();
                    for j in 1..m {
                        acc += o[j] * self.0[m - j] * (j as f64);
                    }
                    o[m] = self.0[m] - acc / (m as f64);
                }
                Self(o)
            }
        }

        let t = expiry.max_val(T::from_f64(1e-8));
        let segs = self.active_segments(t);
        let q = Poly5([
            T::zero(),
            T::from_f64(-0.5),
            T::from_f64(0.5),
            T::zero(),
            T::zero(),
        ]);
        let mut d_cur = Poly5::<T>::zero();
        let mut c_cur = Poly5::<T>::zero();
        let gl16 = gauss_legendre(16);

        for &(begin, end, idx) in segs.iter().rev() {
            let tau = end - begin;
            let p = &self.pieces[idx];
            let xi = Poly5([p.kappa, -p.rho * p.sigma_v, T::zero(), T::zero(), T::zero()]);
            let sig2 = p.sigma_v * p.sigma_v;
            let d2 = xi.mul(xi).sub(q.scale(sig2 * 2.0));
            let d0 = d_cur;

            let eval_zy = |s: T| -> (Poly5<T>, Poly5<T>) {
                let (c, psi) = if p.kappa.val() * s.val() >= 0.1 {
                    let d = d2.sqrt_pos();
                    let e1 = d.sub(xi).scale(s * 0.5).exp();
                    let e2 = d.add(xi).scale(-s * 0.5).exp();
                    (e1.add(e2).scale(T::from_f64(0.5)), e1.sub(e2).mul(d.inv()))
                } else {
                    let qz = d2.scale(s * s * 0.25);
                    let mut ch = Poly5::constant(T::one());
                    let mut sh = Poly5::constant(T::one());
                    let mut zp = Poly5::constant(T::one());
                    let mut fact_even = 1.0_f64;
                    for m in 1..=16 {
                        zp = zp.mul(qz);
                        fact_even *= (2 * m - 1) as f64 * (2 * m) as f64;
                        let fact_odd = fact_even * (2 * m + 1) as f64;
                        ch = ch.add(zp.scale(T::from_f64(1.0 / fact_even)));
                        sh = sh.add(zp.scale(T::from_f64(1.0 / fact_odd)));
                    }
                    let em = xi.scale(-s * 0.5).exp();
                    (em.mul(ch), em.mul(sh.scale(s)))
                };
                let half_xi_psi = xi.mul(psi).scale(T::from_f64(0.5));
                let z = c.sub(half_xi_psi).mul(d0).add(q.mul(psi));
                let y = c.add(half_xi_psi).sub(psi.mul(d0).scale(sig2 * 0.5));
                (z, y)
            };

            let (z_tau, y_tau) = eval_zy(tau);
            let d_next = z_tau.mul(y_tau.inv());
            let int_d = if p.sigma_v.val().abs() > 1e-3 {
                let mut y_tilde = y_tau.scale(T::one() / y_tau.0[0]);
                y_tilde.0[0] = T::zero();
                y_tilde.ln_one_plus_zero().scale(T::from_f64(-2.0) / sig2)
            } else {
                let mut acc = Poly5::zero();
                for (&node, &weight) in gl16.nodes().iter().zip(gl16.weights().iter()) {
                    let s = tau * (0.5 * (1.0 + node));
                    let (z_s, y_s) = eval_zy(s);
                    acc = acc.add(z_s.mul(y_s.inv()).scale(tau * (0.5 * weight)));
                }
                acc
            };

            c_cur = c_cur.add(int_d.scale(p.kappa * p.theta));
            d_cur = d_next;
        }

        let total = c_cur.add(d_cur.scale(self.v0));
        let c1 = (rate - div) * t + total.0[1];
        let c2 = total.0[2] * 2.0;
        let c4 = total.0[4] * 24.0;
        (c1, c2, c4)
    }

    fn cos_window(&self, rate: T, div: T, expiry: T, l_trunc: f64) -> (T, T) {
        let (c1, c2, c4) = self.log_return_cumulants_c1_c2_c4(rate, div, expiry);
        let var = c2.max_val(T::from_f64(1e-12));
        let c4_proxy = var * var * 0.25;
        let c4_mag = (c4 * c4 + c4_proxy * c4_proxy).sqrt();
        let w = T::from_f64(l_trunc) * (var + c4_mag.sqrt()).sqrt();
        (c1 - w, c1 + w)
    }
}

/// Price a European Call or Put under `PiecewiseTimeDependentHestonModel` via COS
/// expansion (`CosHestonEngine::default()`). Reduces identically to `heston_cos_price`
/// when all pieces share constant Heston parameters.
#[allow(clippy::too_many_arguments)]
pub fn price_ptd_heston_european<T: Real>(
    model: &PiecewiseTimeDependentHestonModel<T>,
    spot: T,
    strike: T,
    expiry: T,
    rate: T,
    div: T,
    is_call: bool,
) -> T {
    let eng = CosHestonEngine::default();
    price_ptd_heston_european_with_cos(model, spot, strike, expiry, rate, div, eng, is_call)
}

/// Price a European Call or Put under `PiecewiseTimeDependentHestonModel` with an
/// explicit `CosHestonEngine` configuration.
#[allow(clippy::too_many_arguments)]
pub fn price_ptd_heston_european_with_cos<T: Real>(
    model: &PiecewiseTimeDependentHestonModel<T>,
    spot: T,
    strike: T,
    expiry: T,
    rate: T,
    div: T,
    engine: CosHestonEngine,
    is_call: bool,
) -> T {
    if expiry.val() <= 0.0 {
        return if is_call {
            (spot - strike).max_val(T::zero())
        } else {
            (strike - spot).max_val(T::zero())
        };
    }
    let window = model.cos_window(rate, div, expiry, engine.l_trunc);
    let df_r = (-rate * expiry).exp();
    let df_q = (-div * expiry).exp();
    crate::cos::cos_price_single_kernel(
        |u| model.char_func_unit_spot(u, rate, div, expiry),
        engine.n_terms,
        spot,
        strike,
        window,
        df_r,
        df_q,
        is_call,
    )
}

/// Simultaneous COS strip pricer for `PiecewiseTimeDependentHestonModel`, evaluating
/// the backward Riccati characteristic function once per frequency across all `strikes`.
#[allow(clippy::too_many_arguments)]
pub fn price_ptd_heston_strip<T: Real>(
    model: &PiecewiseTimeDependentHestonModel<T>,
    spot: T,
    strikes: &[T],
    expiry: T,
    rate: T,
    div: T,
    is_call: bool,
) -> Vec<T> {
    let eng = CosHestonEngine::default();
    if strikes.is_empty() {
        return Vec::new();
    }
    if expiry.val() <= 0.0 {
        return strikes
            .iter()
            .map(|&k| {
                if is_call {
                    (spot - k).max_val(T::zero())
                } else {
                    (k - spot).max_val(T::zero())
                }
            })
            .collect();
    }
    if strikes.len() == 1 {
        return vec![price_ptd_heston_european_with_cos(
            model, spot, strikes[0], expiry, rate, div, eng, is_call,
        )];
    }
    let window = model.cos_window(rate, div, expiry, eng.l_trunc);
    crate::cos::cos_price_strip_kernel(
        |u| model.char_func_unit_spot(u, rate, div, expiry),
        eng.n_terms,
        spot,
        strikes,
        rate,
        div,
        expiry,
        window,
        is_call,
        crate::cos::CosStripTermLimit::Clamp(8192),
    )
}

/// Andersen–Piterbarg / Lewis (`z = u - i/2`) Black-Scholes control-variate Fourier
/// pricer matching `QuantLib::AnalyticPTDHestonEngine::AndersenPiterbarg`.
#[allow(clippy::too_many_arguments)]
pub fn price_ptd_heston_lewis<T: Real>(
    model: &PiecewiseTimeDependentHestonModel<T>,
    spot: T,
    strike: T,
    expiry: T,
    rate: T,
    div: T,
    quadrature_order: usize,
    is_call: bool,
) -> T {
    if expiry.val() <= 0.0 {
        return if is_call {
            (spot - strike).max_val(T::zero())
        } else {
            (strike - spot).max_val(T::zero())
        };
    }
    let df_r = (-rate * expiry).exp();
    let df_q = (-div * expiry).exp();
    let fwd = spot * df_q / df_r;
    let total_var = model
        .expected_integrated_variance(expiry)
        .max_val(T::from_f64(1e-12));
    let bs_call =
        df_r * ql_vol::black76_undiscounted(fwd, strike, (total_var / expiry).sqrt(), expiry, true);

    let log_fk = (fwd / strike).ln();
    let order = quadrature_order.max(32);
    let rule = gauss_legendre(order);
    let scale = 12.0 / total_var.val().sqrt().max(0.05);
    let mut integral = T::zero();
    for (&node, &weight) in rule.nodes().iter().zip(rule.weights().iter()) {
        // Rational mapping u = scale * (1 + node) / (1 - node) from [-1, 1) to [0, inf)
        let one_minus = 1.0 - node;
        if one_minus <= 1e-15 {
            continue;
        }
        let u_val = scale * (1.0 + node) / one_minus;
        let jac = 2.0 * scale / (one_minus * one_minus);
        let u = T::from_f64(u_val);
        let z = Complex::new(u, T::from_f64(-0.5));
        let u2_qtr = u_val * u_val + 0.25;
        let phi_bs = (-total_var * T::from_f64(0.5 * u2_qtr)).exp();
        let phi_ptd = model.char_func_zero_rate(z, expiry);
        let diff = Complex::from_real(phi_bs) - phi_ptd;
        let phase = Complex::new(T::zero(), u * log_fk).exp();
        let integrand = (phase * diff).re / T::from_f64(u2_qtr);
        integral += integrand * T::from_f64(weight * jac);
    }

    let call =
        bs_call + (fwd * strike).sqrt() * df_r * integral / T::from_f64(std::f64::consts::PI);
    if is_call {
        call
    } else {
        call - df_r * (fwd - strike)
    }
}

/// Price a European option under `PiecewiseTimeDependentHestonModel` with general
/// risk-free and dividend `YieldTermStructure`s.
pub fn price_ptd_heston_with_curves<T: Real>(
    model: &PiecewiseTimeDependentHestonModel<T>,
    spot: T,
    strike: T,
    expiry: f64,
    r_curve: &impl YieldTermStructure<T>,
    q_curve: &impl YieldTermStructure<T>,
    is_call: bool,
) -> T {
    if expiry <= 0.0 {
        return if is_call {
            (spot - strike).max_val(T::zero())
        } else {
            (strike - spot).max_val(T::zero())
        };
    }
    let rate = r_curve.zero_rate(expiry);
    let div = q_curve.zero_rate(expiry);
    price_ptd_heston_lewis(
        model,
        spot,
        strike,
        T::from_f64(expiry),
        rate,
        div,
        96,
        is_call,
    )
}

// -----------------------------------------------------------------------------
// Kim & Wee (2014) Continuous Geometric Average-Price Heston Asian Engine
// -----------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn kim_wee_cont_phi<T: Real>(
    p: &HestonParams<T>,
    s: Complex<T>,
    w: Complex<T>,
    tau: T,
    total_t: T,
    det_s: T,
    det_w: T,
    cutoff: usize,
) -> Complex<T> {
    // Desingularized Riccati linearization H(u) = 1 + sigma_v^2 * G(u / tau) for
    // H''(u) + (kappa - rho * sigma_v * q(u)) H'(u) + 0.25 * sigma_v^2 * q(u)(q(u) - 1) H(u) = 0,
    // q(u) = w + (s / total_t) * u, H(0) = 1, H'(0) = 0.
    // Eliminates all 1/sigma_v and 1/sigma_v^2 divisions and tracks continuous log(H) sheet along r in [0, 1].
    let sig2 = p.sigma_v * p.sigma_v;
    let s_tau = s * (tau / total_t);
    let quarter_tau2 = tau * tau * 0.25;
    let one = Complex::one();
    let c0 = w * (w - one) * quarter_tau2;
    let c1 = s_tau * (w * T::from_f64(2.0) - one) * quarter_tau2;
    let c2 = s_tau * s_tau * quarter_tau2;
    let b0 = (Complex::from_real(p.kappa) - w * (p.rho * p.sigma_v)) * tau;
    let b1 = -s_tau * (p.rho * p.sigma_v * tau);

    let max_terms = cutoff.max(512);
    let mut g: Vec<Complex<T>> = Vec::with_capacity(max_terms.min(128));
    g.push(Complex::zero()); // g_0 = 0
    g.push(Complex::zero()); // g_1 = 0
    let mut g_end = Complex::zero();
    let mut g_deriv_scaled = Complex::zero();

    for n in 2..max_terms {
        let gm1 = g[n - 1];
        let gm2 = g[n - 2];
        let gm3 = if n >= 3 { g[n - 3] } else { Complex::zero() };
        let gm4 = if n >= 4 { g[n - 4] } else { Complex::zero() };
        let inhom = match n {
            2 => c0,
            3 => c1,
            4 => c2,
            _ => Complex::zero(),
        };
        let damping =
            b0 * gm1 * T::from_f64((n - 1) as f64) + b1 * gm2 * T::from_f64((n - 2) as f64);
        let potential = inhom + (c0 * gm2 + c1 * gm3 + c2 * gm4) * sig2;
        let gn = -(damping + potential) / T::from_f64((n * (n - 1)) as f64);
        g.push(gn);
        g_end = g_end + gn;
        g_deriv_scaled = g_deriv_scaled + gn * T::from_f64(n as f64);

        if n >= 12 {
            let tail = gn.re.val().hypot(gn.im.val())
                + gm1.re.val().hypot(gm1.im.val())
                + gm2.re.val().hypot(gm2.im.val())
                + gm3.re.val().hypot(gm3.im.val());
            let ref_scale = 1.0 + g_end.re.val().hypot(g_end.im.val());
            if tail <= 1e-16 * ref_scale {
                break;
            }
        }
    }

    let sig2_g = g_end * sig2;
    let h_end = one + sig2_g;
    let d_tau = -(g_deriv_scaled * T::from_f64(2.0)) / (h_end * tau);

    // Compute int_0^tau D(u) du = -(2 / sig2) * ln(1 + sig2 * G(1)) with zero 0/0 cancellation
    // and exact Riemann-sheet unwrapping along r in [0, 1].
    let int_d = if sig2_g.re.val().hypot(sig2_g.im.val()) < 0.01 {
        let mut log1p_over_x = one;
        let mut power = one;
        for m in 1..=12 {
            power = power * (-sig2_g);
            log1p_over_x = log1p_over_x + power / T::from_f64((m + 1) as f64);
        }
        -(g_end * log1p_over_x * T::from_f64(2.0))
    } else {
        let sig2_val = sig2.val();
        let phase_est = p.sigma_v.val().abs()
            * tau.val().abs()
            * (1.0 + s_tau.re.val().hypot(s_tau.im.val()) + w.re.val().hypot(w.im.val()));
        let n_steps = ((4.0 * phase_est).ceil() as usize).clamp(32, 1024);
        let mut prev_re = 1.0_f64;
        let mut prev_im = 0.0_f64;
        let mut unwrapped_im = 0.0_f64;
        for step in 1..=n_steps {
            let r = (step as f64) / (n_steps as f64);
            let mut hr_re = 0.0_f64;
            let mut hr_im = 0.0_f64;
            for coeff in g.iter().rev() {
                hr_re = hr_re * r + coeff.re.val();
                hr_im = hr_im * r + coeff.im.val();
            }
            let cur_re = 1.0 + sig2_val * hr_re;
            let cur_im = sig2_val * hr_im;
            let ratio_re = cur_re * prev_re + cur_im * prev_im;
            let ratio_im = cur_im * prev_re - cur_re * prev_im;
            unwrapped_im += ratio_im.atan2(ratio_re);
            prev_re = cur_re;
            prev_im = cur_im;
        }
        let h_ref = Complex::from_f64(h_end.re.val(), h_end.im.val());
        let unwrapped_re = h_end.re.val().hypot(h_end.im.val()).ln();
        let ln_h = (h_end / h_ref).ln() + Complex::from_f64(unwrapped_re, unwrapped_im);
        -(ln_h * (T::from_f64(2.0) / sig2))
    };

    let c_tau = int_d * (p.kappa * p.theta);
    (s * det_s + w * det_w + c_tau + d_tau * p.v0).exp()
}

/// Kim & Wee (2014) analytical continuous geometric average-price Asian option
/// under Heston (`QuantLib::AnalyticContinuousGeometricAveragePriceAsianHestonEngine`).
#[allow(clippy::too_many_arguments)]
pub fn price_heston_continuous_geom_asian<T: Real>(
    params: &HestonParams<T>,
    spot: T,
    strike: T,
    expiry: T,
    rate: T,
    div: T,
    is_call: bool,
) -> T {
    price_heston_continuous_geom_asian_seasoned(
        params,
        spot,
        strike,
        expiry,
        rate,
        div,
        T::zero(),
        spot,
        512,
        100.0,
        is_call,
    )
}

/// Seasoned continuous geometric average-price Heston Asian option pricer.
///
/// `elapsed_time` is the already-elapsed averaging duration `t >= 0` with observed
/// geometric average `past_geom_average` over `[0, t]`, and `remaining_expiry` is
/// the remaining time `tau = T - t > 0` until maturity `T = t + tau`.
#[allow(clippy::too_many_arguments)]
pub fn price_heston_continuous_geom_asian_seasoned<T: Real>(
    params: &HestonParams<T>,
    spot: T,
    strike: T,
    remaining_expiry: T,
    rate: T,
    div: T,
    elapsed_time: T,
    past_geom_average: T,
    summation_cutoff: usize,
    xi_right_limit: f64,
    is_call: bool,
) -> T {
    let tau = remaining_expiry;
    let total_t = elapsed_time + tau;
    if tau.val() <= 0.0 {
        let g = if elapsed_time.val() > 0.0 {
            past_geom_average
        } else {
            spot
        };
        return if is_call {
            (g - strike).max_val(T::zero())
        } else {
            (strike - g).max_val(T::zero())
        };
    }

    let prefactor = if elapsed_time.val() > 0.0 {
        (past_geom_average.ln() * (elapsed_time / total_t)).exp()
    } else {
        T::one()
    };
    let adj_strike = strike / prefactor;
    let log_k = adj_strike.ln();
    let log_s0 = spot.ln();

    let integrated_carry = (rate - div) * tau * tau * 0.5;
    let det_s = (tau * log_s0 + integrated_carry) / total_t;
    let det_w = log_s0 + (rate - div) * tau;

    let phi_1 = kim_wee_cont_phi(
        params,
        Complex::one(),
        Complex::zero(),
        tau,
        total_t,
        det_s,
        det_w,
        summation_cutoff,
    )
    .re;
    let term1 = (phi_1 - adj_strike) * 0.5;

    let rule = gauss_legendre(128);
    let i_unit = Complex::i();
    let mut integral = T::zero();
    for (&node, &weight) in rule.nodes().iter().zip(rule.weights().iter()) {
        let xi_val = (0.5 + 1e-8 + 0.5 * node) * xi_right_limit;
        let xi = T::from_f64(xi_val);
        let i_xi = Complex::new(T::zero(), xi);
        let inner1 = kim_wee_cont_phi(
            params,
            Complex::new(T::one(), xi),
            Complex::zero(),
            tau,
            total_t,
            det_s,
            det_w,
            summation_cutoff,
        );
        let inner2 = kim_wee_cont_phi(
            params,
            i_xi,
            Complex::zero(),
            tau,
            total_t,
            det_s,
            det_w,
            summation_cutoff,
        ) * (-adj_strike);
        let phase = (-i_xi * log_k).exp();
        let val = ((inner1 + inner2) * phase / (i_unit * xi)).re;
        integral += val * T::from_f64(0.5 * xi_right_limit * weight);
    }
    let term2 = integral / T::from_f64(std::f64::consts::PI);
    let df_r = (-rate * tau).exp();
    if is_call {
        df_r * prefactor * (term1 + term2)
    } else {
        df_r * prefactor * (-term1 + term2)
    }
}

// -----------------------------------------------------------------------------
// Kim, Kim, Kim & Wee (2016) Discrete Geometric Average-Price Heston Asian
// -----------------------------------------------------------------------------

// Log moment of the stochastic part of the geometric average. Each
// Brownian increment enters every observation still outstanding at its start.
pub(super) fn discrete_asian_log_mgf<T: Real>(
    p: &HestonParams<T>,
    z: Complex<T>,
    n: usize,
    times: &[f64],
) -> Complex<T> {
    discrete_joint_log_mgf(
        p,
        times,
        times.last().copied().unwrap_or(0.0),
        |remaining| z * T::from_f64(remaining as f64 / n as f64),
    )
}

// Backward transform on all fixing intervals and the optional terminal
// interval. The exponent is selected for each increment, not each marginal.
pub(super) fn discrete_joint_log_mgf<T: Real>(
    p: &HestonParams<T>,
    times: &[f64],
    expiry: f64,
    exponent: impl Fn(usize) -> Complex<T>,
) -> Complex<T> {
    let piece = PtdHestonPiece::from_heston(p);
    let (mut c, mut d) = (Complex::zero(), Complex::zero());
    for h in (0..=times.len()).rev() {
        let end = if h == times.len() { expiry } else { times[h] };
        let dt = end - if h == 0 { 0. } else { times[h - 1] };
        if dt > 0. {
            let z = exponent(times.len() - h);
            let (dn, cn) = ptd_riccati_step(&piece, T::from_f64(dt), -Complex::i() * z, d);
            d = dn;
            c = c + cn;
        }
    }
    c + d * p.v0
}

// Integrated deterministic variance and its convexity adjustment to the
// geometric-average forward (also the control variate for stochastic variance).
pub(super) fn discrete_asian_black<T: Real>(
    p: &HestonParams<T>,
    n: usize,
    times: &[f64],
) -> (T, T) {
    let (mut variance, mut log_mean) = (T::zero(), T::zero());
    let mut v = p.v0;
    let mut previous = 0.;
    for (h, &time) in times.iter().enumerate() {
        let dt = time - previous;
        let x = p.kappa * dt;
        let phi = decay_integral_ratio(x);
        let complement = if x.val().abs() < 1e-4 {
            x * (T::from_f64(0.5) - x * (T::from_f64(1. / 6.) - x / 24.))
        } else {
            T::one() - phi
        };
        let j = (v * phi + p.theta * complement) * dt;
        let w = (times.len() - h) as f64 / n as f64;
        variance += j * (w * w);
        log_mean -= j * (0.5 * w * (1. - w));
        v = v * (-x).exp() + p.theta * (-(-x).exp_m1());
        previous = time;
    }
    (variance, log_mean)
}

/// Kim, Kim, Kim & Wee (2016) analytical discrete geometric average-price Heston
/// Asian option pricer (`QuantLib::AnalyticDiscreteGeometricAveragePriceAsianHestonEngine`),
/// supporting seasoned partial-fixing history `(past_fixings, running_product)`.
#[allow(clippy::too_many_arguments)]
pub fn price_heston_discrete_geom_asian<T: Real>(
    params: &HestonParams<T>,
    spot: T,
    strike: T,
    expiry: f64,
    future_fixing_times: &[f64],
    past_fixings: usize,
    running_product: T,
    rate: T,
    div: T,
    is_call: bool,
) -> T {
    let mut sorted_future: Vec<f64> = future_fixing_times
        .iter()
        .copied()
        .filter(|&t| t >= 0.0)
        .collect();
    sorted_future.sort_by(|a, b| a.total_cmp(b));

    let df_r = (-rate * T::from_f64(expiry)).exp();
    let carry = rate - div;
    let future_drifts: Vec<T> = sorted_future
        .iter()
        .map(|&tk| carry * T::from_f64(tk))
        .collect();

    price_heston_discrete_geom_asian_impl(
        params,
        spot,
        strike,
        expiry,
        &sorted_future,
        &future_drifts,
        df_r,
        past_fixings,
        running_product,
        100.0,
        is_call,
    )
}

/// Curve-aware discrete geometric average-price Heston Asian option pricer.
#[allow(clippy::too_many_arguments)]
pub fn price_heston_discrete_geom_asian_with_curves<T: Real>(
    params: &HestonParams<T>,
    spot: T,
    strike: T,
    expiry: f64,
    future_fixing_times: &[f64],
    past_fixings: usize,
    running_product: T,
    r_curve: &impl YieldTermStructure<T>,
    q_curve: &impl YieldTermStructure<T>,
    is_call: bool,
) -> T {
    let mut sorted_future: Vec<f64> = future_fixing_times
        .iter()
        .copied()
        .filter(|&t| t >= 0.0)
        .collect();
    sorted_future.sort_by(|a, b| a.total_cmp(b));

    let df_r = r_curve.discount_factor(expiry);
    let future_drifts: Vec<T> = sorted_future
        .iter()
        .map(|&tk| -(r_curve.discount_factor(tk) / q_curve.discount_factor(tk)).ln())
        .collect();

    price_heston_discrete_geom_asian_impl(
        params,
        spot,
        strike,
        expiry,
        &sorted_future,
        &future_drifts,
        df_r,
        past_fixings,
        running_product,
        100.0,
        is_call,
    )
}

#[allow(clippy::too_many_arguments)]
fn price_heston_discrete_geom_asian_impl<T: Real>(
    params: &HestonParams<T>,
    spot: T,
    strike: T,
    expiry: f64,
    sorted_future: &[f64],
    future_drifts: &[T],
    df_r: T,
    past_fixings: usize,
    running_product: T,
    xi_right_limit: f64,
    is_call: bool,
) -> T {
    let n = past_fixings + sorted_future.len();
    assert!(n > 0, "discrete Asian requires at least one fixing");
    assert!(
        running_product.val() > 0.0,
        "positive running_product required for geometric Asian"
    );
    let denom = T::from_f64(n as f64);
    let anchor = if sorted_future.is_empty() {
        T::one()
    } else {
        spot
    };
    let past = if past_fixings == 0 {
        T::zero()
    } else {
        running_product.ln() - anchor.ln() * (past_fixings as f64)
    };
    let rel = future_drifts
        .iter()
        .copied()
        .fold(past / denom, |a, b| a + b / denom);
    let absolute = |offset: T| {
        if offset.val().abs() < 0.5 {
            anchor * offset.exp()
        } else {
            (anchor.ln() + offset).exp()
        }
    };
    let diff = |offset: T, g: T| {
        if offset.val().abs() < 0.5 && (anchor.val() - strike.val()).abs() < 0.5 * strike.val() {
            (anchor - strike) + anchor * offset.exp_m1()
        } else {
            g - strike
        }
    };
    if sorted_future.is_empty() || expiry <= 0. || sorted_future.last() == Some(&0.) {
        let d = diff(rel, absolute(rel));
        return df_r * (if is_call { d } else { -d }).max_val(T::zero());
    }
    if strike.val() <= 0. {
        if !is_call {
            return T::zero();
        }
        let log_mgf = if params.sigma_v.val() == 0. {
            let (_, lm) = discrete_asian_black(params, n, sorted_future);
            if params.sigma_v.has_nonzero_derivative_lanes() {
                let mean = discrete_asian_log_mgf(params, Complex::one(), n, sorted_future).re;
                (mean - T::from_f64(mean.val())) + T::from_f64(lm.val())
            } else {
                lm
            }
        } else {
            discrete_asian_log_mgf(params, Complex::one(), n, sorted_future).re
        };
        return df_r * (absolute(rel + log_mgf) - strike);
    }
    if params.sigma_v.val() == 0. {
        let (var, lm) = discrete_asian_black(params, n, sorted_future);
        let g = absolute(rel + lm);
        let d = diff(rel + lm, g);
        if var.val() <= 0. {
            return df_r * (if is_call { d } else { -d }).max_val(T::zero());
        }
        let sd = var.sqrt();
        let base = ql_vol::black76_with_difference(g, strike, d, sd, T::one(), is_call);
        if !params.sigma_v.has_nonzero_derivative_lanes() {
            return df_r * base;
        }
        let m = if (d.val() / strike.val()).abs() < 0.5 {
            (d / strike).ln_1p()
        } else {
            g.ln() - strike.ln()
        };
        return df_r
            * (base + zero_volvol_correction(params, n, sorted_future, lm, sd, g, m, is_call));
    }
    // The historical cutoff cannot resolve a narrow law whose Fourier
    // bandwidth is much larger than 100. Use the full mapped inversion.
    let (var, _) = discrete_asian_black(params, n, sorted_future);
    if var.val() > 0. && var.val().sqrt() * xi_right_limit < 4.0 && strike.val() > 0. {
        let lm = discrete_asian_log_mgf(params, Complex::one(), n, sorted_future).re;
        let g = absolute(rel + lm);
        let d = diff(rel + lm, g);
        let log_fk = if (d.val() / strike.val()).abs() < 0.5 {
            (d / strike).ln_1p()
        } else {
            g.ln() - strike.ln()
        };
        if let Ok((value, _, _)) = crate::geometric_heston_asian::stochastic_pv(
            params,
            n,
            sorted_future,
            lm,
            var,
            g,
            strike,
            d,
            log_fk,
            df_r,
            is_call,
            crate::ForwardStartIntegration::default(),
        ) {
            return value;
        }
    }
    let static_log = anchor.ln() + rel;
    let log_k = strike.ln();
    let delta = static_log - log_k;
    let phi =
        |z: Complex<T>| (z * delta + discrete_asian_log_mgf(params, z, n, sorted_future)).exp();
    let first = (phi(Complex::one()).re - T::one()) * 0.5;
    let mut integral = T::zero();
    let rule = gauss_legendre(128);
    for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
        let y = T::from_f64((0.5 + 1e-8 + 0.5 * node) * xi_right_limit);
        let z = Complex::new(T::zero(), y);
        integral +=
            (phi(z + T::one()) - phi(z)).im / y * T::from_f64(0.5 * xi_right_limit * weight);
    }
    df_r * strike
        * (if is_call { first } else { -first } + integral / T::from_f64(std::f64::consts::PI))
}

// At σ=0 the log-moment perturbation is cubic in z to first order and
// quartic to second order (Riccati's ρσzD and σ²D² terms). Thus the ratio
// to the Gaussian MGF minus one is a polynomial of degree ≤6 in the jets.
// Multiplication by z^j translates to ∂^j/∂log(F)^j of the Black price.
#[allow(clippy::too_many_arguments)]
fn zero_volvol_correction<T: Real>(
    p: &HestonParams<T>,
    n: usize,
    times: &[f64],
    lm: T,
    sd: T,
    f: T,
    log_fk: T,
    call: bool,
) -> T {
    let h = sd.val();
    let mut dd = [T::zero(); 7];
    for (i, y) in dd.iter_mut().enumerate() {
        let z = (i as f64 - 3.) / h;
        let model = discrete_asian_log_mgf(p, Complex::from_f64(z, 0.), n, times).re;
        let gap = model - (lm * z + sd * sd * (0.5 * z * (z - 1.)));
        // Exactly zero as a value, but not in an active σ lane.
        let dx = gap - gap.val();
        *y = dx + dx * dx * 0.5;
    }
    for k in 1..=6 {
        for i in (k..=6).rev() {
            dd[i] = (dd[i] - dd[i - 1]) / (k as f64);
        }
    }
    let mut coeff = [T::zero(); 7];
    coeff[0] = dd[6];
    for i in (0..6).rev() {
        let xi = i as f64 - 3.;
        for j in (1..=6 - i).rev() {
            coeff[j] = coeff[j - 1] - coeff[j] * xi;
        }
        coeff[0] = dd[i] - coeff[0] * xi;
    }
    let d1 = log_fk / sd + sd * 0.5;
    let mut cdf = [T::zero(); 6];
    cdf[0] = if call {
        d1.norm_cdf()
    } else {
        -(-d1).norm_cdf()
    };
    cdf[1] = d1.norm_pdf();
    cdf[2] = -d1 * cdf[1];
    for j in 3..6 {
        cdf[j] = -d1 * cdf[j - 1] - cdf[j - 2] * ((j - 2) as f64);
    }
    let ratio = T::from_f64(h) / sd;
    let mut result = T::zero();
    for (order, &coefficient) in coeff.iter().enumerate().skip(1) {
        let (mut choose, mut r) = (1.0, T::one());
        let mut jet = T::zero();
        for (j, &phi) in cdf[..order].iter().enumerate() {
            jet += phi * r * (choose * h.powi((order - j) as i32));
            choose *= ((order - j - 1) as f64) / ((j + 1) as f64);
            r *= ratio;
        }
        result += coefficient * jet;
    }
    result * f
}

// -----------------------------------------------------------------------------
// Heston Integrated / Realized Variance Options (IntegralHestonVarianceOptionEngine)
// -----------------------------------------------------------------------------

/// Exact Laplace/Fourier transform `E[exp(-s * \int_0^tau v_t dt)]` of integrated
/// Heston variance `I_tau = \int_0^tau v_t dt` for complex `s` (`Re(s) >= 0`).
pub fn heston_integrated_variance_laplace<T: Real>(
    params: &HestonParams<T>,
    s: Complex<T>,
    tau: T,
) -> Complex<T> {
    if tau.val() <= 0.0 {
        return Complex::one();
    }
    let sig2 = params.sigma_v * params.sigma_v;
    let mean_int = tau
        * (params.theta + (params.v0 - params.theta) * decay_integral_ratio(params.kappa * tau));
    if sig2.val() < 1e-14 {
        return (-s * mean_int).exp();
    }
    let d2 = Complex::from_real(params.kappa * params.kappa) + s * (sig2 * 2.0);
    let mut zeta = d2.sqrt() * T::from_f64(0.5);
    if zeta.re.val() < 0.0 {
        zeta = -zeta;
    }
    let e = (-zeta * (tau * 2.0)).exp();
    let half_k = Complex::from_real(params.kappa * 0.5);
    let beta = half_k + zeta + (zeta - half_k) * e;
    let gamma = Complex::one() - e;
    let two_k_theta_over_sig2 = params.kappa * params.theta * 2.0 / sig2;
    let log_term = (zeta * T::from_f64(2.0) / beta).ln() - (zeta - half_k) * tau;
    let exponent = log_term * two_k_theta_over_sig2 - s * gamma / beta * params.v0;
    exponent.exp()
}

/// Fair annualized realized variance swap rate `E[\frac{1}{T} \int_0^T v_t dt]`.
pub fn heston_realized_variance_swap_strike<T: Real>(params: &HestonParams<T>, expiry: T) -> T {
    if expiry.val() <= 0.0 {
        return params.v0;
    }
    params.theta + (params.v0 - params.theta) * decay_integral_ratio(params.kappa * expiry)
}

/// Price a European Call or Put on unnormalized integrated variance `I_T = \int_0^T v_t dt`
/// matching `QuantLib::IntegralHestonVarianceOptionEngine` (`test-suite/varianceoption.cpp`).
pub fn price_heston_integrated_variance_option<T: Real>(
    params: &HestonParams<T>,
    strike_integrated_var: T,
    expiry: T,
    rate: T,
    is_call: bool,
) -> T {
    let df_r = (-rate * expiry).exp();
    let expected_i = expiry * heston_realized_variance_swap_strike(params, expiry);
    if expiry.val() <= 0.0 {
        return if is_call {
            T::zero().max_val(-strike_integrated_var)
        } else {
            strike_integrated_var.max_val(T::zero())
        };
    }
    if strike_integrated_var.val() <= 0.0 {
        return if is_call {
            df_r * (expected_i - strike_integrated_var)
        } else {
            T::zero()
        };
    }
    if params.sigma_v.val().abs() < 1e-12 {
        return df_r
            * if is_call {
                (expected_i - strike_integrated_var).max_val(T::zero())
            } else {
                (strike_integrated_var - expected_i).max_val(T::zero())
            };
    }

    // Parseval/Fourier inversion for E[(K - I_T)^+] on [0, inf):
    // E[(K - I_T)^+] = (1 / pi) \int_0^\infty Re[ phi_I(i*xi) * (e^{i*xi*K} - 1 - i*xi*K) / (-xi^2) ] dxi
    // Use composite 24-pt Gauss-Legendre panels up to the stretched-exponential cutoff
    // so highly oscillatory low-vol regimes (e.g. QuantLib varianceoption.cpp sigma=0.1, v0=2)
    // resolve dozens of periods to machine precision.
    let k = strike_integrated_var;
    // Locate exact decay horizon where |phi_I(i * xi_max)| / xi_max < 1e-14
    let mut xi_max = 32.0_f64;
    while xi_max < 262_144.0 {
        let phi_probe =
            heston_integrated_variance_laplace(params, Complex::from_f64(0.0, xi_max), expiry);
        let mag = phi_probe.re.val().hypot(phi_probe.im.val());
        if mag * k.val().max(1.0) / xi_max < 1e-14 {
            break;
        }
        xi_max *= 2.0;
    }
    let osc_span = (expected_i.val() + k.val()).max(0.2) * xi_max / std::f64::consts::TAU;
    let n_panels = ((osc_span / 2.5).ceil() as usize).clamp(16, 256);
    let panel_w = xi_max / (n_panels as f64);
    let rule = gauss_legendre(24);
    let mut put_undisc = T::zero();
    for p_idx in 0..n_panels {
        let a_p = (p_idx as f64) * panel_w;
        let mid = a_p + 0.5 * panel_w;
        let half = 0.5 * panel_w;
        for (&node, &weight) in rule.nodes().iter().zip(rule.weights().iter()) {
            let xi_val = mid + half * node;
            let xi = T::from_f64(xi_val);
            let s = Complex::new(T::zero(), xi);
            let phi = heston_integrated_variance_laplace(params, s, expiry);

            let xk = xi * k;
            let contrib = if xk.val().abs() < 1e-4 {
                let xk2 = xk * xk;
                let re = k * k * (T::from_f64(0.5) - xk2 / 24.0);
                let im = k * k * xk * (T::from_f64(1.0 / 6.0) - xk2 / 120.0);
                Complex::new(re, im)
            } else {
                let e_ixk = Complex::new(xk.cos(), xk.sin());
                let num = e_ixk - Complex::one() - Complex::new(T::zero(), xk);
                num / (-xi * xi)
            };
            put_undisc += (phi * contrib).re * T::from_f64(half * weight);
        }
    }
    put_undisc = (put_undisc / T::from_f64(std::f64::consts::PI)).max_val(T::zero());

    let call_undisc = (expected_i - k + put_undisc).max_val(T::zero());
    df_r * if is_call { call_undisc } else { put_undisc }
}

/// Price a European Call or Put on annualized realized variance `\frac{1}{T} \int_0^T v_t dt`
/// via the exact Laplace/Fourier transform of integrated Heston variance.
///
/// By linear scaling `(\frac{1}{T} I_T - K)^+ = \frac{1}{T} (I_T - K T)^+`, this satisfies
/// exact variance-swap parity `C(0) = e^{-rT} E[\frac{1}{T} \int_0^T v_t dt]` and
/// `C(K) - P(K) = e^{-rT} (E[\frac{1}{T} \int_0^T v_t dt] - K)`.
pub fn price_heston_variance_option<T: Real>(
    params: &HestonParams<T>,
    strike_realized_var: T,
    expiry: T,
    rate: T,
    is_call: bool,
) -> T {
    if expiry.val() <= 0.0 {
        return if is_call {
            (params.v0 - strike_realized_var).max_val(T::zero())
        } else {
            (strike_realized_var - params.v0).max_val(T::zero())
        };
    }
    price_heston_integrated_variance_option(
        params,
        strike_realized_var * expiry,
        expiry,
        rate,
        is_call,
    ) / expiry
}

// -----------------------------------------------------------------------------
// Joint Conditional Log-Return Characteristic Function (Piecewise Heston)
// -----------------------------------------------------------------------------

/// One unfinished log-return interval `[start, end]` (`t_obs <= start < end`)
/// with deterministic log-shift `log_shift = known_partial + ln(D_div / D_fin)`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HestonLogReturnInterval<T: Real = f64> {
    pub start: f64,
    pub end: f64,
    pub log_shift: T,
}

#[derive(Copy, Clone, Debug)]
struct JointReturnSlab<T: Real> {
    piece: PtdHestonPiece<T>,
    dt: f64,
    slot: Option<usize>,
}

/// Reusable conditional joint log-return characteristic function evaluator
/// for ordered, non-overlapping Heston return windows under the cash measure.
#[derive(Clone, Debug)]
pub struct HestonJointLogReturnCf<T: Real = f64> {
    v_obs: T,
    shifts: Vec<T>,
    slabs: Vec<JointReturnSlab<T>>,
}

impl<T: Real> HestonJointLogReturnCf<T> {
    pub fn dimension(&self) -> usize {
        self.shifts.len()
    }

    pub fn shifts(&self) -> &[T] {
        &self.shifts
    }

    pub fn try_ln_char_func(&self, freqs: &[Complex<T>]) -> Result<Complex<T>, &'static str> {
        if freqs.len() != self.shifts.len() {
            return Err("frequency vector length must match number of Heston return intervals");
        }
        if freqs
            .iter()
            .any(|z| !z.re.all_lanes_finite() || !z.im.all_lanes_finite())
        {
            return Err("non-finite frequency in joint Heston log-return CF");
        }
        Ok(self.ln_char_func(freqs))
    }

    /// Evaluate `ln E[exp(i * sum_j freqs[j] * Y_j) | V_{t_obs} = v_obs]`.
    pub fn ln_char_func(&self, freqs: &[Complex<T>]) -> Complex<T> {
        assert_eq!(
            freqs.len(),
            self.shifts.len(),
            "frequency vector length must match number of Heston return intervals"
        );
        let mut d = Complex::zero();
        let mut c = Complex::zero();
        for slab in self.slabs.iter().rev() {
            let z = match slab.slot {
                Some(j) => freqs[j],
                None => Complex::zero(),
            };
            let (d_new, c_inc) = ptd_riccati_step(&slab.piece, T::from_f64(slab.dt), z, d);
            d = d_new;
            c = c + c_inc;
        }
        let i = Complex::i();
        let mut det = Complex::zero();
        for (&u, &shift) in freqs.iter().zip(&self.shifts) {
            det = det + i * u * shift;
        }
        c + d * self.v_obs + det
    }

    /// Evaluate `E[exp(i * sum_j freqs[j] * Y_j) | V_{t_obs} = v_obs]`.
    pub fn char_func(&self, freqs: &[Complex<T>]) -> Complex<T> {
        self.ln_char_func(freqs).exp()
    }

    /// Extract the 1D marginal characteristic function evaluator for `Y_slot`.
    pub fn marginal(&self, slot: usize) -> Self {
        assert!(slot < self.shifts.len(), "marginal slot out of bounds");
        let end_slab = self
            .slabs
            .iter()
            .rposition(|s| s.slot == Some(slot))
            .map_or(0, |idx| idx + 1);
        let slabs = self.slabs[..end_slab]
            .iter()
            .map(|s| JointReturnSlab {
                piece: s.piece,
                dt: s.dt,
                slot: (s.slot == Some(slot)).then_some(0),
            })
            .collect();
        Self {
            v_obs: self.v_obs,
            shifts: vec![self.shifts[slot]],
            slabs,
        }
    }

    /// Verify that `E[exp(real_exp * Y_slot) | V_{t_obs} = v_obs]` is finite
    /// without crossing a Riccati blow-up pole on any active or pre-start slab.
    pub fn has_real_moment(&self, slot: usize, real_exp: f64) -> bool {
        if slot >= self.shifts.len() || !real_exp.is_finite() {
            return false;
        }
        if real_exp == 0.0 {
            return true;
        }
        let Some(last_idx) = self.slabs.iter().rposition(|s| s.slot == Some(slot)) else {
            return true;
        };
        let mut d_cur = 0.0_f64;
        for slab in self.slabs[..=last_idx].iter().rev() {
            let b = if slab.slot == Some(slot) {
                real_exp
            } else {
                0.0
            };
            let k = slab.piece.kappa.val();
            let xi = slab.piece.sigma_v.val();
            let rho = slab.piece.rho.val();
            let h = slab.dt;
            let q_force = 0.5 * b * (b - 1.0);
            let xi_r = k - rho * xi * b;
            if xi > 0.0 {
                let disc = xi_r * xi_r - 2.0 * xi * xi * q_force;
                let y0 = xi * xi * d_cur - xi_r;
                let pole = if disc < 0.0 {
                    let w = (-disc).sqrt();
                    2.0 * w.atan2(y0) / w
                } else {
                    let sq = disc.sqrt();
                    if y0 > sq {
                        if sq == 0.0 {
                            2.0 / y0
                        } else {
                            (2.0 * sq / (y0 - sq)).ln_1p() / sq
                        }
                    } else {
                        f64::INFINITY
                    }
                };
                if pole.is_nan() || pole <= h * 1.0005 {
                    return false;
                }
            }
            let p64 = PtdHestonPiece {
                theta: slab.piece.theta.val(),
                kappa: k,
                sigma_v: xi,
                rho,
            };
            let (d_next, c_inc) = ptd_riccati_step(
                &p64,
                h,
                Complex::from_f64(0.0, -b),
                Complex::from_f64(d_cur, 0.0),
            );
            if !d_next.re.is_finite()
                || !c_inc.re.is_finite()
                || d_next.im.abs() > 1e-8 * (1.0 + d_next.re.abs())
            {
                return false;
            }
            d_cur = d_next.re;
        }
        true
    }

    /// Exact point-mass probability `P(forall j, int_{a_j}^{b_j} V_t dt = 0)` at
    /// `Y = shifts` when CIR immigration vanishes after the first return start.
    pub fn joint_zero_variance_atom(&self) -> Option<T> {
        let first_active = self.slabs.iter().position(|s| s.slot.is_some())?;
        for s in &self.slabs[first_active..] {
            let kt = s.piece.kappa * s.piece.theta;
            if kt.val() > 0.0 {
                return None;
            }
        }
        enum AtomState<U> {
            NegInf,
            Finite { d: U, c: U },
        }
        let mut state = AtomState::NegInf;
        for s in self.slabs[..first_active].iter().rev() {
            match state {
                AtomState::NegInf => {
                    let kt = s.piece.kappa * s.piece.theta;
                    if kt.val() > 0.0 {
                        return None;
                    }
                    if s.piece.sigma_v.val() > 0.0 {
                        let x = s.piece.kappa * s.dt;
                        let l = decay_integral_ratio(x) * s.dt;
                        let d = -((-x).exp() * 2.0) / (l * s.piece.sigma_v * s.piece.sigma_v);
                        state = AtomState::Finite { d, c: T::zero() };
                    }
                }
                AtomState::Finite { d, c } => {
                    let (dn, cn) = ptd_riccati_step(
                        &s.piece,
                        T::from_f64(s.dt),
                        Complex::zero(),
                        Complex::from_real(d),
                    );
                    state = AtomState::Finite {
                        d: dn.re,
                        c: c + cn.re,
                    };
                }
            }
        }
        match state {
            AtomState::NegInf => {
                if self.v_obs.val() == 0.0 {
                    Some(T::one())
                } else {
                    None
                }
            }
            AtomState::Finite { d, c } => {
                let log_p = c + d * self.v_obs;
                if log_p.val() < -745.0 && !log_p.has_nonzero_derivative_lanes() {
                    None
                } else {
                    Some(log_p.exp())
                }
            }
        }
    }

    /// Detect active AD derivative lanes on an absorbed zero-variance CIR boundary
    /// (`v = 0` with `sigma_v > 0`, or positive absorbed atom mass with active immigration /
    /// zero-vol derivatives) feeding an active return window.
    pub fn active_absorbing_birth(&self) -> bool {
        let Some(first_active) = self.slabs.iter().position(|s| s.slot.is_some()) else {
            return false;
        };
        let Some(last_active) = self.slabs.iter().rposition(|s| s.slot.is_some()) else {
            return false;
        };
        let mut m = self.v_obs;
        for s in &self.slabs[..=last_active] {
            if s.piece.sigma_v.val() > 0.0 {
                if m.val() == 0.0 && m.has_nonzero_derivative_lanes() {
                    return true;
                }
                if m.val() == 0.0
                    && s.piece.theta.val() == 0.0
                    && s.piece.theta.has_nonzero_derivative_lanes()
                    && s.piece.kappa.val() > 0.0
                {
                    return true;
                }
            }
            let x = s.piece.kappa * s.dt;
            m = m * (-x).exp() + s.piece.theta * (-(-x).exp_m1());
        }

        if let Some(p0) = self.joint_zero_variance_atom()
            && p0.val() > 0.0
        {
            for s in &self.slabs[first_active..=last_active] {
                let kt = s.piece.kappa * s.piece.theta;
                if kt.val() == 0.0 && kt.has_nonzero_derivative_lanes() {
                    return true;
                }
                if s.piece.sigma_v.val() == 0.0 && s.piece.sigma_v.has_nonzero_derivative_lanes() {
                    return true;
                }
            }
            let mut seen_pos_sigma = false;
            for s in self.slabs[..first_active].iter().rev() {
                if !seen_pos_sigma {
                    let kt = s.piece.kappa * s.piece.theta;
                    if kt.val() == 0.0 && kt.has_nonzero_derivative_lanes() {
                        return true;
                    }
                    if s.piece.sigma_v.val() > 0.0 {
                        seen_pos_sigma = true;
                    } else if s.piece.sigma_v.has_nonzero_derivative_lanes()
                        && self.v_obs.val() > 0.0
                    {
                        return true;
                    }
                }
            }
            if !seen_pos_sigma
                && self.v_obs.val() == 0.0
                && self.v_obs.has_nonzero_derivative_lanes()
            {
                return true;
            }
        }
        false
    }
}
