use crate::cross_asset_model::apply_log_growth;
use crate::short_rate::decay_integral_ratio;
use crate::{Complex, CosHestonEngine, HestonParams};
use ql_ad::{Real, ScaledJetCoeff};
use ql_curves::YieldTermStructure;
use ql_math::quadrature::gauss_legendre;
use ql_math::sample_moments::OrderedSum;
use ql_math::scaled_math::{hypot, log_ratio};

fn curve_carry<T: Real>(
    rate: &impl YieldTermStructure<T>,
    div: &impl YieldTermStructure<T>,
    expiry: f64,
) -> T {
    let growth = |curve: &dyn YieldTermStructure<T>| {
        ql_curves::log_discount_ratio(curve, 0., T::one(), expiry, curve.discount_factor(expiry))
    };
    growth(rate) - growth(div)
}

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

// Analytic at zero, including first and second risk in the argument.
fn log1p_ratio<T: Real>(u: Complex<T>) -> Complex<T> {
    if u.re.val().hypot(u.im.val()) < 0.05 {
        (1..=14)
            .rev()
            .fold(Complex::from_f64(1. / 15., 0.), |a, j| {
                a * (-u) + T::from_f64(1. / j as f64)
            })
    } else {
        (Complex::one() + u).ln() / u
    }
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
        if crate::cos::passive_zero(d_prev.re) && crate::cos::passive_zero(d_prev.im) {
            return (Complex::zero(), Complex::zero());
        }
        let speed = piece.kappa + piece.rho * piece.sigma_v * z.im;
        let x = speed * tau;
        // The stock tilt can make the decay negative. Factor exp(−x)
        // out of the denominator before it overflows on a long interval.
        if x.val() < -50. && (d_prev.re.val() != 0. || d_prev.im.val() != 0.) {
            let sig2 = piece.sigma_v * piece.sigma_v;
            let denom = Complex::from_real(x.exp())
                - d_prev * (tau * decay_integral_ratio(-x) * sig2 * 0.5);
            return (
                d_prev / denom,
                (denom.ln() - x) * (-piece.kappa * piece.theta * 2. / sig2),
            );
        }
        let l = tau * decay_integral_ratio(x);
        let u = d_prev * (l * piece.sigma_v * piece.sigma_v * 0.5);
        let one = Complex::one() - u;
        let ratio = log1p_ratio(-u);
        return (
            d_prev * (-x).exp() / one,
            d_prev * (l * piece.kappa * piece.theta) * ratio,
        );
    }
    let z_norm = z.re.val().hypot(z.im.val());
    let d_norm = d_prev.re.val().hypot(d_prev.im.val());
    if crate::heston::use_small_sigma(piece.sigma_v, tau, z_norm, d_norm) {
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
// cosh(√q), sinh(√q)/√q as entire functions at q = 0.
fn small_hyperbolic<T: Real>(q: Complex<T>) -> (Complex<T>, Complex<T>) {
    let mut c0 = Complex::from_f64(INV_EVEN_FACT[7], 0.0);
    let mut s0 = Complex::from_f64(INV_ODD_FACT[7], 0.0);
    for m in (0..7).rev() {
        c0 = c0 * q + T::from_f64(INV_EVEN_FACT[m]);
        s0 = s0 * q + T::from_f64(INV_ODD_FACT[m]);
    }
    (c0, s0)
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
    // At active σ=0 avoid differentiating twice through the
    // cancellation between the two closed-form exponential terms.
    let centered = piece.sigma_v.val() == 0. && xi_tau_norm < 0.5;
    if centered || d_tau_2.re.val().hypot(d_tau_2.im.val()) < 1e-3 {
        let q = d_tau_2 * T::from_f64(0.25);
        let (c0, s0) = small_hyperbolic(q);
        let half_tau = tau * 0.5;
        let x = xi * half_tau;
        let s_tilde = s0 * half_tau;
        let psi_tilde = c0 + (xi - d_prev * sig2) * s_tilde;
        let d_num_tilde = d_prev * (c0 - xi * s_tilde) - psi_z * s_tilde;
        let d_new = d_num_tilde / psi_tilde;

        let q0 = x * x;
        let c_inc = if centered || q0.re.val().hypot(q0.im.val()) < 0.02 {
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
                u * log1p_ratio(sig2_u) * (piece.kappa * piece.theta * T::from_f64(-2.0))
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
    let mut psi_plus = ch + (xi - d_prev * sig2) * s_kernel;
    if dot < 0. && psi_plus.re.val().hypot(psi_plus.im.val()) < 0.1 {
        // Keep the decaying term at the stock moment, where xi can equal -d.
        psi_plus = ed + (psi_z / (d - xi) - d_prev) * sig2 * s_kernel;
    }

    // Numerator of D_new: D_prev*(Ch - xi*S) - psi_z*S = D_prev*(e^{-d*tau} + (d - xi)*S) - psi_z*S.
    let d_num = d_prev * (ed - xi_minus_d * s_kernel) - psi_z * s_kernel;
    let d_new = d_num / psi_plus;

    let c_inc = if sig2_w.re.val().hypot(sig2_w.im.val()) < 0.01 {
        (xi_minus_d_over_sig2 * tau - w * log1p_ratio(sig2_w) * T::from_f64(2.0))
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
        if time_grid.iter().any(|t| !t.is_finite()) || time_grid[0] != 0. {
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
        if t_val == 0. && expiry.has_nonzero_derivative_lanes() {
            return vec![(T::zero(), expiry, 0)];
        }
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
        let log_fwd_ratio = curve_carry(r_curve, q_curve, expiry);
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
            let z = self
                .ln_joint_log_return_char_func(t_obs, v_obs, intervals, freqs)?
                .exp();
            HestonJointLogReturnCf::finite(z)
        })
    }

    /// Exact expected integrated variance `E[\int_0^T v_t dt]` across the piecewise grid.
    pub fn expected_integrated_variance(&self, expiry: T) -> T {
        self.integrate_means(expiry, |v, dt| v * dt, |a, b| a + b)
    }

    fn integrate_means(
        &self,
        expiry: T,
        integral: impl Fn(T, T) -> T,
        add: impl Fn(T, T) -> T,
    ) -> T {
        let mut ev = self.v0;
        let mut total = T::zero();
        for (begin, end, idx) in self.active_segments(expiry) {
            let tau = end - begin;
            let p = &self.pieces[idx];
            let kt = p.kappa * tau;
            let mean = crate::heston::mean_reverting_average(ev, p.theta, kt);
            total = add(total, integral(mean, tau));
            ev = ev * (-kt).exp() - p.theta * (-kt).exp_m1();
        }
        total
    }

    /// Exact first two cumulants `(c1, c2)` of `ln(S_T / S_0)` across the piecewise grid.
    /// Reduces identically to constant-parameter Heston cumulants when pieces coincide.
    pub fn log_return_cumulants_c1_c2(&self, rate: T, div: T, expiry: T) -> (T, T) {
        if expiry.val() < 0. {
            return (T::zero(), T::zero());
        }
        let result = ql_ad::TapeScope::rollback_on_err(|| {
            crate::HestonReturnProjector::spot_return(self, expiry)
        });
        match result {
            Ok(moments) => (
                (rate - div) * expiry - moments.expected_quadratic_variation * 0.5,
                moments.log_return_variance,
            ),
            Err(_) => (T::from_f64(f64::NAN), T::from_f64(f64::NAN)),
        }
    }

    /// Exact first, second, and fourth cumulants `(c1, c2, c4)` of `ln(S_T / S_0)` across the
    /// piecewise grid via degree-4 backward Riccati propagation in $w = i u$.
    /// Smooth at $\kappa = 0$ and $\sigma_v = 0$ across `f64`, `Dual`, `Dual2`, and `TapeVar`.
    fn log_return_cumulants_c1_c2_c4(&self, rate: T, div: T, expiry: T) -> (T, T, T) {
        use crate::contour_and_certified_cos::TaylorPoly;
        type Poly5<U> = TaylorPoly<U, 5>;
        let exp = |mut p: Poly5<T>| {
            let scale = p.0[0].exp();
            p.0[0] = T::zero();
            p.exp_zero().scale(scale)
        };
        let t = expiry;
        let segs = self.active_segments(t);
        let q = TaylorPoly([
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
            let xi = TaylorPoly([p.kappa, -p.rho * p.sigma_v, T::zero(), T::zero(), T::zero()]);
            let sig2 = p.sigma_v * p.sigma_v;
            let d2 = xi.mul(xi).sub(q.scale(sig2 * 2.0));
            let d0 = d_cur;

            let eval_zy = |s: T| -> (Poly5<T>, Poly5<T>) {
                let (c, psi) = if p.kappa.val() * s.val() >= 0.1 {
                    let d = d2.sqrt_pos();
                    let e1 = exp(d.sub(xi).scale(s * 0.5));
                    let e2 = exp(d.add(xi).scale(-s * 0.5));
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
                    let em = exp(xi.scale(-s * 0.5));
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
        crate::cos::return_window(c1, c2, c4, l_trunc)
    }

    fn gaussian_payoff(
        &self,
        spot: T,
        rate: T,
        div: T,
        expiry: T,
        is_call: bool,
    ) -> Option<impl Fn(T) -> T> {
        use crate::cos::passive_zero;
        let pieces = || {
            self.pieces
                .iter()
                .zip(&self.time_grid)
                .take_while(|&(_, &start)| start < expiry.val())
                .map(|(p, _)| p)
        };
        let sd = if expiry.val() <= 0.
            || (passive_zero(self.v0)
                && pieces().all(|p| passive_zero(p.kappa) || passive_zero(p.theta)))
        {
            T::zero()
        } else if pieces().all(|p| {
            p.sigma_v.val() == 0. && (!T::has_nested_derivatives() || passive_zero(p.sigma_v))
        }) {
            let variance = self.expected_integrated_variance(expiry);
            if variance.val().is_normal() {
                variance.sqrt()
            } else {
                self.integrate_means(expiry, |v, dt| v.sqrt() * dt.sqrt(), hypot)
            }
        } else {
            return None;
        };
        let market =
            crate::cos::CosMarket::new(spot, rate, div, expiry.max_val(T::zero()), is_call);
        let correction = (sd.val() > 0.
            && pieces().any(|p| p.sigma_v.has_nonzero_derivative_lanes()))
        .then(|| {
            let intervals = self.active_segments(expiry);
            let steps = intervals
                .iter()
                .rev()
                .map(|&(a, b, i)| (self.pieces[i], b - a, 1.));
            gaussian_slab_risk(sd.val(), expiry.val(), self.v0, steps)
        });
        Some(move |k| {
            let base = market.gaussian(k, sd);
            if let Some(coeff) = correction
                && k.val() > 0.
                && spot.val() > 0.
            {
                let (asset, _, _) = market.prepaid(k);
                return base + zero_volvol_correction(coeff, sd, asset, market.log_fk(k), is_call);
            }
            base
        })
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
    if let Some(price) = model.gaussian_payoff(spot, rate, div, expiry, is_call) {
        return price(strike);
    }
    let market = crate::cos::CosMarket::new(spot, rate, div, expiry, is_call);
    let window = model.cos_window(T::zero(), T::zero(), expiry, engine.l_trunc);
    crate::cos::CosExpansion::new(&engine, market, window).single(
        strike,
        |u| model.char_func_unit_spot(u, T::zero(), T::zero(), expiry),
        None,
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
    if let Some(price) = model.gaussian_payoff(spot, rate, div, expiry, is_call) {
        return strikes.iter().copied().map(price).collect();
    }
    let market = crate::cos::CosMarket::new(spot, rate, div, expiry, is_call);
    let window = model.cos_window(T::zero(), T::zero(), expiry, eng.l_trunc);
    crate::cos::CosExpansion::new(&eng, market, window).strip(
        strikes,
        |u| model.char_func_unit_spot(u, T::zero(), T::zero(), expiry),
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
    if let Some(price) = model.gaussian_payoff(spot, rate, div, expiry, is_call) {
        return price(strike);
    }
    let market = crate::cos::CosMarket::new(spot, rate, div, expiry, is_call);
    let total_var = model.expected_integrated_variance(expiry);
    crate::heston_small_sigma::lewis_price(
        market,
        strike,
        total_var,
        &gauss_legendre(quadrature_order.max(32)),
        |z| model.char_func_zero_rate(z, expiry),
    )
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

// Logarithm of the stochastic moment. Restart the Kim–Wee linear ODE
// on short slabs, so neither the alternating Taylor series at large κτ
// nor the principal log of the full horizon loses the continuous sheet.
fn continuous_asian_log_mgf<T: Real>(
    p: &HestonParams<T>,
    exponent: Complex<T>,
    tau: T,
    cutoff: usize,
    linear: T,
) -> Complex<T> {
    let magnitude = |z: Complex<T>| z.re.val().hypot(z.im.val());
    let scale = tau.val() * (p.kappa.val() + p.sigma_v.val() * (1. + magnitude(exponent)));
    let steps = ((scale / 3.).ceil() as usize).clamp(1, 8192);
    let dt = tau / steps as f64;
    let dq = exponent / T::from_f64(steps as f64);
    let sig2_dt = p.sigma_v * p.sigma_v * dt;
    let tilt = p.rho * p.sigma_v * dt;
    let mut d = Complex::zero();
    let mut c = Complex::zero();
    for j in 0..steps {
        // With x∈[0,1], q=q0+x*dq and H=1+σ²Δt G, the local Riccati
        // variable is D=−2 G'/H. Thus G(0)=0 and G'(0)=−D_prev/2.
        let q = dq * T::from_f64(j as f64);
        let b0 = Complex::from_real(p.kappa * dt) - q * tilt;
        let b1 = -dq * tilt;
        let a0 = q * (q - linear) * (dt * 0.25);
        let a1 = dq * (q * T::from_f64(2.) - linear) * (dt * 0.25);
        let a2 = dq * dq * (dt * 0.25);
        let mut g = -d * T::from_f64(0.5);
        let mut dg = g;
        let mut previous = [g, Complex::zero(), Complex::zero(), Complex::zero()];
        for n in 2..cutoff.max(512) {
            let [g1, g2, g3, g4] = previous;
            let source = match n {
                2 => a0,
                3 => a1,
                4 => a2,
                _ => Complex::zero(),
            };
            let drift =
                b0 * g1 * T::from_f64((n - 1) as f64) + b1 * g2 * T::from_f64((n - 2) as f64);
            let forcing = source + (a0 * g2 + a1 * g3 + a2 * g4) * sig2_dt;
            let next = -(drift + forcing) / T::from_f64((n * (n - 1)) as f64);
            previous = [next, g1, g2, g3];
            g = g + next;
            dg = dg + next * T::from_f64(n as f64);
            if n >= 16
                && previous
                    .iter()
                    .all(|&x| magnitude(x) * (n as f64) <= 1e-16 * (magnitude(dg) + magnitude(g)))
            {
                break;
            }
        }
        let u = g * sig2_dt;
        d = -(dg * T::from_f64(2.)) / (Complex::one() + u);
        c = c - g * log1p_ratio(u) * (p.kappa * p.theta * dt * 2.);
    }
    c + d * p.v0
}

// Time-rescaled Gaussian variance uses weight f(1−u) at time τu,
// f=τ/T. Log E[G] also needs the integral of weight × (1−weight).
fn continuous_asian_black<T: Real>(p: &HestonParams<T>, tau: T, f: T) -> (T, T) {
    let x = p.kappa * tau;
    let [m0, m1, m2, m3, ..] = ql_math::ou_moments::exponential_moments(x);
    let a2 = m0 - m1 * 2. + m2;
    let a12 = m1 - m2;
    // ∫(1−u)^m(1−exp(−xu))du = x/(m+1) ∫(1−u)^(m+1) exp(−xu)du.
    let (b2, b12) = if x.val() < 1. {
        let a3 = m0 - m1 * 3. + m2 * 3. - m3;
        (x * (a3 / 3.), x * (a2 * 0.5 - a3 / 3.))
    } else {
        (T::from_f64(1. / 3.) - a2, T::from_f64(1. / 6.) - a12)
    };
    let second = p.v0 * a2 + p.theta * b2;
    let convexity = p.v0 * a12 + p.theta * b12 + (T::one() - f) * second;
    (second.sqrt() * tau.sqrt() * f, -convexity * f * tau * 0.5)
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

    let f = tau / total_t;
    let mut carry = OrderedSum::default();
    if !crate::cos::passive_zero(elapsed_time) {
        carry.add(log_ratio(past_geom_average, spot) * (elapsed_time / total_t));
    }
    carry.add((rate - div) * tau * (f * 0.5));
    let (sd, gaussian_mean) = continuous_asian_black(params, tau, f);
    asian_pv(
        params,
        spot,
        strike,
        (-rate * tau).exp(),
        carry,
        sd,
        gaussian_mean,
        |z| continuous_asian_log_mgf(params, z * f, tau, summation_cutoff, T::one()),
        || {
            let units = GaussianUnits {
                h: sd.val(),
                t: tau.val(),
            };
            let piece = PtdHestonPiece::from_heston(params);
            gaussian_coefficients(|z, active| {
                let p = units.piece(piece, active);
                let normalized = HestonParams {
                    v0: units.variance(params.v0),
                    theta: p.theta,
                    kappa: p.kappa,
                    sigma_v: p.sigma_v,
                    rho: p.rho,
                };
                continuous_asian_log_mgf(
                    &normalized,
                    z * f,
                    tau / units.t,
                    summation_cutoff,
                    T::from_f64(units.h),
                )
            })
        },
        xi_right_limit,
        tau.val(),
        is_call,
    )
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
        let j = crate::heston::mean_reverting_average(v, p.theta, x) * dt;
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
        .map(|&tk| curve_carry(r_curve, q_curve, tk))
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
    let anchor = if sorted_future.is_empty() {
        if strike.val() > 0. { strike } else { T::one() }
    } else {
        spot
    };
    let h = past_fixings as f64;
    let history = if past_fixings == 0 {
        T::zero()
    } else if past_fixings == 1 {
        log_ratio(running_product, anchor)
    } else if anchor.val().powf(h).is_normal() {
        log_ratio(running_product, anchor.powf(h))
    } else {
        running_product.ln() - anchor.ln() * h
    };
    let relative = crate::geometric_heston_asian::average_carry(history, n, future_drifts);
    if sorted_future.is_empty() || expiry <= 0. || sorted_future.last() == Some(&0.) {
        let change = relative.value();
        let d = if change.val().abs() < 0.5 {
            anchor.mul_add(change.exp_m1(), anchor - strike)
        } else {
            apply_log_growth(anchor, change) - strike
        };
        return df_r * (if is_call { d } else { -d }).max_val(T::zero());
    }
    let (var, lm) = discrete_asian_black(params, n, sorted_future);
    let sd =
        crate::geometric_heston_asian::deterministic_width(params, n, sorted_future, None, var);
    asian_pv(
        params,
        anchor,
        strike,
        df_r,
        relative,
        sd,
        lm,
        |z| discrete_asian_log_mgf(params, z, n, sorted_future),
        || {
            let p = PtdHestonPiece::from_heston(params);
            let steps = sorted_future.iter().enumerate().rev().map(|(i, &t)| {
                let dt = if i == 0 { t } else { t - sorted_future[i - 1] };
                (
                    p,
                    T::from_f64(dt),
                    (sorted_future.len() - i) as f64 / n as f64,
                )
            });
            gaussian_slab_risk(
                sd.val(),
                sorted_future[sorted_future.len() - 1],
                params.v0,
                steps,
            )
        },
        xi_right_limit,
        expiry,
        is_call,
    )
}

#[allow(clippy::too_many_arguments)]
fn asian_pv<T: Real>(
    params: &HestonParams<T>,
    anchor: T,
    strike: T,
    df: T,
    mut carry: OrderedSum<T>,
    sd: T,
    gaussian_mean: T,
    log_mgf: impl Fn(Complex<T>) -> Complex<T>,
    correction: impl Fn() -> [T; 5],
    xi_right_limit: f64,
    horizon: f64,
    is_call: bool,
) -> T {
    if strike.val() <= 0. && !is_call {
        return T::zero();
    }
    let gaussian = params.sigma_v.val() == 0. || crate::cos::zero_variance(params);
    let active = gaussian && params.sigma_v.has_nonzero_derivative_lanes() && sd.val() > 0.;
    let lm = if !gaussian {
        log_mgf(Complex::one()).re
    } else if active && strike.val() <= 0. {
        let y = log_mgf(Complex::one()).re;
        y - y.val() + gaussian_mean.val()
    } else {
        gaussian_mean
    };
    carry.add(lm);
    let g = apply_log_growth(anchor, carry.value());
    if strike.val() <= 0. {
        return df * (g - strike);
    }
    carry.add(log_ratio(anchor, strike));
    let m = carry.value();
    let d = if m.val().abs() < 0.5 {
        strike * m.exp_m1()
    } else {
        g - strike
    };
    if gaussian {
        let base = ql_vol::black76_price_with_difference(g, strike, d, sd, T::one(), df, is_call);
        if !active {
            return base;
        }
        return base + df * zero_volvol_correction(correction(), sd, g, m, is_call);
    }

    // Preserve the QuantLib 128-point rule when it resolves the law.
    // Narrow windows need the full half-line, and the σ→0 limit should
    // converge to Black without a residual from the shifted cutoff.
    let normalized = |z: Complex<T>| log_mgf(z) - z * lm;
    let unit = T::from_f64(g.val().max(strike.val()));
    if (sd.val() * xi_right_limit < 5.
        || params.kappa.val() * horizon > 16.
        || params.sigma_v.val() * horizon < 1e-3)
        && let Ok((value, _, _)) = ql_ad::TapeScope::rollback_on_err(|| {
            crate::geometric_heston_asian::exchange_pv(
                normalized,
                params.kappa.val() == 0. || params.theta.val() == 0.,
                sd * sd,
                g / unit,
                strike / unit,
                d / unit,
                m,
                T::one(),
                is_call,
                crate::ForwardStartIntegration::default(),
            )
        })
    {
        return value * unit * df;
    }
    let mut integral = T::zero();
    let rule = gauss_legendre(128);
    for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
        let y = T::from_f64((0.5 + 1e-8 + 0.5 * node) * xi_right_limit);
        let z = Complex::new(T::zero(), y);
        let phase = z * m;
        integral += ((normalized(z + T::one()) + phase).exp().im * g
            - (normalized(z) + phase).exp().im * strike)
            / y
            * T::from_f64(0.5 * xi_right_limit * weight);
    }
    df * ((if is_call { d } else { -d }) * 0.5 + integral / T::from_f64(std::f64::consts::PI))
}

// In time units t and log-return units h, V'=Vt/h², ξ'=ξt/h.
// Evaluate at frequencies i and 2i without ever forming 1/h².
struct GaussianUnits {
    t: f64,
    h: f64,
}
impl GaussianUnits {
    fn variance<T: Real>(&self, v: T) -> T {
        let factor = ScaledJetCoeff::from_f64(self.t) / self.h / self.h;
        T::sum_products(&[(factor, [v])])
    }
    fn piece<T: Real>(&self, p: PtdHestonPiece<T>, active: bool) -> PtdHestonPiece<T> {
        PtdHestonPiece {
            kappa: p.kappa * self.t,
            theta: if crate::cos::passive_zero(p.kappa) {
                T::zero()
            } else {
                self.variance(p.theta)
            },
            sigma_v: if active {
                T::sum_products(&[(ScaledJetCoeff::from_f64(self.t) / self.h, [p.sigma_v])])
            } else {
                T::zero()
            },
            rho: p.rho,
        }
    }
}

fn gaussian_slab_risk<T: Real>(
    h: f64,
    t: f64,
    v0: T,
    steps: impl Iterator<Item = (PtdHestonPiece<T>, T, f64)> + Clone,
) -> [T; 5] {
    let units = GaussianUnits { t, h };
    let v = units.variance(v0);
    gaussian_coefficients(|z, active| {
        let (mut c, mut d) = (Complex::zero(), Complex::zero());
        for (p, dt, w) in steps.clone() {
            if crate::cos::passive_zero(dt) {
                continue;
            }
            let p = units.piece(p, active);
            let q = z * T::from_f64(w);
            let psi = q * (Complex::from_real(T::from_f64(h)) - q);
            let xi = Complex::from_real(p.kappa) - q * (p.rho * p.sigma_v);
            let (dn, cn) = ptd_riccati_forcing_step(&p, dt / T::from_f64(t), psi, xi, d);
            d = dn;
            c = c + cn;
        }
        c + d * v
    })
}

// At ξ=0 the perturbation of log M is a₂z²+a₃z³+a₄z⁴ through
// second order in ξ. Imaginary arguments separate even and odd powers.
// Exponentiation adds only half the square of the linear perturbation.
fn gaussian_coefficients<T: Real>(moment: impl Fn(Complex<T>, bool) -> Complex<T>) -> [T; 5] {
    let change = |z| moment(z, true) - moment(z, false);
    let at_i = change(Complex::i());
    let fourth = (change(Complex::from_f64(0., 2.)).re - at_i.re * 4.) / 12.;
    let second = fourth - at_i.re;
    let third = -at_i.im;
    [
        second,
        third,
        fourth + second * second * 0.5,
        second * third,
        third * third * 0.5,
    ]
}

// Each z^j translates to (h ∂/∂log F)^j on the Black price.
fn zero_volvol_correction<T: Real>(coeff: [T; 5], sd: T, f: T, log_fk: T, call: bool) -> T {
    let h = sd.val();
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
    for (order, coefficient) in (2..=6).zip(coeff) {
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
    if tau.val() < 0.0 {
        return Complex::one();
    }
    if tau.val() == 0. || crate::cos::passive_zero(params.sigma_v) {
        return (-s * (tau * params.average_variance(tau))).exp();
    }
    integrated_variance_log(params, s, tau).exp()
}

fn integrated_variance_log<T: Real>(params: &HestonParams<T>, s: Complex<T>, tau: T) -> Complex<T> {
    // dB/dt = −s − κB + σ²B²/2. The same affine step also handles the
    // joint κ = s = 0 limit and the volatility curvature at σ = 0.
    let (b, a) = ptd_riccati_forcing_step(
        &PtdHestonPiece::from_heston(params),
        tau,
        s * T::from_f64(2.),
        Complex::from_real(params.kappa),
        Complex::zero(),
    );
    a + b * params.v0
}

/// Fair annualized realized variance swap rate `E[\frac{1}{T} \int_0^T v_t dt]`.
pub fn heston_realized_variance_swap_strike<T: Real>(params: &HestonParams<T>, expiry: T) -> T {
    if expiry.val() < 0.0 {
        return params.v0;
    }
    params.average_variance(expiry)
}

// The centered log transform is ½∫ E[V(T−u)] (σ B(u))² du by
// variation of constants in the CIR Riccati equation. Integrate this
// residual when log L(s) and s E[I] would nearly cancel. z = s std(I).
fn centered_variance_log<T: Real>(
    params: &HestonParams<T>,
    expiry: T,
    unit_std: T,
    z: Complex<T>,
) -> Complex<T> {
    let x = params.kappa * expiry;
    let q = z * (expiry / unit_std);
    let d2 = Complex::from_real(x * x) + q * (params.sigma_v.abs() * expiry * 2.);
    let small = d2.re.val().hypot(d2.im.val()) < 0.04;
    let d = if small { Complex::zero() } else { d2.sqrt() };
    let rule = gauss_legendre(24);
    let mut total = Complex::zero();
    // Resolve both endpoint layers even for fast mean reversion.
    let cut = (36. / x.val()).min(0.5);
    for (lo, hi) in [(0., cut), (cut, 1. - cut), (1. - cut, 1.)] {
        if hi <= lo {
            continue;
        }
        let half = 0.5 * (hi - lo);
        for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
            let u = (1. + node) * half + lo;
            let remaining = (1. - node) * half + (1. - hi);
            let e = -x * remaining;
            let mean = params.v0 * e.exp() - params.theta * e.exp_m1();
            let b = if small {
                let (c, sh) = small_hyperbolic(d2 * T::from_f64(u * u * 0.25));
                sh * T::from_f64(u) / (c + sh * (x * (u * 0.5)))
            } else {
                let h = -crate::heston::complex_expm1(-d * T::from_f64(u));
                h / (d + (Complex::from_real(x) - d) * h * T::from_f64(0.5))
            };
            total = total + b * b * (mean * (half * weight));
        }
    }
    q * q * total * (expiry * 0.5)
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
    let k = strike_integrated_var;
    let gap = expected_i - k;
    let unit_variance =
        crate::variance_of_cir_average(params.v0, params.kappa, params.theta, T::one(), expiry);
    let unit_std = if unit_variance.val() > 0. {
        expiry * unit_variance.sqrt()
    } else {
        T::zero()
    };
    let std = params.sigma_v.abs() * unit_std;
    let intrinsic = (if is_call { gap } else { -gap }).max_val(T::zero());
    let active_origin = params.sigma_v.val() != 0.
        && expected_i.val() == 0.
        && expected_i.has_nonzero_derivative_lanes();
    if std.val() == 0. && !active_origin {
        // At fixed deterministic ATM the price has a right volatility
        // derivative. The moving-strike kink keeps its intrinsic convention.
        let premium = if gap.val() == 0. && !gap.has_nonzero_derivative_lanes() {
            std / std::f64::consts::TAU.sqrt()
        } else {
            T::zero()
        };
        return df_r * (intrinsic + premium);
    }

    // Invert L(s)/s² on the put side of the zero pole, or on its
    // call side for far upper strikes. The pole's residue gives parity.
    // Keep a negative real part within the moment strip by requiring
    // (κ² + 2σ² Re(s)) T² > −π².
    let x = params.kappa.val() * expiry.val();
    let strip_scale =
        (2. * params.sigma_v.val() * expiry.val() / x.hypot(std::f64::consts::PI)).powi(2);
    let scale = std.val().max(strip_scale);
    let put = k.val() <= expected_i.val() + scale;
    let shift = if put { 1. } else { -1. };
    let scale = if put { scale.min(k.val()) } else { scale };
    let center = scale == std.val() && std.val() < 1e-3 * expected_i.val();
    let h = if center { std } else { T::from_f64(scale) };
    // At small initial variance and immigration most of the law lies
    // near zero. Invert L−1 and price the point mass at zero exactly.
    let remove_atom = expected_i.val() < 0.1 * scale;
    // For broad laws a leftward tail damps e^(sK) exponentially. Keep
    // a vertical contour for narrow laws with rapid Gaussian decay.
    let slope = if remove_atom || std.val() > 0.1 * expected_i.val() {
        0.5
    } else {
        0.
    };
    let rule = gauss_legendre(24);
    let mut sum = T::zero();
    let mut left = 0.;
    let ends = [0.5, 1., 2., 4., 8.]
        .into_iter()
        .chain((3..=32).map(|i| (i * 4) as f64));
    for right in ends {
        let half = 0.5 * (right - left);
        let mut largest = f64::NEG_INFINITY;
        for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
            let y = left + half * (1. + node);
            let bend = if y > 8. { slope } else { 0. };
            let z = Complex::from_f64(shift - bend * (y - 8.), y);
            let (exponent, phase) = if center {
                (
                    centered_variance_log(params, expiry, unit_std, z),
                    -z * (gap / h),
                )
            } else {
                let s = z / h;
                (integrated_variance_log(params, s, expiry), s * k)
            };
            let log = exponent + phase;
            largest = largest.max(log.re.val());
            let value = if remove_atom {
                largest = largest.max(phase.re.val());
                crate::heston::complex_expm1(exponent) * phase.exp()
            } else {
                log.exp()
            };
            let v = value / (z * z);
            sum += (v.re - v.im * bend) * (half * weight);
        }
        if left >= 12. && largest < -50. {
            break;
        }
        left = right;
    }
    let direct = h * (sum / std::f64::consts::PI);
    // Apply parity before flooring numerical noise. Splitting the two
    // intrinsic legs at a stochastic ATM introduces an artificial kink.
    let value = match (put, is_call) {
        (true, true) if remove_atom => direct + expected_i,
        (true, false) if remove_atom => direct + k,
        (true, true) => direct + gap,
        (false, false) => direct - gap,
        _ => direct,
    };
    df_r * if value.val() < intrinsic.val() {
        intrinsic
    } else {
        value
    }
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
    // On the unit interval V(Tu) has speed κT and diffusion σ√T.
    // Price the average directly, since the total cash can underflow.
    let scaled = HestonParams {
        kappa: params.kappa * expiry,
        sigma_v: params.sigma_v * expiry.sqrt(),
        ..*params
    };
    price_heston_integrated_variance_option(
        &scaled,
        strike_realized_var,
        T::one(),
        rate * expiry,
        is_call,
    )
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

    fn finite(z: Complex<T>) -> Result<Complex<T>, &'static str> {
        if z.re.all_lanes_finite() && z.im.all_lanes_finite() {
            Ok(z)
        } else {
            Err("non-finite joint Heston transform")
        }
    }

    /// Check the joint exponential moment as well as the computed value.
    /// Frequencies in the cash-to-stock strip require no pole search.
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
        if freqs.iter().any(|z| !(-1.0..=0.).contains(&z.im.val()))
            && !self.has_joint_moment(|j| -freqs[j].im.val())
        {
            return Err("joint Heston exponential moment crosses a Riccati pole");
        }
        ql_ad::TapeScope::rollback_on_err(|| Self::finite(self.ln_char_func(freqs)))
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
        let mut slabs = self.slabs.as_slice();
        if crate::cos::passive_zero(self.v_obs) {
            // Before the first immigration the return is deterministic.
            let first = slabs.iter().position(|s| {
                !crate::cos::passive_zero(s.piece.kappa) && !crate::cos::passive_zero(s.piece.theta)
            });
            slabs = &slabs[first.unwrap_or(slabs.len())..];
        }
        for slab in slabs.iter().rev() {
            let z = match slab.slot {
                Some(j) => freqs[j],
                None => Complex::zero(),
            };
            let (d_new, c_inc) = ptd_riccati_step(&slab.piece, T::from_f64(slab.dt), z, d);
            d = d_new;
            c = c + c_inc;
        }
        let component = |a, b, weight: fn(Complex<T>) -> T| {
            let one = ScaledJetCoeff::from_f64(1.);
            let mut terms = Vec::with_capacity(freqs.len() + 2);
            terms.push((one, [a, T::one()]));
            terms.push((one, [b, self.v_obs]));
            terms.extend(
                freqs
                    .iter()
                    .zip(&self.shifts)
                    .map(|(&z, &x)| (one, [weight(z), x])),
            );
            T::sum_products(&terms)
        };
        Complex::new(
            component(c.re, d.re, |z| -z.im),
            component(c.im, d.im, |z| z.re),
        )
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
    /// Treat a pole within rounding error of the elapsed horizon as an explosion.
    pub fn has_real_moment(&self, slot: usize, real_exp: f64) -> bool {
        if slot >= self.shifts.len() || !real_exp.is_finite() {
            return false;
        }
        if (0.0..=1.0).contains(&real_exp) {
            return true;
        }
        self.has_joint_moment(|j| if j == slot { real_exp } else { 0. })
    }

    fn has_joint_moment(&self, exponent: impl Fn(usize) -> f64) -> bool {
        let mut d_cur = 0.0_f64;
        let mut elapsed = 0.;
        let mut slabs = self.slabs.as_slice();
        if self.v_obs.val() == 0. {
            let Some(first) = slabs
                .iter()
                .position(|s| s.piece.kappa.val() > 0. && s.piece.theta.val() > 0.)
            else {
                return true;
            };
            slabs = &slabs[first..];
        }
        for slab in slabs.iter().rev() {
            let b = slab.slot.map_or(0., &exponent);
            if d_cur == 0. && (b == 0. || b == 1.) {
                continue;
            }
            let k = slab.piece.kappa.val();
            let xi = slab.piece.sigma_v.val();
            let rho = slab.piece.rho.val();
            let h = slab.dt;
            elapsed += h;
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
                    // Near b=1 under the stock tilt, the two positive
                    // roots can round together even with a finite pole.
                    let gap = if y0 > 0. && (y0 - sq).abs() < 0.5 * y0 {
                        let shift = xi * xi * d_cur;
                        shift.mul_add(shift - 2. * xi_r, 2. * xi * xi * q_force) / (y0 + sq)
                    } else {
                        y0 - sq
                    };
                    if gap <= 0. {
                        f64::INFINITY
                    } else if sq == 0. {
                        2. / y0
                    } else {
                        (2. * sq / gap).ln_1p() / sq
                    }
                };
                if pole.is_nan() || pole <= h + (128. * f64::EPSILON) * elapsed {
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
        let births = |s: &JointReturnSlab<T>| s.piece.kappa.val() > 0. && s.piece.theta.val() > 0.;
        if self.slabs[first_active..].iter().any(births) {
            return None;
        }
        // For zero forcing propagate h = 1/√(−D) from the Laplace limit
        // h=0. D can overflow even when the final exponent −v/h² is small.
        let (mut h, mut c) = (T::zero(), T::zero());
        for s in self.slabs[..first_active].iter().rev() {
            let p = &s.piece;
            let x = p.kappa * s.dt;
            let b = decay_integral_ratio(x) * s.dt;
            let noise = p.sigma_v * b.sqrt() * std::f64::consts::FRAC_1_SQRT_2;
            let length = hypot(h, noise);
            if h.val() == 0. {
                if births(s) {
                    return None;
                }
            } else if !crate::cos::passive_zero(p.kappa) && !crate::cos::passive_zero(p.theta) {
                let drift = p.kappa * p.theta;
                if noise.val() < h.val() * 0.01 {
                    let r = noise / h;
                    let u = r * r;
                    let g = T::one() + u * (u * (u * (-0.25) + 1. / 3.) - 0.5);
                    c -= (drift * b / h / h) * g;
                } else {
                    c -= ql_math::scaled_math::log_ratio(length, h)
                        * (drift * 4. / p.sigma_v / p.sigma_v);
                }
            }
            h = crate::cross_asset_model::apply_log_growth(length, x * 0.5);
            if h.val().is_infinite() {
                return Some(c.exp());
            }
        }
        if h.val() == 0. {
            return (self.v_obs.val() == 0.).then(T::one);
        }
        let log_p = c - self.v_obs / h / h;
        if log_p.val() < -745. && !log_p.has_nonzero_derivative_lanes() {
            None
        } else {
            Some(log_p.exp())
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
