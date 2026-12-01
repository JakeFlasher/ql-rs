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
fn ptd_riccati_step<T: Real>(
    piece: &PtdHestonPiece<T>,
    tau: T,
    z: Complex<T>,
    d_prev: Complex<T>,
) -> (Complex<T>, Complex<T>) {
    let i = Complex::i();
    let psi_z = z * z + i * z;
    let xi = Complex::from_real(piece.kappa) - i * piece.rho * piece.sigma_v * z;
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
    // Compute Ch = (1 + e^{-d*tau})/2 and S = (1 - e^{-d*tau})/(2*d) with Re(d) >= 0.
    let (d, ed, ch, s_kernel) = if d_tau_2.re.val().hypot(d_tau_2.im.val()) < 1e-10 {
        let d = d2.sqrt();
        let dt = d * tau;
        let one = Complex::one();
        // S = (tau / 2) * (1 - dt/2 + dt^2/6 - dt^3/24 + dt^4/120)
        let s = (one
            - dt * (Complex::from_f64(0.5, 0.0)
                - dt * (Complex::from_f64(1.0 / 6.0, 0.0)
                    - dt * (Complex::from_f64(1.0 / 24.0, 0.0) - dt * T::from_f64(1.0 / 120.0)))))
            * (tau * 0.5);
        let ed = (-dt).exp();
        let ch = (one + ed) * T::from_f64(0.5);
        (d, ed, ch, s)
    } else {
        let mut d = d2.sqrt();
        if d.re.val() < 0.0 {
            d = -d;
        }
        let ed = (-d * tau).exp();
        let one = Complex::one();
        let ch = (one + ed) * T::from_f64(0.5);
        let s = (one - ed) / (d * T::from_f64(2.0));
        (d, ed, ch, s)
    };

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
        if !v0.val().is_finite() || v0.val() < 0.0 {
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
        for p in &pieces {
            if [p.theta, p.kappa, p.sigma_v, p.rho]
                .iter()
                .any(|x| !x.val().is_finite())
                || p.theta.val() < 0.0
                || p.kappa.val() < 0.0
                || p.sigma_v.val() < 0.0
                || p.rho.val().abs() > 1.0
            {
                return Err("invalid PTD Heston piece parameters");
            }
        }
        Ok(Self {
            v0,
            time_grid,
            pieces,
        })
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

    fn cos_window(&self, rate: T, div: T, expiry: T, l_trunc: f64) -> (T, T) {
        let (c1, c2) = self.log_return_cumulants_c1_c2(rate, div, expiry);
        let c4 = (c2 * c2 * 0.25).max_val(T::zero());
        let var = c2.max_val(T::from_f64(1e-12));
        let w = T::from_f64(l_trunc) * (var + c4.sqrt()).sqrt();
        (c1 - w, c1 + w)
    }
}

fn cos_put_vk<T: Real>(a: T, b: T, a_exp: T, width: T, n: usize, om: T) -> T {
    if a.val() >= 0.0 {
        return T::zero();
    }
    let upper = b.min_val(T::zero());
    let angle = om * (upper - a);
    let sin = angle.sin();
    let psi = if n == 0 { upper - a } else { sin / om };
    let chi = (upper.exp() * (angle.cos() + om * sin) - a_exp) / (T::one() + om * om);
    T::from_f64(2.0) / width * (-chi + psi)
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
    let x0 = (spot / strike).ln();
    let (a, b) = (window.0 + x0, window.1 + x0);
    let width = b - a;
    let a_exp = a.exp();
    let mut put = T::zero();
    for n in 0..engine.n_terms {
        let om = T::from_f64(n as f64 * std::f64::consts::PI) / width;
        let ph_n = model.char_func_unit_spot(Complex::from_real(om), rate, div, expiry);
        let vk = cos_put_vk(a, b, a_exp, width, n, om);
        let phase = Complex::new(T::zero(), om * (x0 - a)).exp();
        let term = (ph_n * phase).re * vk;
        put += if n == 0 { term * 0.5 } else { term };
    }
    let put = strike * df_r * put;
    if is_call {
        put + spot * df_q - strike * df_r
    } else {
        put
    }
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
    let mut min_x0 = (spot / strikes[0]).ln();
    let mut max_x0 = min_x0;
    for &k in &strikes[1..] {
        let x0 = (spot / k).ln();
        min_x0 = min_x0.min_val(x0);
        max_x0 = max_x0.max_val(x0);
    }
    let (a, b) = (window.0 + min_x0, window.1 + max_x0);
    let width = b - a;
    let required = (eng.n_terms as f64 * (width / (window.1 - window.0)).val()).ceil();
    let n_terms = (required as usize).max(eng.n_terms).min(8192);
    let a_exp = a.exp();
    let mut terms = Vec::with_capacity(n_terms);
    for n in 0..n_terms {
        let om = T::from_f64(n as f64 * std::f64::consts::PI) / width;
        let ph_n = model.char_func_unit_spot(Complex::from_real(om), rate, div, expiry);
        let vk = cos_put_vk(a, b, a_exp, width, n, om);
        terms.push((om, ph_n, vk));
    }
    let df_r = (-rate * expiry).exp();
    let df_q = (-div * expiry).exp();
    let spot_df_q = spot * df_q;
    strikes
        .iter()
        .map(|&k| {
            let x0 = (spot / k).ln();
            let mut put = T::zero();
            for (n, &(om, ph_n, vk)) in terms.iter().enumerate() {
                let phase = Complex::new(T::zero(), om * (x0 - a)).exp();
                let term = (ph_n * phase).re * vk;
                put += if n == 0 { term * 0.5 } else { term };
            }
            let put = k * df_r * put;
            if is_call {
                put + spot_df_q - k * df_r
            } else {
                put
            }
        })
        .collect()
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
    a1: T,
    a2: T,
    a3: T,
    a4: T,
    a5: T,
    cutoff: usize,
) -> Complex<T> {
    let one_m_rho2 = T::one() - p.rho * p.rho;
    let z1 = s * s * (one_m_rho2 / (total_t * total_t * 2.0));
    let two_rho_k_m_sig = p.rho * p.kappa * 2.0 - p.sigma_v;
    let z2 = s * (two_rho_k_m_sig / (p.sigma_v * total_t * 2.0)) + s * w * (one_m_rho2 / total_t);
    let z3 = s * (p.rho / (p.sigma_v * total_t))
        + w * (two_rho_k_m_sig / (p.sigma_v * 2.0))
        + w * w * (one_m_rho2 * 0.5);
    let z4 = w * (p.rho / p.sigma_v);

    let sig2 = p.sigma_v * p.sigma_v;
    let z3_shifted = z3 - Complex::from_real(p.kappa * p.kappa / (sig2 * 2.0));
    let tau2 = tau * tau;
    let z1_tau2 = z1 * tau2;
    let z2_tau = z2 * tau;
    let sig2_tau2_half = sig2 * tau2 * 0.5;

    let n_terms = cutoff.max(4);
    let mut f = vec![Complex::zero(); n_terms];
    f[0] = Complex::one();
    f[1] = (Complex::from_real(p.kappa) - z4 * sig2) * (tau * 0.5);

    let mut f_sum = f[0] + f[1];
    let mut f_tilde = f[1] / tau;

    for n in 2..n_terms {
        let fm2 = f[n - 2];
        let fm3 = if n >= 3 { f[n - 3] } else { Complex::zero() };
        let fm4 = if n >= 4 { f[n - 4] } else { Complex::zero() };
        let prefactor = -sig2_tau2_half / T::from_f64((n * (n - 1)) as f64);
        let fn_val = (z1_tau2 * fm4 + z2_tau * fm3 + z3_shifted * fm2) * prefactor;
        f[n] = fn_val;
        f_sum = f_sum + fn_val;
        f_tilde = f_tilde + fn_val * (T::from_f64(n as f64) / tau);
    }

    (-f_tilde / f_sum * a1 - f_sum.ln() * a2 + s * a3 + w * a4 + a5).exp()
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
        60,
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

    let sig2 = params.sigma_v * params.sigma_v;
    let a1 = params.v0 * 2.0 / sig2;
    let a2 = params.kappa * params.theta * 2.0 / sig2;
    let integrated_carry = (rate - div) * tau * tau * 0.5;
    let a3 = (tau * log_s0 + integrated_carry) / total_t
        - params.kappa * params.theta * params.rho * tau * tau / (params.sigma_v * total_t * 2.0)
        - params.rho * tau * params.v0 / (params.sigma_v * total_t);
    let a4 = log_s0 + (rate - div) * tau - params.rho * params.v0 / params.sigma_v
        + params.rho * params.kappa * params.theta * tau / params.sigma_v;
    let a5 = (params.kappa * params.v0 + params.kappa * params.kappa * params.theta * tau) / sig2;

    let phi_1 = kim_wee_cont_phi(
        params,
        Complex::one(),
        Complex::zero(),
        tau,
        total_t,
        a1,
        a2,
        a3,
        a4,
        a5,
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
            a1,
            a2,
            a3,
            a4,
            a5,
            summation_cutoff,
        );
        let inner2 = kim_wee_cont_phi(
            params,
            i_xi,
            Complex::zero(),
            tau,
            total_t,
            a1,
            a2,
            a3,
            a4,
            a5,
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

/// Return `(F_tilde / F, ln(F))` for the discrete Asian recursion step over `d_tau`,
/// factored by `e^{0.5 * d_tau * temp}` so `cosh`/`sinh` never overflow at high `xi`.
#[inline]
fn discr_asian_ratio_and_log_f<T: Real>(
    kappa: T,
    sig2: T,
    z1: Complex<T>,
    z2: Complex<T>,
    d_tau: f64,
) -> (Complex<T>, Complex<T>) {
    let delta2 = Complex::from_real(kappa * kappa) - z1 * (sig2 * 2.0);
    let b = Complex::from_real(kappa) - z2 * sig2;
    let dt2 = delta2 * T::from_f64(d_tau * d_tau);
    if dt2.re.val().hypot(dt2.im.val()) < 1e-10 {
        // Small |delta * d_tau| series without 0/0 division:
        // F = (1 + d_tau^2*delta^2/8) + b*(d_tau/2)*(1 + d_tau^2*delta^2/24)
        // F_tilde = 0.25*d_tau*delta^2*(1 + d_tau^2*delta^2/24) + 0.5*b*(1 + d_tau^2*delta^2/8)
        let one = Complex::one();
        let c_h = one + dt2 * T::from_f64(0.125);
        let s_h = (one + dt2 * T::from_f64(1.0 / 24.0)) * T::from_f64(0.5 * d_tau);
        let f_val = c_h + b * s_h;
        let f_tilde = delta2 * (s_h * T::from_f64(0.5)) + b * (c_h * T::from_f64(0.5));
        return (f_tilde / f_val, f_val.ln());
    }
    let mut delta = delta2.sqrt();
    if delta.re.val() < 0.0 {
        delta = -delta;
    }
    let ed = (-delta * T::from_f64(d_tau)).exp();
    let one = Complex::one();
    let c0 = (one + ed) * T::from_f64(0.5);
    let s0 = (one - ed) / (delta * T::from_f64(2.0));
    let denom = c0 + b * s0;
    let num = (delta2 * s0 + b * c0) * T::from_f64(0.5);
    let log_f = delta * T::from_f64(0.5 * d_tau) + denom.ln();
    (num / denom, log_f)
}

#[allow(clippy::too_many_arguments)]
fn kim_wee_discr_phi<T: Real>(
    p: &HestonParams<T>,
    log_s0: T,
    s: Complex<T>,
    w: Complex<T>,
    expiry: f64,
    k_star: usize,
    total_n: usize,
    future_times: &[f64],
    future_log_drifts: &[T],
    expiry_log_drift: T,
) -> Complex<T> {
    let n_f = total_n as f64;
    let k_star_f = k_star as f64;
    let sig2 = p.sigma_v * p.sigma_v;
    let one_m_rho2 = T::one() - p.rho * p.rho;
    let two_rho_k_m_sig = p.rho * p.kappa * 2.0 - p.sigma_v;

    // tau_grid corresponds to indices k = k_star ..= total_n + 1:
    // index 0 -> k = k_star (start_time = 0.0),
    // index j (1..=m) -> k = k_star + j (future_times[j - 1]),
    // index m + 1 -> k = total_n + 1 (expiry).
    let m = future_times.len();
    debug_assert_eq!(k_star + m, total_n);

    let z_at = |k: usize| -> Complex<T> {
        let u = s * T::from_f64((total_n + 1 - k) as f64) + w * T::from_f64(n_f);
        let term1 = u * (two_rho_k_m_sig / (p.sigma_v * T::from_f64(2.0 * n_f)));
        let term2 = u * u * (one_m_rho2 / T::from_f64(2.0 * n_f * n_f));
        term1 + term2
    };
    let omega_at = |k: usize| -> Complex<T> {
        if k == k_star {
            Complex::zero()
        } else if k == total_n + 1 {
            w * (p.rho / p.sigma_v)
        } else {
            s * (p.rho / (p.sigma_v * T::from_f64(n_f)))
        }
    };
    let tau_at = |k: usize| -> f64 {
        if k == k_star {
            0.0
        } else if k == total_n + 1 {
            expiry
        } else {
            future_times[k - k_star - 1]
        }
    };

    // Bottom-up O(N) backward pass from k = total_n + 1 down to k = k_star:
    let len = m + 2;
    let mut omega_tilde = vec![Complex::zero(); len];
    let mut log_f_sum = Complex::zero();
    omega_tilde[len - 1] = omega_at(total_n + 1);

    for offset in (0..=m).rev() {
        let k = k_star + offset;
        let d_tau = tau_at(k + 1) - tau_at(k);
        let z_kp1 = z_at(k + 1);
        let om_kp1 = omega_tilde[offset + 1];
        let (ratio, log_f) = discr_asian_ratio_and_log_f(p.kappa, sig2, z_kp1, om_kp1, d_tau);
        log_f_sum = log_f_sum + log_f;
        omega_tilde[offset] =
            omega_at(k) + Complex::from_real(p.kappa / sig2) - ratio * (T::from_f64(2.0) / sig2);
    }

    let temp = -p.rho * p.kappa * p.theta / p.sigma_v;
    let sum_t: f64 = future_times.iter().sum();
    let sum_drift: T = future_log_drifts
        .iter()
        .copied()
        .fold(T::zero(), |acc, x| acc + x);

    let a_term1 =
        (s * T::from_f64((n_f - k_star_f) / n_f) + w) * (log_s0 - p.rho * p.v0 / p.sigma_v);
    let a_term2 = (s * T::from_f64(sum_t / n_f) + w * T::from_f64(expiry)) * temp
        + w * expiry_log_drift
        + s * (sum_drift / T::from_f64(n_f));
    let a_term = a_term1 + a_term2;

    let omega_term = omega_tilde[0] * p.v0;
    let term3 = p.kappa * p.kappa * p.theta * T::from_f64(expiry) / sig2;
    let term4 = log_f_sum * (p.kappa * p.theta * 2.0 / sig2);

    (a_term + omega_term + term3 - term4).exp()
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

    let total_n = past_fixings + sorted_future.len();
    assert!(total_n > 0, "discrete Asian requires at least one fixing");
    assert!(
        running_product.val() > 0.0,
        "positive running_product required for geometric Asian"
    );

    let df_r = (-rate * T::from_f64(expiry)).exp();
    if sorted_future.is_empty() || expiry <= 0.0 {
        let g = (running_product.ln() / T::from_f64(total_n as f64)).exp();
        let payoff = if is_call {
            (g - strike).max_val(T::zero())
        } else {
            (strike - g).max_val(T::zero())
        };
        return df_r * payoff;
    }

    let carry = rate - div;
    let future_drifts: Vec<T> = sorted_future
        .iter()
        .map(|&tk| carry * T::from_f64(tk))
        .collect();
    let expiry_drift = carry * T::from_f64(expiry);

    price_heston_discrete_geom_asian_impl(
        params,
        spot,
        strike,
        expiry,
        &sorted_future,
        &future_drifts,
        expiry_drift,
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

    let total_n = past_fixings + sorted_future.len();
    assert!(total_n > 0, "discrete Asian requires at least one fixing");
    assert!(
        running_product.val() > 0.0,
        "positive running_product required for geometric Asian"
    );

    let df_r = r_curve.discount_factor(expiry);
    if sorted_future.is_empty() || expiry <= 0.0 {
        let g = (running_product.ln() / T::from_f64(total_n as f64)).exp();
        let payoff = if is_call {
            (g - strike).max_val(T::zero())
        } else {
            (strike - g).max_val(T::zero())
        };
        return df_r * payoff;
    }

    let future_drifts: Vec<T> = sorted_future
        .iter()
        .map(|&tk| -(r_curve.discount_factor(tk) / q_curve.discount_factor(tk)).ln())
        .collect();
    let expiry_drift = -(df_r / q_curve.discount_factor(expiry)).ln();

    price_heston_discrete_geom_asian_impl(
        params,
        spot,
        strike,
        expiry,
        &sorted_future,
        &future_drifts,
        expiry_drift,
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
    expiry_drift: T,
    df_r: T,
    past_fixings: usize,
    running_product: T,
    xi_right_limit: f64,
    is_call: bool,
) -> T {
    let total_n = past_fixings + sorted_future.len();
    let prefactor = if past_fixings > 0 {
        (running_product.ln() / T::from_f64(total_n as f64)).exp()
    } else {
        T::one()
    };
    let adj_strike = strike / prefactor;
    let log_k = adj_strike.ln();
    let log_s0 = spot.ln();

    let phi_1 = kim_wee_discr_phi(
        params,
        log_s0,
        Complex::one(),
        Complex::zero(),
        expiry,
        past_fixings,
        total_n,
        sorted_future,
        future_drifts,
        expiry_drift,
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
        let inner1 = kim_wee_discr_phi(
            params,
            log_s0,
            Complex::new(T::one(), xi),
            Complex::zero(),
            expiry,
            past_fixings,
            total_n,
            sorted_future,
            future_drifts,
            expiry_drift,
        );
        let inner2 = kim_wee_discr_phi(
            params,
            log_s0,
            i_xi,
            Complex::zero(),
            expiry,
            past_fixings,
            total_n,
            sorted_future,
            future_drifts,
            expiry_drift,
        ) * (-adj_strike);
        let phase = (-i_xi * log_k).exp();
        let val = ((inner1 + inner2) * phase / (i_unit * xi)).re;
        integral += val * T::from_f64(0.5 * xi_right_limit * weight);
    }
    let term2 = integral / T::from_f64(std::f64::consts::PI);

    if is_call {
        df_r * prefactor * (term1 + term2)
    } else {
        df_r * prefactor * (-term1 + term2)
    }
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
