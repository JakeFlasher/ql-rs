//! TR-BDF2 time-stepping, forward Fokker–Planck operators, risk-neutral density
//! calculators (`BsmRnd`, `CevRnd`, `SquareRootCirRnd`, `HestonRnd`,
//! `LocalVolFokkerPlanck1dRnd`), and 2D Heston-SLV FDM leverage calibration and pricing.

use crate::grid2d::cir_rates;
use crate::{AdiScheme, PdeError, SinhGrid1D, checked_grid_size};
use ql_ad::Real;
use ql_math::{
    brent_solve, gauss_kronrod_integrate_report_with_relative_tol, inv_chi_square_cdf,
    inv_norm_cdf_f64, lgamma_f64, norm_cdf, norm_pdf, try_incomplete_gamma_pq_f64,
    try_noncentral_chi_square_cdf_f64, try_noncentral_chi_square_sf_f64,
};
use ql_models::{Complex, HestonParams};

/// Optimal Bank–Coughran–Fichtner–Grosse–Rose–Smith (1985) TR-BDF2 splitting parameter
/// $\alpha = 2 - \sqrt{2}$, which minimizes local truncation error and equates the
/// diagonal implicit shift $\frac{\alpha}{2} = \frac{1-\alpha}{2-\alpha}$ of both stages.
pub const TRBDF2_DEFAULT_ALPHA: f64 = 2.0 - std::f64::consts::SQRT_2;

// -----------------------------------------------------------------------------
// Special functions: lgamma, regularized incomplete gamma, non-central chi^2,
// and positive quantiles.
// -----------------------------------------------------------------------------

#[inline]
pub(crate) fn gamma_p_and_q(a: f64, x: f64) -> (f64, f64) {
    try_incomplete_gamma_pq_f64(a, x).unwrap_or((f64::NAN, f64::NAN))
}

#[inline]
pub(crate) fn gamma_p(a: f64, x: f64) -> f64 {
    gamma_p_and_q(a, x).0
}

#[inline]
pub(crate) fn gamma_p_inv(a: f64, q: f64) -> f64 {
    if q <= 0.0 {
        return 0.0;
    }
    if q >= 1.0 {
        return f64::INFINITY;
    }
    0.5 * inv_chi_square_cdf(q, 2.0 * a)
}

pub(crate) fn nc_chi2_pdf(df: f64, ncp: f64, x: f64) -> f64 {
    if !(df.is_finite() && ncp.is_finite() && x.is_finite() && df > 0.0 && ncp >= 0.0) {
        return f64::NAN;
    }
    if x <= 0.0 {
        return if x == 0. && df < 2. {
            f64::INFINITY
        } else if x == 0.0 && df == 2.0 {
            0.5 * (-0.5 * ncp).exp()
        } else {
            0.0
        };
    }
    let half_df = 0.5 * df;
    let half_l = 0.5 * ncp;
    let half_x = 0.5 * x;
    let nu = half_df - 1.;
    let r = nu.hypot(ncp.sqrt() * x.sqrt());
    if r >= 1e4 {
        // DLMF 10.41.3, 10.41.10. Uniform in Bessel order and argument.
        // Write the exponent in d = x/(nu+r)-1 to cancel the linear term
        // analytically near the mode, even when df is as large as ncp.
        let d = ((x - ncp) - 2. * nu) / (nu + r + ncp);
        if d <= -1. || !d.is_finite() {
            return 0.;
        }
        let w = ql_ad::ScaledJetCoeff::from_f64;
        let log_gap = if d.abs() < 1e-3 {
            (ql_math::scaled_math::scaled_ln_1p(w(d)) - w(d)).to_f64()
        } else {
            d.ln_1p() - d
        };
        let exponent = nu * log_gap - half_l * d * d;
        let p2 = (nu / r).powi(2);
        let u1 = (3. - 5. * p2) / 24.;
        let u2 = (81. + p2 * (-462. + 385. * p2)) / 1152.;
        return (1. + (u1 + u2 / r) / r) * exponent.exp()
            / (2. * std::f64::consts::TAU.sqrt() * r.sqrt());
    }
    if ncp == 0. {
        return 0.5 * ((half_df - 1.) * half_x.ln() - half_x - lgamma_f64(half_df)).exp();
    }
    let prod = ncp * x;
    // Exact joint mode j* of w_j * g_j where ratio t_{j+1}/t_j = (ncp*x) / (4*(j+1)*(df/2 + j)).
    let j_star = ((-half_df - 1.0 + r) * 0.5).floor().max(0.0) as usize;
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

#[inline]
pub(crate) fn nc_chi2_cdf(df: f64, ncp: f64, x: f64) -> f64 {
    try_noncentral_chi_square_cdf_f64(x, df, ncp).unwrap_or(f64::NAN)
}

// Invert in log units around a model scale. A fixed tolerance on the
// original axis can exceed the entire lower tail or the cash unit.
fn positive_quantile(scale: f64, q: f64, cdf: impl Fn(f64) -> f64) -> f64 {
    if !scale.is_finite() || scale <= 0. {
        return f64::NAN;
    }
    let state = |z: f64| {
        let x = scale * z.exp();
        if x.is_normal() {
            x
        } else {
            (scale.ln() + z).exp()
        }
    };
    let gap = |z: f64| {
        let x = state(z);
        if x.is_infinite() { 1. - q } else { cdf(x) - q }
    };
    let center = gap(0.);
    if center == 0. {
        return scale;
    }
    if !center.is_finite() {
        return f64::NAN;
    }
    let mut right = -center.signum() * std::f64::consts::LN_2;
    let mut left = 0.0_f64;
    // Twelve doublings span the entire positive binary64 range.
    for _ in 0..=12 {
        let y = gap(right);
        if !y.is_finite() {
            return f64::NAN;
        }
        if y == 0. {
            return state(right);
        }
        if y.signum() != center.signum() {
            return brent_solve(gap, left.min(right), left.max(right), 2e-15, 128)
                .map(state)
                .unwrap_or(f64::NAN);
        }
        left = right;
        right *= 2.;
    }
    f64::NAN
}

fn nc_chi2_quantile(df: f64, ncp: f64, q: f64) -> f64 {
    if ncp == 0. {
        return inv_chi_square_cdf(q, df);
    }
    // The j=0 Poisson component alone puts a lower bound on the CDF.
    // In particular, if its upper quantile rounds to zero, so does ours.
    let log_upper = q.ln() + 0.5 * ncp;
    if log_upper < 0. && inv_chi_square_cdf(log_upper.exp(), df) == 0. {
        return 0.;
    }
    positive_quantile(df + ncp, q, |x| nc_chi2_cdf(df, ncp, x))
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

    fn check_shape(&self, n: usize) -> Result<(), PdeError> {
        if self.len() != n
            || self.lower.len() != n
            || self.upper.len() != n
            || self.forcing.len() != n
        {
            return Err(PdeError::InvalidGrid);
        }
        Ok(())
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

/// Step configuration for [`AdiWorkspace2D`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct AdiStep2D {
    pub(crate) h: f64,
    pub(crate) scheme: AdiScheme,
    pub(crate) is_damp: bool,
    pub(crate) hv_theta: f64,
}

/// Reusable scratch workspace for 2D ADI Douglas / Craig–Sneyd / Modified Craig–Sneyd /
/// Hundsdorfer–Verwer predictor-corrector steps.
pub(crate) struct AdiWorkspace2D<T> {
    a0: Vec<T>,
    a1: Vec<T>,
    a2: Vec<T>,
    a0_y2: Vec<T>,
    a1_y2: Vec<T>,
    a2_y2: Vec<T>,
    y0: Vec<T>,
    tmp: Vec<T>,
    y1: Vec<T>,
    y2: Vec<T>,
}

impl<T: Real> AdiWorkspace2D<T> {
    pub(crate) fn new(n2: usize) -> Self {
        Self {
            a0: vec![T::zero(); n2],
            a1: vec![T::zero(); n2],
            a2: vec![T::zero(); n2],
            a0_y2: vec![T::zero(); n2],
            a1_y2: vec![T::zero(); n2],
            a2_y2: vec![T::zero(); n2],
            y0: vec![T::zero(); n2],
            tmp: vec![T::zero(); n2],
            y1: vec![T::zero(); n2],
            y2: vec![T::zero(); n2],
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn predictor<C>(
        &mut self,
        u_in: &[T],
        h: f64,
        th: f64,
        ctx: &mut C,
        apply: &mut impl FnMut(&mut C, bool, &[T], &mut [T], &mut [T], &mut [T]),
        sweep_1: &mut impl FnMut(&mut C, &[T], &mut [T], f64),
        sweep_2: &mut impl FnMut(&mut C, &[T], &mut [T], f64),
    ) {
        let n2 = u_in.len();
        let th_h = th * h;
        apply(ctx, false, u_in, &mut self.a0, &mut self.a1, &mut self.a2);
        for k in 0..n2 {
            self.y0[k] = u_in[k] + (self.a0[k] + self.a1[k] + self.a2[k]) * h;
            self.tmp[k] = self.y0[k] - self.a1[k] * th_h;
        }
        sweep_1(ctx, &self.tmp, &mut self.y1, th_h);
        for k in 0..n2 {
            self.tmp[k] = self.y1[k] - self.a2[k] * th_h;
        }
        sweep_2(ctx, &self.tmp, &mut self.y2, th_h);
    }

    #[allow(clippy::too_many_arguments)]
    fn corrector<C>(
        &mut self,
        u_out: &mut [T],
        h: f64,
        th: f64,
        step_scheme: AdiScheme,
        ctx: &mut C,
        apply: &mut impl FnMut(&mut C, bool, &[T], &mut [T], &mut [T], &mut [T]),
        sweep_1: &mut impl FnMut(&mut C, &[T], &mut [T], f64),
        sweep_2: &mut impl FnMut(&mut C, &[T], &mut [T], f64),
    ) {
        let n2 = u_out.len();
        let th_h = th * h;
        match step_scheme {
            AdiScheme::Douglas => u_out.copy_from_slice(&self.y2),
            _ => {
                apply(
                    ctx,
                    true,
                    &self.y2,
                    &mut self.a0_y2,
                    &mut self.a1_y2,
                    &mut self.a2_y2,
                );
                match step_scheme {
                    AdiScheme::CraigSneyd => {
                        for k in 0..n2 {
                            self.tmp[k] = self.y0[k] + (self.a0_y2[k] - self.a0[k]) * (0.5 * h)
                                - self.a1[k] * th_h;
                        }
                    }
                    AdiScheme::ModifiedCraigSneyd => {
                        for k in 0..n2 {
                            let dl = (self.a0_y2[k] - self.a0[k])
                                + (self.a1_y2[k] - self.a1[k])
                                + (self.a2_y2[k] - self.a2[k]);
                            self.tmp[k] = self.y0[k]
                                + (self.a0_y2[k] - self.a0[k]) * th_h
                                + dl * ((0.5 - th) * h)
                                - self.a1[k] * th_h;
                        }
                    }
                    AdiScheme::HundsdorferVerwer => {
                        for k in 0..n2 {
                            let dl = (self.a0_y2[k] - self.a0[k])
                                + (self.a1_y2[k] - self.a1[k])
                                + (self.a2_y2[k] - self.a2[k]);
                            self.tmp[k] = self.y0[k] + dl * (0.5 * h) - self.a1_y2[k] * th_h;
                        }
                    }
                    AdiScheme::Douglas => unreachable!(),
                }
                sweep_1(ctx, &self.tmp, &mut self.y1, th_h);
                match step_scheme {
                    AdiScheme::HundsdorferVerwer => {
                        for k in 0..n2 {
                            self.tmp[k] = self.y1[k] - self.a2_y2[k] * th_h;
                        }
                    }
                    AdiScheme::CraigSneyd | AdiScheme::ModifiedCraigSneyd => {
                        for k in 0..n2 {
                            self.tmp[k] = self.y1[k] - self.a2[k] * th_h;
                        }
                    }
                    AdiScheme::Douglas => unreachable!(),
                }
                sweep_2(ctx, &self.tmp, u_out, th_h);
            }
        }
    }

    /// Advance `u_in` into `u_out` by one 2D ADI step.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_into<C>(
        &mut self,
        u_in: &[T],
        u_out: &mut [T],
        step: AdiStep2D,
        ctx: &mut C,
        mut apply: impl FnMut(&mut C, bool, &[T], &mut [T], &mut [T], &mut [T]),
        mut sweep_1: impl FnMut(&mut C, &[T], &mut [T], f64),
        mut sweep_2: impl FnMut(&mut C, &[T], &mut [T], f64),
    ) {
        let th = if step.is_damp { 1.0 } else { step.hv_theta };
        let step_scheme = if step.is_damp {
            AdiScheme::Douglas
        } else {
            step.scheme
        };
        self.predictor(
            u_in,
            step.h,
            th,
            ctx,
            &mut apply,
            &mut sweep_1,
            &mut sweep_2,
        );
        self.corrector(
            u_out,
            step.h,
            th,
            step_scheme,
            ctx,
            &mut apply,
            &mut sweep_1,
            &mut sweep_2,
        );
    }

    /// Advance `u` in place by one 2D ADI step.
    pub(crate) fn step_in_place<C>(
        &mut self,
        u: &mut [T],
        step: AdiStep2D,
        ctx: &mut C,
        mut apply: impl FnMut(&mut C, bool, &[T], &mut [T], &mut [T], &mut [T]),
        mut sweep_1: impl FnMut(&mut C, &[T], &mut [T], f64),
        mut sweep_2: impl FnMut(&mut C, &[T], &mut [T], f64),
    ) {
        let th = if step.is_damp { 1.0 } else { step.hv_theta };
        let step_scheme = if step.is_damp {
            AdiScheme::Douglas
        } else {
            step.scheme
        };
        self.predictor(u, step.h, th, ctx, &mut apply, &mut sweep_1, &mut sweep_2);
        self.corrector(
            u,
            step.h,
            th,
            step_scheme,
            ctx,
            &mut apply,
            &mut sweep_1,
            &mut sweep_2,
        );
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
    /// Set prescribed Dirichlet data on zero operator rows (no-op by default).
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
        let op = TridiagOp1D::new(u.len());
        self.step_1d_impl(u, t0, dt, op, |t, op| {
            build_op(t, op);
            Ok(())
        })
    }

    /// Convenience 1D autonomous TR-BDF2 step $\frac{du}{d\tau} = L u$.
    pub fn step_1d<T: Real>(
        &self,
        u: &mut [T],
        dt: T,
        op: &TridiagOp1D<T>,
    ) -> Result<(), PdeError> {
        self.step_1d_impl(u, 0., dt, op, |_, _| Ok(()))
    }

    // Borrow a fixed operator or rebuild an owned operator at each stage.
    fn step_1d_impl<T: Real, O: std::borrow::Borrow<TridiagOp1D<T>>>(
        &self,
        u: &mut [T],
        t0: f64,
        dt: T,
        mut op: O,
        mut build_op: impl FnMut(f64, &mut O) -> Result<(), PdeError>,
    ) -> Result<(), PdeError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !self.alpha.is_finite()
                || self.alpha <= 0.0
                || self.alpha >= 1.0
                || !t0.is_finite()
                || !dt.all_lanes_finite()
                || !(t0 + dt.val()).is_finite()
            {
                return Err(PdeError::InvalidParameters(
                    "invalid TR-BDF2 step parameters",
                ));
            }
            op.borrow().check_shape(u.len())?;
            if !u.iter().all(|x| x.all_lanes_finite()) {
                return Err(PdeError::InvalidParameters(
                    "non-finite TR-BDF2 input state",
                ));
            }
            let n = u.len();
            if n == 0 {
                return Ok(());
            }
            let half_alpha_dt = dt * T::from_f64(0.5 * self.alpha);
            let beta_dt = dt * T::from_f64((1.0 - self.alpha) / (2.0 - self.alpha));
            let t_star = t0 + self.alpha * dt.val();
            let t_next = t0 + dt.val();

            let mut lu0 = vec![T::zero(); n];
            let mut rhs_tr = vec![T::zero(); n];
            let mut u_star = vec![T::zero(); n];
            let mut u_next = vec![T::zero(); n];
            let mut c_scratch = vec![T::zero(); n];

            // Stage 1: Trapezoidal step over [t0, t0 + alpha * dt].
            build_op(t0, &mut op)?;
            op.borrow().check_shape(n)?;
            op.borrow().apply_into(u, &mut lu0);
            for i in 0..n {
                rhs_tr[i] = u[i] + half_alpha_dt * lu0[i];
            }
            build_op(t_star, &mut op)?;
            op.borrow().check_shape(n)?;
            op.borrow()
                .solve_implicit(&rhs_tr, half_alpha_dt, true, &mut u_star, &mut c_scratch);

            // Stage 2: BDF2 step from (u^n, u^*) to u^{n+1}.
            let denom = T::from_f64(self.alpha * (2.0 - self.alpha));
            for i in 0..n {
                rhs_tr[i] = u[i] + (u_star[i] - u[i]) / denom;
            }
            build_op(t_next, &mut op)?;
            op.borrow().check_shape(n)?;
            op.borrow()
                .solve_implicit(&rhs_tr, beta_dt, true, &mut u_next, &mut c_scratch);
            if !u_next.iter().all(|x| x.all_lanes_finite()) {
                return Err(PdeError::SolverFailed("non-finite TR-BDF2 output state"));
            }
            u.copy_from_slice(&u_next);
            Ok(())
        })
    }

    /// Advance a 2D ADI operator $\frac{du}{d\tau} = (A_0 + A_1 + A_2) u$ from $t_0$ to $t_0 + \Delta t$
    /// using a Hundsdorfer–Verwer predictor over $\alpha \Delta t$ followed by ADI-preconditioned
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
            || !t0.is_finite()
            || !dt.is_finite()
            || !(t0 + dt).is_finite()
            || !self.rel_tol.is_finite()
            || self.rel_tol <= 0.0
        {
            return Err(PdeError::InvalidParameters("invalid 2D TR-BDF2 parameters"));
        }
        let n = op.len();
        if u.len() != n {
            return Err(PdeError::InvalidGrid);
        }
        if !u.iter().all(|v| v.is_finite()) {
            return Err(PdeError::InvalidParameters(
                "non-finite 2D TR-BDF2 input state",
            ));
        }
        if n == 0 {
            return Ok(0);
        }

        let h_tr = self.alpha * dt;
        let t_star = t0 + h_tr;
        let t_next = t0 + dt;
        let beta = (1.0 - self.alpha) / (2.0 - self.alpha) * dt;

        // Stage 1: second-order HV step over h_tr = alpha * dt.
        let mut ws = AdiWorkspace2D::new(n);
        let mut u_star = vec![0.0; n];
        ws.step_into(
            u,
            &mut u_star,
            AdiStep2D {
                h: h_tr,
                scheme: AdiScheme::HundsdorferVerwer,
                is_damp: false,
                hv_theta: 0.5,
            },
            &mut (),
            |_, corrector, state, a0, a1, a2| {
                op.apply_parts(if corrector { t_star } else { t0 }, state, a0, a1, a2)
            },
            |_, rhs, out, h| op.solve_direction(1, t_star, h, rhs, out),
            |_, rhs, out, h| {
                op.solve_direction(2, t_star, h, rhs, out);
                op.enforce_boundaries(t_star, out);
            },
        );
        let AdiWorkspace2D {
            mut a0,
            mut a1,
            mut a2,
            mut tmp,
            ..
        } = ws;

        // Stage 2: BDF2 right-hand side f = (u^* - (1-alpha)^2 u^n) / (alpha*(2-alpha)).
        let denom = self.alpha * (2.0 - self.alpha);
        let mut f_rhs = vec![0.0; n];
        for k in 0..n {
            f_rhs[k] = u[k] + (u_star[k] - u[k]) / denom;
        }
        // Dirichlet rows of L vanish, so their prescribed values enter
        // the right-hand side before the interior solve.
        op.enforce_boundaries(t_next, &mut f_rhs);

        // A power-of-two change of units protects BiCGSTAB dot products
        // from underflow and overflow without changing the linear system.
        let magnitude = f_rhs.iter().map(|x| x.abs()).fold(0., f64::max);
        let unit =
            f64::from_bits(magnitude.to_bits() & f64::INFINITY.to_bits()).max(f64::MIN_POSITIVE);
        for x in &mut f_rhs {
            *x /= unit;
        }
        let mut finish = |x: &mut [f64], iters| {
            for value in x.iter_mut() {
                *value *= unit;
            }
            op.enforce_boundaries(t_next, x);
            if !x.iter().all(|v| v.is_finite()) {
                return Err(PdeError::SolverFailed("non-finite 2D TR-BDF2 output state"));
            }
            u.copy_from_slice(x);
            Ok(iters)
        };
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
        if !r_norm0.is_finite() || !rhs_norm.is_finite() {
            return Err(PdeError::SolverFailed(
                "non-finite 2D TR-BDF2 initial residual",
            ));
        }
        if r_norm0 <= self.rel_tol * rhs_norm {
            return finish(&mut x, 0);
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

        for iter in 1..=self.max_iter {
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

        // Recompute the true residual after convergence, breakdown or the cap.
        apply_a(&x, &mut ax, &mut a0, &mut a1, &mut a2);
        for k in 0..n {
            r[k] = f_rhs[k] - ax[k];
        }
        let residual = dot(&r, &r).sqrt();
        if !residual.is_finite() || residual > self.rel_tol * rhs_norm {
            return Err(PdeError::SolverFailed(
                "2D TR-BDF2 BiCGSTAB did not converge",
            ));
        }
        finish(&mut x, iters)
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
    if v_pos == 0. {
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
        let mean = self.spot.ln() + (self.rate - self.div) * t - 0.5 * sd * sd;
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
        let z = f.powf(omb) / (self.alpha * omb);
        if z.is_normal() {
            z * z
        } else {
            (2. * (omb * f.ln() - self.alpha.ln() - omb.abs().ln())).exp()
        }
    }

    #[inline]
    fn inv_transform_x(&self, x: f64) -> f64 {
        let omb = 1.0 - self.beta;
        let root = x.sqrt() * omb.abs() * self.alpha;
        if root.is_normal() {
            root.powf(1. / omb)
        } else {
            ((0.5 * x.ln() + self.alpha.ln() + omb.abs().ln()) / omb).exp()
        }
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
            let sd = self.alpha * self.f0.powf(self.beta - 1.) * t.sqrt();
            return norm_pdf(ql_math::scaled_math::log_ratio(f, self.f0) / sd + 0.5 * sd) / sd / f;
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
        if f <= 0. {
            return if f < 0. { 0. } else { self.mass_at_zero(t) };
        }
        if self.is_lognormal() {
            let sd = self.alpha * self.f0.powf(self.beta - 1.) * t.sqrt();
            return norm_cdf(ql_math::scaled_math::log_ratio(f, self.f0) / sd + 0.5 * sd);
        }
        let delta = self.delta();
        let x0 = self.transform_x(self.f0);
        let y = self.transform_x(f);
        if y.is_infinite() && x0.is_finite() {
            return if delta < 2. { 1. } else { 0. };
        }
        if delta < 2.0 {
            try_noncentral_chi_square_sf_f64(x0 / t, 2.0 - delta, y / t)
        } else {
            try_noncentral_chi_square_sf_f64(y / t, delta, x0 / t)
        }
        .unwrap_or(f64::NAN)
    }

    fn invcdf(&self, q: f64, t: f64) -> f64 {
        if !(q.is_finite() && t.is_finite() && q > 0.0 && q < 1.0 && t > 0.0) {
            return f64::NAN;
        }
        if self.is_lognormal() {
            let sd = self.alpha * self.f0.powf(self.beta - 1.) * t.sqrt();
            return ql_ad::ScaledJetCoeff::from_log_product(
                self.f0,
                sd * (inv_norm_cdf_f64(q) - 0.5 * sd),
            )
            .to_f64();
        }
        let delta = self.delta();
        if delta >= 2.0 && q > 0.5 {
            let x0 = self.transform_x(self.f0);
            let q_chi = nc_chi2_quantile(delta, x0 / t, 1.0 - q);
            return self.inv_transform_x(q_chi * t);
        }
        let m0 = self.mass_at_zero(t);
        if q <= m0 {
            return 0.0;
        }
        positive_quantile(self.f0, q, |f| self.cdf(f, t))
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
        let k = d / one_m_e;
        let ncp = (ql_ad::ScaledJetCoeff::from_log_product(self.v0, -kt) * k).to_f64();
        (df, k, ncp)
    }

    pub fn stationary_pdf(&self, v: f64) -> f64 {
        if !v.is_finite() {
            return f64::NAN;
        }
        let d = 4. * self.kappa / (self.sigma * self.sigma);
        nc_chi2_pdf(d * self.theta, 0., d * v) * d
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
        if v < 0.0 {
            return 0.0;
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
        let (df, k, ncp) = self.df_and_scale(t);
        nc_chi2_cdf(df, ncp, v * k)
    }

    fn invcdf(&self, q: f64, t: f64) -> f64 {
        if !(q.is_finite() && t.is_finite() && q > 0.0 && q < 1.0 && t > 0.0) {
            return f64::NAN;
        }
        let (df, k, ncp) = self.df_and_scale(t);
        nc_chi2_quantile(df, ncp, q) / k
    }
}

/// Heston log-spot risk-neutral density (`HestonRNDCalculator`, state $x = \ln S_t$)
/// via Little-Heston-Trap Fourier inversion with a scaled logarithmic frequency transform.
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

    fn normal(&self, t: f64) -> BsmRnd {
        let h = self.params;
        BsmRnd {
            spot: self.spot,
            rate: self.rate,
            div: self.div,
            sigma: ql_math::ou_moments::mean_reverting_average(h.v0, h.theta, h.kappa * t).sqrt(),
        }
    }

    fn inverse_fourier(&self, x: f64, t: f64, pdf: bool) -> f64 {
        if !(x.is_finite() && t.is_finite() && t > 0.) {
            return f64::NAN;
        }
        let normal = self.normal(t);
        let (mean, sd) = normal.params(t);
        let h = self.params;
        if sd == 0. {
            return if pdf || x < mean { 0. } else { 1. };
        }
        if h.sigma_v == 0. {
            return if pdf {
                normal.pdf(x, t)
            } else {
                normal.cdf(x, t)
            };
        }
        // The large-frequency exponential decay is a poor proxy for the
        // Gaussian core at short expiries. Resolve both frequency scales.
        let asymptotic = (1. - h.rho * h.rho).sqrt() / h.sigma_v * (h.v0 + h.kappa * h.theta * t);
        let scale = sd.min(asymptotic / 6.);
        let centered = x - self.spot.ln() - (self.rate - self.div) * t;
        let integrand = |z: f64| {
            let y = -z.ln();
            let u = y / scale;
            let cf = h.char_func_unit_spot(Complex::from_real(u), 0., 0., t);
            let v = cf * Complex::new(0., -u * centered).exp();
            if pdf { v.re / z } else { -v.im / (z * y) }
        };
        let eps = 0.1 * self.integration_eps;
        let Ok(report) = gauss_kronrod_integrate_report_with_relative_tol(
            integrand,
            0.,
            1.,
            eps,
            eps,
            self.max_evals,
        ) else {
            return f64::NAN;
        };
        let value = report.value / std::f64::consts::PI;
        if pdf {
            (value / scale).max(0.)
        } else {
            (0.5 + value).clamp(0., 1.)
        }
    }
}

impl RiskNeutralDensity for HestonRnd {
    fn pdf(&self, x: f64, t: f64) -> f64 {
        self.inverse_fourier(x, t, true)
    }
    fn cdf(&self, x: f64, t: f64) -> f64 {
        self.inverse_fourier(x, t, false)
    }
    fn invcdf(&self, p: f64, t: f64) -> f64 {
        if !(p.is_finite() && t.is_finite() && p > 0.0 && p < 1.0 && t > 0.0) {
            return f64::NAN;
        }
        let normal = self.normal(t);
        let (mean, sd) = normal.params(t);
        if self.params.sigma_v == 0. || sd == 0. {
            return normal.invcdf(p, t);
        }
        let gap = |z: f64| self.cdf(mean + z * sd, t) - p;
        let mut width = inv_norm_cdf_f64(p).abs() + 1.;
        for _ in 0..16 {
            if gap(-width) <= 0. && gap(width) >= 0. {
                return brent_solve(gap, -width, width, 0.1 * self.integration_eps, 100)
                    .map(|z| mean + sd * z)
                    .unwrap_or(f64::NAN);
            }
            width *= 2.;
        }
        f64::NAN
    }
}

fn checked_local_vol(lv: f64) -> Result<f64, PdeError> {
    if !lv.is_finite() || lv < 0. || !(lv * lv).is_finite() {
        return Err(PdeError::InvalidParameters("invalid local volatility"));
    }
    Ok(lv)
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
    initial_vol: f64,
    // Density and cumulative mass in log-forward units. Projecting each
    // slice onto the public spot grid is only for reporting.
    forward: Vec<Vec<(f64, f64)>>,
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
        let n_times = nt.checked_add(4).ok_or(PdeError::InvalidGrid)?;
        checked_grid_size(n_times, nx, n_times)?;
        let lv0 = checked_local_vol(local_vol(0.0, spot))?;
        if lv0 <= 0.0 {
            return Err(PdeError::InvalidParameters(
                "non-positive initial local vol",
            ));
        }
        let x0 = spot.ln();
        // Probe representative vol scale across maturity to size the conservative domain cleanly.
        let mut max_lv = lv0;
        for q in [-2.0_f64, -1.0, 0.0, 1.0, 2.0] {
            let s_probe = (x0 + (rate - div) * max_time + q * lv0 * max_time.sqrt()).exp();
            let v_probe = checked_local_vol(local_vol(0.5 * max_time, s_probe))?;
            max_lv = max_lv.max(v_probe);
        }
        // Work in Y(t)=log S(t)+carry*(T-t) to remove deterministic
        // transport. The centered grid resolves the terminal diffusion
        // even when the carry is many standard deviations.
        let shift = |t: f64| (rate - div) * (t - max_time);
        let center = x0 - shift(0.);
        let width = 6.5 * max_lv * max_time.sqrt();
        let x_min = x0.min(center) - width - 0.5 * lv0 * lv0 * max_time;
        let x_max = x0.max(center) + width;
        let grid = SinhGrid1D::new(nx, x_min, x_max, center, 0.15 * lv0 * max_time.sqrt());
        let x_nodes = grid.nodes;
        if x_nodes
            .windows(2)
            .any(|p| !p[0].is_finite() || !p[1].is_finite() || p[0] >= p[1])
        {
            return Err(PdeError::InvalidGrid);
        }
        let cell_widths = dual_cell_widths(&x_nodes);

        // Split each mass across its two neighbours linearly in stock,
        // preserving both total probability and the first stock moment.
        let deposit = |out: &mut [f64], i: usize, x: f64, mass: f64| {
            let weight = ((x - x_nodes[i - 1]).exp_m1() / (x_nodes[i] - x_nodes[i - 1]).exp_m1())
                .clamp(0., 1.);
            out[i - 1] += mass * (1. - weight) / cell_widths[i - 1];
            out[i] += mass * weight / cell_widths[i];
        };
        let atom = |level: f64| {
            let mut out = vec![0.; nx];
            let i = x_nodes.partition_point(|&x| x < level).clamp(1, nx - 1);
            deposit(&mut out, i, level, 1.);
            out
        };
        let mut p = atom(center);

        let dt_base = max_time / nt as f64;
        if 0.25 * dt_base <= 0. {
            return Err(PdeError::InvalidGrid);
        }
        let mut times = Vec::with_capacity(n_times);
        times.push(0.0);
        // Keep four stored slices across the first time interval.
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

        let mut slices = Vec::with_capacity(times.len());
        slices.push(atom(x0));
        let mut forward = Vec::with_capacity(times.len());
        forward.push(density_slice(&x_nodes, &p));

        let stepper = TrBdf2Stepper::default();
        let mut op = TridiagOp1D::new(nx);
        let mut drift = vec![0.0; nx];
        let mut variance = vec![0.0; nx];
        let mut p_next = vec![0.0; nx];
        let mut c_scratch = vec![0.0; nx];

        let mut build = |t, op: &mut TridiagOp1D<f64>| {
            for i in 0..nx {
                let spot = (x_nodes[i] + shift(t)).exp();
                let lv = checked_local_vol(local_vol(t, spot))?;
                variance[i] = lv * lv;
                drift[i] = -0.5 * variance[i];
            }
            build_conservative_fp_1d(&x_nodes, &cell_widths, &drift, &variance, op);
            Ok(())
        };
        for m in 1..times.len() {
            let t_prev = times[m - 1];
            let t_curr = times[m];
            let dt = t_curr - t_prev;
            // Damp the initial Dirac with two short implicit steps. A
            // single implicit solve across the first slice leaves a
            // Laplace-shaped peak in place of the Gaussian short-time law.
            let steps = if m == 1 {
                16
            } else if m <= 4 {
                2
            } else {
                1
            };
            let h = dt / steps as f64;
            if h <= 0. {
                return Err(PdeError::InvalidGrid);
            }
            for k in 0..steps {
                let a = t_prev + h * k as f64;
                if m == 1 && k < 2 {
                    build(a + 0.5 * h, &mut op)?;
                    op.solve_implicit(&p, h, false, &mut p_next, &mut c_scratch);
                    std::mem::swap(&mut p, &mut p_next);
                } else {
                    stepper.step_1d_impl(&mut p, a, h, &mut op, |t, op| build(t, op))?;
                }
            }
            for val in &mut p {
                if !val.is_finite() {
                    return Err(PdeError::SolverFailed("non-finite density"));
                }
                *val = val.max(0.);
            }
            // Clipping the negative tail can add mass on coarse grids.
            let mass: f64 = p
                .iter()
                .zip(cell_widths.iter())
                .map(|(pi, dxi)| pi * dxi)
                .sum();
            if !mass.is_finite() || mass <= 0. {
                return Err(PdeError::SolverFailed("invalid probability mass"));
            }
            for val in &mut p {
                *val /= mass;
            }
            forward.push(density_slice(&x_nodes, &p));
            let offset = shift(t_curr);
            if offset == 0. {
                slices.push(p.clone());
            } else {
                let mut out = vec![0.; nx];
                let mut j = 1;
                for i in 0..nx {
                    let x = x_nodes[i] + offset;
                    while j + 1 < nx && x_nodes[j] < x {
                        j += 1;
                    }
                    deposit(&mut out, j, x, p[i] * cell_widths[i]);
                }
                slices.push(out);
            }
        }

        Ok(Self {
            spot,
            rate,
            div,
            times,
            x_nodes,
            cell_widths,
            slices,
            forward,
            initial_vol: lv0,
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

    fn valid_time(&self, t: f64) -> bool {
        t.is_finite() && t > 0. && t <= *self.times.last().unwrap() * (1. + 1e-12)
    }

    fn initial(&self) -> BsmRnd {
        BsmRnd {
            spot: self.spot,
            rate: self.rate,
            div: self.div,
            sigma: self.initial_vol,
        }
    }

    fn interpolated(&self, t: f64) -> (f64, impl Fn(usize) -> (f64, f64) + '_) {
        let end = *self.times.last().unwrap();
        let t = t.min(end);
        let b = self
            .times
            .partition_point(|&v| v < t)
            .clamp(1, self.times.len() - 1);
        let a = b - 1;
        let w = (t - self.times[a]) / (self.times[b] - self.times[a]);
        let node = move |i: usize| {
            let (p0, c0) = self.forward[a][i];
            let (p1, c1) = self.forward[b][i];
            ((1. - w) * p0 + w * p1, (1. - w) * c0 + w * c1)
        };
        ((self.rate - self.div) * (t - end), node)
    }

    fn at(&self, x: f64, t: f64) -> (f64, f64) {
        if !x.is_finite() || !self.valid_time(t) {
            return (f64::NAN, f64::NAN);
        }
        let first = self.times[1];
        if t < first {
            // Interpolate in standardized log returns, so the limiting
            // density is Gaussian and the first stored slice joins exactly.
            let bsm = self.initial();
            let w = t / first;
            let scale = w.sqrt();
            let (mean, _) = bsm.params(t);
            let (start, _) = bsm.params(first);
            let y = start + (x - mean) / scale;
            if !y.is_finite() {
                return (bsm.pdf(x, t), bsm.cdf(x, t));
            }
            let (p, c) = self.at(y, first);
            return (
                (1. - w) * bsm.pdf(x, t) + scale * p,
                (1. - w) * bsm.cdf(x, t) + w * c,
            );
        }
        let (offset, node) = self.interpolated(t);
        let y = x - offset;
        let grid = &self.x_nodes;
        if y <= grid[0] {
            return (0., 0.);
        }
        if y >= grid[grid.len() - 1] {
            return (0., 1.);
        }
        let i = grid.partition_point(|&z| z <= y) - 1;
        let (p, c) = node(i);
        let dx = y - grid[i];
        let w = dx / (grid[i + 1] - grid[i]);
        let pdf = (1. - w) * p + w * node(i + 1).0;
        (pdf, (c + dx * p.midpoint(pdf)).clamp(0., 1.))
    }
}

fn density_slice(nodes: &[f64], p: &[f64]) -> Vec<(f64, f64)> {
    let mut out = Vec::with_capacity(nodes.len());
    let mut cdf = 0.;
    out.push((p[0], 0.));
    for i in 1..nodes.len() {
        cdf += p[i - 1].midpoint(p[i]) * (nodes[i] - nodes[i - 1]);
        out.push((p[i], cdf));
    }
    for (p, c) in &mut out {
        *p /= cdf;
        *c /= cdf;
    }
    out
}

impl RiskNeutralDensity for LocalVolFokkerPlanck1dRnd {
    fn pdf(&self, x: f64, t: f64) -> f64 {
        self.at(x, t).0
    }
    fn cdf(&self, x: f64, t: f64) -> f64 {
        self.at(x, t).1
    }
    fn invcdf(&self, q: f64, t: f64) -> f64 {
        if !(q > 0. && q < 1. && self.valid_time(t)) {
            return f64::NAN;
        }
        let first = self.times[1];
        if t < first {
            let bsm = self.initial();
            if t / first == 0. {
                return bsm.invcdf(q, t);
            }
            let (mean, sd) = bsm.params(t);
            let (start, sd1) = bsm.params(first);
            let a = inv_norm_cdf_f64(q);
            let b = (self.invcdf(q, first) - start) / sd1;
            // The quantile of a mixture lies between the two quantiles.
            return brent_solve(
                |z| self.cdf(mean + sd * z, t) - q,
                a.min(b) - 1.,
                a.max(b) + 1.,
                1e-13,
                100,
            )
            .map(|z| mean + sd * z)
            .unwrap_or(f64::NAN);
        }
        let (offset, node) = self.interpolated(t);
        let mut lo = 0;
        let mut hi = self.x_nodes.len() - 1;
        while hi - lo > 1 {
            let m = lo + (hi - lo) / 2;
            if node(m).1 < q {
                lo = m;
            } else {
                hi = m;
            }
        }
        // Integrate the linear density and solve the resulting quadratic
        // in fractional cell units. Avoid squaring a very high density.
        let (p0, c0) = node(lo);
        let (p1, c1) = node(hi);
        let h = self.x_nodes[hi] - self.x_nodes[lo];
        let dc = (q - c0).max(0.);
        let (a, b) = (h * p0, h * p1);
        let denom = a + (a * a + 2. * (b - a) * dc).max(0.).sqrt();
        let w = if denom > 0. {
            2. * dc / denom
        } else {
            dc / (c1 - c0)
        };
        (self.x_nodes[lo] + h * w.clamp(0., 1.)) + offset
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
        let x = spot.max(0.).ln();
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
            drift_buf[i] = -0.5 * l2v;
            col_rhs[i] = rhs[i * nv + j];
        }
        build_conservative_fp_1d(x_nodes, dx, drift_buf, var_buf, op1d);
        op1d.solve_implicit(col_rhs, s, false, col_sol, c_scratch);
        for i in 0..nx {
            out[i * nv + j] = col_sol[i];
        }
    }
}

pub(crate) fn cir_backward(
    v: &[f64],
    kappa: f64,
    theta: f64,
    sigma: f64,
    discount: f64,
) -> TridiagOp1D<f64> {
    let mut op = TridiagOp1D::new(v.len());
    for j in 0..v.len() {
        let (lo, hi) = if v.len() == 1 {
            (0., 0.)
        } else {
            cir_rates(v, j, kappa, theta, sigma)
        };
        op.lower[j] = lo;
        op.diag[j] = -lo - hi - discount;
        op.upper[j] = hi;
    }
    op
}

// Weighted adjoint M^-1 A^T M. Every variance column has zero total
// flux and the first moment evolves with drift kappa*(theta-v).
fn cir_forward(v: &[f64], dv: &[f64], kappa: f64, theta: f64, sigma: f64) -> TridiagOp1D<f64> {
    let mut op = cir_backward(v, kappa, theta, sigma, 0.);
    for j in 1..v.len() {
        let ratio = dv[j] / dv[j - 1];
        let upper = op.upper[j - 1];
        op.upper[j - 1] = op.lower[j] * ratio;
        op.lower[j] = upper / ratio;
    }
    op
}

fn cir_mean(p: &HestonParams<f64>, t: f64) -> f64 {
    let z = -p.kappa * t;
    p.v0 * z.exp() - p.theta * z.exp_m1()
}

fn slv_leverage(local: f64, variance: f64) -> Result<f64, PdeError> {
    let l = checked_local_vol(local)? / variance.sqrt();
    if !l.is_finite() {
        return Err(PdeError::SolverFailed("non-finite SLV leverage"));
    }
    Ok(l)
}

#[allow(clippy::too_many_arguments)]
fn compute_leverage_from_joint_density<LV: Fn(f64, f64) -> f64>(
    p: &[f64],
    spot_grid: &[f64],
    dx: &[f64],
    v_grid: &[f64],
    dv: &[f64],
    t: f64,
    prob_eps: f64,
    local_vol: &LV,
    lev_out: &mut [f64],
    cond_var_out: &mut [f64],
    marg_out: &mut [f64],
) -> Result<(), PdeError> {
    let nx = spot_grid.len();
    let nv = v_grid.len();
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
        let cond_v = if p_int > 0. && vp_int > 0.0 {
            vp_int / p_int
        } else {
            1.
        };
        cond_var_out[i] = cond_v;
        lev_out[i] = slv_leverage(local_vol(t, spot_grid[i]), cond_v)?;
    }

    if lo_valid > hi_valid {
        lo_valid = nx / 2;
        hi_valid = nx / 2;
    }
    let l_lo = lev_out[lo_valid];
    let l_hi = lev_out[hi_valid];
    lev_out[..lo_valid].fill(l_lo);
    lev_out[hi_valid + 1..].fill(l_hi);
    Ok(())
}

fn normalize_joint_density(p: &mut [f64], mass: f64) -> Result<(), PdeError> {
    if !mass.is_finite() || mass <= 0. || !(1. / mass).is_finite() {
        return Err(PdeError::SolverFailed("invalid SLV probability mass"));
    }
    let inv_mass = 1. / mass;
    for val in p {
        *val *= inv_mass;
    }
    Ok(())
}

// The mixed derivative integrates to zero along either axis. Restore
// the two marginal masses after clipping negative mixed-term ripples
// by fitting to the local-volatility spot and forward CIR marginals.
fn balance_slv_density(
    p: &mut [f64],
    dx: &[f64],
    dv: &[f64],
    x_marginal: &[(f64, f64)],
    v_mass: &mut [f64],
    work: &mut [f64],
) -> Result<(), PdeError> {
    let nv = dv.len();
    v_mass.fill(0.);
    for (i, row) in p.chunks_exact_mut(nv).enumerate() {
        for j in 0..nv {
            let mass = row[j] * dv[j] * dx[i];
            if !mass.is_finite() {
                return Err(PdeError::SolverFailed("non-finite SLV density"));
            }
            v_mass[j] += mass;
            row[j] = mass.max(0.);
        }
    }
    for m in v_mass.iter_mut() {
        *m = m.max(0.);
    }
    normalize_joint_density(v_mass, v_mass.iter().sum())?;
    for pass in 0..16 {
        work.fill(0.);
        for (i, row) in p.chunks_exact_mut(nv).enumerate() {
            let target = x_marginal[i].0 * dx[i];
            let sum: f64 = row.iter().sum();
            for j in 0..nv {
                row[j] = if sum > 0. {
                    row[j] / sum * target
                } else {
                    v_mass[j] * target
                };
                work[j] += row[j];
            }
        }
        let defect: f64 = work
            .iter()
            .zip(v_mass.iter())
            .map(|(x, y)| (x - y).abs())
            .sum();
        if defect < 1e-12 || pass == 15 {
            break;
        }
        for row in p.chunks_exact_mut(nv) {
            for j in 0..nv {
                if work[j] > 0. {
                    row[j] = row[j] / work[j] * v_mass[j];
                }
            }
        }
    }
    // Altschuler–Weed–Rigollet, Algorithm 2: trim overfull columns
    // and couple the remaining row and column deficits by a product.
    let mut deficit = 0.;
    for j in 0..nv {
        let missing = (v_mass[j] - work[j]).max(0.);
        work[j] = if work[j] > v_mass[j] {
            v_mass[j] / work[j]
        } else {
            1.
        };
        v_mass[j] = missing;
        deficit += missing;
    }
    if deficit > 0. {
        for v in v_mass.iter_mut() {
            *v /= deficit;
        }
    }
    for (i, row) in p.chunks_exact_mut(nv).enumerate() {
        let mut removed = 0.;
        for j in 0..nv {
            removed += row[j] * (1. - work[j]);
            row[j] *= work[j];
        }
        for j in 0..nv {
            row[j] = (row[j] + removed * v_mass[j]) / dx[i] / dv[j];
            if !row[j].is_finite() {
                return Err(PdeError::SolverFailed("unresolved SLV density"));
            }
        }
    }
    Ok(())
}

/// Calibrate the Heston-SLV leverage surface $L(t, S) = \sigma_{\text{Dupire}}(t, S) / \sqrt{\mathbb{E}[v_t \mid S_t = S]}$
/// via 2D forward Fokker–Planck ADI evolution. Each step fits the joint
/// density to the local-volatility spot marginal and the CIR variance
/// marginal. Zero volatility of variance reduces to the 1D forward solve.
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
    let rann = cfg.rannacher_steps.max(1);
    let pc_iters = cfg.predictor_corrector_steps.max(1);
    let n_times = nt.checked_add(4).ok_or(PdeError::InvalidGrid)?;
    let n2 = checked_grid_size(n_times, nx, nv)?;
    checked_grid_size(n_times, nx, n_times)?;
    n2.checked_mul(n_times)
        .and_then(|n| n.checked_mul(pc_iters))
        .ok_or(PdeError::InvalidGrid)?;
    let mixed_sigma = cfg.mixing_factor * heston.sigma_v;
    if !(mixed_sigma * mixed_sigma).is_finite() {
        return Err(PdeError::InvalidParameters(
            "invalid mixed variance volatility",
        ));
    }
    let mut law = LocalVolFokkerPlanck1dRnd::new(spot, rate, div, expiry, &local_vol, nx, nt)?;
    let lv0 = law.initial_vol;
    let spot_grid: Vec<_> = law.x_nodes.iter().map(|x| x.exp()).collect();

    if spot_grid.iter().any(|x| !x.is_finite() || *x <= 0.) {
        return Err(PdeError::InvalidGrid);
    }
    if mixed_sigma == 0. {
        let l0 = slv_leverage(lv0, heston.v0)?;
        // The variance is deterministic. The joint law is exactly the
        // one-dimensional local-volatility law times a point mass.
        let mut leverage_slices = vec![vec![l0; nx]];
        for &t in &law.times[1..] {
            let v = cir_mean(heston, t);
            let row = spot_grid
                .iter()
                .map(|&s| slv_leverage(local_vol(t, s), v))
                .collect::<Result<_, _>>()?;
            leverage_slices.push(row);
        }
        let v = cir_mean(heston, expiry);
        let mid = nv / 2;
        let v_grid: Vec<_> = (0..nv).map(|j| v * (j as f64 / mid as f64)).collect();
        if !v_grid[nv - 1].is_finite() || v_grid.windows(2).any(|p| p[0] >= p[1]) {
            return Err(PdeError::InvalidGrid);
        }
        let dv = dual_cell_widths(&v_grid)[mid];
        let total_mass = law.slice_mass(law.times.len() - 1);
        let marginal = law.slices.pop().unwrap();
        let mut terminal_density = vec![0.; n2];
        for i in 0..nx {
            let density = marginal[i] / dv;
            if !density.is_finite() {
                return Err(PdeError::SolverFailed("unresolved SLV density"));
            }
            terminal_density[i * nv + mid] = density;
        }
        return Ok(HestonSlvFdmCalibration {
            spot,
            rate,
            div,
            expiry,
            heston: *heston,
            mixing_factor: cfg.mixing_factor,
            times: law.times,
            log_spot_grid: law.x_nodes,
            spot_grid,
            v_grid,
            leverage_slices,
            terminal_density,
            marginal_log_spot_density: marginal,
            conditional_variance_terminal: vec![v; nx],
            total_mass,
        });
    }
    // As in the 1D forward solver, the log-forward removes carry. Then
    // the spot flux is linear in L² v and its marginal uses the Dupire
    // variance exactly wherever leverage is not extrapolated.
    let shift = |t: f64| (rate - div) * (t - expiry);
    let forward_vol = |t, s| local_vol(t, s * shift(t).exp());
    let times = law.times;
    let log_spot_grid = law.x_nodes;
    let dx = law.cell_widths;
    // U(t)=V(t)/E[V(t)] has mean one. Its CIR generator has speed
    // kappa*theta/E[V(t)] and vol-of-vol sigma/sqrt(E[V(t)]).
    let mean_t = cir_mean(heston, expiry);
    let cir = SquareRootCirRnd::new(heston.v0, heston.kappa, heston.theta, mixed_sigma)?;
    let v_upper = (1.5 * cir.invcdf(1. - 1e-6, expiry) / mean_t).max(8.);
    let mut v_grid = SinhGrid1D::new(nv, 0., v_upper, 1., 0.65).nodes;
    // Near the origin the CIR density is proportional to v^(feller-1).
    // Represent the first half cell by its mean.
    let feller = 2. * heston.kappa * heston.theta / (mixed_sigma * mixed_sigma);
    v_grid[0] = (0.5 * v_grid[1] / (1. + 1. / feller)).min(0.5);
    let j0 = (1..nv - 1)
        .min_by(|&i, &j| (v_grid[i] - 1.).abs().total_cmp(&(v_grid[j] - 1.).abs()))
        .unwrap();
    v_grid[j0] = 1.;
    let dv = dual_cell_widths(&v_grid);
    if dx.iter().chain(&dv).any(|x| !x.is_finite() || *x <= 0.)
        || v_grid.windows(2).any(|w| w[0] >= w[1])
    {
        return Err(PdeError::InvalidGrid);
    }
    // Project the starting point mass in spot, retaining the exact
    // initial variance node. No Gaussian regularisation is needed.
    let mut p = vec![0.; n2];
    for i in 0..nx {
        p[i * nv + j0] = law.forward[0][i].0 / dv[j0];
    }
    let mut leverage_slices = Vec::with_capacity(times.len());
    leverage_slices.push(vec![lv0; nx]);
    let mut lev_curr = vec![lv0; nx];
    let mut lev_mid = vec![lv0; nx];
    let mut cond_var = vec![1.; nx];
    let mut marg_x = vec![0.; nx];

    let mut adi = AdiWorkspace2D::new(n2);
    let mut pn = vec![0.0; n2];

    let n_max = nx.max(nv);
    let mut op1d_x = TridiagOp1D::new(nx);
    let mut drift_buf = vec![0.0; n_max];
    let mut var_buf = vec![0.0; n_max];
    let mut col_in = vec![0.0; nx];
    let mut col_out = vec![0.0; nx];
    let mut c_scratch = vec![0.0; n_max];

    let hv_theta = match cfg.scheme {
        AdiScheme::Douglas | AdiScheme::CraigSneyd => 0.5,
        AdiScheme::ModifiedCraigSneyd => 1. / 3.,
        AdiScheme::HundsdorferVerwer => crate::hundsdorfer_verwer_theta(),
    };

    for m in 1..times.len() {
        let t_prev = times[m - 1];
        let t_curr = times[m];
        let h = t_curr - t_prev;
        let lev_prev = &leverage_slices[m - 1];
        let mean = cir_mean(heston, t_prev.midpoint(t_curr));
        let mixed_sigma = mixed_sigma / mean.sqrt();
        let mut op1d_v = cir_forward(
            &v_grid,
            &dv,
            heston.kappa * heston.theta / mean,
            1.,
            mixed_sigma,
        );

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
                &dv,
                t_probe,
                cfg.leverage_prob_eps,
                &forward_vol,
                &mut lev_curr,
                &mut cond_var,
                &mut marg_x,
            )?;
            for i in 0..nx {
                lev_mid[i] = 0.5 * (lev_prev[i] + lev_curr[i]);
            }

            let use_rannacher = m <= rann;
            let lev_stage0: &[f64] = if use_rannacher || matches!(cfg.scheme, AdiScheme::Douglas) {
                &lev_mid
            } else {
                lev_prev
            };

            let mut ctx = (
                &mut op1d_x,
                &mut op1d_v,
                &mut drift_buf,
                &mut var_buf,
                &mut col_in,
                &mut col_out,
                &mut c_scratch,
            );
            adi.step_into(
                &p,
                &mut pn,
                AdiStep2D {
                    h,
                    scheme: cfg.scheme,
                    is_damp: use_rannacher,
                    hv_theta,
                },
                &mut ctx,
                |c, is_corr, state, a0, a1, a2| {
                    let lev = if is_corr { &lev_curr } else { lev_stage0 };
                    apply_fp_slv_general(
                        state,
                        &log_spot_grid,
                        &dx,
                        &dv,
                        &v_grid,
                        (mixed_sigma, heston.rho),
                        lev,
                        (a0, a1, a2),
                        (c.0, c.1),
                        (c.2, c.3, c.4, c.5),
                    );
                },
                |c, rhs, out, s| {
                    fp_slv_sweep_x(
                        rhs,
                        out,
                        &log_spot_grid,
                        &dx,
                        &v_grid,
                        &lev_curr,
                        s,
                        c.0,
                        &mut c.2[..nx],
                        &mut c.3[..nx],
                        c.4,
                        c.5,
                        &mut c.6[..nx],
                    );
                },
                |c, rhs, out, s| {
                    for (src, dst) in rhs.chunks_exact(nv).zip(out.chunks_exact_mut(nv)) {
                        c.1.solve_implicit(src, s, false, dst, &mut c.6[..nv]);
                    }
                },
            );
        }

        balance_slv_density(
            &mut pn,
            &dx,
            &dv,
            &law.forward[m],
            &mut var_buf[..nv],
            &mut drift_buf[..nv],
        )?;
        compute_leverage_from_joint_density(
            &pn,
            &spot_grid,
            &dx,
            &v_grid,
            &dv,
            t_curr,
            cfg.leverage_prob_eps,
            &forward_vol,
            &mut lev_curr,
            &mut cond_var,
            &mut marg_x,
        )?;
        p.copy_from_slice(&pn);
        leverage_slices.push(lev_curr.clone());
    }

    // Convert back to physical variance and spot, preserving each cell mass.
    for v in &mut v_grid {
        *v *= mean_t;
    }
    for v in &mut cond_var {
        *v *= mean_t;
    }
    for value in &mut p {
        *value /= mean_t;
    }
    for (row, &t) in leverage_slices.iter_mut().zip(&times) {
        let vol = cir_mean(heston, t).sqrt();
        for l in row.iter_mut() {
            *l /= vol;
        }
        let offset = shift(t);
        if offset != 0. && t > 0. {
            for (p, &x) in lev_curr.iter_mut().zip(&log_spot_grid) {
                *p = crate::fd_barriers::linear_interp_clamped(&log_spot_grid, row, x - offset);
            }
            std::mem::swap(row, &mut lev_curr);
        }
    }
    if !v_grid[nv - 1].is_finite() || v_grid.windows(2).any(|x| x[0] >= x[1]) {
        return Err(PdeError::InvalidGrid);
    }
    if p.iter()
        .chain(&cond_var)
        .chain(leverage_slices.iter().flatten())
        .any(|x| !x.is_finite())
    {
        return Err(PdeError::SolverFailed("non-finite calibrated SLV surface"));
    }
    let terminal_density = p;
    let total_mass = marg_x.iter().zip(&dx).map(|(p, dx)| p * dx).sum();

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
    dv: &[f64],
    v_nodes: &[f64],
    params: (f64, f64),
    lev_x: &[f64],
    outs: (&mut [f64], &mut [f64], &mut [f64]),
    ops: (&mut TridiagOp1D<f64>, &mut TridiagOp1D<f64>),
    bufs: (&mut [f64], &mut [f64], &mut [f64], &mut [f64]),
) {
    let (mixed_sigma, rho) = params;
    let (a0, a1, a2) = outs;
    let (op_x, op_v) = ops;
    let (drift_buf, var_buf, col_in, col_out) = bufs;
    let nx = x_nodes.len();
    let nv = v_nodes.len();
    a0.fill(0.0);
    a1.fill(0.0);
    a2.fill(0.0);

    for j in 0..nv {
        let vj = v_nodes[j];
        for i in 0..nx {
            let l2v = lev_x[i] * lev_x[i] * vj;
            var_buf[i] = l2v;
            drift_buf[i] = -0.5 * l2v;
            col_in[i] = p[i * nv + j];
        }
        build_conservative_fp_1d(x_nodes, dx, &drift_buf[..nx], &var_buf[..nx], op_x);
        op_x.apply_into(col_in, col_out);
        for i in 0..nx {
            a1[i * nv + j] = col_out[i];
        }
    }

    for i in 0..nx {
        op_v.apply_into(&p[i * nv..(i + 1) * nv], &mut a2[i * nv..(i + 1) * nv]);
    }

    // Corner flux in (log S, v) has covariance rho * sigma * L * v.
    let corr_scale = 0.25 * rho * mixed_sigma;
    if corr_scale.abs() > 0.0 {
        for i in 0..nx - 1 {
            for j in 0..nv - 1 {
                let q00 = v_nodes[j] * lev_x[i] * p[i * nv + j];
                let q10 = v_nodes[j] * lev_x[i + 1] * p[(i + 1) * nv + j];
                let q01 = v_nodes[j + 1] * lev_x[i] * p[i * nv + j + 1];
                let q11 = v_nodes[j + 1] * lev_x[i + 1] * p[(i + 1) * nv + j + 1];
                let phi = corr_scale * (q00 + q10 + q01 + q11);
                a0[i * nv + j] += phi / (dx[i] * dv[j]);
                a0[(i + 1) * nv + j] -= phi / (dx[i + 1] * dv[j]);
                a0[i * nv + j + 1] -= phi / (dx[i] * dv[j + 1]);
                a0[(i + 1) * nv + j + 1] += phi / (dx[i + 1] * dv[j + 1]);
            }
        }
    }
}

fn check_slv_pricing(
    cal: &HestonSlvFdmCalibration,
    strike: f64,
    expiry: f64,
    nx: usize,
    nv: usize,
    nt: usize,
) -> Result<(), PdeError> {
    if ![
        strike,
        expiry,
        cal.spot,
        cal.rate,
        cal.div,
        cal.expiry,
        cal.mixing_factor,
    ]
    .iter()
    .all(|v| v.is_finite())
        || strike <= 0.
        || expiry < 0.
        || cal.spot <= 0.
        || cal.expiry <= 0.
        || expiry > cal.expiry * (1. + 1e-8)
        || !cal.heston.is_valid()
        || cal.mixing_factor <= 0.
        || !(cal.mixing_factor * cal.heston.sigma_v).is_finite()
    {
        return Err(PdeError::InvalidParameters("invalid SLV pricing inputs"));
    }
    // A caller can edit every field of a calibration after construction.
    let axis = |x: &[f64]| {
        x.len() > 1 && x.iter().all(|v| v.is_finite()) && x.windows(2).all(|w| w[0] < w[1])
    };
    if nx < 11
        || nv < 7
        || nt < 2
        || !axis(&cal.log_spot_grid)
        || !axis(&cal.v_grid)
        || !axis(&cal.times)
        || cal.v_grid[0] < 0.
        || cal.times[0] != 0.
        || cal.times.last() != Some(&cal.expiry)
        || cal.leverage_slices.len() != cal.times.len()
        || cal.leverage_slices.iter().any(|row| {
            row.len() != cal.log_spot_grid.len() || row.iter().any(|l| !l.is_finite() || *l < 0.)
        })
    {
        return Err(PdeError::InvalidGrid);
    }
    checked_grid_size(nt, nx, nv)?;
    Ok(())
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
    check_slv_pricing(cal, strike, expiry, nx, nv, nt)?;
    // If discounted intrinsic is a submartingale, holding to expiry is optimal.
    let can_exercise = if is_call {
        cal.div > 0. || cal.rate < 0.
    } else {
        cal.div < 0. || cal.rate > 0.
    };
    price_heston_slv_fdm_internal(
        cal,
        strike,
        expiry,
        is_call,
        american && can_exercise,
        None,
        None,
        0.0,
        None,
        nx,
        nv,
        nt,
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
    use ql_instruments::BarrierType::*;
    check_slv_pricing(cal, option.strike, expiry, nx, nv, nt)?;
    if !option.barrier.is_finite() || option.barrier <= 0. || !option.rebate.is_finite() {
        return Err(PdeError::InvalidParameters(
            "invalid SLV barrier option inputs",
        ));
    }
    let is_call = option.option_type.is_call();
    let barrier = option.barrier;
    let (hit, lower, upper) = match option.barrier_type {
        DownAndOut | DownAndIn => (cal.spot <= barrier, Some(barrier), None),
        UpAndOut | UpAndIn => (cal.spot >= barrier, None, Some(barrier)),
    };
    let knock_in = matches!(option.barrier_type, DownAndIn | UpAndIn);
    let price = |lo, hi, rebate, terminal| {
        price_heston_slv_fdm_internal(
            cal,
            option.strike,
            expiry,
            is_call,
            false,
            lo,
            hi,
            rebate,
            terminal,
            nx,
            nv,
            nt,
        )
    };
    if hit {
        return if knock_in {
            price(None, None, 0., None)
        } else {
            Ok(option.rebate)
        };
    }
    let vanilla = price(None, None, 0., None)?;
    let ko_zero = price(lower, upper, 0., None)?.max(0.).min(vanilla);
    let leg = if knock_in { vanilla - ko_zero } else { ko_zero };
    let cash = if option.rebate == 0. {
        0.
    } else if knock_in {
        price(lower, upper, 0., Some(option.rebate))?
    } else {
        price(lower, upper, option.rebate, Some(0.))?
    };
    let result = leg + cash;
    if !result.is_finite() {
        return Err(PdeError::SolverFailed("non-finite SLV barrier price"));
    }
    Ok(result)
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
    nx: usize,
    nv: usize,
    nt: usize,
) -> Result<f64, PdeError> {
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

    let p = &cal.heston;
    let mixed_sigma = cal.mixing_factor * p.sigma_v;
    let rate = cal.rate;
    // The log-forward coordinate removes carry when there is no exercise
    // obstacle or physical barrier to move with the spot.
    let forward = !american && lower_barrier.is_none() && upper_barrier.is_none();
    let div = if forward { rate } else { cal.div };
    let carry = div - cal.div;
    let x0 = cal.spot.ln() + carry * expiry;
    let focus_x = strike.ln();
    let sd = cal.leverage(0., cal.spot) * p.v0.sqrt() * expiry.sqrt();
    let span_x = (*cal.log_spot_grid.last().unwrap() - cal.log_spot_grid[0]) * 0.5;
    let x_min = lower_barrier.map_or(x0.min(focus_x) - span_x, f64::ln);
    let x_max = upper_barrier.map_or(x0.max(focus_x) + span_x, f64::ln);
    if !x_min.is_finite() || !x_max.is_finite() || x_min >= x_max {
        return Err(PdeError::InvalidGrid);
    }
    let xg = SinhGrid1D::new(
        nx,
        x_min,
        x_max,
        focus_x.clamp(x_min, x_max),
        if sd > 0. { 0.5 * sd } else { 0.1 * span_x },
    );
    let deterministic = mixed_sigma == 0.;
    let mean_t = cir_mean(p, cal.expiry);
    if !deterministic && (!mean_t.is_finite() || mean_t <= 0.) {
        return Err(PdeError::InvalidParameters("invalid SLV variance mean"));
    }
    let vg = if deterministic {
        SinhGrid1D::from_nodes(vec![1.])
    } else {
        let last = cal.v_grid.len() - 1;
        let nodes = (0..nv)
            .map(|j| {
                let y = (j as f64) * (last as f64) / ((nv - 1) as f64);
                let k = (y as usize).min(last - 1);
                let w = y - k as f64;
                ((1. - w) * cal.v_grid[k] + w * cal.v_grid[k + 1]) / mean_t
            })
            .collect();
        SinhGrid1D::from_nodes(nodes)
    };
    let nv = vg.nodes.len();
    let spot_nodes: Vec<f64> = xg.nodes.iter().map(|&x| x.exp()).collect();

    if spot_nodes.iter().any(|x| !x.is_finite() || *x <= 0.)
        || spot_nodes.windows(2).any(|x| x[0] >= x[1])
        || vg.nodes.windows(2).any(|v| v[0] >= v[1])
    {
        return Err(PdeError::InvalidGrid);
    }

    // Symmetric S-space cell-averaged terminal payoff around strike (zero exp(x) Jensen bias).
    let (mut pay_1d, intrinsic) =
        crate::fd_models_ext::build_spot_cell_averaged_payoff(&spot_nodes, strike, is_call);
    if let Some(tr) = terminal_rebate {
        pay_1d.fill(tr);
    }
    if lower_barrier.is_some() {
        pay_1d[0] = rebate;
    }
    if upper_barrier.is_some() {
        pay_1d[nx - 1] = rebate;
    }
    let mut u = vec![0.0; nx * nv];
    for (i, &pay) in pay_1d.iter().enumerate() {
        u[i * nv..(i + 1) * nv].fill(pay);
    }

    // Backward rollback from t = expiry down to t = 0 with Hundsdorfer-Verwer ADI + Rannacher startup.
    let dt_base = expiry / nt as f64;

    let n2 = nx * nv;
    let mut adi = AdiWorkspace2D::new(n2);
    let mut lev_phys = vec![1.0; nx];
    let mut lev_next = vec![1.0; nx];
    let mut op_x = TridiagOp1D::new(nx);
    let mut col_rhs = vec![0.0; nx];
    let mut col_sol = vec![0.0; nx];
    let mut c_scratch = vec![0.0; nx.max(nv)];

    let hv_theta = crate::hundsdorfer_verwer_theta();
    let mut t_phys = expiry;

    for step in 0..=nt {
        let is_rannacher = step < 2;
        let h = if is_rannacher { 0.5 * dt_base } else { dt_base };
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
        } else {
            let eur = (strike * df_r - spot_nodes[0] * df_q).max(0.0);
            if american { eur.max(intrinsic[0]) } else { eur }
        };
        let bc_high = if upper_barrier.is_some() {
            rebate
        } else if let Some(tr) = terminal_rebate {
            tr * df_r
        } else if is_call {
            let eur = (spot_nodes[nx - 1] * df_q - strike * df_r).max(0.0);
            if american {
                eur.max(intrinsic[nx - 1])
            } else {
                eur
            }
        } else {
            0.0
        };

        let mean = cir_mean(p, t_phys.midpoint(t_next));
        let mixed_sigma = if deterministic {
            0.
        } else {
            mixed_sigma / mean.sqrt()
        };
        let op_v = cir_backward(
            &vg.nodes,
            p.kappa * p.theta / mean,
            1.,
            mixed_sigma,
            0.5 * rate,
        );
        let fill = |t: f64, lev: &mut [f64]| {
            let scale = cir_mean(p, t).sqrt();
            let shift = (carry * (t - expiry)).exp();
            for i in 0..nx {
                lev[i] = cal.leverage(t, spot_nodes[i] * shift) * scale;
            }
        };
        fill(t_phys, &mut lev_phys);
        fill(t_next, &mut lev_next);
        let mut ctx = (&mut op_x, &op_v, &mut col_rhs, &mut col_sol, &mut c_scratch);
        adi.step_in_place(
            &mut u,
            AdiStep2D {
                h,
                scheme: AdiScheme::HundsdorferVerwer,
                is_damp: is_rannacher,
                hv_theta,
            },
            &mut ctx,
            |_, is_corr, state, a0, a1, a2| {
                let lev = if is_corr { &lev_next } else { &lev_phys };
                slv_bwd_apply(
                    state,
                    &xg,
                    &vg,
                    rate,
                    div,
                    &op_v,
                    mixed_sigma,
                    p.rho,
                    lev,
                    a0,
                    a1,
                    a2,
                );
            },
            |c, rhs, out, s| {
                slv_bwd_sweep_x(
                    rhs,
                    out,
                    &xg,
                    &vg,
                    rate,
                    div,
                    &lev_next,
                    s,
                    (bc_low, bc_high),
                    c.0,
                    c.2,
                    c.3,
                    &mut c.4[..nx],
                );
            },
            |c, rhs, out, s| {
                out[..nv].fill(bc_low);
                out[(nx - 1) * nv..].fill(bc_high);
                for i in 1..nx - 1 {
                    let row = i * nv..(i + 1) * nv;
                    c.1.solve_implicit(&rhs[row.clone()], s, false, &mut out[row], &mut c.4[..nv]);
                }
            },
        );

        if !u.iter().all(|v| v.is_finite()) {
            return Err(PdeError::SolverFailed("non-finite SLV pricing state"));
        }
        if american {
            let i_start = if lower_barrier.is_some() { 1 } else { 0 };
            let i_end = if upper_barrier.is_some() { nx - 1 } else { nx };
            for i in i_start..i_end {
                let ex = intrinsic[i];
                for j in 0..nv {
                    u[i * nv + j] = u[i * nv + j].max(ex);
                }
            }
        }
        t_phys = t_next;
    }

    // Interpolate in relative stock to reproduce cash and forward exactly.
    let relative_stock: Vec<_> = xg.nodes.iter().map(|x| (x - x0).exp()).collect();
    let mut price = interp_quadratic_2d(&relative_stock, &vg.nodes, &u, 1., 1.);
    if !price.is_finite() {
        return Err(PdeError::SolverFailed("non-finite SLV price"));
    }
    if american && lower_barrier.is_none() && upper_barrier.is_none() {
        let spot_intrinsic = if is_call {
            (cal.spot - strike).max(0.0)
        } else {
            (strike - cal.spot).max(0.0)
        };
        price = price.max(spot_intrinsic);
    }
    Ok(price)
}

// Interior row of the weighted transpose of build_conservative_fp_1d.
pub(crate) fn slv_stock_rates(x: &[f64], i: usize, carry: f64, variance: f64) -> (f64, f64) {
    let hm = x[i] - x[i - 1];
    let hp = x[i + 1] - x[i];
    let drift = 2. * carry - variance;
    (
        v_bernoulli_peclet(variance, hm * drift) / (hm * (hm + hp)),
        v_bernoulli_peclet(variance, -hp * drift) / (hp * (hm + hp)),
    )
}

#[allow(clippy::too_many_arguments)]
fn slv_bwd_apply(
    u: &[f64],
    xg: &SinhGrid1D,
    vg: &SinhGrid1D,
    rate: f64,
    div: f64,
    op_v: &TridiagOp1D<f64>,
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
    let rho_sv = rho * mixed_sigma;

    for i in 1..nx - 1 {
        let row = i * nv..(i + 1) * nv;
        op_v.apply_into(&u[row.clone()], &mut a2[row]);
        let l_i = lev_x[i];
        let l2 = l_i * l_i;
        let dx = xg.nodes[i + 1] - xg.nodes[i - 1];
        for j in 0..nv {
            let id = i * nv + j;
            let v = vg.nodes[j];
            let (lo, hi) = slv_stock_rates(&xg.nodes, i, rate - div, l2 * v);
            a1[id] = lo * (u[id - nv] - u[id]) + hi * (u[id + nv] - u[id]) - half_r * u[id];
            if nv > 1 {
                // Adjoint of the four corner fluxes, with half cells at
                // the lower and upper variance boundaries.
                let jm = j.saturating_sub(1);
                let jp = (j + 1).min(nv - 1);
                let dv = vg.nodes[jp] - vg.nodes[jm];
                let gradient = |k: usize| u[(i + 1) * nv + k] - u[(i - 1) * nv + k];
                a0[id] = rho_sv * l_i * v * (gradient(jp) - gradient(jm)) / (dx * dv);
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
            let (lo, hi) = slv_stock_rates(&xg.nodes, i, rate - div, lev_x[i] * lev_x[i] * v);
            op_x.lower[i] = lo;
            op_x.diag[i] = -lo - hi - half_r;
            op_x.upper[i] = hi;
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
