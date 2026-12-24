//! HV splitting for a linear generator frozen over one rollback interval.
use super::{
    Rates,
    operator::{LineScratch, Operator},
};
use crate::PdeError;
use ql_ad::Real;

pub(super) const HV_THETA: f64 = 0.788_675_134_594_812_9; // 0.5 + sqrt(3) / 6

fn sweep<T: Real>(
    op: &Operator<'_, T>,
    dt_theta: T,
    rates: Rates<T>,
    rhs: &mut [T],
    scratch: &mut LineScratch<T>,
) -> Result<(), PdeError> {
    for axis in 0..3 {
        op.solve_dir(axis, dt_theta, rates, rhs, scratch)?;
    }
    Ok(())
}

pub(super) struct Workspace<T: Real> {
    p: Vec<T>,
    d: Vec<T>,
    correction: Vec<T>,
    scratch: LineScratch<T>,
}

impl<T: Real> Workspace<T> {
    pub(super) fn new(n: usize, max_axis: usize) -> Self {
        Self {
            p: vec![T::zero(); n],
            d: vec![T::zero(); n],
            correction: vec![T::zero(); n],
            scratch: LineScratch::new(max_axis),
        }
    }

    /// One physical time step; Douglas (`theta = 1`) for damping or HV with `hv_theta` otherwise.
    /// When `lambda` is supplied, adds the frozen Ikonen–Toivanen Lagrange
    /// multiplier source term to the PDE generator over the interval.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn step(
        &mut self,
        op: &Operator<'_, T>,
        u: &mut [T],
        dt: T,
        hv_theta: f64,
        rates: Rates<T>,
        damped: bool,
        lambda: Option<&[T]>,
    ) -> Result<(), PdeError> {
        let Self {
            p,
            d,
            correction,
            scratch,
        } = self;
        let n = op.len();
        if n != u.len()
            || n != p.len()
            || lambda.is_some_and(|l| l.len() != n)
            || !(dt.val() > 0.0 && dt.all_lanes_finite())
            || !(hv_theta.is_finite() && hv_theta > 0.0 && hv_theta <= 1.0)
        {
            return Err(PdeError::InvalidGrid);
        }
        op.apply(u, rates, p);
        if let Some(lam) = lambda {
            for (x, &l) in p.iter_mut().zip(lam) {
                *x = (*x + l) * dt;
            }
        } else {
            for x in p.iter_mut() {
                *x *= dt;
            }
        }
        if damped {
            sweep(op, dt, rates, p, scratch)?;
            for (x, &dx) in u.iter_mut().zip(p.iter()) {
                *x += dx;
            }
        } else {
            let dt_theta = dt * hv_theta;
            d.copy_from_slice(p);
            sweep(op, dt_theta, rates, d, scratch)?;
            // With d = Y3 - u and p = dt*A*u, the correction relative
            // to Y3 is S[p + (dt/2)*A*d - d] (HV, eq. 3.4).
            op.apply(d, rates, correction);
            let half_dt = dt * 0.5;
            for j in 0..n {
                correction[j] = half_dt.mul_add(correction[j], p[j] - d[j]);
            }
            sweep(op, dt_theta, rates, correction, scratch)?;
            for j in 0..n {
                u[j] += d[j] + correction[j];
            }
        }
        if !u.iter().all(|v| v.all_lanes_finite()) {
            return Err(PdeError::SolverFailed("non-finite ADI solution"));
        }
        Ok(())
    }
}
