//! HV splitting for a linear generator frozen over one rollback interval.
use super::{Rates, operator::Operator};
use crate::PdeError;

fn sweep(
    op: &Operator<'_>,
    dt_theta: f64,
    rates: Rates,
    rhs: &mut [f64],
    scratch: &mut [f64],
) -> Result<(), PdeError> {
    for axis in 0..3 {
        op.solve_dir(axis, dt_theta, rates, rhs, scratch)?;
    }
    Ok(())
}

pub(super) struct Workspace {
    p: Vec<f64>,
    d: Vec<f64>,
    correction: Vec<f64>,
    scratch: Vec<f64>,
}

impl Workspace {
    pub(super) fn new(n: usize) -> Self {
        Self {
            p: vec![0.; n],
            d: vec![0.; n],
            correction: vec![0.; n],
            scratch: vec![0.; n],
        }
    }

    /// One physical time step; Douglas (theta=1) for damping or HV otherwise.
    /// When `lambda` is supplied, adds the frozen Ikonen–Toivanen Lagrange
    /// multiplier source term to the PDE generator over the interval.
    pub(super) fn step(
        &mut self,
        op: &Operator<'_>,
        u: &mut [f64],
        dt: f64,
        rates: Rates,
        damped: bool,
        lambda: Option<&[f64]>,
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
            || !(dt > 0. && dt.is_finite())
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
            let theta = 0.5 + 3.0_f64.sqrt() / 6.;
            d.copy_from_slice(p);
            sweep(op, dt * theta, rates, d, scratch)?;
            // With d = Y3 - u and p = dt*A*u, the correction relative
            // to Y3 is S[p + (dt/2)*A*d - d] (HV, eq. 3.4).
            op.apply(d, rates, correction);
            for j in 0..n {
                correction[j] = (0.5 * dt).mul_add(correction[j], p[j] - d[j]);
            }
            sweep(op, dt * theta, rates, correction, scratch)?;
            for j in 0..n {
                u[j] += d[j] + correction[j];
            }
        }
        if !u.iter().all(|v| v.is_finite()) {
            return Err(PdeError::SolverFailed("non-finite ADI solution"));
        }
        Ok(())
    }
}
