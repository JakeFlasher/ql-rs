//! Shared jump fixed-point iteration for vanilla, barrier and reset slices.

use super::{
    BackwardStep, JumpOperator1D, SvjAdiConfig, SvjAdiStepper2D, SvjPideError, SvjPideParams,
    WingAsymptotic, XBoundaryMode,
};
use crate::AdiScheme;
use ql_ad::Real;

#[derive(Clone, Copy)]
pub(super) enum Boundary<T: Real> {
    Fixed {
        low: T,
        high: T,
        start: WingAsymptotic<T>,
        end: WingAsymptotic<T>,
    },
    Reset {
        right: f64,
        start_slope: T,
        end_slope: T,
    },
}

impl<T: Real> Boundary<T> {
    fn wing(self, values: &[T], nv: usize, j: usize, start_time: bool) -> WingAsymptotic<T> {
        match self {
            Self::Fixed { start, end, .. } => {
                if start_time {
                    start
                } else {
                    end
                }
            }
            Self::Reset {
                right,
                start_slope,
                end_slope,
            } => {
                let b = if start_time { start_slope } else { end_slope };
                WingAsymptotic {
                    a_left: values[j],
                    b_left: T::zero(),
                    a_right: values[values.len() - nv + j] - b * right,
                    b_right: b,
                }
            }
        }
    }
}

pub(super) struct Rollback<'a, T: Real> {
    params: &'a SvjPideParams<T>,
    config: &'a SvjAdiConfig,
    jump: Option<(T, JumpOperator1D<T>)>,
    scale: f64,
    old: Vec<T>,
    trial: Vec<T>,
    source: Vec<T>,
    start_jump: Vec<T>,
    prev_lambda: Vec<T>,
    pub iterations: usize,
    pub max_iterations: usize,
    pub splitting_defect: f64,
}

impl<'a, T: Real> Rollback<'a, T> {
    pub fn new(
        params: &'a SvjPideParams<T>,
        config: &'a SvjAdiConfig,
        n: usize,
        scale: f64,
    ) -> Self {
        Self {
            params,
            config,
            jump: None,
            scale,
            old: vec![T::zero(); n],
            trial: vec![T::zero(); n],
            source: vec![T::zero(); n],
            start_jump: vec![T::zero(); n],
            prev_lambda: Vec::new(),
            iterations: 0,
            max_iterations: 0,
            splitting_defect: 0.,
        }
    }

    /// Factor once for all slices. A vanilla American has one slice and
    /// freezes the previous LCP multiplier across jump iterations.
    pub fn advance(
        &mut self,
        stepper: &mut SvjAdiStepper2D<T>,
        step: &BackwardStep<T>,
        expiry: T,
        boundary: Boundary<T>,
        slices: &mut [Vec<T>],
        mut obstacle: Option<(&[T], &mut [T])>,
    ) -> Result<(), SvjPideError> {
        let params = self.params;
        let config = self.config;
        let (th, scheme) = if step.is_rannacher {
            (T::one(), AdiScheme::Douglas)
        } else {
            (T::from_f64(config.theta), config.scheme)
        };
        let h = step.h;
        let lambda = params
            .intensity
            .step_average(expiry - step.tau_end, expiry - step.tau_start);
        let active = lambda.has_nonzero_derivative_lanes();
        let jumps = lambda.val() > 0. || active;
        if jumps && self.jump.is_none() {
            self.jump = Some((
                params.jump_law.jump_compensator(),
                JumpOperator1D::build(&stepper.gx.nodes, &params.jump_law, config.merton_quad)?,
            ));
        }
        let jump = self.jump.as_ref().filter(|_| jumps);
        let kappa = jump.map_or(T::zero(), |(k, _)| *k);
        let bc = match boundary {
            Boundary::Fixed { low, high, .. } => XBoundaryMode::Dirichlet { low, high },
            Boundary::Reset { .. } => XBoundaryMode::AsymptoticReset,
        };
        stepper.prepare_step(
            params,
            kappa,
            lambda,
            h,
            th,
            matches!(boundary, Boundary::Reset { .. }),
            params.intensity.is_time_dependent() || active || h.has_nonzero_derivative_lanes(),
        )?;
        let drift = if let Boundary::Reset {
            right,
            start_slope,
            end_slope,
        } = boundary
        {
            let b = if step.is_rannacher {
                end_slope
            } else {
                (start_slope + end_slope) * 0.5
            };
            (params.r - params.q) * b * right
        } else {
            T::zero()
        };
        let n = self.old.len();
        let nv = stepper.gv.nodes.len();
        // The first pass builds a trial. Each later difference carries
        // one more factor of intensity, which differentiation can remove.
        // Require one settled difference per live derivative order.
        let order = if active {
            T::derivative_order().max(1)
        } else {
            1
        };
        for u in slices {
            let mut settled = 0;
            self.old.copy_from_slice(u);
            if let Some((_, multipliers)) = &obstacle {
                self.prev_lambda.resize(n, T::zero());
                self.prev_lambda.copy_from_slice(multipliers);
            }
            stepper.compute_base_operators(&self.old, params, bc);
            if let Some((_, op)) = jump
                && !step.is_rannacher
            {
                op.apply_2d(
                    u,
                    nv,
                    |j| boundary.wing(u, nv, j, true),
                    lambda,
                    &mut self.start_jump,
                );
            }
            for pass in 1..=config.max_fixed_point_iters {
                if let Some((_, op)) = jump {
                    op.apply_2d(
                        u,
                        nv,
                        |j| boundary.wing(u, nv, j, false),
                        lambda,
                        &mut self.source,
                    );
                    if !step.is_rannacher {
                        for (v, &start) in self.source.iter_mut().zip(&self.start_jump) {
                            *v = (start + *v) * 0.5;
                        }
                    }
                } else {
                    self.source.fill(T::zero());
                }
                if matches!(boundary, Boundary::Reset { .. }) {
                    // The jump and reaction terms cancel at the reset wings.
                    self.source[..nv].fill(T::zero());
                    self.source[n - nv..].fill(drift);
                }
                if obstacle.is_some() {
                    for (src, &l) in self.source.iter_mut().zip(&self.prev_lambda) {
                        *src += l;
                    }
                }
                stepper.adi_pass(
                    &self.old,
                    &self.source,
                    params,
                    h,
                    th,
                    scheme,
                    bc,
                    &mut self.trial,
                );
                self.splitting_defect = 0.;
                let interior = if let Some((payoff, multipliers)) = &mut obstacle {
                    // Ikonen-Toivanen complementarity projection. Dirichlet
                    // boundary nodes have zero multipliers.
                    for k in nv..n - nv {
                        let phi = payoff[k / nv];
                        let prev = self.prev_lambda[k];
                        let trial = self.trial[k];
                        let candidate = prev + (phi - trial) / h;
                        if candidate.val() > 0. {
                            multipliers[k] = candidate;
                            self.trial[k] = phi;
                        } else {
                            multipliers[k] = T::zero();
                            self.trial[k] = (trial - h * prev).max_val(phi);
                        }
                        self.splitting_defect = self
                            .splitting_defect
                            .max((self.trial[k].val() - trial.val()).abs());
                    }
                    nv..n - nv
                } else {
                    0..n
                };
                let residual = if jumps {
                    interior
                        .map(|k| (self.trial[k].val() - u[k].val()).abs())
                        .fold(0., f64::max)
                } else {
                    0.
                };
                std::mem::swap(u, &mut self.trial);
                if pass > 1 && residual / self.scale <= config.fixed_point_tol {
                    settled += 1;
                } else {
                    settled = 0;
                }
                if !jumps || settled >= order {
                    self.iterations += pass;
                    self.max_iterations = self.max_iterations.max(pass);
                    break;
                }
                if pass == config.max_fixed_point_iters {
                    return Err(SvjPideError::ConvergenceFailure {
                        iterations: pass,
                        residual,
                    });
                }
            }
        }
        Ok(())
    }
}
