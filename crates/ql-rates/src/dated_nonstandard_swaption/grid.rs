//! Gaussian 1D state-grid rollback integrators: Hyman-monotonic Lagrange cubic spline with
//! exact Gaussian polynomial moments (matching QuantLib `Gaussian1dModel`), Gauss-Hermite
//! quadrature, and piecewise-linear Gaussian expectation (matching `HwSwaptionGrid`).

use crate::gaussian_spline::GaussianSpline;
use ql_ad::Real;
use ql_math::{GaussianQuadratureRule, MathError, probabilist_gauss_hermite};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GsrGridIntegration {
    /// QuantLib `Gaussian1d` cubic spline with 4-point Lagrange endpoints, Hyman monotonicity
    /// filter, and analytical Gaussian polynomial integration on each sub-interval.
    CubicSpline {
        extrapolate_payoff: bool,
        flat_extrapolation: bool,
    },
    /// Gauss-Hermite quadrature of `order` nodes applied to the monotonic Lagrange cubic spline.
    GaussHermite { order: usize },
    /// Piecewise-linear interpolation with exact Gaussian basis expectations (`HwSwaptionGrid`).
    PiecewiseLinear,
}

impl Default for GsrGridIntegration {
    fn default() -> Self {
        Self::CubicSpline {
            extrapolate_payoff: true,
            flat_extrapolation: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GsrSwaptionGrid {
    /// Half-grid resolution: total state nodes on `[-std_devs, +std_devs]` is `2 * integration_points + 1`,
    /// unless created via [`Self::with_total_points`].
    total_points: usize,
    pub std_devs: f64,
    pub integration: GsrGridIntegration,
}

impl Default for GsrSwaptionGrid {
    fn default() -> Self {
        Self::new(64, 7.0)
    }
}

pub(crate) fn representable_axis<T>(n: usize, width: f64) -> bool {
    if n < 2
        || std::alloc::Layout::array::<f64>(n).is_err()
        || std::alloc::Layout::array::<T>(n).is_err()
    {
        return false;
    }
    let h = 2. * width / (n - 1) as f64;
    h > 0. && h.is_finite() && h - width > -width
}

impl GsrSwaptionGrid {
    /// Construct a grid with `2 * integration_points + 1` state nodes on `[-std_devs, +std_devs]`,
    /// matching QuantLib `Gaussian1d*SwaptionEngine(model, integrationPoints, stddevs)`.
    pub fn new(integration_points: usize, std_devs: f64) -> Self {
        Self {
            total_points: integration_points.saturating_mul(2).saturating_add(1),
            std_devs,
            integration: GsrGridIntegration::default(),
        }
    }

    pub fn with_integration(mut self, integration: GsrGridIntegration) -> Self {
        self.integration = integration;
        self
    }

    pub fn with_total_points(
        total_points: usize,
        std_devs: f64,
        integration: GsrGridIntegration,
    ) -> Self {
        Self {
            total_points,
            std_devs,
            integration,
        }
    }

    /// Build a `GsrSwaptionGrid` matching [`crate::HwSwaptionGrid`] node-for-node.
    pub fn from_hw_grid(hw: crate::HwSwaptionGrid) -> Self {
        Self {
            total_points: hw.points,
            std_devs: hw.std_devs,
            integration: GsrGridIntegration::PiecewiseLinear,
        }
    }

    pub fn total_points(&self) -> usize {
        self.total_points
    }

    pub fn valid(&self) -> bool {
        self.valid_for::<f64>()
    }

    pub(crate) fn valid_for<T: Real>(&self) -> bool {
        if self.total_points < 3 || !representable_axis::<T>(self.total_points, self.std_devs) {
            return false;
        }
        match self.integration {
            GsrGridIntegration::CubicSpline { .. } => self.total_points >= 5,
            GsrGridIntegration::GaussHermite { order } => {
                self.total_points >= 5 && (2..=256).contains(&order)
            }
            GsrGridIntegration::PiecewiseLinear => true,
        }
    }

    fn step(&self) -> f64 {
        2. * self.std_devs / (self.total_points - 1) as f64
    }

    /// State coordinates. An unrepresentable grid yields no nodes.
    pub fn z_nodes(&self) -> Vec<f64> {
        if !representable_axis::<f64>(self.total_points, self.std_devs) {
            return Vec::new();
        }
        let step = self.step();
        (0..self.total_points)
            .map(|i| step.mul_add(i as f64, -self.std_devs))
            .collect()
    }
}

/// State grid and quadrature shared by the value, continuation and
/// exercise-indicator rows of a backward sweep.
pub(crate) struct RollbackGrid {
    config: GsrSwaptionGrid,
    pub nodes: Vec<f64>,
    hermite: Option<GaussianQuadratureRule>,
    is_call: bool,
}

impl RollbackGrid {
    pub fn new(config: GsrSwaptionGrid, is_call: bool) -> Result<Self, MathError> {
        let hermite = match config.integration {
            GsrGridIntegration::GaussHermite { order } => Some(probabilist_gauss_hermite(order)?),
            _ => None,
        };
        Ok(Self {
            config,
            nodes: config.z_nodes(),
            hermite,
            is_call,
        })
    }

    /// Roll one payoff over a transition. At the valuation date only
    /// the specified state is needed, including its active sensitivities.
    pub fn project<T: Real>(
        &self,
        values: &[T],
        transition: Option<(T, T)>,
        state: Option<T>,
    ) -> Vec<T> {
        let Some((rho, sd)) = transition else {
            return vec![T::zero(); if state.is_some() { 1 } else { self.nodes.len() }];
        };
        if (state.is_none() || values.len() == 1)
            && rho.val() == 1.
            && sd.val() == 0.
            && !rho.has_nonzero_derivative_lanes()
            && !sd.has_nonzero_derivative_lanes()
        {
            return values.to_vec();
        }
        let grid = self.config;
        let spline = (!matches!(grid.integration, GsrGridIntegration::PiecewiseLinear))
            .then(|| GaussianSpline::fit(-grid.std_devs, grid.step(), values));
        let at = |z: T| self.expectation(values, spline.as_ref(), rho * z, sd);
        match state {
            Some(z) => vec![at(z)],
            None => self.nodes.iter().map(|&z| at(T::from_f64(z))).collect(),
        }
    }

    pub fn discounted_step<T: Real>(
        &self,
        model: &crate::DatedGsrModel<T>,
        time: f64,
        next: Option<f64>,
        oas: Option<T>,
        state: Option<T>,
    ) -> Result<impl Fn(&[T]) -> Vec<T>, crate::DatedGsrError> {
        let transition = next
            .map(|t| model.rollback_transition(time, t))
            .transpose()?;
        let spread = next.zip(oas).map(|(t, s)| (-s * (t - time)).exp());
        Ok(move |row: &[T]| {
            let mut out = self.project(row, transition, state);
            if let Some(discount) = spread {
                for x in &mut out {
                    *x *= discount;
                }
            }
            out
        })
    }

    pub fn initial<T: Real>(
        &self,
        values: &[T],
        model: &crate::DatedGsrModel<T>,
        time: f64,
    ) -> Result<T, crate::DatedGsrError> {
        if time == 0. && self.nodes.len() % 2 == 1 {
            return Ok(values[self.nodes.len() / 2]);
        }
        let trans = model.rollback_transition(0., time)?;
        Ok(self.project(values, Some(trans), Some(T::zero()))[0])
    }

    fn expectation<T: Real>(
        &self,
        next_values: &[T],
        next_spline: Option<&GaussianSpline<T>>,
        mean: T,
        sd: T,
    ) -> T {
        let grid = self.config;
        let z_nodes = &self.nodes;
        if sd.val() <= 0.0 {
            return match grid.integration {
                GsrGridIntegration::PiecewiseLinear => {
                    let n = z_nodes.len();
                    let step = grid.step();
                    if mean.val() <= -grid.std_devs {
                        next_values[0]
                    } else if mean.val() >= grid.std_devs {
                        next_values[n - 1]
                    } else {
                        let pos = (mean.val() + grid.std_devs) / step;
                        let idx = (pos.floor() as usize).min(n - 2);
                        let frac = (mean - z_nodes[idx]) / step;
                        next_values[idx] + (next_values[idx + 1] - next_values[idx]) * frac
                    }
                }
                _ => next_spline
                    .expect("spline present for cubic/GH integration")
                    .eval(mean),
            };
        }

        match grid.integration {
            GsrGridIntegration::PiecewiseLinear => {
                let hw = crate::HwSwaptionGrid {
                    points: grid.total_points(),
                    std_devs: grid.std_devs,
                };
                crate::dated_hw_swaption::expectation(next_values, hw, grid.step(), mean, sd)
            }
            GsrGridIntegration::GaussHermite { .. } => {
                let spline = next_spline.expect("spline present for Gauss-Hermite");
                let rule = self
                    .hermite
                    .as_ref()
                    .expect("GH rule prepared with this grid");
                let (nodes, weights) = (rule.nodes(), rule.weights());
                let mut acc = T::zero();
                for (&xi, &w) in nodes.iter().zip(weights) {
                    acc += spline.eval(sd.mul_add(T::from_f64(xi), mean)) * w;
                }
                acc
            }
            GsrGridIntegration::CubicSpline {
                extrapolate_payoff,
                flat_extrapolation,
            } => {
                let spline0 = next_spline.expect("spline present for CubicSpline");
                let n = z_nodes.len();
                let mut p = Vec::with_capacity(n);
                for &zj in z_nodes {
                    let yg = sd.mul_add(T::from_f64(zj), mean);
                    p.push(spline0.eval(yg));
                }
                let spline1 = GaussianSpline::fit(-grid.std_devs, grid.step(), &p);
                spline1.integrate_swaption(
                    z_nodes,
                    extrapolate_payoff,
                    flat_extrapolation,
                    self.is_call,
                )
            }
        }
    }
}
