//! Split backward generator in log spot, CIR variance and the centered OU rate.
use super::{Grid, HhwDynamics, Rates};
use crate::{PdeError, SinhGrid1D};

#[derive(Clone, Copy)]
struct Row {
    minus: usize,
    plus: usize,
    first: [f64; 2],
    second: [f64; 2],
}

impl Row {
    fn rows(axis: &SinhGrid1D, stride: usize) -> Result<Vec<Self>, PdeError> {
        let n = axis.nodes.len();
        if n == 0
            || axis.nodes.iter().any(|x| !x.is_finite())
            || axis.nodes.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(PdeError::InvalidGrid);
        }
        (0..n)
            .map(|i| {
                let (first, second) = if n == 1 {
                    ([0.; 2], [0.; 2])
                } else if i == 0 {
                    ([0., (axis.nodes[1] - axis.nodes[0]).recip()], [0.; 2])
                } else if i + 1 == n {
                    ([-(axis.nodes[i] - axis.nodes[i - 1]).recip(), 0.], [0.; 2])
                } else {
                    (
                        [axis.first_minus[i], axis.first_plus[i]],
                        [axis.second_minus[i], axis.second_plus[i]],
                    )
                };
                if first.iter().chain(&second).any(|x| !x.is_finite()) {
                    return Err(PdeError::InvalidGrid);
                }
                Ok(Row {
                    minus: if i == 0 { 0 } else { stride },
                    plus: if i + 1 == n { 0 } else { stride },
                    first,
                    second,
                })
            })
            .collect()
    }

    #[inline]
    fn derivative(self, u: &[f64], p: usize) -> f64 {
        self.first[0] * (u[p - self.minus] - u[p]) + self.first[1] * (u[p + self.plus] - u[p])
    }

    #[inline]
    fn mixed(self, b: Row, u: &[f64], p: usize) -> f64 {
        // Tensor product of the two first derivatives, also on edges and corners.
        let d = b.derivative(u, p);
        self.first[0] * (b.derivative(u, p - self.minus) - d)
            + self.first[1] * (b.derivative(u, p + self.plus) - d)
    }

    fn band(self, drift: f64, diffusion: f64) -> [f64; 2] {
        [
            drift * self.first[0] + diffusion * self.second[0],
            drift * self.first[1] + diffusion * self.second[1],
        ]
    }
}

pub(super) struct Operator<'a> {
    g: &'a Grid,
    rows: [Vec<Row>; 3],
    var_band: Vec<[f64; 2]>,
    rate_band: Vec<[f64; 2]>,
    mixed: Vec<[f64; 3]>,
    rho_sr_rate_vol: f64,
    n: usize,
}

impl<'a> Operator<'a> {
    pub(super) fn new(g: &'a Grid, m: &HhwDynamics) -> Result<Self, PdeError> {
        let nx = g.x.nodes.len();
        let plane = nx
            .checked_mul(g.v.nodes.len())
            .ok_or(PdeError::InvalidGrid)?;
        let n = plane
            .checked_mul(g.z.nodes.len())
            .ok_or(PdeError::InvalidGrid)?;
        let rows = [
            Row::rows(&g.x, 1)?,
            Row::rows(&g.v, nx)?,
            Row::rows(&g.z, plane)?,
        ];
        if g.v.nodes.iter().any(|&v| v < 0.) {
            return Err(PdeError::InvalidGrid);
        }
        let var_band: Vec<_> = rows[1]
            .iter()
            .zip(&g.v.nodes)
            .map(|(&row, &v)| {
                row.band(
                    m.kappa * (m.theta - v),
                    0.5 * m.vol_of_vol * m.vol_of_vol * v,
                )
            })
            .collect();
        let rate_band: Vec<_> = rows[2]
            .iter()
            .zip(&g.z.nodes)
            .map(|(&row, &z)| row.band(-m.rate_reversion * z, 0.5 * m.rate_vol * m.rate_vol))
            .collect();
        let mixed: Vec<_> =
            g.v.nodes
                .iter()
                .map(|&v| {
                    let sv = v.sqrt();
                    [
                        m.rho_sv * m.vol_of_vol * v,
                        m.rho_sr * m.rate_vol * sv,
                        m.rho_vr * m.vol_of_vol * m.rate_vol * sv,
                    ]
                })
                .collect();
        if var_band
            .iter()
            .chain(&rate_band)
            .flatten()
            .chain(mixed.iter().flatten())
            .any(|v| !v.is_finite())
        {
            return Err(PdeError::SolverFailed("non-finite HHW coefficients"));
        }
        Ok(Self {
            g,
            rows,
            var_band,
            rate_band,
            mixed,
            rho_sr_rate_vol: m.rho_sr * m.rate_vol,
            n,
        })
    }

    pub(super) fn len(&self) -> usize {
        self.n
    }

    // Return lower, upper, and row sum. Only the rate direction carries killing.
    #[inline]
    fn coefficients(&self, axis: usize, i: usize, j: usize, k: usize, rates: Rates) -> [f64; 3] {
        match axis {
            0 => {
                let v = 0.5 * rates.variance.unwrap_or(self.g.v.nodes[j]);
                let r = rates.phi + self.g.z.nodes[k];
                // Zero physical spot curvature: dxx = dx on the truncated log-spot faces.
                let drift = if i == 0 || i + 1 == self.rows[0].len() {
                    r - rates.q
                } else {
                    r - rates.q - v
                };
                let [a, c] = self.rows[0][i].band(drift, v);
                [a, c, 0.]
            }
            1 => {
                let [a, c] = self.var_band[j];
                [a, c, 0.]
            }
            2 => {
                let [a, c] = self.rate_band[k];
                [a, c, -(rates.phi + self.g.z.nodes[k])]
            }
            _ => unreachable!(),
        }
    }

    #[inline]
    fn directional(&self, axis: usize, u: &[f64], p: usize, ijk: [usize; 3], rates: Rates) -> f64 {
        let [i, j, k] = ijk;
        let row = self.rows[axis][ijk[axis]];
        let [a, c, reaction] = self.coefficients(axis, i, j, k, rates);
        a * (u[p - row.minus] - u[p]) + c * (u[p + row.plus] - u[p]) + reaction * u[p]
    }

    pub(super) fn apply_dir(&self, axis: usize, u: &[f64], rates: Rates, out: &mut [f64]) {
        let mut p = 0;
        for k in 0..self.rows[2].len() {
            for j in 0..self.rows[1].len() {
                for i in 0..self.rows[0].len() {
                    out[p] = self.directional(axis, u, p, [i, j, k], rates);
                    p += 1;
                }
            }
        }
    }

    pub(super) fn apply(&self, u: &[f64], rates: Rates, out: &mut [f64]) {
        self.apply_dir(0, u, rates, out);
        let mut p = 0;
        for (k, &z) in self.rows[2].iter().enumerate() {
            for (j, &v) in self.rows[1].iter().enumerate() {
                let [xv, mut xz, vz] = self.mixed[j];
                if let Some(var) = rates.variance {
                    xz = self.rho_sr_rate_vol * var.sqrt();
                }
                for (i, &x) in self.rows[0].iter().enumerate() {
                    out[p] += self.directional(1, u, p, [i, j, k], rates)
                        + self.directional(2, u, p, [i, j, k], rates);
                    if xv != 0. {
                        out[p] += xv * x.mixed(v, u, p);
                    }
                    if xz != 0. {
                        out[p] += xz * x.mixed(z, u, p);
                    }
                    if vz != 0. {
                        out[p] += vz * v.mixed(z, u, p);
                    }
                    p += 1;
                }
            }
        }
    }

    pub(super) fn solve_dir(
        &self,
        axis: usize,
        dt_theta: f64,
        rates: Rates,
        rhs: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), PdeError> {
        // Interleave the independent Thomas lines in storage order. A node's
        // preceding coordinate in any axis is always at a lower linear index.
        let stride = [
            1,
            self.rows[0].len(),
            self.rows[0].len() * self.rows[1].len(),
        ][axis];
        let mut p = 0;
        for k in 0..self.rows[2].len() {
            for j in 0..self.rows[1].len() {
                for i in 0..self.rows[0].len() {
                    let [a, c, reaction] = self.coefficients(axis, i, j, k, rates);
                    let lo = -dt_theta * a;
                    let hi = -dt_theta * c;
                    let diag = (1.0 - dt_theta * reaction) - lo - hi;
                    let edge = [i, j, k][axis] == 0;
                    let pivot = if edge {
                        diag
                    } else {
                        diag - lo * scratch[p - stride]
                    };
                    let scale = diag.abs().max(lo.abs()).max(hi.abs());
                    if !pivot.is_finite() || pivot.abs() <= 32. * f64::EPSILON * scale {
                        return Err(PdeError::SolverFailed("singular HHW directional solve"));
                    }
                    if !edge {
                        rhs[p] -= lo * rhs[p - stride];
                    }
                    rhs[p] /= pivot;
                    scratch[p] = hi / pivot;
                    p += 1;
                }
            }
        }
        for p in (0..self.n).rev() {
            if scratch[p] != 0. {
                rhs[p] -= scratch[p] * rhs[p + stride];
            }
            if !rhs[p].is_finite() {
                return Err(PdeError::SolverFailed("non-finite HHW directional solve"));
            }
        }
        Ok(())
    }
}
