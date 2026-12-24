//! Split backward generator in log spot, CIR variance and the centered OU rate.
use super::{Grid, HhwDynamics, Rates};
use crate::{PdeError, SinhGrid1D};
use ql_ad::Real;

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

    #[inline(always)]
    fn derivative<T: Real>(self, u: &[T], p: usize) -> T {
        if self.first[0] == 0.0 {
            if self.first[1] == 0.0 {
                T::zero()
            } else {
                (u[p + self.plus] - u[p]) * self.first[1]
            }
        } else if self.first[1] == 0.0 {
            (u[p - self.minus] - u[p]) * self.first[0]
        } else {
            (u[p - self.minus] - u[p]) * self.first[0] + (u[p + self.plus] - u[p]) * self.first[1]
        }
    }

    #[inline(always)]
    fn mixed<T: Real>(self, b: Row, u: &[T], p: usize) -> T {
        // Tensor product of the two first derivatives, also on edges and corners.
        let d = b.derivative(u, p);
        if self.first[0] == 0.0 {
            if self.first[1] == 0.0 {
                T::zero()
            } else {
                (b.derivative(u, p + self.plus) - d) * self.first[1]
            }
        } else if self.first[1] == 0.0 {
            (b.derivative(u, p - self.minus) - d) * self.first[0]
        } else {
            (b.derivative(u, p - self.minus) - d) * self.first[0]
                + (b.derivative(u, p + self.plus) - d) * self.first[1]
        }
    }

    #[inline(always)]
    fn stencil_apply<T: Real>(self, a: T, c: T, u: &[T], p: usize, up: T) -> T {
        if self.minus == 0 {
            if self.plus == 0 {
                T::zero()
            } else {
                c * (u[p + self.plus] - up)
            }
        } else if self.plus == 0 {
            a * (u[p - self.minus] - up)
        } else {
            a * (u[p - self.minus] - up) + c * (u[p + self.plus] - up)
        }
    }

    #[inline(always)]
    fn band<T: Real>(self, drift: T, diffusion: T) -> [T; 2] {
        [
            if self.minus == 0 {
                T::zero()
            } else {
                drift * self.first[0] + diffusion * self.second[0]
            },
            if self.plus == 0 {
                T::zero()
            } else {
                drift * self.first[1] + diffusion * self.second[1]
            },
        ]
    }
}

pub(super) struct LineScratch<T: Real> {
    lo: Vec<T>,
    inv_piv: Vec<T>,
    upper: Vec<T>,
}

impl<T: Real> LineScratch<T> {
    pub(super) fn new(max_axis: usize) -> Self {
        Self {
            lo: vec![T::zero(); max_axis],
            inv_piv: vec![T::zero(); max_axis],
            upper: vec![T::zero(); max_axis],
        }
    }
}

pub(super) struct Operator<'a, T: Real> {
    g: &'a Grid,
    rows: [Vec<Row>; 3],
    var_band: Vec<[T; 2]>,
    rate_band: Vec<[T; 2]>,
    mixed: Vec<[T; 3]>,
    rho_sr_rate_vol: T,
    n: usize,
}

impl<'a, T: Real> Operator<'a, T> {
    pub(super) fn new(g: &'a Grid, m: &HhwDynamics<T>) -> Result<Self, PdeError> {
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
        let half_vov2 = m.vol_of_vol * m.vol_of_vol * 0.5;
        let var_band: Vec<_> = rows[1]
            .iter()
            .zip(&g.v.nodes)
            .map(|(&row, &v)| row.band(m.kappa * (m.theta - v), half_vov2 * v))
            .collect();
        let half_rv2 = m.rate_vol * m.rate_vol * 0.5;
        let rate_band: Vec<_> = rows[2]
            .iter()
            .zip(&g.z.nodes)
            .map(|(&row, &z)| row.band(-m.rate_reversion * z, half_rv2))
            .collect();
        let rho_sv_vov = m.rho_sv * m.vol_of_vol;
        let rho_sr_rv = m.rho_sr * m.rate_vol;
        let rho_vr_vov_rv = m.rho_vr * m.vol_of_vol * m.rate_vol;
        let mixed: Vec<_> =
            g.v.nodes
                .iter()
                .map(|&v| {
                    let sv = v.sqrt();
                    [rho_sv_vov * v, rho_sr_rv * sv, rho_vr_vov_rv * sv]
                })
                .collect();
        if var_band
            .iter()
            .chain(&rate_band)
            .flatten()
            .chain(mixed.iter().flatten())
            .any(|v| !v.all_lanes_finite())
        {
            return Err(PdeError::SolverFailed("non-finite HHW coefficients"));
        }
        Ok(Self {
            g,
            rows,
            var_band,
            rate_band,
            mixed,
            rho_sr_rate_vol: rho_sr_rv,
            n,
        })
    }

    pub(super) fn len(&self) -> usize {
        self.n
    }

    pub(super) fn max_axis_len(&self) -> usize {
        self.rows[0]
            .len()
            .max(self.rows[1].len())
            .max(self.rows[2].len())
    }

    #[inline(always)]
    fn is_active(x: T) -> bool {
        x.val() != 0.0 || x.has_nonzero_derivative_lanes()
    }

    pub(super) fn apply(&self, u: &[T], rates: Rates<T>, out: &mut [T]) {
        let nx = self.rows[0].len();
        let nv = self.rows[1].len();
        let nr = self.rows[2].len();
        let x_rows = &self.rows[0];
        let v_rows = &self.rows[1];
        let z_rows = &self.rows[2];
        let has_v_axis = nv > 1;
        let has_z_axis = nr > 1;
        let mut p = 0;
        for (k, &z) in z_rows.iter().enumerate() {
            let r = rates.phi + self.g.z.nodes[k];
            let r_minus_q = r - rates.q;
            let [za, zc] = self.rate_band[k];
            let reaction = -r;
            for (j, &v) in v_rows.iter().enumerate() {
                let half_var = rates
                    .variance
                    .unwrap_or_else(|| T::from_f64(self.g.v.nodes[j]))
                    * 0.5;
                let drift_int = r_minus_q - half_var;
                let [va, vc] = self.var_band[j];
                let [xv, mut xz, vz] = self.mixed[j];
                if let Some(var) = rates.variance {
                    xz = if !Self::is_active(self.rho_sr_rate_vol) || !Self::is_active(var) {
                        T::zero()
                    } else {
                        self.rho_sr_rate_vol * var.sqrt()
                    };
                }
                let has_xv = has_v_axis && Self::is_active(xv);
                let has_xz = has_z_axis && Self::is_active(xz);
                let has_vz = has_v_axis && has_z_axis && Self::is_active(vz);
                for (i, &x) in x_rows.iter().enumerate() {
                    let up = u[p];
                    let dir0 = if nx == 1 {
                        T::zero()
                    } else {
                        // Zero physical spot curvature: dxx = dx on the truncated log-spot faces.
                        let drift = if i == 0 || i + 1 == nx {
                            r_minus_q
                        } else {
                            drift_int
                        };
                        let [xa, xc] = x.band(drift, half_var);
                        x.stencil_apply(xa, xc, u, p, up)
                    };
                    let dir1 = if has_v_axis {
                        v.stencil_apply(va, vc, u, p, up)
                    } else {
                        T::zero()
                    };
                    let dir2 = if has_z_axis {
                        z.stencil_apply(za, zc, u, p, up) + reaction * up
                    } else {
                        reaction * up
                    };
                    let mut acc = dir0 + (dir1 + dir2);
                    if has_xv {
                        acc += xv * x.mixed(v, u, p);
                    }
                    if has_xz {
                        acc += xz * x.mixed(z, u, p);
                    }
                    if has_vz {
                        acc += vz * v.mixed(z, u, p);
                    }
                    out[p] = acc;
                    p += 1;
                }
            }
        }
    }

    #[inline(always)]
    fn check_pivot(pivot: T, diag: T, lo: T, hi: T) -> Result<(), PdeError> {
        let scale = diag.val().abs().max(lo.val().abs()).max(hi.val().abs());
        if !pivot.all_lanes_finite() || pivot.val().abs() <= 32. * f64::EPSILON * scale {
            return Err(PdeError::SolverFailed("singular HHW directional solve"));
        }
        Ok(())
    }

    pub(super) fn solve_dir(
        &self,
        axis: usize,
        dt_theta: T,
        rates: Rates<T>,
        rhs: &mut [T],
        scratch: &mut LineScratch<T>,
    ) -> Result<(), PdeError> {
        let nx = self.rows[0].len();
        let nv = self.rows[1].len();
        let nr = self.rows[2].len();
        let plane = nx * nv;
        match axis {
            0 => {
                if nx == 1 {
                    return Ok(());
                }
                let x_rows = &self.rows[0];
                let upper = &mut scratch.upper[..nx];
                let mut base = 0;
                for &z_node in &self.g.z.nodes {
                    let r_minus_q = (rates.phi + z_node) - rates.q;
                    for &v_node in &self.g.v.nodes {
                        let half_var = rates.variance.unwrap_or_else(|| T::from_f64(v_node)) * 0.5;
                        let drift_int = r_minus_q - half_var;
                        let line = &mut rhs[base..base + nx];
                        for (i, &x) in x_rows.iter().enumerate() {
                            let drift = if i == 0 || i + 1 == nx {
                                r_minus_q
                            } else {
                                drift_int
                            };
                            let [a, c] = x.band(drift, half_var);
                            let lo = if i == 0 { T::zero() } else { -dt_theta * a };
                            let hi = if i + 1 == nx {
                                T::zero()
                            } else {
                                -dt_theta * c
                            };
                            let diag = T::one() - lo - hi;
                            let pivot = if i == 0 {
                                diag
                            } else {
                                diag - lo * upper[i - 1]
                            };
                            Self::check_pivot(pivot, diag, lo, hi)?;
                            let ip = T::one() / pivot;
                            if i > 0 {
                                line[i] -= lo * line[i - 1];
                            }
                            line[i] *= ip;
                            upper[i] = if i + 1 < nx { hi * ip } else { T::zero() };
                        }
                        for i in (0..nx - 1).rev() {
                            let u_i = upper[i];
                            if Self::is_active(u_i) {
                                line[i] -= u_i * line[i + 1];
                            }
                        }
                        if !line.iter().all(|v| v.all_lanes_finite()) {
                            return Err(PdeError::SolverFailed("non-finite HHW directional solve"));
                        }
                        base += nx;
                    }
                }
                Ok(())
            }
            1 => {
                if nv == 1 {
                    return Ok(());
                }
                // Variance matrix is identical across all (k, i) lines; factor once.
                let lo = &mut scratch.lo[..nv];
                let inv_piv = &mut scratch.inv_piv[..nv];
                let upper = &mut scratch.upper[..nv];
                for j in 0..nv {
                    let [a, c] = self.var_band[j];
                    let l = -dt_theta * a;
                    let h = -dt_theta * c;
                    let diag = T::one() - l - h;
                    let pivot = if j == 0 {
                        diag
                    } else {
                        diag - l * upper[j - 1]
                    };
                    Self::check_pivot(pivot, diag, l, h)?;
                    let ip = T::one() / pivot;
                    lo[j] = l;
                    inv_piv[j] = ip;
                    upper[j] = if j + 1 < nv { h * ip } else { T::zero() };
                }
                for k in 0..nr {
                    let base_k = k * plane;
                    let ip0 = inv_piv[0];
                    for cell in &mut rhs[base_k..base_k + nx] {
                        *cell *= ip0;
                    }
                    for j in 1..nv {
                        let l = lo[j];
                        let ip = inv_piv[j];
                        let (prev_part, curr_part) = rhs[base_k..].split_at_mut(j * nx);
                        let prev = &prev_part[(j - 1) * nx..j * nx];
                        let curr = &mut curr_part[..nx];
                        for i in 0..nx {
                            curr[i] = (curr[i] - l * prev[i]) * ip;
                        }
                    }
                    for j in (0..nv - 1).rev() {
                        let u_j = upper[j];
                        if Self::is_active(u_j) {
                            let (curr_part, next_part) = rhs[base_k..].split_at_mut((j + 1) * nx);
                            let curr = &mut curr_part[j * nx..(j + 1) * nx];
                            let next = &next_part[..nx];
                            for i in 0..nx {
                                curr[i] -= u_j * next[i];
                            }
                        }
                    }
                }
                if !rhs.iter().all(|v| v.all_lanes_finite()) {
                    return Err(PdeError::SolverFailed("non-finite HHW directional solve"));
                }
                Ok(())
            }
            2 => {
                // Short-rate matrix (including discounting reaction) is identical across all (j, i) lines; factor once.
                let lo = &mut scratch.lo[..nr];
                let inv_piv = &mut scratch.inv_piv[..nr];
                let upper = &mut scratch.upper[..nr];
                for k in 0..nr {
                    let [a, c] = self.rate_band[k];
                    let reaction = -(rates.phi + self.g.z.nodes[k]);
                    let l = -dt_theta * a;
                    let h = -dt_theta * c;
                    let diag = (T::one() - dt_theta * reaction) - l - h;
                    let pivot = if k == 0 {
                        diag
                    } else {
                        diag - l * upper[k - 1]
                    };
                    Self::check_pivot(pivot, diag, l, h)?;
                    let ip = T::one() / pivot;
                    lo[k] = l;
                    inv_piv[k] = ip;
                    upper[k] = if k + 1 < nr { h * ip } else { T::zero() };
                }
                let ip0 = inv_piv[0];
                for cell in &mut rhs[..plane] {
                    *cell *= ip0;
                }
                for k in 1..nr {
                    let l = lo[k];
                    let ip = inv_piv[k];
                    let (prev_part, curr_part) = rhs.split_at_mut(k * plane);
                    let prev = &prev_part[(k - 1) * plane..k * plane];
                    let curr = &mut curr_part[..plane];
                    for idx in 0..plane {
                        curr[idx] = (curr[idx] - l * prev[idx]) * ip;
                    }
                }
                for k in (0..nr - 1).rev() {
                    let u_k = upper[k];
                    if Self::is_active(u_k) {
                        let (curr_part, next_part) = rhs.split_at_mut((k + 1) * plane);
                        let curr = &mut curr_part[k * plane..(k + 1) * plane];
                        let next = &next_part[..plane];
                        for idx in 0..plane {
                            curr[idx] -= u_k * next[idx];
                        }
                    }
                }
                if !rhs.iter().all(|v| v.all_lanes_finite()) {
                    return Err(PdeError::SolverFailed("non-finite HHW directional solve"));
                }
                Ok(())
            }
            _ => unreachable!(),
        }
    }
}
