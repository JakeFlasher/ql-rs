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

    // Fit the first and second derivative bands to 1, x, and exp(-b*x).
    // decay_moment2(z) = (exp(-z) - 1 + z) / z², regular at zero.
    fn fitted<T: Real>(hm: f64, hp: f64, b: T) -> ([T; 2], [T; 2]) {
        use ql_math::ou_moments::decay_moment2;
        let l = decay_moment2(-b * hm) * hm;
        let r = decay_moment2(b * hp) * hp;
        let lo = T::one() / ((l + r) * hm);
        let hi = T::one() / ((l + r) * hp);
        ([-r * lo, l * hi], [lo, hi])
    }

    fn stock_rows(axis: &SinhGrid1D) -> Result<Vec<Self>, PdeError> {
        let mut rows = Self::rows(axis, 1)?;
        let x = &axis.nodes;
        let n = x.len();
        if n > 1 {
            // Zero physical curvature at the two truncated spot faces.
            rows[0].first[1] = (x[1] - x[0]).exp_m1().recip();
            rows[n - 1].first[0] = (x[n - 2] - x[n - 1]).exp_m1().recip();
            for i in 1..n - 1 {
                let (d, g) = Self::fitted(x[i] - x[i - 1], x[i + 1] - x[i], -1.);
                rows[i].first = d;
                // S² Vss = Vxx - Vx for x = log(S).
                rows[i].second = [g[0] - d[0], g[1] - d[1]];
            }
        }
        Ok(rows)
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

    // Keep active factors on the left to preserve Hessian summation order.
    // Passive factors use scalar multiplication on every live solution lane.
    #[inline(always)]
    fn stencil_apply<T: Real, C: Real>(
        self,
        [a, c]: [C; 2],
        u: &[T],
        p: usize,
        up: T,
        mul: impl Fn(C, T) -> T,
    ) -> T {
        if self.minus == 0 {
            if self.plus == 0 {
                T::zero()
            } else {
                mul(c, u[p + self.plus] - up)
            }
        } else if self.plus == 0 {
            mul(a, u[p - self.minus] - up)
        } else {
            mul(a, u[p - self.minus] - up) + mul(c, u[p + self.plus] - up)
        }
    }

    #[inline(always)]
    fn directional<T: Real>(self, band: [T; 2], u: &[T], p: usize, up: T) -> T {
        if band.iter().any(Real::has_nonzero_derivative_lanes) {
            self.stencil_apply(band, u, p, up, |a, x| a * x)
        } else {
            self.stencil_apply(band.map(Real::val), u, p, up, |a, x| x * a)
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

#[derive(Default)]
pub(super) struct LineScratch<T> {
    live: Vec<T>,
    fixed: Vec<f64>,
}

// Spot lines need only the upper diagonal. The shared solves keep all three.
fn workspace<C: Real>(scratch: &mut Vec<C>, n: usize) -> &mut [C] {
    if scratch.len() < n {
        scratch.resize(n, C::zero());
    }
    &mut scratch[..n]
}

pub(super) struct Operator<'a, T: Real> {
    g: &'a Grid,
    rows: [Vec<Row>; 3],
    var_band: Vec<[T; 2]>,
    pub(super) rate_band: Vec<[T; 2]>,
    mixed: Vec<[T; 3]>,
    variance: Vec<T>,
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
            Row::stock_rows(&g.x)?,
            Row::rows(&g.v, nx)?,
            Row::rows(&g.z, plane)?,
        ];
        if g.v.nodes.iter().any(|&v| v < 0.) {
            return Err(PdeError::InvalidGrid);
        }
        let nv = g.v.nodes.len();
        let mut op = Self {
            g,
            rows,
            n,
            var_band: vec![[T::zero(); 2]; nv],
            rate_band: vec![[T::zero(); 2]; g.z.nodes.len()],
            mixed: vec![[T::zero(); 3]; nv],
            variance: vec![T::zero(); nv],
        };
        if nv > 1 {
            op.set_variance(m, None, 0., T::zero())?;
        }
        Ok(op)
    }

    // At zero vol-of-vol a live transverse sensitivity uses a grid of
    // deviations about the time-dependent deterministic variance.
    pub(super) fn set_variance(
        &mut self,
        m: &HhwDynamics<T>,
        level: Option<T>,
        weight: f64,
        vol_change: T,
    ) -> Result<(), PdeError> {
        let v = &self.g.v.nodes;
        let half_vov2 = m.vol_of_vol * m.vol_of_vol * 0.5;
        let sv = m.rho_sv * m.vol_of_vol;
        let sr = m.rho_sr * m.rate_vol;
        let vr = m.rho_vr * m.vol_of_vol * m.rate_vol;
        for (i, &node) in v.iter().enumerate() {
            let (value, drift) = if let Some(base) = level {
                let d = node - v[v.len() / 2];
                let level = (base + d) * weight + node * (1. - weight);
                let pull = (m.theta - node) * (1. - weight) - d * weight;
                (level.max_val(T::zero()), m.kappa * pull)
            } else {
                (T::from_f64(node), m.kappa * (m.theta - node))
            };
            let mut root = if value.val() > 0. {
                value.sqrt()
            } else {
                T::zero()
            };
            if i == v.len() / 2 {
                root += vol_change;
            }
            self.variance[i] = value;
            self.var_band[i] = self.rows[1][i].band(drift, half_vov2 * value);
            self.mixed[i] = [sv * value, sr * root, vr * root];
            if self.var_band[i]
                .iter()
                .chain(&self.mixed[i])
                .any(|x| !x.all_lanes_finite())
            {
                return Err(PdeError::SolverFailed("non-finite HHW coefficients"));
            }
        }
        Ok(())
    }

    // Match the generator on z and exp(-B z), the rate factor in a
    // zero-coupon bond. At B = 0 the interior stencil is central.
    pub(super) fn set_horizon(&mut self, m: &HhwDynamics<T>, tau: T) {
        use ql_math::ou_moments::decay_ratio;
        let z = &self.g.z.nodes;
        if z.len() == 1 {
            return;
        }
        let b = super::decay_integral(m.rate_reversion, tau);
        let half_var = m.rate_vol * m.rate_vol * 0.5;

        for (i, pair) in self.rate_band.iter_mut().enumerate() {
            let drift = -m.rate_reversion * z[i];
            if i == 0 {
                let h = z[1] - z[0];
                *pair = [T::zero(), (drift - b * half_var) / (decay_ratio(b * h) * h)];
            } else if i + 1 == z.len() {
                let h = z[i] - z[i - 1];
                *pair = [
                    (b * half_var - drift) / (decay_ratio(-b * h) * h),
                    T::zero(),
                ];
            } else {
                let (d, g) = Row::fitted(z[i] - z[i - 1], z[i + 1] - z[i], b);
                *pair = [
                    drift * d[0] + half_var * g[0],
                    drift * d[1] + half_var * g[1],
                ];
            }
        }
    }

    pub(super) fn len(&self) -> usize {
        self.n
    }

    #[inline(always)]
    fn is_active<C: Real>(x: C) -> bool {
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
            let rate_band = self.rate_band[k];
            let reaction = -r;
            for (j, &v) in v_rows.iter().enumerate() {
                let half_var = self.variance[j] * 0.5;
                let fixed_x = !r_minus_q.has_nonzero_derivative_lanes()
                    && !half_var.has_nonzero_derivative_lanes();
                let var_band = self.var_band[j];
                let [xv, xz, vz] = self.mixed[j];
                let has_xv = has_v_axis && Self::is_active(xv);
                let has_xz = has_z_axis && Self::is_active(xz);
                let has_vz = has_v_axis && has_z_axis && Self::is_active(vz);
                for &x in x_rows {
                    let up = u[p];
                    let dir0 = if nx == 1 {
                        T::zero()
                    } else if fixed_x {
                        let band = x.band(r_minus_q.val(), half_var.val());
                        x.stencil_apply(band, u, p, up, |a, x| x * a)
                    } else {
                        let band = x.band(r_minus_q, half_var);
                        x.stencil_apply(band, u, p, up, |a, x| a * x)
                    };
                    let dir1 = if has_v_axis {
                        v.directional(var_band, u, p, up)
                    } else {
                        T::zero()
                    };
                    let dir2 = if has_z_axis {
                        z.directional(rate_band, u, p, up) + reaction * up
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
    fn check_pivot<C: Real>(pivot: C, diag: C, lo: C, hi: C) -> Result<(), PdeError> {
        let scale = diag.val().abs().max(lo.val().abs()).max(hi.val().abs());
        if !pivot.all_lanes_finite() || pivot.val().abs() <= 32. * f64::EPSILON * scale {
            return Err(PdeError::SolverFailed("singular HHW directional solve"));
        }
        Ok(())
    }

    // Each log-spot line has its own tridiagonal coefficients. A linear
    // operator with passive coefficients acts on every AD lane identically.
    fn solve_spot<C: Real>(
        &self,
        dt_theta: C,
        carry: C,
        variance: impl Fn(T) -> C,
        plane: &mut [T],
        scratch: &mut Vec<C>,
        mul: impl Fn(C, T) -> T,
    ) -> Result<(), PdeError>
    where
        T: std::ops::Mul<C, Output = T>,
    {
        let nx = self.rows[0].len();
        let upper = workspace(scratch, nx);
        for (&node, line) in self.variance.iter().zip(plane.chunks_exact_mut(nx)) {
            let half_var = variance(node) * 0.5;

            for (i, &x) in self.rows[0].iter().enumerate() {
                let [a, c] = x.band(carry, half_var);
                let lo = if i == 0 { C::zero() } else { -dt_theta * a };
                let hi = if i + 1 == nx {
                    C::zero()
                } else {
                    -dt_theta * c
                };
                let diag = C::one() - lo - hi;
                let pivot = if i == 0 {
                    diag
                } else {
                    diag - lo * upper[i - 1]
                };
                Self::check_pivot(pivot, diag, lo, hi)?;
                let ip = C::one() / pivot;
                if i > 0 {
                    line[i] -= mul(lo, line[i - 1]);
                }
                line[i] = line[i] * ip;
                upper[i] = if i + 1 < nx { hi * ip } else { C::zero() };
            }
            for i in (0..nx - 1).rev() {
                let u = upper[i];
                if Self::is_active(u) {
                    line[i] -= mul(u, line[i + 1]);
                }
            }
            if !line.iter().all(Real::all_lanes_finite) {
                return Err(PdeError::SolverFailed("non-finite HHW directional solve"));
            }
        }
        Ok(())
    }

    // One variance or short-rate factorization serves every parallel line.
    fn solve_shared<C: Real>(
        &self,
        axis: usize,
        (dt_theta, phi): (C, C),
        rhs: &mut [T],
        scratch: &mut Vec<C>,
        mul: impl Fn(C, T) -> T,
        coeff: impl Fn(T) -> C,
    ) -> Result<(), PdeError>
    where
        T: std::ops::Mul<C, Output = T>,
    {
        let nx = self.rows[0].len();
        let (band, stride) = if axis == 1 {
            (&self.var_band, nx)
        } else {
            (&self.rate_band, nx * self.rows[1].len())
        };
        let n = band.len();
        let (lo, rest) = workspace(scratch, 3 * n).split_at_mut(n);
        let (inv_piv, upper) = rest.split_at_mut(n);
        for (i, [a, c]) in band.iter().copied().enumerate() {
            let l = -dt_theta * coeff(a);
            let h = -dt_theta * coeff(c);
            let reaction = if axis == 1 {
                C::one()
            } else {
                C::one() - dt_theta * -(phi + self.g.z.nodes[i])
            };
            let diag = reaction - l - h;
            let pivot = if i == 0 {
                diag
            } else {
                diag - l * upper[i - 1]
            };
            Self::check_pivot(pivot, diag, l, h)?;
            let ip = C::one() / pivot;
            lo[i] = l;
            inv_piv[i] = ip;
            upper[i] = if i + 1 < n { h * ip } else { C::zero() };
        }
        for block in rhs.chunks_exact_mut(n * stride) {
            for x in &mut block[..stride] {
                *x = *x * inv_piv[0];
            }
            for i in 1..n {
                let (left, right) = block.split_at_mut(i * stride);
                let prev = &left[(i - 1) * stride..];
                let curr = &mut right[..stride];
                let l = lo[i];
                let ip = inv_piv[i];
                for k in 0..stride {
                    curr[k] = (curr[k] - mul(l, prev[k])) * ip;
                }
            }
            for i in (0..n - 1).rev() {
                let u = upper[i];
                if Self::is_active(u) {
                    let (left, right) = block.split_at_mut((i + 1) * stride);
                    let curr = &mut left[i * stride..];
                    let next = &right[..stride];
                    for k in 0..stride {
                        curr[k] -= mul(u, next[k]);
                    }
                }
            }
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
        if (axis == 0 && nx == 1) || (axis == 1 && nv == 1) {
            return Ok(());
        }
        if axis == 0 {
            for (&z, plane) in self.g.z.nodes.iter().zip(rhs.chunks_exact_mut(nx * nv)) {
                let carry = (rates.phi + z) - rates.q;
                if !dt_theta.has_nonzero_derivative_lanes()
                    && !carry.has_nonzero_derivative_lanes()
                    && !rates
                        .variance
                        .is_some_and(|v| v.has_nonzero_derivative_lanes())
                {
                    self.solve_spot(
                        dt_theta.val(),
                        carry.val(),
                        Real::val,
                        plane,
                        &mut scratch.fixed,
                        |a, x| x * a,
                    )?;
                } else {
                    self.solve_spot(
                        dt_theta,
                        carry,
                        |x| x,
                        plane,
                        &mut scratch.live,
                        |a, x| a * x,
                    )?;
                }
            }
            return Ok(());
        }
        let band = if axis == 1 {
            &self.var_band
        } else {
            &self.rate_band
        };
        if !dt_theta.has_nonzero_derivative_lanes()
            && (axis == 1 || !rates.phi.has_nonzero_derivative_lanes())
            && !band
                .iter()
                .flatten()
                .any(Real::has_nonzero_derivative_lanes)
        {
            self.solve_shared(
                axis,
                (dt_theta.val(), rates.phi.val()),
                rhs,
                &mut scratch.fixed,
                |a, x| x * a,
                Real::val,
            )?;
        } else {
            self.solve_shared(
                axis,
                (dt_theta, rates.phi),
                rhs,
                &mut scratch.live,
                |a, x| a * x,
                |v| v,
            )?;
        }
        if !rhs.iter().all(Real::all_lanes_finite) {
            return Err(PdeError::SolverFailed("non-finite HHW directional solve"));
        }
        Ok(())
    }
}
