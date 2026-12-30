//! Shared time grids, non-uniform stencils and tridiagonal lines for
//! one- and two-factor stochastic-volatility Cheyette engines.

use ql_ad::Real;
use ql_math::solve_tridiagonal;

pub(crate) fn build_time_grid(
    events: &[f64],
    pillars: impl Iterator<Item = f64>,
    steps_per_year: usize,
    min_steps: usize,
    max_steps: usize,
) -> Option<Vec<f64>> {
    let end_time = *events.last()?;
    if !end_time.is_finite() || end_time <= 0. {
        return None;
    }
    let target_steps = ((end_time * steps_per_year as f64).ceil() as usize).max(min_steps);
    if target_steps == 0 || target_steps > max_steps {
        return None;
    }
    // Preserve the exercise tolerance. Distinct volatility pillars always
    // delimit different intervals, even when their times are adjacent floats.
    let tol = 1e-12 * end_time;
    let mut knots = vec![0.];
    knots.extend(
        events
            .iter()
            .copied()
            .filter(|&t| t > tol && t < end_time - tol),
    );
    knots.extend(pillars.filter(|&t| t > 0. && t < end_time));
    knots.sort_by(f64::total_cmp);
    knots.dedup();
    knots.push(end_time);

    let dt_max = end_time / target_steps as f64;
    if dt_max == 0. {
        return None;
    }
    let mut grid = Vec::new();
    grid.try_reserve_exact(target_steps.checked_add(knots.len())?)
        .ok()?;
    grid.push(0.);
    for w in knots.windows(2) {
        let span = w[1] - w[0];
        let n_sub = ((span / dt_max) - 1e-11).ceil().max(1.0) as usize;
        if n_sub > max_steps - (grid.len() - 1) {
            return None;
        }
        let sub_dt = span / n_sub as f64;
        for s in 1..n_sub {
            let t = w[0] + s as f64 * sub_dt;
            if t <= *grid.last()? || t >= w[1] {
                return None;
            }
            grid.push(t);
        }
        grid.push(w[1]);
    }
    Some(grid)
}

/// Event times must map one-to-one to nonzero grid nodes. Prefer the
/// earlier node at an exact tie.
pub(crate) fn event_steps(
    grid: &[f64],
    events: &[f64],
) -> Option<(Vec<usize>, Vec<Option<usize>>)> {
    let horizon = grid.last()?.max(1.0);
    if events.windows(2).any(|w| w[1] - w[0] <= 1e-12 * horizon) {
        return None;
    }
    let mut steps = Vec::with_capacity(events.len());
    let mut at_step = vec![None; grid.len()];
    let tol = 1e-11 * horizon;
    for (i, &t) in events.iter().enumerate() {
        let hi = grid.partition_point(|&x| x < t).min(grid.len() - 1);
        let lo = hi.saturating_sub(1);
        let step = if (grid[lo] - t).abs() <= (grid[hi] - t).abs() {
            lo
        } else {
            hi
        };
        if step == 0 || (grid[step] - t).abs() > tol || at_step[step].is_some() {
            return None;
        }
        at_step[step] = Some(i);
        steps.push(step);
    }
    Some((steps, at_step))
}

// Quantize bounds in powers of 2^(1/4) so the mesh stays locally
// constant under AD and finite-difference perturbations.
pub(crate) fn quantize(raw: f64) -> f64 {
    2.0_f64.powf((raw.log2() * 4.0).round() * 0.25)
}

pub(crate) struct NonUniformGrid1D {
    pub(crate) nodes: Vec<f64>,
    pub(crate) d1_lo: Vec<f64>,
    pub(crate) d1_di: Vec<f64>,
    pub(crate) d1_up: Vec<f64>,
    d2_lo: Vec<f64>,
    d2_di: Vec<f64>,
    d2_up: Vec<f64>,
}

impl NonUniformGrid1D {
    pub(crate) fn singleton(val: f64) -> Self {
        Self {
            nodes: vec![val],
            d1_lo: vec![0.0],
            d1_di: vec![0.0],
            d1_up: vec![0.0],
            d2_lo: vec![0.0],
            d2_di: vec![0.0],
            d2_up: vec![0.0],
        }
    }

    fn from_nodes(nodes: Vec<f64>) -> Self {
        let n = nodes.len();
        if n <= 1 {
            return Self::singleton(nodes.first().copied().unwrap_or(0.0));
        }
        let mut d1_lo = vec![0.0; n];
        let mut d1_di = vec![0.0; n];
        let mut d1_up = vec![0.0; n];
        let mut d2_lo = vec![0.0; n];
        let mut d2_di = vec![0.0; n];
        let mut d2_up = vec![0.0; n];

        let h0 = nodes[1] - nodes[0];
        d1_di[0] = -1.0 / h0;
        d1_up[0] = 1.0 / h0;

        let hn = nodes[n - 1] - nodes[n - 2];
        d1_lo[n - 1] = -1.0 / hn;
        d1_di[n - 1] = 1.0 / hn;

        for i in 1..n - 1 {
            let hm = nodes[i] - nodes[i - 1];
            let hp = nodes[i + 1] - nodes[i];
            let zm = hm * (hm + hp);
            let z0 = hm * hp;
            let zp = hp * (hm + hp);
            d1_lo[i] = -hp / zm;
            d1_di[i] = (hp - hm) / z0;
            d1_up[i] = hm / zp;
            d2_lo[i] = 2.0 / zm;
            d2_di[i] = -2.0 / z0;
            d2_up[i] = 2.0 / zp;
        }
        Self {
            nodes,
            d1_lo,
            d1_di,
            d1_up,
            d2_lo,
            d2_di,
            d2_up,
        }
    }

    pub(crate) fn build_sinh_x(n_x: usize, x_max: f64, rel_clustering: f64) -> Self {
        let c = (rel_clustering * x_max).max(1e-6);
        let xi_max = (x_max / c).asinh();
        let mut nodes = Vec::with_capacity(n_x);
        for i in 0..n_x {
            let frac = -1.0 + 2.0 * (i as f64) / (n_x - 1) as f64;
            let val = if n_x % 2 == 1 && i == n_x / 2 {
                0.0
            } else {
                c * (frac * xi_max).sinh()
            };
            nodes.push(val);
        }
        Self::from_nodes(nodes)
    }

    pub(crate) fn variance<T: Real>(
        n_v: usize,
        initial: T,
        th_v: f64,
        epsilon: T,
        horizon: f64,
        clustering: f64,
    ) -> Self {
        let v0 = initial.val();
        let eps_v = epsilon.val();
        if eps_v == 0.
            && v0 == 1.
            && !epsilon.has_nonzero_derivative_lanes()
            && !initial.has_nonzero_derivative_lanes()
        {
            return Self::singleton(1.);
        }
        let v_var_h = if th_v > 1e-8 {
            eps_v * eps_v * (1.0 - (-2.0 * th_v * horizon).exp()) / (2.0 * th_v)
        } else {
            eps_v * eps_v * horizon
        };
        let v_max = quantize(
            (v0 + 6.0 * v_var_h.sqrt() + 2.0 * eps_v * eps_v / th_v.max(0.25))
                .clamp(3.0 * v0.max(1.0), 25.0_f64.max(4.0 * v0)),
        );
        let v_center = quantize(v0.max(0.05)).min(0.5 * v_max);
        let clustering = clustering * (v_max / 5.0).max(1.0);
        let c = clustering.max(1e-4);
        let eta_min = ((0.0 - v_center) / c).asinh();
        let eta_max = ((v_max - v_center) / c).asinh();
        // Anchor the quantized center. At V=1, interpolation across distant
        // variances can turn positive option tails negative as epsilon tends to zero.
        let top = n_v - 1;
        let center =
            ((-eta_min / (eta_max - eta_min) * top as f64).round() as usize).clamp(1, top - 1);
        let mut nodes = Vec::with_capacity(n_v);
        for j in 0..n_v {
            let val = if j == 0 {
                0.
            } else if j == top {
                v_max
            } else {
                let eta = if j <= center {
                    eta_min * ((center - j) as f64 / center as f64)
                } else {
                    eta_max * ((j - center) as f64 / (top - center) as f64)
                };
                (v_center + c * eta.sinh()).max(0.)
            };
            nodes.push(val);
        }
        Self::from_nodes(nodes)
    }
}

/// 1D quadratic Lagrange interpolation weights on a sorted strictly increasing grid,
/// preserving full `<T: Real>` derivative lanes with respect to `target`.
pub(crate) fn interp_weights_1d_ad<T: Real>(nodes: &[f64], target: T) -> [(usize, T); 3] {
    let n = nodes.len();
    if n == 1 {
        return [(0, T::one()), (0, T::zero()), (0, T::zero())];
    }
    let t_val = target.val();
    let idx = nodes.partition_point(|&v| v <= t_val).saturating_sub(1);
    let i0 = if idx == 0 {
        0
    } else if idx + 2 >= n {
        n - 3
    } else if (t_val - nodes[idx]).abs() <= (nodes[idx + 1] - t_val).abs() {
        idx - 1
    } else {
        idx
    };
    let x0 = nodes[i0];
    let x1 = nodes[i0 + 1];
    let x2 = nodes[i0 + 2];
    let l0 = ((target - x1) * (target - x2)) / ((x0 - x1) * (x0 - x2));
    let l1 = ((target - x0) * (target - x2)) / ((x1 - x0) * (x1 - x2));
    let l2 = ((target - x0) * (target - x1)) / ((x2 - x0) * (x2 - x1));
    [(i0, l0), (i0 + 1, l1), (i0 + 2, l2)]
}

/// Tridiagonal operator rows `(lo[i], di[i], up[i])` along a 1D slice.
pub(crate) struct TridiagOp<T: Real> {
    pub(crate) lo: Vec<T>,
    pub(crate) di: Vec<T>,
    pub(crate) up: Vec<T>,
}

impl<T: Real> TridiagOp<T> {
    /// Apply a single rate operator to a line in the flattened grid.
    pub(crate) fn apply_line(&self, u: &[T], out: &mut [T], stride: usize) {
        let n = self.di.len();
        out[0] = self.di[0] * u[0] + self.up[0] * u[stride];
        for i in 1..n - 1 {
            let p = i * stride;
            out[p] = self.lo[i] * u[p - stride] + self.di[i] * u[p] + self.up[i] * u[p + stride];
        }
        let last = (n - 1) * stride;
        out[last] = self.lo[n - 1] * u[last - stride] + self.di[n - 1] * u[last];
    }

    /// The first rate factor is contiguous. A collapsed factor has no lines.
    pub(crate) fn apply_rows(lines: &[Self], u: &[T], out: &mut [T]) {
        if lines.is_empty() {
            out.fill(T::zero());
            return;
        }
        for (i, op) in lines.iter().enumerate() {
            let base = i * op.di.len();
            op.apply_line(&u[base..], &mut out[base..], 1);
        }
    }

    /// Fill the three diagonals of I - alpha A.
    pub(crate) fn implicit(&self, alpha: f64, sub: &mut [T], diag: &mut [T], sup: &mut [T]) {
        for (d, &a) in diag.iter_mut().zip(&self.di) {
            *d = T::one() - a * alpha;
        }
        for j in 0..diag.len() - 1 {
            sup[j] = -self.up[j] * alpha;
            sub[j] = -self.lo[j + 1] * alpha;
        }
    }

    pub(crate) fn solve_rows(lines: &[Self], alpha: f64, rhs: &[T], out: &mut [T]) {
        let Some(first) = lines.first() else {
            out.copy_from_slice(rhs);
            return;
        };
        let n = first.di.len();
        let mut sub = vec![T::zero(); n - 1];
        let mut diag = vec![T::zero(); n];
        let mut sup = vec![T::zero(); n - 1];
        let mut scratch = vec![T::zero(); n];
        for (i, op) in lines.iter().enumerate() {
            op.implicit(alpha, &mut sub, &mut diag, &mut sup);
            let base = i * n;
            solve_tridiagonal(
                &sub,
                &diag,
                &sup,
                &rhs[base..base + n],
                &mut out[base..base + n],
                &mut scratch,
            );
        }
    }

    // The last axis is variance. All rate states share the same operator.
    pub(crate) fn apply_variance(&self, u: &[T], out: &mut [T]) {
        let nv = self.di.len();
        if nv <= 1 {
            out.fill(T::zero());
            return;
        }
        let plane = u.len() / nv;
        for p in 0..plane {
            out[p] = self.di[0] * u[p] + self.up[0] * u[plane + p];
        }
        for iv in 1..nv - 1 {
            let base = iv * plane;
            let lo = self.lo[iv];
            let di = self.di[iv];
            let up = self.up[iv];
            for p in 0..plane {
                out[base + p] =
                    lo * u[base - plane + p] + di * u[base + p] + up * u[base + plane + p];
            }
        }
        let top = (nv - 1) * plane;
        let lo_n = self.lo[nv - 1];
        let di_n = self.di[nv - 1];
        for p in 0..plane {
            out[top + p] = lo_n * u[top - plane + p] + di_n * u[top + p];
        }
    }

    pub(crate) fn solve_variance(&self, alpha: f64, rhs: &[T], out: &mut [T]) {
        let nv = self.di.len();
        if nv <= 1 {
            out.copy_from_slice(rhs);
            return;
        }
        let plane = rhs.len() / nv;
        let mut sub = vec![T::zero(); nv - 1];
        let mut diag = vec![T::zero(); nv];
        let mut sup = vec![T::zero(); nv - 1];
        self.implicit(alpha, &mut sub, &mut diag, &mut sup);
        let mut col_rhs = vec![T::zero(); nv];
        let mut col_out = vec![T::zero(); nv];
        let mut scratch = vec![T::zero(); nv];
        for p in 0..plane {
            for iv in 0..nv {
                col_rhs[iv] = rhs[iv * plane + p];
            }
            solve_tridiagonal(&sub, &diag, &sup, &col_rhs, &mut col_out, &mut scratch);
            for iv in 0..nv {
                out[iv * plane + p] = col_out[iv];
            }
        }
    }
}

impl NonUniformGrid1D {
    // Central differences on the nonuniform grid, with first-order
    // upwinding where drift dominates diffusion.
    fn interior<T: Real>(&self, i: usize, drift: T, diff: T) -> (T, T, T) {
        let hm = self.nodes[i] - self.nodes[i - 1];
        let hp = self.nodes[i + 1] - self.nodes[i];
        let h_eff = 0.5 * (hm + hp);
        if diff.val() <= 0.5 * drift.val().abs() * h_eff {
            if drift.val() >= 0.0 {
                (
                    diff * self.d2_lo[i],
                    diff * self.d2_di[i] - drift / hp,
                    diff * self.d2_up[i] + drift / hp,
                )
            } else {
                (
                    diff * self.d2_lo[i] - drift / hm,
                    diff * self.d2_di[i] + drift / hm,
                    diff * self.d2_up[i],
                )
            }
        } else {
            (
                drift * self.d1_lo[i] + diff * self.d2_lo[i],
                drift * self.d1_di[i] + diff * self.d2_di[i],
                drift * self.d1_up[i] + diff * self.d2_up[i],
            )
        }
    }

    pub(crate) fn variance_operator<T: Real>(&self, theta: T, epsilon: T) -> TridiagOp<T> {
        let n = self.nodes.len();
        let mut lo = vec![T::zero(); n];
        let mut di = vec![T::zero(); n];
        let mut up = vec![T::zero(); n];
        if n > 1 {
            let eps2 = epsilon * epsilon;
            // Diffusion vanishes at V=0. Use the inward drift at both edges.
            let h0 = self.nodes[1] - self.nodes[0];
            di[0] = -theta / h0;
            up[0] = theta / h0;
            for j in 1..n - 1 {
                let v = self.nodes[j];
                (lo[j], di[j], up[j]) = self.interior(j, theta * (1.0 - v), eps2 * (0.5 * v));
            }
            let hn = self.nodes[n - 1] - self.nodes[n - 2];
            let drift_top = theta * (1.0 - self.nodes[n - 1]);
            lo[n - 1] = -drift_top / hn;
            di[n - 1] = drift_top / hn;
        }
        TridiagOp { lo, di, up }
    }

    /// The 1F model uses a linear boundary. The 2F model clamps
    /// outward drift because the other factor can reverse its sign.
    pub(crate) fn rate_operator<T: Real>(
        &self,
        kappa: T,
        y_row: T,
        half_v: f64,
        clamp_outflow: bool,
        loc_var_at: impl Fn(usize) -> T,
    ) -> TridiagOp<T> {
        let n = self.nodes.len();
        let mut lo = vec![T::zero(); n];
        let mut di = vec![T::zero(); n];
        let mut up = vec![T::zero(); n];
        let x0 = self.nodes[0];
        let mut dr0 = y_row - kappa * x0;
        if clamp_outflow {
            dr0 = dr0.max_val(T::zero());
        }
        di[0] = dr0 * self.d1_di[0] - x0;
        up[0] = dr0 * self.d1_up[0];
        for i in 1..n - 1 {
            let x = self.nodes[i];
            let (l, d, u) = self.interior(i, y_row - kappa * x, loc_var_at(i) * half_v);
            (lo[i], di[i], up[i]) = (l, d - x, u);
        }
        let xn = self.nodes[n - 1];
        let mut drn = y_row - kappa * xn;
        if clamp_outflow {
            drn = drn.min_val(T::zero());
        }
        lo[n - 1] = drn * self.d1_lo[n - 1];
        di[n - 1] = drn * self.d1_di[n - 1] - xn;
        TridiagOp { lo, di, up }
    }
}
