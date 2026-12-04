use super::{Observation, Result, finite};
use nalgebra::{DMatrix, DVector};

const N: usize = 4;
const COLS: usize = N + N * (N + 1) / 2;

#[derive(Clone, Debug)]
pub(super) struct Regression {
    origin: [f64; N],
    scale: [f64; N],
    center: [f64; COLS],
    beta: [f64; COLS],
    intercept: f64,
    amplitude: f64,
    pub rank: usize,
}
impl Default for Regression {
    fn default() -> Self {
        Self {
            origin: [0.; N],
            scale: [0.; N],
            center: [0.; COLS],
            beta: [0.; COLS],
            intercept: 0.,
            amplitude: 0.,
            rank: 0,
        }
    }
}
// Effective leverage of each row (including the intercept). A true deleted
// fit is used when the retained numerical column space is not well resolved.
struct Hat {
    diagonal: Vec<f64>,
    minimum_complement: f64,
}

impl Regression {
    // All regressions are in notice-date cash units. Constant columns, duplicate
    // factors and a deterministic curve must not turn into artificial exercise.
    pub fn fit(obs: &[Observation], future: &[f64]) -> Result<Self> {
        Self::fit_with_hat(obs, future, None)
    }

    fn fit_with_hat(obs: &[Observation], future: &[f64], hat: Option<&mut Hat>) -> Result<Self> {
        let rows = obs.len();
        let mut fit = Self {
            origin: obs[0].x,
            ..Self::default()
        };
        let mut y = DVector::zeros(rows);
        for (i, (o, &cash)) in obs.iter().zip(future).enumerate() {
            y[i] = finite(cash / o.unit)?;
            fit.amplitude = fit.amplitude.max(y[i].abs());
            for j in 0..N {
                fit.scale[j] = fit.scale[j].max(finite(o.x[j] - fit.origin[j])?.abs());
            }
        }
        if fit.amplitude == 0. {
            return Ok(fit);
        }
        if y.iter().all(|&a| a == y[0]) {
            fit.intercept = y[0] / fit.amplitude;
            return Ok(fit);
        }
        for a in y.iter_mut() {
            *a /= fit.amplitude;
            fit.intercept += *a / rows as f64;
        }
        for a in y.iter_mut() {
            *a -= fit.intercept;
        }
        for j in 0..N {
            if fit.scale[j] <= 32. * f64::EPSILON * fit.origin[j].abs() {
                fit.scale[j] = 0.;
            }
        }
        if rows <= 2 || fit.scale.iter().all(|&x| x == 0.) {
            return Ok(fit);
        }
        let mut design = DMatrix::zeros(rows, COLS);
        for (i, o) in obs.iter().enumerate() {
            let f = fit.features(o.x)?;
            for (j, &x) in f.iter().enumerate() {
                design[(i, j)] = x;
                fit.center[j] += x / rows as f64;
            }
        }
        let mut norms = [0.; COLS];
        for j in 0..COLS {
            for i in 0..rows {
                design[(i, j)] -= fit.center[j];
                norms[j] = f64::hypot(norms[j], design[(i, j)]);
            }
            if norms[j] <= 64. * f64::EPSILON * (rows as f64).sqrt() {
                design.column_mut(j).fill(0.);
                norms[j] = 0.;
            } else {
                for x in design.column_mut(j).iter_mut() {
                    *x /= norms[j];
                }
            }
        }
        let qr = design.col_piv_qr();
        let r = qr.r();
        let rank = (0..r.nrows())
            .take_while(|&j| r[(j, j)].abs() > f64::EPSILON.sqrt() * r[(0, 0)].abs())
            .count();
        if let Some(h) = hat {
            if rank + 2 >= rows {
                // Saturated or about to be saturated when deleting one row.
                // The refit may switch to the intercept-only fallback.
                h.minimum_complement = 1.;
            } else if rank > 0 {
                let cutoff = f64::EPSILON.sqrt() * r[(0, 0)].abs();
                let retained = r.view((0, 0), (rank, rank));
                let inv = retained.solve_upper_triangular(&DMatrix::identity(rank, rank));
                let discarded = r
                    .view((rank, rank), (r.nrows() - rank, r.ncols() - rank))
                    .norm();
                // Removing a row contracts the retained design's least singular
                // value by at most sqrt(1-h). Use the Frobenius norm bound for
                // ||R^-1||, reserving room around the rank-selection threshold.
                let fragile = inv.map_or(f64::INFINITY, |v| {
                    (v.norm() * cutoff).max(discarded / cutoff)
                });
                h.minimum_complement = h.minimum_complement.max((4. * fragile).powi(2));
                let q = qr.q(); // economy Q: rows × at most COLS, never rows × rows for large fits
                for (i, d) in h.diagonal.iter_mut().enumerate() {
                    for j in 0..rank {
                        *d = q[(i, j)].mul_add(q[(i, j)], *d);
                    }
                }
            }
        }
        if rank == 0 || rank + 1 >= rows {
            return Ok(fit);
        }
        qr.q_tr_mul(&mut y);
        let mut b = DVector::<f64>::zeros(COLS);
        for j in (0..rank).rev() {
            let v = (j + 1..rank).fold(y[j], |s, k| (-r[(j, k)]).mul_add(b[k], s));
            b[j] = finite(v / r[(j, j)])?;
        }
        qr.p().inv_permute_rows(&mut b);
        fit.rank = rank;
        for j in 0..COLS {
            if norms[j] > 0. {
                fit.beta[j] = finite(b[j] / norms[j])?;
            }
        }
        Ok(fit)
    }
    /// Full deployment rule and excluded-row stopping decisions on the frozen
    /// response vector. Future cash and residuals are both expressed at notice.
    pub fn fit_leave_one_out(obs: &[Observation], future: &[f64]) -> Result<(Self, Vec<bool>)> {
        let n = obs.len();
        let mut h = Hat {
            diagonal: vec![1. / n as f64; n],
            minimum_complement: if n <= 2 { 1.0 } else { f64::EPSILON.sqrt() },
        };
        let full = Self::fit_with_hat(obs, future, Some(&mut h))?;
        let mut chosen = vec![false; n];
        let first = future[0] / obs[0].unit;
        if full.rank == 0 && obs.iter().zip(future).all(|(o, y)| y / o.unit == first) {
            for (dst, o) in chosen.iter_mut().zip(obs) {
                *dst = o.signed > 0. && o.signed >= finite(first * o.unit)?;
            }
            return Ok((full, chosen));
        }

        // If deletion changes the scaling origin or a unique feature range,
        // allow a fresh choice of pivots and rank rather than freezing them.
        let mut rebase = vec![false; n];
        rebase[0] = true;
        for j in 0..N {
            if full.scale[j] == 0. {
                continue;
            }
            let mut owners =
                (0..n).filter(|&i| (obs[i].x[j] - full.origin[j]).abs() == full.scale[j]);
            if let Some(first) = owners.next()
                && owners.next().is_none()
            {
                rebase[first] = true;
            }
        }
        for i in 0..n {
            if obs[i].signed <= 0. {
                continue;
            }
            let raw = full.relative_prediction(obs[i].x)?;
            let y = finite(future[i] / obs[i].unit)? / full.amplitude;
            let leverage = h.diagonal[i];
            let residual = (-leverage).mul_add(y, raw);
            let d = 1. - leverage;
            let cancellation =
                residual.abs() < 64. * f64::EPSILON * (raw.abs() + (leverage * y).abs());
            if !rebase[i] && d > h.minimum_complement && !cancellation {
                // PRESS is exact for a fixed fitted subspace. Fall back on an
                // actual deletion if its exercise comparison is poorly resolved.
                let notice = (residual / d) * full.amplitude;
                let pv = notice.max(0.) * obs[i].unit;
                if notice.is_finite()
                    && pv.is_finite()
                    && (obs[i].signed - pv).abs() > f64::EPSILON.sqrt() * pv.max(obs[i].signed)
                {
                    chosen[i] = obs[i].signed >= pv;
                    continue;
                }
            }
            let notice = {
                // Exceptional, but well-defined even when h_ii=1: redo model
                // selection and fitting on the other paths' original data.
                Self::fit(&without(obs, i), &without(future, i))?.predict(obs[i].x)?
            };
            chosen[i] = obs[i].signed >= finite(notice.max(0.) * obs[i].unit)?;
        }
        Ok((full, chosen))
    }
    fn features(&self, x: [f64; N]) -> Result<[f64; COLS]> {
        let mut a = [0.; COLS];
        for j in 0..N {
            if self.scale[j] > 0. {
                a[j] = finite((x[j] - self.origin[j]) / self.scale[j])?;
            }
        }
        let mut k = N;
        for i in 0..N {
            for j in i..N {
                a[k] = finite(a[i] * a[j])?;
                k += 1;
            }
        }
        Ok(a)
    }
    fn relative_prediction(&self, x: [f64; N]) -> Result<f64> {
        if self.rank == 0 {
            return Ok(self.intercept);
        }
        let f = self.features(x)?;
        finite(f.iter().enumerate().fold(self.intercept, |s, (i, &v)| {
            self.beta[i].mul_add(v - self.center[i], s)
        }))
    }

    pub fn predict(&self, x: [f64; N]) -> Result<f64> {
        Ok(finite(self.relative_prediction(x)? * self.amplitude)?.max(0.))
    }
}

fn without<T: Copy>(v: &[T], i: usize) -> Vec<T> {
    let mut sample = Vec::with_capacity(v.len() - 1);
    sample.extend_from_slice(&v[..i]);
    sample.extend_from_slice(&v[i + 1..]);
    sample
}
