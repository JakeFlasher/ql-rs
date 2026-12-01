//! L-BFGS-B model step (Byrd, Lu, Nocedal and Zhu, §§3–5).
use nalgebra::{DMatrix, DVector, Dyn, linalg::FullPivLU};

struct Model {
    theta: f64,
    u: DMatrix<f64>,
    k: DMatrix<f64>,
    lu: FullPivLU<f64, Dyn, Dyn>,
}

impl Model {
    // B/theta = I - U K^-1 U'. Normalize the columns [Y | theta S] and
    // apply the matching diagonal congruence to the small middle matrix.
    fn build(n: usize, pairs: &[(Vec<f64>, Vec<f64>, f64)]) -> Option<Self> {
        let m = pairs.len();
        let cols = m.checked_mul(2)?;
        n.checked_mul(cols)?;
        cols.checked_mul(cols)?;
        let mut u = DMatrix::zeros(n, cols);
        let mut ratios = Vec::with_capacity(m);
        let mut theta = 0.;
        for (j, (s, y, _)) in pairs.iter().enumerate() {
            let norm = |v: &[f64]| v.iter().fold(0.0_f64, |a, &b| a.hypot(b));
            let (sn, yn) = (norm(s), norm(y));
            if s.len() != n
                || y.len() != n
                || !(sn > 0. && yn > 0. && sn.is_finite() && yn.is_finite())
            {
                return None;
            }
            for i in 0..n {
                u[(i, j)] = y[i] / yn;
                u[(i, m + j)] = s[i] / sn;
            }
            let cosine = u.column(j).dot(&u.column(m + j));
            if !cosine.is_finite() || cosine <= 0. {
                return None;
            }
            // ratios[j] = s'y / y'y; initial scaling uses the newest pair.
            let ratio = (sn / yn) * cosine;
            if !(ratio > 0. && ratio.is_finite()) {
                return None;
            }
            ratios.push(ratio);
            theta = ratio.recip();
        }
        if !theta.is_finite() {
            return None;
        }
        let mut k = DMatrix::zeros(cols, cols);
        for i in 0..m {
            k[(i, i)] = -theta * ratios[i];
            for j in 0..=i {
                let ss = u.column(m + i).dot(&u.column(m + j));
                k[(m + i, m + j)] = ss;
                k[(m + j, m + i)] = ss;
                if j < i {
                    let sy = u.column(m + i).dot(&u.column(j));
                    k[(m + i, j)] = sy;
                    k[(j, m + i)] = sy;
                }
            }
        }
        if !k.iter().all(|v| v.is_finite()) {
            return None;
        }
        let lu = k.clone().full_piv_lu();
        Some(Self { theta, u, k, lu })
    }

    // Along the current segment z_i = t*d_i on moving coordinates.
    // Track U'z and U'd as components hit bounds. Each component freezes once.
    fn cauchy(&self, g: &DVector<f64>, lo: &[f64], hi: &[f64]) -> Option<DVector<f64>> {
        let n = g.len();
        let mut z = DVector::zeros(n);
        let mut d = DVector::from_fn(n, |i, _| {
            if (g[i] > 0. && lo[i] < 0.) || (g[i] < 0. && hi[i] > 0.) {
                -g[i]
            } else {
                0.
            }
        });
        let scale = d.amax();
        if scale == 0. {
            return Some(z);
        }
        d /= scale;
        let mut breaks: Vec<_> = (0..n)
            .filter(|&i| d[i] != 0.)
            .map(|i| {
                let bound = if d[i] > 0. { hi[i] } else { lo[i] };
                (bound / d[i], i, bound)
            })
            .collect();
        breaks.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        // Summing the remaining squared norm backwards avoids subtracting
        // large pinned gradients out of a very small surviving direction.
        let mut remaining = vec![0.; breaks.len() + 1];
        for j in (0..breaks.len()).rev() {
            let di = d[breaks[j].1];
            remaining[j] = di.mul_add(di, remaining[j + 1]);
        }
        let mut c = DVector::zeros(self.u.ncols());
        let mut p = self.u.tr_mul(&d);
        let mut t = 0.;
        let mut j = 0;
        while j < breaks.len() {
            let kp = self.lu.solve(&p)?;
            let curvature = remaining[j] - p.dot(&kp);
            let slope = (t - scale) * remaining[j] - c.dot(&kp);
            if !(curvature > 0. && curvature.is_finite() && slope.is_finite()) {
                return None;
            }
            let minimum = (-slope / curvature).max(0.);
            let next = breaks[j].0;
            if minimum < next - t || !next.is_finite() {
                t += minimum;
                if !t.is_finite() {
                    return None;
                }
                break;
            }
            c.axpy(next - t, &p, 1.);
            t = next;
            // Remove tied breakpoints together, before choosing another step.
            while j < breaks.len() && breaks[j].0 == next {
                let (_, i, bound) = breaks[j];
                z[i] = bound;
                for col in 0..p.len() {
                    p[col] -= self.u[(i, col)] * d[i];
                }
                d[i] = 0.;
                j += 1;
            }
        }
        for i in 0..n {
            if d[i] != 0. {
                z[i] = (t * d[i]).clamp(lo[i], hi[i]);
            }
        }
        z.iter().all(|v| v.is_finite()).then_some(z)
    }

    fn subspace(
        &self,
        g: &DVector<f64>,
        z: &DVector<f64>,
        lo: &[f64],
        hi: &[f64],
    ) -> Option<DVector<f64>> {
        let free: Vec<_> = (0..g.len())
            .filter(|&i| lo[i] < z[i] && z[i] < hi[i])
            .collect();
        if free.is_empty() {
            return None;
        }
        let u = DMatrix::from_fn(free.len(), self.u.ncols(), |i, j| self.u[(free[i], j)]);
        let coeff = self.lu.solve(&self.u.tr_mul(z))?;
        let r = DVector::from_fn(free.len(), |i, _| g[free[i]] + z[free[i]]) - &u * coeff;
        // Woodbury formula for the Newton step restricted to free variables.
        let reduced = &self.k - u.tr_mul(&u);
        let v = reduced.full_piv_lu().solve(&u.tr_mul(&r))?;
        let h = -(&r + &u * v);
        let slope = r.dot(&h);
        if !(slope < 0. && slope.is_finite()) {
            return None;
        }
        let mut alpha = 1.0_f64;
        for (&i, &step) in free.iter().zip(h.iter()) {
            if step > 0. {
                alpha = alpha.min((hi[i] - z[i]) / step);
            } else if step < 0. {
                alpha = alpha.min((lo[i] - z[i]) / step);
            }
        }
        let mut trial = z.clone();
        for (&i, &step) in free.iter().zip(h.iter()) {
            trial[i] = alpha.mul_add(step, z[i]).clamp(lo[i], hi[i]);
        }
        (trial.iter().all(|v| v.is_finite()) && g.dot(&trial) < 0.).then_some(trial)
    }
}

/// Feasible displacement in the original coordinates. None requests a history restart.
pub(super) fn model_direction(
    x: &[f64],
    g: &[f64],
    lower: &[f64],
    upper: &[f64],
    pairs: &[(Vec<f64>, Vec<f64>, f64)],
) -> Option<Vec<f64>> {
    let lo: Vec<_> = lower.iter().zip(x).map(|(&l, &v)| l - v).collect();
    let hi: Vec<_> = upper.iter().zip(x).map(|(&u, &v)| u - v).collect();
    if pairs.is_empty() {
        return Some((0..x.len()).map(|i| (-g[i]).clamp(lo[i], hi[i])).collect());
    }
    let model = Model::build(x.len(), pairs)?;
    let scaled_g = DVector::from_iterator(x.len(), g.iter().map(|&v| v / model.theta));
    if !scaled_g.iter().all(|v| v.is_finite()) {
        return None;
    }
    let cauchy = model.cauchy(&scaled_g, &lo, &hi)?;
    let trial = model
        .subspace(&scaled_g, &cauchy, &lo, &hi)
        .unwrap_or(cauchy);
    Some(trial.as_slice().to_vec())
}
