use super::MvnExpmAaaError;
use crate::scaled_math::{frexp, scalbn};
use nalgebra::DMatrix;
use ql_ad::{Real, ScaledJetCoeff};

// Scaling by 2^-e is exact only while the smallest weight keeps its
// significant bits. A nonzero weight identifies an interpolation node.
fn weight_norm_shift(weights: &[f64]) -> i32 {
    let (mut lo, mut hi) = (f64::INFINITY, 0_f64);
    for a in weights
        .iter()
        .map(|w| w.abs())
        .filter(|w| w.is_finite() && *w > 0.)
    {
        lo = lo.min(a);
        hi = hi.max(a);
    }
    let shift = -frexp(hi).1;
    if shift < 0 && frexp(lo).1 + shift < -1021 {
        0
    } else {
        shift
    }
}

fn loewner_weights(mut a: DMatrix<f64>, scale: f64) -> Result<Vec<f64>, MvnExpmAaaError> {
    let m = a.ncols();
    // Equal divided differences give an exact line. Rounding the two
    // weights independently would introduce a spurious pole.
    if m == 2 && scale > 0. && a.column(0) == a.column(1) {
        return Ok(vec![1., -1.]);
    }
    if scale > 0. {
        a /= scale;
    }
    let svd = a
        .try_svd(false, true, f64::EPSILON * 5., 200 * m)
        .ok_or(MvnExpmAaaError::ConvergenceFailed)?;
    let v_t = svd.v_t.ok_or(MvnExpmAaaError::ConvergenceFailed)?;
    let w: Vec<_> = v_t
        .row(svd.singular_values.imin())
        .iter()
        .copied()
        .collect();
    if w.iter().any(|v| !v.is_finite()) || w.iter().all(|&v| v == 0.) {
        return Err(MvnExpmAaaError::ConvergenceFailed);
    }
    Ok(w)
}

#[derive(Clone, Debug, PartialEq)]
pub struct AaaRationalApproximant {
    pub support_z: Vec<f64>,
    pub support_f: Vec<f64>,
    pub weights: Vec<f64>,
}
impl AaaRationalApproximant {
    pub fn try_new(
        support_z: Vec<f64>,
        support_f: Vec<f64>,
        mut weights: Vec<f64>,
    ) -> Result<Self, MvnExpmAaaError> {
        if support_z.is_empty()
            || support_z.len() != support_f.len()
            || support_z.len() != weights.len()
        {
            return Err(MvnExpmAaaError::InvalidDimension);
        }
        if support_z
            .iter()
            .chain(&support_f)
            .chain(&weights)
            .any(|x| !x.is_finite())
        {
            return Err(MvnExpmAaaError::NonFiniteInput);
        }
        let mut sorted = support_z.clone();
        sorted.sort_by(f64::total_cmp);
        if sorted.windows(2).any(|w| w[0] == w[1]) {
            return Err(MvnExpmAaaError::InvalidBounds);
        }
        let shift = weight_norm_shift(&weights);
        if shift != 0 {
            for w in &mut weights {
                *w = scalbn(*w, shift);
            }
        }
        Ok(Self {
            support_z,
            support_f,
            weights,
        })
    }

    pub fn fit(z: &[f64], f: &[f64], tol: f64, max_degree: usize) -> Result<Self, MvnExpmAaaError> {
        if z.len() != f.len() || z.len() < 2 {
            return Err(MvnExpmAaaError::InvalidDimension);
        }
        if z.iter().chain(f).any(|x| !x.is_finite()) || !tol.is_finite() || tol < 0.0 {
            return Err(MvnExpmAaaError::NonFiniteInput);
        }
        let mut sorted_z = z.to_vec();
        sorted_z.sort_by(f64::total_cmp);
        if sorted_z.windows(2).any(|w| w[0] == w[1]) {
            return Err(MvnExpmAaaError::InvalidBounds);
        }

        let n = z.len();
        let f_max_abs = f.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let f_mean = if f.iter().all(|&v| v == f[0]) {
            f[0]
        } else if f_max_abs > 0.0 {
            (f.iter().map(|v| v / f_max_abs).sum::<f64>() / n as f64) * f_max_abs
        } else {
            0.0
        };
        let half_scale = if f_max_abs > 0.5 * f64::MAX { 0.5 } else { 1.0 };
        let threshold = tol * f_max_abs;
        let init_threshold = if half_scale == 1.0 {
            threshold
        } else {
            tol * (half_scale * f_max_abs)
        };
        let init_err = f
            .iter()
            .map(|&v| (half_scale * v - half_scale * f_mean).abs())
            .fold(0.0_f64, f64::max);
        if init_err <= init_threshold || max_degree == 0 {
            return Ok(Self {
                support_z: vec![z[0]],
                support_f: vec![f_mean],
                weights: vec![1.0],
            });
        }

        // Initial support maximizes |f[i] - mean(f)| (Nakatsukasa-Sete-Trefethen 2018).
        let first = (0..n)
            .max_by(|&a, &b| {
                (half_scale * f[a] - half_scale * f_mean)
                    .abs()
                    .total_cmp(&(half_scale * f[b] - half_scale * f_mean).abs())
                    .then_with(|| b.cmp(&a))
            })
            .unwrap_or(0);
        let m_limit = n.min(max_degree.saturating_add(1));
        let mut support_idx = vec![first];
        let mut is_support = vec![false; n];
        is_support[first] = true;
        let mut best: Option<(f64, Self)> = None;

        'fit: while support_idx.len() <= m_limit {
            let m = support_idx.len();
            let rem: Vec<usize> = (0..n).filter(|&i| !is_support[i]).collect();
            // A type (m−1,m−1) function has 2m−1 degrees of freedom.
            // Fewer samples leave its shape between the nodes undetermined.
            if rem.len() + 1 < m {
                break;
            }
            let support_z: Vec<f64> = support_idx.iter().map(|&i| z[i]).collect();
            let support_f: Vec<f64> = support_idx.iter().map(|&i| f[i]).collect();
            let weights = if m == 1 {
                vec![1.0]
            } else {
                // At exactly 2m−1 samples, pad one zero row so the thin
                // SVD returns the right null vector as its last column.
                let mut loewner = DMatrix::<f64>::zeros(rem.len().max(m), m);
                let mut max_entry = 0.0_f64;
                for (row, &i) in rem.iter().enumerate() {
                    for (col, &j) in support_idx.iter().enumerate() {
                        let df = f[i] - f[j];
                        let dz = z[i] - z[j];
                        let entry = if df.is_finite() && dz.is_finite() {
                            df / dz
                        } else {
                            (0.5 * f[i] - 0.5 * f[j]) / (0.5 * z[i] - 0.5 * z[j])
                        };
                        if !entry.is_finite() {
                            break 'fit;
                        }
                        max_entry = max_entry.max(entry.abs());
                        loewner[(row, col)] = entry;
                    }
                }
                loewner_weights(loewner, max_entry)?
            };

            let candidate = Self {
                support_z,
                support_f,
                weights,
            };
            // Measure residual over all sample nodes so zero-weight support drops are detected.
            let mut max_err = 0.0_f64;
            let mut best_next: Option<(usize, f64)> = None;
            for i in 0..n {
                let val = candidate.eval_f64(z[i]);
                let err = if val.is_finite() {
                    (f[i] - val).abs()
                } else {
                    f64::INFINITY
                };
                if err > max_err {
                    max_err = err;
                }
                if !is_support[i]
                    && best_next.is_none_or(|(prev_i, prev_e)| {
                        err.total_cmp(&prev_e).then_with(|| prev_i.cmp(&i)).is_gt()
                    })
                {
                    best_next = Some((i, err));
                }
            }
            if max_err.is_finite() && max_err <= threshold {
                return Ok(candidate);
            }
            if max_err.is_finite() && best.as_ref().is_none_or(|(be, _)| max_err < *be) {
                best = Some((max_err, candidate));
            }
            if support_idx.len() >= m_limit {
                break;
            }
            let Some((next_i, _)) = best_next else {
                break;
            };
            support_idx.push(next_i);
            is_support[next_i] = true;
        }

        // Full-node polynomial interpolation can oscillate between samples.
        // Keep a valid AAA fit on large grids.
        if m_limit == n && (n <= 12 || best.is_none()) {
            let mut signs = vec![1.0_f64; n];
            let mut log_w = vec![0.0_f64; n];
            let mut max_log_w = f64::NEG_INFINITY;
            for i in 0..n {
                let mut sign = 1.0_f64;
                let mut sum_log = 0.0_f64;
                for j in 0..n {
                    if i != j {
                        let diff = z[i] - z[j];
                        let (signed_diff, log_abs_diff) = if diff.is_finite() {
                            (diff, diff.abs().ln())
                        } else {
                            let half_diff = 0.5 * z[i] - 0.5 * z[j];
                            (half_diff, half_diff.abs().ln() + std::f64::consts::LN_2)
                        };
                        if signed_diff < 0.0 {
                            sign = -sign;
                        }
                        sum_log += log_abs_diff;
                    }
                }
                signs[i] = sign;
                log_w[i] = -sum_log;
                max_log_w = max_log_w.max(log_w[i]);
            }
            let weights: Vec<f64> = (0..n)
                .map(|i| signs[i] * (log_w[i] - max_log_w).exp())
                .collect();
            if weights.iter().all(|w| w.is_finite()) && weights.iter().any(|&w| w != 0.0) {
                let lag_candidate = Self {
                    support_z: z.to_vec(),
                    support_f: f.to_vec(),
                    weights,
                };
                let lag_err = (0..n)
                    .map(|i| {
                        let val = lag_candidate.eval_f64(z[i]);
                        if val.is_finite() {
                            (f[i] - val).abs()
                        } else {
                            f64::INFINITY
                        }
                    })
                    .fold(0.0_f64, f64::max);
                if lag_err.is_finite() && best.as_ref().is_none_or(|(be, _)| lag_err < *be) {
                    return Ok(lag_candidate);
                }
            }
        }

        best.map(|(_, approx)| approx)
            .ok_or(MvnExpmAaaError::ConvergenceFailed)
    }
    pub fn new(z: &[f64], f: &[f64]) -> Result<Self, MvnExpmAaaError> {
        Self::fit(z, f, 1e-12, z.len().saturating_sub(1))
    }
    pub fn evaluate<T: Real + 'static>(&self, x: T) -> T {
        let n = self
            .support_z
            .len()
            .min(self.support_f.len())
            .min(self.weights.len());
        if n == 0 {
            return T::zero();
        }
        let w_shift = weight_norm_shift(&self.weights[..n]);
        let weight_at = |i: usize| scalbn(self.weights[i], w_shift);
        let xv = x.val();
        let dist_key = |z_i: f64| -> (bool, f64) {
            let d = (xv - z_i).abs();
            if d.is_finite() {
                (false, d)
            } else {
                (true, (0.5 * xv - 0.5 * z_i).abs())
            }
        };
        let extreme = |v: f64| v != 0. && !(1e-64..=1e64).contains(&v.abs());
        let mut wide = extreme(xv);
        let mut nearest_active: Option<(usize, (bool, f64))> = None;
        let mut constant = true;
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        let mut nearest_any = (0usize, dist_key(self.support_z[0]));
        for (i, &z_i) in self.support_z.iter().enumerate().take(n) {
            let d = dist_key(z_i);
            if d < nearest_any.1 {
                nearest_any = (i, d);
            }
            let w = weight_at(i);
            if w != 0.0 {
                wide |= extreme(w) || extreme(z_i) || extreme(self.support_f[i]) || extreme(d.1);
                lo = lo.min(z_i);
                hi = hi.max(z_i);
                if let Some((k, _)) = nearest_active {
                    constant &= self.support_f[i] == self.support_f[k];
                }
                if nearest_active.is_none_or(|(_, best)| d < best) {
                    nearest_active = Some((i, d));
                }
            }
        }
        let (nearest_k, (dist_inf, min_dist)) = nearest_active.unwrap_or(nearest_any);
        if constant || (min_dist == 0. && !x.has_nonzero_derivative_lanes()) {
            let base = T::from_f64(self.support_f[nearest_k]);
            return if x.all_lanes_finite() {
                base
            } else {
                base + x * 0.0
            };
        }
        let zk = self.support_z[nearest_k];
        let distant = min_dist > hi - lo;
        if (wide || distant) && xv.is_finite() {
            return self.evaluate_scaled(x, n, if distant { zk } else { xv });
        }
        if !dist_inf && (min_dist == 0.0 || min_dist < 1e-7 * (1.0 + zk.abs())) {
            let fk = self.support_f[nearest_k];
            let wk = weight_at(nearest_k);
            let dx_k = x - zk;
            let mut num = T::zero();
            let mut den_extra = T::zero();
            for j in 0..n {
                let wj = weight_at(j);
                if j == nearest_k || wj == 0.0 {
                    continue;
                }
                let rj = dx_k / (x - self.support_z[j]) * wj;
                num += rj * (self.support_f[j] - fk);
                den_extra += rj;
            }
            return T::from_f64(fk) + num / (T::from_f64(wk) + den_extra);
        }
        let mut num = T::zero();
        let mut den = T::zero();
        for i in 0..n {
            let wi = weight_at(i);
            if wi == 0.0 {
                continue;
            }
            let q = T::from_f64(wi) / (x - self.support_z[i]);
            num += q * self.support_f[i];
            den += q;
        }
        num / den
    }

    // Clear the barycentric denominators one factor at a time (AAA,
    // eqs. 2.1–2.3). Far from the grid, cancel the leading coefficients
    // before introducing x. Nearby we need only the local Taylor terms.
    fn evaluate_scaled<T: Real>(&self, x: T, n: usize, center: f64) -> T {
        type W = ScaledJetCoeff;
        let w = W::from_f64;
        let terms = if T::has_nested_derivatives() { 4 } else { 3 };
        let size = if center == x.val() {
            terms
        } else {
            n.max(terms)
        };
        // [numerator, denominator, nodal product] by ascending degree.
        let mut poly = vec![[W::ZERO; 3]; size];
        poly[0][2] = w(1.);
        for i in 0..n {
            if self.weights[i] == 0. {
                continue;
            }
            let dz = w(center) - w(self.support_z[i]);
            for j in (0..size.min(i + 2)).rev() {
                let [a, b, p] = poly[j];
                let [u, v, r] = if j == 0 { [W::ZERO; 3] } else { poly[j - 1] };
                let t = p * self.weights[i];
                poly[j] = [
                    a * dz + u + t * self.support_f[i],
                    b * dz + v + t,
                    p * dz + r,
                ];
            }
        }
        if center != x.val() {
            // Repeated Horner evaluation shifts the expansion to x.
            let dx = w(x.val()) - w(center);
            for k in 0..terms {
                for j in (k..size - 1).rev() {
                    for i in 0..2 {
                        poly[j][i] = poly[j][i] + poly[j + 1][i] * dx;
                    }
                }
            }
        }
        let mut q = [W::ZERO; 4];
        for k in 0..terms {
            let mut a = poly[k][0];
            for j in 1..=k {
                a = a - poly[j][1] * q[k - j];
            }
            q[k] = a / poly[0][1];
        }
        let value = T::lift_jet2_fn(&[x], q[0].to_f64(), |_| q[1], |_, _| q[2] * 2.);
        if T::has_nested_derivatives() && !q[3].is_zero() {
            value + T::sum_products(&[(q[3], [x - x.val(); 3])])
        } else {
            value
        }
    }

    pub fn eval_f64(&self, x: f64) -> f64 {
        self.evaluate(x).val()
    }
}
pub fn aaa_rational_approximation(
    z: &[f64],
    f: &[f64],
    tol: f64,
    max_degree: usize,
) -> Result<AaaRationalApproximant, MvnExpmAaaError> {
    AaaRationalApproximant::fit(z, f, tol, max_degree)
}
