//! Hierarchical risk parity, NCO, eigen risk parity, and covariance shrinkage/denoising.

use super::markowitz_and_risk_budgeting::{
    AllocationError, invert_with_solver, invm, solve_dense_alloc, solve_linear_generic,
};
use ql_ad::{Real, TapeScope};

#[derive(Clone, Debug, PartialEq)]
pub struct HierarchicalRiskParityResult<T: Real> {
    pub weights: Vec<T>,
    pub seriated_order: Vec<usize>,
}

fn hrp_validate<T: Real>(cov: &[Vec<T>]) -> Result<(), AllocationError> {
    let n = cov.len();
    if n == 0
        || cov.iter().any(|r| r.len() != n)
        || cov.iter().flatten().any(|x| !x.val().is_finite())
    {
        return Err(AllocationError::InvalidDimensions);
    }
    let sd: Vec<f64> = (0..n).map(|i| cov[i][i].val().sqrt()).collect();
    for i in 0..n {
        if cov[i][i].val() <= 0.0 {
            return Err(AllocationError::SingularCovariance);
        }
        for j in (i + 1)..n {
            if (cov[i][j].val() - cov[j][i].val()).abs() > 1e-10 {
                return Err(AllocationError::InvalidDimensions);
            }
            let corr = (cov[i][j].val() / sd[i]) / sd[j];
            if !corr.is_finite() || corr.abs() > 1.0 + 1e-8 {
                return Err(AllocationError::InvalidDimensions);
            }
        }
    }
    Ok(())
}

pub(crate) fn correlation_profile_distances<T: Real>(cov: &[Vec<T>]) -> Vec<Vec<f64>> {
    let n = cov.len();
    let sd: Vec<f64> = (0..n).map(|i| cov[i][i].val().max(0.0).sqrt()).collect();
    let mut raw_d = vec![vec![0.0_f64; n]; n];
    for i in 0..n {
        for j in (i + 1)..n {
            let corr = if sd[i] > 0.0 && sd[j] > 0.0 {
                ((cov[i][j].val() / sd[i]) / sd[j]).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let d = (0.5 * (1.0 - corr)).max(0.0).sqrt();
            raw_d[i][j] = d;
            raw_d[j][i] = d;
        }
    }
    let mut euclid_d = vec![vec![0.0_f64; n]; n];
    for i in 0..n {
        for j in (i + 1)..n {
            let d = (0..n)
                .map(|k| {
                    let diff = raw_d[i][k] - raw_d[j][k];
                    diff * diff
                })
                .sum::<f64>()
                .sqrt();
            euclid_d[i][j] = d;
            euclid_d[j][i] = d;
        }
    }
    euclid_d
}

pub fn try_hierarchical_risk_parity<T: Real>(
    cov: &[Vec<T>],
) -> Result<HierarchicalRiskParityResult<T>, AllocationError> {
    TapeScope::rollback_on_err(|| {
        hrp_validate(cov)?;
        let n = cov.len();
        let euclid_d = correlation_profile_distances(cov);
        let mut clusters: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
        let dist = |a: &[usize], b: &[usize]| {
            let mut out = f64::INFINITY;
            for &i in a {
                for &j in b {
                    out = out.min(euclid_d[i][j]);
                }
            }
            out
        };
        while clusters.len() > 1 {
            let mut best = (0usize, 1usize, f64::INFINITY);
            for i in 0..clusters.len() {
                for j in i + 1..clusters.len() {
                    let d = dist(&clusters[i], &clusters[j]);
                    if d < best.2 {
                        best = (i, j, d);
                    }
                }
            }
            let right = clusters.remove(best.1);
            let mut left = clusters.remove(best.0);
            left.extend(right);
            clusters.push(left);
        }
        let order = clusters.pop().unwrap_or_default();
        let seriated_order = order.clone();
        let diag_scale = (0..n).map(|i| cov[i][i].val()).fold(0.0_f64, f64::max);
        let mut weights = vec![T::one(); n];
        let mut active = vec![order];
        while let Some(l) = active.pop() {
            if l.len() < 2 {
                continue;
            }
            let m = l.len() / 2;
            let (a, b) = (l[..m].to_vec(), l[m..].to_vec());
            let variance = |c: &[usize]| {
                let mut inv = T::zero();
                for &i in c {
                    inv += T::from_f64(diag_scale) / cov[i][i];
                }
                let mut v = T::zero();
                for &i in c {
                    let w_i = (T::from_f64(diag_scale) / cov[i][i]) / inv;
                    for &j in c {
                        let w_j = (T::from_f64(diag_scale) / cov[j][j]) / inv;
                        v += w_i * (cov[i][j] / diag_scale) * w_j;
                    }
                }
                v
            };
            let va = variance(&a);
            let vb = variance(&b);
            let den = va + vb;
            let (alpha_a, alpha_b) = if den.val() > 0.0 {
                (vb / den, va / den)
            } else {
                (T::from_f64(0.5), T::from_f64(0.5))
            };
            for &i in &a {
                weights[i] *= alpha_a;
            }
            for &i in &b {
                weights[i] *= alpha_b;
            }
            active.push(a);
            active.push(b);
        }
        let sum = weights.iter().copied().fold(T::zero(), |x, y| x + y);
        if sum.val() > 0.0 {
            for w in &mut weights {
                *w /= sum;
            }
        }
        Ok(HierarchicalRiskParityResult {
            weights,
            seriated_order,
        })
    })
}

pub fn hierarchical_risk_parity_weights<T: Real>(cov: &[Vec<T>]) -> Vec<T> {
    try_hierarchical_risk_parity(cov)
        .expect("valid HRP covariance")
        .weights
}

#[derive(Clone, Debug, PartialEq)]
pub struct SchurHrpSpec<T: Real = f64> {
    pub covariance: Vec<Vec<T>>,
    pub gamma: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SchurHrpReport<T: Real> {
    pub weights: Vec<T>,
    pub portfolio_variance: T,
}

fn invert_spd_generic<T: Real>(mat: &[Vec<T>]) -> Result<Vec<Vec<T>>, AllocationError> {
    invert_with_solver(mat.len(), |rhs| solve_linear_generic(mat, rhs))
}

fn schur_bisect_weights<T: Real>(
    cov: &[Vec<T>],
    rhs: &[T],
    gamma: T,
) -> Result<Vec<T>, AllocationError> {
    let n = cov.len();
    if n == 0 || rhs.len() != n {
        return Err(AllocationError::InvalidDimensions);
    }
    if n == 1 {
        return Ok(vec![T::one()]);
    }
    let n1 = n / 2;
    let n2 = n - n1;
    let mut a = vec![vec![T::zero(); n1]; n1];
    let mut b = vec![vec![T::zero(); n2]; n1];
    let mut c = vec![vec![T::zero(); n1]; n2];
    let mut d = vec![vec![T::zero(); n2]; n2];
    for i in 0..n1 {
        for j in 0..n1 {
            a[i][j] = cov[i][j];
        }
        for j in 0..n2 {
            b[i][j] = cov[i][n1 + j];
            c[j][i] = cov[n1 + j][i];
        }
    }
    for i in 0..n2 {
        for j in 0..n2 {
            d[i][j] = cov[n1 + i][n1 + j];
        }
    }

    let a_inv = invert_spd_generic(&a)?;
    let d_inv = invert_spd_generic(&d)?;

    let mut bd_inv = vec![vec![T::zero(); n2]; n1];
    for i in 0..n1 {
        for j in 0..n2 {
            for k in 0..n2 {
                bd_inv[i][j] += b[i][k] * d_inv[k][j];
            }
        }
    }
    let mut a_c = a;
    let mut rhs_a = vec![T::zero(); n1];
    for i in 0..n1 {
        let mut bd_r = T::zero();
        for k in 0..n2 {
            bd_r += bd_inv[i][k] * rhs[n1 + k];
        }
        rhs_a[i] = (rhs[i] - gamma * bd_r).max_val(T::from_f64(1e-4));
        for j in 0..n1 {
            let mut bdc_ij = T::zero();
            for k in 0..n2 {
                bdc_ij += bd_inv[i][k] * c[k][j];
            }
            a_c[i][j] -= gamma * bdc_ij;
        }
    }

    // Compute C A^{-1} B and C A^{-1} 1_{n1}
    let mut ca_inv = vec![vec![T::zero(); n1]; n2];
    for i in 0..n2 {
        for j in 0..n1 {
            for k in 0..n1 {
                ca_inv[i][j] += c[i][k] * a_inv[k][j];
            }
        }
    }
    let mut d_c = d;
    let mut rhs_d = vec![T::zero(); n2];
    for i in 0..n2 {
        let mut ca_r = T::zero();
        for k in 0..n1 {
            ca_r += ca_inv[i][k] * rhs[k];
        }
        rhs_d[i] = (rhs[n1 + i] - gamma * ca_r).max_val(T::from_f64(1e-4));
        for j in 0..n2 {
            let mut cab_ij = T::zero();
            for k in 0..n1 {
                cab_ij += ca_inv[i][k] * b[k][j];
            }
            d_c[i][j] -= gamma * cab_ij;
        }
    }

    let w_a = schur_bisect_weights(&a_c, &rhs_a, gamma)?;
    let w_d = schur_bisect_weights(&d_c, &rhs_d, gamma)?;
    let mut quad_a = T::zero();
    let mut dot_ra = T::zero();
    for i in 0..n1 {
        dot_ra += w_a[i] * rhs_a[i];
        for j in 0..n1 {
            quad_a += w_a[i] * a_c[i][j] * w_a[j];
        }
    }
    let mut quad_d = T::zero();
    let mut dot_rd = T::zero();
    for i in 0..n2 {
        dot_rd += w_d[i] * rhs_d[i];
        for j in 0..n2 {
            quad_d += w_d[i] * d_c[i][j] * w_d[j];
        }
    }
    let nu_a = quad_a / dot_ra.max_val(T::from_f64(1e-16));
    let nu_d = quad_d / dot_rd.max_val(T::from_f64(1e-16));
    let alpha_a = nu_d / (nu_a + nu_d).max_val(T::from_f64(1e-16));
    let mut out = Vec::with_capacity(n);
    for x in w_a {
        out.push(alpha_a * x);
    }
    for x in w_d {
        out.push((T::one() - alpha_a) * x);
    }
    Ok(out)
}

pub fn try_schur_complementary_hrp<T: Real>(
    spec: &SchurHrpSpec<T>,
) -> Result<SchurHrpReport<T>, AllocationError> {
    TapeScope::rollback_on_err(|| {
        let n = spec.covariance.len();
        if n == 0 || spec.covariance.iter().any(|r| r.len() != n) {
            return Err(AllocationError::InvalidDimensions);
        }
        let g = spec.gamma.max_val(T::zero()).min_val(T::one());
        let ones = vec![T::one(); n];
        let weights = schur_bisect_weights(&spec.covariance, &ones, g)?;
        let mut port_var = T::zero();
        for i in 0..n {
            for j in 0..n {
                port_var += weights[i] * spec.covariance[i][j] * weights[j];
            }
        }
        Ok(SchurHrpReport {
            weights,
            portfolio_variance: port_var,
        })
    })
}

pub fn schur_complementary_hrp<T: Real>(spec: &SchurHrpSpec<T>) -> SchurHrpReport<T> {
    try_schur_complementary_hrp(spec).expect("valid Schur-HRP covariance")
}

#[derive(Clone, Debug, PartialEq)]
pub struct NestedClusteredOptimizationSpec<T: Real = f64> {
    pub covariance: Vec<Vec<T>>,
    pub expected_returns: Option<Vec<T>>,
    pub risk_aversion: T,
    pub num_clusters: usize,
}

pub fn try_nested_clustered_optimization_weights<T: Real>(
    s: &NestedClusteredOptimizationSpec<T>,
) -> Result<Vec<T>, AllocationError> {
    TapeScope::rollback_on_err(|| try_nested_clustered_optimization_weights_inner(s))
}

fn try_nested_clustered_optimization_weights_inner<T: Real>(
    s: &NestedClusteredOptimizationSpec<T>,
) -> Result<Vec<T>, AllocationError> {
    let n = s.covariance.len();
    if n == 0
        || s.covariance.iter().any(|r| r.len() != n)
        || s.num_clusters == 0
        || s.num_clusters > n
        || s.covariance.iter().flatten().any(|x| !x.val().is_finite())
    {
        return Err(AllocationError::InvalidDimensions);
    }
    if let Some(mu) = &s.expected_returns
        && (mu.len() != n || mu.iter().any(|x| !x.val().is_finite()))
    {
        return Err(AllocationError::InvalidDimensions);
    }
    let mut sd = vec![0.0; n];
    for i in 0..n {
        if s.covariance[i][i].val() <= 0.0 {
            return Err(AllocationError::SingularCovariance);
        }
        sd[i] = s.covariance[i][i].val().sqrt();
        for j in i + 1..n {
            if (s.covariance[i][j].val() - s.covariance[j][i].val()).abs() > 1e-10 {
                return Err(AllocationError::SingularCovariance);
            }
        }
    }
    let k = s.num_clusters;
    let mut clusters: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    while clusters.len() > k {
        let (mut ba, mut bb, mut bd) = (0, 1, f64::INFINITY);
        for a in 0..clusters.len() {
            for b in a + 1..clusters.len() {
                let mut d = f64::INFINITY;
                for &i in &clusters[a] {
                    for &j in &clusters[b] {
                        d = d.min(
                            (0.5 * (1.0
                                - (s.covariance[i][j].val() / (sd[i] * sd[j])).clamp(-1.0, 1.0)))
                            .max(0.0)
                            .sqrt(),
                        );
                    }
                }
                if d < bd {
                    (ba, bb, bd) = (a, b, d);
                }
            }
        }
        let right = clusters.remove(bb);
        clusters[ba].extend(right);
    }
    let gamma = s.risk_aversion.max_val(T::from_f64(1e-12));
    let mut local = vec![vec![T::zero(); n]; k];
    for (ci, cl) in clusters.iter().enumerate() {
        let m = cl.len();
        let mut sub = vec![vec![T::zero(); m]; m];
        let mut rhs = vec![T::one(); m];
        for (a, &i) in cl.iter().enumerate() {
            if let Some(mu) = &s.expected_returns {
                rhs[a] = T::one() + mu[i] / gamma;
            }
            for (b, &j) in cl.iter().enumerate() {
                sub[a][b] = s.covariance[i][j];
            }
        }
        let x = solve_linear_generic(&sub, &rhs)?;
        let z = x.iter().fold(T::zero(), |a, b| a + *b);
        if z.val().abs() < 1e-14 {
            return Err(AllocationError::SingularCovariance);
        }
        for (a, &i) in cl.iter().enumerate() {
            local[ci][i] = x[a] / z;
        }
    }
    let mut red = vec![vec![T::zero(); k]; k];
    let mut rhs = vec![T::one(); k];
    for a in 0..k {
        if let Some(mu) = &s.expected_returns {
            let mut cm = T::zero();
            for &i in &clusters[a] {
                cm += local[a][i] * mu[i];
            }
            rhs[a] = T::one() + cm / gamma;
        }
        for b in a..k {
            for &i in &clusters[a] {
                for &j in &clusters[b] {
                    red[a][b] += local[a][i] * s.covariance[i][j] * local[b][j];
                }
            }
            red[b][a] = red[a][b];
        }
    }
    let om = solve_linear_generic(&red, &rhs)?;
    let z = om.iter().fold(T::zero(), |a, b| a + *b);
    if z.val().abs() < 1e-14 {
        return Err(AllocationError::SingularCovariance);
    }
    let mut out = vec![T::zero(); n];
    for (ci, cl) in clusters.iter().enumerate() {
        for &i in cl {
            out[i] = om[ci] / z * local[ci][i];
        }
    }
    Ok(out)
}

pub fn nested_clustered_optimization_weights<T: Real>(
    s: &NestedClusteredOptimizationSpec<T>,
) -> Vec<T> {
    try_nested_clustered_optimization_weights(s).expect("valid NCO inputs")
}

#[derive(Clone, Debug, PartialEq)]
pub struct LopezDePradoNcoDenoisedSpec<T: Real = f64> {
    pub covariance: Vec<Vec<T>>,
    pub expected_returns: Vec<T>,
    pub sample_ratio_q: T,
    pub denoising_alpha: T,
    pub num_clusters: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LopezDePradoNcoDenoisedReport<T: Real = f64> {
    pub marchenko_pastur_lambda_max: T,
    pub num_signal_eigenvalues: usize,
    pub raw_condition_number: T,
    pub denoised_condition_number: T,
    pub denoised_covariance: Vec<Vec<T>>,
    pub detoned_correlation_matrix: Vec<Vec<T>>,
    pub intra_cluster_weights: Vec<T>,
    pub inter_cluster_allocations: Vec<T>,
    pub nco_optimal_weights: Vec<T>,
    pub standard_markowitz_weights: Vec<T>,
    pub nco_portfolio_volatility: T,
}

pub fn solve_lopez_de_prado_denoised_nco_allocation<T: Real>(
    s: &LopezDePradoNcoDenoisedSpec<T>,
) -> LopezDePradoNcoDenoisedReport<T> {
    let n = s.covariance.len();
    if n == 0 || s.covariance.iter().any(|row| row.len() < n) || s.expected_returns.len() < n {
        return LopezDePradoNcoDenoisedReport {
            marchenko_pastur_lambda_max: T::zero(),
            num_signal_eigenvalues: 0,
            raw_condition_number: T::zero(),
            denoised_condition_number: T::zero(),
            denoised_covariance: Vec::new(),
            detoned_correlation_matrix: Vec::new(),
            intra_cluster_weights: Vec::new(),
            inter_cluster_allocations: Vec::new(),
            nco_optimal_weights: Vec::new(),
            standard_markowitz_weights: Vec::new(),
            nco_portfolio_volatility: T::zero(),
        };
    }
    let mut vol = vec![T::zero(); n];
    let mut corr = vec![vec![T::zero(); n]; n];
    for i in 0..n {
        vol[i] = s.covariance[i][i].max_val(T::from_f64(1e-12)).sqrt();
    }
    for i in 0..n {
        for j in 0..n {
            corr[i][j] = s.covariance[i][j] / (vol[i] * vol[j]);
        }
    }
    let (eig, vecs) = jacobi_eigen_spd(&corr);
    let q = s.sample_ratio_q.max_val(T::from_f64(1.01));
    let lmax = (T::one() + (T::one() / q).sqrt()).powf(2.0);
    let sig = eig.iter().filter(|x| x.val() > lmax.val()).count();
    let noise = eig
        .iter()
        .filter(|x| x.val() <= lmax.val())
        .copied()
        .fold(T::zero(), |a, v| a + v)
        / T::from_f64((n - sig).max(1) as f64);
    let alpha = s.denoising_alpha.max_val(T::zero()).min_val(T::one());
    let mut deig = eig.clone();
    for i in sig..n {
        deig[i] = alpha * eig[i] + (T::one() - alpha) * noise;
    }
    let mut dc = vec![vec![T::zero(); n]; n];
    for i in 0..n {
        for j in i..n {
            let mut value = T::zero();
            for k in 0..n {
                value += vecs[i][k] * deig[k] * vecs[j][k];
            }
            dc[i][j] = value;
            dc[j][i] = value;
        }
    }
    let dc_diag: Vec<T> = (0..n)
        .map(|i| dc[i][i].max_val(T::from_f64(1e-12)).sqrt())
        .collect();
    for i in 0..n {
        for j in 0..n {
            dc[i][j] /= dc_diag[i] * dc_diag[j];
        }
    }
    let mut ds = vec![vec![T::zero(); n]; n];
    for i in 0..n {
        for j in 0..n {
            ds[i][j] = vol[i] * vol[j] * dc[i][j];
        }
    }
    let rawc = eig[0] / eig[n - 1].max_val(T::from_f64(1e-12));
    let cond = deig[0] / deig[n - 1].max_val(T::from_f64(1e-12));
    let mut det = dc.clone();
    for i in 0..n {
        for j in 0..n {
            det[i][j] -= deig[0] * vecs[i][0] * vecs[j][0];
        }
    }
    let det_diag: Vec<T> = (0..n)
        .map(|i| det[i][i].abs().max_val(T::from_f64(1e-12)).sqrt())
        .collect();
    for i in 0..n {
        for j in 0..n {
            det[i][j] /= det_diag[i] * det_diag[j];
        }
    }
    let mut mark_a = s.covariance.clone();
    for (i, row) in mark_a.iter_mut().enumerate().take(n) {
        row[i] += T::from_f64(1e-8);
    }
    let zraw = solve_dense_alloc(&mark_a, &s.expected_returns);
    let zsum = zraw.iter().copied().fold(T::zero(), |a, v| a + v);
    let zden = if zsum.abs().val() < 1e-12 {
        T::from_f64(1e-12)
    } else {
        zsum
    };
    let mw: Vec<T> = zraw.iter().map(|v| *v / zden).collect();
    let k = s.num_clusters.clamp(1, n);
    let mut intra = vec![T::zero(); n];
    let ranges: Vec<(usize, usize)> = (0..k).map(|c| (c * n / k, (c + 1) * n / k)).collect();
    for &(lo, hi) in &ranges {
        let sz = hi - lo;
        let mut sub = vec![vec![T::zero(); sz]; sz];
        let mut mu = vec![T::zero(); sz];
        for i in 0..sz {
            mu[i] = s.expected_returns[lo + i];
            for j in 0..sz {
                sub[i][j] = ds[lo + i][lo + j];
            }
            sub[i][i] += T::from_f64(1e-8);
        }
        let u = solve_dense_alloc(&sub, &mu);
        let us = u.iter().copied().fold(T::zero(), |a, v| a + v);
        let ud = if us.abs().val() < 1e-12 {
            T::from_f64(1e-12)
        } else {
            us
        };
        for i in 0..sz {
            intra[lo + i] = u[i] / ud;
        }
    }
    let mut omega = vec![vec![T::zero(); k]; k];
    for aidx in 0..k {
        let (alo, ahi) = ranges[aidx];
        for bidx in aidx..k {
            let (blo, bhi) = ranges[bidx];
            let mut value = T::zero();
            for i in alo..ahi {
                for j in blo..bhi {
                    value += intra[i] * ds[i][j] * intra[j];
                }
            }
            omega[aidx][bidx] = value;
            omega[bidx][aidx] = value;
        }
    }
    for (i, row) in omega.iter_mut().enumerate().take(k) {
        row[i] += T::from_f64(1e-8);
    }
    let c_rhs = vec![T::one(); k];
    let eraw = solve_dense_alloc(&omega, &c_rhs);
    let esum = eraw.iter().copied().fold(T::zero(), |a, v| a + v);
    let eden = if esum.abs().val() < 1e-12 {
        T::from_f64(1e-12)
    } else {
        esum
    };
    let eta: Vec<T> = eraw.iter().map(|v| *v / eden).collect();
    let mut w = vec![T::zero(); n];
    for (c, &(lo, hi)) in ranges.iter().enumerate() {
        for i in lo..hi {
            w[i] = eta[c] * intra[i];
        }
    }
    let mut pv = T::zero();
    for i in 0..n {
        for j in 0..n {
            pv += w[i] * ds[i][j] * w[j];
        }
    }
    LopezDePradoNcoDenoisedReport {
        marchenko_pastur_lambda_max: lmax,
        num_signal_eigenvalues: sig,
        raw_condition_number: rawc,
        denoised_condition_number: cond.min_val(rawc),
        denoised_covariance: ds,
        detoned_correlation_matrix: det,
        intra_cluster_weights: intra,
        inter_cluster_allocations: eta,
        nco_optimal_weights: w,
        standard_markowitz_weights: mw,
        nco_portfolio_volatility: pv.max_val(T::zero()).sqrt(),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct FactorEigenRiskParitySpec<T: Real = f64> {
    pub covariance: Vec<Vec<T>>,
    pub factor_risk_budgets: Vec<T>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FactorEigenRiskParityReport<T: Real = f64> {
    pub weights: Vec<T>,
    pub eigenvalues: Vec<T>,
    pub factor_exposures: Vec<T>,
    pub factor_variance_shares: Vec<T>,
    pub effective_number_of_pca_bets: T,
    pub equal_weight_pca_enb: T,
    pub portfolio_volatility: T,
}

#[inline]
fn jacobi_rotate_pair<T: Real>(a: &mut [Vec<T>], v: &mut [Vec<T>], p: usize, q: usize) {
    let n = a.len();
    let apq = a[p][q];
    let diff = a[q][q] - a[p][p];
    let t = if diff.val().abs() > 1e-14 && 2.0 * apq.val().abs() <= diff.val().abs() {
        let u = (apq * 2.0) / diff;
        u / (T::one() + (T::one() + u * u).sqrt())
    } else {
        let tau = diff / (apq * 2.0);
        if tau.val() >= 0.0 {
            T::one() / (tau + (T::one() + tau * tau).sqrt())
        } else {
            -T::one() / (-tau + (T::one() + tau * tau).sqrt())
        }
    };
    let c = T::one() / (T::one() + t * t).sqrt();
    let s = t * c;

    let app = a[p][p] - t * apq;
    let aqq = a[q][q] + t * apq;
    a[p][p] = app;
    a[q][q] = aqq;
    a[p][q] = T::zero();
    a[q][p] = T::zero();

    for k in 0..n {
        if k != p && k != q {
            let akp = a[k][p];
            let akq = a[k][q];
            a[k][p] = c * akp - s * akq;
            a[p][k] = a[k][p];
            a[k][q] = s * akp + c * akq;
            a[q][k] = a[k][q];
        }
        let vkp = v[k][p];
        let vkq = v[k][q];
        v[k][p] = c * vkp - s * vkq;
        v[k][q] = s * vkp + c * vkq;
    }
}

fn jacobi_ad_polish<T: Real>(a: &mut [Vec<T>], v: &mut [Vec<T>]) {
    let n = a.len();
    let ad_sweeps = if T::needs_second_order() { 2 } else { 1 };
    for _ in 0..ad_sweeps {
        let mut rotated = false;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p][q];
                let diff_abs = (a[q][q].val() - a[p][p].val()).abs();
                if apq.val().abs() >= 1e-15
                    || (apq.has_nonzero_derivative_lanes() && diff_abs > 1e-14)
                {
                    jacobi_rotate_pair(a, v, p, q);
                    rotated = true;
                }
            }
        }
        if !rotated {
            break;
        }
    }
}

fn jacobi_eigen_spd<T: Real>(a_in: &[Vec<T>]) -> (Vec<T>, Vec<Vec<T>>) {
    let n = a_in.len();
    let mut a = a_in.to_vec();
    let mut v = vec![vec![T::zero(); n]; n];
    for (i, row) in v.iter_mut().enumerate().take(n) {
        row[i] = T::one();
    }
    for _sweep in 0..24 {
        let mut off_norm = 0.0_f64;
        for (p, row) in a.iter().enumerate().take(n) {
            for value in row.iter().take(n).skip(p + 1) {
                off_norm += value.val() * value.val();
            }
        }
        if off_norm.sqrt() < 1e-14 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p][q];
                let diff_abs = (a[q][q].val() - a[p][p].val()).abs();
                if apq.val().abs() < 1e-15
                    && (!apq.has_nonzero_derivative_lanes() || diff_abs <= 1e-14)
                {
                    continue;
                }
                jacobi_rotate_pair(&mut a, &mut v, p, q);
            }
        }
    }
    jacobi_ad_polish(&mut a, &mut v);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[j][j].val().total_cmp(&a[i][i].val()));
    let mut evals = Vec::with_capacity(n);
    let mut evecs = vec![vec![T::zero(); n]; n];
    for (col_out, &col_in) in order.iter().enumerate() {
        evals.push(a[col_in][col_in].max_val(T::from_f64(1e-12)));
        let mut col_sum = T::zero();
        for row in v.iter().take(n) {
            col_sum += row[col_in];
        }
        let orient = if col_sum.val() >= 0.0 {
            T::one()
        } else {
            -T::one()
        };
        for (row_out, row_in) in evecs.iter_mut().zip(v.iter()).take(n) {
            row_out[col_out] = row_in[col_in] * orient;
        }
    }
    (evals, evecs)
}

/// Roncalli (2013) / Lohre-Opfer-Schiereck (2012) Principal Component Risk Parity
/// (Eigen-Portfolio Factor Risk Budgeting) with Meucci (2009) PCA Diversification Entropy.
pub fn try_solve_principal_component_risk_parity<T: Real>(
    spec: &FactorEigenRiskParitySpec<T>,
) -> Result<FactorEigenRiskParityReport<T>, AllocationError> {
    TapeScope::rollback_on_err(|| {
        let n = spec.covariance.len();
        if n == 0
            || spec.factor_risk_budgets.len() != n
            || spec.covariance.iter().any(|r| r.len() != n)
            || spec
                .factor_risk_budgets
                .iter()
                .any(|b| !b.val().is_finite() || b.val() <= 0.0)
        {
            return Err(AllocationError::InvalidDimensions);
        }
        let b_sum = spec
            .factor_risk_budgets
            .iter()
            .fold(T::zero(), |acc, &b| acc + b)
            .max_val(T::from_f64(1e-12));
        let budgets: Vec<T> = spec
            .factor_risk_budgets
            .iter()
            .map(|&b| b / b_sum)
            .collect();

        let (evals, evecs) = jacobi_eigen_spd(&spec.covariance);

        // Closed-form eigen-factor risk budgeting exposures w_tilde_k = sqrt(b_k / lambda_k)
        let w_tilde_raw: Vec<T> = (0..n)
            .map(|k| (budgets[k] / evals[k]).max_val(T::from_f64(1e-14)).sqrt())
            .collect();
        let mut w_raw = vec![T::zero(); n];
        for i in 0..n {
            let mut s = T::zero();
            for k in 0..n {
                s += evecs[i][k] * w_tilde_raw[k];
            }
            w_raw[i] = s;
        }
        let raw_sum = w_raw.iter().fold(T::zero(), |acc, &x| acc + x);
        let weights: Vec<T> = if raw_sum.val().abs() > 1e-8 {
            w_raw.into_iter().map(|x| x / raw_sum).collect()
        } else {
            vec![T::from_f64(1.0 / n as f64); n]
        };

        let factor_exposures: Vec<T> = (0..n)
            .map(|k| (0..n).fold(T::zero(), |acc, i| acc + evecs[i][k] * weights[i]))
            .collect();
        let factor_vars: Vec<T> = (0..n)
            .map(|k| {
                (evals[k] * factor_exposures[k] * factor_exposures[k]).max_val(T::from_f64(1e-16))
            })
            .collect();
        let tot_var = factor_vars
            .iter()
            .fold(T::zero(), |acc, &v| acc + v)
            .max_val(T::from_f64(1e-14));
        let factor_variance_shares: Vec<T> = factor_vars.iter().map(|&v| v / tot_var).collect();
        let entropy = factor_variance_shares.iter().fold(T::zero(), |acc, &p| {
            acc - p * p.max_val(T::from_f64(1e-14)).ln()
        });
        let enb = entropy.exp();

        // Equal-weight portfolio PCA ENB for comparison
        let ew = T::from_f64(1.0 / n as f64);
        let ew_vars: Vec<T> = (0..n)
            .map(|k| {
                let exp_k = (0..n).fold(T::zero(), |acc, i| acc + evecs[i][k] * ew);
                (evals[k] * exp_k * exp_k).max_val(T::from_f64(1e-16))
            })
            .collect();
        let ew_tot = ew_vars
            .iter()
            .fold(T::zero(), |acc, &v| acc + v)
            .max_val(T::from_f64(1e-14));
        let ew_enb = ew_vars
            .iter()
            .map(|&v| v / ew_tot)
            .fold(T::zero(), |acc, p| {
                acc - p * p.max_val(T::from_f64(1e-14)).ln()
            })
            .exp();

        Ok(FactorEigenRiskParityReport {
            weights,
            eigenvalues: evals,
            factor_exposures,
            factor_variance_shares,
            effective_number_of_pca_bets: enb,
            equal_weight_pca_enb: ew_enb,
            portfolio_volatility: tot_var.sqrt(),
        })
    })
}

pub fn solve_principal_component_risk_parity<T: Real>(
    spec: &FactorEigenRiskParitySpec<T>,
) -> FactorEigenRiskParityReport<T> {
    try_solve_principal_component_risk_parity(spec)
        .expect("valid covariance matrix and factor risk budgets for PCRP")
}

#[derive(Clone, Debug, PartialEq)]
pub struct OasNonlinearShrinkageReport<T: Real> {
    pub oas_covariance: Vec<Vec<T>>,
    pub oas_shrinkage_intensity: T,
    pub nonlinear_shrunk_covariance: Vec<Vec<T>>,
}

pub fn try_oas_and_nonlinear_shrinkage_covariance<T: Real>(
    returns: &[Vec<T>],
) -> Result<OasNonlinearShrinkageReport<T>, AllocationError> {
    TapeScope::rollback_on_err(|| try_oas_and_nonlinear_shrinkage_covariance_inner(returns))
}

fn try_oas_and_nonlinear_shrinkage_covariance_inner<T: Real>(
    returns: &[Vec<T>],
) -> Result<OasNonlinearShrinkageReport<T>, AllocationError> {
    let n_obs = returns.len();
    if n_obs < 2 {
        return Err(AllocationError::InvalidDimensions);
    }
    let p = returns[0].len();
    if p == 0 || returns.iter().any(|r| r.len() != p) {
        return Err(AllocationError::InvalidDimensions);
    }
    let mut mean = vec![T::zero(); p];
    for row in returns {
        for j in 0..p {
            mean[j] += row[j];
        }
    }
    for value in &mut mean {
        *value /= T::from_f64(n_obs as f64);
    }
    let mut s = vec![vec![T::zero(); p]; p];
    let denom = (n_obs - 1) as f64;
    for row in returns {
        for i in 0..p {
            let di = row[i] - mean[i];
            for j in i..p {
                s[i][j] += di * (row[j] - mean[j]);
            }
        }
    }
    for i in 0..p {
        for j in i..p {
            s[i][j] /= T::from_f64(denom);
            s[j][i] = s[i][j];
        }
    }

    let mut tr_s = T::zero();
    let mut tr_s2 = T::zero();
    for i in 0..p {
        tr_s += s[i][i];
        for j in 0..p {
            tr_s2 += s[i][j] * s[j][i];
        }
    }
    let p_f = p as f64;
    let n_f = n_obs as f64;
    let num = tr_s2 * (1.0 - 2.0 / p_f) + tr_s * tr_s;
    let den = (tr_s2 - tr_s * tr_s / p_f).max_val(T::from_f64(1e-14)) * (n_f + 1.0 - 2.0 / p_f);
    let rho_oas = (num / den).max_val(T::zero()).min_val(T::one());
    let mu_target = tr_s / p_f;

    let mut oas_cov = vec![vec![T::zero(); p]; p];
    for i in 0..p {
        for j in 0..p {
            oas_cov[i][j] = s[i][j] * (T::one() - rho_oas);
            if i == j {
                oas_cov[i][j] += rho_oas * mu_target;
            }
        }
    }

    // Ledoit-Wolf (2012/2020) nonlinear spectral resolvent shrinkage:
    // S_NL = (1 - c_nl) * S + c_nl * mu_target * (S / mu_target + I)^{-1} * (1 + mu_target)
    let c = (p_f / n_f).min(0.95);
    let mut reg = vec![vec![T::zero(); p]; p];
    for i in 0..p {
        for j in 0..p {
            reg[i][j] = s[i][j] / mu_target.max_val(T::from_f64(1e-12));
            if i == j {
                reg[i][j] += T::one();
            }
        }
    }
    let reg_inv = invert_spd_generic(&reg)?;
    let mut nl_raw = vec![vec![T::zero(); p]; p];
    let mut tr_nl = T::zero();
    for i in 0..p {
        for j in 0..p {
            let diag_term = if i == j {
                mu_target * (2.0 * c)
            } else {
                T::zero()
            };
            nl_raw[i][j] =
                s[i][j] * (1.0 - c) + diag_term - reg_inv[i][j] * mu_target * (c * (2.0 - c));
        }
        tr_nl += nl_raw[i][i];
    }
    let scale_tr = tr_s / tr_nl.max_val(T::from_f64(1e-14));
    let mut nl_cov = vec![vec![T::zero(); p]; p];
    for i in 0..p {
        for j in 0..p {
            nl_cov[i][j] = (nl_raw[i][j] + nl_raw[j][i]) * 0.5 * scale_tr;
        }
    }

    Ok(OasNonlinearShrinkageReport {
        oas_covariance: oas_cov,
        oas_shrinkage_intensity: rho_oas,
        nonlinear_shrunk_covariance: nl_cov,
    })
}

pub fn oas_and_nonlinear_shrinkage_covariance<T: Real>(
    returns: &[Vec<T>],
) -> OasNonlinearShrinkageReport<T> {
    try_oas_and_nonlinear_shrinkage_covariance(returns).expect("valid return matrix for OAS")
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ShrinkageTarget {
    ScaledIdentity,
    ConstantVarianceIdentity,
    DiagonalVariance,
    ConstantCorrelation,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LedoitWolfResult<T: Real> {
    pub shrunk_covariance: Vec<Vec<T>>,
    pub sample_covariance: Vec<Vec<T>>,
    pub target_matrix: Vec<Vec<T>>,
    pub shrinkage_intensity: T,
}

pub fn ledoit_wolf_shrinkage<T: Real>(
    r: &[Vec<T>],
    target: ShrinkageTarget,
) -> Result<LedoitWolfResult<T>, AllocationError> {
    let n = r.len();
    if n < 2
        || r.iter().any(|x| {
            x.is_empty() || x.len() != r[0].len() || x.iter().any(|v| !v.val().is_finite())
        })
    {
        return Err(AllocationError::InvalidDimensions);
    }
    let p = r[0].len();
    let mean = (0..p)
        .map(|j| r.iter().map(|x| x[j]).fold(T::zero(), |a, z| a + z) / n as f64)
        .collect::<Vec<_>>();
    let s = (0..p)
        .map(|i| {
            (0..p)
                .map(|j| {
                    r.iter()
                        .map(|x| (x[i] - mean[i]) * (x[j] - mean[j]))
                        .fold(T::zero(), |a, z| a + z)
                        / n as f64
                })
                .collect()
        })
        .collect::<Vec<Vec<_>>>();
    let mut f = vec![vec![T::zero(); p]; p];
    match target {
        ShrinkageTarget::ScaledIdentity | ShrinkageTarget::ConstantVarianceIdentity => {
            let m = (0..p).map(|i| s[i][i]).fold(T::zero(), |a, z| a + z) / p as f64;
            for (i, row) in f.iter_mut().enumerate().take(p) {
                row[i] = m;
            }
        }
        ShrinkageTarget::DiagonalVariance => {
            for (i, row) in f.iter_mut().enumerate().take(p) {
                row[i] = s[i][i];
            }
        }
        ShrinkageTarget::ConstantCorrelation => {
            let mut c = T::zero();
            let mut cnt: f64 = 0.;
            for i in 0..p {
                for j in 0..i {
                    c += s[i][j] / (s[i][i] * s[j][j]).sqrt().max_val(T::from_f64(1e-12));
                    cnt += 1.;
                }
            }
            let c = c / cnt.max(1.);
            for i in 0..p {
                for j in 0..p {
                    f[i][j] = if i == j {
                        s[i][i]
                    } else {
                        c * (s[i][i] * s[j][j]).sqrt()
                    };
                }
            }
        }
    }
    // Ledoit--Wolf intensity: estimate the variance of the sample
    // covariance elementwise (pi-hat) and divide by the squared distance to
    // the target (gamma).  The former fixed `0.1/gamma` heuristic was not a
    // shrinkage estimator and could materially over/under-shrink depending
    // only on units.
    let mut pi = T::zero();
    for row in r {
        for i in 0..p {
            for j in 0..p {
                if i == j
                    && matches!(
                        target,
                        ShrinkageTarget::DiagonalVariance | ShrinkageTarget::ConstantCorrelation
                    )
                {
                    continue;
                }
                let outer = (row[i] - mean[i]) * (row[j] - mean[j]);
                let err = outer - s[i][j];
                pi += err * err;
            }
        }
    }
    pi = pi / n as f64;
    let d = (0..p)
        .map(|i| {
            (0..p)
                .map(|j| (s[i][j] - f[i][j]) * (s[i][j] - f[i][j]))
                .fold(T::zero(), |a, z| a + z)
        })
        .fold(T::zero(), |a, z| a + z);
    let delta = ((pi / n as f64) / (d + T::from_f64(1e-12)))
        .max_val(T::zero())
        .min_val(T::one());
    let shr = (0..p)
        .map(|i| {
            (0..p)
                .map(|j| delta * f[i][j] + (T::one() - delta) * s[i][j])
                .collect()
        })
        .collect();
    Ok(LedoitWolfResult {
        shrunk_covariance: shr,
        sample_covariance: s,
        target_matrix: f,
        shrinkage_intensity: delta,
    })
}

pub fn gerber_covariance_matrix<T: Real>(
    returns: &[Vec<T>],
    threshold_c: f64,
    smoothing_eps: f64,
) -> Result<Vec<Vec<T>>, AllocationError> {
    let m = returns.len();
    if m < 2
        || returns[0].is_empty()
        || returns
            .iter()
            .any(|r| r.len() != returns[0].len() || r.iter().any(|x| !x.val().is_finite()))
        || !(0.0..2.0).contains(&threshold_c)
    {
        return Err(AllocationError::InvalidDimensions);
    }
    let n = returns[0].len();
    let mut mean = vec![T::zero(); n];
    for r in returns {
        for j in 0..n {
            mean[j] += r[j] / m as f64;
        }
    }
    let mut sd = vec![T::zero(); n];
    for j in 0..n {
        let mut q = T::zero();
        for r in returns {
            let d = r[j] - mean[j];
            q += d * d;
        }
        sd[j] = (q / (m as f64 - 1.0)).sqrt().max_val(T::from_f64(1e-12));
    }
    let eps = smoothing_eps.max(1e-4);
    let step = |u: T| (T::one() + u / (u * u + eps * eps).sqrt()) * 0.5;
    let mut out = vec![vec![T::zero(); n]; n];
    for i in 0..n {
        out[i][i] = sd[i] * sd[i];
        for j in i + 1..n {
            let (mut con, mut dis) = (T::zero(), T::zero());
            for r in returns {
                let zi = (r[i] - mean[i]) / sd[i];
                let zj = (r[j] - mean[j]) / sd[j];
                let ui = step(zi - threshold_c);
                let di = step(-zi - threshold_c);
                let uj = step(zj - threshold_c);
                let dj = step(-zj - threshold_c);
                con += ui * uj + di * dj;
                dis += ui * dj + di * uj;
            }
            let g = (con - dis) / (con + dis + 1e-12);
            out[i][j] = sd[i] * sd[j] * g;
            out[j][i] = out[i][j];
        }
    }
    Ok(out)
}

pub fn marchenko_pastur_denoise_covariance<T: Real>(
    cov: &[Vec<T>],
    num_observations: usize,
) -> Result<Vec<Vec<T>>, AllocationError> {
    let n = cov.len();
    if n == 0
        || num_observations < 2
        || cov.iter().any(|r| r.len() != n)
        || cov.iter().flatten().any(|x| !x.val().is_finite())
    {
        return Err(AllocationError::InvalidDimensions);
    }
    for i in 0..n {
        if cov[i][i].val() <= 0.0 {
            return Err(AllocationError::SingularCovariance);
        }
        for j in i + 1..n {
            if (cov[i][j].val() - cov[j][i].val()).abs() > 1e-10 {
                return Err(AllocationError::SingularCovariance);
            }
        }
    }
    let sd: Vec<T> = (0..n).map(|i| cov[i][i].sqrt()).collect();
    let mut c = vec![vec![T::zero(); n]; n];
    for i in 0..n {
        for j in i..n {
            c[i][j] = cov[i][j] / (sd[i] * sd[j]);
            c[j][i] = c[i][j];
        }
    }
    let mut v = vec![vec![T::zero(); n]; n];
    for (i, row) in v.iter_mut().enumerate().take(n) {
        row[i] = T::one();
    }
    for _ in 0..(32 * n * n).max(64) {
        let mut p = (0, 1);
        let mut mx = 0.0;
        for (i, row) in c.iter().enumerate() {
            for (j, value) in row.iter().enumerate().skip(i + 1) {
                if value.val().abs() > mx {
                    mx = value.val().abs();
                    p = (i, j);
                }
            }
        }
        if mx < 1e-14 {
            break;
        }
        let (i, j) = p;
        jacobi_rotate_pair(&mut c, &mut v, i, j);
    }
    jacobi_ad_polish(&mut c, &mut v);
    let mut eig: Vec<T> = (0..n).map(|i| c[i][i]).collect();
    let lp = (1.0 + (n as f64 / num_observations as f64).sqrt()).powi(2);
    let mut ns = T::zero();
    let mut cnt = 0;
    for x in &eig {
        if x.val() <= lp {
            ns += *x;
            cnt += 1;
        }
    }
    if cnt > 0 {
        let m = ns / cnt as f64;
        for x in &mut eig {
            if x.val() <= lp {
                *x = m;
            }
        }
    }
    let mut out = vec![vec![T::zero(); n]; n];
    let mut raw = vec![vec![T::zero(); n]; n];
    for i in 0..n {
        for j in i..n {
            for k in 0..n {
                raw[i][j] += eig[k] * (v[i][k] * v[j][k]);
            }
            raw[j][i] = raw[i][j];
        }
    }
    let ds: Vec<T> = (0..n)
        .map(|i| raw[i][i].max_val(T::from_f64(1e-14)).sqrt())
        .collect();
    for i in 0..n {
        for j in i..n {
            out[i][j] = sd[i] * sd[j] * raw[i][j] / (ds[i] * ds[j]);
            out[j][i] = out[i][j];
        }
        out[i][i] = cov[i][i];
    }
    Ok(out)
}

#[derive(Clone, Debug, PartialEq)]
pub struct PottersBouchaudRieCovarianceSpec<T: Real = f64> {
    pub sample_covariance: Vec<Vec<T>>,
    pub num_observations_t: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PottersBouchaudRieCovarianceReport<T: Real = f64> {
    pub aspect_ratio_q: T,
    pub raw_eigenvalues: Vec<T>,
    pub rie_cleaned_eigenvalues: Vec<T>,
    pub raw_condition_number: T,
    pub rie_condition_number: T,
    pub cleaned_covariance: Vec<Vec<T>>,
    pub rie_min_variance_weights: Vec<T>,
    pub raw_min_variance_weights: Vec<T>,
    pub rie_portfolio_variance: T,
}

fn mvw<T: Real>(cov: &[Vec<T>]) -> Vec<T> {
    let inv = invm(cov);
    let n = cov.len();
    let mut z = vec![T::zero(); n];
    for (z_i, row) in z.iter_mut().zip(inv.iter()).take(n) {
        for value in row.iter().take(n) {
            *z_i += *value;
        }
    }
    let d = z.iter().copied().fold(T::zero(), |a, x| a + x);
    z.into_iter()
        .map(|x| x / d.max_val(T::from_f64(1e-12)))
        .collect()
}

pub fn solve_potters_bouchaud_rie_nonlinear_shrinkage<T: Real>(
    s: &PottersBouchaudRieCovarianceSpec<T>,
) -> PottersBouchaudRieCovarianceReport<T> {
    let n = s.sample_covariance.len();
    if n == 0 {
        return PottersBouchaudRieCovarianceReport {
            aspect_ratio_q: T::zero(),
            raw_eigenvalues: vec![],
            rie_cleaned_eigenvalues: vec![],
            raw_condition_number: T::zero(),
            rie_condition_number: T::zero(),
            cleaned_covariance: vec![],
            rie_min_variance_weights: vec![],
            raw_min_variance_weights: vec![],
            rie_portfolio_variance: T::zero(),
        };
    }
    // Normalize by trace / N so eigendecomposition and Stieltjes regularization floors are
    // strictly scale-equivariant: RIE(c * S) == c * RIE(S) across all variance scales.
    let trace_in_val: f64 = (0..n).map(|i| s.sample_covariance[i][i].val()).sum();
    let scale_f64 = if trace_in_val.is_finite() && trace_in_val > 0.0 {
        trace_in_val / n as f64
    } else {
        1.0
    };
    let inv_scale_f64 = 1.0 / scale_f64;
    let s_norm: Vec<Vec<T>> = s
        .sample_covariance
        .iter()
        .map(|row| row.iter().map(|&x| x * inv_scale_f64).collect())
        .collect();

    let (desc_vals, desc_vecs) = jacobi_eigen_spd(&s_norm);
    let lambda_norm = desc_vals.into_iter().rev().collect::<Vec<_>>();
    let mut u = vec![vec![T::zero(); n]; n];
    for col in 0..n {
        for row in 0..n {
            u[row][col] = desc_vecs[row][n - 1 - col];
        }
    }
    let q = T::from_f64(n as f64 / s.num_observations_t.max(1) as f64);
    let q_minus_1 = q - T::one();
    let sqrt_n = T::from_f64(n as f64).sqrt();
    let inv_n = T::one() / T::from_f64(n as f64);
    let mut tilde = vec![T::zero(); n];
    for k in 0..n {
        let eta = lambda_norm[k] / sqrt_n;
        let mut gr = T::zero();
        let mut gi = T::zero();
        for j in 0..n {
            let diff = lambda_norm[k] - lambda_norm[j];
            let den = diff * diff + eta * eta;
            gi += eta / den.max_val(T::from_f64(1e-18));
            if j != k {
                gr += diff / den.max_val(T::from_f64(1e-18));
            }
        }
        gr *= inv_n;
        gi *= inv_n;
        let re = -q_minus_1 + q * (lambda_norm[k] * gr + eta * gi);
        let im = q * (lambda_norm[k] * gi - eta * gr);
        tilde[k] = lambda_norm[k] / (re * re + im * im).max_val(T::from_f64(1e-18));
    }
    let trace_norm = lambda_norm.iter().copied().fold(T::zero(), |a, x| a + x);
    let tsum = tilde
        .iter()
        .copied()
        .fold(T::zero(), |a, x| a + x)
        .max_val(T::from_f64(1e-18));
    let clean_norm = tilde
        .iter()
        .map(|x| (*x * trace_norm / tsum).max_val(T::from_f64(1e-12)))
        .collect::<Vec<_>>();
    let mut cov_norm = vec![vec![T::zero(); n]; n];
    for k in 0..n {
        for i in 0..n {
            for j in i..n {
                cov_norm[i][j] += clean_norm[k] * u[i][k] * u[j][k];
                cov_norm[j][i] = cov_norm[i][j];
            }
        }
    }
    let raw_min_norm = lambda_norm
        .iter()
        .copied()
        .fold(T::from_f64(1e12), |a, x| a.min_val(x));
    let raw_max_norm = lambda_norm
        .iter()
        .copied()
        .fold(T::zero(), |a, x| a.max_val(x));
    let cmin_norm = clean_norm
        .iter()
        .copied()
        .fold(T::from_f64(1e12), |a, x| a.min_val(x));
    let cmax_norm = clean_norm
        .iter()
        .copied()
        .fold(T::zero(), |a, x| a.max_val(x));
    let w = mvw(&cov_norm);
    let lambda: Vec<T> = lambda_norm.into_iter().map(|x| x * scale_f64).collect();
    let clean: Vec<T> = clean_norm.into_iter().map(|x| x * scale_f64).collect();
    let cov: Vec<Vec<T>> = cov_norm
        .into_iter()
        .map(|row| row.into_iter().map(|x| x * scale_f64).collect())
        .collect();
    let mut pv = T::zero();
    for i in 0..n {
        for j in 0..n {
            pv += w[i] * cov[i][j] * w[j];
        }
    }
    PottersBouchaudRieCovarianceReport {
        aspect_ratio_q: q,
        raw_eigenvalues: lambda,
        rie_cleaned_eigenvalues: clean,
        raw_condition_number: raw_max_norm / raw_min_norm.max_val(T::from_f64(1e-12)),
        rie_condition_number: cmax_norm / cmin_norm.max_val(T::from_f64(1e-12)),
        cleaned_covariance: cov,
        rie_min_variance_weights: w,
        raw_min_variance_weights: mvw(&s_norm),
        rie_portfolio_variance: pv,
    }
}
