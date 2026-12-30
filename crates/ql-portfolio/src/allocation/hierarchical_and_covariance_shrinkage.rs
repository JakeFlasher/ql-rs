//! Hierarchical risk parity, NCO, eigen risk parity, and covariance shrinkage/denoising.

use super::markowitz_and_risk_budgeting::{
    AllocationError, reduce_augmented, try_markowitz_tangency_weights, validate_covariance,
};
use ql_ad::{Real, ScaledJetCoeff, TapeScope};

#[derive(Clone, Debug, PartialEq)]
pub struct HierarchicalRiskParityResult<T: Real> {
    pub weights: Vec<T>,
    pub seriated_order: Vec<usize>,
}

fn validate_positive_diagonal<T: Real>(cov: &[Vec<T>]) -> Result<(), AllocationError> {
    validate_covariance(cov, true)?;
    if (0..cov.len()).any(|i| cov[i][i].val() <= 0.) {
        return Err(AllocationError::SingularCovariance);
    }
    Ok(())
}

fn finite<T: Real>(values: &[T]) -> Result<(), AllocationError> {
    values
        .iter()
        .all(Real::all_lanes_finite)
        .then_some(())
        .ok_or(AllocationError::SingularCovariance)
}

fn finite_matrix<T: Real>(m: &[Vec<T>]) -> Result<(), AllocationError> {
    m.iter().try_for_each(|row| finite(row))
}

// In the ordinary range keep the existing division order for distance ties.
fn correlation<T: Real>(cov: T, a: T, b: T) -> T {
    let product = a.val() * b.val();
    if product.is_normal() {
        cov / (a * b)
    } else if a.val() <= b.val() {
        cov / a / b
    } else {
        cov / b / a
    }
}

// NCO leaves a merge in the first position. Seriation appends it, which
// changes which pair wins the next tie.
fn single_link_groups(
    n: usize,
    k: usize,
    append: bool,
    distance: impl Fn(usize, usize) -> f64,
) -> Vec<Vec<usize>> {
    let mut groups: Vec<_> = (0..n).map(|i| vec![i]).collect();
    while groups.len() > k {
        let mut best = (0, 1, f64::INFINITY);
        for a in 0..groups.len() {
            for b in a + 1..groups.len() {
                let mut d = f64::INFINITY;
                for &i in &groups[a] {
                    for &j in &groups[b] {
                        d = d.min(distance(i, j));
                    }
                }
                if d < best.2 {
                    best = (a, b, d);
                }
            }
        }
        let right = groups.remove(best.1);
        groups[best.0].extend(right);
        if append {
            let merged = groups.remove(best.0);
            groups.push(merged);
        }
    }
    groups
}

pub(crate) fn single_link_order(distance: &[Vec<f64>]) -> Vec<usize> {
    single_link_groups(distance.len(), 1, true, |i, j| distance[i][j])
        .pop()
        .unwrap_or_default()
}

pub(crate) fn correlation_profile_distances<T: Real>(cov: &[Vec<T>]) -> Vec<Vec<f64>> {
    let n = cov.len();
    let sd: Vec<f64> = (0..n).map(|i| cov[i][i].val().max(0.0).sqrt()).collect();
    let mut raw_d = vec![vec![0.0_f64; n]; n];
    for i in 0..n {
        for j in (i + 1)..n {
            let corr = if sd[i] > 0.0 && sd[j] > 0.0 {
                {
                    let first = cov[i][j].val() / sd[i];
                    let r = if first.is_normal() {
                        first / sd[j]
                    } else {
                        cov[i][j].val() / sd[j] / sd[i]
                    };
                    r.clamp(-1.0, 1.0)
                }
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

// Normalize the inverse diagonal once per cluster. Use local units when
// the parent scale would swamp a small diagonal or overflow the reciprocal.
fn cluster_variance<T: Real>(cov: &[Vec<T>], indices: &[usize], scale: f64) -> T {
    let min = indices
        .iter()
        .map(|&i| cov[i][i].val())
        .fold(f64::INFINITY, f64::min);
    let extreme = min / scale < 1e-120;
    let unit = T::from_f64(if extreme { min } else { scale });
    let mut inv: Vec<_> = indices.iter().map(|&i| unit / cov[i][i]).collect();
    let total = inv.iter().copied().fold(T::zero(), |a, x| a + x);
    for v in &mut inv {
        *v /= total;
    }
    let mut result = T::zero();
    for (&i, &a) in indices.iter().zip(&inv) {
        for (&j, &b) in indices.iter().zip(&inv) {
            result += if extreme || !((cov[i][j].val() / scale).is_finite()) {
                T::sum_products(&[(ScaledJetCoeff::from_f64(1.) / scale, [a, cov[i][j], b])])
            } else {
                a * (cov[i][j] / scale) * b
            };
        }
    }
    result
}

pub fn try_hierarchical_risk_parity<T: Real>(
    cov: &[Vec<T>],
) -> Result<HierarchicalRiskParityResult<T>, AllocationError> {
    TapeScope::rollback_on_err(|| {
        validate_positive_diagonal(cov)?;
        let n = cov.len();
        let seriated_order = single_link_order(&correlation_profile_distances(cov));
        let diag_scale = (0..n).map(|i| cov[i][i].val()).fold(0., f64::max);
        let mut weights = vec![T::one(); n];
        let mut active = vec![seriated_order.as_slice()];
        while let Some(group) = active.pop() {
            if group.len() < 2 {
                continue;
            }
            let (a, b) = group.split_at(group.len() / 2);
            let min_diag = |c: &[usize]| {
                c.iter()
                    .map(|&i| cov[i][i].val())
                    .fold(f64::INFINITY, f64::min)
            };
            let local = min_diag(a).max(min_diag(b));
            let unit = if local / diag_scale < 1e-120 {
                local
            } else {
                diag_scale
            };
            let va = cluster_variance(cov, a, unit);
            let vb = cluster_variance(cov, b, unit);
            finite(&[va, vb])?;
            let den = va + vb;
            let (alpha_a, alpha_b) = if den.val() > 0. {
                (vb / den, va / den)
            } else {
                (T::from_f64(0.5), T::from_f64(0.5))
            };
            for &i in a {
                weights[i] *= alpha_a;
            }
            for &i in b {
                weights[i] *= alpha_b;
            }
            active.push(a);
            active.push(b);
        }
        let sum = weights.iter().copied().fold(T::zero(), |x, y| x + y);
        if sum.val() <= 0. {
            return Err(AllocationError::SingularCovariance);
        }
        for w in &mut weights {
            *w /= sum;
        }
        finite(&weights)?;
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

// Reduce every identity column in the same elimination pass. This uses
// the pivot policy and row order of solve_linear_generic, once per block.
fn invert_spd_generic<T: Real>(mat: &[Vec<T>]) -> Result<Vec<Vec<T>>, AllocationError> {
    let n = mat.len();
    let scale = mat
        .iter()
        .flatten()
        .map(|x| x.val().abs())
        .fold(0., f64::max);
    let mut m = mat.to_vec();
    for (i, row) in m.iter_mut().enumerate() {
        row.resize(n + n, T::zero());
        row[n + i] = T::one();
    }
    reduce_augmented(&mut m, (scale * 1e-14).max(f64::MIN_POSITIVE))?;
    for row in &mut m {
        row.drain(..n);
        finite(row)?;
    }
    Ok(m)
}

fn schur_child<T: Real>(
    mut block: Vec<Vec<T>>,
    cross: &[Vec<T>],
    other_cross: &[Vec<T>],
    inverse: &[Vec<T>],
    rhs: &[T],
    other_rhs: &[T],
    gamma: T,
) -> Result<(Vec<T>, T), AllocationError> {
    let n = block.len();
    let m = inverse.len();
    let mut adjusted = Vec::with_capacity(n);
    let mut row = vec![T::zero(); m];
    for i in 0..n {
        row.fill(T::zero());
        for (j, x) in row.iter_mut().enumerate() {
            for k in 0..m {
                *x += cross[i][k] * inverse[k][j];
            }
        }
        let mut offset = T::zero();
        for k in 0..m {
            offset += row[k] * other_rhs[k];
        }
        adjusted.push((rhs[i] - gamma * offset).max_val(T::from_f64(1e-4)));
        for j in 0..n {
            let mut product = T::zero();
            for k in 0..m {
                product += row[k] * other_cross[k][j];
            }
            block[i][j] -= gamma * product;
        }
    }
    let weights = schur_bisect_weights(&block, &adjusted, gamma)?;
    let mut risk = T::zero();
    let mut budget = T::zero();
    for i in 0..n {
        budget += weights[i] * adjusted[i];
        for j in 0..n {
            risk += weights[i] * block[i][j] * weights[j];
        }
    }
    let nu = risk / budget;
    finite(&[nu])?;
    if nu.val() < 0. {
        return Err(AllocationError::SingularCovariance);
    }
    Ok((weights, nu))
}

fn schur_bisect_weights<T: Real>(
    cov: &[Vec<T>],
    rhs: &[T],
    gamma: T,
) -> Result<Vec<T>, AllocationError> {
    let n = cov.len();
    if n == 1 {
        return Ok(vec![T::one()]);
    }
    let half = n / 2;
    let (a, b): (Vec<_>, Vec<_>) = cov[..half]
        .iter()
        .map(|r| (r[..half].to_vec(), r[half..].to_vec()))
        .unzip();
    let (c, d): (Vec<_>, Vec<_>) = cov[half..]
        .iter()
        .map(|r| (r[..half].to_vec(), r[half..].to_vec()))
        .unzip();
    let a_inv = invert_spd_generic(&a)?;
    let d_inv = invert_spd_generic(&d)?;
    let (ra, rd) = rhs.split_at(half);
    let (left, x) = schur_child(a, &b, &c, &d_inv, ra, rd, gamma)?;
    let (right, y) = schur_child(d, &c, &b, &a_inv, rd, ra, gamma)?;
    let total = x + y;
    let alpha = if total.val() == 0. {
        T::from_f64(0.5)
    } else {
        y / total
    };
    let beta = if alpha.val() == 1. {
        x / total
    } else {
        T::one() - alpha
    };
    Ok(left
        .into_iter()
        .map(|w| alpha * w)
        .chain(right.into_iter().map(|w| beta * w))
        .collect())
}

// Freeze only the units. Keep every input and its derivatives live.
pub(crate) fn normalized<T: Real>(matrix: &[Vec<T>], unit: f64) -> std::borrow::Cow<'_, [Vec<T>]> {
    if unit == 1. {
        return std::borrow::Cow::Borrowed(matrix);
    }
    std::borrow::Cow::Owned(
        matrix
            .iter()
            .map(|row| row.iter().map(|&x| x / unit).collect())
            .collect(),
    )
}

pub(crate) fn extreme_unit(scale: f64) -> f64 {
    if scale > 0. && !(1e-60..=1e60).contains(&scale) {
        scale
    } else {
        1.
    }
}

/// Legacy long-only Schur recursion on the caller's order. Both Schur
/// updates use gamma in `[0, 1]`, keeping the original 1e-4 floor on the
/// adjusted budget. For signed minimum variance use the HMV solver.
pub fn try_schur_complementary_hrp<T: Real>(
    spec: &SchurHrpSpec<T>,
) -> Result<SchurHrpReport<T>, AllocationError> {
    TapeScope::rollback_on_err(|| {
        let c = &spec.covariance;
        let n = c.len();
        if !spec.gamma.all_lanes_finite() {
            return Err(AllocationError::InvalidDimensions);
        }
        validate_positive_diagonal(c)?;
        let g = spec.gamma.max_val(T::zero()).min_val(T::one());
        let unit = extreme_unit((0..n).map(|i| c[i][i].val()).fold(0., f64::max));
        let weights = schur_bisect_weights(&normalized(c, unit), &vec![T::one(); n], g)?;
        finite(&weights)?;
        let mut portfolio_variance = T::zero();
        for i in 0..n {
            for j in 0..n {
                portfolio_variance += weights[i] * c[i][j] * weights[j];
            }
        }
        finite(&[portfolio_variance])?;
        Ok(SchurHrpReport {
            weights,
            portfolio_variance,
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

struct NestedWeights<T: Real> {
    local: Vec<T>,
    cluster: Vec<T>,
    portfolio: Vec<T>,
}

fn tangency<T: Real>(
    cov: &[Vec<T>],
    rhs: &[T],
    regularize: bool,
) -> Result<Vec<T>, AllocationError> {
    // Only the compatibility denoiser accepts a singular sample. Never
    // regularize a nonsingular zero-budget tangency into an invented one.
    if regularize && validate_covariance(cov, false).is_err() {
        validate_covariance(cov, true)?;
        let mut adjusted = cov.to_vec();
        for (i, row) in adjusted.iter_mut().enumerate() {
            row[i] = row[i] * (1. + 1e-8);
        }
        try_markowitz_tangency_weights(&adjusted, rhs)
    } else {
        try_markowitz_tangency_weights(cov, rhs)
    }
}

fn nested_weights<T: Real>(
    cov: &[Vec<T>],
    groups: &[Vec<usize>],
    forecast: Option<&[T]>,
    legacy_gamma: Option<T>,
) -> Result<NestedWeights<T>, AllocationError> {
    let k = groups.len();
    let mut local = vec![T::zero(); cov.len()];
    let mut reduced = vec![vec![T::zero(); k]; k];
    let mut outer = vec![T::one(); k];
    let transform = |mu: T| match legacy_gamma {
        Some(g) => T::one() + mu / g,
        None => mu,
    };
    let regularize = legacy_gamma.is_none();
    for (a, group) in groups.iter().enumerate() {
        let sub: Vec<Vec<_>> = group
            .iter()
            .map(|&i| group.iter().map(|&j| cov[i][j]).collect())
            .collect();
        let mut rhs: Vec<_> = group
            .iter()
            .map(|&i| forecast.map_or(T::one(), |mu| transform(mu[i])))
            .collect();
        if regularize && rhs.iter().all(|x| x.val() == 0.) {
            rhs.fill(T::one());
        }
        let weights = tangency(&sub, &rhs, regularize)?;
        for (&i, w) in group.iter().zip(weights) {
            local[i] = w;
        }
        if let Some(mu) = forecast {
            let mean = group.iter().fold(T::zero(), |x, &i| x + local[i] * mu[i]);
            outer[a] = transform(mean);
        }
    }
    for a in 0..k {
        for b in a..k {
            for &i in &groups[a] {
                for &j in &groups[b] {
                    reduced[a][b] += local[i] * cov[i][j] * local[j];
                }
            }
            reduced[b][a] = reduced[a][b];
        }
    }
    let cluster = tangency(&reduced, &outer, regularize)?;
    let mut portfolio = vec![T::zero(); cov.len()];
    for (a, group) in groups.iter().enumerate() {
        for &i in group {
            portfolio[i] = cluster[a] * local[i];
        }
    }
    finite(&portfolio)?;
    Ok(NestedWeights {
        local,
        cluster,
        portfolio,
    })
}

/// Single linkage on correlation distance, with the original 1 + mu/gamma
/// objective at both levels and unit right-hand sides without forecasts.
pub fn try_nested_clustered_optimization_weights<T: Real>(
    s: &NestedClusteredOptimizationSpec<T>,
) -> Result<Vec<T>, AllocationError> {
    TapeScope::rollback_on_err(|| {
        let c = &s.covariance;
        let n = c.len();
        if s.num_clusters == 0
            || s.num_clusters > n
            || !s.risk_aversion.all_lanes_finite()
            || s.expected_returns
                .as_ref()
                .is_some_and(|mu| mu.len() != n || mu.iter().any(|x| !x.all_lanes_finite()))
        {
            return Err(AllocationError::InvalidDimensions);
        }
        validate_covariance(c, false)?;
        let sd: Vec<_> = (0..n).map(|i| c[i][i].val().sqrt()).collect();
        let groups = single_link_groups(n, s.num_clusters, false, |i, j| {
            (0.5 * (1. - correlation(c[i][j].val(), sd[i], sd[j]).clamp(-1., 1.))).sqrt()
        });
        let g = crate::execution::positive_or(s.risk_aversion, 1e-12);
        Ok(nested_weights(c, &groups, s.expected_returns.as_deref(), Some(g))?.portfolio)
    })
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

/// Single linkage on the detoned correlation, followed by tangency
/// portfolios within and across groups. An all-zero forecast (also within
/// a group) uses minimum variance. Singular samples receive a relative
/// diagonal ridge of 1e-8 for the solves only. The legacy empty report
/// signals invalid inputs or an unnormalizable tangency, including a
/// nonzero forecast with zero net investment.
pub fn solve_lopez_de_prado_denoised_nco_allocation<T: Real>(
    s: &LopezDePradoNcoDenoisedSpec<T>,
) -> LopezDePradoNcoDenoisedReport<T> {
    TapeScope::rollback_on_err(|| denoised_nco(s)).unwrap_or_else(|_| {
        LopezDePradoNcoDenoisedReport {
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
        }
    })
}

fn covariance_correlation<T: Real>(
    cov: &[Vec<T>],
) -> Result<(Vec<T>, Vec<Vec<T>>), AllocationError> {
    validate_positive_diagonal(cov)?;
    let n = cov.len();
    let sd: Vec<_> = (0..n).map(|i| cov[i][i].sqrt()).collect();
    let mut corr = vec![vec![T::zero(); n]; n];
    for i in 0..n {
        corr[i][i] = T::one();
        for j in i + 1..n {
            corr[i][j] = correlation(cov[i][j], sd[i], sd[j]);
            corr[j][i] = corr[i][j];
        }
    }
    finite_matrix(&corr)?;
    Ok((sd, corr))
}

fn denoised_nco<T: Real>(
    s: &LopezDePradoNcoDenoisedSpec<T>,
) -> Result<LopezDePradoNcoDenoisedReport<T>, AllocationError> {
    let n = s.covariance.len();
    if s.expected_returns.len() != n
        || !s.sample_ratio_q.all_lanes_finite()
        || s.sample_ratio_q.val() <= 0.
        || !s.denoising_alpha.all_lanes_finite()
        || s.expected_returns.iter().any(|x| !x.all_lanes_finite())
    {
        return Err(AllocationError::InvalidDimensions);
    }
    let (sd, corr) = covariance_correlation(&s.covariance)?;
    let (mut eig, v) = jacobi_eigen_spd(&corr);
    // Keep diagnostics finite on singular correlations in normalized units.
    let condition = |w: &[T]| w[0] / w[n - 1].max_val(T::from_f64(1e-12));
    let raw_condition_number = condition(&eig);
    let cutoff = (T::one() + T::one() / s.sample_ratio_q.sqrt()).powf(2.);
    let alpha = s.denoising_alpha.max_val(T::zero()).min_val(T::one());
    let signal = shrink_noise(&mut eig, cutoff.val(), Some(alpha));

    // Project in the same basis as the eigenvalues, *before* rescaling
    // either diagonal. Removing a mode from a rescaled matrix can break PSD.
    let mut clean = vec![vec![T::zero(); n]; n];
    let mut detoned = clean.clone();
    for i in 0..n {
        for j in i..n {
            for k in 0..n {
                let contribution = v[i][k] * eig[k] * v[j][k];
                clean[i][j] += contribution;
                if k > 0 {
                    detoned[i][j] += contribution;
                }
            }
        }
    }
    for matrix in [&mut clean, &mut detoned] {
        let norms: Vec<_> = (0..n)
            .map(|i| {
                if matrix[i][i].val() > 0. {
                    matrix[i][i].sqrt()
                } else {
                    T::zero()
                }
            })
            .collect();
        for i in 0..n {
            // A name with no residual mode has no detoned links.
            matrix[i][i] = T::one();
            for j in i + 1..n {
                matrix[i][j] = if norms[i].val() == 0. || norms[j].val() == 0. {
                    T::zero()
                } else {
                    correlation(matrix[i][j], norms[i], norms[j])
                };
                matrix[j][i] = matrix[i][j];
            }
        }
    }
    let denoised_condition_number = condition(&jacobi_eigen_spd(&clean).0);
    for i in 0..n {
        clean[i][i] = s.covariance[i][i];
        for j in i + 1..n {
            clean[i][j] = rescale_correlation(clean[i][j], sd[i], sd[j]);
            clean[j][i] = clean[i][j];
        }
    }
    let groups = single_link_groups(n, s.num_clusters.clamp(1, n), false, |i, j| {
        (0.5 * (1. - detoned[i][j].val().clamp(-1., 1.))).sqrt()
    });
    let mu = &s.expected_returns;
    let ones = vec![T::one(); n];
    let rhs = if mu.iter().all(|x| x.val() == 0.) {
        &ones
    } else {
        mu
    };
    let markowitz = tangency(&s.covariance, rhs, true)?;
    let w = nested_weights(&clean, &groups, Some(rhs), None)?;
    let mut pv = T::zero();
    for i in 0..n {
        for j in 0..n {
            pv += w.portfolio[i] * clean[i][j] * w.portfolio[j];
        }
    }
    let vol = if pv.val() == 0. { T::zero() } else { pv.sqrt() };
    finite(&[cutoff, raw_condition_number, denoised_condition_number, vol])?;
    finite_matrix(&detoned)?;
    Ok(LopezDePradoNcoDenoisedReport {
        marchenko_pastur_lambda_max: cutoff,
        num_signal_eigenvalues: signal,
        raw_condition_number,
        denoised_condition_number,
        denoised_covariance: clean,
        detoned_correlation_matrix: detoned,
        intra_cluster_weights: w.local,
        inter_cluster_allocations: w.cluster,
        nco_optimal_weights: w.portfolio,
        standard_markowitz_weights: markowitz,
        nco_portfolio_volatility: vol,
    })
}

fn shrink_noise<T: Real>(eig: &mut [T], cutoff: f64, alpha: Option<T>) -> usize {
    let mut sum = T::zero();
    let mut count = 0;
    for &x in eig.iter() {
        if x.val() <= cutoff {
            sum += x;
            count += 1;
        }
    }
    if count > 0 {
        let mean = sum / count as f64;
        for x in eig.iter_mut() {
            if x.val() <= cutoff {
                *x = if let Some(a) = alpha {
                    a * *x + (T::one() - a) * mean
                } else {
                    mean
                };
            }
        }
    }
    eig.len() - count
}

fn rescale_correlation<T: Real>(r: T, a: T, b: T) -> T {
    if (a.val() * b.val()).is_normal() {
        a * b * r
    } else {
        T::sum_products(&[(ScaledJetCoeff::from_f64(1.), [a, b, r])])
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
    // With distinct roots, each sweep doubles the leading order of
    // the remaining off-diagonal terms. Keep one scalar cleanup sweep.
    for _ in 0..T::newton_lift_steps().max(1) {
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
        evals.push(a[col_in][col_in].max_val(T::zero()));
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

fn effective_bets<T: Real>(shares: &[T]) -> T {
    // Zero mass contributes lim p log p = 0.
    shares
        .iter()
        .filter(|x| x.val() > 0.)
        .fold(T::zero(), |h, &p| h - p * p.ln())
        .exp()
}

/// Roncalli / Lohre–Opfer–Schiereck principal component risk parity with
/// Meucci's PCA diversification entropy. All budgets are strictly positive,
/// so every principal component must have strictly positive variance.
pub fn try_solve_principal_component_risk_parity<T: Real>(
    spec: &FactorEigenRiskParitySpec<T>,
) -> Result<FactorEigenRiskParityReport<T>, AllocationError> {
    TapeScope::rollback_on_err(|| {
        let c = &spec.covariance;
        let n = c.len();
        let b = &spec.factor_risk_budgets;
        if b.len() != n || b.iter().any(|x| !x.all_lanes_finite() || x.val() <= 0.) {
            return Err(AllocationError::InvalidDimensions);
        }
        validate_covariance(c, false)?;
        let scale = (0..n).map(|i| c[i][i].val()).fold(0., f64::max);
        let unit = if (1e-4..=1e4).contains(&scale) {
            1.
        } else {
            scale
        };
        let (mut evals, evecs) = jacobi_eigen_spd(&normalized(c, unit));
        if evals.iter().any(|x| x.val() <= 0.) {
            return Err(AllocationError::SingularCovariance);
        }
        let b_unit = extreme_unit(b.iter().map(|v| v.val()).fold(0., f64::max));
        let sum = b.iter().fold(T::zero(), |a, &x| a + x / b_unit);
        let raw: Vec<_> = b
            .iter()
            .zip(&evals)
            .map(|(&x, &lambda)| {
                let budget = x / b_unit / sum;
                if (budget.val() / lambda.val()).is_normal() {
                    (budget / lambda).sqrt()
                } else {
                    budget.sqrt() / lambda.sqrt()
                }
            })
            .collect();

        let mut weights: Vec<_> = evecs
            .iter()
            .map(|row| {
                row.iter()
                    .zip(&raw)
                    .fold(T::zero(), |a, (&v, &w)| a + v * w)
            })
            .collect();
        let total = weights.iter().copied().fold(T::zero(), |x, y| x + y);
        if !total.all_lanes_finite() || total.val() <= 0. {
            return Err(AllocationError::SingularCovariance);
        }
        for x in &mut weights {
            *x /= total;
        }
        finite(&weights)?;

        // Report the risk actually realized by the returned weights.
        let exposures = |w: &[T]| {
            (0..n)
                .map(|k| (0..n).fold(T::zero(), |a, i| a + evecs[i][k] * w[i]))
                .collect::<Vec<_>>()
        };
        let contributions = |f: &[T]| -> Result<_, AllocationError> {
            let mut vars: Vec<_> = evals.iter().zip(f).map(|(&v, &x)| v * x * x).collect();
            let variance = vars.iter().copied().fold(T::zero(), |x, y| x + y);
            if variance.val() <= 0. || !variance.all_lanes_finite() {
                return Err(AllocationError::SingularCovariance);
            }
            for x in &mut vars {
                *x /= variance;
            }
            finite(&vars)?;
            Ok((vars, variance))
        };
        let factor_exposures = exposures(&weights);
        let (factor_variance_shares, variance) = contributions(&factor_exposures)?;
        let effective_number_of_pca_bets = effective_bets(&factor_variance_shares);
        let equal = exposures(&vec![T::from_f64(1. / n as f64); n]);
        let equal_weight_pca_enb = effective_bets(&contributions(&equal)?.0);
        let portfolio_volatility = variance.sqrt() * unit.sqrt();
        for x in &mut evals {
            *x = *x * unit;
        }
        finite(&evals)?;
        finite(&factor_exposures)?;
        finite(&[
            effective_number_of_pca_bets,
            equal_weight_pca_enb,
            portfolio_volatility,
        ])?;
        Ok(FactorEigenRiskParityReport {
            weights,
            eigenvalues: evals,
            factor_exposures,
            factor_variance_shares,
            effective_number_of_pca_bets,
            equal_weight_pca_enb,
            portfolio_volatility,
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

// Normalize units only where forming fourth moments risks under/overflow.
// Gerber historically divides before adding and keeps that reduction order.
fn centered_returns<T: Real>(
    r: &[Vec<T>],
    divide_first: bool,
) -> Result<(Vec<Vec<T>>, f64), AllocationError> {
    let n = r.len();
    if n < 2
        || r[0].is_empty()
        || r.iter()
            .any(|row| row.len() != r[0].len() || row.iter().any(|x| !x.all_lanes_finite()))
    {
        return Err(AllocationError::InvalidDimensions);
    }
    let unit = extreme_unit(r.iter().flatten().map(|x| x.val().abs()).fold(0., f64::max));
    let mut centered = normalized(r, unit).into_owned();
    for j in 0..r[0].len() {
        let mut mean = T::zero();
        for row in &centered {
            mean += if divide_first {
                row[j] / n as f64
            } else {
                row[j]
            };
        }
        if !divide_first {
            mean = mean / n as f64;
        }
        if centered
            .iter()
            .all(|row| row[j].val() == centered[0][j].val())
        {
            mean = mean + (centered[0][j].val() - mean.val());
        }
        for row in &mut centered {
            row[j] -= mean;
        }
    }
    Ok((centered, unit))
}

fn sample_covariance<T: Real>(centered: &[Vec<T>], denominator: usize) -> Vec<Vec<T>> {
    let p = centered[0].len();
    let mut sample = vec![vec![T::zero(); p]; p];
    for row in centered {
        for i in 0..p {
            for j in i..p {
                sample[i][j] += row[i] * row[j];
            }
        }
    }
    for i in 0..p {
        for j in i..p {
            sample[i][j] = sample[i][j] / denominator as f64;
            sample[j][i] = sample[i][j];
        }
    }
    sample
}

fn restore_units<T: Real>(matrix: &mut [Vec<T>], unit: f64) -> Result<(), AllocationError> {
    if unit != 1. {
        let factor = ScaledJetCoeff::from_f64(unit) * unit;
        for x in matrix.iter_mut().flatten() {
            *x = T::sum_products(&[(factor, [*x])]);
        }
    }
    finite_matrix(matrix)
}

/// Chen et al. OAS intensity with n observations and unbiased sample
/// covariance. The second estimate is a trace-matched resolvent proxy:
/// (1-c) S + 2c mu I - c(2-c) mu (S/mu + I)^-1, c=min(p/n,0.95).
pub fn try_oas_and_nonlinear_shrinkage_covariance<T: Real>(
    returns: &[Vec<T>],
) -> Result<OasNonlinearShrinkageReport<T>, AllocationError> {
    TapeScope::rollback_on_err(|| try_oas_and_nonlinear_shrinkage_covariance_inner(returns))
}

fn try_oas_and_nonlinear_shrinkage_covariance_inner<T: Real>(
    returns: &[Vec<T>],
) -> Result<OasNonlinearShrinkageReport<T>, AllocationError> {
    let (centered, unit) = centered_returns(returns, false)?;
    let n_obs = returns.len();
    let p = returns[0].len();
    let mut s = sample_covariance(&centered, n_obs - 1);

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
    if tr_s.val() == 0. || p == 1 {
        restore_units(&mut s, unit)?;
        return Ok(OasNonlinearShrinkageReport {
            oas_covariance: s.clone(),
            oas_shrinkage_intensity: T::zero(),
            nonlinear_shrunk_covariance: s,
        });
    }
    let den = (tr_s2 - tr_s * tr_s / p_f) * (n_f + 1. - 2. / p_f);
    let rho_oas = if den.val() <= 0. {
        T::one()
    } else {
        (num / den).max_val(T::zero()).min_val(T::one())
    };
    finite(&[rho_oas])?;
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

    let c = (p_f / n_f).min(0.95);
    let mut reg = vec![vec![T::zero(); p]; p];
    for i in 0..p {
        for j in 0..p {
            reg[i][j] = s[i][j] / mu_target;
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
    let scale_tr = tr_s / tr_nl;
    let mut nl_cov = vec![vec![T::zero(); p]; p];
    for i in 0..p {
        for j in 0..p {
            nl_cov[i][j] = (nl_raw[i][j] + nl_raw[j][i]) * 0.5 * scale_tr;
        }
    }

    restore_units(&mut oas_cov, unit)?;
    restore_units(&mut nl_cov, unit)?;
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

// Both interfaces use Ledoit–Wolf's bounded (pi-rho)/(n gamma).
// Identical target and sample need no adjustment.
pub(crate) fn ledoit_wolf_intensity<T: Real>(difference: T, distance: T, n: T) -> T {
    if distance.val() == 0. || difference.val() < 0. {
        return T::zero();
    }
    if difference.val() > distance.val() * n.val() {
        return T::one();
    }
    let ratio = if (difference.val() / n.val()).is_normal() {
        (difference / n) / distance
    } else {
        ql_math::scaled_math::mul_ratio(T::one() / n, difference, distance)
    };
    ratio.max_val(T::zero()).min_val(T::one())
}

/// MLE covariance and Ledoit–Wolf shrinkage. With a constant correlation
/// target, average correlations only over pairs with nonzero variance.
pub fn ledoit_wolf_shrinkage<T: Real>(
    r: &[Vec<T>],
    target: ShrinkageTarget,
) -> Result<LedoitWolfResult<T>, AllocationError> {
    TapeScope::rollback_on_err(|| {
        let (centered, unit) = centered_returns(r, false)?;
        let n = r.len();
        let p = r[0].len();
        let mut s = sample_covariance(&centered, n);
        let mut f = vec![vec![T::zero(); p]; p];
        let keep_diag = matches!(
            target,
            ShrinkageTarget::DiagonalVariance | ShrinkageTarget::ConstantCorrelation
        );
        let mut corr = None;
        if keep_diag {
            for i in 0..p {
                f[i][i] = s[i][i];
            }
            if target == ShrinkageTarget::ConstantCorrelation {
                let sd: Vec<_> = (0..p)
                    .map(|i| {
                        if s[i][i].val() > 0. {
                            s[i][i].sqrt()
                        } else {
                            T::zero()
                        }
                    })
                    .collect();
                let mut count = 0;
                let mut rbar = T::zero();
                for i in 0..p {
                    for j in 0..i {
                        if sd[i].val() > 0. && sd[j].val() > 0. {
                            rbar += correlation(s[i][j], sd[i], sd[j]);
                            count += 1;
                        }
                    }
                }
                if count <= 1 {
                    f.clone_from(&s);
                } else {
                    rbar = rbar / count as f64;
                    for i in 0..p {
                        for j in 0..i {
                            f[i][j] = rbar * sd[i] * sd[j];
                            f[j][i] = f[i][j];
                        }
                    }
                    corr = Some((rbar, sd));
                }
            }
        } else {
            let mean = (0..p).fold(T::zero(), |a, i| a + s[i][i]) / p as f64;
            for (i, row) in f.iter_mut().enumerate() {
                row[i] = mean;
            }
        }

        // The diagonal of rho cancels that of pi when variances are
        // retained. For constant correlation include the off-diagonal
        // covariance of the target, as in Ledoit's covCor.m (k=0).
        let mut pi = T::zero();
        let mut rho = T::zero();
        for row in &centered {
            for i in 0..p {
                for j in 0..p {
                    if i == j && keep_diag {
                        continue;
                    }
                    let err = row[i] * row[j] - s[i][j];
                    pi += err * err;
                    if let Some((_, sd)) = &corr
                        && sd[i].val() > 0.
                    {
                        let theta = (row[i] * row[i] - s[i][i]) * err;
                        rho += ql_math::scaled_math::mul_ratio(theta, sd[j], sd[i]);
                    }
                }
            }
        }
        let difference = if let Some((rbar, _)) = corr {
            pi - rbar * rho
        } else {
            pi
        };
        let distance = (0..p)
            .map(|i| {
                (0..p).fold(T::zero(), |a, j| {
                    let d = s[i][j] - f[i][j];
                    a + d * d
                })
            })
            .fold(T::zero(), |a, x| a + x);
        let delta = ledoit_wolf_intensity(difference / n as f64, distance, T::from_f64(n as f64));
        finite(&[delta])?;
        let mut shrunk: Vec<Vec<_>> = s
            .iter()
            .zip(&f)
            .map(|(row, target)| {
                row.iter()
                    .zip(target)
                    .map(|(&x, &y)| delta * y + (T::one() - delta) * x)
                    .collect()
            })
            .collect();
        for matrix in [&mut s, &mut f, &mut shrunk] {
            restore_units(matrix, unit)?;
        }
        Ok(LedoitWolfResult {
            shrunk_covariance: shrunk,
            sample_covariance: s,
            target_matrix: f,
            shrinkage_intensity: delta,
        })
    })
}

/// Smoothed Gerber statistic 0 on centered returns, using sample
/// volatilities. Pairwise concordance need not produce a PSD matrix.
/// Constant assets have zero covariance with every asset.
pub fn gerber_covariance_matrix<T: Real>(
    returns: &[Vec<T>],
    threshold_c: f64,
    smoothing_eps: f64,
) -> Result<Vec<Vec<T>>, AllocationError> {
    TapeScope::rollback_on_err(|| {
        if !(0.0..2.0).contains(&threshold_c) || !smoothing_eps.is_finite() || smoothing_eps < 0. {
            return Err(AllocationError::InvalidDimensions);
        }
        let (r, unit) = centered_returns(returns, true)?;
        let n = r[0].len();
        let mut sd = vec![T::zero(); n];
        let mut out = vec![vec![T::zero(); n]; n];
        for i in 0..n {
            let var = r.iter().fold(T::zero(), |q, row| q + row[i] * row[i]) / (r.len() - 1) as f64;
            if var.val() > 0. {
                sd[i] = var.sqrt();
                out[i][i] = sd[i] * sd[i];
            } else {
                out[i][i] = var;
            }
        }
        let eps = T::from_f64(smoothing_eps.max(1e-4));
        let step = |u: T| (T::one() + u / ql_math::scaled_math::hypot(u, eps)) * 0.5;
        let mut signals = vec![(T::zero(), T::zero()); n];
        for row in r {
            // Cache both smoothed indicators once per asset. Accumulate
            // concordance above the diagonal, discordance below.
            for i in 0..n {
                if sd[i].val() > 0. {
                    let z = row[i] / sd[i];
                    signals[i] = (step(z - threshold_c), step(-z - threshold_c));
                }
            }
            for i in 0..n {
                let (ui, di) = signals[i];
                for j in i + 1..n {
                    let (uj, dj) = signals[j];
                    out[i][j] += ui * uj + di * dj;
                    out[j][i] += ui * dj + di * uj;
                }
            }
        }
        for i in 0..n {
            for j in i + 1..n {
                let (con, dis) = (out[i][j], out[j][i]);
                let g = (con - dis) / (con + dis + 1e-12);
                out[i][j] = sd[i] * sd[j] * g;
                out[j][i] = out[i][j];
            }
        }
        restore_units(&mut out, unit)?;
        Ok(out)
    })
}

pub fn marchenko_pastur_denoise_covariance<T: Real>(
    cov: &[Vec<T>],
    num_observations: usize,
) -> Result<Vec<Vec<T>>, AllocationError> {
    TapeScope::rollback_on_err(|| {
        if num_observations < 2 {
            return Err(AllocationError::InvalidDimensions);
        }
        let n = cov.len();
        let (sd, mut c) = covariance_correlation(cov)?;
        let mut v = vec![vec![T::zero(); n]; n];
        for (i, row) in v.iter_mut().enumerate() {
            row[i] = T::one();
        }
        // Preserve the maximum-pivot order and unsorted noise reduction.
        for _ in 0..32usize.saturating_mul(n).saturating_mul(n).max(64) {
            let mut best = (0, 0, 0.);
            for (i, row) in c.iter().enumerate() {
                for (j, x) in row.iter().enumerate().skip(i + 1) {
                    if x.val().abs() > best.2 {
                        best = (i, j, x.val().abs());
                    }
                }
            }
            if best.2 < 1e-14 {
                break;
            }
            jacobi_rotate_pair(&mut c, &mut v, best.0, best.1);
        }
        jacobi_ad_polish(&mut c, &mut v);
        let mut eig: Vec<_> = (0..n).map(|i| c[i][i].max_val(T::zero())).collect();
        let cutoff = (1. + (n as f64 / num_observations as f64).sqrt()).powi(2);
        shrink_noise(&mut eig, cutoff, None);
        for i in 0..n {
            for j in i..n {
                c[i][j] = (0..n).fold(T::zero(), |x, k| x + eig[k] * (v[i][k] * v[j][k]));
            }
        }
        let norms: Vec<_> = (0..n).map(|i| c[i][i].sqrt()).collect();
        for i in 0..n {
            c[i][i] = cov[i][i];
            for j in i + 1..n {
                c[i][j] = if (sd[i].val() * sd[j].val() * c[i][j].val()).is_normal() {
                    sd[i] * sd[j] * c[i][j] / (norms[i] * norms[j])
                } else {
                    rescale_correlation(correlation(c[i][j], norms[i], norms[j]), sd[i], sd[j])
                };
                c[j][i] = c[i][j];
            }
        }
        finite_matrix(&c)?;
        Ok(c)
    })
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

/// Trace-normalized finite-bandwidth RIE with dimensionless eigenvalue
/// and resolvent floors. Both minimum-variance comparisons use a relative
/// diagonal ridge of 1e-8 only for singular samples. Invalid inputs and
/// unrepresentable reports produce the legacy empty result.
pub fn solve_potters_bouchaud_rie_nonlinear_shrinkage<T: Real>(
    s: &PottersBouchaudRieCovarianceSpec<T>,
) -> PottersBouchaudRieCovarianceReport<T> {
    TapeScope::rollback_on_err(|| rie_report(s)).unwrap_or_else(|_| {
        PottersBouchaudRieCovarianceReport {
            aspect_ratio_q: T::zero(),
            raw_eigenvalues: vec![],
            rie_cleaned_eigenvalues: vec![],
            raw_condition_number: T::zero(),
            rie_condition_number: T::zero(),
            cleaned_covariance: vec![],
            rie_min_variance_weights: vec![],
            raw_min_variance_weights: vec![],
            rie_portfolio_variance: T::zero(),
        }
    })
}

fn rie_report<T: Real>(
    s: &PottersBouchaudRieCovarianceSpec<T>,
) -> Result<PottersBouchaudRieCovarianceReport<T>, AllocationError> {
    let c = &s.sample_covariance;
    validate_positive_diagonal(c)?;
    let n = c.len();
    let trace: f64 = (0..n).map(|i| c[i][i].val()).sum();
    let scale_f64 = if trace.is_finite() {
        trace / n as f64
    } else {
        let scale = (0..n).map(|i| c[i][i].val()).fold(0., f64::max);
        scale * ((0..n).map(|i| c[i][i].val() / scale).sum::<f64>() / n as f64)
    };
    let inv = 1. / scale_f64;
    let s_norm: Vec<Vec<_>> = c
        .iter()
        .map(|row| {
            row.iter()
                .map(|&x| {
                    if inv.is_finite() {
                        x * inv
                    } else {
                        x / scale_f64
                    }
                })
                .collect()
        })
        .collect();

    let (desc_vals, mut u) = jacobi_eigen_spd(&s_norm);
    let lambda_norm = desc_vals
        .into_iter()
        .rev()
        .map(|x| x.max_val(T::from_f64(1e-12)))
        .collect::<Vec<_>>();
    for row in &mut u {
        row.reverse();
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
            let den = (diff * diff + eta * eta).max_val(T::from_f64(1e-18));
            gi += eta / den;
            if j != k {
                gr += diff / den;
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
    let condition = |w: &[T]| {
        let min = w
            .iter()
            .copied()
            .fold(T::from_f64(1e12), |a, x| a.min_val(x));
        let max = w.iter().copied().fold(T::zero(), |a, x| a.max_val(x));
        max / min.max_val(T::from_f64(1e-12))
    };
    let raw_condition_number = condition(&lambda_norm);
    let rie_condition_number = condition(&clean_norm);
    let ones = vec![T::one(); n];
    let w = tangency(&cov_norm, &ones, true)?;
    let raw_min_variance_weights = tangency(&s_norm, &ones, true)?;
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
    finite(&[pv, raw_condition_number, rie_condition_number])?;
    finite(&lambda)?;
    finite(&clean)?;
    finite_matrix(&cov)?;
    Ok(PottersBouchaudRieCovarianceReport {
        aspect_ratio_q: q,
        raw_eigenvalues: lambda,
        rie_cleaned_eigenvalues: clean,
        raw_condition_number,
        rie_condition_number,
        cleaned_covariance: cov,
        rie_min_variance_weights: w,
        raw_min_variance_weights,
        rie_portfolio_variance: pv,
    })
}
