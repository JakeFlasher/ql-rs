//! Integration test suite for analytical nonlinear spectral shrinkage (`spectral_shrinkage`)
//! and Schur-complement / Vecchia / multi-period allocation (`schur_allocation`).

mod common;

use nalgebra::{Cholesky, DMatrix, DVector};
use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_portfolio::{
    AllocationError, HierarchicalMinimumVarianceSpec, HmvLinkage, MultiAssetAlmgrenChrissSpec,
    MultiPeriodConvexAllocationSpec, NestedClusteredOptimizationSpec, SchurAllocationError,
    SchurHrpSpec, ShrinkageMethod, SpectralShrinkageError, SpectralShrinkageSpec,
    VecchiaKnotNcoSpec, estimate_optimal_hmv_gamma, loewner_spectral_vjp,
    loewner_spectral_vjp_with_spec, shrink_covariance_matrix, shrink_sample_covariance,
    solve_hierarchical_minimum_variance, solve_multi_period_convex_allocation,
    solve_vecchia_knot_nco, try_hierarchical_risk_parity, try_multi_asset_almgren_chriss_execution,
    try_nested_clustered_optimization_weights, try_oas_and_nonlinear_shrinkage_covariance,
    try_schur_complementary_hrp,
};

#[test]
fn panel_demeaning_removes_large_cash_offsets_before_squaring() {
    let c = Dual2::<1>::from_value;
    let x = Dual2::variable(1e16 + 2., 0);
    let r = shrink_sample_covariance(&[vec![c(1e16)], vec![x]], &SpectralShrinkageSpec::default())
        .unwrap();
    // Two observations give s² = (x₁ − x₀)²/2.
    let v = r.sample_eigenvalues[0];
    assert_eq!((v.val, v.d1[0], v.d2[0][0]), (2., 2., 1.));
    let constant = vec![vec![0.1]; 3];
    assert_eq!(
        shrink_sample_covariance(&constant, &SpectralShrinkageSpec::default()),
        Err(SpectralShrinkageError::InvalidDimensions),
    );
}

#[test]
fn panel_second_moment_can_be_finite_when_the_sum_of_squares_overflows() {
    let spec = SpectralShrinkageSpec {
        demean: false,
        ..Default::default()
    };
    let panel = vec![vec![1e154]; 4];
    let r = shrink_sample_covariance(&panel, &spec).unwrap();
    assert!((r.shrunk_covariance[0][0] / 1e308 - 1.).abs() < 1e-14);
    assert!((r.shrunk_precision[0][0] * 1e308 - 1.).abs() < 1e-14);
}

/// Deterministic SplitMix64 + Box–Muller standard normal generator for reproducible benchmarks.
struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_uniform(&mut self) -> f64 {
        let bits = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        bits.clamp(1e-15, 1.0 - 1e-15)
    }

    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_uniform();
        let u2 = self.next_uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn frobenius_diff(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    let p = a.len();
    let mut s = 0.0;
    for i in 0..p {
        for j in 0..p {
            let d = a[i][j] - b[i][j];
            s += d * d;
        }
    }
    s.sqrt()
}

fn sample_covariance_f64(returns: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = returns.len();
    let p = returns[0].len();
    let mut mean = vec![0.0; p];
    for r in returns {
        for j in 0..p {
            mean[j] += r[j];
        }
    }
    for m in &mut mean {
        *m /= n as f64;
    }
    let mut s = vec![vec![0.0; p]; p];
    for r in returns {
        for i in 0..p {
            let di = r[i] - mean[i];
            for j in i..p {
                s[i][j] += di * (r[j] - mean[j]);
            }
        }
    }
    let dof = (n - 1) as f64;
    for i in 0..p {
        for j in i..p {
            let v = s[i][j] / dof;
            s[i][j] = v;
            s[j][i] = v;
        }
    }
    s
}

/// Local linear comparator toward scaled identity `(tr(S)/p) I_p`. The
/// covariance uses n-1 and the empirical squared-error sum uses n².
fn linear_identity_shrinkage(returns: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = returns.len();
    let p = returns[0].len();
    let s = sample_covariance_f64(returns);
    let mu = (0..p).map(|i| s[i][i]).sum::<f64>() / (p as f64);

    let mut mean = vec![0.0; p];
    for r in returns {
        for j in 0..p {
            mean[j] += r[j];
        }
    }
    for m in &mut mean {
        *m /= n as f64;
    }

    let mut delta_sq = 0.0;
    for (i, row_s) in s.iter().enumerate().take(p) {
        for (j, &sij) in row_s.iter().enumerate().take(p) {
            let target = if i == j { mu } else { 0.0 };
            let d = sij - target;
            delta_sq += d * d;
        }
    }
    delta_sq /= p as f64;

    let mut beta_bar = 0.0;
    for r in returns {
        let mut diff_sq = 0.0;
        for i in 0..p {
            let di = r[i] - mean[i];
            for j in 0..p {
                let dj = r[j] - mean[j];
                let d = di * dj - s[i][j];
                diff_sq += d * d;
            }
        }
        beta_bar += diff_sq / (p as f64);
    }
    let beta = (beta_bar / ((n as f64) * (n as f64))).min(delta_sq);
    let alpha = if delta_sq > 0.0 { beta / delta_sq } else { 0.0 };

    let mut out = vec![vec![0.0; p]; p];
    for i in 0..p {
        for j in 0..p {
            out[i][j] = (1.0 - alpha) * s[i][j] + if i == j { alpha * mu } else { 0.0 };
        }
    }
    out
}

/// Simulate returns from a multi-tier population covariance with a stepped spectrum.
fn build_population_cov_and_sample(
    p: usize,
    n: usize,
    rng: &mut DeterministicRng,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    // Orthogonal basis via QR of deterministic Gaussian matrix + log-spaced / clustered spectrum.
    let mut g_flat = Vec::with_capacity(p * p);
    for _ in 0..(p * p) {
        g_flat.push(rng.next_normal());
    }
    let q = DMatrix::from_row_slice(p, p, &g_flat).qr().q();
    let mut pop_eigs = Vec::with_capacity(p);
    for k in 0..p {
        let frac = (k as f64) / ((p - 1).max(1) as f64);
        // Three distinct eigenvalue clusters (0.2, 1.0, 5.0) — classic LW benchmark spectrum.
        let ev = if frac < 0.4 {
            0.20 + 0.05 * frac
        } else if frac < 0.8 {
            1.00 + 0.15 * frac
        } else {
            4.80 + 0.40 * frac
        };
        pop_eigs.push(ev);
    }

    let mut sigma_dm = DMatrix::zeros(p, p);
    for i in 0..p {
        for j in 0..p {
            let mut s = 0.0;
            for k in 0..p {
                s += q[(i, k)] * pop_eigs[k] * q[(j, k)];
            }
            sigma_dm[(i, j)] = s;
        }
    }
    let l_chol = Cholesky::new(sigma_dm.clone()).expect("SPD population").l();

    let mut returns = vec![vec![0.0; p]; n];
    for row in &mut returns {
        let mut z = DVector::zeros(p);
        for k in 0..p {
            z[k] = rng.next_normal();
        }
        let r = &l_chol * z;
        for j in 0..p {
            row[j] = r[j];
        }
    }

    let mut pop_cov = vec![vec![0.0; p]; p];
    for i in 0..p {
        for j in 0..p {
            pop_cov[i][j] = sigma_dm[(i, j)];
        }
    }
    (pop_cov, returns)
}

fn stein_and_skl_loss(est: &[Vec<f64>], pop: &[Vec<f64>]) -> (f64, f64) {
    let p = pop.len();
    let dm_est = DMatrix::from_row_slice(p, p, &est.iter().flatten().copied().collect::<Vec<_>>());
    let dm_pop = DMatrix::from_row_slice(p, p, &pop.iter().flatten().copied().collect::<Vec<_>>());
    let chol_pop = Cholesky::new(dm_pop.clone()).expect("SPD pop");
    let chol_est = Cholesky::new(dm_est.clone()).expect("SPD est");
    let pop_inv_est = chol_pop.solve(&dm_est);
    let est_inv_pop = chol_est.solve(&dm_pop);
    let tr_pop_inv_est: f64 = (0..p).map(|i| pop_inv_est[(i, i)]).sum();
    let tr_est_inv_pop: f64 = (0..p).map(|i| est_inv_pop[(i, i)]).sum();
    let logdet_pop: f64 = 2.0 * (0..p).map(|i| chol_pop.l()[(i, i)].ln()).sum::<f64>();
    let logdet_est: f64 = 2.0 * (0..p).map(|i| chol_est.l()[(i, i)].ln()).sum::<f64>();
    let stein = (tr_pop_inv_est - (logdet_est - logdet_pop)) / (p as f64) - 1.0;
    let skl = 0.5 * (tr_pop_inv_est + tr_est_inv_pop) / (p as f64) - 1.0;
    (stein, skl)
}

fn assert_spd_and_inverse_pair(cov: &[Vec<f64>], prec: &[Vec<f64>], tol: f64) {
    let p = cov.len();
    let flat_c: Vec<f64> = cov.iter().flatten().copied().collect();
    let flat_p: Vec<f64> = prec.iter().flatten().copied().collect();
    let dm_c = DMatrix::from_row_slice(p, p, &flat_c);
    let dm_p = DMatrix::from_row_slice(p, p, &flat_p);
    assert!(
        Cholesky::new(dm_c.clone()).is_some(),
        "shrunk_covariance must be SPD"
    );
    assert!(
        Cholesky::new(dm_p.clone()).is_some(),
        "shrunk_precision must be SPD"
    );

    let prod = &dm_c * &dm_p;
    for i in 0..p {
        for j in 0..p {
            let expected = if i == j { 1.0 } else { 0.0 };
            let err = (prod[(i, j)] - expected).abs();
            assert!(
                err < tol,
                "Sigma * Omega mismatch at ({i},{j}): got {}, err {err}",
                prod[(i, j)]
            );
        }
    }
}

// ============================================================================
// Test Group 1: Spectral Shrinkage Regular (p=12, n=60) & Singular (p=30, n=15)
// ============================================================================

#[test]
fn spectral_shrinkage_regular_and_singular_regimes_invariants() {
    // 1A. Regular regime: p = 12, n = 60
    let p_reg = 12;
    let n_reg = 60;
    let mut rng = DeterministicRng::new(0x2026_1124_0001);

    let mut loss_sample_reg = 0.0;
    let mut loss_lin_reg = 0.0;
    let mut loss_qis_reg = 0.0;
    let mut loss_lis_reg = 0.0;
    let mut loss_gis_reg = 0.0;
    let mut loss_ans_reg = 0.0;
    let trials = 16;

    for _ in 0..trials {
        let (pop_cov, returns) = build_population_cov_and_sample(p_reg, n_reg, &mut rng);
        let sample_cov = sample_covariance_f64(&returns);
        let lin_cov = linear_identity_shrinkage(&returns);
        let tr_sample: f64 = (0..p_reg).map(|i| sample_cov[i][i]).sum();

        loss_sample_reg += frobenius_diff(&sample_cov, &pop_cov);
        loss_lin_reg += frobenius_diff(&lin_cov, &pop_cov);

        for method in [
            ShrinkageMethod::Qis,
            ShrinkageMethod::Lis,
            ShrinkageMethod::Gis,
            ShrinkageMethod::AnsEpanechnikov,
        ] {
            let rep = shrink_sample_covariance(&returns, &SpectralShrinkageSpec::new(method))
                .expect("regular shrinkage must succeed");
            assert_eq!(rep.numerical_rank, p_reg);
            assert!(rep.shrunk_eigenvalues.iter().all(|&d| d > 0.0));
            assert!(rep.trace_preservation_error < 1e-12);
            let tr_shrunk: f64 = (0..p_reg).map(|i| rep.shrunk_covariance[i][i]).sum();
            assert!((tr_shrunk - tr_sample).abs() < 1e-12);
            assert_spd_and_inverse_pair(&rep.shrunk_covariance, &rep.shrunk_precision, 1e-11);

            let loss = frobenius_diff(&rep.shrunk_covariance, &pop_cov);
            match method {
                ShrinkageMethod::Qis => loss_qis_reg += loss,
                ShrinkageMethod::Lis => loss_lis_reg += loss,
                ShrinkageMethod::Gis => loss_gis_reg += loss,
                ShrinkageMethod::AnsEpanechnikov => loss_ans_reg += loss,
            }
        }
    }

    assert!(
        loss_qis_reg < loss_sample_reg && loss_qis_reg < loss_lin_reg,
        "QIS ({loss_qis_reg}) must beat sample ({loss_sample_reg}) and linear ({loss_lin_reg}) on p=12, n=60"
    );
    assert!(
        loss_ans_reg < loss_sample_reg && loss_ans_reg < loss_lin_reg,
        "ANS ({loss_ans_reg}) must beat sample ({loss_sample_reg}) and linear ({loss_lin_reg}) on p=12, n=60"
    );
    assert!(loss_lis_reg < loss_sample_reg);
    assert!(loss_gis_reg < loss_sample_reg && loss_gis_reg < loss_lin_reg);

    // 1B. High-dimensional singular regime: p = 30, n = 15 (c = 30 / 14 > 2)
    let p_sing = 30;
    let n_sing = 15;
    let mut loss_sample_sing = 0.0;
    let mut loss_lin_sing = 0.0;
    let mut loss_qis_sing = 0.0;
    let mut loss_lis_sing = 0.0;
    let mut loss_gis_sing = 0.0;
    let mut loss_ans_sing = 0.0;
    let mut stein_lin_sing = 0.0;
    let mut stein_lis_sing = 0.0;
    let mut skl_lin_sing = 0.0;
    let mut skl_gis_sing = 0.0;

    // Retain the original draws and average over a longer fixed stream. The
    // loss ordering is specific to this experiment, not a finite-sample bound.
    for _ in 0..128 {
        let (pop_cov, returns) = build_population_cov_and_sample(p_sing, n_sing, &mut rng);
        let sample_cov = sample_covariance_f64(&returns);
        let lin_cov = linear_identity_shrinkage(&returns);
        let tr_sample: f64 = (0..p_sing).map(|i| sample_cov[i][i]).sum();

        loss_sample_sing += frobenius_diff(&sample_cov, &pop_cov);
        loss_lin_sing += frobenius_diff(&lin_cov, &pop_cov);
        let (st_lin, sk_lin) = stein_and_skl_loss(&lin_cov, &pop_cov);
        stein_lin_sing += st_lin;
        skl_lin_sing += sk_lin;

        for method in [
            ShrinkageMethod::Qis,
            ShrinkageMethod::Lis,
            ShrinkageMethod::Gis,
            ShrinkageMethod::AnsEpanechnikov,
        ] {
            let rep = shrink_sample_covariance(&returns, &SpectralShrinkageSpec::new(method))
                .expect("singular QIS/LIS/GIS/ANS must succeed");
            assert_eq!(rep.numerical_rank, n_sing - 1);
            assert!(rep.concentration_ratio > 2.0);
            assert!(
                rep.shrunk_eigenvalues.iter().all(|&d| d > 1e-4),
                "{method:?} null-space shrunk eigenvalues must be strictly positive"
            );
            if matches!(method, ShrinkageMethod::Lis | ShrinkageMethod::Gis) {
                for w in rep.shrunk_eigenvalues.windows(2) {
                    assert!(
                        w[0] <= w[1] + 1e-12,
                        "{method:?} singular shrunk eigenvalues must be monotone non-decreasing: {:?}",
                        rep.shrunk_eigenvalues
                    );
                }
            }
            assert!(rep.trace_preservation_error < 1e-12);
            let tr_shrunk: f64 = (0..p_sing).map(|i| rep.shrunk_covariance[i][i]).sum();
            assert!((tr_shrunk - tr_sample).abs() < 1e-12);
            assert_spd_and_inverse_pair(&rep.shrunk_covariance, &rep.shrunk_precision, 1e-11);

            let loss = frobenius_diff(&rep.shrunk_covariance, &pop_cov);
            let (st, sk) = stein_and_skl_loss(&rep.shrunk_covariance, &pop_cov);
            match method {
                ShrinkageMethod::Qis => loss_qis_sing += loss,
                ShrinkageMethod::Lis => {
                    loss_lis_sing += loss;
                    stein_lis_sing += st;
                }
                ShrinkageMethod::Gis => {
                    loss_gis_sing += loss;
                    skl_gis_sing += sk;
                }
                ShrinkageMethod::AnsEpanechnikov => loss_ans_sing += loss,
            }
        }
    }

    assert!(
        loss_qis_sing < loss_sample_sing && loss_qis_sing < loss_lin_sing,
        "Singular QIS ({loss_qis_sing}) must beat sample ({loss_sample_sing}) and linear ({loss_lin_sing}) on p=30, n=15"
    );
    assert!(
        loss_lis_sing < loss_sample_sing && stein_lis_sing < stein_lin_sing,
        "Singular LIS must beat sample on Frobenius ({loss_lis_sing} vs {loss_sample_sing}) and linear on Stein loss ({stein_lis_sing} vs {stein_lin_sing})"
    );
    assert!(
        loss_gis_sing < loss_sample_sing && skl_gis_sing < skl_lin_sing,
        "Singular GIS must beat sample on Frobenius ({loss_gis_sing} vs {loss_sample_sing}) and linear on Symmetrized-KL loss ({skl_gis_sing} vs {skl_lin_sing})"
    );
    // Independent SVD of the centered panels, Appendix C ANS and
    // trace matching. Linear shrinkage wins on this particular stream.
    assert!(loss_lin_sing < loss_ans_sing && loss_ans_sing < loss_sample_sing);
    assert!((loss_ans_sing - 1_119.689_809_844_201_6).abs() < 2e-8);
}

#[test]
fn spectral_panel_is_invariant_to_common_risk_shifts() {
    fn variance<T: Real>(x: T, y: T) -> T {
        let shift = x * 1e190;
        let panel = [vec![shift + y], vec![shift + 1.], vec![shift + 1.]];
        shrink_sample_covariance(&panel, &SpectralShrinkageSpec::default())
            .unwrap()
            .sample_eigenvalues[0]
    }

    // The sample variance is (1−y)² / 3 even when the common risk
    // direction would overflow if squared in isolation.
    let v = variance(Dual2::<2>::variable(0., 0), Dual2::variable(0., 1));
    let (value, g, h) = common::eval_tape_hessian(&[0., 0.], |&[x, y]| variance(x, y));
    assert_eq!(v.val, variance(0., 0.));
    assert_eq!(value, v.val);
    assert_eq!(v.d1, [0., -2. / 3.]);
    assert_eq!(g, v.d1);
    assert_eq!(v.d2, [[0., 0.], [0., 2. / 3.]]);
    assert_eq!(h, v.d2);
}

#[test]
fn singular_ans_uses_the_epanechnikov_transform_at_zero() {
    // A single null mode and n unit modes isolate Eqs. (C.4), (C.5)
    // and (C.8) of Ledoit–Wolf (2020). The common trace scale cancels.
    type D = Dual2<1>;
    let n = 12;
    let mut cov = vec![vec![D::zero(); n + 1]; n + 1];
    for (i, row) in cov.iter_mut().enumerate().skip(1) {
        row[i] = D::one();
    }
    let h = D::variable(0.4, 0);
    let r = ql_portfolio::shrink_covariance_matrix_with_spec(
        &cov,
        n,
        &SpectralShrinkageSpec {
            method: ShrinkageMethod::AnsEpanechnikov,
            bandwidth_override: Some(h),
            demean: false,
        },
    )
    .unwrap();
    let ratio = r.shrunk_eigenvalues[0] / r.shrunk_eigenvalues[1];
    let one = D::one();
    let u = h * 5_f64.sqrt();
    let m0 = D::from_f64(0.3) / (h * h)
        + (one - one / (u * u)) * ((one + u) / (one - u)).ln() * 0.75 / u;
    let f0 = D::from_f64(std::f64::consts::PI * 0.75) / u;
    let expected = f0 * f0 * (n as f64) / m0;
    assert!((ratio.val - expected.val).abs() < 2e-12);
    assert!((ratio.d1[0] - expected.d1[0]).abs() < 2e-10);
    assert!((ratio.d2[0][0] - expected.d2[0][0]).abs() < 2e-8);
}

#[test]
fn distinct_modes_keep_inverse_gap_curvature() {
    type D = Dual2<2>;
    for method in [
        ShrinkageMethod::Qis,
        ShrinkageMethod::Lis,
        ShrinkageMethod::Gis,
        ShrinkageMethod::AnsEpanechnikov,
    ] {
        for b in [1.000_03, 1.000_01, 1.000_000_01, 1_f64.next_up()] {
            let gap = b - 1.;
            let x = D::variable(0., 0);
            let d = D::variable(0., 1);
            let cov = [vec![D::one() - d, x], vec![x, d + b]];
            let r = shrink_covariance_matrix(&cov, 100, method).unwrap();
            // The off-diagonal x moves the roots by ± x² / gap.
            for eigen in [&r.sample_eigenvalues, &r.shrunk_eigenvalues] {
                for e in eigen {
                    assert!(
                        (gap * e.d2[0][0] - 2. * e.d1[1]).abs() < 2e-10,
                        "{method:?} gap {gap:e}: {e:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn close_qis_modes_have_smooth_matrix_curvature() {
    fn report<T: Real>(x: T, b: f64, scale: f64) -> ql_portfolio::SpectralShrinkageReport<T> {
        let cov = [
            vec![T::from_f64(scale), x * scale],
            vec![x * scale, T::from_f64(b * scale)],
        ];
        let spec = SpectralShrinkageSpec {
            method: ShrinkageMethod::Qis,
            bandwidth_override: Some(T::from_f64(0.02)),
            demean: false,
        };
        ql_portfolio::shrink_covariance_matrix_with_spec(&cov, 100, &spec).unwrap()
    }
    // Independent 88-digit two-root QIS evaluation. With normalized
    // eigenvalues f₁,f₂, the first diagonal has curvature
    // 2(∂₂f₁−∂₁f₁+(f₂−f₁)/(b−1))/(b−1) in the off-diagonal entry.
    for (b, expected) in [
        (1.000_019, -5.623_888_529_179_072),
        (1.000_020, -5.919_876_091_196_488),
        (1.000_021, -6.215_862_961_116_87),
    ] {
        let (_, _, h) =
            common::eval_tape_hessian(&[0.], |&[x]| report(x, b, 1.).shrunk_covariance[0][0]);
        assert!((h[0][0] - expected).abs() < 1e-7);
        for scale in [2_f64.powi(-300), 1., 2_f64.powi(300)] {
            let r = report(Dual2::<1>::variable(0., 0), b, scale);
            let a = r.shrunk_covariance;
            let w = r.shrunk_precision;
            assert!((a[0][0].d2[0][0] / scale - expected).abs() < 1e-7);
            let product = a[0][0] * w[0][0] + a[0][1] * w[1][0];
            assert!((product.val - 1.).abs() < 1e-13);
            assert!(product.d2[0][0].abs() < 1e-9);
            let bar = loewner_spectral_vjp_with_spec(
                &[vec![scale, 0.], vec![0., scale * b]],
                100,
                &SpectralShrinkageSpec {
                    bandwidth_override: Some(0.02),
                    ..Default::default()
                },
                &[vec![0., 1.], vec![0., 0.]],
            )
            .unwrap();
            assert!((bar[0][1] + bar[1][0] - a[0][1].d1[0] / scale).abs() < 1e-10);
        }
    }
}

#[test]
fn close_pair_tracks_bandwidth_and_is_invariant_to_a_common_variance_scale() {
    type D = Dual2<3>;
    let x = D::variable(0., 0);
    let scale = D::variable(1., 2);
    let z = D::zero();
    let cov = [
        vec![scale, x, z],
        vec![x, scale * 1.000_000_4, z],
        vec![z, z, scale * 0.3],
    ];
    // Differentiate the two rows of the normalized 3-mode kernel in h,
    // then divide their difference by the spectral gap (88-digit reference).
    for (method, expected) in [
        (ShrinkageMethod::Qis, 6.711_238_082_936_756),
        (ShrinkageMethod::AnsEpanechnikov, 4.067_522_235_856_883),
    ] {
        let r = ql_portfolio::shrink_covariance_matrix_with_spec(
            &cov,
            100,
            &SpectralShrinkageSpec {
                method,
                bandwidth_override: Some(D::variable(0.002, 1)),
                demean: false,
            },
        )
        .unwrap();
        let sigma = r.shrunk_covariance[0][1];
        assert!((sigma.d2[0][1] - expected).abs() < 2e-8);
        assert!(sigma.d2[0][2].abs() < 2e-8);
    }
}

#[test]
fn spectral_shrinkage_error_guards() {
    assert_eq!(
        shrink_covariance_matrix::<f64>(&[], 10, ShrinkageMethod::Qis).unwrap_err(),
        SpectralShrinkageError::InvalidDimensions
    );
    let asym = vec![vec![1.0, 0.4], vec![0.2, 1.0]];
    assert_eq!(
        shrink_covariance_matrix(&asym, 10, ShrinkageMethod::Qis).unwrap_err(),
        SpectralShrinkageError::NonSymmetricCovariance
    );
    let non_fin = vec![vec![1.0, f64::NAN], vec![f64::NAN, 1.0]];
    assert_eq!(
        shrink_covariance_matrix(&non_fin, 10, ShrinkageMethod::Qis).unwrap_err(),
        SpectralShrinkageError::NonFiniteInput
    );

    // 1x1 degenerate asset universe invariants across shrinkage and HMV
    let one_by_one = vec![vec![0.04_f64]];
    let rep1 = shrink_covariance_matrix(&one_by_one, 20, ShrinkageMethod::Qis).unwrap();
    assert!((rep1.shrunk_covariance[0][0] - 0.04).abs() < 1e-15);
    assert!((rep1.shrunk_precision[0][0] - 25.0).abs() < 1e-13);
    assert_eq!(rep1.numerical_rank, 1);

    let hmv1 = solve_hierarchical_minimum_variance(&HierarchicalMinimumVarianceSpec::min_variance(
        one_by_one, 0.5,
    ))
    .unwrap();
    assert!((hmv1.weights[0] - 1.0).abs() < 1e-15);
}

// ============================================================================
// Test Group 2: Loewner / Daleckii–Krein JVP, VJP & Dual2 Curvature (Distinct + Confluent)
// ============================================================================

fn scalar_spectral_probe<T: Real>(rep: &ql_portfolio::SpectralShrinkageReport<T>) -> T {
    let p = rep.shrunk_covariance.len();
    let mut val = T::zero();
    for i in 0..p {
        let wi = 0.35 * ((i + 1) as f64) - 0.5;
        for j in 0..p {
            let vj = -0.25 * ((j + 2) as f64) + 0.7;
            val += rep.shrunk_covariance[i][j] * (wi * vj);
            val += rep.shrunk_precision[i][j] * (0.15 * (wi + 0.2) * (vj - 0.1));
        }
    }
    val
}

#[test]
fn loewner_sensitivities_distinct_and_singular_match_finite_differences() {
    let mut rng = DeterministicRng::new(0x5150_ABCD);
    let (_, returns) = build_population_cov_and_sample(5, 25, &mut rng);
    let base_cov = sample_covariance_f64(&returns);
    let p = 5;
    let n_eff = 24;

    // 4 symmetric basis perturbation directions (both diagonal and dense off-diagonal).
    let mut dirs = vec![vec![vec![0.0; p]; p]; 4];
    for (a, dir_a) in dirs.iter_mut().enumerate() {
        for i in 0..p {
            for j in i..p {
                let v = (((a + 1) * (i + 2) * (j + 3)) as f64 * 0.73).sin() * 0.15;
                dir_a[i][j] = v;
                dir_a[j][i] = v;
            }
        }
    }

    fn perturbed_cov<T: Real>(
        base_cov: &[Vec<f64>],
        dirs: &[Vec<Vec<f64>>],
        th: &[T],
    ) -> Vec<Vec<T>> {
        let p = base_cov.len();
        (0..p)
            .map(|i| {
                (0..p)
                    .map(|j| {
                        dirs.iter()
                            .zip(th)
                            .fold(T::from_f64(base_cov[i][j]), |acc, (d, &t)| {
                                acc + t * T::from_f64(d[i][j])
                            })
                    })
                    .collect()
            })
            .collect()
    }

    for method in [
        ShrinkageMethod::Qis,
        ShrinkageMethod::Lis,
        ShrinkageMethod::Gis,
        ShrinkageMethod::AnsEpanechnikov,
    ] {
        // 1) Forward-mode Dual<4> JVP, Dual2<4> full Hessian, and Reverse-mode ArenaTape VJP
        let eval_probe = |th: &[Dual<4>; 4]| {
            scalar_spectral_probe(
                &shrink_covariance_matrix(&perturbed_cov(&base_cov, &dirs, th), n_eff, method)
                    .unwrap(),
            )
        };
        let eval_probe_d2 = |th: &[Dual2<4>; 4]| {
            scalar_spectral_probe(
                &shrink_covariance_matrix(&perturbed_cov(&base_cov, &dirs, th), n_eff, method)
                    .unwrap(),
            )
        };
        let (out_d1, out_d2) = common::eval_dual_and_dual2(&[0.0; 4], eval_probe, eval_probe_d2);
        let grad_vjp = common::eval_tape_vjp(&[0.0; 4], |th| {
            scalar_spectral_probe(
                &shrink_covariance_matrix(&perturbed_cov(&base_cov, &dirs, th), n_eff, method)
                    .unwrap(),
            )
        });

        // Pure covariance-only cotangent check on loewner_spectral_vjp:
        let mut upstream_adj = vec![vec![0.0; p]; p];
        for (i, row_adj) in upstream_adj.iter_mut().enumerate() {
            let wi = 0.35 * ((i + 1) as f64) - 0.5;
            for (j, cell) in row_adj.iter_mut().enumerate() {
                let vj = -0.25 * ((j + 2) as f64) + 0.7;
                *cell = wi * vj;
            }
        }
        let vjp_mat = loewner_spectral_vjp(&base_cov, n_eff, method, &upstream_adj).unwrap();

        // 3) Compare against high-accuracy central finite differences
        let eval_theta = |th: &[f64; 4]| -> (f64, f64) {
            let r = shrink_covariance_matrix(&perturbed_cov(&base_cov, &dirs, th), n_eff, method)
                .unwrap();
            let mut cov_only = 0.0;
            for i in 0..p {
                for j in 0..p {
                    cov_only += r.shrunk_covariance[i][j] * upstream_adj[i][j];
                }
            }
            (scalar_spectral_probe(&r), cov_only)
        };

        let eps1 = 2e-6;
        let eps2 = 2e-4;
        let f0 = eval_theta(&[0.0; 4]).0;

        for a in 0..4 {
            let fd_grad = common::central_fd_grad(|t| eval_theta(t).0, &[0.0; 4], a, eps1);
            let fd_cov_grad = common::central_fd_grad(|t| eval_theta(t).1, &[0.0; 4], a, eps1);

            let mut vjp_dir = 0.0;
            for i in 0..p {
                for j in 0..p {
                    vjp_dir += vjp_mat[i][j] * dirs[a][i][j];
                }
            }

            assert!(
                (out_d1.d[a] - fd_grad).abs() < 1e-7,
                "{method:?} Dual JVP mismatch dir {a}: got {}, fd {fd_grad}",
                out_d1.d[a]
            );
            assert!(
                (out_d2.d1[a] - fd_grad).abs() < 1e-7,
                "{method:?} Dual2 d1 mismatch dir {a}"
            );
            assert!(
                (grad_vjp[a] - fd_grad).abs() < 1e-7,
                "{method:?} ArenaTape VJP mismatch dir {a}: got {}, fd {fd_grad}",
                grad_vjp[a]
            );
            assert!(
                (vjp_dir - fd_cov_grad).abs() < 1e-7,
                "{method:?} loewner_spectral_vjp mismatch dir {a}: got {vjp_dir}, fd {fd_cov_grad}"
            );
        }
        common::assert_hessian_matches_fd(
            &format!("{method:?} Dual2"),
            &out_d2.d2,
            |t| eval_theta(t).0,
            &[0.0; 4],
            f0,
            eps2,
            1e-5,
        );
    }

    // Also test end-to-end `shrink_sample_covariance` in singular p > n regime (p = 8, n = 5)!
    let (_, sing_returns) = build_population_cov_and_sample(8, 5, &mut rng);
    let mut ret_d2: Vec<Vec<Dual2<2>>> = sing_returns
        .iter()
        .map(|row| row.iter().map(|&v| Dual2::from_f64(v)).collect())
        .collect();
    ret_d2[0][1].d1[0] = 1.0;
    ret_d2[2][5].d1[1] = 1.0;

    let rep_sing_d2 =
        shrink_sample_covariance(&ret_d2, &SpectralShrinkageSpec::new(ShrinkageMethod::Qis))
            .unwrap();
    let probe_sing = scalar_spectral_probe(&rep_sing_d2);

    let eval_sing_ret = |d: &[f64; 2]| -> f64 {
        let mut r = sing_returns.clone();
        r[0][1] += d[0];
        r[2][5] += d[1];
        let rep = shrink_sample_covariance(&r, &SpectralShrinkageSpec::new(ShrinkageMethod::Qis))
            .unwrap();
        scalar_spectral_probe(&rep)
    };
    let r0 = eval_sing_ret(&[0.0; 2]);
    let h1 = 1e-6;
    let h2 = 1.5e-4;
    let fd_g0 = common::central_fd_grad(eval_sing_ret, &[0.0; 2], 0, h1);
    let fd_g1 = common::central_fd_grad(eval_sing_ret, &[0.0; 2], 1, h1);
    let fd_h00 = common::central_fd_hessian_2nd(eval_sing_ret, &[0.0; 2], r0, 0, 0, h2);
    let fd_h01 = common::central_fd_hessian_2nd(eval_sing_ret, &[0.0; 2], r0, 0, 1, h2);
    assert!((probe_sing.val - r0).abs() < 1e-13);
    assert!((probe_sing.d1[0] - fd_g0).abs() < 1e-7);
    assert!((probe_sing.d1[1] - fd_g1).abs() < 1e-7);
    assert!((probe_sing.d2[0][0] - fd_h00).abs() < 1e-5);
    assert!((probe_sing.d2[0][1] - fd_h01).abs() < 1e-5);
}

#[test]
fn loewner_sensitivities_degenerate_confluent_eigenvalues_match_fd() {
    // Construct an exact confluent covariance matrix with BOTH a multiplicity-2 eigenspace (0.18)
    // AND a multiplicity-3 triple-degenerate eigenspace (0.55) rotated by a dense orthogonal matrix Q!
    let p = 5;
    let n_eff = 30;
    let mut rng = DeterministicRng::new(0xC04F_10E4);
    let mut g_flat = Vec::with_capacity(p * p);
    for _ in 0..(p * p) {
        g_flat.push(rng.next_normal());
    }
    let q = DMatrix::from_row_slice(p, p, &g_flat).qr().q();
    let deg_eigs = [0.18, 0.18, 0.55, 0.55, 0.55];
    let mut base_cov = vec![vec![0.0; p]; p];
    for i in 0..p {
        for j in 0..p {
            let mut s = 0.0;
            for k in 0..p {
                s += q[(i, k)] * deg_eigs[k] * q[(j, k)];
            }
            base_cov[i][j] = s;
        }
    }

    // Perturbation directions that split the repeated eigenvalues AND mix across eigenspaces.
    let mut dirs = vec![vec![vec![0.0; p]; p]; 3];
    for (a, dir_a) in dirs.iter_mut().enumerate() {
        for i in 0..p {
            for j in i..p {
                let v = (((a + 2) * (i + 1) + 3 * (j + 2)) as f64 * 1.17).cos() * 0.12;
                dir_a[i][j] = v;
                dir_a[j][i] = v;
            }
        }
    }

    fn eval_perturbed<T: Real>(
        base_cov: &[Vec<f64>],
        dirs: &[Vec<Vec<f64>>],
        th: &[T; 3],
        n_eff: usize,
        method: ShrinkageMethod,
    ) -> T {
        let p = base_cov.len();
        let cov: Vec<Vec<T>> = (0..p)
            .map(|i| {
                (0..p)
                    .map(|j| {
                        dirs.iter()
                            .zip(th)
                            .fold(T::from_f64(base_cov[i][j]), |acc, (d, &t)| {
                                acc + t * T::from_f64(d[i][j])
                            })
                    })
                    .collect()
            })
            .collect();
        scalar_spectral_probe(&shrink_covariance_matrix(&cov, n_eff, method).unwrap())
    }

    for method in [
        ShrinkageMethod::Qis,
        ShrinkageMethod::Gis,
        ShrinkageMethod::AnsEpanechnikov,
    ] {
        let th_d2: [Dual2<3>; 3] = std::array::from_fn(|a| Dual2::variable(0.0, a));
        let out_d2 = eval_perturbed(&base_cov, &dirs, &th_d2, n_eff, method);
        assert!(out_d2.all_lanes_finite(), "confluent Dual2 must be finite");
        let grad_vjp = common::eval_tape_vjp(&[0.0; 3], |th| {
            eval_perturbed(&base_cov, &dirs, th, n_eff, method)
        });
        let eval_theta = |th: &[f64; 3]| eval_perturbed(&base_cov, &dirs, th, n_eff, method);
        let f0 = eval_theta(&[0.0; 3]);
        for a in 0..3 {
            let fd_g = common::central_fd_grad(eval_theta, &[0.0; 3], a, 1e-6);
            assert!(
                (out_d2.d1[a] - fd_g).abs() < 1e-7,
                "confluent {method:?} JVP mismatch dir {a}: got {}, fd {fd_g}",
                out_d2.d1[a]
            );
            assert!(
                (grad_vjp[a] - fd_g).abs() < 1e-7,
                "confluent {method:?} ArenaTape VJP mismatch dir {a}"
            );
        }
        common::assert_hessian_matches_fd(
            &format!("confluent {method:?}"),
            &out_d2.d2,
            eval_theta,
            &[0.0; 3],
            f0,
            1.5e-4,
            1e-5,
        );
    }
}

// ============================================================================
// Test Group 3: HMV Exact Boundary Theorems (\gamma = 0 == HRP, \gamma = 1 == Markowitz)
// ============================================================================

#[test]
fn hmv_exact_boundary_theorems_with_negative_short_weights() {
    // High-correlation 4-asset portfolio with heterogeneous volatilities where exact unconstrained
    // minimum-variance w* = \Sigma^{-1} 1 / (1^T \Sigma^{-1} 1) has genuine negative short weight < -0.25!
    // Asset 0 has high vol (0.35) and high correlation (0.90) with lower-vol Asset 1 (0.18), so
    // exact minimum variance shorts Asset 0 heavily to hedge factor risk!
    let vols = [0.35, 0.18, 0.22, 0.15];
    let corr = [
        [1.00, 0.90, 0.65, 0.45],
        [0.90, 1.00, 0.60, 0.40],
        [0.65, 0.60, 1.00, 0.75],
        [0.45, 0.40, 0.75, 1.00],
    ];
    let p = 4;
    let mut cov = vec![vec![0.0; p]; p];
    for i in 0..p {
        for j in 0..p {
            cov[i][j] = vols[i] * vols[j] * corr[i][j];
        }
    }

    // 1. \gamma = 0, u = 1 matches classical HRP (`try_hierarchical_risk_parity`) to < 1e-12!
    let hrp_ref = try_hierarchical_risk_parity(&cov).expect("valid HRP");
    let hmv_0 = solve_hierarchical_minimum_variance(
        &HierarchicalMinimumVarianceSpec::min_variance(cov.clone(), 0.0),
    )
    .expect("valid HMV(0)");

    assert!((hmv_0.weights.iter().sum::<f64>() - 1.0).abs() < 1e-14);
    for i in 0..p {
        assert!(
            (hmv_0.weights[i] - hrp_ref.weights[i]).abs() < 1e-12,
            "HMV(0) weight[{i}] = {} != HRP weight[{i}] = {}",
            hmv_0.weights[i],
            hrp_ref.weights[i]
        );
    }

    // Also verify on a larger 6-asset portfolio that HMV(0) matches recursive bisection Schur-HRP(0)
    // on the seriated covariance to < 1e-12 AND HMV(1) with non-uniform signal u recovers exact
    // \Sigma^{-1} u / (1^T \Sigma^{-1} u) with deep short positions!
    let flat4: Vec<f64> = cov.iter().flatten().copied().collect();
    let dm4 = DMatrix::from_row_slice(p, p, &flat4);
    let ones4 = DVector::from_element(p, 1.0);
    let inv_ones4 = dm4.clone().lu().solve(&ones4).unwrap();
    let markowitz_mv: Vec<f64> = (&inv_ones4 / inv_ones4.sum()).iter().copied().collect();
    let min_mv_w = markowitz_mv.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(
        min_mv_w < -0.15,
        "test fixture must have genuine Markowitz short weight < -0.15, got {min_mv_w}"
    );

    // 2. \gamma = 1, u = 1 matches exact Markowitz minimum-variance to < 1e-12 despite short weights!
    for linkage in [HmvLinkage::Single, HmvLinkage::Ward] {
        let hmv_1 = solve_hierarchical_minimum_variance(&HierarchicalMinimumVarianceSpec {
            covariance: cov.clone(),
            signal: None,
            gamma: 1.0,
            tree: None,
            linkage,
        })
        .expect("valid HMV(1)");
        assert!((hmv_1.weights.iter().sum::<f64>() - 1.0).abs() < 1e-14);
        for i in 0..p {
            assert!(
                (hmv_1.weights[i] - markowitz_mv[i]).abs() < 1e-12,
                "HMV(1) ({linkage:?}) weight[{i}] = {} != exact Markowitz {}",
                hmv_1.weights[i],
                markowitz_mv[i]
            );
        }
    }

    // 3. \gamma = 1 with general signal vector u != 1 and 6 assets (where intermediate child sums
    // pass near zero / go negative!) matches \Sigma^{-1} u / (1^T \Sigma^{-1} u) to < 1e-12!
    let p6 = 6;
    let vols6 = [0.32, 0.19, 0.28, 0.16, 0.25, 0.14];
    let mut cov6 = vec![vec![0.0; p6]; p6];
    for i in 0..p6 {
        for j in 0..p6 {
            let rho = if i == j {
                1.0
            } else {
                0.82_f64.powi((i as i32 - j as i32).abs())
            };
            cov6[i][j] = vols6[i] * vols6[j] * rho;
        }
    }
    let u6 = vec![-0.04, 0.09, -0.02, 0.11, 0.03, 0.08];
    let dm6 = DMatrix::from_row_slice(p6, p6, &cov6.iter().flatten().copied().collect::<Vec<_>>());
    let inv_u6 = dm6.lu().solve(&DVector::from_column_slice(&u6)).unwrap();
    let exact_markowitz_u6: Vec<f64> = (&inv_u6 / inv_u6.sum()).iter().copied().collect();
    assert!(
        exact_markowitz_u6
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
            < -0.25
    );

    let hmv6_1 = solve_hierarchical_minimum_variance(&HierarchicalMinimumVarianceSpec {
        covariance: cov6.clone(),
        signal: Some(u6),
        gamma: 1.0,
        tree: None,
        linkage: HmvLinkage::Single,
    })
    .unwrap();
    for i in 0..p6 {
        assert!(
            (hmv6_1.weights[i] - exact_markowitz_u6[i]).abs() < 1e-12,
            "6-asset signal HMV(1) mismatch at {i}: got {}, expected {}",
            hmv6_1.weights[i],
            exact_markowitz_u6[i]
        );
    }

    // Verify 6-asset HMV(0) matches recursive Schur-HRP(0) on the seriated covariance to < 1e-12:
    let hmv6_0 = solve_hierarchical_minimum_variance(
        &HierarchicalMinimumVarianceSpec::min_variance(cov6.clone(), 0.0),
    )
    .unwrap();
    let mut ser_cov6 = vec![vec![0.0; p6]; p6];
    for (a, &ia) in hmv6_0.seriated_order.iter().enumerate() {
        for (b, &ib) in hmv6_0.seriated_order.iter().enumerate() {
            ser_cov6[a][b] = cov6[ia][ib];
        }
    }
    let schur_hrp_0 = try_schur_complementary_hrp(&SchurHrpSpec {
        covariance: ser_cov6,
        gamma: 0.0,
    })
    .unwrap();
    for (pos, &orig) in hmv6_0.seriated_order.iter().enumerate() {
        assert!(
            (hmv6_0.weights[orig] - schur_hrp_0.weights[pos]).abs() < 1e-12,
            "6-asset HMV(0) must match recursive bisection HRP at asset {orig}"
        );
    }

    // 4. Cross-validated optimal \hat{\gamma}^* \in [0, 1] and Dual sensitivity wrt \gamma.
    let mut rng = DeterministicRng::new(0x4433_2211);
    let (_, noisy_ret) = build_population_cov_and_sample(6, 24, &mut rng);
    let gamma_star = estimate_optimal_hmv_gamma(&noisy_ret, HmvLinkage::Single).unwrap();
    assert!(
        (0.0..=1.0).contains(&gamma_star),
        "optimal gamma must lie in [0, 1], got {gamma_star}"
    );

    let g_dual = Dual::<1>::variable(0.45, 0);
    let cov_dual: Vec<Vec<Dual<1>>> = cov
        .iter()
        .map(|r| r.iter().map(|&v| Dual::from_f64(v)).collect())
        .collect();
    let rep_g = solve_hierarchical_minimum_variance(
        &HierarchicalMinimumVarianceSpec::min_variance(cov_dual, g_dual),
    )
    .unwrap();
    let eps = 1e-6;
    let rp = solve_hierarchical_minimum_variance(&HierarchicalMinimumVarianceSpec::min_variance(
        cov.clone(),
        0.45 + eps,
    ))
    .unwrap();
    let rm = solve_hierarchical_minimum_variance(&HierarchicalMinimumVarianceSpec::min_variance(
        cov,
        0.45 - eps,
    ))
    .unwrap();
    let fd_var_g = (rp.portfolio_variance - rm.portfolio_variance) / (2.0 * eps);
    assert!((rep_g.portfolio_variance.d[0] - fd_var_g).abs() < 1e-8);
}

// ============================================================================
// Test Group 4: Vecchia Knot NCO Normal Woodbury Path & Collinear Fallback Path
// ============================================================================

#[test]
fn hmv_damping_has_closed_unit_domain() {
    for gamma in [0_f64.next_down(), 1_f64.next_up()] {
        let p = HierarchicalMinimumVarianceSpec::min_variance(vec![vec![1.]], gamma);
        assert_eq!(
            solve_hierarchical_minimum_variance(&p),
            Err(SchurAllocationError::InvalidInput)
        );
    }
}

#[test]
fn vecchia_knot_and_cluster_rank_are_independent_of_asset_units() {
    // Either knot recovers the exact two-asset covariance. The
    // short position for positive correlation is unconstrained.
    for vol in [1e-8, 1e-100, 1e-154] {
        let a = vol * vol;
        for rho in [0., 0.3, -0.6] {
            let c = vol * rho;
            let denom = 1. + a - 2. * c;
            let second = (a - c) / denom;
            let variance = a * (1. - rho * rho) / denom;
            let cov = vec![vec![a, c], vec![c, 1.]];
            for clusters in [1, 2] {
                for knot in [0, 1] {
                    let mut spec = VecchiaKnotNcoSpec::new(cov.clone(), clusters, 1);
                    spec.knot_indices = Some(vec![knot]);
                    let r = solve_vecchia_knot_nco(&spec).unwrap();
                    assert!(!r.used_rank_deficient_fallback);
                    assert_eq!(r.vecchia_covariance, cov);
                    assert!((r.min_capacitance_determinant - (1. - rho * rho)).abs() < 1e-14);
                    assert!((r.weights[1] / second - 1.).abs() < 1e-13);
                    assert!((r.portfolio_variance / variance - 1.).abs() < 1e-13);
                }
            }
        }
    }
}

#[test]
fn vecchia_preserves_risk_in_small_modes_and_signal_scaling() {
    fn second<T: Real>(x: T, m: usize, knot: usize, scale: f64) -> T {
        let a = x * x * 1e-16;
        let mut spec =
            VecchiaKnotNcoSpec::new(vec![vec![a, T::zero()], vec![T::zero(), T::one()]], m, 1);
        spec.knot_indices = Some(vec![knot]);
        spec.expected_returns = Some(vec![T::from_f64(scale); 2]);
        solve_vecchia_knot_nco(&spec).unwrap().weights[1] * 1e16
    }
    for m in [1, 2] {
        // The second weight is a/(1+a), with a = 1e-16 x².
        for knot in [0, 1] {
            let d = second(Dual2::<1>::variable(1., 0), m, knot, 1.);
            let (v, g, h) = common::eval_tape_hessian(&[1.], |&[x]| second(x, m, knot, 1.));
            for (actual, expected) in [
                (v, 1.),
                (g[0], 2.),
                (h[0][0], 2.),
                (d.val, 1.),
                (d.d1[0], 2.),
                (d.d2[0][0], 2.),
            ] {
                assert!((actual - expected).abs() < 2e-13, "{m} {knot}: {actual}");
            }
            for scale in [1e-300, 1.7e308] {
                assert!((second(1., m, knot, scale) - 1.).abs() < 1e-13);
            }
        }
        let mut p = VecchiaKnotNcoSpec::new(vec![vec![1., 0.], vec![0., 2.]], m, 1);
        p.expected_returns = Some(vec![1.7e308; 2]);
        let r = solve_vecchia_knot_nco(&p).unwrap();
        assert!((r.weights[0] - 2. / 3.).abs() < 1e-14);
    }
}

#[test]
fn vecchia_knot_nco_woodbury_and_collinear_fallback_beat_naive_markowitz_oos() {
    // True 2-factor + 4-sector block covariance model (p = 16, n = 26 noisy training samples).
    let p = 16;
    let n_train = 26;
    let mut pop_cov = vec![vec![0.0; p]; p];
    for (i, row_cov) in pop_cov.iter_mut().enumerate() {
        let sec_i = i / 4;
        let beta_mkt_i = 0.8 + 0.04 * (i as f64);
        for (j, cell) in row_cov.iter_mut().enumerate() {
            let sec_j = j / 4;
            let beta_mkt_j = 0.8 + 0.04 * (j as f64);
            let mut c = 0.04 * beta_mkt_i * beta_mkt_j;
            if sec_i == sec_j {
                c += 0.025;
            }
            if i == j {
                c += 0.03 + 0.003 * ((i % 4) as f64);
            }
            *cell = c;
        }
    }

    // 4A. Normal well-conditioned Woodbury path on population covariance
    let rep_normal = solve_vecchia_knot_nco(&VecchiaKnotNcoSpec::new(pop_cov.clone(), 4, 2))
        .expect("normal Woodbury path must succeed");
    assert!(
        !rep_normal.used_rank_deficient_fallback,
        "well-conditioned covariance must take fast Woodbury path"
    );
    assert!(rep_normal.min_capacitance_determinant > 1e-10);
    assert!((rep_normal.weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);

    // 4B. Rank-deficient collinear knot fallback path:
    // Make asset 1 nearly perfectly collinear with asset 0 and pass both [0, 1] as knots!
    let mut collinear_cov = pop_cov.clone();
    for j in 0..p {
        collinear_cov[1][j] = collinear_cov[0][j];
        collinear_cov[j][1] = collinear_cov[j][0];
    }
    collinear_cov[1][1] = collinear_cov[0][0] + 1e-13;

    let mut fallback_spec = VecchiaKnotNcoSpec::new(collinear_cov.clone(), 4, 2);
    fallback_spec.knot_indices = Some(vec![0, 1]);
    let rep_fallback =
        solve_vecchia_knot_nco(&fallback_spec).expect("collinear knot fallback must succeed");
    assert!(
        rep_fallback.used_rank_deficient_fallback,
        "collinear knots must trigger explicit rank-deficient fallback path"
    );
    assert!((rep_fallback.weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert!(rep_fallback.weights.iter().all(|w| w.is_finite()));

    // Also test collinear non-knot asset (asset 2 == asset 0 while knot is [0], making capacitance det -> 0):
    let mut cap_singular_cov = pop_cov.clone();
    for j in 0..p {
        cap_singular_cov[2][j] = cap_singular_cov[0][j];
        cap_singular_cov[j][2] = cap_singular_cov[j][0];
    }
    cap_singular_cov[2][2] = cap_singular_cov[0][0] + 1e-13;
    let mut cap_spec = VecchiaKnotNcoSpec::new(cap_singular_cov, 4, 1);
    cap_spec.knot_indices = Some(vec![0]);
    cap_spec.clusters = Some(vec![
        vec![0, 4, 8, 12],
        vec![2, 1, 5, 9],
        vec![3, 6, 10, 13],
        vec![7, 11, 14, 15],
    ]);
    let rep_cap_fb = solve_vecchia_knot_nco(&cap_spec).unwrap();
    assert!(rep_cap_fb.used_rank_deficient_fallback);
    assert!(rep_cap_fb.min_capacitance_determinant <= 1e-10);
    assert!((rep_cap_fb.weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);

    // 4C. Out-of-sample true portfolio variance benchmark across Monte Carlo trials (p=16, n=26):
    // Both normal Woodbury Vecchia NCO AND collinear-knot fallback Vecchia NCO must beat naive sample Markowitz!
    let pop_dm =
        DMatrix::from_row_slice(p, p, &pop_cov.iter().flatten().copied().collect::<Vec<_>>());
    let l_pop = Cholesky::new(pop_dm.clone()).unwrap().l();
    let true_var = |w: &[f64]| -> f64 {
        let wv = DVector::from_column_slice(w);
        wv.dot(&(&pop_dm * &wv))
    };

    let mut rng = DeterministicRng::new(0x7788_99AA);
    let mut oos_var_naive = 0.0;
    let mut oos_var_vecchia_woodbury = 0.0;
    let mut oos_var_vecchia_fallback = 0.0;
    let mc_trials = 24;

    for _ in 0..mc_trials {
        let mut sample_ret = vec![vec![0.0; p]; n_train];
        for row in &mut sample_ret {
            let mut z = DVector::zeros(p);
            for k in 0..p {
                z[k] = rng.next_normal();
            }
            let r = &l_pop * z;
            for j in 0..p {
                row[j] = r[j];
            }
        }
        let s_cov = sample_covariance_f64(&sample_ret);

        // Naive sample Markowitz min-variance: S^{-1} 1 / (1^T S^{-1} 1)
        let s_dm =
            DMatrix::from_row_slice(p, p, &s_cov.iter().flatten().copied().collect::<Vec<_>>());
        let inv1 = s_dm.lu().solve(&DVector::from_element(p, 1.0)).unwrap();
        let w_naive: Vec<f64> = (&inv1 / inv1.sum()).iter().copied().collect();
        oos_var_naive += true_var(&w_naive);

        // Normal Woodbury Vecchia NCO
        let rep_w = solve_vecchia_knot_nco(&VecchiaKnotNcoSpec::new(s_cov.clone(), 4, 2)).unwrap();
        assert!(!rep_w.used_rank_deficient_fallback);
        oos_var_vecchia_woodbury += true_var(&rep_w.weights);

        // Collinear-knot fallback Vecchia NCO (duplicate knot shock on asset 1)
        let mut s_coll = s_cov;
        for j in 0..p {
            s_coll[1][j] = s_coll[0][j];
            s_coll[j][1] = s_coll[j][0];
        }
        s_coll[1][1] = s_coll[0][0] + 1e-13;
        let mut fb_s = VecchiaKnotNcoSpec::new(s_coll, 4, 2);
        fb_s.knot_indices = Some(vec![0, 1]);
        let rep_fb = solve_vecchia_knot_nco(&fb_s).unwrap();
        assert!(rep_fb.used_rank_deficient_fallback);
        oos_var_vecchia_fallback += true_var(&rep_fb.weights);
    }

    assert!(
        oos_var_vecchia_woodbury < oos_var_naive,
        "Woodbury Vecchia NCO OOS var ({oos_var_vecchia_woodbury}) must beat naive sample Markowitz ({oos_var_naive})"
    );
    assert!(
        oos_var_vecchia_fallback < oos_var_naive,
        "Fallback Vecchia NCO OOS var ({oos_var_vecchia_fallback}) must beat naive sample Markowitz ({oos_var_naive})"
    );
}

// ============================================================================
// Test Group 5: Multi-Period Constrained Convex Allocation & Active-Face KKT IFT
// ============================================================================

fn build_multi_period_fixture(kappa_scale: f64) -> MultiPeriodConvexAllocationSpec<f64> {
    let h_len = 4;
    let p = 6;
    let expected_returns = vec![
        vec![0.09, 0.03, -0.02, 0.07, 0.04, 0.01],
        vec![0.06, 0.08, 0.01, -0.01, 0.05, 0.02],
        vec![0.02, 0.05, 0.07, 0.04, -0.02, 0.06],
        vec![0.05, 0.04, 0.03, 0.06, 0.05, 0.02],
    ];

    let mut base_cov = vec![vec![0.0; p]; p];
    let vols = [0.22, 0.18, 0.25, 0.16, 0.20, 0.15];
    for i in 0..p {
        for j in 0..p {
            let rho = if i == j {
                1.0
            } else {
                0.35_f64.powi((i as i32 - j as i32).abs())
            };
            base_cov[i][j] = vols[i] * vols[j] * rho;
        }
    }
    let covariances: Vec<Vec<Vec<f64>>> = (0..h_len)
        .map(|h| {
            let mult = 1.0 + 0.08 * (h as f64);
            base_cov
                .iter()
                .map(|row| row.iter().map(|&v| v * mult).collect())
                .collect()
        })
        .collect();

    let mut tc_mat = vec![vec![0.0; p]; p];
    for i in 0..p {
        tc_mat[i][i] = 1.0 + 0.2 * (i as f64);
        if i + 1 < p {
            tc_mat[i][i + 1] = 0.15;
            tc_mat[i + 1][i] = 0.15;
        }
    }

    // Two linear factor-neutrality columns B \in R^{6 x 2} (zero-sum / non-collinear with 1_6
    // so 1^T w_h = 1 and B^T w_h = 0 is strictly feasible inside [-0.15, 0.50]^6!).
    let factor_exposure_matrix = vec![
        vec![1.0, 0.5],
        vec![-1.0, 0.5],
        vec![0.6, -1.0],
        vec![-0.6, 0.4],
        vec![0.4, -0.2],
        vec![-0.4, -0.2],
    ];

    MultiPeriodConvexAllocationSpec {
        expected_returns,
        covariances,
        initial_weights: vec![1.0 / 6.0; p],
        risk_aversion: 3.5,
        turnover_penalties: vec![
            0.8 * kappa_scale,
            1.0 * kappa_scale,
            1.2 * kappa_scale,
            1.5 * kappa_scale,
        ],
        transaction_cost_matrix: Some(tc_mat),
        smooth_tc_rates: Some(vec![0.0015; p]),
        smooth_tc_eps: 1e-2,
        lower_bounds: vec![-0.10; p],
        upper_bounds: vec![0.45; p],
        factor_exposure_matrix,
    }
}

#[test]
fn multi_period_convex_allocation_constraints_turnover_and_kkt_ift() {
    // 5A. Feasibility, KKT residual < 1e-11, budget < 1e-12, box bounds, factor neutrality < 1e-11,
    // and monotone turnover reduction with increasing \kappa_h!
    let spec_low = build_multi_period_fixture(0.2);
    let spec_mid = build_multi_period_fixture(2.0);
    let spec_high = build_multi_period_fixture(20.0);

    let rep_low = solve_multi_period_convex_allocation(&spec_low).unwrap();
    let rep_mid = solve_multi_period_convex_allocation(&spec_mid).unwrap();
    let rep_high = solve_multi_period_convex_allocation(&spec_high).unwrap();

    for rep in [&rep_low, &rep_mid, &rep_high] {
        assert!(
            rep.kkt_residual < 1e-11,
            "KKT residual must be < 1e-11, got {}",
            rep.kkt_residual
        );
        assert!(rep.max_budget_error < 1e-12);
        assert!(rep.max_factor_exposure_abs < 1e-11);

        for wh in &rep.weights_trajectory {
            let sum_w: f64 = wh.iter().sum();
            assert!((sum_w - 1.0).abs() < 1e-12);
            for (i, &wi) in wh.iter().enumerate() {
                assert!(wi >= spec_mid.lower_bounds[i] - 1e-12);
                assert!(wi <= spec_mid.upper_bounds[i] + 1e-12);
            }
            for col in 0..2 {
                let f_exp: f64 = spec_mid
                    .factor_exposure_matrix
                    .iter()
                    .zip(wh)
                    .map(|(row, &wi)| row[col] * wi)
                    .sum();
                assert!(
                    f_exp.abs() < 1e-11,
                    "factor neutrality violated at col {col}: {f_exp}"
                );
            }
        }
    }

    assert!(
        rep_low.total_turnover > rep_mid.total_turnover
            && rep_mid.total_turnover > rep_high.total_turnover,
        "turnover must decrease monotonically with kappa: {} > {} > {}",
        rep_low.total_turnover,
        rep_mid.total_turnover,
        rep_high.total_turnover
    );

    // Check infeasible constraint rejection (e.g. factor column == 1_p contradicting 1^T w = 1):
    let mut bad_spec = spec_mid.clone();
    bad_spec.factor_exposure_matrix = vec![vec![2.0]; 6];
    assert_eq!(
        solve_multi_period_convex_allocation(&bad_spec).unwrap_err(),
        ql_portfolio::SchurAllocationError::InfeasibleConstraints
    );

    // 5B. Active-face reduced KKT IFT sensitivities (Dual, Dual2, ArenaTape) wrt
    // (\mu_h, \Sigma_h, w_0, \lambda, \kappa_h) vs central finite differences (< 1e-6)!
    // Note: spec_low has active box bounds AND free interior variables simultaneously!
    let base = spec_low;
    fn probe_trajectory<T: Real>(rep: &ql_portfolio::MultiPeriodConvexAllocationReport<T>) -> T {
        // Weighted linear + quadratic probe of trajectory weights + total_net_utility
        let mut s = rep.total_net_utility * 0.4;
        for (h, wh) in rep.weights_trajectory.iter().enumerate() {
            for (i, &w) in wh.iter().enumerate() {
                let c = 0.17 * ((h + 1) as f64) - 0.11 * ((i + 1) as f64);
                s += w * c + w * w * 0.05;
            }
        }
        s
    }

    // Parameterize 5 perturbations simultaneously:
    // lane 0: \mu_{0, 0}
    // lane 1: symmetric (\Sigma_1)_{0, 3} and (\Sigma_1)_{3, 0} + diagonal (\Sigma_1)_{0, 0}
    // lane 2: initial weight w_{0, 1} (and -w_{0, 2})
    // lane 3: risk_aversion \lambda
    // lane 4: turnover_penalties \kappa_0
    fn eval_perturbed_multi<T: Real>(
        base: &MultiPeriodConvexAllocationSpec<f64>,
        th: &[T; 5],
    ) -> T {
        let lift1 = |v: &[f64]| v.iter().map(|&x| T::from_f64(x)).collect::<Vec<_>>();
        let lift2 = |m: &[Vec<f64>]| m.iter().map(|r| lift1(r)).collect::<Vec<_>>();
        let mut expected_returns = lift2(&base.expected_returns);
        expected_returns[0][0] += th[0];
        let mut covariances: Vec<_> = base.covariances.iter().map(|m| lift2(m)).collect();
        covariances[1][0][0] += th[1] * T::from_f64(0.5);
        covariances[1][0][3] += th[1] * T::from_f64(0.2);
        covariances[1][3][0] += th[1] * T::from_f64(0.2);
        let mut initial_weights = lift1(&base.initial_weights);
        initial_weights[1] += th[2];
        initial_weights[2] -= th[2];
        let mut turnover_penalties = lift1(&base.turnover_penalties);
        turnover_penalties[0] += th[4];
        let spec = MultiPeriodConvexAllocationSpec {
            expected_returns,
            covariances,
            initial_weights,
            risk_aversion: T::from_f64(base.risk_aversion) + th[3],
            turnover_penalties,
            transaction_cost_matrix: base.transaction_cost_matrix.as_ref().map(|tc| lift2(tc)),
            smooth_tc_rates: base.smooth_tc_rates.as_ref().map(|r| lift1(r)),
            smooth_tc_eps: base.smooth_tc_eps,
            lower_bounds: lift1(&base.lower_bounds),
            upper_bounds: lift1(&base.upper_bounds),
            factor_exposure_matrix: lift2(&base.factor_exposure_matrix),
        };
        probe_trajectory(&solve_multi_period_convex_allocation(&spec).unwrap())
    }

    let (out_d1, out_d2) = common::eval_dual_and_dual2(
        &[0.0; 5],
        |th| eval_perturbed_multi(&base, th),
        |th| eval_perturbed_multi(&base, th),
    );
    let grad_vjp = common::eval_tape_vjp(&[0.0; 5], |th| eval_perturbed_multi(&base, th));
    let eval_f64 = |th: &[f64; 5]| eval_perturbed_multi(&base, th);
    let f0 = eval_f64(&[0.0; 5]);
    for a in 0..5 {
        let fd_g = common::central_fd_grad(eval_f64, &[0.0; 5], a, 1e-6);
        assert!(
            (out_d1.d[a] - fd_g).abs() < 1e-7,
            "Multi-period Dual JVP mismatch param {a}: got {}, fd {fd_g}",
            out_d1.d[a]
        );
        assert!(
            (out_d2.d1[a] - fd_g).abs() < 1e-7,
            "Multi-period Dual2 d1 mismatch param {a}"
        );
        assert!(
            (grad_vjp[a] - fd_g).abs() < 1e-7,
            "Multi-period ArenaTape VJP mismatch param {a}: got {}, fd {fd_g}",
            grad_vjp[a]
        );
    }
    common::assert_hessian_matches_fd(
        "Multi-period Dual2",
        &out_d2.d2,
        eval_f64,
        &[0.0; 5],
        f0,
        2e-5,
        1e-6,
    );
}

#[test]
fn spectral_shrinkage_collinear_scale_relative_psd_and_vjp_rank_guards() {
    // 1. Collinear rank-1 matrix (p = 2 <= n_eff = 100, r = 1): Qis and AnsEpanechnikov must
    // preserve +100% correlation sign, eigenvalue ordering, and equal-weight portfolio variance.
    let collinear = vec![vec![0.04, 0.04], vec![0.04, 0.04]];
    for method in [ShrinkageMethod::Qis, ShrinkageMethod::AnsEpanechnikov] {
        let rep = shrink_covariance_matrix(&collinear, 100, method).unwrap();
        assert_eq!(rep.numerical_rank, 1);
        assert!(
            rep.shrunk_eigenvalues[0] > 0.0
                && rep.shrunk_eigenvalues[0] < rep.shrunk_eigenvalues[1],
            "{method:?} inverted collinear spectrum: {:?}",
            rep.shrunk_eigenvalues
        );
        let s = &rep.shrunk_covariance;
        let corr = s[0][1] / (s[0][0] * s[1][1]).sqrt();
        assert!(
            corr > 0.99,
            "{method:?} flipped collinear correlation: {corr}"
        );
        let ew_var = 0.25 * (s[0][0] + s[1][1] + 2.0 * s[0][1]);
        assert!(
            (ew_var - 0.04).abs() < 1e-4,
            "{method:?} distorted equal-weight variance: {ew_var}"
        );
        assert!(rep.trace_preservation_error < 1e-13);
    }

    // 2. Mixed singular + collinear (p = 4 > n_eff = 3, r = 2): null modes must stay strictly
    // below active shrunk eigenvalues and preserve positive correlation in both 2x2 blocks.
    let block_collinear = vec![
        vec![0.04, 0.04, 0.0, 0.0],
        vec![0.04, 0.04, 0.0, 0.0],
        vec![0.0, 0.0, 0.09, 0.09],
        vec![0.0, 0.0, 0.09, 0.09],
    ];
    for method in [
        ShrinkageMethod::Qis,
        ShrinkageMethod::Lis,
        ShrinkageMethod::Gis,
        ShrinkageMethod::AnsEpanechnikov,
    ] {
        let rep = shrink_covariance_matrix(&block_collinear, 3, method).unwrap();
        assert_eq!(rep.numerical_rank, 2);
        let min_active = rep.shrunk_eigenvalues[2].min(rep.shrunk_eigenvalues[3]);
        assert!(
            rep.shrunk_eigenvalues[0] < min_active && rep.shrunk_eigenvalues[1] < min_active,
            "{method:?} null modes exceeded active modes: {:?}",
            rep.shrunk_eigenvalues
        );
        assert!(
            rep.shrunk_covariance[0][1] > 0.0 && rep.shrunk_covariance[2][3] > 0.0,
            "{method:?} flipped block correlations: {:?}",
            rep.shrunk_covariance
        );
    }

    // 3. Scale-relative PSD check rejects indefinite matrices at small variance scales and zero matrices.
    let small_indef = vec![vec![1e-8, 2e-8], vec![2e-8, 1e-8]];
    assert_eq!(
        shrink_covariance_matrix(&small_indef, 100, ShrinkageMethod::Qis).unwrap_err(),
        SpectralShrinkageError::InvalidDimensions
    );
    let zero_cov = vec![vec![0.0, 0.0], vec![0.0, 0.0]];
    assert_eq!(
        shrink_covariance_matrix(&zero_cov, 100, ShrinkageMethod::Qis).unwrap_err(),
        SpectralShrinkageError::InvalidDimensions
    );
    // Degenerate n_eff == 0 guard still rejects invalid sample size for Lis/Gis as well.
    for method in [ShrinkageMethod::Lis, ShrinkageMethod::Gis] {
        assert_eq!(
            shrink_covariance_matrix(&collinear, 0, method).unwrap_err(),
            SpectralShrinkageError::InvalidDimensions
        );
    }

    // 4. Rank-deficient covariance & loewner_spectral_vjp succeed cleanly for Lis/Gis
    // with SPD output, positive correlation preservation, and exact trace cotangent (I -> I).
    let eye2 = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
    for method in [ShrinkageMethod::Lis, ShrinkageMethod::Gis] {
        let rep = shrink_covariance_matrix(&collinear, 100, method).unwrap();
        assert_eq!(rep.numerical_rank, 1);
        assert!(
            rep.shrunk_eigenvalues[0] > 0.0
                && rep.shrunk_eigenvalues[0] < rep.shrunk_eigenvalues[1]
        );
        assert!(rep.shrunk_covariance[0][1] > 0.0);
        let vjp = loewner_spectral_vjp(&collinear, 100, method, &eye2).unwrap();
        assert!((vjp[0][0] - 1.0).abs() < 1e-12 && (vjp[1][1] - 1.0).abs() < 1e-12);
        assert!(vjp[0][1].abs() < 1e-12 && vjp[1][0].abs() < 1e-12);
    }
}

#[test]
fn multi_period_simplex_corner_licq_and_scale_relative_tc_psd() {
    // 1. Simplex corner w* = [1, 0] with perturbation on lower_bounds[1]:
    // LICQ releases the redundant upper bound w0 <= 1 so 1^T dw = 0 holds in Dual, Dual2, and TapeVar.
    fn eval_corner<T: Real>(l1: T) -> (Vec<T>, T) {
        let spec = MultiPeriodConvexAllocationSpec {
            expected_returns: vec![vec![T::from_f64(0.20), T::from_f64(0.01)]],
            covariances: vec![vec![
                vec![T::from_f64(0.04), T::zero()],
                vec![T::zero(), T::from_f64(0.04)],
            ]],
            initial_weights: vec![T::from_f64(0.5), T::from_f64(0.5)],
            risk_aversion: T::one(),
            turnover_penalties: vec![T::zero()],
            transaction_cost_matrix: None,
            smooth_tc_rates: None,
            smooth_tc_eps: 1e-4,
            lower_bounds: vec![T::zero(), l1],
            upper_bounds: vec![T::one(), T::one()],
            factor_exposure_matrix: vec![],
        };
        let rep = solve_multi_period_convex_allocation(&spec).unwrap();
        (rep.weights_trajectory[0].clone(), rep.total_net_utility)
    }

    let (w_d1, u_d1) = eval_corner(Dual::<1>::variable(0.0, 0));
    assert!((w_d1[0].val - 1.0).abs() < 1e-12 && w_d1[1].val.abs() < 1e-12);
    assert!(
        (w_d1[0].d[0] - (-1.0)).abs() < 1e-10 && (w_d1[1].d[0] - 1.0).abs() < 1e-10,
        "corner Dual dw/dl1 = [{}, {}]",
        w_d1[0].d[0],
        w_d1[1].d[0]
    );
    assert!((w_d1[0].d[0] + w_d1[1].d[0]).abs() < 1e-10);
    assert!(
        (u_d1.d[0] - (-0.15)).abs() < 1e-10,
        "corner Dual du/dl1 = {}",
        u_d1.d[0]
    );

    let (w_d2, u_d2) = eval_corner(Dual2::<1>::variable(0.0, 0));
    assert!((w_d2[0].d1[0] - (-1.0)).abs() < 1e-10 && (w_d2[1].d1[0] - 1.0).abs() < 1e-10);
    assert!((w_d2[0].d2[0][0]).abs() < 1e-10 && (w_d2[1].d2[0][0]).abs() < 1e-10);
    assert!((u_d2.d1[0] - (-0.15)).abs() < 1e-10);
    assert!((u_d2.d2[0][0] - (-0.08)).abs() < 1e-10);

    let grad_u_tape = common::eval_tape_vjp(&[0.0], |th| eval_corner(th[0]).1)[0];
    let grad_w0_tape = common::eval_tape_vjp(&[0.0], |th| eval_corner(th[0]).0[0])[0];
    assert!((grad_u_tape - (-0.15)).abs() < 1e-10);
    assert!((grad_w0_tape - (-1.0)).abs() < 1e-10);

    // Mirror perturbation on upper_bounds[0] at the same corner: w0 = u0, w1 = 1 - u0, du/du0 = +0.15.
    let spec_ub = MultiPeriodConvexAllocationSpec {
        expected_returns: vec![vec![Dual::<1>::from_f64(0.20), Dual::from_f64(0.01)]],
        covariances: vec![vec![
            vec![Dual::from_f64(0.04), Dual::zero()],
            vec![Dual::zero(), Dual::from_f64(0.04)],
        ]],
        initial_weights: vec![Dual::from_f64(0.5), Dual::from_f64(0.5)],
        risk_aversion: Dual::one(),
        turnover_penalties: vec![Dual::zero()],
        transaction_cost_matrix: None,
        smooth_tc_rates: None,
        smooth_tc_eps: 1e-4,
        lower_bounds: vec![Dual::zero(), Dual::zero()],
        upper_bounds: vec![Dual::variable(1.0, 0), Dual::one()],
        factor_exposure_matrix: vec![],
    };
    let rep_ub = solve_multi_period_convex_allocation(&spec_ub).unwrap();
    let w_ub = &rep_ub.weights_trajectory[0];
    assert!((w_ub[0].d[0] - 1.0).abs() < 1e-10 && (w_ub[1].d[0] - (-1.0)).abs() < 1e-10);
    assert!((w_ub[0].d[0] + w_ub[1].d[0]).abs() < 1e-10);
    assert!((rep_ub.total_net_utility.d[0] - 0.15).abs() < 1e-10);

    // 2. Scale-relative PSD check rejects small-scale indefinite transaction_cost_matrix.
    let bad_tc_spec = MultiPeriodConvexAllocationSpec {
        expected_returns: vec![vec![0.20, 0.01]],
        covariances: vec![vec![vec![0.04, 0.0], vec![0.0, 0.04]]],
        initial_weights: vec![0.5, 0.5],
        risk_aversion: 1.0,
        turnover_penalties: vec![1.0],
        transaction_cost_matrix: Some(vec![vec![1e-9, 2e-9], vec![2e-9, 1e-9]]),
        smooth_tc_rates: None,
        smooth_tc_eps: 1e-4,
        lower_bounds: vec![0.0, 0.0],
        upper_bounds: vec![1.0, 1.0],
        factor_exposure_matrix: vec![],
    };
    assert_eq!(
        solve_multi_period_convex_allocation(&bad_tc_spec).unwrap_err(),
        SchurAllocationError::NonPositiveDefinite
    );
    let zero_diag_indef = MultiPeriodConvexAllocationSpec {
        transaction_cost_matrix: Some(vec![vec![0.0, 1e-12], vec![1e-12, 0.0]]),
        ..bad_tc_spec.clone()
    };
    assert_eq!(
        solve_multi_period_convex_allocation(&zero_diag_indef).unwrap_err(),
        SchurAllocationError::NonPositiveDefinite
    );
    let zero_tc = MultiPeriodConvexAllocationSpec {
        transaction_cost_matrix: Some(vec![vec![0.0, 0.0], vec![0.0, 0.0]]),
        ..bad_tc_spec
    };
    assert!(solve_multi_period_convex_allocation(&zero_tc).is_ok());
}

#[test]
fn singular_lis_and_gis_spd_monotonicity_continuity_and_loewner_vjp() {
    let mut rng = DeterministicRng::new(0x1156_1522);

    // 1. Continuity across p ≈ n_eff on fixed SPD matrix (n_eff sweeps p+2 .. p-2)
    // and across sample panels transitioning from regular (p < n_eff) to singular (p > n_eff).
    let p_cont = 8;
    let (pop_cov, _) = build_population_cov_and_sample(p_cont, 30, &mut rng);
    for method in [ShrinkageMethod::Lis, ShrinkageMethod::Gis] {
        let mut prev_eigs: Option<Vec<f64>> = None;
        for n_eff in [p_cont + 2, p_cont + 1, p_cont, p_cont - 1, p_cont - 2] {
            let rep = shrink_covariance_matrix(&pop_cov, n_eff, method).unwrap();
            assert_spd_and_inverse_pair(&rep.shrunk_covariance, &rep.shrunk_precision, 1e-11);
            assert!(rep.trace_preservation_error < 1e-12);
            for w in rep.shrunk_eigenvalues.windows(2) {
                assert!(
                    w[0] <= w[1] + 1e-12,
                    "{method:?} n_eff={n_eff} non-monotone: {:?}",
                    rep.shrunk_eigenvalues
                );
            }
            if let Some(prev) = prev_eigs {
                let max_jump = rep
                    .shrunk_eigenvalues
                    .iter()
                    .zip(&prev)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_jump < 0.75,
                    "{method:?} discontinuous jump {max_jump} across n_eff={n_eff}"
                );
            }
            prev_eigs = Some(rep.shrunk_eigenvalues);
        }

        // Transition across sample sizes n_obs = p+3 down to p-2 (crossing p == n_eff).
        let (_, full_rets) = build_population_cov_and_sample(p_cont, p_cont + 4, &mut rng);
        for n_obs in [
            p_cont + 3,
            p_cont + 2,
            p_cont + 1,
            p_cont,
            p_cont - 1,
            p_cont - 2,
        ] {
            let rep =
                shrink_sample_covariance(&full_rets[..n_obs], &SpectralShrinkageSpec::new(method))
                    .unwrap();
            assert_eq!(rep.numerical_rank, p_cont.min(n_obs - 1));
            assert_spd_and_inverse_pair(&rep.shrunk_covariance, &rep.shrunk_precision, 1e-11);
            for w in rep.shrunk_eigenvalues.windows(2) {
                assert!(w[0] <= w[1] + 1e-12);
            }
        }
    }

    // 2. Exact block Loewner / Daleckii-Krein VJP, Dual, Dual2 Hessian, and ArenaTape VJP
    // in the singular p > n_eff regime (p = 8, n = 5, n_eff = 4, c = 2.0).
    let p = 8;
    let n_obs = 5;
    let n_eff = n_obs - 1;
    let (_, sing_returns) = build_population_cov_and_sample(p, n_obs, &mut rng);
    let base_cov = sample_covariance_f64(&sing_returns);

    // Upstream cotangent G for covariance-only scalar L = <G, \hat{\Sigma}>.
    let mut upstream_adj = vec![vec![0.0; p]; p];
    for (i, row_adj) in upstream_adj.iter_mut().enumerate() {
        let wi = 0.25 * ((i + 1) as f64) - 0.7;
        for (j, cell) in row_adj.iter_mut().enumerate() {
            let vj = -0.3 * ((j + 2) as f64) + 0.9;
            *cell = wi * vj;
        }
    }

    // Dense congruence matrix K rotating eigenvectors across nullspace-positive blocks and
    // perturbing positive eigenvalues while staying strictly on the rank-r PSD manifold.
    let mut k_mat = DMatrix::zeros(p, p);
    for i in 0..p {
        for j in 0..p {
            k_mat[(i, j)] = (((i + 1) * 5 + (j + 2) * 3) as f64 * 0.61).sin() * 0.2;
        }
    }
    let s0_dm = DMatrix::from_row_slice(
        p,
        p,
        &base_cov.iter().flatten().copied().collect::<Vec<_>>(),
    );
    // d/dtheta [(I + theta K) S0 (I + theta K)^T]|_{theta=0} = K S0 + S0 K^T
    let ds_cong = &k_mat * &s0_dm + &s0_dm * k_mat.transpose();

    for method in [ShrinkageMethod::Lis, ShrinkageMethod::Gis] {
        let rep0 =
            shrink_sample_covariance(&sing_returns, &SpectralShrinkageSpec::new(method)).unwrap();
        assert_eq!(rep0.numerical_rank, n_eff);
        assert_spd_and_inverse_pair(&rep0.shrunk_covariance, &rep0.shrunk_precision, 1e-11);
        for w in rep0.shrunk_eigenvalues.windows(2) {
            assert!(w[0] <= w[1] + 1e-12);
        }
        // Null modes (0..p-r) must be strictly positive, equal, and below positive bulk.
        let n_null = p - n_eff;
        for j in 1..n_null {
            assert!((rep0.shrunk_eigenvalues[j] - rep0.shrunk_eigenvalues[0]).abs() < 1e-14);
        }
        assert!(rep0.shrunk_eigenvalues[0] > 0.0);
        assert!(rep0.shrunk_eigenvalues[0] < rep0.shrunk_eigenvalues[n_null]);

        // 2a. Congruence direction check for loewner_spectral_vjp vs central FD.
        let vjp_mat = loewner_spectral_vjp(&base_cov, n_eff, method, &upstream_adj).unwrap();
        let mut vjp_cong = 0.0;
        for i in 0..p {
            for j in 0..p {
                vjp_cong += vjp_mat[i][j] * ds_cong[(i, j)];
            }
        }
        let eval_cong = |th: f64| -> f64 {
            let m = DMatrix::identity(p, p) + &k_mat * th;
            let s_th = &m * &s0_dm * m.transpose();
            let cov_th: Vec<Vec<f64>> = (0..p)
                .map(|i| {
                    (0..p)
                        .map(|j| 0.5 * (s_th[(i, j)] + s_th[(j, i)]))
                        .collect()
                })
                .collect();
            let r = shrink_covariance_matrix(&cov_th, n_eff, method).unwrap();
            let mut acc = 0.0;
            for i in 0..p {
                for j in 0..p {
                    acc += r.shrunk_covariance[i][j] * upstream_adj[i][j];
                }
            }
            acc
        };
        let eps = 2e-6;
        let fd_cong = (eval_cong(eps) - eval_cong(-eps)) / (2.0 * eps);
        assert!(
            (vjp_cong - fd_cong).abs() < 1e-7,
            "singular {method:?} block Loewner VJP mismatch on congruence: got {vjp_cong}, fd {fd_cong}"
        );

        // 2b. End-to-end return-matrix Dual, Dual2 full Hessian, TapeVar VJP, and loewner_spectral_vjp.
        let eval_ret_generic = |th: &[Dual<2>; 2]| {
            let mut r: Vec<Vec<Dual<2>>> = sing_returns
                .iter()
                .map(|row| row.iter().map(|&v| Dual::from_f64(v)).collect())
                .collect();
            r[0][1] += th[0];
            r[2][5] += th[1];
            scalar_spectral_probe(
                &shrink_sample_covariance(&r, &SpectralShrinkageSpec::new(method)).unwrap(),
            )
        };
        let eval_ret_d2 = |th: &[Dual2<2>; 2]| {
            let mut r: Vec<Vec<Dual2<2>>> = sing_returns
                .iter()
                .map(|row| row.iter().map(|&v| Dual2::from_f64(v)).collect())
                .collect();
            r[0][1] += th[0];
            r[2][5] += th[1];
            scalar_spectral_probe(
                &shrink_sample_covariance(&r, &SpectralShrinkageSpec::new(method)).unwrap(),
            )
        };
        let (out_d1, out_d2) =
            common::eval_dual_and_dual2(&[0.0; 2], eval_ret_generic, eval_ret_d2);
        let grad_tape = common::eval_tape_vjp(&[0.0; 2], |th| {
            let mut r: Vec<Vec<TapeVar<f64>>> = sing_returns
                .iter()
                .map(|row| row.iter().map(|&v| TapeVar::from_f64(v)).collect())
                .collect();
            r[0][1] += th[0];
            r[2][5] += th[1];
            scalar_spectral_probe(
                &shrink_sample_covariance(&r, &SpectralShrinkageSpec::new(method)).unwrap(),
            )
        });
        let eval_ret_f64 = |d: &[f64; 2]| -> f64 {
            let mut r = sing_returns.clone();
            r[0][1] += d[0];
            r[2][5] += d[1];
            scalar_spectral_probe(
                &shrink_sample_covariance(&r, &SpectralShrinkageSpec::new(method)).unwrap(),
            )
        };
        let f0 = eval_ret_f64(&[0.0; 2]);
        for a in 0..2 {
            let fd_g = common::central_fd_grad(eval_ret_f64, &[0.0; 2], a, 1e-6);
            assert!(
                (out_d1.d[a] - fd_g).abs() < 1e-7,
                "singular {method:?} Dual grad dir {a}: got {}, fd {fd_g}",
                out_d1.d[a]
            );
            assert!((out_d2.d1[a] - fd_g).abs() < 1e-7);
            assert!(
                (grad_tape[a] - fd_g).abs() < 1e-7,
                "singular {method:?} TapeVar grad dir {a}: got {}, fd {fd_g}",
                grad_tape[a]
            );
        }
        common::assert_hessian_matches_fd(
            &format!("singular {method:?} Dual2"),
            &out_d2.d2,
            eval_ret_f64,
            &[0.0; 2],
            f0,
            1.5e-4,
            1e-5,
        );
    }
}

#[test]
fn multi_asset_ac_checks_schedule_and_variance() {
    let mut spec = MultiAssetAlmgrenChrissSpec {
        initial_inventory: vec![1., 1.],
        horizon: 1.,
        num_steps: 2,
        covariance: vec![vec![1., 0.], vec![0., 1.]],
        temporary_impact: vec![vec![1., 0.], vec![0., 1.]],
        permanent_impact: vec![vec![0.; 2]; 2],
        risk_aversion: 0.,
    };
    let report = try_multi_asset_almgren_chriss_execution(&spec).unwrap();
    assert_eq!(report.times, [0., 0.5, 1.]);
    assert_eq!(report.inventory_schedule[1], [0.5, 0.5]);
    assert_eq!(report.cost_variance, 0.25);
    for num_steps in [usize::MAX, usize::MAX / 2 + 2, usize::MAX / 4] {
        spec.num_steps = num_steps;
        assert_eq!(
            try_multi_asset_almgren_chriss_execution(&spec),
            Err(AllocationError::InvalidDimensions)
        );
    }
    spec.num_steps = 2;
    spec.horizon = f64::from_bits(1);
    assert!(try_multi_asset_almgren_chriss_execution(&spec).is_err());
    spec.horizon = 1.;
    spec.covariance = vec![vec![1., -2.], vec![-2., 1.]];
    assert!(try_multi_asset_almgren_chriss_execution(&spec).is_err());
}

#[test]
fn multi_asset_ac_hedged_variance_preserves_curvature() {
    fn hedged<T: Real>(first: T) -> MultiAssetAlmgrenChrissSpec<T> {
        let c = T::from_f64;
        MultiAssetAlmgrenChrissSpec {
            initial_inventory: vec![first, c(0.33)],
            horizon: c(1.),
            num_steps: 2,
            covariance: vec![vec![c(1.), c(-1.)], vec![c(-1.), c(1.)]],
            temporary_impact: vec![vec![c(1.), c(0.)], vec![c(0.), c(1.)]],
            permanent_impact: vec![vec![c(0.); 2]; 2],
            risk_aversion: c(0.1),
        }
    }

    let report = try_multi_asset_almgren_chriss_execution(&hedged(0.33)).unwrap();
    assert!((report.expected_cost - 0.2178).abs() < 1e-14);
    let x = &report.inventory_schedule[1];
    assert_eq!(report.cost_variance, 0.5 * (x[0] - x[1]).powi(2));

    let ad =
        try_multi_asset_almgren_chriss_execution(&hedged(Dual2::<1>::variable(0.33, 0))).unwrap();
    let x = &ad.inventory_schedule[1];
    let spread = x[0] - x[1];
    let expected = spread * spread * 0.5;
    assert_eq!(ad.cost_variance.val, expected.val);
    assert!((ad.cost_variance.d1[0] - expected.d1[0]).abs() < 1e-15);
    assert!((ad.cost_variance.d2[0][0] - expected.d2[0][0]).abs() < 1e-14);
    assert!(ad.cost_variance.d2[0][0] > 0.);
}

#[test]
fn multi_asset_ac_one_step_validates_inputs_and_cost_jets() {
    let c = Dual2::<1>::from_value;
    let mut spec = MultiAssetAlmgrenChrissSpec {
        initial_inventory: vec![Dual2::variable(3., 0)],
        horizon: c(2.),
        num_steps: 1,
        covariance: vec![vec![c(0.04)]],
        temporary_impact: vec![vec![c(1.5)]],
        permanent_impact: vec![vec![c(0.125)]],
        risk_aversion: c(0.2),
    };
    // One trade has no holding risk and costs eta * X^2 / T.
    let report = try_multi_asset_almgren_chriss_execution(&spec).unwrap();
    assert_eq!(report.cost_variance.into_parts(), c(0.).into_parts());
    assert_eq!(report.expected_cost.val, 6.75);
    assert_eq!(report.expected_cost.d1, [4.5]);
    assert_eq!(report.expected_cost.d2, [[1.5]]);
    spec.covariance[0][0].d1[0] = f64::NAN;
    assert_eq!(
        try_multi_asset_almgren_chriss_execution(&spec),
        Err(AllocationError::InvalidDimensions)
    );
    spec.covariance[0][0] = c(0.04);
    spec.initial_inventory[0] = c(f64::MAX);
    assert!(try_multi_asset_almgren_chriss_execution(&spec).is_err());
}

#[test]
fn schur_hrp_oas_nco_and_multi_asset_ac_rollback_tape_on_err() {
    let guard = TapeScope::guard();
    let (v04, v01, v10, v_hor, v_nan) = TapeScope::with_active(|t| {
        (
            t.input(0.04),
            t.input(0.01),
            t.input(1.0),
            t.input(1.0),
            t.input(f64::NAN),
        )
    });
    let z = TapeVar::zero();
    let nodes_before = TapeScope::with_active(|t| t.len());

    // 1. try_schur_complementary_hrp: valid first 2x2 block records ops, singular second 2x2 block fails.
    let bad_schur_cov = vec![
        vec![v04, z, z, z],
        vec![z, v04, z, z],
        vec![z, z, v04, v04],
        vec![z, z, v04, v04],
    ];
    let err_schur = try_schur_complementary_hrp(&SchurHrpSpec {
        covariance: bad_schur_cov,
        gamma: TapeVar::from_f64(0.5),
    })
    .unwrap_err();
    assert_eq!(err_schur, AllocationError::SingularCovariance);
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        nodes_before,
        "try_schur_complementary_hrp must roll back tape on Err"
    );

    // 2. try_nested_clustered_optimization_weights: singular sub-cluster fails after recording ops.
    let bad_nco_cov = vec![vec![v04, z, z], vec![z, v04, v04], vec![z, v04, v04]];
    let err_nco = try_nested_clustered_optimization_weights(&NestedClusteredOptimizationSpec {
        covariance: bad_nco_cov,
        expected_returns: Some(vec![v01, v01, v01]),
        risk_aversion: v10,
        num_clusters: 2,
    })
    .unwrap_err();
    assert_eq!(err_nco, AllocationError::SingularCovariance);
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        nodes_before,
        "try_nested_clustered_optimization_weights must roll back tape on Err"
    );

    // 3. try_oas_and_nonlinear_shrinkage_covariance: NaN return records mean/S/OAS ops before invert fails.
    let bad_returns = vec![vec![v01, v04], vec![v_nan, v01]];
    let err_oas = try_oas_and_nonlinear_shrinkage_covariance(&bad_returns).unwrap_err();
    assert_eq!(err_oas, AllocationError::InvalidDimensions);
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        nodes_before,
        "try_oas_and_nonlinear_shrinkage_covariance must roll back tape on Err"
    );

    // 4a. try_multi_asset_almgren_chriss_execution: h_tilde[i][i] <= 0 fails after dt and h_tilde ops.
    let bad_ac_htilde = MultiAssetAlmgrenChrissSpec {
        initial_inventory: vec![v10, v10],
        horizon: v_hor,
        num_steps: 2,
        covariance: vec![vec![v04, z], vec![z, v04]],
        temporary_impact: vec![vec![v01, z], vec![z, v01]],
        permanent_impact: vec![vec![v10, z], vec![z, v10]],
        risk_aversion: v01,
    };
    assert_eq!(
        try_multi_asset_almgren_chriss_execution(&bad_ac_htilde).unwrap_err(),
        AllocationError::InvalidDimensions
    );
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        nodes_before,
        "try_multi_asset_almgren_chriss_execution (h_tilde <= 0) must roll back tape on Err"
    );

    // 4b. try_multi_asset_almgren_chriss_execution: singular linear system fails after matrix assembly ops.
    let bad_ac_sing = MultiAssetAlmgrenChrissSpec {
        initial_inventory: vec![v10, v10],
        horizon: v_hor,
        num_steps: 3,
        covariance: vec![vec![z, z], vec![z, z]],
        temporary_impact: vec![vec![v10, v10], vec![v10, v10]],
        permanent_impact: vec![vec![z, z], vec![z, z]],
        risk_aversion: z,
    };
    assert_eq!(
        try_multi_asset_almgren_chriss_execution(&bad_ac_sing).unwrap_err(),
        AllocationError::SingularCovariance
    );
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        nodes_before,
        "try_multi_asset_almgren_chriss_execution (singular solve) must roll back tape on Err"
    );

    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

#[test]
fn loewner_scale_equivariance_and_null_boundary_ad_match_fd() {
    // 1. Degree-1 scale equivariance on 3x5 singular return panel (p=5, n_eff=3, demean=false)
    // across unit, daily decimal (1e-3), and intraday decimal (2e-5) return scales.
    let base_x = [
        [2.0_f64, -1.0, 3.0, 1.5, -2.5],
        [-1.5, 2.5, -1.0, 2.0, 1.0],
        [1.0, 0.5, -2.0, -3.0, 2.0],
    ];
    let loss = |sigma: &[Vec<f64>]| 1.7 * sigma[0][3] + 2.3 * sigma[3][4] + 0.9 * sigma[4][4];
    let loss_generic =
        |sigma: &[Vec<Dual<2>>]| sigma[0][3] * 1.7 + sigma[3][4] * 2.3 + sigma[4][4] * 0.9;
    let loss_d2 =
        |sigma: &[Vec<Dual2<2>>]| sigma[0][3] * 1.7 + sigma[3][4] * 2.3 + sigma[4][4] * 0.9;
    let loss_tv =
        |sigma: &[Vec<TapeVar<f64>>]| sigma[0][3] * 1.7 + sigma[3][4] * 2.3 + sigma[4][4] * 0.9;

    let mut upstream_adj = vec![vec![0.0_f64; 5]; 5];
    upstream_adj[0][3] = 0.85;
    upstream_adj[3][0] = 0.85;
    upstream_adj[3][4] = 1.15;
    upstream_adj[4][3] = 1.15;
    upstream_adj[4][4] = 0.90;

    for method in [
        ShrinkageMethod::Lis,
        ShrinkageMethod::Qis,
        ShrinkageMethod::Gis,
        ShrinkageMethod::AnsEpanechnikov,
    ] {
        let mut ref_grad_unit = [0.0_f64; 2];
        let mut ref_hess_unit = [[0.0_f64; 2]; 2];

        for (s_idx, &scale) in [1.0_f64, 1e-3, 2e-5].iter().enumerate() {
            let scaled_x: Vec<Vec<f64>> = base_x
                .iter()
                .map(|row| row.iter().map(|&v| v * scale).collect())
                .collect();
            let spec_f64 = SpectralShrinkageSpec {
                method,
                bandwidth_override: None,
                demean: false,
            };

            let eval_f64 = |d: &[f64; 2]| -> f64 {
                let mut x = scaled_x.clone();
                x[0][3] += d[0];
                x[1][4] += d[1];
                let rep = shrink_sample_covariance(&x, &spec_f64).unwrap();
                loss(&rep.shrunk_covariance)
            };
            let f0 = eval_f64(&[0.0; 2]);
            let h1 = 1e-6 * scale;
            let h2 = 1e-4 * scale;
            let fd_g = [
                common::central_fd_grad(eval_f64, &[0.0; 2], 0, h1),
                common::central_fd_grad(eval_f64, &[0.0; 2], 1, h1),
            ];
            let fd_h = [
                [
                    common::central_fd_hessian_2nd(eval_f64, &[0.0; 2], f0, 0, 0, h2),
                    common::central_fd_hessian_2nd(eval_f64, &[0.0; 2], f0, 0, 1, h2),
                ],
                [
                    common::central_fd_hessian_2nd(eval_f64, &[0.0; 2], f0, 1, 0, h2),
                    common::central_fd_hessian_2nd(eval_f64, &[0.0; 2], f0, 1, 1, h2),
                ],
            ];

            // Forward Dual<2>
            let mut x_d1: Vec<Vec<Dual<2>>> = scaled_x
                .iter()
                .map(|row| row.iter().map(|&v| Dual::from_f64(v)).collect())
                .collect();
            x_d1[0][3] = Dual::variable(scaled_x[0][3], 0);
            x_d1[1][4] = Dual::variable(scaled_x[1][4], 1);
            let out_d1 = loss_generic(
                &shrink_sample_covariance(
                    &x_d1,
                    &SpectralShrinkageSpec {
                        method,
                        bandwidth_override: None,
                        demean: false,
                    },
                )
                .unwrap()
                .shrunk_covariance,
            );

            // Forward Dual2<2>
            let mut x_d2: Vec<Vec<Dual2<2>>> = scaled_x
                .iter()
                .map(|row| row.iter().map(|&v| Dual2::from_f64(v)).collect())
                .collect();
            x_d2[0][3] = Dual2::variable(scaled_x[0][3], 0);
            x_d2[1][4] = Dual2::variable(scaled_x[1][4], 1);
            let out_d2 = loss_d2(
                &shrink_sample_covariance(
                    &x_d2,
                    &SpectralShrinkageSpec {
                        method,
                        bandwidth_override: None,
                        demean: false,
                    },
                )
                .unwrap()
                .shrunk_covariance,
            );

            // Reverse TapeVar<f64> (1st + 2nd order Hessian)
            let guard = TapeScope::guard_with_hessian();
            let mut x_tv: Vec<Vec<TapeVar<f64>>> = scaled_x
                .iter()
                .map(|row| row.iter().map(|&v| TapeVar::from_f64(v)).collect())
                .collect();
            let v0 = TapeScope::with_active(|t| t.input(scaled_x[0][3]));
            let v1 = TapeScope::with_active(|t| t.input(scaled_x[1][4]));
            x_tv[0][3] = v0;
            x_tv[1][4] = v1;
            let out_tv = loss_tv(
                &shrink_sample_covariance(
                    &x_tv,
                    &SpectralShrinkageSpec {
                        method,
                        bandwidth_override: None,
                        demean: false,
                    },
                )
                .unwrap()
                .shrunk_covariance,
            );
            let mut tape = guard.stop().expect("active hessian tape");
            let (tv_val, tv_grad, tv_hess) = tape.value_grad_and_hessian(&out_tv, &[v0, v1]);
            tape.clear();

            // Reverse analytical loewner_spectral_vjp_with_spec pulled back to X[0][3] and X[1][4]
            let mut s_cov = vec![vec![0.0_f64; 5]; 5];
            for row in &scaled_x {
                for a in 0..5 {
                    for b in 0..5 {
                        s_cov[a][b] += row[a] * row[b] / 3.0;
                    }
                }
            }
            let d_s = loewner_spectral_vjp_with_spec(&s_cov, 3, &spec_f64, &upstream_adj).unwrap();
            let mut vjp_g = [0.0_f64; 2];
            for j in 0..5 {
                // dS/dX[r][c] has entry (c,j) = X[r][j]/n_eff and (j,c) = X[r][j]/n_eff
                vjp_g[0] += (2.0 / 3.0) * d_s[3][j] * scaled_x[0][j];
                vjp_g[1] += (2.0 / 3.0) * d_s[4][j] * scaled_x[1][j];
            }

            assert!((out_d1.val - f0).abs() <= 1e-12 * scale * scale);
            assert!((out_d2.val - f0).abs() <= 1e-12 * scale * scale);
            assert!((tv_val - f0).abs() <= 1e-12 * scale * scale);

            for a in 0..2 {
                let g_tol = 1e-5 * scale.max(1e-15);
                assert!(
                    (out_d1.d[a] - fd_g[a]).abs() < g_tol,
                    "{method:?} scale={scale:e} Dual grad[{a}]={} vs fd={}",
                    out_d1.d[a],
                    fd_g[a]
                );
                assert!(
                    (out_d2.d1[a] - fd_g[a]).abs() < g_tol,
                    "{method:?} scale={scale:e} Dual2 grad[{a}]={} vs fd={}",
                    out_d2.d1[a],
                    fd_g[a]
                );
                assert!(
                    (tv_grad[a] - fd_g[a]).abs() < g_tol,
                    "{method:?} scale={scale:e} TapeVar grad[{a}]={} vs fd={}",
                    tv_grad[a],
                    fd_g[a]
                );
                assert!(
                    (vjp_g[a] - fd_g[a]).abs() < g_tol,
                    "{method:?} scale={scale:e} VJP grad[{a}]={} vs fd={}",
                    vjp_g[a],
                    fd_g[a]
                );
                for b in 0..2 {
                    assert!(
                        (out_d2.d2[a][b] - fd_h[a][b]).abs() < 1e-4,
                        "{method:?} scale={scale:e} Dual2 H[{a},{b}]={} vs fd={}",
                        out_d2.d2[a][b],
                        fd_h[a][b]
                    );
                    assert!(
                        (tv_hess[a][b] - fd_h[a][b]).abs() < 1e-4,
                        "{method:?} scale={scale:e} TapeVar H[{a},{b}]={} vs fd={}",
                        tv_hess[a][b],
                        fd_h[a][b]
                    );
                }
            }

            if s_idx == 0 {
                ref_grad_unit = out_d2.d1;
                ref_hess_unit = out_d2.d2;
            } else {
                for a in 0..2 {
                    assert!(
                        (out_d2.d1[a] / scale - ref_grad_unit[a]).abs() < 1e-10,
                        "{method:?} scale={scale:e} grad homogeneity drift"
                    );
                    for b in 0..2 {
                        assert!(
                            (out_d2.d2[a][b] - ref_hess_unit[a][b]).abs() < 1e-10,
                            "{method:?} scale={scale:e} Hessian invariance drift"
                        );
                    }
                }
            }
        }
    }

    // 2. Null/positive spectral-gap boundary guard: small positive eigenvalue (1e-5 * lambda_max)
    // sitting within 2nd-order confluence distance of null eigenvalues must NOT trigger confluent limits.
    let p = 4;
    let mut rng = DeterministicRng::new(0x0B00_57AF);
    let mut g_flat = Vec::with_capacity(p * p);
    for _ in 0..(p * p) {
        g_flat.push(rng.next_normal());
    }
    let q = DMatrix::from_row_slice(p, p, &g_flat).qr().q();
    let eigs = [0.0_f64, 0.0, 1e-5, 1.0];
    let mut base_cov = vec![vec![0.0_f64; p]; p];
    for i in 0..p {
        for j in 0..p {
            base_cov[i][j] = (0..p).map(|k| q[(i, k)] * eigs[k] * q[(j, k)]).sum();
        }
    }
    // Symmetric perturbations keeping the 2-dim null space strictly positive-semidefinite via
    // congruence S(th) = (I + th0*E0 + th1*E1) S0 (I + th0*E0 + th1*E1)^T.
    let mut e0 = vec![vec![0.0_f64; p]; p];
    let mut e1 = vec![vec![0.0_f64; p]; p];
    for i in 0..p {
        for j in 0..p {
            e0[i][j] = (((i + 1) * 3 + (j + 2) * 5) as f64 * 0.41).sin() * 0.02;
            e1[i][j] = (((i + 2) * 7 - (j + 1) * 2) as f64 * 0.53).cos() * 0.02;
        }
    }
    let build_cong = |th: &[f64; 2]| -> Vec<Vec<f64>> {
        let mut m = vec![vec![0.0; p]; p];
        for i in 0..p {
            for j in 0..p {
                m[i][j] = (if i == j { 1.0 } else { 0.0 }) + th[0] * e0[i][j] + th[1] * e1[i][j];
            }
        }
        let mut tmp = vec![vec![0.0; p]; p];
        for i in 0..p {
            for j in 0..p {
                tmp[i][j] = (0..p).map(|k| m[i][k] * base_cov[k][j]).sum();
            }
        }
        let mut out = vec![vec![0.0; p]; p];
        for i in 0..p {
            for j in 0..p {
                out[i][j] = (0..p).map(|k| tmp[i][k] * m[j][k]).sum();
            }
        }
        out
    };
    let build_cong_d2 = |th: &[Dual2<2>; 2]| -> Vec<Vec<Dual2<2>>> {
        let mut m = vec![vec![Dual2::zero(); p]; p];
        for i in 0..p {
            for j in 0..p {
                m[i][j] = Dual2::from_f64(if i == j { 1.0 } else { 0.0 })
                    + th[0] * e0[i][j]
                    + th[1] * e1[i][j];
            }
        }
        let mut tmp = vec![vec![Dual2::zero(); p]; p];
        for i in 0..p {
            for j in 0..p {
                let mut acc = Dual2::zero();
                for k in 0..p {
                    acc += m[i][k] * base_cov[k][j];
                }
                tmp[i][j] = acc;
            }
        }
        let mut out = vec![vec![Dual2::zero(); p]; p];
        for i in 0..p {
            for j in 0..p {
                let mut acc = Dual2::zero();
                for k in 0..p {
                    acc += tmp[i][k] * m[j][k];
                }
                out[i][j] = acc;
            }
        }
        out
    };
    let cov_probe_f64 = |cov: &[Vec<f64>]| -> f64 {
        let mut s = 0.0;
        for (i, row) in cov.iter().enumerate() {
            let wi = 0.35 * ((i + 1) as f64) - 0.5;
            for (j, &cij) in row.iter().enumerate() {
                let vj = -0.25 * ((j + 2) as f64) + 0.7;
                s += cij * (wi * vj);
            }
        }
        s
    };
    let cov_probe_d2 = |cov: &[Vec<Dual2<2>>]| -> Dual2<2> {
        let mut s = Dual2::zero();
        for (i, row) in cov.iter().enumerate() {
            let wi = 0.35 * ((i + 1) as f64) - 0.5;
            for (j, &cij) in row.iter().enumerate() {
                let vj = -0.25 * ((j + 2) as f64) + 0.7;
                s += cij * (wi * vj);
            }
        }
        s
    };
    let th_d2 = [Dual2::variable(0.0, 0), Dual2::variable(0.0, 1)];
    let rep_gap =
        shrink_covariance_matrix(&build_cong_d2(&th_d2), 2, ShrinkageMethod::Lis).unwrap();
    let probe_gap = cov_probe_d2(&rep_gap.shrunk_covariance);
    let eval_gap = |th: &[f64; 2]| {
        cov_probe_f64(
            &shrink_covariance_matrix(&build_cong(th), 2, ShrinkageMethod::Lis)
                .unwrap()
                .shrunk_covariance,
        )
    };
    let f0_gap = eval_gap(&[0.0; 2]);
    for a in 0..2 {
        let fd_g = common::central_fd_grad(eval_gap, &[0.0; 2], a, 1e-6);
        assert!(
            (probe_gap.d1[a] - fd_g).abs() < 1e-7 * (1.0 + fd_g.abs()),
            "null-gap grad[{a}]={} vs fd={fd_g}",
            probe_gap.d1[a]
        );
        for (b, &hab) in probe_gap.d2[a].iter().enumerate() {
            let fd_h = common::central_fd_hessian_2nd(eval_gap, &[0.0; 2], f0_gap, a, b, 1e-4);
            assert!(
                (hab - fd_h).abs() < 1e-5 * (1.0 + fd_h.abs()),
                "null-gap H[{a},{b}]={hab} vs fd={fd_h}"
            );
        }
    }

    // 3. Scaled degenerate confluent spectrum at decimal daily variance scale (~1e-6).
    let deg_eigs_scaled = [0.18e-6, 0.18e-6, 0.55e-6, 0.55e-6];
    let mut deg_cov = vec![vec![0.0_f64; p]; p];
    for i in 0..p {
        for j in 0..p {
            deg_cov[i][j] = (0..p)
                .map(|k| q[(i, k)] * deg_eigs_scaled[k] * q[(j, k)])
                .sum();
        }
    }
    let mut dir0 = vec![vec![0.0_f64; p]; p];
    let mut dir1 = vec![vec![0.0_f64; p]; p];
    for i in 0..p {
        for j in i..p {
            let v0 = (((i + 1) * (j + 3)) as f64 * 0.71).sin() * 0.1e-6;
            let v1 = (((i + 2) + 3 * (j + 1)) as f64 * 1.13).cos() * 0.1e-6;
            dir0[i][j] = v0;
            dir0[j][i] = v0;
            dir1[i][j] = v1;
            dir1[j][i] = v1;
        }
    }
    let eval_deg = |th: &[f64; 2]| {
        let cov: Vec<Vec<f64>> = (0..p)
            .map(|i| {
                (0..p)
                    .map(|j| deg_cov[i][j] + th[0] * dir0[i][j] + th[1] * dir1[i][j])
                    .collect()
            })
            .collect();
        let rep = shrink_covariance_matrix(&cov, 20, ShrinkageMethod::Qis).unwrap();
        let mut s = 0.0;
        for (i, row) in rep.shrunk_covariance.iter().enumerate() {
            for (j, &cij) in row.iter().enumerate() {
                s += cij * ((i + 1) as f64 * 0.3 - (j + 1) as f64 * 0.2);
            }
        }
        s * 1e6
    };
    let cov_deg_d2: Vec<Vec<Dual2<2>>> = (0..p)
        .map(|i| {
            (0..p)
                .map(|j| {
                    Dual2::from_f64(deg_cov[i][j]) + th_d2[0] * dir0[i][j] + th_d2[1] * dir1[i][j]
                })
                .collect()
        })
        .collect();
    let rep_deg_d2 = shrink_covariance_matrix(&cov_deg_d2, 20, ShrinkageMethod::Qis).unwrap();
    let mut probe_deg = Dual2::zero();
    for (i, row) in rep_deg_d2.shrunk_covariance.iter().enumerate() {
        for (j, &cij) in row.iter().enumerate() {
            probe_deg += cij * ((i + 1) as f64 * 0.3 - (j + 1) as f64 * 0.2);
        }
    }
    probe_deg = probe_deg * 1e6;
    let f0_deg = eval_deg(&[0.0; 2]);
    common::assert_hessian_matches_fd(
        "scaled confluent QIS Dual2",
        &probe_deg.d2,
        eval_deg,
        &[0.0; 2],
        f0_deg,
        1.5e-4,
        1e-5,
    );
}

#[test]
fn spectral_shrinkage_local_confluence_lis_gis_pava_and_intraday_symmetry() {
    // 1. Multi-scale SPD spectrum [2e-6, 1.5e-5, 1.0] (p = 3, n_eff = 20):
    // local positive-pair confluence must NOT collapse distinct low-variance modes.
    let basis3 = DMatrix::from_row_slice(3, 3, &[1.0, 2.0, -1.0, -1.0, 1.0, 2.0, 2.0, -1.0, 1.0])
        .qr()
        .q();
    let q0 = [basis3[(0, 0)], basis3[(1, 0)], basis3[(2, 0)]];
    let q1 = [basis3[(0, 1)], basis3[(1, 1)], basis3[(2, 1)]];
    let build_rot_cov = |eigs: [f64; 3], theta: f64| -> Vec<Vec<f64>> {
        let mut s = vec![vec![0.0_f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let base = (0..3)
                    .map(|k| basis3[(i, k)] * eigs[k] * basis3[(j, k)])
                    .sum::<f64>();
                s[i][j] = base + theta * (q0[i] * q1[j] + q1[i] * q0[j]);
            }
        }
        s
    };
    let build_rot_cov_d2 = |eigs: [f64; 3], theta: Dual2<1>| -> Vec<Vec<Dual2<1>>> {
        let mut s = vec![vec![Dual2::zero(); 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let base = (0..3)
                    .map(|k| basis3[(i, k)] * eigs[k] * basis3[(j, k)])
                    .sum::<f64>();
                s[i][j] = Dual2::from_f64(base) + theta * (q0[i] * q1[j] + q1[i] * q0[j]);
            }
        }
        s
    };
    let quad_form_f64 = |m: &[Vec<f64>], u: &[f64; 3], v: &[f64; 3]| -> f64 {
        let mut acc = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                acc += u[i] * m[i][j] * v[j];
            }
        }
        acc
    };
    let quad_form_d2 = |m: &[Vec<Dual2<1>>], u: &[f64; 3], v: &[f64; 3]| -> Dual2<1> {
        let mut acc = Dual2::zero();
        for i in 0..3 {
            for j in 0..3 {
                acc += m[i][j] * (u[i] * v[j]);
            }
        }
        acc
    };

    let multi_eigs = [2.0e-6, 1.5e-5, 1.0];
    let th_d2 = Dual2::<1>::variable(0.0, 0);
    let cov_multi_d2 = build_rot_cov_d2(multi_eigs, th_d2);
    let h_fd = 2e-7;
    for method in [
        ShrinkageMethod::Qis,
        ShrinkageMethod::Lis,
        ShrinkageMethod::Gis,
        ShrinkageMethod::AnsEpanechnikov,
    ] {
        let rep_d2 = shrink_covariance_matrix(&cov_multi_d2, 20, method).unwrap();
        let sig00_d2 = quad_form_d2(&rep_d2.shrunk_covariance, &q0, &q0);
        let omg00_d2 = quad_form_d2(&rep_d2.shrunk_precision, &q0, &q0);
        let cond_d2 = rep_d2.condition_number;

        let r0 = shrink_covariance_matrix(&build_rot_cov(multi_eigs, 0.0), 20, method).unwrap();
        let rp1 = shrink_covariance_matrix(&build_rot_cov(multi_eigs, h_fd), 20, method).unwrap();
        let rm1 = shrink_covariance_matrix(&build_rot_cov(multi_eigs, -h_fd), 20, method).unwrap();
        let rp2 =
            shrink_covariance_matrix(&build_rot_cov(multi_eigs, 2.0 * h_fd), 20, method).unwrap();
        let rm2 =
            shrink_covariance_matrix(&build_rot_cov(multi_eigs, -2.0 * h_fd), 20, method).unwrap();

        let richardson_d2 = |f0: f64, fp1: f64, fm1: f64, fp2: f64, fm2: f64| {
            (-fp2 + 16.0 * fp1 - 30.0 * f0 + 16.0 * fm1 - fm2) / (12.0 * h_fd * h_fd)
        };
        let fd_sig00 = richardson_d2(
            quad_form_f64(&r0.shrunk_covariance, &q0, &q0),
            quad_form_f64(&rp1.shrunk_covariance, &q0, &q0),
            quad_form_f64(&rm1.shrunk_covariance, &q0, &q0),
            quad_form_f64(&rp2.shrunk_covariance, &q0, &q0),
            quad_form_f64(&rm2.shrunk_covariance, &q0, &q0),
        );
        let fd_omg00 = richardson_d2(
            quad_form_f64(&r0.shrunk_precision, &q0, &q0),
            quad_form_f64(&rp1.shrunk_precision, &q0, &q0),
            quad_form_f64(&rm1.shrunk_precision, &q0, &q0),
            quad_form_f64(&rp2.shrunk_precision, &q0, &q0),
            quad_form_f64(&rm2.shrunk_precision, &q0, &q0),
        );
        let fd_cond = richardson_d2(
            r0.condition_number,
            rp1.condition_number,
            rm1.condition_number,
            rp2.condition_number,
            rm2.condition_number,
        );

        assert!(
            (sig00_d2.d2[0][0] - fd_sig00).abs() < 1e-3 * fd_sig00.abs().max(1.0),
            "{method:?} d2(q0^T Sigma q0)={} vs fd={fd_sig00}",
            sig00_d2.d2[0][0]
        );
        assert!(
            (omg00_d2.d2[0][0] - fd_omg00).abs() < 1e-3 * fd_omg00.abs().max(1.0),
            "{method:?} d2(q0^T Omega q0)={} vs fd={fd_omg00}",
            omg00_d2.d2[0][0]
        );
        assert!(
            (cond_d2.d2[0][0] - fd_cond).abs() < 1e-3 * fd_cond.abs().max(1.0),
            "{method:?} d2(cond)={} vs fd={fd_cond}",
            cond_d2.d2[0][0]
        );
    }

    // 2. End-to-end daily decimal return panel (4x3, demean = false, Qis).
    let base_x = [
        [3e-5, 0.0, 0.0],
        [0.0, 8e-5, 0.0],
        [0.0, 0.0, 2e-2],
        [-3e-5, -8e-5, -2e-2],
    ];
    let mut x_d2: Vec<Vec<Dual2<1>>> = base_x
        .iter()
        .map(|row| row.iter().map(|&v| Dual2::from_f64(v)).collect())
        .collect();
    x_d2[0][1] = Dual2::variable(0.0, 0);
    let spec_d2 = SpectralShrinkageSpec {
        method: ShrinkageMethod::Qis,
        bandwidth_override: None,
        demean: false,
    };
    let rep_panel_d2 = shrink_sample_covariance(&x_d2, &spec_d2).unwrap();
    let eval_panel = |dx: f64| -> (f64, f64) {
        let mut x: Vec<Vec<f64>> = base_x.iter().map(|r| r.to_vec()).collect();
        x[0][1] += dx;
        let spec_f = SpectralShrinkageSpec {
            method: ShrinkageMethod::Qis,
            bandwidth_override: None,
            demean: false,
        };
        let r = shrink_sample_covariance(&x, &spec_f).unwrap();
        (r.shrunk_covariance[0][0], r.shrunk_precision[0][0])
    };
    let h_p = 1e-7;
    let (s0, o0) = eval_panel(0.0);
    let (sp, op) = eval_panel(h_p);
    let (sm, om) = eval_panel(-h_p);
    let fd_s00 = (sp - 2.0 * s0 + sm) / (h_p * h_p);
    let fd_o00 = (op - 2.0 * o0 + om) / (h_p * h_p);
    assert!(
        (rep_panel_d2.shrunk_covariance[0][0].d2[0][0] - fd_s00).abs() < 1e-4 * fd_s00.abs(),
        "panel d2(Sigma_00)={} vs fd={fd_s00}",
        rep_panel_d2.shrunk_covariance[0][0].d2[0][0]
    );
    assert!(
        (rep_panel_d2.shrunk_precision[0][0].d2[0][0] - fd_o00).abs() < 1e-4 * fd_o00.abs(),
        "panel d2(Omega_00)={} vs fd={fd_o00}",
        rep_panel_d2.shrunk_precision[0][0].d2[0][0]
    );

    // 3. 1st-order Dual & loewner_spectral_vjp on close positive modes [2e-8, 2.8e-8, 1.0].
    let close_eigs = [2.0e-8, 2.8e-8, 1.0];
    let th_d1 = Dual::<1>::variable(0.0, 0);
    let mut cov_close_d1 = vec![vec![Dual::<1>::zero(); 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let base = (0..3)
                .map(|k| basis3[(i, k)] * close_eigs[k] * basis3[(j, k)])
                .sum::<f64>();
            cov_close_d1[i][j] = Dual::from_f64(base) + th_d1 * (q0[i] * q1[j] + q1[i] * q0[j]);
        }
    }
    let rep_close_d1 = shrink_covariance_matrix(&cov_close_d1, 20, ShrinkageMethod::Qis).unwrap();
    let mut sig01_d1 = Dual::<1>::zero();
    let mut omg01_d1 = Dual::<1>::zero();
    for i in 0..3 {
        for j in 0..3 {
            let w = q0[i] * q1[j];
            sig01_d1 += rep_close_d1.shrunk_covariance[i][j] * w;
            omg01_d1 += rep_close_d1.shrunk_precision[i][j] * w;
        }
    }
    // On the rotated matrix, q0^T Sigma q1 is O(1e-11) inside an O(1.0) matrix, so FD loses ~11 digits
    // in the quadratic form; verify exact agreement on the unrotated basis (< 1e-7) and rotated basis (< 5e-4).
    let h_c = 1e-11;
    let cp1 = shrink_covariance_matrix(&build_rot_cov(close_eigs, h_c), 20, ShrinkageMethod::Qis)
        .unwrap();
    let cm1 = shrink_covariance_matrix(&build_rot_cov(close_eigs, -h_c), 20, ShrinkageMethod::Qis)
        .unwrap();
    let fd_sig01 = (quad_form_f64(&cp1.shrunk_covariance, &q0, &q1)
        - quad_form_f64(&cm1.shrunk_covariance, &q0, &q1))
        / (2.0 * h_c);
    let fd_omg01 = (quad_form_f64(&cp1.shrunk_precision, &q0, &q1)
        - quad_form_f64(&cm1.shrunk_precision, &q0, &q1))
        / (2.0 * h_c);
    assert!(
        (sig01_d1.d[0] - fd_sig01).abs() < 5e-4 * fd_sig01.abs(),
        "close-modes rotated Dual d(q0^T Sigma q1)={} vs fd={fd_sig01}",
        sig01_d1.d[0]
    );
    assert!(
        (omg01_d1.d[0] - fd_omg01).abs() < 5e-4 * fd_omg01.abs(),
        "close-modes rotated Dual d(q0^T Omega q1)={} vs fd={fd_omg01}",
        omg01_d1.d[0]
    );
    let adj_q01: Vec<Vec<f64>> = (0..3)
        .map(|i| {
            (0..3)
                .map(|j| 0.5 * (q0[i] * q1[j] + q1[i] * q0[j]))
                .collect()
        })
        .collect();
    let vjp_close = loewner_spectral_vjp(
        &build_rot_cov(close_eigs, 0.0),
        20,
        ShrinkageMethod::Qis,
        &adj_q01,
    )
    .unwrap();
    let mut vjp_dir = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            vjp_dir += vjp_close[i][j] * (q0[i] * q1[j] + q1[i] * q0[j]);
        }
    }
    assert!(
        (vjp_dir - sig01_d1.d[0]).abs() < 1e-10 * sig01_d1.d[0].abs(),
        "close-modes VJP={vjp_dir} vs Dual={}",
        sig01_d1.d[0]
    );
    let diag_close = |th: f64| {
        vec![
            vec![close_eigs[0], th, 0.0],
            vec![th, close_eigs[1], 0.0],
            vec![0.0, 0.0, close_eigs[2]],
        ]
    };
    let dp = shrink_covariance_matrix(&diag_close(1e-12), 20, ShrinkageMethod::Qis).unwrap();
    let dm = shrink_covariance_matrix(&diag_close(-1e-12), 20, ShrinkageMethod::Qis).unwrap();
    let fd_diag_sig01 = (dp.shrunk_covariance[0][1] - dm.shrunk_covariance[0][1]) / 2e-12;
    let fd_diag_omg01 = (dp.shrunk_precision[0][1] - dm.shrunk_precision[0][1]) / 2e-12;
    assert!(
        (sig01_d1.d[0] - fd_diag_sig01).abs() < 1e-5 * fd_diag_sig01.abs(),
        "close-modes Dual={} vs unrotated fd={fd_diag_sig01}",
        sig01_d1.d[0]
    );
    assert!(
        (omg01_d1.d[0] - fd_diag_omg01).abs() < 1e-5 * fd_diag_omg01.abs(),
        "close-modes Dual Omega={} vs unrotated fd={fd_diag_omg01}",
        omg01_d1.d[0]
    );

    // 4. Degenerate LIS/GIS cluster [0.18e-6, 0.18e-6, 0.55e-6, 0.55e-6]:
    // 1st-order & mixed (dir0, h) Dual2 Hessian must match central FD.
    let p4 = 4;
    let q4 = DMatrix::from_row_slice(
        p4,
        p4,
        &[
            1.0, 2.0, -1.0, 0.5, -1.0, 1.0, 2.0, 1.5, 2.0, -1.0, 1.0, -0.5, 0.5, 1.5, -0.5, 2.0,
        ],
    )
    .qr()
    .q();
    let deg_eigs = [0.18e-6, 0.18e-6, 0.55e-6, 0.55e-6];
    let mut deg_cov = vec![vec![0.0_f64; p4]; p4];
    for i in 0..p4 {
        for j in 0..p4 {
            deg_cov[i][j] = (0..p4).map(|k| q4[(i, k)] * deg_eigs[k] * q4[(j, k)]).sum();
        }
    }
    let mut dir0 = vec![vec![0.0_f64; p4]; p4];
    for i in 0..p4 {
        for j in i..p4 {
            let v0 = (((i + 1) * (j + 3)) as f64 * 0.71).sin() * 0.1e-6;
            dir0[i][j] = v0;
            dir0[j][i] = v0;
        }
    }
    let h_default = 20.0_f64.powf(-1.0 / 3.0);
    let th_h_d2 = [Dual2::<2>::variable(0.0, 0), Dual2::variable(h_default, 1)];
    let deg_cov_d2: Vec<Vec<Dual2<2>>> = (0..p4)
        .map(|i| {
            (0..p4)
                .map(|j| Dual2::from_f64(deg_cov[i][j]) + th_h_d2[0] * dir0[i][j])
                .collect()
        })
        .collect();
    for method in [ShrinkageMethod::Lis, ShrinkageMethod::Gis] {
        let spec_ad = SpectralShrinkageSpec {
            method,
            bandwidth_override: Some(th_h_d2[1]),
            demean: true,
        };
        let rep_ad =
            ql_portfolio::shrink_covariance_matrix_with_spec(&deg_cov_d2, 20, &spec_ad).unwrap();
        let mut probe = Dual2::zero();
        for (i, row) in rep_ad.shrunk_covariance.iter().enumerate() {
            for (j, &cij) in row.iter().enumerate() {
                probe += cij * ((i + 1) as f64 * 0.3 - (j + 1) as f64 * 0.2);
            }
        }
        probe = probe * 1e6;

        let eval_deg_h = |pt: &[f64; 2]| -> f64 {
            let cov: Vec<Vec<f64>> = (0..p4)
                .map(|i| {
                    (0..p4)
                        .map(|j| deg_cov[i][j] + pt[0] * dir0[i][j])
                        .collect()
                })
                .collect();
            let spec_f = SpectralShrinkageSpec {
                method,
                bandwidth_override: Some(pt[1]),
                demean: true,
            };
            let rep = ql_portfolio::shrink_covariance_matrix_with_spec(&cov, 20, &spec_f).unwrap();
            let mut s = 0.0;
            for (i, row) in rep.shrunk_covariance.iter().enumerate() {
                for (j, &cij) in row.iter().enumerate() {
                    s += cij * ((i + 1) as f64 * 0.3 - (j + 1) as f64 * 0.2);
                }
            }
            s * 1e6
        };
        let base_pt = [0.0, h_default];
        let f0 = eval_deg_h(&base_pt);
        for (a, &g_ad) in probe.d1.iter().enumerate() {
            let fd_g = common::central_fd_grad(eval_deg_h, &base_pt, a, 1e-6);
            assert!(
                (g_ad - fd_g).abs() < 1e-5 * (1.0 + fd_g.abs()),
                "{method:?} degenerate grad[{a}]={g_ad} vs fd={fd_g}",
            );
        }
        common::assert_hessian_matches_fd(
            &format!("{method:?} degenerate (dir0, h) Dual2"),
            &probe.d2,
            eval_deg_h,
            &base_pt,
            f0,
            1e-4,
            1e-4,
        );
    }

    // 5. Intraday-scale non-symmetric matrices must be rejected with NonSymmetricCovariance.
    for scale in [1.0_f64, 1e-10, 1e-20] {
        let nonsym = vec![
            vec![2.0 * scale, 3.0 * scale],
            vec![-3.0 * scale, 2.0 * scale],
        ];
        assert_eq!(
            shrink_covariance_matrix(&nonsym, 20, ShrinkageMethod::Qis),
            Err(SpectralShrinkageError::NonSymmetricCovariance),
            "scale {scale:e} shrink_covariance_matrix must reject non-symmetric matrix"
        );
        let adj = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        assert_eq!(
            loewner_spectral_vjp(&nonsym, 20, ShrinkageMethod::Qis, &adj),
            Err(SpectralShrinkageError::NonSymmetricCovariance),
            "scale {scale:e} loewner_spectral_vjp must reject non-symmetric matrix"
        );
    }
    let zeros = vec![vec![0.0, 0.0], vec![0.0, 0.0]];
    assert_eq!(
        shrink_covariance_matrix(&zeros, 20, ShrinkageMethod::Qis),
        Err(SpectralShrinkageError::InvalidDimensions)
    );
}

#[test]
fn qis_uses_each_source_inverse_eigenvalue_for_the_local_bandwidth() {
    // Independent 60-digit evaluation of Ledoit and Wolf (2022), (3.4),
    // (4.9) and the trace correction in QIS.m. Fix h to isolate the kernel.
    let spec = SpectralShrinkageSpec {
        method: ShrinkageMethod::Qis,
        bandwidth_override: Some(0.4),
        demean: false,
    };
    for (n, sample, expected) in [
        (
            6,
            [1., 2., 4., 8.],
            [
                3.2712491887653976,
                3.0345661640451422,
                3.7710816991527327,
                4.923102948036727,
            ],
        ),
        (
            3,
            [0., 1., 2., 4.],
            [
                4.011001834102059,
                0.7192957556636219,
                0.9534757091105015,
                1.316226701123818,
            ],
        ),
    ] {
        let mut cov = vec![vec![0.; 4]; 4];
        for i in 0..4 {
            cov[i][i] = sample[i];
        }
        let r = ql_portfolio::shrink_covariance_matrix_with_spec(&cov, n, &spec).unwrap();
        for (i, &v) in expected.iter().enumerate() {
            assert!((r.shrunk_covariance[i][i] - v).abs() < 1e-12, "{r:?}");
        }
    }
}

#[test]
fn spectral_covariance_precision_and_pullback_preserve_large_unit_changes() {
    let c = Dual2::<1>::from_value;
    for method in [
        ShrinkageMethod::Qis,
        ShrinkageMethod::Lis,
        ShrinkageMethod::Gis,
        ShrinkageMethod::AnsEpanechnikov,
    ] {
        let sample = [vec![1., 0.], vec![0., 2.]];
        let base = shrink_covariance_matrix(&sample, 60, method).unwrap();
        let adj = [vec![1., 0.], vec![0., 0.]];
        let vjp = loewner_spectral_vjp(&sample, 60, method, &adj).unwrap();
        for scale in [1e-200, 1e200] {
            let matrix = sample
                .clone()
                .map(|row| row.iter().map(|x| x * scale).collect::<Vec<_>>());
            let scaled = shrink_covariance_matrix(&matrix, 60, method).unwrap();
            let pullback = loewner_spectral_vjp(&matrix, 60, method, &adj).unwrap();
            assert!((pullback[0][0] - vjp[0][0]).abs() < 1e-11);
            let dual = matrix.map(|row| {
                row.iter()
                    .map(|x| Dual2::<1>::variable(1., 0) * *x)
                    .collect::<Vec<_>>()
            });
            let active = shrink_covariance_matrix(&dual, 60, method).unwrap();
            for i in 0..2 {
                let v = base.shrunk_covariance[i][i];
                let p = base.shrunk_precision[i][i];
                assert!((scaled.shrunk_covariance[i][i] / scale - v).abs() < 1e-11);
                assert!((scaled.shrunk_precision[i][i] * scale - p).abs() < 1e-11);
                let vol = active.shrunk_covariance[i][i] / scale;
                let precision = active.shrunk_precision[i][i] * scale;
                assert!((vol.d1[0] - v).abs() < 1e-11 && vol.d2[0][0].abs() < 1e-10);
                assert!((precision.d1[0] + p).abs() < 1e-11);
                assert!((precision.d2[0][0] - 2. * p).abs() < 1e-10);
            }
        }
        let x = c(f64::from_bits(1));
        assert!(shrink_covariance_matrix(&[vec![x]], 60, method).is_err());
    }
}

#[test]
fn hmv_does_not_discard_a_zero_childs_sensitivity_or_small_signals() {
    fn first<T: Real>(cross: T, variance: f64, gamma: f64, scale: f64) -> T {
        let mut spec = HierarchicalMinimumVarianceSpec::min_variance(
            vec![vec![T::one(), cross], vec![cross, T::from_f64(variance)]],
            T::from_f64(gamma),
        );
        spec.signal = Some(vec![T::from_f64(scale); 2]);
        solve_hierarchical_minimum_variance(&spec).unwrap().weights[0]
    }
    // With cross covariance x the first weight is (v - gamma*x)/(1+v-2*gamma*x).
    for (x, v, g) in [(1., 2., 1.), (2., 5., 0.5)] {
        for scale in [1., 1e-12] {
            let jet = first(Dual2::<1>::variable(x, 0), v, g, scale);
            let d1 = g / (v - 1.);
            assert_eq!(jet.val, 1.);
            assert!((jet.d1[0] - d1).abs() < 1e-12, "{jet:?}");
            assert!((jet.d2[0][0] - 4. * d1 * d1).abs() < 1e-12, "{jet:?}");
            let reverse = common::eval_tape_vjp(&[x], |xs| first(xs[0], v, g, scale))[0];
            assert!((reverse - d1).abs() < 1e-12);
        }
    }
    for gamma in [0., 0.5, 1.] {
        assert!((first(0.2, 2., gamma, 1.) - first(0.2, 2., gamma, 1e-12)).abs() < 1e-12);
    }
}

#[test]
fn implicit_vecchia_knot_count_must_fit_the_asset_universe() {
    for k in [0, 3] {
        let spec = VecchiaKnotNcoSpec::new(vec![vec![1., 0.], vec![0., 2.]], 2, k);
        assert!(matches!(
            solve_vecchia_knot_nco(&spec),
            Err(SchurAllocationError::InvalidInput)
        ));
    }
}

#[test]
fn multi_period_weights_and_risk_ignore_objective_and_factor_units() {
    for scale in [1., 1e-12] {
        let c = Dual2::<1>::from_value;
        let mut spec = MultiPeriodConvexAllocationSpec {
            expected_returns: vec![vec![Dual2::variable(0.06, 0) * scale, c(0.04 * scale)]],
            covariances: vec![vec![
                vec![c(0.04 * scale), c(0.)],
                vec![c(0.), c(0.04 * scale)],
            ]],
            initial_weights: vec![c(0.5); 2],
            risk_aversion: c(1.),
            turnover_penalties: vec![c(0.)],
            transaction_cost_matrix: None,
            smooth_tc_rates: None,
            smooth_tc_eps: 1e-4,
            lower_bounds: vec![c(0.); 2],
            upper_bounds: vec![c(1.); 2],
            factor_exposure_matrix: vec![],
        };
        let r = solve_multi_period_convex_allocation(&spec).unwrap();
        let w = r.weights_trajectory[0][0];
        assert!((w.val - 0.75).abs() < 1e-12, "{w:?}");
        assert!((w.d1[0] - 12.5).abs() < 1e-10, "{w:?}");
        let utility = r.total_net_utility / scale;
        assert!((utility.d1[0] - 0.75).abs() < 1e-12 && (utility.d2[0][0] - 12.5).abs() < 1e-10);
        for unit in [1., 1e-14, 1e12] {
            // B=(b,-1) pins w0=1/(1+b) independently of the objective.
            spec.factor_exposure_matrix = vec![vec![Dual2::variable(1., 0) * unit], vec![c(-unit)]];
            let constrained = solve_multi_period_convex_allocation(&spec).unwrap();
            let w = constrained.weights_trajectory[0][0];
            assert!((w.val - 0.5).abs() < 1e-12, "{w:?}");
            assert!(
                (w.d1[0] + 0.25).abs() < 1e-12 && (w.d2[0][0] - 0.25).abs() < 1e-12,
                "{w:?}"
            );
        }
        spec.factor_exposure_matrix = vec![vec![c(1e-14)]; 2];
        assert_eq!(
            solve_multi_period_convex_allocation(&spec).unwrap_err(),
            SchurAllocationError::InfeasibleConstraints
        );
    }
}

#[test]
fn hmv_cross_validation_refits_the_tree_without_held_out_returns() {
    let rows = [
        [0., 2., 5., -2., -5.],
        [4., -2., -1., 5., -2.],
        [-2., -4., 1., 5., 1.],
        [0., -4., 3., 3., 1.],
        [2., -2., 1., 5., -1.],
        [1., 4., 3., 0., 2.],
    ];
    // Independent leave-one-out scoring. Five training observations and
    // five assets call for 5% shrinkage toward the scaled identity.
    let score = |gamma| {
        let mut held_out = Vec::new();
        for (i, row) in rows.iter().enumerate() {
            let train: Vec<_> = rows
                .iter()
                .enumerate()
                .filter(|(j, _)| i != *j)
                .map(|(_, r)| r.to_vec())
                .collect();
            let mut cov = sample_covariance_f64(&train);
            let scale = (0..5).map(|j| cov[j][j]).sum::<f64>() / 5.;
            for (j, c) in cov.iter_mut().enumerate() {
                for x in c.iter_mut() {
                    *x *= 0.95;
                }
                c[j] += scale * 0.05;
            }
            let spec = HierarchicalMinimumVarianceSpec::min_variance(cov, gamma);
            let r = solve_hierarchical_minimum_variance(&spec).unwrap();
            let value = row.iter().zip(r.weights).map(|(x, w)| x * w).sum();
            held_out.push(vec![value]);
        }
        sample_covariance_f64(&held_out)[0][0]
    };
    let grid_best = (0..=20)
        .map(|i| score(i as f64 / 20.))
        .fold(f64::INFINITY, f64::min);
    assert!((grid_best - 0.9363603126203721).abs() < 1e-12);
    for unit in [1., 1e-10, 1e-200, 1e200] {
        let panel = rows.map(|r| r.map(|x| x * unit).to_vec());
        let gamma = estimate_optimal_hmv_gamma(&panel, HmvLinkage::Single).unwrap();
        assert!(score(gamma) <= grid_best + 1e-12, "gamma={gamma}");
    }
}

#[test]
fn hmv_preserves_the_limiting_direction_of_an_entire_zero_cluster() {
    // The last two assets are exchangeable, and their average has variance v.
    // The first allocation is (v - gamma*x)/(1+v-2*gamma*x), including when
    // both child weights simultaneously cross zero at gamma*x=1.
    let c = Dual2::<1>::from_value;
    for (x, v, gamma) in [(1., 2., 1.), (2., 5., 0.5)] {
        let cov = vec![
            vec![c(1.), c(x), c(x)],
            vec![c(x), c(v + 1.), c(v - 1.)],
            vec![c(x), c(v - 1.), c(v + 1.)],
        ];
        let mut s = HierarchicalMinimumVarianceSpec::min_variance(cov, Dual2::variable(gamma, 0));
        s.tree = Some(ql_portfolio::HmvTreeNode::from_seriated_order(&[0, 1, 2]).unwrap());
        let w = solve_hierarchical_minimum_variance(&s).unwrap().weights[0];
        let slope = x / (v - 1.);
        assert_eq!(w.val, 1.);
        assert!((w.d1[0] - slope).abs() < 1e-12 && (w.d2[0][0] - 4. * slope * slope).abs() < 1e-12);
    }
}

#[test]
fn an_unrelated_large_asset_cannot_mask_an_invalid_covariance_block() {
    // The first two assets have a negative variance along (1,-1,0), or a
    // nonsymmetric cross covariance. The independent third asset is immaterial.
    for (a, b, schur, spectral) in [
        (
            2.,
            2.,
            SchurAllocationError::NonPositiveDefinite,
            SpectralShrinkageError::InvalidDimensions,
        ),
        (
            1.,
            -1.,
            SchurAllocationError::InvalidInput,
            SpectralShrinkageError::NonSymmetricCovariance,
        ),
    ] {
        for unit in [1., 1e-14] {
            let matrix = vec![
                vec![unit, a * unit, 0.],
                vec![b * unit, unit, 0.],
                vec![0., 0., 1e12 * unit],
            ];
            let hmv = HierarchicalMinimumVarianceSpec::min_variance(matrix.clone(), 0.5);
            let nco = VecchiaKnotNcoSpec::new(matrix.clone(), 3, 1);
            assert_eq!(
                solve_hierarchical_minimum_variance(&hmv).unwrap_err(),
                schur
            );
            assert_eq!(solve_vecchia_knot_nco(&nco).unwrap_err(), schur);
            assert_eq!(
                shrink_covariance_matrix(&matrix, 64, ShrinkageMethod::Qis).unwrap_err(),
                spectral
            );
            assert_eq!(
                loewner_spectral_vjp(&matrix, 64, ShrinkageMethod::Qis, &matrix).unwrap_err(),
                spectral
            );
        }
    }
}

#[test]
fn stieltjes_cleaning_matches_the_complex_resolvent_in_any_units() {
    use nalgebra::Complex;
    use ql_portfolio::{
        PottersBouchaudStieltjesRieSpec,
        try_evaluate_potters_bouchaud_stieltjes_rie_shrinkage as clean,
    };
    let raw = [0.5, 1., 2.];
    let q = 0.5;
    let eta = 0.1;
    // Bun et al. (6.26), g(z)=tr[(zI−E)⁻¹]/N.
    let xi = raw.map(|x| {
        let z = Complex::new(x, -x * eta / 3_f64.sqrt());
        let g = raw
            .iter()
            .map(|&y| Complex::new(1., 0.) / (z - y))
            .sum::<Complex<f64>>()
            / 3.;
        x / (z * g * q + (1. - q)).norm_sqr()
    });
    let total = raw.iter().sum::<f64>();
    let expected = xi.map(|v| total * 0.5 * (v / xi.iter().sum::<f64>() + 1. / 3.));
    let c = Dual2::<1>::from_value;
    for unit in [1e-200, 1., 1e200] {
        let factor = Dual2::variable(1., 0) * unit;
        let r = clean(&PottersBouchaudStieltjesRieSpec {
            sample_eigenvalues: raw.map(|x| factor * x).to_vec(),
            aspect_ratio_q: c(q),
            stieltjes_bandwidth_eta: c(eta),
        })
        .unwrap();
        for (x, v) in r.rie_shrunk_eigenvalues.iter().zip(expected) {
            assert!((x.val / unit - v).abs() < 2e-14);
            assert!((x.d1[0] / unit - v).abs() < 2e-14);
            assert!((x.d2[0][0] / unit).abs() < 2e-14);
        }
        assert!(r.trace_conservation_error.val / unit < 1e-14);
        assert!(r.rie_condition_number.d1[0].abs() < 1e-14);
    }

    let _guard = TapeScope::guard();
    let (a, b) = TapeScope::with_active(|t| (t.input(1e-200), t.input(1e200)));
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        clean(&PottersBouchaudStieltjesRieSpec {
            sample_eigenvalues: vec![a, b],
            aspect_ratio_q: TapeVar::from_f64(q),
            stieltjes_bandwidth_eta: TapeVar::from_f64(eta),
        })
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn torsion_preserves_hedges_and_rejects_bad_covariances_and_hidden_lanes() {
    use ql_portfolio::try_effective_number_of_bets_minimum_torsion as bets;
    for scale in [1e-20, 1., 1e100] {
        for rho in [0., 0.99999] {
            let r = bets(&[scale, -scale], &[vec![1., rho], vec![rho, 1.]]).unwrap();
            assert!((r.portfolio_variance / (2. * (1. - rho) * scale * scale) - 1.).abs() < 1e-14);
            assert!((r.enb - 2.).abs() < 1e-14);
            assert_eq!(r.probabilities, [0.5, 0.5]);
        }
    }
    for (a, b) in [(1., 1.), (1.1, 1.1), (0.5, 0.)] {
        assert!(bets(&[1., 1.], &[vec![1., a], vec![b, 1.]]).is_err());
    }
    let mut invalid = Dual2::<1>::from_value(1.);
    invalid.d2[0][0] = f64::NAN;
    let proper = Dual2::from_value(1.);
    assert!(bets(&[invalid], &[vec![proper]]).is_err());
    assert!(bets(&[proper], &[vec![invalid]]).is_err());
    let _guard = TapeScope::guard();
    let w = TapeScope::with_active(|t| t.input(1e200));
    let before = TapeScope::with_active(|t| t.len());
    assert!(bets(&[w], &[vec![TapeVar::one()]]).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn repeated_correlation_roots_keep_mixed_bet_exposures() {
    fn first<T: Real>(a: T, b: T) -> T {
        let weights = [T::one(), T::from_f64(2.), T::from_f64(3.)];
        let cov = [
            vec![T::one(), a, T::zero()],
            vec![a, T::one(), b],
            vec![T::zero(), b, T::one()],
        ];
        ql_portfolio::try_effective_number_of_bets_minimum_torsion(&weights, &cov)
            .unwrap()
            .risk_contributions[0]
    }
    // (I+H)^(1/2) = I + H/2 − H²/8 + O(H³) at a triply repeated eigenvalue.
    // The first exposure is 1 + a − (a²+3ab)/8 to second order.
    let x = first(Dual2::<2>::variable(0., 0), Dual2::variable(0., 1));
    assert!((x.d1[0] - 2.).abs() < 1e-14);
    assert!((x.d2[0][0] - 1.5).abs() < 1e-14);
    assert!((x.d2[0][1] + 0.75).abs() < 1e-14);
    let guard = TapeScope::guard_with_hessian();
    let (a, b) = TapeScope::with_active(|t| (t.input(0.), t.input(0.)));
    let out = first(a, b);
    let tape = guard.stop().unwrap();
    let (_, gradient, hessian) = tape.value_grad_and_hessian(&out, &[a, b]);
    assert!((gradient[0] - 2.).abs() < 1e-14);
    assert!((hessian[0][1] + 0.75).abs() < 1e-14);
}

#[test]
fn spectral_checks_covariance_before_mixed_units_can_erase_a_block() {
    let a = 2_f64.powi(-332);
    let b = 2_f64.powi(332);
    let (small, large) = (a * a, b * b);
    let eye = vec![vec![1., 0., 0.], vec![0., 1., 0.], vec![0., 0., 1.]];
    let method = ShrinkageMethod::Qis;
    for (x, y, err) in [
        (2., 2., SpectralShrinkageError::InvalidDimensions),
        (1., -1., SpectralShrinkageError::NonSymmetricCovariance),
    ] {
        let c = vec![
            vec![small, x * small, 0.],
            vec![y * small, small, 0.],
            vec![0., 0., large],
        ];
        assert_eq!(shrink_covariance_matrix(&c, 64, method).unwrap_err(), err);
        assert_eq!(loewner_spectral_vjp(&c, 64, method, &eye).unwrap_err(), err);
    }
    // Exact Gram of [a,0], [a,0] and [0,b] or [b,0].
    for cross in [0., a * b] {
        let gram = vec![
            vec![small, small, cross],
            vec![small, small, cross],
            vec![cross, cross, large],
        ];
        let r = shrink_covariance_matrix(&gram, 64, method).unwrap();
        assert_eq!(r.numerical_rank, 1);
        assert_spd_and_inverse_pair(&r.shrunk_covariance, &r.shrunk_precision, 1e-8);
        let bar = loewner_spectral_vjp(&gram, 64, method, &eye).unwrap();
        assert!(frobenius_diff(&bar, &eye) < 1e-12);
    }
}

#[test]
fn spectral_trace_and_repeated_roots_allow_finite_large_risk_seeds() {
    let eye = vec![vec![1., 0.], vec![0., 1.]];
    for method in [
        ShrinkageMethod::Qis,
        ShrinkageMethod::Lis,
        ShrinkageMethod::Gis,
        ShrinkageMethod::AnsEpanechnikov,
    ] {
        for size in [1e-310, 1e308] {
            let adj = vec![vec![size, 0.], vec![0., size]];
            let g = loewner_spectral_vjp(&eye, 30, method, &adj).unwrap();
            let seed = Dual::<1> { val: 1., d: [size] };
            let zero = Dual::<1>::from_value(0.);
            let c = vec![vec![seed, zero], vec![zero, seed]];
            let r = shrink_covariance_matrix(&c, 30, method).unwrap();
            for i in 0..2 {
                assert!((g[i][i] / size - 1.).abs() < 1e-12);
                assert!((r.shrunk_covariance[i][i].d[0] / size - 1.).abs() < 1e-12);
                assert!((r.shrunk_precision[i][i].d[0] / size + 1.).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn spectral_panel_preserves_signed_changes_and_mixed_risk() {
    type D = Dual2<2>;
    let x = D::variable(0., 0) * D::variable(1., 1);
    for demean in [false, true] {
        let obs = if demean {
            vec![(1., 1e20), (-1., -1.), (1., -1e20), (-1., 0.)]
        } else {
            vec![(1., 1e20), (1., 1.), (1., -1e20)]
        };
        let panel = obs
            .iter()
            .map(|&(v, d)| vec![x * d + v])
            .collect::<Vec<_>>();
        let spec = SpectralShrinkageSpec {
            demean,
            ..Default::default()
        };
        let r = shrink_sample_covariance(&panel, &spec).unwrap();
        // Both sample gradients are 2 ∑xᵢ dxᵢ / 3 at the zero parameter.
        let s = r.sample_eigenvalues[0];
        assert!((s.d1[0] - 2. / 3.).abs() < 1e-14);
        assert!((s.d2[0][1] - 2. / 3.).abs() < 1e-14);
    }
}

#[test]
fn spectral_vjp_uses_linearity_for_mixed_cotangent_units() {
    // At a diagonal covariance, a diagonal adjoint leaves the off-diagonal
    // pullback unchanged even when their ratio exceeds the range of f64.
    let identity = vec![vec![1., 0.], vec![0., 1.]];
    let adj = |d| vec![vec![d, 1e-200], vec![1e-200, d]];
    for method in [ShrinkageMethod::Qis, ShrinkageMethod::AnsEpanechnikov] {
        let g = loewner_spectral_vjp(&identity, 30, method, &adj(0.)).unwrap();
        assert_ne!(g[0][1], 0.);
        let mixed = loewner_spectral_vjp(&identity, 30, method, &adj(1e308)).unwrap();
        assert_eq!(mixed[0][1], g[0][1]);
    }
}

#[test]
fn hmv_damping_does_not_depend_on_a_common_return_offset() {
    // All differences on this panel remain exactly representable after shifting.
    let panel = |cash: f64| {
        (0..23)
            .map(|i| {
                (0..4)
                    .map(|j| (((i * 19 + j * 15 + 6) * (3 + i + j * 7)) % 37) as f64 + cash)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    for linkage in [HmvLinkage::Single, HmvLinkage::Ward] {
        let gamma = estimate_optimal_hmv_gamma(&panel(0.), linkage).unwrap();
        let bumped = estimate_optimal_hmv_gamma(&panel(2f64.powi(51)), linkage).unwrap();
        assert_eq!(bumped, gamma);
    }
}

fn one_asset_trade() -> MultiPeriodConvexAllocationSpec<Dual2<2>> {
    let c = Dual2::from_value;
    MultiPeriodConvexAllocationSpec {
        expected_returns: vec![vec![c(0.5)]],
        covariances: vec![vec![vec![c(1.)]]],
        risk_aversion: c(1.),
        initial_weights: vec![c(1.)],
        turnover_penalties: vec![c(0.)],
        transaction_cost_matrix: None,
        smooth_tc_rates: None,
        smooth_tc_eps: 1.,
        lower_bounds: vec![c(0.)],
        upper_bounds: vec![c(2.)],
        factor_exposure_matrix: vec![],
    }
}

#[test]
fn multi_period_reports_true_l1_and_separate_smooth_execution_cost() {
    // The budget forces the unique holding 1. Its return and risk cancel.
    for d in [0., 2f64.powi(-45), 0.125] {
        for eps in [1., 1e165, 1e-168] {
            let mut s = one_asset_trade();
            s.initial_weights = vec![Dual2::variable(1. + d, 0)];
            s.smooth_tc_rates = Some(vec![Dual2::variable(1., 1)]);
            s.smooth_tc_eps = eps;
            let r = solve_multi_period_convex_allocation(&s).unwrap();
            let t = r.period_turnovers[0];
            assert_eq!(t.val, d);
            assert_eq!(t.d1[0], if d == 0. { 0. } else { 1. });
            let h = d.hypot(eps);
            let u = r.total_net_utility;
            let cost = d * d / (h + eps);
            for (v, w) in [
                (u.val, -cost),
                (u.d1[1], -cost),
                (u.d1[0], -d / h),
                (u.d2[0][1], -d / h),
                (u.d2[0][0], -(eps / h).powi(2) / h),
            ] {
                assert!(
                    (v - w).abs() <= 1e-12 * w.abs() + 1e-300,
                    "d={d:e},eps={eps:e}, {v:e} vs {w:e}"
                );
            }
        }
    }
}

#[test]
fn multi_period_combines_weighted_cost_and_signed_horizons_before_rounding() {
    for k in [0., 1e-200] {
        let mut s = one_asset_trade();
        s.initial_weights = vec![Dual2::variable(1e180, 0)];
        s.turnover_penalties = vec![Dual2::from_value(k)];
        let r = solve_multi_period_convex_allocation(&s).unwrap();
        let u = r.total_net_utility;
        assert!((u.val + 0.5 * k * 1e180 * 1e180).abs() <= 1e-13 * u.val.abs());
        assert!((u.d1[0] + k * 1e180).abs() <= 1e-13 * u.d1[0].abs());
    }
    let mut s = one_asset_trade();
    let c = Dual2::from_value;
    s.expected_returns = vec![vec![c(1e20)], vec![c(-1e20)]];
    s.turnover_penalties.push(c(0.));
    s.covariances.push(vec![vec![c(1.)]]);
    let r = solve_multi_period_convex_allocation(&s).unwrap();
    assert_eq!(r.total_net_utility.val, -1.);
}

#[test]
fn multi_period_keeps_coefficient_and_covariance_in_compatible_units() {
    type D = Dual2<2>;
    let c = D::from_value;
    for (q, l) in [(1e-310, 1e250), (1e-250, 1e250), (1e308, 1e-308), (1., 1.)] {
        let v = D::variable(1., 1) * l;
        let s = MultiPeriodConvexAllocationSpec {
            expected_returns: vec![vec![D::variable(0.5, 0) * (l * q), c(0.)]],
            covariances: vec![vec![vec![c(q), c(0.)], vec![c(0.), c(q)]]],
            risk_aversion: v,
            initial_weights: vec![c(0.5); 2],
            turnover_penalties: vec![c(0.)],
            transaction_cost_matrix: None,
            smooth_tc_rates: None,
            smooth_tc_eps: 1.,
            lower_bounds: vec![c(0.); 2],
            upper_bounds: vec![c(1.); 2],
            factor_exposure_matrix: vec![],
        };
        let r = solve_multi_period_convex_allocation(&s).unwrap();
        // w₀ = 1/2 + x/(2 y) for the return and risk multipliers x and y.
        let w = r.weights_trajectory[0][0];
        let u = r.total_net_utility / (l * q);
        for (a, b) in [
            (w.val, 0.75),
            (w.d1[0], 0.5),
            (w.d1[1], -0.25),
            (w.d2[0][1], -0.5),
            (u.val, 0.0625),
            (u.d1[0], 0.75),
            (u.d2[0][1], -0.25),
        ] {
            assert!((a - b).abs() < 1e-11, "{q:e} {l:e} {a:e} vs {b:e}");
        }
    }
}

#[test]
fn narrow_smooth_cost_has_a_unique_optimum_and_inverse_curvature_risk() {
    type D = Dual2<1>;
    let c = D::from_f64;
    let rate = 0.05;
    for eps in [0.01, 0.001, 0.0001, 0.00001] {
        let s = MultiPeriodConvexAllocationSpec {
            expected_returns: vec![vec![D::variable(-0.3, 0), c(0.)]],
            covariances: vec![vec![vec![c(1.), c(0.)], vec![c(0.), c(1.)]]],
            initial_weights: vec![c(0.35), c(0.65)],
            risk_aversion: c(1.),
            turnover_penalties: vec![c(0.)],
            transaction_cost_matrix: None,
            smooth_tc_rates: Some(vec![c(rate); 2]),
            smooth_tc_eps: eps,
            lower_bounds: vec![c(-2.); 2],
            upper_bounds: vec![c(2.); 2],
            factor_exposure_matrix: vec![],
        };
        // At x=.35, 2x−1=−.30 and the two smooth trade gradients vanish.
        let r = solve_multi_period_convex_allocation(&s).unwrap();
        let w = r.weights_trajectory[0][0];
        let slope = 0.5 / (1. + rate / eps);
        assert!(r.kkt_residual < 1e-11);
        assert!((w.val - 0.35).abs() < 1e-13);
        assert!((w.d1[0] - slope).abs() < 1e-12);
        assert!((r.total_net_utility.d2[0][0] - slope).abs() < 1e-12);
    }
}

#[test]
fn multi_period_minimum_variance_preserves_nested_risk_with_loose_boxes() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let c = J::from_f64;
    let x = J::variable(Dual2::variable(2., 0));
    let mut s = MultiPeriodConvexAllocationSpec {
        expected_returns: vec![vec![c(0.); 2]],
        covariances: vec![vec![vec![x, c(0.)], vec![c(0.), c(1.)]]],
        initial_weights: vec![c(0.5); 2],
        risk_aversion: c(1.),
        turnover_penalties: vec![c(0.)],
        transaction_cost_matrix: None,
        smooth_tc_rates: None,
        smooth_tc_eps: 1.,
        lower_bounds: vec![c(0.); 2],
        upper_bounds: vec![c(1.); 2],
        factor_exposure_matrix: vec![],
    };
    for (lo, hi) in [(0., 1.), (0., 1e30), (-1e308, 1e308)] {
        s.lower_bounds[0] = c(lo);
        s.upper_bounds[0] = c(hi);
        let r = solve_multi_period_convex_allocation(&s).unwrap();
        // min x w² + (1−w)² has the unique solution w = 1/(1+x).
        let w = r.weights_trajectory[0][0];
        assert!((w.val() - 1. / 3.).abs() < 1e-13);
        assert!((w.dv.d2[0][0] + 2. / 27.).abs() < 1e-13);
    }
}

#[test]
fn multi_period_rejects_even_one_ulp_of_inverted_bounds() {
    let mut s = one_asset_trade();
    s.lower_bounds[0] = Dual2::from_value(1_f64.next_up());
    s.upper_bounds[0] = Dual2::one();
    assert_eq!(
        solve_multi_period_convex_allocation(&s),
        Err(SchurAllocationError::InfeasibleConstraints)
    );
}

#[test]
fn multi_period_reports_the_net_factor_residual_before_rounding_gross_exposures() {
    let weights = vec![2., -1.5, 0.5];
    for u in [1e150, 1e308] {
        let s = MultiPeriodConvexAllocationSpec {
            expected_returns: vec![vec![0.; 3]],
            covariances: vec![vec![vec![1., 0., 0.], vec![0., 1., 0.], vec![0., 0., 1.]]],
            initial_weights: weights.clone(),
            risk_aversion: 1.,
            turnover_penalties: vec![0.],
            transaction_cost_matrix: None,
            smooth_tc_rates: None,
            smooth_tc_eps: 1.,
            lower_bounds: weights.clone(),
            upper_bounds: weights.clone(),
            factor_exposure_matrix: vec![vec![u], vec![u], vec![-u]],
        };
        let report = solve_multi_period_convex_allocation(&s).unwrap();
        assert_eq!(report.max_factor_exposure_abs, 0.);
    }
}
