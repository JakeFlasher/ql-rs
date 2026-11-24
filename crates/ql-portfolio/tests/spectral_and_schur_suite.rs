//! Integration test suite for analytical nonlinear spectral shrinkage (`spectral_shrinkage`)
//! and Schur-complement / Vecchia / multi-period allocation (`schur_allocation`).

use nalgebra::{Cholesky, DMatrix, DVector};
use ql_ad::{Dual, Dual2, Real, TapeScope};
use ql_portfolio::{
    HierarchicalMinimumVarianceSpec, HmvLinkage, MultiPeriodConvexAllocationSpec, SchurHrpSpec,
    ShrinkageMethod, SpectralShrinkageError, SpectralShrinkageSpec, VecchiaKnotNcoSpec,
    estimate_optimal_hmv_gamma, loewner_spectral_vjp, shrink_covariance_matrix,
    shrink_sample_covariance, solve_hierarchical_minimum_variance,
    solve_multi_period_convex_allocation, solve_vecchia_knot_nco, try_hierarchical_risk_parity,
    try_schur_complementary_hrp,
};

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

/// Ledoit–Wolf (2004) analytical linear shrinkage toward scaled identity `(tr(S)/p) I_p`.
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

/// Build a realistic multi-tier population covariance (bimodal / stepped eigenvalue spectrum where
/// nonlinear spectral shrinkage strictly dominates linear identity shrinkage) and simulate returns.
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
    let mut loss_ans_sing = 0.0;

    for t in 0..trials {
        let (pop_cov, returns) = build_population_cov_and_sample(p_sing, n_sing, &mut rng);
        let sample_cov = sample_covariance_f64(&returns);
        let lin_cov = linear_identity_shrinkage(&returns);
        let tr_sample: f64 = (0..p_sing).map(|i| sample_cov[i][i]).sum();

        if t == 0 {
            for bad_method in [ShrinkageMethod::Lis, ShrinkageMethod::Gis] {
                let err =
                    shrink_sample_covariance(&returns, &SpectralShrinkageSpec::new(bad_method))
                        .unwrap_err();
                assert_eq!(
                    err,
                    SpectralShrinkageError::SingularRatioUnsupported {
                        assets: p_sing,
                        observations: n_sing,
                    }
                );
                let err_mat =
                    shrink_covariance_matrix(&sample_cov, n_sing - 1, bad_method).unwrap_err();
                assert_eq!(
                    err_mat,
                    SpectralShrinkageError::SingularRatioUnsupported {
                        assets: p_sing,
                        observations: n_sing - 1,
                    }
                );
            }
        }

        loss_sample_sing += frobenius_diff(&sample_cov, &pop_cov);
        loss_lin_sing += frobenius_diff(&lin_cov, &pop_cov);

        for method in [ShrinkageMethod::Qis, ShrinkageMethod::AnsEpanechnikov] {
            let rep = shrink_sample_covariance(&returns, &SpectralShrinkageSpec::new(method))
                .expect("singular QIS/ANS must succeed");
            assert_eq!(rep.numerical_rank, n_sing - 1);
            assert!(rep.concentration_ratio > 2.0);
            assert!(
                rep.shrunk_eigenvalues.iter().all(|&d| d > 1e-4),
                "null-space shrunk eigenvalues must be strictly positive"
            );
            assert!(rep.trace_preservation_error < 1e-12);
            let tr_shrunk: f64 = (0..p_sing).map(|i| rep.shrunk_covariance[i][i]).sum();
            assert!((tr_shrunk - tr_sample).abs() < 1e-12);
            assert_spd_and_inverse_pair(&rep.shrunk_covariance, &rep.shrunk_precision, 1e-11);

            let loss = frobenius_diff(&rep.shrunk_covariance, &pop_cov);
            match method {
                ShrinkageMethod::Qis => loss_qis_sing += loss,
                ShrinkageMethod::AnsEpanechnikov => loss_ans_sing += loss,
                _ => unreachable!(),
            }
        }
    }

    assert!(
        loss_qis_sing < loss_sample_sing && loss_qis_sing < loss_lin_sing,
        "Singular QIS ({loss_qis_sing}) must beat sample ({loss_sample_sing}) and linear ({loss_lin_sing}) on p=30, n=15"
    );
    assert!(
        loss_ans_sing < loss_sample_sing && loss_ans_sing < loss_lin_sing,
        "Singular ANS ({loss_ans_sing}) must beat sample ({loss_sample_sing}) and linear ({loss_lin_sing}) on p=30, n=15"
    );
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

    for method in [
        ShrinkageMethod::Qis,
        ShrinkageMethod::Lis,
        ShrinkageMethod::Gis,
        ShrinkageMethod::AnsEpanechnikov,
    ] {
        // 1) Forward-mode Dual<4> JVP & Dual2<4> full Hessian
        let mut cov_d1 = vec![vec![Dual::<4>::from_f64(0.0); p]; p];
        let mut cov_d2 = vec![vec![Dual2::<4>::from_f64(0.0); p]; p];
        for i in 0..p {
            for j in 0..p {
                cov_d1[i][j].val = base_cov[i][j];
                cov_d2[i][j].val = base_cov[i][j];
                for a in 0..4 {
                    cov_d1[i][j].d[a] = dirs[a][i][j];
                    cov_d2[i][j].d1[a] = dirs[a][i][j];
                }
            }
        }
        let rep_d1 = shrink_covariance_matrix(&cov_d1, n_eff, method).unwrap();
        let out_d1 = scalar_spectral_probe(&rep_d1);

        let rep_d2 = shrink_covariance_matrix(&cov_d2, n_eff, method).unwrap();
        let out_d2 = scalar_spectral_probe(&rep_d2);

        // 2) Reverse-mode ArenaTape VJP + analytical loewner_spectral_vjp
        let guard = TapeScope::guard();
        let theta_vars: Vec<_> = (0..4)
            .map(|_| TapeScope::with_active(|t| t.variable(0.0)))
            .collect();
        let mut cov_tv = vec![vec![ql_ad::TapeVar::from_f64(0.0); p]; p];
        for i in 0..p {
            for j in 0..p {
                let mut cell = ql_ad::TapeVar::from_f64(base_cov[i][j]);
                for a in 0..4 {
                    cell += theta_vars[a] * dirs[a][i][j];
                }
                cov_tv[i][j] = cell;
            }
        }
        let rep_tv = shrink_covariance_matrix(&cov_tv, n_eff, method).unwrap();
        let out_tv = scalar_spectral_probe(&rep_tv);
        let adj = TapeScope::gradient_from(out_tv);
        let _ = guard.stop();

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
            let mut c = base_cov.clone();
            for i in 0..p {
                for j in 0..p {
                    for a in 0..4 {
                        c[i][j] += th[a] * dirs[a][i][j];
                    }
                }
            }
            let r = shrink_covariance_matrix(&c, n_eff, method).unwrap();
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
            let mut tp = [0.0; 4];
            let mut tm = [0.0; 4];
            tp[a] = eps1;
            tm[a] = -eps1;
            let (fp, cp) = eval_theta(&tp);
            let (fm, cm) = eval_theta(&tm);
            let fd_grad = (fp - fm) / (2.0 * eps1);
            let fd_cov_grad = (cp - cm) / (2.0 * eps1);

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
                (adj.gradient(theta_vars[a]) - fd_grad).abs() < 1e-7,
                "{method:?} ArenaTape VJP mismatch dir {a}: got {}, fd {fd_grad}",
                adj.gradient(theta_vars[a])
            );
            assert!(
                (vjp_dir - fd_cov_grad).abs() < 1e-7,
                "{method:?} loewner_spectral_vjp mismatch dir {a}: got {vjp_dir}, fd {fd_cov_grad}"
            );

            // Central finite-difference second-order curvature (< 1e-5)
            let mut p_v = [0.0; 4];
            let mut m_v = [0.0; 4];
            p_v[a] = eps2;
            m_v[a] = -eps2;
            let fd_haa = (eval_theta(&p_v).0 - 2.0 * f0 + eval_theta(&m_v).0) / (eps2 * eps2);
            assert!(
                (out_d2.d2[a][a] - fd_haa).abs() < 1e-5,
                "{method:?} Dual2 diag Hessian ({a},{a}) mismatch: got {}, fd {fd_haa}",
                out_d2.d2[a][a]
            );

            for b in (a + 1)..4 {
                let mut tpp = [0.0; 4];
                let mut tpm = [0.0; 4];
                let mut tmp_v = [0.0; 4];
                let mut tmm = [0.0; 4];
                tpp[a] = eps2;
                tpp[b] = eps2;
                tpm[a] = eps2;
                tpm[b] = -eps2;
                tmp_v[a] = -eps2;
                tmp_v[b] = eps2;
                tmm[a] = -eps2;
                tmm[b] = -eps2;
                let fd_hab = (eval_theta(&tpp).0 - eval_theta(&tpm).0 - eval_theta(&tmp_v).0
                    + eval_theta(&tmm).0)
                    / (4.0 * eps2 * eps2);
                assert!(
                    (out_d2.d2[a][b] - fd_hab).abs() < 1e-5,
                    "{method:?} Dual2 mixed Hessian ({a},{b}) mismatch: got {}, fd {fd_hab}",
                    out_d2.d2[a][b]
                );
            }
        }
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

    let eval_sing_ret = |d0: f64, d1: f64| -> f64 {
        let mut r = sing_returns.clone();
        r[0][1] += d0;
        r[2][5] += d1;
        let rep = shrink_sample_covariance(&r, &SpectralShrinkageSpec::new(ShrinkageMethod::Qis))
            .unwrap();
        scalar_spectral_probe(&rep)
    };
    let h1 = 1e-6;
    let h2 = 1.5e-4;
    let fd_g0 = (eval_sing_ret(h1, 0.0) - eval_sing_ret(-h1, 0.0)) / (2.0 * h1);
    let fd_g1 = (eval_sing_ret(0.0, h1) - eval_sing_ret(0.0, -h1)) / (2.0 * h1);
    let fd_h01 = (eval_sing_ret(h2, h2) - eval_sing_ret(h2, -h2) - eval_sing_ret(-h2, h2)
        + eval_sing_ret(-h2, -h2))
        / (4.0 * h2 * h2);
    assert!((probe_sing.d1[0] - fd_g0).abs() < 1e-7);
    assert!((probe_sing.d1[1] - fd_g1).abs() < 1e-7);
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

    for method in [
        ShrinkageMethod::Qis,
        ShrinkageMethod::Gis,
        ShrinkageMethod::AnsEpanechnikov,
    ] {
        let mut cov_d2 = vec![vec![Dual2::<3>::from_f64(0.0); p]; p];
        for i in 0..p {
            for j in 0..p {
                cov_d2[i][j].val = base_cov[i][j];
                for a in 0..3 {
                    cov_d2[i][j].d1[a] = dirs[a][i][j];
                }
            }
        }
        let rep_d2 = shrink_covariance_matrix(&cov_d2, n_eff, method).unwrap();
        let out_d2 = scalar_spectral_probe(&rep_d2);
        assert!(out_d2.all_lanes_finite(), "confluent Dual2 must be finite");

        let guard = TapeScope::guard();
        let tv_theta: Vec<_> = (0..3)
            .map(|_| TapeScope::with_active(|t| t.variable(0.0)))
            .collect();
        let mut cov_tv = vec![vec![ql_ad::TapeVar::from_f64(0.0); p]; p];
        for i in 0..p {
            for j in 0..p {
                let mut cell = ql_ad::TapeVar::from_f64(base_cov[i][j]);
                for a in 0..3 {
                    cell += tv_theta[a] * dirs[a][i][j];
                }
                cov_tv[i][j] = cell;
            }
        }
        let rep_tv = shrink_covariance_matrix(&cov_tv, n_eff, method).unwrap();
        let out_tv = scalar_spectral_probe(&rep_tv);
        let adj = TapeScope::gradient_from(out_tv);
        let _ = guard.stop();

        let eval_theta = |th: &[f64; 3]| -> f64 {
            let mut c = base_cov.clone();
            for i in 0..p {
                for j in 0..p {
                    for a in 0..3 {
                        c[i][j] += th[a] * dirs[a][i][j];
                    }
                }
            }
            let r = shrink_covariance_matrix(&c, n_eff, method).unwrap();
            scalar_spectral_probe(&r)
        };

        let f0 = eval_theta(&[0.0; 3]);
        let eps1 = 1e-6;
        let eps2 = 1.5e-4;
        for a in 0..3 {
            let mut tp = [0.0; 3];
            let mut tm = [0.0; 3];
            tp[a] = eps1;
            tm[a] = -eps1;
            let fd_g = (eval_theta(&tp) - eval_theta(&tm)) / (2.0 * eps1);
            assert!(
                (out_d2.d1[a] - fd_g).abs() < 1e-7,
                "confluent {method:?} JVP mismatch dir {a}: got {}, fd {fd_g}",
                out_d2.d1[a]
            );
            assert!(
                (adj.gradient(tv_theta[a]) - fd_g).abs() < 1e-7,
                "confluent {method:?} ArenaTape VJP mismatch dir {a}"
            );

            let mut tp2 = [0.0; 3];
            let mut tm2 = [0.0; 3];
            tp2[a] = eps2;
            tm2[a] = -eps2;
            let fd_haa = (eval_theta(&tp2) - 2.0 * f0 + eval_theta(&tm2)) / (eps2 * eps2);
            assert!(
                (out_d2.d2[a][a] - fd_haa).abs() < 1e-5,
                "confluent {method:?} diag Hessian ({a},{a}) mismatch: got {}, fd {fd_haa}",
                out_d2.d2[a][a]
            );
            for b in (a + 1)..3 {
                let mut tpp = [0.0; 3];
                let mut tpm = [0.0; 3];
                let mut tmp_v = [0.0; 3];
                let mut tmm = [0.0; 3];
                tpp[a] = eps2;
                tpp[b] = eps2;
                tpm[a] = eps2;
                tpm[b] = -eps2;
                tmp_v[a] = -eps2;
                tmp_v[b] = eps2;
                tmm[a] = -eps2;
                tmm[b] = -eps2;
                let fd_hab = (eval_theta(&tpp) - eval_theta(&tpm) - eval_theta(&tmp_v)
                    + eval_theta(&tmm))
                    / (4.0 * eps2 * eps2);
                assert!(
                    (out_d2.d2[a][b] - fd_hab).abs() < 1e-5,
                    "confluent {method:?} mixed Hessian ({a},{b}) mismatch: got {}, fd {fd_hab}",
                    out_d2.d2[a][b]
                );
            }
        }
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
    let lift_spec = |th: &[Dual2<5>; 5]| -> MultiPeriodConvexAllocationSpec<Dual2<5>> {
        let mut mu: Vec<Vec<Dual2<5>>> = base
            .expected_returns
            .iter()
            .map(|r| r.iter().map(|&v| Dual2::from_f64(v)).collect())
            .collect();
        mu[0][0] += th[0];

        let mut covs: Vec<Vec<Vec<Dual2<5>>>> = base
            .covariances
            .iter()
            .map(|mat| {
                mat.iter()
                    .map(|r| r.iter().map(|&v| Dual2::from_f64(v)).collect())
                    .collect()
            })
            .collect();
        covs[1][0][0] += th[1] * 0.5;
        covs[1][0][3] += th[1] * 0.2;
        covs[1][3][0] += th[1] * 0.2;

        let mut w0: Vec<Dual2<5>> = base
            .initial_weights
            .iter()
            .map(|&v| Dual2::from_f64(v))
            .collect();
        w0[1] += th[2];
        w0[2] -= th[2];

        let lam = Dual2::from_f64(base.risk_aversion) + th[3];
        let mut kap: Vec<Dual2<5>> = base
            .turnover_penalties
            .iter()
            .map(|&v| Dual2::from_f64(v))
            .collect();
        kap[0] += th[4];

        MultiPeriodConvexAllocationSpec {
            expected_returns: mu,
            covariances: covs,
            initial_weights: w0,
            risk_aversion: lam,
            turnover_penalties: kap,
            transaction_cost_matrix: base.transaction_cost_matrix.as_ref().map(|tc| {
                tc.iter()
                    .map(|r| r.iter().map(|&v| Dual2::from_f64(v)).collect())
                    .collect()
            }),
            smooth_tc_rates: base
                .smooth_tc_rates
                .as_ref()
                .map(|r| r.iter().map(|&v| Dual2::from_f64(v)).collect()),
            smooth_tc_eps: base.smooth_tc_eps,
            lower_bounds: base
                .lower_bounds
                .iter()
                .map(|&v| Dual2::from_f64(v))
                .collect(),
            upper_bounds: base
                .upper_bounds
                .iter()
                .map(|&v| Dual2::from_f64(v))
                .collect(),
            factor_exposure_matrix: base
                .factor_exposure_matrix
                .iter()
                .map(|r| r.iter().map(|&v| Dual2::from_f64(v)).collect())
                .collect(),
        }
    };

    let th_d2: [Dual2<5>; 5] = std::array::from_fn(|idx| Dual2::variable(0.0, idx));
    let rep_d2 = solve_multi_period_convex_allocation(&lift_spec(&th_d2)).unwrap();
    let out_d2 = probe_trajectory(&rep_d2);

    // Also evaluate Dual<5> and ArenaTape VJP on the exact same 5 parameters!
    let th_d1: [Dual<5>; 5] = std::array::from_fn(|idx| Dual::variable(0.0, idx));
    let mut mu_d1: Vec<Vec<Dual<5>>> = base
        .expected_returns
        .iter()
        .map(|r| r.iter().map(|&v| Dual::from_f64(v)).collect())
        .collect();
    mu_d1[0][0] += th_d1[0];
    let mut covs_d1: Vec<Vec<Vec<Dual<5>>>> = base
        .covariances
        .iter()
        .map(|m| {
            m.iter()
                .map(|r| r.iter().map(|&v| Dual::from_f64(v)).collect())
                .collect()
        })
        .collect();
    covs_d1[1][0][0] += th_d1[1] * 0.5;
    covs_d1[1][0][3] += th_d1[1] * 0.2;
    covs_d1[1][3][0] += th_d1[1] * 0.2;
    let mut w0_d1: Vec<Dual<5>> = base
        .initial_weights
        .iter()
        .map(|&v| Dual::from_f64(v))
        .collect();
    w0_d1[1] += th_d1[2];
    w0_d1[2] -= th_d1[2];
    let mut kap_d1: Vec<Dual<5>> = base
        .turnover_penalties
        .iter()
        .map(|&v| Dual::from_f64(v))
        .collect();
    kap_d1[0] += th_d1[4];
    let rep_d1 = solve_multi_period_convex_allocation(&MultiPeriodConvexAllocationSpec {
        expected_returns: mu_d1,
        covariances: covs_d1,
        initial_weights: w0_d1,
        risk_aversion: Dual::from_f64(base.risk_aversion) + th_d1[3],
        turnover_penalties: kap_d1,
        transaction_cost_matrix: base.transaction_cost_matrix.as_ref().map(|tc| {
            tc.iter()
                .map(|r| r.iter().map(|&v| Dual::from_f64(v)).collect())
                .collect()
        }),
        smooth_tc_rates: base
            .smooth_tc_rates
            .as_ref()
            .map(|r| r.iter().map(|&v| Dual::from_f64(v)).collect()),
        smooth_tc_eps: base.smooth_tc_eps,
        lower_bounds: base
            .lower_bounds
            .iter()
            .map(|&v| Dual::from_f64(v))
            .collect(),
        upper_bounds: base
            .upper_bounds
            .iter()
            .map(|&v| Dual::from_f64(v))
            .collect(),
        factor_exposure_matrix: base
            .factor_exposure_matrix
            .iter()
            .map(|r| r.iter().map(|&v| Dual::from_f64(v)).collect())
            .collect(),
    })
    .unwrap();
    let out_d1 = probe_trajectory(&rep_d1);

    let guard = TapeScope::guard();
    let tv_th: [ql_ad::TapeVar<f64>; 5] =
        std::array::from_fn(|_| TapeScope::with_active(|t| t.variable(0.0)));
    let mut mu_tv: Vec<Vec<_>> = base
        .expected_returns
        .iter()
        .map(|r| r.iter().map(|&v| ql_ad::TapeVar::from_f64(v)).collect())
        .collect();
    mu_tv[0][0] += tv_th[0];
    let mut covs_tv: Vec<Vec<Vec<_>>> = base
        .covariances
        .iter()
        .map(|m| {
            m.iter()
                .map(|r| r.iter().map(|&v| ql_ad::TapeVar::from_f64(v)).collect())
                .collect()
        })
        .collect();
    covs_tv[1][0][0] += tv_th[1] * 0.5;
    covs_tv[1][0][3] += tv_th[1] * 0.2;
    covs_tv[1][3][0] += tv_th[1] * 0.2;
    let mut w0_tv: Vec<_> = base
        .initial_weights
        .iter()
        .map(|&v| ql_ad::TapeVar::from_f64(v))
        .collect();
    w0_tv[1] += tv_th[2];
    w0_tv[2] -= tv_th[2];
    let mut kap_tv: Vec<_> = base
        .turnover_penalties
        .iter()
        .map(|&v| ql_ad::TapeVar::from_f64(v))
        .collect();
    kap_tv[0] += tv_th[4];
    let rep_tv = solve_multi_period_convex_allocation(&MultiPeriodConvexAllocationSpec {
        expected_returns: mu_tv,
        covariances: covs_tv,
        initial_weights: w0_tv,
        risk_aversion: ql_ad::TapeVar::from_f64(base.risk_aversion) + tv_th[3],
        turnover_penalties: kap_tv,
        transaction_cost_matrix: base.transaction_cost_matrix.as_ref().map(|tc| {
            tc.iter()
                .map(|r| r.iter().map(|&v| ql_ad::TapeVar::from_f64(v)).collect())
                .collect()
        }),
        smooth_tc_rates: base
            .smooth_tc_rates
            .as_ref()
            .map(|r| r.iter().map(|&v| ql_ad::TapeVar::from_f64(v)).collect()),
        smooth_tc_eps: base.smooth_tc_eps,
        lower_bounds: base
            .lower_bounds
            .iter()
            .map(|&v| ql_ad::TapeVar::from_f64(v))
            .collect(),
        upper_bounds: base
            .upper_bounds
            .iter()
            .map(|&v| ql_ad::TapeVar::from_f64(v))
            .collect(),
        factor_exposure_matrix: base
            .factor_exposure_matrix
            .iter()
            .map(|r| r.iter().map(|&v| ql_ad::TapeVar::from_f64(v)).collect())
            .collect(),
    })
    .unwrap();
    let out_tv = probe_trajectory(&rep_tv);
    let adj = TapeScope::gradient_from(out_tv);
    let _ = guard.stop();

    // Central finite-difference verification
    let eval_f64 = |th: &[f64; 5]| -> f64 {
        let mut s = base.clone();
        s.expected_returns[0][0] += th[0];
        s.covariances[1][0][0] += th[1] * 0.5;
        s.covariances[1][0][3] += th[1] * 0.2;
        s.covariances[1][3][0] += th[1] * 0.2;
        s.initial_weights[1] += th[2];
        s.initial_weights[2] -= th[2];
        s.risk_aversion += th[3];
        s.turnover_penalties[0] += th[4];
        let rep = solve_multi_period_convex_allocation(&s).unwrap();
        probe_trajectory(&rep)
    };

    let f0 = eval_f64(&[0.0; 5]);
    let eps1 = 1e-6;
    let eps2 = 2e-5;
    for a in 0..5 {
        let mut tp = [0.0; 5];
        let mut tm = [0.0; 5];
        tp[a] = eps1;
        tm[a] = -eps1;
        let fd_g = (eval_f64(&tp) - eval_f64(&tm)) / (2.0 * eps1);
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
            (adj.gradient(tv_th[a]) - fd_g).abs() < 1e-7,
            "Multi-period ArenaTape VJP mismatch param {a}: got {}, fd {fd_g}",
            adj.gradient(tv_th[a])
        );

        let mut tp2 = [0.0; 5];
        let mut tm2 = [0.0; 5];
        tp2[a] = eps2;
        tm2[a] = -eps2;
        let fd_haa = (eval_f64(&tp2) - 2.0 * f0 + eval_f64(&tm2)) / (eps2 * eps2);
        assert!(
            (out_d2.d2[a][a] - fd_haa).abs() < 1e-6,
            "Multi-period Dual2 diag Hessian ({a},{a}) mismatch: got {}, fd {fd_haa}",
            out_d2.d2[a][a]
        );

        for b in (a + 1)..5 {
            let mut tpp = [0.0; 5];
            let mut tpm = [0.0; 5];
            let mut tmp_v = [0.0; 5];
            let mut tmm = [0.0; 5];
            tpp[a] = eps2;
            tpp[b] = eps2;
            tpm[a] = eps2;
            tpm[b] = -eps2;
            tmp_v[a] = -eps2;
            tmp_v[b] = eps2;
            tmm[a] = -eps2;
            tmm[b] = -eps2;
            let fd_hab = (eval_f64(&tpp) - eval_f64(&tpm) - eval_f64(&tmp_v) + eval_f64(&tmm))
                / (4.0 * eps2 * eps2);
            assert!(
                (out_d2.d2[a][b] - fd_hab).abs() < 1e-6,
                "Multi-period Dual2 mixed Hessian ({a},{b}) mismatch: got {}, fd {fd_hab}",
                out_d2.d2[a][b]
            );
        }
    }
}
