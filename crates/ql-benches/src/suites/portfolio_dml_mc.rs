//! Suites 178–182: Portfolio spectral shrinkage, Schur/Vecchia/KKT allocation,
//! Volterra propagator & spectral GLFT execution, discontinuous LRM/Gamma DML,
//! and primal-dual path-signature optimal stopping benchmarks.

use std::cell::RefCell;
use std::hint::black_box;

use crate::harness::{BenchConfig, ComparisonRow, configured_counts, run_comparison_ordered};
use ql_ad::{Dual, Dual2, Real};
use ql_dml::{
    DiscontinuousPayoffKind, GammaDiffPolynomialConfig, GammaDiffPolynomialRegressor,
    MultiAssetTerminalSpec, PolynomialBasisKind, SecondOrderTwinNet, SmoothActivation,
    TerminalDiffusionLaw, apply_loo_control_variate_1st_order, apply_loo_control_variate_2nd_order,
    black_scholes_terminal_scores, generate_terminal_lrm_dataset,
};
use ql_math::PhiloxRng;
use ql_mc::{
    SignatureBasisKind, SignatureBermudanSpec, StateAugmentationMode, augment_trajectory,
    identity_signature, price_signature_bermudan_option, signature_dimension, simulate_gbm_batch,
    step_signature, tensor_exp_truncated, tensor_product_truncated,
};
use ql_portfolio::{
    GlftSpectralSpec, MultiAssetPropagatorSpec, MultiPeriodConvexAllocationSpec,
    OrnsteinUhlenbeckAlphaSpec, PropagatorKernelSpec, ShrinkageMethod, TerminalExecutionTarget,
    VecchiaKnotNcoSpec, loewner_spectral_vjp, shrink_covariance_matrix,
    solve_glft_spectral_market_making, solve_multi_asset_propagator_execution,
    solve_multi_period_convex_allocation, solve_vecchia_knot_nco,
};

// ============================================================================
// Suite 178: QIS Nonlinear Spectral Shrinkage — Entrywise FD vs Loewner AD VJP
// ============================================================================

struct Suite178Fixture {
    sample_cov: Vec<Vec<f64>>,
    adj_shrunk_cov: Vec<Vec<f64>>,
    probe_weights: Vec<Vec<f64>>,
    n_eff: usize,
}

fn build_suite_178_fixture(p: usize, n_eff: usize) -> Suite178Fixture {
    // Construct a strictly SPD sample covariance with well-separated multi-factor spectrum.
    let mut sample_cov = vec![vec![0.0; p]; p];
    for i in 0..p {
        let fi1 = 0.22 * (1.0 + 0.35 * ((i as f64) * 0.71).sin());
        let fi2 = 0.14 * ((i as f64) * 1.13 + 0.4).cos();
        let fi3 = 0.09 * ((i as f64) * 1.77 - 0.2).sin();
        for j in i..p {
            let fj1 = 0.22 * (1.0 + 0.35 * ((j as f64) * 0.71).sin());
            let fj2 = 0.14 * ((j as f64) * 1.13 + 0.4).cos();
            let fj3 = 0.09 * ((j as f64) * 1.77 - 0.2).sin();
            let decay = (-0.18 * ((j - i) as f64)).exp();
            let mut val = fi1 * fj1 + fi2 * fj2 + fi3 * fj3 + 0.015 * decay;
            if i == j {
                val += 0.045 + 0.0045 * (i as f64);
            }
            sample_cov[i][j] = val;
            sample_cov[j][i] = val;
        }
    }

    // Symmetric upstream cotangent \bar{\Sigma} = dL / d\hat{\Sigma} and positive-definite
    // probe matrix M contracting the gradient matrix dL / dS without sign cancellation.
    let mut adj_shrunk_cov = vec![vec![0.0; p]; p];
    let mut probe_weights = vec![vec![0.0; p]; p];
    for i in 0..p {
        let wi = 0.4 + 0.6 * (((i + 1) as f64) * 0.53).cos();
        for j in i..p {
            let wj = 0.4 + 0.6 * (((j + 1) as f64) * 0.53).cos();
            let u = wi * wj
                + if i == j {
                    0.35 + 0.02 * (i as f64)
                } else {
                    -0.04
                };
            adj_shrunk_cov[i][j] = u;
            adj_shrunk_cov[j][i] = u;

            let m_ij = (0.25
                + 0.15 * (((i + j + 1) as f64) * 0.37).sin().abs()
                + if i == j { 0.8 } else { 0.0 })
                / ((p * p) as f64);
            probe_weights[i][j] = m_ij;
            probe_weights[j][i] = m_ij;
        }
    }

    Suite178Fixture {
        sample_cov,
        adj_shrunk_cov,
        probe_weights,
        n_eff,
    }
}

#[inline]
fn frobenius_sym_dot(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    let p = a.len();
    let mut diag = 0.0;
    let mut off = 0.0;
    for i in 0..p {
        diag += a[i][i] * b[i][i];
        for j in (i + 1)..p {
            off += a[i][j] * b[i][j];
        }
    }
    diag + 2.0 * off
}

fn eval_suite_178_baseline_grad(fx: &Suite178Fixture, s_in: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let p = s_in.len();
    let eps = 1e-8;
    let mut s_work = s_in.to_vec();
    let mut grad = vec![vec![0.0; p]; p];

    let rep0 = shrink_covariance_matrix(&s_work, fx.n_eff, ShrinkageMethod::Qis)
        .expect("Suite 178 primal QIS shrink");
    let l0 = frobenius_sym_dot(&fx.adj_shrunk_cov, &rep0.shrunk_covariance);

    for a in 0..p {
        let orig_aa = s_work[a][a];
        s_work[a][a] = orig_aa + eps;
        let rep_p = shrink_covariance_matrix(&s_work, fx.n_eff, ShrinkageMethod::Qis)
            .expect("Suite 178 +eps diagonal QIS shrink");
        let lp = frobenius_sym_dot(&fx.adj_shrunk_cov, &rep_p.shrunk_covariance);
        s_work[a][a] = orig_aa;
        grad[a][a] = (lp - l0) / eps;

        for b in (a + 1)..p {
            let orig_ab = s_work[a][b];
            s_work[a][b] = orig_ab + eps;
            s_work[b][a] = orig_ab + eps;
            let rep_p = shrink_covariance_matrix(&s_work, fx.n_eff, ShrinkageMethod::Qis)
                .expect("Suite 178 +eps off-diagonal QIS shrink");
            let lp = frobenius_sym_dot(&fx.adj_shrunk_cov, &rep_p.shrunk_covariance);
            s_work[a][b] = orig_ab;
            s_work[b][a] = orig_ab;

            // Symmetric perturbation E_{ab} + E_{ba} yields <dL/dS, E_{ab} + E_{ba}>_F = 2 (dL/dS)_{ab}.
            let gab = (lp - l0) / (2.0 * eps);
            grad[a][b] = gab;
            grad[b][a] = gab;
        }
    }
    grad
}

pub fn benchmark_qis_spectral_shrinkage_loewner_ad(scale: usize) -> ComparisonRow {
    benchmark_qis_spectral_shrinkage_loewner_ad_ordered(scale, false)
}

pub fn benchmark_qis_spectral_shrinkage_loewner_ad_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "178_qis_spectral_shrinkage_loewner_ad";
    let desc = "Ledoit-Wolf QIS spectral covariance shrinkage adjoint: p(p+1)/2 symmetric FD eigensolves vs single-eigensolve Loewner VJP";
    let tol = 1e-4;
    let (warmup_iters, samples) = configured_counts(2, 7);
    if samples == 0 {
        return run_comparison_ordered(
            id,
            desc,
            BenchConfig {
                warmup_iters,
                samples,
                iters_per_sample: 1,
            },
            tol,
            reversed,
            || 0.0,
            || 0.0,
        );
    }

    let (p, n_eff) = if scale >= 5 { (24, 56) } else { (10, 24) };
    let fx = build_suite_178_fixture(p, n_eff);
    let last_fd = RefCell::new(Vec::new());
    let last_vjp = RefCell::new(Vec::new());

    let mut row = run_comparison_ordered(
        id,
        desc,
        BenchConfig {
            warmup_iters,
            samples,
            iters_per_sample: 1,
        },
        tol,
        reversed,
        || {
            let s_in = black_box(&fx.sample_cov);
            let g_fd = eval_suite_178_baseline_grad(&fx, s_in);
            let summary = frobenius_sym_dot(&fx.probe_weights, &g_fd);
            *last_fd.borrow_mut() = g_fd;
            summary
        },
        || {
            let s_in = black_box(&fx.sample_cov);
            let adj_in = black_box(&fx.adj_shrunk_cov);
            let g_vjp = loewner_spectral_vjp(s_in, fx.n_eff, ShrinkageMethod::Qis, adj_in)
                .expect("Suite 178 Loewner VJP");
            let summary = frobenius_sym_dot(&fx.probe_weights, &g_vjp);
            *last_vjp.borrow_mut() = g_vjp;
            summary
        },
    );

    let g_fd = last_fd.into_inner();
    let g_vjp = last_vjp.into_inner();
    let mut max_entry_diff = 0.0_f64;
    for i in 0..p {
        for j in 0..p {
            max_entry_diff = max_entry_diff.max((g_fd[i][j] - g_vjp[i][j]).abs());
        }
    }
    assert!(
        max_entry_diff <= tol,
        "Suite 178 entrywise VJP parity failed: max_entry_diff={max_entry_diff:.3e}"
    );
    row.max_abs_diff = row.max_abs_diff.max(max_entry_diff);
    row.parity_diff = row.max_abs_diff;
    row.parity_ok = row.parity_diff.is_finite() && row.parity_diff <= tol;
    row
}

// ============================================================================
// Suite 179: Vecchia Knot NCO Bridge + Multi-Period Convex KKT IFT (Dual2)
// ============================================================================

struct Suite179Fixture {
    p: usize,
    horizons: usize,
    clusters: Vec<Vec<usize>>,
    knot_indices: Vec<usize>,
    base_cov: Vec<Vec<f64>>,
    factor_b: Vec<Vec<f64>>,
    base_returns: Vec<Vec<f64>>,
    nco_signal: Vec<f64>,
    lower_bounds: Vec<f64>,
    upper_bounds: Vec<f64>,
}

fn build_suite_179_fixture(p: usize, num_clusters: usize, horizons: usize) -> Suite179Fixture {
    let cluster_size = p / num_clusters;
    let clusters: Vec<Vec<usize>> = (0..num_clusters)
        .map(|c| (c * cluster_size..(c + 1) * cluster_size).collect())
        .collect();
    // Single global conditioning knot triggers exact rank-1 Sherman-Morrison Woodbury downdates.
    let knot_indices = vec![0usize];

    let mut base_cov = vec![vec![0.0; p]; p];
    for i in 0..p {
        let mkt_i = 0.16 + 0.04 * ((i as f64) * 0.61).sin();
        let sec_i = 0.11 * (((i / cluster_size) as f64) * 1.1 + 0.3).cos();
        for j in i..p {
            let mkt_j = 0.16 + 0.04 * ((j as f64) * 0.61).sin();
            let sec_j = 0.11 * (((j / cluster_size) as f64) * 1.1 + 0.3).cos();
            let same_cluster = if i / cluster_size == j / cluster_size {
                0.008
            } else {
                0.0
            };
            let mut c = mkt_i * mkt_j + sec_i * sec_j + same_cluster;
            if i == j {
                c += 0.032 + 0.0025 * (i as f64);
            }
            base_cov[i][j] = c;
            base_cov[j][i] = c;
        }
    }

    // Centered market-neutrality factor column orthogonal to 1_p so 1^T w = 1, B^T w = 0 is well-posed.
    let raw_f: Vec<f64> = (0..p).map(|i| ((i as f64) * 0.83 - 0.5).sin()).collect();
    let mean_f = raw_f.iter().sum::<f64>() / (p as f64);
    let factor_b: Vec<Vec<f64>> = raw_f.into_iter().map(|v| vec![v - mean_f]).collect();

    let nco_signal: Vec<f64> = (0..p)
        .map(|i| 0.06 + 0.025 * ((i as f64) * 0.91 + 0.2).cos())
        .collect();
    let base_returns: Vec<Vec<f64>> = (0..horizons)
        .map(|h| {
            (0..p)
                .map(|i| {
                    0.045
                        + 0.038 * (((i + 2 * h) as f64) * 0.77).sin()
                        + 0.015 * ((i as f64) * 1.31).cos()
                })
                .collect()
        })
        .collect();

    let ub_val = (2.35 / (p as f64)).min(0.45);
    let lower_bounds = vec![0.005; p];
    let upper_bounds = vec![ub_val; p];

    Suite179Fixture {
        p,
        horizons,
        clusters,
        knot_indices,
        base_cov,
        factor_b,
        base_returns,
        nco_signal,
        lower_bounds,
        upper_bounds,
    }
}

fn eval_suite_179_objective<T: Real, const P: usize>(fx: &Suite179Fixture, theta: &[T; P]) -> T {
    let p = fx.p;
    let h_len = fx.horizons;

    let cov_scale = T::one() + theta[0] * 0.25;
    let diag_shift = theta[1] * 0.012;
    let mut cov_nco = vec![vec![T::zero(); p]; p];
    for i in 0..p {
        for j in 0..p {
            let mut v = cov_scale * fx.base_cov[i][j];
            if i == j {
                v += diag_shift * (1.0 + 0.1 * (i as f64));
            }
            cov_nco[i][j] = v;
        }
    }
    let sig_nco: Vec<T> = (0..p)
        .map(|i| T::from_f64(fx.nco_signal[i]) + theta[2] * (0.04 * ((i as f64 + 1.0) * 0.5).cos()))
        .collect();

    let nco_spec = VecchiaKnotNcoSpec {
        covariance: cov_nco.clone(),
        expected_returns: Some(sig_nco),
        num_clusters: fx.clusters.len(),
        num_knots: fx.knot_indices.len(),
        clusters: Some(fx.clusters.clone()),
        knot_indices: Some(fx.knot_indices.clone()),
        fallback_ridge: 1e-6,
    };
    let nco_rep = solve_vecchia_knot_nco(&nco_spec).expect("Suite 179 Vecchia knot NCO");
    debug_assert!(!nco_rep.used_rank_deficient_fallback);

    let risk_shift = if P > 3 { theta[3] } else { theta[0] };
    let risk_aversion = T::from_f64(3.2) + risk_shift * 0.8;
    let mut expected_returns = Vec::with_capacity(h_len);
    let mut covariances = Vec::with_capacity(h_len);
    let mut turnover_penalties = Vec::with_capacity(h_len);

    for (h, base_ret_h) in fx.base_returns.iter().enumerate().take(h_len) {
        let alpha_tilt = if P > 4 { theta[4] } else { theta[2] };
        let horizon_decay = 1.0 / (1.0 + 0.25 * (h as f64));
        expected_returns.push(
            (0..p)
                .map(|i| {
                    T::from_f64(base_ret_h[i])
                        + alpha_tilt * (0.03 * horizon_decay * ((i + h) as f64 * 0.67).sin())
                })
                .collect(),
        );

        let h_scale = T::from_f64(1.0 + 0.08 * (h as f64))
            + if P > 5 {
                theta[5] * (0.12 * (h + 1) as f64)
            } else {
                T::zero()
            };
        let mut cov_h = vec![vec![T::zero(); p]; p];
        for i in 0..p {
            for j in 0..p {
                cov_h[i][j] = cov_nco[i][j] * h_scale;
            }
        }
        covariances.push(cov_h);

        let kap_shift = if P > 6 { theta[6] } else { theta[0] };
        turnover_penalties.push(T::from_f64(0.18 + 0.04 * (h as f64)) + kap_shift * 0.06);
    }

    let tc_shift = if P > 7 { theta[7] } else { theta[1] };
    let smooth_tc_rates = Some(
        (0..p)
            .map(|i| T::from_f64(0.0025 + 0.0003 * ((i % 4) as f64)) + tc_shift * 0.001)
            .collect(),
    );

    let mp_spec = MultiPeriodConvexAllocationSpec {
        expected_returns,
        covariances,
        initial_weights: nco_rep.weights.clone(),
        risk_aversion,
        turnover_penalties,
        transaction_cost_matrix: None,
        smooth_tc_rates,
        smooth_tc_eps: 1e-3,
        lower_bounds: fx.lower_bounds.iter().copied().map(T::from_f64).collect(),
        upper_bounds: fx.upper_bounds.iter().copied().map(T::from_f64).collect(),
        factor_exposure_matrix: fx
            .factor_b
            .iter()
            .map(|r| r.iter().copied().map(T::from_f64).collect())
            .collect(),
    };
    let mp_rep =
        solve_multi_period_convex_allocation(&mp_spec).expect("Suite 179 multi-period KKT");

    mp_rep.total_net_utility * 10.0 + nco_rep.portfolio_variance * 5.0
}

fn run_suite_179_typed<const P: usize>(
    fx: &Suite179Fixture,
    theta0: [f64; P],
    warmup_iters: usize,
    samples: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "179_schur_nco_bridge_kkt_ift";
    let desc = "Vecchia knot NCO + multi-period convex allocation 1st/2nd risk: (2P+1) bumped IPM re-solves vs Dual2 active-face KKT IFT";
    let tol = 1e-4;
    let h_fd = 2e-4;

    let eval_fd = |th: [f64; P]| -> (f64, [f64; P], [f64; P]) {
        let f0 = eval_suite_179_objective::<f64, P>(fx, &th);
        let mut g = [0.0; P];
        let mut d2 = [0.0; P];
        for r in 0..P {
            let mut tp = th;
            let mut tm = th;
            tp[r] += h_fd;
            tm[r] -= h_fd;
            let fp = eval_suite_179_objective::<f64, P>(fx, &tp);
            let fm = eval_suite_179_objective::<f64, P>(fx, &tm);
            g[r] = (fp - fm) / (2.0 * h_fd);
            d2[r] = (fp - 2.0 * f0 + fm) / (h_fd * h_fd);
        }
        (f0, g, d2)
    };

    let eval_ad = |th: [f64; P]| -> (f64, [f64; P], [f64; P]) {
        let th_ad: [Dual2<P>; P] = std::array::from_fn(|r| Dual2::variable(th[r], r));
        let out = eval_suite_179_objective::<Dual2<P>, P>(fx, &th_ad);
        let diag_hess = std::array::from_fn(|r| out.d2[r][r]);
        (out.val, out.d1, diag_hess)
    };

    let pack_scalar = |v: f64, g: &[f64; P], d2: &[f64; P]| -> f64 {
        let mut acc = v;
        for r in 0..P {
            let w = 1.0 + 0.13 * (r as f64);
            acc += w * g[r] + (0.25 * w) * d2[r];
        }
        acc
    };

    let last_fd = RefCell::new((0.0, [0.0; P], [0.0; P]));
    let last_ad = RefCell::new((0.0, [0.0; P], [0.0; P]));

    let mut row = run_comparison_ordered(
        id,
        desc,
        BenchConfig {
            warmup_iters,
            samples,
            iters_per_sample: 1,
        },
        tol,
        reversed,
        || {
            let (v, g, d2) = eval_fd(black_box(theta0));
            let s = pack_scalar(v, &g, &d2);
            *last_fd.borrow_mut() = (v, g, d2);
            s
        },
        || {
            let (v, g, d2) = eval_ad(black_box(theta0));
            let s = pack_scalar(v, &g, &d2);
            *last_ad.borrow_mut() = (v, g, d2);
            s
        },
    );

    let (f_fd, g_fd, h2_fd) = last_fd.into_inner();
    let (f_ad, g_ad, h2_ad) = last_ad.into_inner();
    let mut max_comp_diff = (f_fd - f_ad).abs();
    for r in 0..P {
        max_comp_diff = max_comp_diff
            .max((g_fd[r] - g_ad[r]).abs())
            .max((h2_fd[r] - h2_ad[r]).abs());
    }
    assert!(
        max_comp_diff <= tol,
        "Suite 179 component parity failed: max_comp_diff={max_comp_diff:.3e}"
    );
    row.max_abs_diff = row.max_abs_diff.max(max_comp_diff);
    row.parity_diff = row.max_abs_diff;
    row.parity_ok = row.parity_diff.is_finite() && row.parity_diff <= tol;
    row
}

pub fn benchmark_schur_nco_bridge_kkt_ift(scale: usize) -> ComparisonRow {
    benchmark_schur_nco_bridge_kkt_ift_ordered(scale, false)
}

pub fn benchmark_schur_nco_bridge_kkt_ift_ordered(scale: usize, reversed: bool) -> ComparisonRow {
    let id = "179_schur_nco_bridge_kkt_ift";
    let desc = "Vecchia knot NCO + multi-period convex allocation 1st/2nd risk: (2P+1) bumped IPM re-solves vs Dual2 active-face KKT IFT";
    let tol = 1e-4;
    let (warmup_iters, samples) = configured_counts(2, 7);
    if samples == 0 {
        return run_comparison_ordered(
            id,
            desc,
            BenchConfig {
                warmup_iters,
                samples,
                iters_per_sample: 1,
            },
            tol,
            reversed,
            || 0.0,
            || 0.0,
        );
    }

    if scale >= 5 {
        let fx = build_suite_179_fixture(16, 4, 4);
        let theta0 = [0.05, -0.03, 0.08, -0.04, 0.06, -0.02, 0.04, 0.03];
        run_suite_179_typed::<8>(&fx, theta0, warmup_iters, samples, reversed)
    } else {
        let fx = build_suite_179_fixture(6, 3, 2);
        let theta0 = [0.05, -0.03, 0.08];
        run_suite_179_typed::<3>(&fx, theta0, warmup_iters, samples, reversed)
    }
}

// ============================================================================
// Suite 180: Multi-Asset Volterra Propagator IFT + Spectral GLFT Market Making
// ============================================================================

struct Suite180Fixture {
    d: usize,
    num_steps: usize,
    max_inventory_q: usize,
    glft_horizon: f64,
    rk4_steps: usize,
    initial_inventory: Vec<f64>,
    cross_impact_spd: Vec<Vec<f64>>,
    temporary_impact: Vec<Vec<f64>>,
    covariance: Vec<Vec<f64>>,
    base_alpha: Vec<f64>,
}

fn build_suite_180_fixture(wide: bool) -> Suite180Fixture {
    if wide {
        Suite180Fixture {
            d: 2,
            num_steps: 18,
            max_inventory_q: 10,
            glft_horizon: 8.0,
            rk4_steps: 960,
            initial_inventory: vec![12.0, -7.5],
            cross_impact_spd: vec![vec![0.075, 0.022], vec![0.022, 0.062]],
            temporary_impact: vec![vec![0.0045, 0.0006], vec![0.0006, 0.0035]],
            covariance: vec![vec![0.042, 0.012], vec![0.012, 0.034]],
            base_alpha: vec![0.05, -0.035],
        }
    } else {
        Suite180Fixture {
            d: 2,
            num_steps: 4,
            max_inventory_q: 5,
            glft_horizon: 2.0,
            rk4_steps: 140,
            initial_inventory: vec![10.0, -5.0],
            cross_impact_spd: vec![vec![0.075, 0.022], vec![0.022, 0.060]],
            temporary_impact: vec![vec![0.0045, 0.0005], vec![0.0005, 0.0032]],
            covariance: vec![vec![0.040, 0.011], vec![0.011, 0.032]],
            base_alpha: vec![0.045, -0.030],
        }
    }
}

fn build_propagator_spec_180<T: Real, const P: usize>(
    fx: &Suite180Fixture,
    theta: &[T; P],
) -> MultiAssetPropagatorSpec<T> {
    let d = fx.d;
    let impact_scale = T::one() + theta[0] * 0.20;
    let gamma = T::from_f64(0.52) + theta[0] * 0.08;
    let shift_delta = T::from_f64(0.06);
    let phi = T::from_f64(0.45) + theta[1] * 0.15;
    let alpha_scale = T::one() + theta[2] * 0.30;

    let cross_impact_spd = (0..d)
        .map(|r| {
            (0..d)
                .map(|c| impact_scale * fx.cross_impact_spd[r][c])
                .collect()
        })
        .collect();
    let temporary_impact = (0..d)
        .map(|r| {
            (0..d)
                .map(|c| T::from_f64(fx.temporary_impact[r][c]))
                .collect()
        })
        .collect();
    let covariance = (0..d)
        .map(|r| (0..d).map(|c| T::from_f64(fx.covariance[r][c])).collect())
        .collect();

    MultiAssetPropagatorSpec {
        initial_inventory: fx
            .initial_inventory
            .iter()
            .copied()
            .map(T::from_f64)
            .collect(),
        horizon: T::one(),
        num_steps: fx.num_steps,
        kernel: PropagatorKernelSpec::RegularizedPowerLaw {
            cross_impact_spd,
            gamma,
            shift_delta,
        },
        temporary_impact,
        risk_aversion_phi: phi,
        covariance,
        terminal_target: TerminalExecutionTarget::ExactFullLiquidation,
        alpha_signal: Some(OrnsteinUhlenbeckAlphaSpec {
            initial_alpha: fx.base_alpha.iter().map(|&a| alpha_scale * a).collect(),
            mean_reversion_rate: T::from_f64(1.4),
            alpha_volatility: vec![T::from_f64(0.08); d],
        }),
    }
}

fn build_glft_spec_180<T: Real, const P: usize>(
    fx: &Suite180Fixture,
    theta: &[T; P],
) -> GlftSpectralSpec<T> {
    let gamma_shift = if P > 3 { theta[3] } else { theta[0] };
    let sigma_shift = if P > 4 { theta[4] } else { theta[1] };
    let arrival_shift = if P > 5 { theta[5] } else { theta[2] };
    GlftSpectralSpec {
        max_inventory_q: fx.max_inventory_q,
        risk_aversion_gamma: T::from_f64(0.08) + gamma_shift * 0.02,
        volatility_sigma: T::from_f64(0.48) + sigma_shift * 0.08,
        arrival_baseline_a: T::from_f64(1.60) + arrival_shift * 0.25,
        fill_decay_k: T::from_f64(1.45),
        horizon: T::from_f64(fx.glft_horizon),
    }
}

/// Explicit 4th-order Runge-Kutta integration of the backward Cole-Hopf linear ODE
/// `dv/dtau = -H_GLFT v`, `v(0) = 1_M` on `[0, T]`.
fn solve_glft_cole_hopf_rk4(spec: &GlftSpectralSpec<f64>, steps: usize) -> (f64, f64, f64) {
    let q_max = spec.max_inventory_q;
    let m = 2 * q_max + 1;
    let gamma = spec.risk_aversion_gamma;
    let sigma = spec.volatility_sigma;
    let k = spec.fill_decay_k;
    let alpha = 0.5 * k * gamma * sigma * sigma;
    let log_one_plus_gk = (gamma / k).ln_1p();
    let base_spread = log_one_plus_gk / gamma;
    let beta = spec.arrival_baseline_a * (-(1.0 + k / gamma) * log_one_plus_gk).exp();

    let diag: Vec<f64> = (-(q_max as i32)..=(q_max as i32))
        .map(|q| alpha * (q as f64) * (q as f64))
        .collect();
    let dt = spec.horizon / (steps as f64);

    let apply_neg_h = |v: &[f64], out: &mut [f64]| {
        for r in 0..m {
            let mut acc = -diag[r] * v[r];
            if r > 0 {
                acc += beta * v[r - 1];
            }
            if r + 1 < m {
                acc += beta * v[r + 1];
            }
            out[r] = acc;
        }
    };

    let mut v = vec![1.0_f64; m];
    let mut k1 = vec![0.0_f64; m];
    let mut k2 = vec![0.0_f64; m];
    let mut k3 = vec![0.0_f64; m];
    let mut k4 = vec![0.0_f64; m];
    let mut tmp = vec![0.0_f64; m];

    for _ in 0..steps {
        apply_neg_h(&v, &mut k1);
        for r in 0..m {
            tmp[r] = v[r] + 0.5 * dt * k1[r];
        }
        apply_neg_h(&tmp, &mut k2);
        for r in 0..m {
            tmp[r] = v[r] + 0.5 * dt * k2[r];
        }
        apply_neg_h(&tmp, &mut k3);
        for r in 0..m {
            tmp[r] = v[r] + dt * k3[r];
        }
        apply_neg_h(&tmp, &mut k4);
        for r in 0..m {
            v[r] += (dt / 6.0) * (k1[r] + 2.0 * k2[r] + 2.0 * k3[r] + k4[r]);
        }
    }

    let inv_k = 1.0 / k;
    let offsets: Vec<f64> = v.iter().map(|&vq| inv_k * vq.ln()).collect();
    let theta_zero = (gamma * inv_k) * v[q_max].ln();
    let ask_q1 = base_spread + offsets[q_max + 1] - offsets[q_max];
    let bid_q0 = base_spread + offsets[q_max] - offsets[q_max + 1];
    (theta_zero, ask_q1, bid_q0)
}

fn run_suite_180_typed<const P: usize>(
    fx: &Suite180Fixture,
    theta0: [f64; P],
    warmup_iters: usize,
    samples: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "180_volterra_propagator_spectral_glft";
    let desc = "Multi-asset Volterra cross-impact propagator + GLFT market making full gradient/Hessian: bumped LU/RK4 vs Dual2 IFT + spectral Daletskii-Krein";
    let tol = 1e-4;
    let h_fd = 2e-4;

    let eval_scalar_baseline = |th: &[f64; P]| -> f64 {
        let prop_spec = build_propagator_spec_180::<f64, P>(fx, th);
        let prop_rep = solve_multi_asset_propagator_execution(&prop_spec)
            .expect("Suite 180 scalar propagator");
        let glft_spec = build_glft_spec_180::<f64, P>(fx, th);
        let (theta_z, ask_q1, bid_q0) = solve_glft_cole_hopf_rk4(&glft_spec, fx.rk4_steps);
        prop_rep.total_objective_cost + theta_z + 2.0 * ask_q1 + 1.5 * bid_q0
    };

    // Full value + gradient + symmetric P x P Hessian via minimal O(h^2) central differences.
    let eval_fd = |th: [f64; P]| -> (f64, [f64; P], [[f64; P]; P]) {
        let f0 = eval_scalar_baseline(&th);
        let mut fp_arr = [0.0; P];
        let mut fm_arr = [0.0; P];
        let mut g = [0.0; P];
        let mut hess = [[0.0; P]; P];
        for r in 0..P {
            let mut tp = th;
            let mut tm = th;
            tp[r] += h_fd;
            tm[r] -= h_fd;
            let fp = eval_scalar_baseline(&tp);
            let fm = eval_scalar_baseline(&tm);
            fp_arr[r] = fp;
            fm_arr[r] = fm;
            g[r] = (fp - fm) / (2.0 * h_fd);
            hess[r][r] = (fp - 2.0 * f0 + fm) / (h_fd * h_fd);
        }
        for r in 0..P {
            for s in (r + 1)..P {
                let mut tpp = th;
                let mut tmm = th;
                tpp[r] += h_fd;
                tpp[s] += h_fd;
                tmm[r] -= h_fd;
                tmm[s] -= h_fd;
                let fpp = eval_scalar_baseline(&tpp);
                let fmm = eval_scalar_baseline(&tmm);
                let cross = (fpp + fmm + 2.0 * f0 - fp_arr[r] - fm_arr[r] - fp_arr[s] - fm_arr[s])
                    / (2.0 * h_fd * h_fd);
                hess[r][s] = cross;
                hess[s][r] = cross;
            }
        }
        (f0, g, hess)
    };

    let eval_ad = |th: [f64; P]| -> (f64, [f64; P], [[f64; P]; P]) {
        let th_ad: [Dual2<P>; P] = std::array::from_fn(|r| Dual2::variable(th[r], r));
        let prop_spec = build_propagator_spec_180::<Dual2<P>, P>(fx, &th_ad);
        let prop_rep =
            solve_multi_asset_propagator_execution(&prop_spec).expect("Suite 180 Dual2 propagator");
        let glft_spec = build_glft_spec_180::<Dual2<P>, P>(fx, &th_ad);
        let glft_rep =
            solve_glft_spectral_market_making(&glft_spec).expect("Suite 180 Dual2 spectral GLFT");

        let q_max = fx.max_inventory_q;
        let theta_z = glft_rep.reservation_values[q_max];
        let ask_q1 = glft_rep.ask_half_spread_at(1).expect("ask at q=1");
        let bid_q0 = glft_rep.bid_half_spread_at(0).expect("bid at q=0");
        let out = prop_rep.total_objective_cost + theta_z + ask_q1 * 2.0 + bid_q0 * 1.5;
        (out.val, out.d1, out.d2)
    };

    let pack_scalar = |v: f64, g: &[f64; P], hess: &[[f64; P]; P]| -> f64 {
        let mut acc = v;
        for r in 0..P {
            let wr = 1.0 + 0.11 * (r as f64);
            acc += wr * g[r];
            for (s, &h_rs) in hess[r].iter().enumerate().take(P).skip(r) {
                let ws = 0.15 * (1.0 + 0.07 * ((r + s) as f64));
                acc += ws * h_rs;
            }
        }
        acc
    };

    let last_fd = RefCell::new((0.0, [0.0; P], [[0.0; P]; P]));
    let last_ad = RefCell::new((0.0, [0.0; P], [[0.0; P]; P]));

    let mut row = run_comparison_ordered(
        id,
        desc,
        BenchConfig {
            warmup_iters,
            samples,
            iters_per_sample: 1,
        },
        tol,
        reversed,
        || {
            let (v, g, h2) = eval_fd(black_box(theta0));
            let s = pack_scalar(v, &g, &h2);
            *last_fd.borrow_mut() = (v, g, h2);
            s
        },
        || {
            let (v, g, h2) = eval_ad(black_box(theta0));
            let s = pack_scalar(v, &g, &h2);
            *last_ad.borrow_mut() = (v, g, h2);
            s
        },
    );

    let (f_fd, g_fd, h2_fd) = last_fd.into_inner();
    let (f_ad, g_ad, h2_ad) = last_ad.into_inner();
    let mut max_comp_diff = (f_fd - f_ad).abs();
    for r in 0..P {
        max_comp_diff = max_comp_diff.max((g_fd[r] - g_ad[r]).abs());
        for s in 0..P {
            max_comp_diff = max_comp_diff.max((h2_fd[r][s] - h2_ad[r][s]).abs());
        }
    }
    assert!(
        max_comp_diff <= tol,
        "Suite 180 component parity failed: max_comp_diff={max_comp_diff:.3e}"
    );
    row.max_abs_diff = row.max_abs_diff.max(max_comp_diff);
    row.parity_diff = row.max_abs_diff;
    row.parity_ok = row.parity_diff.is_finite() && row.parity_diff <= tol;
    row
}

pub fn benchmark_volterra_propagator_spectral_glft(scale: usize) -> ComparisonRow {
    benchmark_volterra_propagator_spectral_glft_ordered(scale, false)
}

pub fn benchmark_volterra_propagator_spectral_glft_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "180_volterra_propagator_spectral_glft";
    let desc = "Multi-asset Volterra cross-impact propagator + GLFT market making full gradient/Hessian: bumped LU/RK4 vs Dual2 IFT + spectral Daletskii-Krein";
    let tol = 1e-4;
    let (warmup_iters, samples) = configured_counts(2, 7);
    if samples == 0 {
        return run_comparison_ordered(
            id,
            desc,
            BenchConfig {
                warmup_iters,
                samples,
                iters_per_sample: 1,
            },
            tol,
            reversed,
            || 0.0,
            || 0.0,
        );
    }

    if scale >= 5 {
        let fx = build_suite_180_fixture(true);
        let theta0 = [0.06, -0.04, 0.05, 0.03, -0.02, 0.04];
        run_suite_180_typed::<6>(&fx, theta0, warmup_iters, samples, reversed)
    } else {
        let fx = build_suite_180_fixture(false);
        let theta0 = [0.06, -0.04, 0.05];
        run_suite_180_typed::<3>(&fx, theta0, warmup_iters, samples, reversed)
    }
}

// ============================================================================
// Suite 181: Discontinuous LRM Control-Variate + Tri-Objective Gamma DML
// ============================================================================

struct Suite181Fixture {
    states: Vec<Vec<f64>>,
    payoffs: Vec<f64>,
    raw_scores_1: Vec<Vec<f64>>,
    raw_scores_2: Vec<Vec<Vec<f64>>>,
    net_template: SecondOrderTwinNet,
    theta0: Vec<f64>,
    poly_cfg: GammaDiffPolynomialConfig,
    query_spot: Vec<f64>,
    w0: f64,
    w1: f64,
    w2: f64,
    ridge: f64,
}

fn build_suite_181_fixture(wide: bool) -> Suite181Fixture {
    let (n_samples, hidden_dims, poly_deg) = if wide {
        (48usize, vec![8, 6], 4usize)
    } else {
        (16usize, vec![4], 2usize)
    };
    let rate = 0.03;
    let div_yields = vec![0.01, 0.015];
    let vols = vec![0.22, 0.26];
    let correlation = vec![vec![1.0, 0.45], vec![0.45, 1.0]];
    let maturity = 0.50;

    let spec = MultiAssetTerminalSpec {
        law: TerminalDiffusionLaw::BlackScholes,
        spot_lower: vec![88.0, 88.0],
        spot_upper: vec![112.0, 112.0],
        rate,
        div_yields: div_yields.clone(),
        vols: vols.clone(),
        correlation: correlation.clone(),
        maturity,
        payoff: DiscontinuousPayoffKind::BasketDigitalCall {
            weights: vec![0.55, 0.45],
            strike: 100.0,
        },
        n_samples,
        antithetic_subpaths: false,
        seed: 2_026_181,
    };
    let ds = generate_terminal_lrm_dataset(&spec).expect("Suite 181 LRM dataset");
    assert!(
        ds.delta_variance_reduction_ratios()
            .iter()
            .all(|&r| r > 1.0)
    );

    let rng = PhiloxRng::new(spec.seed);
    let l10 = correlation[1][0];
    let l11 = (1.0 - l10 * l10).sqrt();
    let sqrt_t = maturity.sqrt();
    let mut raw_scores_1 = Vec::with_capacity(n_samples);
    let mut raw_scores_2 = Vec::with_capacity(n_samples);

    for (i, x0) in ds.states.iter().enumerate() {
        let z4 = rng.normal4(i as u64, 16);
        let cz = [z4[0], l10 * z4[0] + l11 * z4[1]];
        let x_term: Vec<f64> = (0..2)
            .map(|j| {
                let drift = (rate - div_yields[j] - 0.5 * vols[j] * vols[j]) * maturity;
                x0[j] * (drift + vols[j] * sqrt_t * cz[j]).exp()
            })
            .collect();
        let (s1, s2) = black_scholes_terminal_scores(
            x0,
            &x_term,
            rate,
            &div_yields,
            &vols,
            &correlation,
            maturity,
        )
        .expect("Suite 181 BS terminal scores");
        raw_scores_1.push(s1);
        raw_scores_2.push(s2);
    }

    let mut net_template = SecondOrderTwinNet::new(2, hidden_dims, SmoothActivation::Silu, 91_817)
        .expect("Suite 181 SecondOrderTwinNet");
    net_template.x_mean = vec![100.0, 100.0];
    net_template.x_std = vec![7.0, 7.0];
    net_template.y_mean = ds.mean_payoff();
    net_template.y_std = 0.45;
    let theta0 = net_template.flatten_parameters();

    Suite181Fixture {
        states: ds.states,
        payoffs: ds.payoffs,
        raw_scores_1,
        raw_scores_2,
        net_template,
        theta0,
        poly_cfg: GammaDiffPolynomialConfig {
            degree: poly_deg,
            basis: PolynomialBasisKind::Chebyshev,
            w_value: 1.0,
            w_delta: 0.5,
            w_gamma: 0.15,
            ridge: 1e-6,
            scale_weights_by_domain: true,
        },
        query_spot: vec![101.0, 99.5],
        w0: 1.0,
        w1: 2.0,
        w2: 4.0,
        ridge: 1e-4,
    }
}

/// Naive `O(M * r^3)` explicit leave-one-out spatial control-variate refit solving the `(M - 1)`
/// normal equations from scratch for every sample `i = 0..M`.
fn explicit_bruteforce_spatial_loo_1d(
    states: &[Vec<f64>],
    payoffs: &[f64],
    score_col: &[f64],
) -> Vec<f64> {
    let m = states.len();
    let d = states[0].len();
    let mut means = vec![0.0; d];
    let mut stds = vec![1.0; d];
    for j in 0..d {
        let mu = states.iter().map(|x| x[j]).sum::<f64>() / (m as f64);
        let var = states
            .iter()
            .map(|x| {
                let u = x[j] - mu;
                u * u
            })
            .sum::<f64>()
            / (m as f64);
        means[j] = mu;
        stds[j] = var.sqrt().max(1e-9);
    }

    let shifts = [-1.0_f64, 0.0, 1.0];
    let r = 1 + d * (shifts.len() + 1);
    let mut psi = vec![vec![0.0; r]; m];
    for i in 0..m {
        psi[i][0] = 1.0;
        let mut idx = 1;
        for col in 0..d {
            let u = (states[i][col] - means[col]) / stds[col];
            psi[i][idx] = (0.75 * u).tanh();
            idx += 1;
            for sh in shifts {
                psi[i][idx] = (1.8 * (u - sh)).tanh();
                idx += 1;
            }
        }
    }

    let mean_s2 = score_col.iter().map(|s| s * s).sum::<f64>() / (m as f64);
    let reg = 1e-4 * mean_s2 * (r as f64);

    let mut out = Vec::with_capacity(m);
    for omit in 0..m {
        let mut a = vec![vec![0.0; r]; r];
        let mut b = vec![0.0; r];
        for k in 0..m {
            if k == omit {
                continue;
            }
            let w = score_col[k] * score_col[k];
            let wg = w * payoffs[k];
            for p in 0..r {
                b[p] += wg * psi[k][p];
                let wp = w * psi[k][p];
                for q in p..r {
                    a[p][q] += wp * psi[k][q];
                }
            }
        }
        for p in 0..r {
            a[p][p] += reg;
            for q in 0..p {
                a[p][q] = a[q][p];
            }
        }

        let mut l = vec![vec![0.0; r]; r];
        for p in 0..r {
            for q in 0..=p {
                let mut sum = a[p][q];
                for t in 0..q {
                    sum -= l[p][t] * l[q][t];
                }
                if p == q {
                    l[p][p] = sum.max(1e-30).sqrt();
                } else {
                    l[p][q] = sum / l[q][q];
                }
            }
        }
        let mut y = vec![0.0; r];
        for p in 0..r {
            let mut s = b[p];
            for q in 0..p {
                s -= l[p][q] * y[q];
            }
            y[p] = s / l[p][p];
        }
        let mut c_minus = vec![0.0; r];
        for p in (0..r).rev() {
            let mut s = y[p];
            for q in (p + 1)..r {
                s -= l[q][p] * c_minus[q];
            }
            c_minus[p] = s / l[p][p];
        }

        let beta_minus: f64 = psi[omit].iter().zip(&c_minus).map(|(phi, c)| phi * c).sum();
        out.push((payoffs[omit] - beta_minus) * score_col[omit]);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn eval_twin_net_loss_only(
    net: &SecondOrderTwinNet,
    states: &[Vec<f64>],
    payoffs: &[f64],
    delta_labels: &[Vec<f64>],
    gamma_labels: &[Vec<Vec<f64>>],
    w0: f64,
    w1: f64,
    w2: f64,
    ridge: f64,
    theta: &[f64],
) -> f64 {
    let m = states.len();
    let d = net.input_dim;
    let mut data_loss = 0.0;
    for i in 0..m {
        let (v_hat, d_hat, g_hat) = net
            .predict_value_delta_gamma(&states[i])
            .expect("Suite 181 forward TwinNet");
        let ev = v_hat - payoffs[i];
        data_loss += w0 * ev * ev;
        for p in 0..d {
            let ed = d_hat[p] - delta_labels[i][p];
            data_loss += w1 * ed * ed;
            for q in 0..d {
                let eg = g_hat[p][q] - gamma_labels[i][p][q];
                data_loss += w2 * eg * eg;
            }
        }
    }
    let reg_sq: f64 = theta.iter().map(|t| t * t).sum();
    data_loss / (m as f64) + ridge * reg_sq
}

fn eval_suite_181_baseline(fx: &Suite181Fixture, theta_in: &[f64]) -> (f64, Vec<f64>, f64) {
    let m = fx.states.len();
    let d = 2;

    let mut d_cols = Vec::with_capacity(d);
    for j in 0..d {
        let s_col: Vec<f64> = fx.raw_scores_1.iter().map(|r| r[j]).collect();
        d_cols.push(explicit_bruteforce_spatial_loo_1d(
            &fx.states,
            &fx.payoffs,
            &s_col,
        ));
    }
    let mut delta_labels = vec![vec![0.0; d]; m];
    for i in 0..m {
        for j in 0..d {
            delta_labels[i][j] = d_cols[j][i];
        }
    }

    let mut gamma_labels = vec![vec![vec![0.0; d]; d]; m];
    for j in 0..d {
        for l in j..d {
            let q_col: Vec<f64> = fx
                .raw_scores_2
                .iter()
                .map(|h| 0.5 * (h[j][l] + h[l][j]))
                .collect();
            let ctrl = explicit_bruteforce_spatial_loo_1d(&fx.states, &fx.payoffs, &q_col);
            for i in 0..m {
                gamma_labels[i][j][l] = ctrl[i];
                gamma_labels[i][l][j] = ctrl[i];
            }
        }
    }

    let mut net = fx.net_template.clone();
    net.set_parameters_from_slice(theta_in)
        .expect("Suite 181 baseline set_parameters");
    let loss0 = eval_twin_net_loss_only(
        &net,
        &fx.states,
        &fx.payoffs,
        &delta_labels,
        &gamma_labels,
        fx.w0,
        fx.w1,
        fx.w2,
        fx.ridge,
        theta_in,
    );

    let eps = 1e-6;
    let n_params = theta_in.len();
    let mut theta_work = theta_in.to_vec();
    let mut grad_fd = vec![0.0; n_params];
    for k in 0..n_params {
        let orig = theta_work[k];
        theta_work[k] = orig + eps;
        net.set_parameters_from_slice(&theta_work)
            .expect("Suite 181 +eps params");
        let lp = eval_twin_net_loss_only(
            &net,
            &fx.states,
            &fx.payoffs,
            &delta_labels,
            &gamma_labels,
            fx.w0,
            fx.w1,
            fx.w2,
            fx.ridge,
            &theta_work,
        );

        theta_work[k] = orig - eps;
        net.set_parameters_from_slice(&theta_work)
            .expect("Suite 181 -eps params");
        let lm = eval_twin_net_loss_only(
            &net,
            &fx.states,
            &fx.payoffs,
            &delta_labels,
            &gamma_labels,
            fx.w0,
            fx.w1,
            fx.w2,
            fx.ridge,
            &theta_work,
        );
        theta_work[k] = orig;
        grad_fd[k] = (lp - lm) / (2.0 * eps);
    }

    let poly = GammaDiffPolynomialRegressor::fit(
        &fx.states,
        &fx.payoffs,
        &delta_labels,
        &gamma_labels,
        &fx.poly_cfg,
    )
    .expect("Suite 181 baseline poly fit");
    let (pv, pd, pg) = poly
        .predict_value_delta_gamma(&fx.query_spot)
        .expect("Suite 181 baseline poly predict");
    let poly_summary = pv + pd[0] + pd[1] + pg[0][0] + pg[0][1] + pg[1][1];

    (loss0, grad_fd, poly_summary)
}

fn eval_suite_181_sota(fx: &Suite181Fixture, theta_in: &[f64]) -> (f64, Vec<f64>, f64) {
    let delta_labels =
        apply_loo_control_variate_1st_order(&fx.states, &fx.payoffs, &fx.raw_scores_1, true)
            .expect("Suite 181 SOTA 1st-order LOO CV");
    let gamma_labels =
        apply_loo_control_variate_2nd_order(&fx.states, &fx.payoffs, &fx.raw_scores_2, true)
            .expect("Suite 181 SOTA 2nd-order LOO CV");

    let mut net = fx.net_template.clone();
    net.set_parameters_from_slice(theta_in)
        .expect("Suite 181 SOTA set_parameters");
    let (loss, grad) = net
        .compute_loss_and_gradients(
            &fx.states,
            &fx.payoffs,
            &delta_labels,
            &gamma_labels,
            fx.w0,
            fx.w1,
            fx.w2,
            fx.ridge,
        )
        .expect("Suite 181 analytical TwinNet loss & gradients");

    let poly = GammaDiffPolynomialRegressor::fit(
        &fx.states,
        &fx.payoffs,
        &delta_labels,
        &gamma_labels,
        &fx.poly_cfg,
    )
    .expect("Suite 181 SOTA poly fit");
    let (pv, pd, pg) = poly
        .predict_value_delta_gamma(&fx.query_spot)
        .expect("Suite 181 SOTA poly predict");
    let poly_summary = pv + pd[0] + pd[1] + pg[0][0] + pg[0][1] + pg[1][1];

    (loss, grad, poly_summary)
}

pub fn benchmark_discontinuous_lrm_gamma_dml(scale: usize) -> ComparisonRow {
    benchmark_discontinuous_lrm_gamma_dml_ordered(scale, false)
}

pub fn benchmark_discontinuous_lrm_gamma_dml_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "181_discontinuous_lrm_gamma_dml";
    let desc = "Discontinuous basket digital LRM + tri-objective TwinNet/Chebyshev Gamma DML: O(M*r^3) LOO + bumped FD vs Sherman-Morrison LOO + 3-pass analytical AD";
    let tol = 1e-5;
    let (warmup_iters, samples) = configured_counts(2, 7);
    if samples == 0 {
        return run_comparison_ordered(
            id,
            desc,
            BenchConfig {
                warmup_iters,
                samples,
                iters_per_sample: 1,
            },
            tol,
            reversed,
            || 0.0,
            || 0.0,
        );
    }

    let fx = build_suite_181_fixture(scale >= 5);
    let pack = |loss: f64, grad: &[f64], poly: f64| -> f64 {
        let grad_proj: f64 = grad
            .iter()
            .enumerate()
            .map(|(k, &g)| (1.0 + 0.03 * ((k % 11) as f64)) * g)
            .sum();
        loss + 0.1 * grad_proj + poly
    };

    let last_b = RefCell::new((0.0, Vec::new(), 0.0));
    let last_s = RefCell::new((0.0, Vec::new(), 0.0));

    let mut row = run_comparison_ordered(
        id,
        desc,
        BenchConfig {
            warmup_iters,
            samples,
            iters_per_sample: 1,
        },
        tol,
        reversed,
        || {
            let (l, g, p) = eval_suite_181_baseline(&fx, black_box(&fx.theta0));
            let s = pack(l, &g, p);
            *last_b.borrow_mut() = (l, g, p);
            s
        },
        || {
            let (l, g, p) = eval_suite_181_sota(&fx, black_box(&fx.theta0));
            let s = pack(l, &g, p);
            *last_s.borrow_mut() = (l, g, p);
            s
        },
    );

    let (loss_b, grad_b, poly_b) = last_b.into_inner();
    let (loss_s, grad_s, poly_s) = last_s.into_inner();
    let mut max_comp_diff = (loss_b - loss_s).abs().max((poly_b - poly_s).abs());
    for (gb, gs) in grad_b.iter().zip(&grad_s) {
        max_comp_diff = max_comp_diff.max((gb - gs).abs());
    }
    assert!(
        max_comp_diff <= tol,
        "Suite 181 component parity failed: max_comp_diff={max_comp_diff:.3e}"
    );
    row.max_abs_diff = row.max_abs_diff.max(max_comp_diff);
    row.parity_diff = row.max_abs_diff;
    row.parity_ok = row.parity_diff.is_finite() && row.parity_diff <= tol;
    row
}

// ============================================================================
// Suite 182: Primal-Dual Path-Signature Stopping + Envelope/Danskin Dual<4> AD
// ============================================================================

struct Suite182Fixture {
    n_steps: usize,
    n_train_paths: usize,
    n_eval_paths: usize,
    truncation_level: usize,
    augmented_paths: Vec<Vec<Vec<f64>>>,
    spot: f64,
    vol: f64,
    rate: f64,
    strike: f64,
}

fn build_suite_182_fixture(wide: bool) -> Suite182Fixture {
    let (n_steps, n_train_paths, n_eval_paths, truncation_level) = if wide {
        (8usize, 64usize, 96usize, 3usize)
    } else {
        (3usize, 16usize, 16usize, 2usize)
    };
    let spot = 100.0;
    let vol = 0.22;
    let rate = 0.04;
    let strike = 100.0;
    let dividend = 0.01;
    let maturity = 1.0;

    let batch = simulate_gbm_batch(
        spot,
        vol,
        rate,
        dividend,
        n_steps,
        maturity,
        n_eval_paths,
        true,
        182_001,
    )
    .expect("Suite 182 GBM path batch");

    let mut augmented_paths = Vec::with_capacity(n_eval_paths);
    for p_states in &batch.states {
        let intrinsics: Vec<f64> = p_states
            .iter()
            .map(|st| (strike - st[0]).max(0.0) * 0.05)
            .collect();
        let aug = augment_trajectory(
            &batch.times,
            p_states,
            &intrinsics,
            StateAugmentationMode::PayoffExtended,
        )
        .expect("Suite 182 augmented path");
        augmented_paths.push(aug);
    }

    Suite182Fixture {
        n_steps,
        n_train_paths,
        n_eval_paths,
        truncation_level,
        augmented_paths,
        spot,
        vol,
        rate,
        strike,
    }
}

/// Naive `O(L^2 * D)` per-path prefix re-integration recomputing the truncated signature from
/// `t_0` to `t_k` via `tensor_exp_truncated` and `tensor_product_truncated` at every exercise date.
fn eval_naive_prefix_signatures(paths: &[Vec<Vec<f64>>], level: usize) -> f64 {
    let channels = paths[0][0].len();
    let dim = signature_dimension(channels, level).expect("signature dimension");
    let mut x_inc = vec![0.0; dim];
    let mut checksum = 0.0;

    for aug in paths {
        let l_steps = aug.len() - 1;
        for ex_step in 1..=l_steps {
            let mut sig = identity_signature(channels, level).expect("identity signature");
            for u in 0..ex_step {
                x_inc.fill(0.0);
                for c in 0..channels {
                    x_inc[1 + c] = aug[u + 1][c] - aug[u][c];
                }
                let step_exp =
                    tensor_exp_truncated(&x_inc, channels, level).expect("tensor_exp_truncated");
                sig = tensor_product_truncated(&sig, &step_exp, channels, level)
                    .expect("tensor_product_truncated");
            }
            for (idx, &v) in sig.iter().enumerate() {
                checksum += v * (1.0 + 0.01 * (idx as f64));
            }
        }
    }
    checksum / (paths.len() as f64)
}

/// Incremental `O(L * D)` per-path Chen's identity update via `step_signature`.
fn eval_incremental_chen_signatures(paths: &[Vec<Vec<f64>>], level: usize) -> f64 {
    let channels = paths[0][0].len();
    let mut dx = vec![0.0; channels];
    let mut checksum = 0.0;

    for aug in paths {
        let l_steps = aug.len() - 1;
        let mut sig = identity_signature(channels, level).expect("identity signature");
        for u in 0..l_steps {
            for c in 0..channels {
                dx[c] = aug[u + 1][c] - aug[u][c];
            }
            step_signature(&mut sig, &dx, channels, level).expect("step_signature");
            for (idx, &v) in sig.iter().enumerate() {
                checksum += v * (1.0 + 0.01 * (idx as f64));
            }
        }
    }
    checksum / (paths.len() as f64)
}

fn make_bermudan_spec_182<T: Real>(
    fx: &Suite182Fixture,
    spot: T,
    vol: T,
    rate: T,
    strike: T,
    compute_dual: bool,
) -> SignatureBermudanSpec<T> {
    SignatureBermudanSpec {
        spot,
        strike,
        rate,
        dividend: T::from_f64(0.01),
        vol,
        maturity: T::one(),
        is_call: false,
        n_steps: fx.n_steps,
        n_train_paths: fx.n_train_paths,
        n_eval_paths: fx.n_eval_paths,
        antithetic: true,
        seed: 77_182,
        basis_kind: SignatureBasisKind::TruncatedSignature,
        truncation_level: fx.truncation_level,
        augmentation: StateAugmentationMode::PayoffExtended,
        ridge_lambda: 1e-3,
        compute_dual,
        dual_lambda: 1e-4,
        dual_smooth_tau: 0.25,
        payoff_smoothing_width: 0.50,
    }
}

fn eval_suite_182_baseline(fx: &Suite182Fixture, params: [f64; 4]) -> [f64; 7] {
    let [spot, vol, rate, strike] = params;
    let sig_sum = eval_naive_prefix_signatures(&fx.augmented_paths, fx.truncation_level);

    let base_res =
        price_signature_bermudan_option(&make_bermudan_spec_182(fx, spot, vol, rate, strike, true))
            .expect("Suite 182 baseline primal-dual");
    let lower = base_res.primal_value;
    let upper = base_res.dual_exact_upper_bound.expect("dual upper bound");

    let hs = 1e-5;
    let hv = 1e-6;
    let hr = 1e-6;
    let hk = 1e-5;

    let sp = price_signature_bermudan_option(&make_bermudan_spec_182(
        fx,
        spot + hs,
        vol,
        rate,
        strike,
        false,
    ))
    .expect("spot +hs")
    .primal_value;
    let sm = price_signature_bermudan_option(&make_bermudan_spec_182(
        fx,
        spot - hs,
        vol,
        rate,
        strike,
        false,
    ))
    .expect("spot -hs")
    .primal_value;

    let vp = price_signature_bermudan_option(&make_bermudan_spec_182(
        fx,
        spot,
        vol + hv,
        rate,
        strike,
        false,
    ))
    .expect("vol +hv")
    .primal_value;
    let vm = price_signature_bermudan_option(&make_bermudan_spec_182(
        fx,
        spot,
        vol - hv,
        rate,
        strike,
        false,
    ))
    .expect("vol -hv")
    .primal_value;

    let rp = price_signature_bermudan_option(&make_bermudan_spec_182(
        fx,
        spot,
        vol,
        rate + hr,
        strike,
        false,
    ))
    .expect("rate +hr")
    .primal_value;
    let rm = price_signature_bermudan_option(&make_bermudan_spec_182(
        fx,
        spot,
        vol,
        rate - hr,
        strike,
        false,
    ))
    .expect("rate -hr")
    .primal_value;

    let kp = price_signature_bermudan_option(&make_bermudan_spec_182(
        fx,
        spot,
        vol,
        rate,
        strike + hk,
        false,
    ))
    .expect("strike +hk")
    .primal_value;
    let km = price_signature_bermudan_option(&make_bermudan_spec_182(
        fx,
        spot,
        vol,
        rate,
        strike - hk,
        false,
    ))
    .expect("strike -hk")
    .primal_value;

    [
        sig_sum,
        lower,
        upper,
        (sp - sm) / (2.0 * hs),
        0.01 * (vp - vm) / (2.0 * hv),
        0.01 * (rp - rm) / (2.0 * hr),
        (kp - km) / (2.0 * hk),
    ]
}

fn eval_suite_182_sota(fx: &Suite182Fixture, params: [f64; 4]) -> [f64; 7] {
    let [spot, vol, rate, strike] = params;
    let sig_sum = eval_incremental_chen_signatures(&fx.augmented_paths, fx.truncation_level);

    let dual_spec = make_bermudan_spec_182(
        fx,
        Dual::<4>::variable(spot, 0),
        Dual::<4>::variable(vol, 1),
        Dual::<4>::variable(rate, 2),
        Dual::<4>::variable(strike, 3),
        true,
    );
    let res = price_signature_bermudan_option(&dual_spec).expect("Suite 182 Dual<4> primal-dual");

    [
        sig_sum,
        res.primal_value.val,
        res.dual_exact_upper_bound.expect("dual upper bound"),
        res.primal_value.d[0],
        0.01 * res.primal_value.d[1],
        0.01 * res.primal_value.d[2],
        res.primal_value.d[3],
    ]
}

pub fn benchmark_signature_primal_dual_stopping(scale: usize) -> ComparisonRow {
    benchmark_signature_primal_dual_stopping_ordered(scale, false)
}

pub fn benchmark_signature_primal_dual_stopping_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "182_signature_primal_dual_stopping";
    let desc = "Path-signature Bermudan primal-dual stopping + Greeks: O(L^2*D) prefix sigs + bumped FD vs O(L*D) Chen step_signature + single-pass Dual<4> Envelope AD";
    let tol = 5e-3;
    let (warmup_iters, samples) = configured_counts(2, 7);
    if samples == 0 {
        return run_comparison_ordered(
            id,
            desc,
            BenchConfig {
                warmup_iters,
                samples,
                iters_per_sample: 1,
            },
            tol,
            reversed,
            || 0.0,
            || 0.0,
        );
    }

    let fx = build_suite_182_fixture(scale >= 5);
    let params0 = [fx.spot, fx.vol, fx.rate, fx.strike];
    let pack = |arr: &[f64; 7]| -> f64 {
        arr[0] * 0.05 + arr[1] + arr[2] + 1.2 * arr[3] + 1.5 * arr[4] + 1.7 * arr[5] + 1.3 * arr[6]
    };

    let last_b = RefCell::new([0.0; 7]);
    let last_s = RefCell::new([0.0; 7]);

    let mut row = run_comparison_ordered(
        id,
        desc,
        BenchConfig {
            warmup_iters,
            samples,
            iters_per_sample: 1,
        },
        tol,
        reversed,
        || {
            let out = eval_suite_182_baseline(&fx, black_box(params0));
            let s = pack(&out);
            *last_b.borrow_mut() = out;
            s
        },
        || {
            let out = eval_suite_182_sota(&fx, black_box(params0));
            let s = pack(&out);
            *last_s.borrow_mut() = out;
            s
        },
    );

    let comp_b = last_b.into_inner();
    let comp_s = last_s.into_inner();
    assert!(
        comp_s[2] + 1e-9 >= comp_s[1],
        "Suite 182 dual upper bound ({}) must dominate primal lower bound ({})",
        comp_s[2],
        comp_s[1]
    );
    let mut max_comp_diff = 0.0_f64;
    for (b, s) in comp_b.iter().zip(&comp_s) {
        max_comp_diff = max_comp_diff.max((b - s).abs());
    }
    assert!(
        max_comp_diff <= tol,
        "Suite 182 component parity failed: max_comp_diff={max_comp_diff:.3e}, base={comp_b:?}, sota={comp_s:?}"
    );
    row.max_abs_diff = row.max_abs_diff.max(max_comp_diff);
    row.parity_diff = row.max_abs_diff;
    row.parity_ok = row.parity_diff.is_finite() && row.parity_diff <= tol;
    row
}
