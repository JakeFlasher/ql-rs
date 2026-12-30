//! Integration test suite for Filtered Historical Simulation (FHS) CCP Initial Margin
//! (`ql_xva::fhs_ccp_margin`):
//! 1. Gaussian closed-form VaR/ES oracle, `lambda -> 1` plain-HS limit, copula preservation & `vol_floor`.
//! 2. Coherence (ES subadditivity, `ES > VaR`), positive homogeneity across extreme scales,
//!    exact Euler per-position additivity, and canonical tie permutation symmetry.
//! 3. EMIR RTS 153/2013 Art. 28 APC hand-checked formulas (`MarginBuffer`, `StressedWeight`,
//!    `LookbackFloor`) and regime-switch procyclicality reduction across rolling `margin_path`.
//! 4. Full `<T: Real>` (`Dual`, `Dual2`, `TapeVar`) first- and second-order AD parity vs central FD,
//!    plus `TapeScope::rollback_on_err` zero-leak hygiene across early and mid-computation error paths.

use ql_ad::{Dual, Dual2, Jet1, Real, TapeScope, TapeVar};
use ql_math::{PhiloxRng, inv_norm_cdf_f64};
use ql_xva::{
    ApcTool, FhsCcpMarginConfig, FhsCcpMarginModel, FhsMarginError, FhsScalingMode, GarchInitMode,
    MarginBufferDynamics, MarginMeasure, QuantileMethod, VolFilterSpec, empirical_es_weights,
    empirical_var_weights, filter_variance_series, harrell_davis_es_weights,
    harrell_davis_var_weights, max_n_day_relative_increase, procyclicality_metrics,
    smooth_homogeneous_max,
};

#[test]
fn finite_margin_averages_and_relative_changes_survive_extreme_scales() {
    let m = f64::MAX;
    for (margins, expected) in [
        (&[m, m][..], m),
        (&[-m, -m][..], -m),
        (&[m, m, -m, -m][..], 0.),
        (&[10., 12., 15.][..], 37. / 3.),
        (&[1e17, 1., -1e17][..], 1. / 3.),
    ] {
        let metrics = procyclicality_metrics(margins, &[]).unwrap();
        assert_eq!(metrics.average_margin, expected);
    }
    let flat = procyclicality_metrics(&[-m, -m], &[]).unwrap();
    assert_eq!(flat.peak_to_trough_ratio, 1.);
    assert_eq!(flat.max_1d_relative_increase, Some(0.));
    assert_eq!(max_n_day_relative_increase(&[m, -m], 1), Some(-2.));
    assert_eq!(
        max_n_day_relative_increase(&[0., m], 1),
        Some(f64::INFINITY)
    );
    assert!(matches!(
        procyclicality_metrics(&[m, f64::NAN], &[]),
        Err(FhsMarginError::NonFiniteValue { .. })
    ));
}

#[test]
fn tied_margins_preserve_subgradients_and_small_positive_smoothing() {
    for a in [f64::MAX, -f64::MAX, f64::from_bits(1)] {
        let x = Dual::<2>::variable(a, 0);
        let y = Dual::<2>::variable(a, 1);
        let tied = smooth_homogeneous_max(x, y, 0.).unwrap();
        assert_eq!(tied.val, a);
        assert_eq!(tied.d, [0.5, 0.5]);
    }
    let eps = 1e-200;
    let x = Dual2::<1>::variable(1., 0);
    let y = Dual2::<1>::from_f64(1.);
    let result = smooth_homogeneous_max(x, y, eps).unwrap();
    assert_eq!(result.d1, [0.5]);
    assert_close(result.d2[0][0], 0.25 / eps, 1e-14, 0., "tie curvature");

    // The live and floor margins select x and y respectively.
    let report = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default()
            .with_filter(VolFilterSpec::Unfiltered)
            .with_mpor_days(1.)
            .with_apc_tool(ApcTool::lookback_floor_smooth(vec![vec![0., -1.]; 2], eps)),
        vec![vec![-1., 0.]; 2],
    )
    .unwrap()
    .evaluate(&[x, y])
    .unwrap();
    assert_close(
        report.marginal_im[0].d2[0][0],
        -0.375 / eps,
        1e-14,
        0.,
        "tie marginal curvature",
    );
}

#[test]
fn positive_floor_ties_keep_nested_curvature() {
    // Differentiate h(x,1) at x=1 with the second operand held fixed.
    let x = Jet1::<_>::variable(Dual2::<1>::variable(1., 0));
    let y = Jet1::<_>::constant(Dual2::from_value(1.));
    for eps in [0.2, 1e-100] {
        let h =
            smooth_homogeneous_max(Jet1::<_>::variable(x), Jet1::<_>::constant(y), eps).unwrap();
        let curvature = (1. - eps * eps) / (4. * eps);
        assert_close(
            h.dv.dv.d1[0],
            -1.5 * curvature,
            1e-14,
            0.,
            "third derivative",
        );
        assert_close(
            h.dv.dv.d2[0][0],
            3. * curvature * (1. - curvature / eps),
            1e-14,
            0.,
            "fourth derivative",
        );
    }
    // With both price and epsilon at s, a seed of s leaves curvature
    // (1-s²)/4 even if the unscaled square root is unrepresentable.
    let s = 1e-250;
    let a = Dual2::<1>::variable(1., 0) * s;
    let b = Dual2::<1>::from_value(s);
    let h = smooth_homogeneous_max(a, b, s).unwrap();
    assert_eq!(h.d2, [[0.25]]);
}

#[test]
fn oversized_order_weight_buffers_keep_validation_precedence() {
    for build in [
        empirical_var_weights,
        empirical_es_weights,
        harrell_davis_var_weights,
        harrell_davis_es_weights,
    ] {
        assert!(matches!(
            build(usize::MAX, 0.99),
            Err(FhsMarginError::NumericalFailure { .. })
        ));
        assert!(matches!(
            build(usize::MAX, 1.),
            Err(FhsMarginError::InvalidConfidence { .. })
        ));
    }
}

#[test]
fn scenario_averages_remain_convex_at_the_finite_limit() {
    // Eleven equal order weights can round above one when added sequentially.
    for (loss, position) in [(f64::MAX, 1.), (1., f64::MAX)] {
        for mode in [FhsScalingMode::FactorLevel, FhsScalingMode::PortfolioLevel] {
            let returns = vec![vec![-loss]; 11];
            let model = FhsCcpMarginModel::new(
                FhsCcpMarginConfig::default()
                    .with_filter(VolFilterSpec::Unfiltered)
                    .with_scaling_mode(mode)
                    .with_mpor_days(1.)
                    .with_apc_tool(ApcTool::lookback_floor(returns.clone())),
                returns,
            )
            .unwrap();
            let report = model.evaluate(&[position]).unwrap();
            assert_eq!(report.raw_initial_margin, f64::MAX);
            assert_eq!(report.apc_initial_margin, f64::MAX);
            assert_eq!(report.euler_allocations, [f64::MAX]);
            let path = model.margin_path(&[position], 10).unwrap();
            assert_eq!(path.procyclicality.average_margin, f64::MAX);
        }
    }

    let m = f64::MAX;
    let model = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default()
            .with_filter(VolFilterSpec::Unfiltered)
            .with_quantile_method(QuantileMethod::Empirical)
            .with_measure(MarginMeasure::Var)
            .with_confidence(0.5)
            .with_mpor_days(1.)
            .with_apc_tool(ApcTool::stressed_weight(0.25, vec![vec![-0.5 * m]; 2])),
        vec![vec![-m], vec![-0.5 * m]],
    )
    .unwrap();
    let report = model.evaluate(&[1.]).unwrap();
    assert_close(
        report.apc_initial_margin / m,
        0.6875,
        1e-14,
        0.,
        "stressed blend",
    );
    assert_eq!(
        model.margin_path(&[1.], 2).unwrap().apc_margins,
        [report.apc_initial_margin]
    );
}

fn assert_close(actual: f64, expected: f64, rel_tol: f64, abs_tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    let bound = abs_tol.max(rel_tol * expected.abs().max(actual.abs()));
    assert!(
        diff <= bound,
        "{label}: actual={actual:.12e}, expected={expected:.12e}, diff={diff:.3e} > bound={bound:.3e}"
    );
}

fn norm_pdf_f64(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

/// Generates correlated 2D Gaussian daily returns using `PhiloxRng`.
fn generate_correlated_gaussian_2d(
    n: usize,
    sigma1: f64,
    sigma2: f64,
    rho: f64,
    seed: u64,
) -> Vec<Vec<f64>> {
    let rng = PhiloxRng::new(seed);
    let c22 = (1.0 - rho * rho).sqrt();
    let mut out = Vec::with_capacity(n);
    for t in 0..n {
        let z = rng.normal4(t as u64, 0);
        let r1 = sigma1 * z[0];
        let r2 = sigma2 * (rho * z[0] + c22 * z[1]);
        out.push(vec![r1, r2]);
    }
    out
}

/// Generates a 3-factor heteroskedastic return series suitable for testing FHS, Euler
/// allocation, and AD sensitivities (smooth distinct values, zero degenerate runs).
fn generate_heteroskedastic_3d(n: usize, seed: u64) -> Vec<Vec<f64>> {
    let rng = PhiloxRng::new(seed);
    let mut out = Vec::with_capacity(n);
    for t in 0..n {
        let z = rng.normal4(t as u64, 1);
        let phase = (t as f64) / (n as f64);
        let regime = 1.0 + 0.65 * (2.0 * std::f64::consts::PI * phase).sin().powi(2);
        let r0 = 0.011 * regime * z[0];
        let r1 = 0.016 * regime * (0.55 * z[0] + 0.835_164_65 * z[1]);
        let r2 = 0.009 * regime * (-0.30 * z[0] + 0.40 * z[1] + 0.866_025_40 * z[2]);
        out.push(vec![r0, r1, r2]);
    }
    out
}

/// Computes Spearman rank correlation between two slices of equal length.
fn spearman_rank_corr(xs: &[f64], ys: &[f64]) -> f64 {
    assert_eq!(xs.len(), ys.len());
    let n = xs.len();
    let ranks = |v: &[f64]| -> Vec<f64> {
        let mut idx: Vec<usize> = (0..n).collect();
        idx.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
        let mut r = vec![0.0_f64; n];
        for (rank, &i) in idx.iter().enumerate() {
            r[i] = rank as f64;
        }
        r
    };
    let rx = ranks(xs);
    let ry = ranks(ys);
    let mean = 0.5 * ((n - 1) as f64);
    let mut num = 0.0;
    let mut dx2 = 0.0;
    let mut dy2 = 0.0;
    for i in 0..n {
        let a = rx[i] - mean;
        let b = ry[i] - mean;
        num += a * b;
        dx2 += a * a;
        dy2 += b * b;
    }
    num / (dx2 * dy2).sqrt()
}

// ===========================================================================
// Oracle 1: Gaussian Closed-Form VaR/ES, lambda -> 1 Plain-HS Limit, & Vol Floor
// ===========================================================================

#[test]
fn oracle1_gaussian_closed_form_var_es_and_lambda_to_one_limit() {
    let n = 12_000;
    let sigma1 = 0.012;
    let sigma2 = 0.018;
    let rho = 0.45;
    let returns = generate_correlated_gaussian_2d(n, sigma1, sigma2, rho, 2026_1001);
    let positions = [1_500_000.0_f64, 900_000.0_f64];
    let mpor_days = 5.0_f64;
    let mpor_scale = mpor_days.sqrt();

    let port_var = positions[0] * positions[0] * sigma1 * sigma1
        + positions[1] * positions[1] * sigma2 * sigma2
        + 2.0 * rho * positions[0] * positions[1] * sigma1 * sigma2;
    let port_sigma = port_var.sqrt();

    for &alpha in &[0.99_f64, 0.995, 0.997] {
        let z_alpha = inv_norm_cdf_f64(alpha);
        let exact_var = z_alpha * port_sigma * mpor_scale;
        let exact_es = (norm_pdf_f64(z_alpha) / (1.0 - alpha)) * port_sigma * mpor_scale;

        for &q_method in &[QuantileMethod::Empirical, QuantileMethod::HarrellDavis] {
            for &scaling in &[FhsScalingMode::FactorLevel, FhsScalingMode::PortfolioLevel] {
                let var_model = FhsCcpMarginModel::new(
                    FhsCcpMarginConfig::default()
                        .with_filter(VolFilterSpec::Unfiltered)
                        .with_scaling_mode(scaling)
                        .with_measure(MarginMeasure::Var)
                        .with_quantile_method(q_method)
                        .with_confidence(alpha)
                        .with_mpor_days(mpor_days),
                    returns.clone(),
                )
                .unwrap();
                let var_rep = var_model.evaluate(&positions).unwrap();
                assert_close(
                    var_rep.apc_initial_margin,
                    exact_var,
                    0.035,
                    0.0,
                    &format!("Gaussian VaR alpha={alpha} {q_method:?} {scaling:?}"),
                );

                let es_model = FhsCcpMarginModel::new(
                    FhsCcpMarginConfig::default()
                        .with_filter(VolFilterSpec::Unfiltered)
                        .with_scaling_mode(scaling)
                        .with_measure(MarginMeasure::ExpectedShortfall)
                        .with_quantile_method(q_method)
                        .with_confidence(alpha)
                        .with_mpor_days(mpor_days),
                    returns.clone(),
                )
                .unwrap();
                let es_rep = es_model.evaluate(&positions).unwrap();
                assert_close(
                    es_rep.apc_initial_margin,
                    exact_es,
                    0.045,
                    0.0,
                    &format!("Gaussian ES alpha={alpha} {q_method:?} {scaling:?}"),
                );
                assert!(
                    es_rep.apc_initial_margin > var_rep.apc_initial_margin,
                    "ES must strictly exceed VaR for Gaussian sample"
                );
            }
        }
    }

    // Verify stationary EWMA and GARCH(1,1) match Gaussian closed-form on i.i.d. returns.
    let z99 = inv_norm_cdf_f64(0.99);
    let exact_es99 = (norm_pdf_f64(z99) / 0.01) * port_sigma * mpor_scale;

    let ewma_model = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default()
            .with_filter(VolFilterSpec::Ewma {
                lambda: 0.995,
                init_window: 200,
            })
            .with_scaling_mode(FhsScalingMode::FactorLevel)
            .with_measure(MarginMeasure::ExpectedShortfall)
            .with_quantile_method(QuantileMethod::HarrellDavis)
            .with_confidence(0.99)
            .with_mpor_days(mpor_days),
        returns.clone(),
    )
    .unwrap();
    let ewma_rep = ewma_model.evaluate(&positions).unwrap();
    assert_close(
        ewma_rep.apc_initial_margin,
        exact_es99,
        0.06,
        0.0,
        "Stationary EWMA FHS ES vs Gaussian closed-form",
    );

    // GARCH(1,1) with unconditional variance matched to factor variances on a single factor.
    let single_ret: Vec<Vec<f64>> = returns.iter().map(|r| vec![r[0]]).collect();
    let garch_alpha = 0.03;
    let garch_beta = 0.95;
    let garch_omega = sigma1 * sigma1 * (1.0 - garch_alpha - garch_beta);
    let garch_model = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default()
            .with_filter(VolFilterSpec::Garch11 {
                omega: garch_omega,
                alpha: garch_alpha,
                beta: garch_beta,
            })
            .with_scaling_mode(FhsScalingMode::FactorLevel)
            .with_measure(MarginMeasure::ExpectedShortfall)
            .with_quantile_method(QuantileMethod::HarrellDavis)
            .with_confidence(0.99)
            .with_mpor_days(mpor_days),
        single_ret,
    )
    .unwrap();
    let garch_rep = garch_model.evaluate(&[1_000_000.0]).unwrap();
    let exact_1d_es99 = (norm_pdf_f64(z99) / 0.01) * sigma1 * 1_000_000.0 * mpor_scale;
    assert_close(
        garch_rep.apc_initial_margin,
        exact_1d_es99,
        0.06,
        0.0,
        "Stationary GARCH(1,1) FHS ES vs Gaussian closed-form",
    );

    // Exact lambda = 1.0 plain-HS limit and monotone convergence as lambda -> 1-.
    let small_ret = generate_heteroskedastic_3d(250, 2026_1002);
    let pos3 = [100.0, -60.0, 80.0];
    for &scaling in &[FhsScalingMode::FactorLevel, FhsScalingMode::PortfolioLevel] {
        let plain = FhsCcpMarginModel::new(
            FhsCcpMarginConfig::default()
                .with_filter(VolFilterSpec::Unfiltered)
                .with_scaling_mode(scaling)
                .with_measure(MarginMeasure::ExpectedShortfall)
                .with_quantile_method(QuantileMethod::HarrellDavis),
            small_ret.clone(),
        )
        .unwrap()
        .evaluate(&pos3)
        .unwrap();

        let ewma_one = FhsCcpMarginModel::new(
            FhsCcpMarginConfig::default()
                .with_filter(VolFilterSpec::Ewma {
                    lambda: 1.0,
                    init_window: 20,
                })
                .with_scaling_mode(scaling)
                .with_measure(MarginMeasure::ExpectedShortfall)
                .with_quantile_method(QuantileMethod::HarrellDavis),
            small_ret.clone(),
        )
        .unwrap()
        .evaluate(&pos3)
        .unwrap();

        assert_close(
            ewma_one.apc_initial_margin,
            plain.apc_initial_margin,
            1e-13,
            1e-12,
            &format!("EWMA lambda=1.0 exact plain-HS limit ({scaling:?})"),
        );

        let mut prev_err = f64::INFINITY;
        for &eps in &[1e-1_f64, 1e-2, 1e-4, 1e-6, 1e-8] {
            let near = FhsCcpMarginModel::new(
                FhsCcpMarginConfig::default()
                    .with_filter(VolFilterSpec::Ewma {
                        lambda: 1.0 - eps,
                        init_window: 20,
                    })
                    .with_scaling_mode(scaling)
                    .with_measure(MarginMeasure::ExpectedShortfall)
                    .with_quantile_method(QuantileMethod::HarrellDavis),
                small_ret.clone(),
            )
            .unwrap()
            .evaluate(&pos3)
            .unwrap();
            let err = (near.apc_initial_margin - plain.apc_initial_margin).abs();
            assert!(
                err < prev_err,
                "EWMA lambda -> 1- must converge monotonically: eps={eps}, err={err}, prev={prev_err}"
            );
            prev_err = err;
        }
        assert!(prev_err < 1e-5 * plain.apc_initial_margin);
    }
}

#[test]
fn oracle1b_factor_level_copula_preservation_and_vol_floor_scaling() {
    let returns = generate_correlated_gaussian_2d(1_500, 0.01, 0.015, 0.75, 2026_1003);
    let raw_r0: Vec<f64> = returns.iter().map(|r| r[0]).collect();
    let raw_r1: Vec<f64> = returns.iter().map(|r| r[1]).collect();
    let raw_spearman = spearman_rank_corr(&raw_r0, &raw_r1);

    let model = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default()
            .with_filter(VolFilterSpec::Ewma {
                lambda: 0.94,
                init_window: 30,
            })
            .with_scaling_mode(FhsScalingMode::FactorLevel),
        returns.clone(),
    )
    .unwrap();
    let filt = model.filter_factor_volatilities().unwrap();
    let scaled_r0: Vec<f64> = filt.scaled_returns.iter().map(|r| r[0]).collect();
    let scaled_r1: Vec<f64> = filt.scaled_returns.iter().map(|r| r[1]).collect();
    let scaled_spearman = spearman_rank_corr(&scaled_r0, &scaled_r1);

    // Forecast scaling preserves the joint residual ranks exactly. These
    // stationary simulated returns should also retain similar raw ranks.
    let z0: Vec<_> = filt.standardized_residuals.iter().map(|r| r[0]).collect();
    let z1: Vec<_> = filt.standardized_residuals.iter().map(|r| r[1]).collect();
    assert_eq!(scaled_spearman, spearman_rank_corr(&z0, &z1));
    assert_close(
        scaled_spearman,
        raw_spearman,
        0.05,
        0.02,
        "Factor-level FHS preserves cross-factor rank correlation",
    );

    // Volatility floor above current forecast vol scales margin proportionally to vol_floor.
    let single_ret: Vec<Vec<f64>> = returns.iter().map(|r| vec![r[0]]).collect();
    let base_model = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default()
            .with_filter(VolFilterSpec::Ewma {
                lambda: 0.94,
                init_window: 30,
            })
            .with_scaling_mode(FhsScalingMode::FactorLevel),
        single_ret.clone(),
    )
    .unwrap();
    let base_rep = base_model.evaluate(&[100.0]).unwrap();
    let base_vol = base_rep.forecast_volatilities[0];
    let floor_vol = base_vol * 2.5;

    let floored_model = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default()
            .with_filter(VolFilterSpec::Ewma {
                lambda: 0.94,
                init_window: 30,
            })
            .with_scaling_mode(FhsScalingMode::FactorLevel)
            .with_vol_floor(Some(floor_vol)),
        single_ret,
    )
    .unwrap();
    let floored_rep = floored_model.evaluate(&[100.0]).unwrap();
    assert_close(
        floored_rep.forecast_volatilities[0],
        floor_vol,
        1e-13,
        1e-15,
        "Forecast vol hits vol_floor",
    );
    assert_close(
        floored_rep.apc_initial_margin,
        base_rep.apc_initial_margin * 2.5,
        1e-12,
        1e-12,
        "Margin scales exactly by floor_vol / base_vol when floor binds",
    );
}

// ===========================================================================
// Oracle 2: Coherence, Positive Homogeneity, Exact Euler Additivity, Scale Safety & Ties
// ===========================================================================

#[test]
fn oracle2_homogeneity_euler_additivity_coherence_and_scale_safety() {
    let returns = generate_heteroskedastic_3d(300, 2026_2001);
    let stressed = generate_heteroskedastic_3d(120, 2026_2002)
        .into_iter()
        .map(|row| row.into_iter().map(|x| x * 2.2).collect())
        .collect::<Vec<_>>();
    let lookback = generate_heteroskedastic_3d(500, 2026_2003)
        .into_iter()
        .map(|row| row.into_iter().map(|x| x * 1.35).collect())
        .collect::<Vec<_>>();

    let base_pos = [250.0_f64, -140.0, 190.0];

    let configs: Vec<(&str, FhsCcpMarginConfig<f64>)> = vec![
        (
            "FactorLevel_EWMA_HD_ES_None",
            FhsCcpMarginConfig::default()
                .with_filter(VolFilterSpec::Ewma {
                    lambda: 0.94,
                    init_window: 20,
                })
                .with_scaling_mode(FhsScalingMode::FactorLevel)
                .with_measure(MarginMeasure::ExpectedShortfall)
                .with_quantile_method(QuantileMethod::HarrellDavis),
        ),
        (
            "FactorLevel_GARCH_Emp_VaR_MarginBuf",
            FhsCcpMarginConfig::default()
                .with_filter(VolFilterSpec::Garch11 {
                    omega: 1.5e-5,
                    alpha: 0.08,
                    beta: 0.88,
                })
                .with_scaling_mode(FhsScalingMode::FactorLevel)
                .with_measure(MarginMeasure::Var)
                .with_quantile_method(QuantileMethod::Empirical)
                .with_apc_tool(ApcTool::margin_buffer(0.25)),
        ),
        (
            "FactorLevel_EWMA_HD_ES_StressedWeight",
            FhsCcpMarginConfig::default()
                .with_filter(VolFilterSpec::Ewma {
                    lambda: 0.92,
                    init_window: 15,
                })
                .with_scaling_mode(FhsScalingMode::FactorLevel)
                .with_measure(MarginMeasure::ExpectedShortfall)
                .with_quantile_method(QuantileMethod::HarrellDavis)
                .with_apc_tool(ApcTool::stressed_weight(0.30, stressed.clone())),
        ),
        (
            "FactorLevel_EWMA_HD_ES_SmoothLookback",
            FhsCcpMarginConfig::default()
                .with_filter(VolFilterSpec::Ewma {
                    lambda: 0.94,
                    init_window: 20,
                })
                .with_scaling_mode(FhsScalingMode::FactorLevel)
                .with_measure(MarginMeasure::ExpectedShortfall)
                .with_quantile_method(QuantileMethod::HarrellDavis)
                .with_apc_tool(ApcTool::lookback_floor_smooth(lookback.clone(), 0.02)),
        ),
        (
            "PortfolioLevel_EWMA_HD_ES_None",
            FhsCcpMarginConfig::default()
                .with_filter(VolFilterSpec::Ewma {
                    lambda: 0.94,
                    init_window: 20,
                })
                .with_scaling_mode(FhsScalingMode::PortfolioLevel)
                .with_measure(MarginMeasure::ExpectedShortfall)
                .with_quantile_method(QuantileMethod::HarrellDavis),
        ),
        (
            "PortfolioLevel_EWMA_Emp_ES_StressedWeight",
            FhsCcpMarginConfig::default()
                .with_filter(VolFilterSpec::Ewma {
                    lambda: 0.94,
                    init_window: 20,
                })
                .with_scaling_mode(FhsScalingMode::PortfolioLevel)
                .with_measure(MarginMeasure::ExpectedShortfall)
                .with_quantile_method(QuantileMethod::Empirical)
                .with_apc_tool(ApcTool::stressed_weight(0.25, stressed.clone())),
        ),
    ];

    for (name, cfg) in configs {
        let model = FhsCcpMarginModel::new(cfg, returns.clone()).unwrap();
        let rep1 = model.evaluate(&base_pos).unwrap();

        // Exact Euler additivity: sum_i IM_i == IM_APC and sum_i raw_IM_i == IM_raw to < 1e-12.
        let sum_apc: f64 = rep1.euler_allocations.iter().sum();
        let sum_raw: f64 = rep1.raw_euler_allocations.iter().sum();
        assert_close(
            sum_apc,
            rep1.apc_initial_margin,
            1e-12,
            1e-12,
            &format!("{name}: Euler additivity (APC)"),
        );
        assert_close(
            sum_raw,
            rep1.raw_initial_margin,
            1e-12,
            1e-12,
            &format!("{name}: Euler additivity (raw)"),
        );

        // Positive homogeneity of degree 1 across standard and extreme scales.
        for &c in &[0.1_f64, 1.0, 10.0, 1e6, 1e-120, 1e120] {
            let scaled_pos = [base_pos[0] * c, base_pos[1] * c, base_pos[2] * c];
            let rep_c = model.evaluate(&scaled_pos).unwrap();
            assert_close(
                rep_c.apc_initial_margin,
                c * rep1.apc_initial_margin,
                1e-12,
                0.0,
                &format!("{name}: homogeneity c={c:e}"),
            );
            let sum_c: f64 = rep_c.euler_allocations.iter().sum();
            assert_close(
                sum_c,
                rep_c.apc_initial_margin,
                1e-12,
                0.0,
                &format!("{name}: Euler additivity at scale c={c:e}"),
            );
        }
    }

    // Scale-safety on extreme return magnitudes (1e-150 and 1e150) for EWMA and GARCH.
    for &r_scale in &[1e-150_f64, 1e150] {
        let scaled_rets: Vec<Vec<f64>> = returns
            .iter()
            .map(|row| row.iter().map(|&x| x * r_scale).collect())
            .collect();
        let m_base = FhsCcpMarginModel::new(FhsCcpMarginConfig::default(), returns.clone())
            .unwrap()
            .evaluate(&base_pos)
            .unwrap();
        let m_scaled = FhsCcpMarginModel::new(FhsCcpMarginConfig::default(), scaled_rets)
            .unwrap()
            .evaluate(&base_pos)
            .unwrap();
        assert!(m_scaled.apc_initial_margin.is_finite());
        assert_close(
            m_scaled.apc_initial_margin,
            m_base.apc_initial_margin * r_scale,
            1e-12,
            0.0,
            &format!("Return scale safety r_scale={r_scale:e}"),
        );
    }

    // Strict ES > VaR and monotone ES L-estimator weights across sample sizes and alphas.
    for &n_obs in &[5usize, 25, 100, 300] {
        for &alpha in &[0.90_f64, 0.95, 0.99, 0.995, 0.997] {
            for w in [
                empirical_es_weights(n_obs, alpha).unwrap(),
                harrell_davis_es_weights(n_obs, alpha).unwrap(),
            ] {
                let sum: f64 = w.iter().sum();
                assert_close(sum, 1.0, 1e-13, 1e-14, "ES weight sum == 1");
                for pair in w.windows(2) {
                    assert!(
                        pair[1] >= pair[0],
                        "ES weights must be non-decreasing for coherence: n={n_obs}, alpha={alpha}, {} > {}",
                        pair[0],
                        pair[1]
                    );
                }
            }
            for w in [
                empirical_var_weights(n_obs, alpha).unwrap(),
                harrell_davis_var_weights(n_obs, alpha).unwrap(),
            ] {
                let sum: f64 = w.iter().sum();
                assert_close(sum, 1.0, 1e-13, 1e-14, "VaR weight sum == 1");
                assert!(w.iter().all(|&x| x >= 0.0));
            }
        }
    }

    // ES >= VaR strictly and ES subadditivity: ES(Delta_a + Delta_b) <= ES(Delta_a) + ES(Delta_b).
    let rng = PhiloxRng::new(2026_2004);
    for &q_method in &[QuantileMethod::Empirical, QuantileMethod::HarrellDavis] {
        for apc in [
            ApcTool::None,
            ApcTool::stressed_weight(0.25, stressed.clone()),
            ApcTool::lookback_floor_smooth(lookback.clone(), 0.03),
        ] {
            let es_model = FhsCcpMarginModel::new(
                FhsCcpMarginConfig::default()
                    .with_scaling_mode(FhsScalingMode::FactorLevel)
                    .with_measure(MarginMeasure::ExpectedShortfall)
                    .with_quantile_method(q_method)
                    .with_apc_tool(apc.clone()),
                returns.clone(),
            )
            .unwrap();
            let var_model = FhsCcpMarginModel::new(
                FhsCcpMarginConfig::default()
                    .with_scaling_mode(FhsScalingMode::FactorLevel)
                    .with_measure(MarginMeasure::Var)
                    .with_quantile_method(q_method)
                    .with_apc_tool(apc),
                returns.clone(),
            )
            .unwrap();

            for trial in 0..20 {
                let z = rng.normal4(trial, 0);
                let z2 = rng.normal4(trial, 1);
                let da = [100.0 * z[0], 100.0 * z[1], 100.0 * z[2]];
                let db = [100.0 * z2[0], 100.0 * z2[1], 100.0 * z2[2]];
                let dab = [da[0] + db[0], da[1] + db[1], da[2] + db[2]];

                let es_a = es_model.evaluate(&da).unwrap().apc_initial_margin;
                let es_b = es_model.evaluate(&db).unwrap().apc_initial_margin;
                let es_ab = es_model.evaluate(&dab).unwrap().apc_initial_margin;
                let var_ab = var_model.evaluate(&dab).unwrap().apc_initial_margin;

                assert!(
                    es_ab > var_ab,
                    "ES must strictly dominate VaR ({q_method:?}, trial={trial}): ES={es_ab}, VaR={var_ab}"
                );
                assert!(
                    es_ab <= es_a + es_b + 1e-11 * (es_a.abs() + es_b.abs()),
                    "ES subadditivity violated ({q_method:?}, trial={trial}): ES(a+b)={es_ab} > ES(a)+ES(b)={}",
                    es_a + es_b
                );
            }
        }
    }
}

#[test]
fn oracle2b_canonical_tie_permutation_symmetry_in_ad() {
    // Construct returns with exact duplicate tail losses so order-statistic ties are active.
    let mut rows = vec![
        vec![-0.04, 0.00],
        vec![-0.04, 0.00], // exact tie at top loss when pos = [100, 50]
        vec![0.00, -0.08], // -100*0 - 50*(-0.08) = +4.0 -> 3-way exact tie with distinct factor sensitivities!
        vec![-0.02, -0.01],
        vec![-0.01, -0.02],
        vec![0.01, -0.01],
        vec![0.02, 0.01],
        vec![0.03, 0.02],
        vec![-0.015, 0.005],
        vec![0.005, -0.015],
    ];
    let mut permuted = rows.clone();
    permuted.reverse();
    permuted.swap(0, 5);
    permuted.swap(1, 7);

    let d_pos = [Dual::<2>::variable(100.0, 0), Dual::<2>::variable(50.0, 1)];
    for &measure in &[MarginMeasure::Var, MarginMeasure::ExpectedShortfall] {
        for &q_method in &[QuantileMethod::Empirical, QuantileMethod::HarrellDavis] {
            let cfg = FhsCcpMarginConfig::<Dual<2>>::default()
                .with_filter(VolFilterSpec::Unfiltered)
                .with_measure(measure)
                .with_quantile_method(q_method)
                .with_confidence(0.85)
                .with_mpor_days(1.0);

            let r1 = FhsCcpMarginModel::new(cfg.clone(), rows.clone())
                .unwrap()
                .evaluate(&d_pos)
                .unwrap();
            let r2 = FhsCcpMarginModel::new(cfg, permuted.clone())
                .unwrap()
                .evaluate(&d_pos)
                .unwrap();

            assert_close(
                r1.apc_initial_margin.val,
                r2.apc_initial_margin.val,
                1e-14,
                1e-14,
                &format!("Tie symmetry primal ({measure:?}, {q_method:?})"),
            );
            for lane in 0..2 {
                assert_close(
                    r1.apc_initial_margin.d[lane],
                    r2.apc_initial_margin.d[lane],
                    1e-14,
                    1e-14,
                    &format!("Tie symmetry Dual d[{lane}] ({measure:?}, {q_method:?})"),
                );
                assert_close(
                    r1.marginal_im[lane].val,
                    r1.apc_initial_margin.d[lane],
                    1e-14,
                    1e-14,
                    &format!("Tie symmetry marginal_im == Dual d[{lane}]"),
                );
                assert_close(
                    r1.euler_allocations[lane].val,
                    r2.euler_allocations[lane].val,
                    1e-14,
                    1e-14,
                    &format!("Tie symmetry Euler allocation[{lane}]"),
                );
            }
        }
    }
    // Also verify -0.0 and +0.0 merge into the same tie group cleanly.
    rows[0] = vec![0.0, 0.0];
    rows[1] = vec![-0.0, 0.0];
    let rep = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default()
            .with_filter(VolFilterSpec::Unfiltered)
            .with_confidence(0.5),
        rows,
    )
    .unwrap()
    .evaluate(&[10.0, 10.0])
    .unwrap();
    assert_close(
        rep.scenario_weights[0],
        rep.scenario_weights[1],
        1e-15,
        1e-15,
        "Signed zero tie weights must match",
    );
}

// ===========================================================================
// Oracle 3: EMIR Art. 28 APC Hand-Checked Formulas & Procyclicality Reduction
// ===========================================================================

#[test]
fn oracle3_emir_art28_hand_checked_formulas_and_procyclicality_reduction() {
    // Part A: Exact hand-checked single-date Art. 28(1)(a), (b), (c) formulas.
    let live_calm = generate_correlated_gaussian_2d(200, 0.008, 0.010, 0.4, 2026_3001);
    let stressed_hist = generate_correlated_gaussian_2d(150, 0.032, 0.038, 0.7, 2026_3002);
    let lookback_10y = generate_correlated_gaussian_2d(400, 0.020, 0.024, 0.55, 2026_3003);
    let pos = [500_000.0_f64, 300_000.0];

    let base_cfg = FhsCcpMarginConfig::default()
        .with_filter(VolFilterSpec::Ewma {
            lambda: 0.94,
            init_window: 20,
        })
        .with_measure(MarginMeasure::ExpectedShortfall)
        .with_quantile_method(QuantileMethod::HarrellDavis)
        .with_confidence(0.99)
        .with_mpor_days(5.0);

    let raw_rep = FhsCcpMarginModel::new(base_cfg.clone(), live_calm.clone())
        .unwrap()
        .evaluate(&pos)
        .unwrap();

    // Art. 28(1)(a): MarginBuffer (+25% exact).
    let buf_rep = FhsCcpMarginModel::new(
        base_cfg.clone().with_apc_tool(ApcTool::margin_buffer(0.25)),
        live_calm.clone(),
    )
    .unwrap()
    .evaluate(&pos)
    .unwrap();
    assert_close(
        buf_rep.apc_initial_margin,
        1.25 * raw_rep.raw_initial_margin,
        1e-13,
        1e-10,
        "Art. 28(1)(a) exact +25% MarginBuffer",
    );
    assert_close(
        buf_rep.apc_addon,
        0.25 * raw_rep.raw_initial_margin,
        1e-13,
        1e-10,
        "Art. 28(1)(a) apc_addon",
    );

    // Art. 28(1)(b): StressedWeight (25% exact blend with unfiltered stressed IM).
    let indep_stressed = FhsCcpMarginModel::new(
        base_cfg.clone().with_filter(VolFilterSpec::Unfiltered),
        stressed_hist.clone(),
    )
    .unwrap()
    .evaluate(&pos)
    .unwrap()
    .raw_initial_margin;

    let sw_rep = FhsCcpMarginModel::new(
        base_cfg
            .clone()
            .with_apc_tool(ApcTool::stressed_weight(0.25, stressed_hist.clone())),
        live_calm.clone(),
    )
    .unwrap()
    .evaluate(&pos)
    .unwrap();
    assert_close(
        sw_rep.stressed_or_floor_margin.unwrap(),
        indep_stressed,
        1e-13,
        1e-10,
        "Art. 28(1)(b) auxiliary stressed IM",
    );
    assert_close(
        sw_rep.apc_initial_margin,
        0.75 * raw_rep.raw_initial_margin + 0.25 * indep_stressed,
        1e-13,
        1e-10,
        "Art. 28(1)(b) exact 75%/25% StressedWeight blend",
    );

    // Art. 28(1)(c): LookbackFloor (exact max(IM_FHS, IM_10Y)) in calm (floor binds) and crisis (live binds).
    let indep_10y = FhsCcpMarginModel::new(
        base_cfg.clone().with_filter(VolFilterSpec::Unfiltered),
        lookback_10y.clone(),
    )
    .unwrap()
    .evaluate(&pos)
    .unwrap()
    .raw_initial_margin;
    assert!(indep_10y > raw_rep.raw_initial_margin);

    let floor_calm = FhsCcpMarginModel::new(
        base_cfg
            .clone()
            .with_apc_tool(ApcTool::lookback_floor(lookback_10y.clone())),
        live_calm,
    )
    .unwrap()
    .evaluate(&pos)
    .unwrap();
    assert_close(
        floor_calm.apc_initial_margin,
        indep_10y.max(raw_rep.raw_initial_margin),
        1e-13,
        1e-10,
        "Art. 28(1)(c) LookbackFloor binds in calm regime",
    );

    let floor_crisis = FhsCcpMarginModel::new(
        base_cfg
            .clone()
            .with_apc_tool(ApcTool::lookback_floor(lookback_10y.clone())),
        stressed_hist.clone(),
    )
    .unwrap()
    .evaluate(&pos)
    .unwrap();
    assert!(floor_crisis.raw_initial_margin > indep_10y);
    assert_close(
        floor_crisis.apc_initial_margin,
        floor_crisis.raw_initial_margin,
        1e-13,
        1e-10,
        "Art. 28(1)(c) LookbackFloor inactive in crisis regime",
    );

    // Smooth homogeneous max exact properties.
    let sm_eq = smooth_homogeneous_max(100.0_f64, 100.0, 0.02).unwrap();
    assert_close(sm_eq, 102.0, 1e-14, 1e-14, "h_eps(a, a) == (1+eps)*a");
    let sm_zero = smooth_homogeneous_max(100.0_f64, 0.0, 0.02).unwrap();
    assert_close(sm_zero, 100.0, 1e-14, 1e-14, "h_eps(a, 0) == a");

    // Part B: Regime-switch rolling time series — all 3 APC tools strictly reduce procyclicality!
    // Build 520-day series: 240d calm (1%), 80d crisis (3.8%), 200d calm recovery (1%).
    let rng = PhiloxRng::new(2026_3010);
    let mut regime_returns = Vec::with_capacity(520);
    for t in 0..520 {
        let z = rng.normal4(t as u64, 0);
        let mult = if (240..320).contains(&t) { 3.8 } else { 1.0 };
        let r0 = 0.009 * mult * z[0];
        let r1 = 0.011 * mult * (0.5 * z[0] + 0.866_025_40 * z[1]);
        regime_returns.push(vec![r0, r1]);
    }
    let crisis_window = regime_returns[240..320].to_vec();
    let long_lookback = regime_returns.clone();
    let window = 120usize;

    let path_raw = FhsCcpMarginModel::new(base_cfg.clone(), regime_returns.clone())
        .unwrap()
        .margin_path(&pos, window)
        .unwrap();
    let path_buf = FhsCcpMarginModel::new(
        base_cfg
            .clone()
            .with_apc_tool(ApcTool::margin_buffer(0.25))
            .with_buffer_dynamics(MarginBufferDynamics::default()),
        regime_returns.clone(),
    )
    .unwrap()
    .margin_path(&pos, window)
    .unwrap();
    let path_sw = FhsCcpMarginModel::new(
        base_cfg
            .clone()
            .with_apc_tool(ApcTool::stressed_weight(0.25, crisis_window)),
        regime_returns.clone(),
    )
    .unwrap()
    .margin_path(&pos, window)
    .unwrap();
    let path_floor = FhsCcpMarginModel::new(
        base_cfg
            .clone()
            .with_apc_tool(ApcTool::lookback_floor(long_lookback)),
        regime_returns,
    )
    .unwrap()
    .margin_path(&pos, window)
    .unwrap();

    let raw_m = path_raw.procyclicality;
    let raw_5d = raw_m.max_5d_relative_increase.unwrap();
    let raw_20d = raw_m.max_20d_relative_increase.unwrap();
    assert!(raw_m.peak_to_trough_ratio > 2.5);

    for (label, rep) in [
        ("MarginBuffer(25%)", &path_buf),
        ("StressedWeight(25%)", &path_sw),
        ("LookbackFloor(full)", &path_floor),
    ] {
        let pm = rep.procyclicality;
        let inc5 = pm.max_5d_relative_increase.unwrap();
        let inc20 = pm.max_20d_relative_increase.unwrap();
        assert!(
            pm.peak_to_trough_ratio < raw_m.peak_to_trough_ratio,
            "{label}: peak_to_trough ({:.4}) must be strictly < raw ({:.4})",
            pm.peak_to_trough_ratio,
            raw_m.peak_to_trough_ratio
        );
        assert!(
            inc5 < raw_5d,
            "{label}: max_5d_increase ({inc5:.4}) must be strictly < raw ({raw_5d:.4})"
        );
        assert!(
            inc20 < raw_20d,
            "{label}: max_20d_increase ({inc20:.4}) must be strictly < raw ({raw_20d:.4})"
        );
        assert_close(
            rep.max_n_day_relative_increase(5).unwrap(),
            inc5,
            1e-14,
            1e-14,
            &format!("{label}: max_n_day_relative_increase(5) parity"),
        );
        assert_close(
            rep.raw_procyclicality.peak_to_trough_ratio,
            raw_m.peak_to_trough_ratio,
            1e-13,
            1e-13,
            &format!("{label}: raw_procyclicality matches raw path"),
        );
        let mean_check: f64 = rep.apc_margins.iter().sum::<f64>() / (rep.apc_margins.len() as f64);
        assert_close(
            pm.average_margin,
            mean_check,
            1e-13,
            1e-10,
            &format!("{label}: average_margin"),
        );
        assert!(pm.backtest_observations > 0);
        assert_close(
            pm.margin_breach_rate,
            (pm.breach_count as f64) / (pm.backtest_observations as f64),
            1e-15,
            1e-15,
            &format!("{label}: breach rate formula"),
        );
        assert!(
            pm.margin_breach_rate <= raw_m.margin_breach_rate + 1e-12,
            "{label}: APC should not increase breach rate ({:.4} vs raw {:.4})",
            pm.margin_breach_rate,
            raw_m.margin_breach_rate
        );
    }

    // Verify dynamic MarginBuffer exhaustion during crisis and rebuilding in recovery.
    let min_buf = path_buf
        .effective_buffer_fractions
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let end_buf = *path_buf.effective_buffer_fractions.last().unwrap();
    assert!(
        min_buf < 0.05,
        "MarginBuffer must exhaust during crisis spike (min_buf={min_buf})"
    );
    assert!(
        end_buf > 0.20,
        "MarginBuffer must rebuild during calm recovery (end_buf={end_buf})"
    );
    for (&apc, &raw) in path_buf.apc_margins.iter().zip(path_buf.raw_margins.iter()) {
        assert!(
            apc >= raw - 1e-10,
            "Buffered margin must never fall below raw FHS"
        );
    }

    // Standalone procyclicality_metrics & max_n_day_relative_increase edge checks.
    assert_eq!(max_n_day_relative_increase(&[10.0, 12.0], 0), None);
    assert_eq!(max_n_day_relative_increase(&[10.0, 12.0], 2), None);
    assert_close(
        max_n_day_relative_increase(&[10.0, 12.0, 15.0], 1).unwrap(),
        0.25,
        1e-14,
        1e-14,
        "max_1d_relative_increase hand check",
    );
    let standalone_pm = procyclicality_metrics(&[10.0, 12.0, 15.0], &[9.0, 13.0]).unwrap();
    assert_close(standalone_pm.peak_to_trough_ratio, 1.5, 1e-14, 1e-14, "ptt");
    assert_eq!(standalone_pm.breach_count, 1);
    assert_close(
        standalone_pm.margin_breach_rate,
        0.5,
        1e-14,
        1e-14,
        "breach",
    );
}

// ===========================================================================
// Oracle 4: Full <T: Real> AD Parity (Dual, Dual2, TapeVar) & Zero-Leak Rollback
// ===========================================================================

#[test]
fn oracle4a_dual_and_tapevar_first_order_ad_parity_across_all_parameters() {
    let returns = generate_heteroskedastic_3d(120, 2026_4001);
    let stressed = generate_heteroskedastic_3d(60, 2026_4002)
        .into_iter()
        .map(|row| row.into_iter().map(|x| x * 1.9).collect())
        .collect::<Vec<_>>();

    // Case 1: EWMA + StressedWeight (5 active parameters: Delta_0, Delta_1, Delta_2, lambda, w_s)
    // tested on BOTH HarrellDavis VaR & ES and BOTH FactorLevel & PortfolioLevel!
    let p0 = [120.0_f64, -75.0, 95.0];
    let lam0 = 0.92_f64;
    let ws0 = 0.30_f64;

    for &scaling in &[FhsScalingMode::FactorLevel, FhsScalingMode::PortfolioLevel] {
        for &measure in &[MarginMeasure::Var, MarginMeasure::ExpectedShortfall] {
            let eval_f64 = |d0: f64, d1: f64, d2: f64, lam: f64, ws: f64| -> (f64, Vec<f64>) {
                let rep = FhsCcpMarginModel::new(
                    FhsCcpMarginConfig::default()
                        .with_filter(VolFilterSpec::Ewma {
                            lambda: lam,
                            init_window: 15,
                        })
                        .with_scaling_mode(scaling)
                        .with_measure(measure)
                        .with_quantile_method(QuantileMethod::HarrellDavis)
                        .with_confidence(0.95)
                        .with_mpor_days(5.0)
                        .with_apc_tool(ApcTool::stressed_weight(ws, stressed.clone())),
                    returns.clone(),
                )
                .unwrap()
                .evaluate(&[d0, d1, d2])
                .unwrap();
                (rep.apc_initial_margin, rep.euler_allocations)
            };

            // Central FD for all 5 parameters.
            let h_pos = 1e-5;
            let h_lam = 1e-6;
            let h_ws = 1e-6;
            let fd_im = [
                (eval_f64(p0[0] + h_pos, p0[1], p0[2], lam0, ws0).0
                    - eval_f64(p0[0] - h_pos, p0[1], p0[2], lam0, ws0).0)
                    / (2.0 * h_pos),
                (eval_f64(p0[0], p0[1] + h_pos, p0[2], lam0, ws0).0
                    - eval_f64(p0[0], p0[1] - h_pos, p0[2], lam0, ws0).0)
                    / (2.0 * h_pos),
                (eval_f64(p0[0], p0[1], p0[2] + h_pos, lam0, ws0).0
                    - eval_f64(p0[0], p0[1], p0[2] - h_pos, lam0, ws0).0)
                    / (2.0 * h_pos),
                (eval_f64(p0[0], p0[1], p0[2], lam0 + h_lam, ws0).0
                    - eval_f64(p0[0], p0[1], p0[2], lam0 - h_lam, ws0).0)
                    / (2.0 * h_lam),
                (eval_f64(p0[0], p0[1], p0[2], lam0, ws0 + h_ws).0
                    - eval_f64(p0[0], p0[1], p0[2], lam0, ws0 - h_ws).0)
                    / (2.0 * h_ws),
            ];
            let fd_alloc0_dlam = (eval_f64(p0[0], p0[1], p0[2], lam0 + h_lam, ws0).1[0]
                - eval_f64(p0[0], p0[1], p0[2], lam0 - h_lam, ws0).1[0])
                / (2.0 * h_lam);

            // Forward Dual<5>.
            let d_pos = [
                Dual::<5>::variable(p0[0], 0),
                Dual::<5>::variable(p0[1], 1),
                Dual::<5>::variable(p0[2], 2),
            ];
            let d_lam = Dual::<5>::variable(lam0, 3);
            let d_ws = Dual::<5>::variable(ws0, 4);
            let rep_d = FhsCcpMarginModel::new(
                FhsCcpMarginConfig::default()
                    .with_filter(VolFilterSpec::Ewma {
                        lambda: d_lam,
                        init_window: 15,
                    })
                    .with_scaling_mode(scaling)
                    .with_measure(measure)
                    .with_quantile_method(QuantileMethod::HarrellDavis)
                    .with_confidence(0.95)
                    .with_mpor_days(5.0)
                    .with_apc_tool(ApcTool::stressed_weight(d_ws, stressed.clone())),
                returns.clone(),
            )
            .unwrap()
            .evaluate(&d_pos)
            .unwrap();

            // Reverse TapeVar<f64>.
            let guard = TapeScope::guard();
            let (t0, t1, t2, t_lam, t_ws) = TapeScope::with_active(|t| {
                (
                    t.input(p0[0]),
                    t.input(p0[1]),
                    t.input(p0[2]),
                    t.input(lam0),
                    t.input(ws0),
                )
            });
            let rep_t = FhsCcpMarginModel::new(
                FhsCcpMarginConfig::default()
                    .with_filter(VolFilterSpec::Ewma {
                        lambda: t_lam,
                        init_window: 15,
                    })
                    .with_scaling_mode(scaling)
                    .with_measure(measure)
                    .with_quantile_method(QuantileMethod::HarrellDavis)
                    .with_confidence(0.95)
                    .with_mpor_days(5.0)
                    .with_apc_tool(ApcTool::stressed_weight(t_ws, stressed.clone())),
                returns.clone(),
            )
            .unwrap()
            .evaluate(&[t0, t1, t2])
            .unwrap();

            let adj_im = TapeScope::gradient_from(rep_t.apc_initial_margin);
            let adj_alloc0 = TapeScope::gradient_from(rep_t.euler_allocations[0]);
            let t_vars = [t0, t1, t2, t_lam, t_ws];

            for lane in 0..5 {
                assert_close(
                    rep_d.apc_initial_margin.d[lane],
                    fd_im[lane],
                    1e-6,
                    1e-7,
                    &format!("EWMA Dual vs FD lane {lane} ({scaling:?}, {measure:?})"),
                );
                assert_close(
                    adj_im.gradient(t_vars[lane]),
                    rep_d.apc_initial_margin.d[lane],
                    1e-12,
                    1e-12,
                    &format!("EWMA TapeVar vs Dual lane {lane} ({scaling:?}, {measure:?})"),
                );
            }
            for i in 0..3 {
                assert_close(
                    rep_d.marginal_im[i].val,
                    rep_d.apc_initial_margin.d[i],
                    1e-12,
                    1e-12,
                    &format!("Analytic marginal_im[{i}] == Dual dIM/dDelta_{i} ({scaling:?})"),
                );
            }
            assert_close(
                rep_d.euler_allocations[0].d[3],
                fd_alloc0_dlam,
                1e-5,
                1e-6,
                &format!("Euler allocation[0] Dual d/d(lambda) ({scaling:?}, {measure:?})"),
            );
            assert_close(
                adj_alloc0.gradient(t_lam),
                rep_d.euler_allocations[0].d[3],
                1e-12,
                1e-12,
                &format!("Euler allocation[0] TapeVar vs Dual d/d(lambda) ({scaling:?})"),
            );
            drop(guard);
        }
    }

    // Case 2: GARCH(1,1) (omega, alpha, beta) + MarginBuffer (b) + smooth vol_floor (vf)
    // across both UnconditionalVariance and SampleVariance init modes!
    let omega0 = 2.0e-5_f64;
    let alpha0 = 0.08_f64;
    let beta0 = 0.85_f64;
    let buf0 = 0.25_f64;
    let vf0 = 0.022_f64;

    for &init_mode in &[
        GarchInitMode::UnconditionalVariance,
        GarchInitMode::SampleVariance { init_window: 15 },
    ] {
        let eval_garch = |om: f64, al: f64, be: f64, b: f64, vf: f64| -> f64 {
            FhsCcpMarginModel::new(
                FhsCcpMarginConfig::default()
                    .with_filter(VolFilterSpec::Garch11 {
                        omega: om,
                        alpha: al,
                        beta: be,
                    })
                    .with_garch_init_mode(init_mode)
                    .with_scaling_mode(FhsScalingMode::FactorLevel)
                    .with_measure(MarginMeasure::ExpectedShortfall)
                    .with_quantile_method(QuantileMethod::HarrellDavis)
                    .with_confidence(0.95)
                    .with_mpor_days(5.0)
                    .with_vol_floor(Some(vf))
                    .with_vol_floor_smoothing_eps(0.05)
                    .with_apc_tool(ApcTool::margin_buffer(b)),
                returns.clone(),
            )
            .unwrap()
            .evaluate(&p0)
            .unwrap()
            .apc_initial_margin
        };

        let h_om = 1e-9;
        let h_ab = 1e-6;
        let fd_g = [
            (eval_garch(omega0 + h_om, alpha0, beta0, buf0, vf0)
                - eval_garch(omega0 - h_om, alpha0, beta0, buf0, vf0))
                / (2.0 * h_om),
            (eval_garch(omega0, alpha0 + h_ab, beta0, buf0, vf0)
                - eval_garch(omega0, alpha0 - h_ab, beta0, buf0, vf0))
                / (2.0 * h_ab),
            (eval_garch(omega0, alpha0, beta0 + h_ab, buf0, vf0)
                - eval_garch(omega0, alpha0, beta0 - h_ab, buf0, vf0))
                / (2.0 * h_ab),
            (eval_garch(omega0, alpha0, beta0, buf0 + h_ab, vf0)
                - eval_garch(omega0, alpha0, beta0, buf0 - h_ab, vf0))
                / (2.0 * h_ab),
            (eval_garch(omega0, alpha0, beta0, buf0, vf0 + h_ab)
                - eval_garch(omega0, alpha0, beta0, buf0, vf0 - h_ab))
                / (2.0 * h_ab),
        ];

        let d_om = Dual::<5>::variable(omega0, 0);
        let d_al = Dual::<5>::variable(alpha0, 1);
        let d_be = Dual::<5>::variable(beta0, 2);
        let d_b = Dual::<5>::variable(buf0, 3);
        let d_vf = Dual::<5>::variable(vf0, 4);
        let d_p = p0.map(Dual::<5>::from_f64);
        let rep_d = FhsCcpMarginModel::new(
            FhsCcpMarginConfig::default()
                .with_filter(VolFilterSpec::Garch11 {
                    omega: d_om,
                    alpha: d_al,
                    beta: d_be,
                })
                .with_garch_init_mode(init_mode)
                .with_scaling_mode(FhsScalingMode::FactorLevel)
                .with_measure(MarginMeasure::ExpectedShortfall)
                .with_quantile_method(QuantileMethod::HarrellDavis)
                .with_confidence(0.95)
                .with_mpor_days(5.0)
                .with_vol_floor(Some(d_vf))
                .with_vol_floor_smoothing_eps(0.05)
                .with_apc_tool(ApcTool::margin_buffer(d_b)),
            returns.clone(),
        )
        .unwrap()
        .evaluate(&d_p)
        .unwrap();

        let guard = TapeScope::guard();
        let (t_om, t_al, t_be, t_b, t_vf) = TapeScope::with_active(|t| {
            (
                t.input(omega0),
                t.input(alpha0),
                t.input(beta0),
                t.input(buf0),
                t.input(vf0),
            )
        });
        let t_p = p0.map(TapeVar::from_f64);
        let rep_t = FhsCcpMarginModel::new(
            FhsCcpMarginConfig::default()
                .with_filter(VolFilterSpec::Garch11 {
                    omega: t_om,
                    alpha: t_al,
                    beta: t_be,
                })
                .with_garch_init_mode(init_mode)
                .with_scaling_mode(FhsScalingMode::FactorLevel)
                .with_measure(MarginMeasure::ExpectedShortfall)
                .with_quantile_method(QuantileMethod::HarrellDavis)
                .with_confidence(0.95)
                .with_mpor_days(5.0)
                .with_vol_floor(Some(t_vf))
                .with_vol_floor_smoothing_eps(0.05)
                .with_apc_tool(ApcTool::margin_buffer(t_b)),
            returns.clone(),
        )
        .unwrap()
        .evaluate(&t_p)
        .unwrap();
        let adj = TapeScope::gradient_from(rep_t.apc_initial_margin);
        let t_vars = [t_om, t_al, t_be, t_b, t_vf];

        for lane in 0..5 {
            assert_close(
                rep_d.apc_initial_margin.d[lane],
                fd_g[lane],
                1e-5,
                1e-6,
                &format!("GARCH+Buf+VolFloor Dual vs FD lane {lane} ({init_mode:?})"),
            );
            assert_close(
                adj.gradient(t_vars[lane]),
                rep_d.apc_initial_margin.d[lane],
                1e-11,
                1e-11,
                &format!("GARCH+Buf+VolFloor TapeVar vs Dual lane {lane} ({init_mode:?})"),
            );
        }
        assert!(
            rep_d.apc_initial_margin.d[4] > 0.0,
            "dIM/d(vol_floor) must be strictly positive"
        );
        drop(guard);
    }

    // Case 3: PortfolioLevel GARCH(1,1) analytic marginal_im vs Dual dIM/dDelta_i parity.
    let d_pos = [
        Dual::<3>::variable(p0[0], 0),
        Dual::<3>::variable(p0[1], 1),
        Dual::<3>::variable(p0[2], 2),
    ];
    let garch_port_rep = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default()
            .with_filter(VolFilterSpec::Garch11 {
                omega: Dual::from_f64(0.5),
                alpha: Dual::from_f64(0.08),
                beta: Dual::from_f64(0.86),
            })
            .with_scaling_mode(FhsScalingMode::PortfolioLevel)
            .with_vol_floor(Some(Dual::from_f64(2.5)))
            .with_vol_floor_smoothing_eps(0.05)
            .with_measure(MarginMeasure::ExpectedShortfall)
            .with_quantile_method(QuantileMethod::HarrellDavis)
            .with_confidence(0.95),
        returns,
    )
    .unwrap()
    .evaluate(&d_pos)
    .unwrap();
    for i in 0..3 {
        assert_close(
            garch_port_rep.marginal_im[i].val,
            garch_port_rep.apc_initial_margin.d[i],
            1e-12,
            1e-12,
            &format!("PortfolioLevel GARCH+smooth_vol_floor marginal_im[{i}] == Dual"),
        );
    }
}

#[test]
fn oracle4b_dual2_second_order_hessians_vs_central_fd() {
    let returns = generate_heteroskedastic_3d(110, 2026_4010);
    let p0 = [120.0_f64, -75.0, 95.0];
    let lam0 = 0.92_f64;

    // 1. PortfolioLevel EWMA HarrellDavis VaR & ES: genuinely NON-ZERO d2IM / (dDelta_i dDelta_j),
    //    d2IM / dlambda^2, and cross partial d2IM / (dDelta_0 dlambda)!
    for &measure in &[MarginMeasure::Var, MarginMeasure::ExpectedShortfall] {
        let eval_f64 = |d0: f64, d1: f64, lam: f64| -> f64 {
            FhsCcpMarginModel::new(
                FhsCcpMarginConfig::default()
                    .with_filter(VolFilterSpec::Ewma {
                        lambda: lam,
                        init_window: 15,
                    })
                    .with_scaling_mode(FhsScalingMode::PortfolioLevel)
                    .with_measure(measure)
                    .with_quantile_method(QuantileMethod::HarrellDavis)
                    .with_confidence(0.95)
                    .with_mpor_days(5.0),
                returns.clone(),
            )
            .unwrap()
            .evaluate(&[d0, d1, p0[2]])
            .unwrap()
            .apc_initial_margin
        };

        let d2_0 = Dual2::<3>::variable(p0[0], 0);
        let d2_1 = Dual2::<3>::variable(p0[1], 1);
        let d2_lam = Dual2::<3>::variable(lam0, 2);
        let rep_d2 = FhsCcpMarginModel::new(
            FhsCcpMarginConfig::default()
                .with_filter(VolFilterSpec::Ewma {
                    lambda: d2_lam,
                    init_window: 15,
                })
                .with_scaling_mode(FhsScalingMode::PortfolioLevel)
                .with_measure(measure)
                .with_quantile_method(QuantileMethod::HarrellDavis)
                .with_confidence(0.95)
                .with_mpor_days(5.0),
            returns.clone(),
        )
        .unwrap()
        .evaluate(&[d2_0, d2_1, Dual2::from_f64(p0[2])])
        .unwrap();

        let h_d = 1e-3;
        let h_l = 1e-4;
        let f_c = eval_f64(p0[0], p0[1], lam0);
        let fd_00 = (eval_f64(p0[0] + h_d, p0[1], lam0) - 2.0 * f_c
            + eval_f64(p0[0] - h_d, p0[1], lam0))
            / (h_d * h_d);
        let fd_11 = (eval_f64(p0[0], p0[1] + h_d, lam0) - 2.0 * f_c
            + eval_f64(p0[0], p0[1] - h_d, lam0))
            / (h_d * h_d);
        let fd_01 = (eval_f64(p0[0] + h_d, p0[1] + h_d, lam0)
            - eval_f64(p0[0] + h_d, p0[1] - h_d, lam0)
            - eval_f64(p0[0] - h_d, p0[1] + h_d, lam0)
            + eval_f64(p0[0] - h_d, p0[1] - h_d, lam0))
            / (4.0 * h_d * h_d);
        let fd_ll = (eval_f64(p0[0], p0[1], lam0 + h_l) - 2.0 * f_c
            + eval_f64(p0[0], p0[1], lam0 - h_l))
            / (h_l * h_l);
        let fd_0l = (eval_f64(p0[0] + h_d, p0[1], lam0 + h_l)
            - eval_f64(p0[0] + h_d, p0[1], lam0 - h_l)
            - eval_f64(p0[0] - h_d, p0[1], lam0 + h_l)
            + eval_f64(p0[0] - h_d, p0[1], lam0 - h_l))
            / (4.0 * h_d * h_l);

        let h_mat = rep_d2.apc_initial_margin.d2;
        assert!(
            h_mat[0][0].abs() > 1e-6 && h_mat[0][1].abs() > 1e-6 && h_mat[2][2].abs() > 1e-3,
            "PortfolioLevel EWMA must have non-trivial Hessian curvature ({measure:?}): {h_mat:?}"
        );
        assert_close(
            h_mat[0][0],
            fd_00,
            1e-4,
            1e-6,
            &format!("Dual2 d2IM/dDelta0^2 ({measure:?})"),
        );
        assert_close(
            h_mat[1][1],
            fd_11,
            1e-4,
            1e-6,
            &format!("Dual2 d2IM/dDelta1^2 ({measure:?})"),
        );
        assert_close(
            h_mat[0][1],
            fd_01,
            1e-4,
            1e-6,
            &format!("Dual2 d2IM/(dDelta0 dDelta1) ({measure:?})"),
        );
        assert_close(
            h_mat[1][0],
            h_mat[0][1],
            1e-13,
            1e-13,
            "Hessian symmetry H[1][0] == H[0][1]",
        );
        assert_close(
            h_mat[2][2],
            fd_ll,
            1e-4,
            1e-5,
            &format!("Dual2 d2IM/dlambda^2 ({measure:?})"),
        );
        assert_close(
            h_mat[0][2],
            fd_0l,
            1e-4,
            1e-5,
            &format!("Dual2 d2IM/(dDelta0 dlambda) ({measure:?})"),
        );
    }

    // 2. FactorLevel + Smooth LookbackFloor right at the floor kink (IM_FHS ~ IM_10Y):
    //    verifies smooth Dual2 Hessian d2IM / (dDelta_i dDelta_j) across the floor transition!
    let base_raw = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default()
            .with_filter(VolFilterSpec::Ewma {
                lambda: lam0,
                init_window: 15,
            })
            .with_scaling_mode(FhsScalingMode::FactorLevel)
            .with_measure(MarginMeasure::ExpectedShortfall)
            .with_quantile_method(QuantileMethod::HarrellDavis)
            .with_confidence(0.95),
        returns.clone(),
    )
    .unwrap()
    .evaluate(&p0)
    .unwrap()
    .raw_initial_margin;

    let raw_lb = generate_heteroskedastic_3d(140, 2026_4011);
    let lb_unscaled = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default()
            .with_filter(VolFilterSpec::Unfiltered)
            .with_measure(MarginMeasure::ExpectedShortfall)
            .with_quantile_method(QuantileMethod::HarrellDavis)
            .with_confidence(0.95),
        raw_lb.clone(),
    )
    .unwrap()
    .evaluate(&p0)
    .unwrap()
    .raw_initial_margin;
    // Scale lookback returns so IM_10Y == IM_FHS right at p0 (sitting directly on the floor kink!).
    let kink_scale = base_raw / lb_unscaled;
    let kink_lookback: Vec<Vec<f64>> = raw_lb
        .into_iter()
        .map(|row| row.into_iter().map(|x| x * kink_scale).collect())
        .collect();

    let eval_kink = |d0: f64, d1: f64| -> f64 {
        FhsCcpMarginModel::new(
            FhsCcpMarginConfig::default()
                .with_filter(VolFilterSpec::Ewma {
                    lambda: lam0,
                    init_window: 15,
                })
                .with_scaling_mode(FhsScalingMode::FactorLevel)
                .with_measure(MarginMeasure::ExpectedShortfall)
                .with_quantile_method(QuantileMethod::HarrellDavis)
                .with_confidence(0.95)
                .with_apc_tool(ApcTool::lookback_floor_smooth(kink_lookback.clone(), 0.05)),
            returns.clone(),
        )
        .unwrap()
        .evaluate(&[d0, d1, p0[2]])
        .unwrap()
        .apc_initial_margin
    };

    let rep_kink_d2 = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default()
            .with_filter(VolFilterSpec::Ewma {
                lambda: Dual2::<2>::from_f64(lam0),
                init_window: 15,
            })
            .with_scaling_mode(FhsScalingMode::FactorLevel)
            .with_measure(MarginMeasure::ExpectedShortfall)
            .with_quantile_method(QuantileMethod::HarrellDavis)
            .with_confidence(0.95)
            .with_apc_tool(ApcTool::lookback_floor_smooth(kink_lookback.clone(), 0.05)),
        returns.clone(),
    )
    .unwrap()
    .evaluate(&[
        Dual2::<2>::variable(p0[0], 0),
        Dual2::<2>::variable(p0[1], 1),
        Dual2::<2>::from_f64(p0[2]),
    ])
    .unwrap();

    let h = 1e-3;
    let fc = eval_kink(p0[0], p0[1]);
    let fd_k00 = (eval_kink(p0[0] + h, p0[1]) - 2.0 * fc + eval_kink(p0[0] - h, p0[1])) / (h * h);
    let fd_k11 = (eval_kink(p0[0], p0[1] + h) - 2.0 * fc + eval_kink(p0[0], p0[1] - h)) / (h * h);
    let fd_k01 = (eval_kink(p0[0] + h, p0[1] + h)
        - eval_kink(p0[0] + h, p0[1] - h)
        - eval_kink(p0[0] - h, p0[1] + h)
        + eval_kink(p0[0] - h, p0[1] - h))
        / (4.0 * h * h);

    let hk = rep_kink_d2.apc_initial_margin.d2;
    assert!(
        hk[0][0].abs() > 1e-5,
        "Smooth LookbackFloor kink must exhibit positive curvature: H[0][0]={}",
        hk[0][0]
    );
    assert_close(hk[0][0], fd_k00, 1e-4, 1e-6, "Smooth floor kink H[0][0]");
    assert_close(hk[1][1], fd_k11, 1e-4, 1e-6, "Smooth floor kink H[1][1]");
    assert_close(hk[0][1], fd_k01, 1e-4, 1e-6, "Smooth floor kink H[0][1]");
}

#[test]
fn oracle4c_validation_guards_and_tape_scope_rollback_on_err_zero_leak() {
    let valid_returns = generate_correlated_gaussian_2d(40, 0.01, 0.015, 0.3, 2026_4020);

    // Exhaustive typed validation checks.
    assert!(matches!(
        FhsCcpMarginModel::new(FhsCcpMarginConfig::<f64>::default(), vec![]),
        Err(FhsMarginError::InsufficientObservations { got: 0, .. })
    ));
    assert!(matches!(
        FhsCcpMarginModel::new(FhsCcpMarginConfig::<f64>::default(), vec![vec![0.01]]),
        Err(FhsMarginError::InsufficientObservations { got: 1, .. })
    ));
    assert!(matches!(
        FhsCcpMarginModel::new(FhsCcpMarginConfig::<f64>::default(), vec![vec![], vec![]]),
        Err(FhsMarginError::EmptyRiskFactors)
    ));
    assert!(matches!(
        FhsCcpMarginModel::new(
            FhsCcpMarginConfig::<f64>::default(),
            vec![vec![0.01, 0.02], vec![0.01]]
        ),
        Err(FhsMarginError::RaggedReturns {
            row: 1,
            expected: 2,
            got: 1
        })
    ));
    assert!(matches!(
        FhsCcpMarginModel::new(
            FhsCcpMarginConfig::<f64>::default(),
            vec![vec![0.01, f64::NAN], vec![0.01, 0.02]]
        ),
        Err(FhsMarginError::NonFiniteValue { .. })
    ));
    for &bad_conf in &[0.0_f64, 1.0, -0.5, 1.05, f64::NAN] {
        assert!(matches!(
            FhsCcpMarginModel::new(
                FhsCcpMarginConfig::<f64>::default().with_confidence(bad_conf),
                valid_returns.clone()
            ),
            Err(FhsMarginError::InvalidConfidence { .. })
        ));
    }
    for &bad_mpor in &[0.0_f64, -1.0, f64::INFINITY, f64::NAN] {
        assert!(matches!(
            FhsCcpMarginModel::new(
                FhsCcpMarginConfig::<f64>::default().with_mpor_days(bad_mpor),
                valid_returns.clone()
            ),
            Err(FhsMarginError::InvalidMpor { .. })
        ));
    }
    for bad_filter in [
        VolFilterSpec::Ewma {
            lambda: 0.0,
            init_window: 10,
        },
        VolFilterSpec::Ewma {
            lambda: 1.01,
            init_window: 10,
        },
        VolFilterSpec::Ewma {
            lambda: 0.94,
            init_window: 0,
        },
        VolFilterSpec::Garch11 {
            omega: 0.0,
            alpha: 0.05,
            beta: 0.90,
        },
        VolFilterSpec::Garch11 {
            omega: 1e-5,
            alpha: -0.01,
            beta: 0.90,
        },
        VolFilterSpec::Garch11 {
            omega: 1e-5,
            alpha: 0.10,
            beta: 0.90,
        },
    ] {
        assert!(matches!(
            FhsCcpMarginModel::new(
                FhsCcpMarginConfig::default().with_filter(bad_filter),
                valid_returns.clone()
            ),
            Err(FhsMarginError::InvalidFilterSpec { .. })
        ));
    }
    assert!(matches!(
        FhsCcpMarginModel::new(
            FhsCcpMarginConfig::default().with_vol_floor(Some(-1e-4)),
            valid_returns.clone()
        ),
        Err(FhsMarginError::InvalidFilterSpec { .. })
    ));
    assert!(matches!(
        FhsCcpMarginModel::new(
            FhsCcpMarginConfig::default().with_apc_tool(ApcTool::margin_buffer(-0.05)),
            valid_returns.clone()
        ),
        Err(FhsMarginError::InvalidApcSpec { .. })
    ));
    assert!(matches!(
        FhsCcpMarginModel::new(
            FhsCcpMarginConfig::default()
                .with_apc_tool(ApcTool::stressed_weight(1.2, valid_returns.clone())),
            valid_returns.clone()
        ),
        Err(FhsMarginError::InvalidApcSpec { .. })
    ));
    assert!(matches!(
        FhsCcpMarginModel::new(
            FhsCcpMarginConfig::<f64>::default()
                .with_apc_tool(ApcTool::lookback_floor_smooth(valid_returns.clone(), 1.0)),
            valid_returns.clone()
        ),
        Err(FhsMarginError::InvalidApcSpec { .. })
    ));

    // Reject non-finite Dual derivative lane even when primal is finite.
    let bad_dual_pos = [
        Dual::<1> {
            val: 100.0,
            d: [f64::NAN],
        },
        Dual::<1>::from_f64(50.0),
    ];
    let dual_model =
        FhsCcpMarginModel::new(FhsCcpMarginConfig::default(), valid_returns.clone()).unwrap();
    assert!(matches!(
        dual_model.evaluate(&bad_dual_pos),
        Err(FhsMarginError::NonFiniteValue { .. })
    ));

    // Zero-variance guard: fails with ZeroFilteredVolatility when vol_floor = None, succeeds with vol_floor > 0.
    let mut zero_factor1_rets = valid_returns.clone();
    for row in &mut zero_factor1_rets {
        row[1] = 0.0;
    }
    let zero_model =
        FhsCcpMarginModel::new(FhsCcpMarginConfig::default(), zero_factor1_rets.clone()).unwrap();
    assert!(matches!(
        zero_model.evaluate(&[100.0, 50.0]),
        Err(FhsMarginError::ZeroFilteredVolatility { .. })
    ));
    let floored_zero_model = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default().with_vol_floor(Some(0.01)),
        zero_factor1_rets.clone(),
    )
    .unwrap();
    assert!(floored_zero_model.evaluate(&[100.0, 50.0]).is_ok());

    // TapeScope::rollback_on_err zero-leak verification across early AND mid-computation error paths!
    let guard = TapeScope::guard();
    let (t_lam, t_pos0, t_pos1, t_a, t_b) = TapeScope::with_active(|t| {
        (
            t.input(0.94),
            t.input(100.0),
            t.input(50.0),
            t.input(10.0),
            t.input(12.0),
        )
    });
    let snap = TapeScope::with_active(|t| t.len());

    // 1. Mid-computation error in evaluate() & filter_factor_volatilities():
    //    factor 0 filters non-zero returns (recording hundreds of tape ops!), then factor 1 hits ZeroFilteredVolatility.
    let tape_zero_model = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default().with_filter(VolFilterSpec::Ewma {
            lambda: t_lam,
            init_window: 10,
        }),
        zero_factor1_rets,
    )
    .unwrap();
    assert!(matches!(
        tape_zero_model.evaluate(&[t_pos0, t_pos1]),
        Err(FhsMarginError::ZeroFilteredVolatility { .. })
    ));
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        snap,
        "evaluate() mid-computation ZeroFilteredVolatility leaked tape ops"
    );

    assert!(matches!(
        tape_zero_model.filter_factor_volatilities(),
        Err(FhsMarginError::ZeroFilteredVolatility { .. })
    ));
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        snap,
        "filter_factor_volatilities() mid-computation error leaked tape ops"
    );

    // 2. Mid-path error in margin_path(): windows 0..10 succeed and record tape ops, then a zero block hits ZeroFilteredVolatility!
    let mut path_zero_tail = valid_returns.clone();
    for row in &mut path_zero_tail[25..40] {
        row[0] = 0.0;
        row[1] = 0.0;
    }
    let tape_path_model = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default().with_filter(VolFilterSpec::Ewma {
            lambda: t_lam,
            init_window: 10,
        }),
        path_zero_tail,
    )
    .unwrap();
    assert!(matches!(
        tape_path_model.margin_path(&[t_pos0, t_pos1], 15),
        Err(FhsMarginError::ZeroFilteredVolatility { .. })
    ));
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        snap,
        "margin_path() mid-path ZeroFilteredVolatility leaked tape ops"
    );

    // 3. InvalidWindow, DimensionMismatch, new() error, filter_variance_series error, smooth_homogeneous_max error.
    assert!(matches!(
        tape_path_model.margin_path(&[t_pos0, t_pos1], 1),
        Err(FhsMarginError::InvalidWindow { .. })
    ));
    assert!(matches!(
        tape_path_model.evaluate(&[t_pos0]),
        Err(FhsMarginError::DimensionMismatch {
            expected: 2,
            got: 1
        })
    ));
    assert!(matches!(
        FhsCcpMarginModel::new(
            FhsCcpMarginConfig::default().with_filter(VolFilterSpec::Ewma {
                lambda: t_lam,
                init_window: 0
            }),
            valid_returns
        ),
        Err(FhsMarginError::InvalidFilterSpec { .. })
    ));
    assert!(matches!(
        filter_variance_series(
            &[TapeVar::zero(), TapeVar::zero(), t_pos0],
            &VolFilterSpec::Ewma {
                lambda: t_lam,
                init_window: 2
            },
            GarchInitMode::UnconditionalVariance,
            None,
            0.0,
        ),
        Err(FhsMarginError::ZeroFilteredVolatility { .. })
    ));
    assert!(matches!(
        smooth_homogeneous_max(t_a, t_b, -0.01),
        Err(FhsMarginError::InvalidApcSpec { .. })
    ));
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        snap,
        "All fallible <T: Real> error branches must leave zero leaked tape ops"
    );
    drop(guard);
}

#[test]
fn oracle4d_margin_path_ad_garch_hessian_lambda_one_deriv_and_boundaries() {
    let returns = generate_heteroskedastic_3d(80, 2026_4030);
    let stressed = generate_heteroskedastic_3d(40, 2026_4031)
        .into_iter()
        .map(|row| row.into_iter().map(|x| x * 1.8).collect())
        .collect::<Vec<_>>();
    let p0 = [110.0_f64, -65.0, 85.0];

    // 1. Exact lambda = 1.0 left-hand derivative in Dual and TapeVar vs backward FD.
    let eval_lam = |lam: f64| -> f64 {
        FhsCcpMarginModel::new(
            FhsCcpMarginConfig::default()
                .with_filter(VolFilterSpec::Ewma {
                    lambda: lam,
                    init_window: 15,
                })
                .with_measure(MarginMeasure::ExpectedShortfall)
                .with_quantile_method(QuantileMethod::HarrellDavis)
                .with_confidence(0.95),
            returns.clone(),
        )
        .unwrap()
        .evaluate(&p0)
        .unwrap()
        .apc_initial_margin
    };
    let h_back = 1e-7;
    // Second-order 3-point backward finite difference for the left-hand derivative at lambda = 1.
    let fd_lam1 = (3.0 * eval_lam(1.0) - 4.0 * eval_lam(1.0 - h_back)
        + eval_lam(1.0 - 2.0 * h_back))
        / (2.0 * h_back);
    let d_lam1 = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default()
            .with_filter(VolFilterSpec::Ewma {
                lambda: Dual::<1>::variable(1.0, 0),
                init_window: 15,
            })
            .with_measure(MarginMeasure::ExpectedShortfall)
            .with_quantile_method(QuantileMethod::HarrellDavis)
            .with_confidence(0.95),
        returns.clone(),
    )
    .unwrap()
    .evaluate(&p0.map(Dual::<1>::from_f64))
    .unwrap();
    assert_close(
        d_lam1.apc_initial_margin.d[0],
        fd_lam1,
        1e-7,
        1e-7,
        "EWMA lambda=1.0 left-hand derivative Dual vs 2nd-order backward FD",
    );
    let guard_lam1 = TapeScope::guard();
    let t_lam1 = TapeScope::with_active(|t| t.input(1.0));
    let t_rep1 = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default()
            .with_filter(VolFilterSpec::Ewma {
                lambda: t_lam1,
                init_window: 15,
            })
            .with_measure(MarginMeasure::ExpectedShortfall)
            .with_quantile_method(QuantileMethod::HarrellDavis)
            .with_confidence(0.95),
        returns.clone(),
    )
    .unwrap()
    .evaluate(&p0.map(TapeVar::from_f64))
    .unwrap();
    let adj_lam1 = TapeScope::gradient_from(t_rep1.apc_initial_margin);
    assert_close(
        adj_lam1.gradient(t_lam1),
        d_lam1.apc_initial_margin.d[0],
        1e-12,
        1e-12,
        "EWMA lambda=1.0 left-hand derivative TapeVar vs Dual",
    );
    drop(guard_lam1);

    // 2. Dual2 Hessian on GARCH(1,1) (alpha, beta) vs central FD.
    let om0 = 2.0e-5_f64;
    let al0 = 0.08_f64;
    let be0 = 0.84_f64;
    let eval_g2 = |al: f64, be: f64| -> f64 {
        FhsCcpMarginModel::new(
            FhsCcpMarginConfig::default()
                .with_filter(VolFilterSpec::Garch11 {
                    omega: om0,
                    alpha: al,
                    beta: be,
                })
                .with_measure(MarginMeasure::ExpectedShortfall)
                .with_quantile_method(QuantileMethod::HarrellDavis)
                .with_confidence(0.95),
            returns.clone(),
        )
        .unwrap()
        .evaluate(&p0)
        .unwrap()
        .apc_initial_margin
    };
    let rep_g2 = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default()
            .with_filter(VolFilterSpec::Garch11 {
                omega: Dual2::<2>::from_f64(om0),
                alpha: Dual2::<2>::variable(al0, 0),
                beta: Dual2::<2>::variable(be0, 1),
            })
            .with_measure(MarginMeasure::ExpectedShortfall)
            .with_quantile_method(QuantileMethod::HarrellDavis)
            .with_confidence(0.95),
        returns.clone(),
    )
    .unwrap()
    .evaluate(&p0.map(Dual2::<2>::from_f64))
    .unwrap();

    let h = 1e-4;
    let fc = eval_g2(al0, be0);
    let fd_aa = (eval_g2(al0 + h, be0) - 2.0 * fc + eval_g2(al0 - h, be0)) / (h * h);
    let fd_bb = (eval_g2(al0, be0 + h) - 2.0 * fc + eval_g2(al0, be0 - h)) / (h * h);
    let fd_ab = (eval_g2(al0 + h, be0 + h) - eval_g2(al0 + h, be0 - h) - eval_g2(al0 - h, be0 + h)
        + eval_g2(al0 - h, be0 - h))
        / (4.0 * h * h);
    let hg = rep_g2.apc_initial_margin.d2;
    assert_close(hg[0][0], fd_aa, 1e-4, 1e-5, "GARCH Dual2 d2IM/dalpha^2");
    assert_close(hg[1][1], fd_bb, 1e-4, 1e-5, "GARCH Dual2 d2IM/dbeta^2");
    assert_close(
        hg[0][1],
        fd_ab,
        1e-4,
        1e-5,
        "GARCH Dual2 d2IM/(dalpha dbeta)",
    );

    // 3. GARCH(1,1) extreme scale safety (returns * c, omega * c^2 at c = 1e-140 and 1e+140).
    let base_garch = eval_g2(al0, be0);
    for &c in &[1e-140_f64, 1e140] {
        let scaled_rets: Vec<Vec<f64>> = returns
            .iter()
            .map(|row| row.iter().map(|&x| x * c).collect())
            .collect();
        let sc_rep = FhsCcpMarginModel::new(
            FhsCcpMarginConfig::default()
                .with_filter(VolFilterSpec::Garch11 {
                    omega: om0 * c * c,
                    alpha: al0,
                    beta: be0,
                })
                .with_measure(MarginMeasure::ExpectedShortfall)
                .with_quantile_method(QuantileMethod::HarrellDavis)
                .with_confidence(0.95),
            scaled_rets,
        )
        .unwrap()
        .evaluate(&p0)
        .unwrap();
        assert_close(
            sc_rep.apc_initial_margin,
            base_garch * c,
            1e-12,
            0.0,
            &format!("GARCH scale safety c={c:e}"),
        );
    }

    // 4. Rolling margin_path AD parity (Dual vs TapeVar vs FD) under StressedWeight and MarginBuffer.
    let window = 50usize;
    let ws0 = 0.25_f64;
    let eval_path_sw = |d0: f64, ws: f64| -> f64 {
        let rep = FhsCcpMarginModel::new(
            FhsCcpMarginConfig::default()
                .with_filter(VolFilterSpec::Ewma {
                    lambda: 0.94,
                    init_window: 10,
                })
                .with_measure(MarginMeasure::ExpectedShortfall)
                .with_quantile_method(QuantileMethod::HarrellDavis)
                .with_confidence(0.95)
                .with_apc_tool(ApcTool::stressed_weight(ws, stressed.clone())),
            returns.clone(),
        )
        .unwrap()
        .margin_path(&[d0, p0[1], p0[2]], window)
        .unwrap();
        *rep.apc_margins.last().unwrap()
    };
    let path_d = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default()
            .with_filter(VolFilterSpec::Ewma {
                lambda: Dual::<2>::from_f64(0.94),
                init_window: 10,
            })
            .with_measure(MarginMeasure::ExpectedShortfall)
            .with_quantile_method(QuantileMethod::HarrellDavis)
            .with_confidence(0.95)
            .with_apc_tool(ApcTool::stressed_weight(
                Dual::<2>::variable(ws0, 1),
                stressed.clone(),
            )),
        returns.clone(),
    )
    .unwrap()
    .margin_path(
        &[
            Dual::<2>::variable(p0[0], 0),
            Dual::<2>::from_f64(p0[1]),
            Dual::<2>::from_f64(p0[2]),
        ],
        window,
    )
    .unwrap();
    let last_d = *path_d.apc_margins.last().unwrap();
    let fd_path_d0 = (eval_path_sw(p0[0] + 1e-5, ws0) - eval_path_sw(p0[0] - 1e-5, ws0)) / 2e-5;
    let fd_path_ws = (eval_path_sw(p0[0], ws0 + 1e-6) - eval_path_sw(p0[0], ws0 - 1e-6)) / 2e-6;
    assert_close(
        last_d.d[0],
        fd_path_d0,
        1e-6,
        1e-7,
        "margin_path Dual d/dDelta0",
    );
    assert_close(
        last_d.d[1],
        fd_path_ws,
        1e-6,
        1e-7,
        "margin_path Dual d/dw_s",
    );

    let guard = TapeScope::guard();
    let (t_d0, t_ws) = TapeScope::with_active(|t| (t.input(p0[0]), t.input(ws0)));
    let path_t = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default()
            .with_filter(VolFilterSpec::Ewma {
                lambda: TapeVar::from_f64(0.94),
                init_window: 10,
            })
            .with_measure(MarginMeasure::ExpectedShortfall)
            .with_quantile_method(QuantileMethod::HarrellDavis)
            .with_confidence(0.95)
            .with_apc_tool(ApcTool::stressed_weight(t_ws, stressed.clone())),
        returns.clone(),
    )
    .unwrap()
    .margin_path(
        &[t_d0, TapeVar::from_f64(p0[1]), TapeVar::from_f64(p0[2])],
        window,
    )
    .unwrap();
    let adj_path = TapeScope::gradient_from(*path_t.apc_margins.last().unwrap());
    assert_close(
        adj_path.gradient(t_d0),
        last_d.d[0],
        1e-12,
        1e-12,
        "margin_path TapeVar vs Dual d/dDelta0",
    );
    assert_close(
        adj_path.gradient(t_ws),
        last_d.d[1],
        1e-12,
        1e-12,
        "margin_path TapeVar vs Dual d/dw_s",
    );
    drop(guard);

    // 5. Boundary APC checks: stressed_weight = 0.0 / 1.0, buffer_fraction = 0.0, exact floor tie.
    let raw_rep = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default().with_confidence(0.95),
        returns.clone(),
    )
    .unwrap()
    .evaluate(&p0)
    .unwrap();
    let sw0 = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default()
            .with_confidence(0.95)
            .with_apc_tool(ApcTool::stressed_weight(0.0, stressed.clone())),
        returns.clone(),
    )
    .unwrap()
    .evaluate(&p0)
    .unwrap();
    let sw1 = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default()
            .with_confidence(0.95)
            .with_apc_tool(ApcTool::stressed_weight(1.0, stressed.clone())),
        returns.clone(),
    )
    .unwrap()
    .evaluate(&p0)
    .unwrap();
    let buf0 = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default()
            .with_confidence(0.95)
            .with_apc_tool(ApcTool::margin_buffer(0.0)),
        returns.clone(),
    )
    .unwrap()
    .evaluate(&p0)
    .unwrap();
    assert_close(
        sw0.apc_initial_margin,
        raw_rep.raw_initial_margin,
        1e-14,
        1e-14,
        "ws=0",
    );
    assert_close(
        sw1.apc_initial_margin,
        sw1.stressed_or_floor_margin.unwrap(),
        1e-14,
        1e-14,
        "ws=1",
    );
    assert_close(
        buf0.apc_initial_margin,
        raw_rep.raw_initial_margin,
        1e-14,
        1e-14,
        "b=0",
    );

    // Exact LookbackFloor tie (eps = 0.0): canonical symmetric subgradient 0.5 * (dLive + dFloor).
    let tie_rep = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default()
            .with_filter(VolFilterSpec::Unfiltered)
            .with_confidence(0.95)
            .with_apc_tool(ApcTool::lookback_floor(returns.clone())),
        returns,
    )
    .unwrap()
    .evaluate(&[
        Dual::<1>::variable(p0[0], 0),
        Dual::<1>::from_f64(p0[1]),
        Dual::<1>::from_f64(p0[2]),
    ])
    .unwrap();
    assert_close(
        tie_rep.marginal_im[0].val,
        tie_rep.apc_initial_margin.d[0],
        1e-13,
        1e-13,
        "Exact LookbackFloor tie canonical subgradient",
    );
    let tie_euler_sum: f64 = tie_rep.euler_allocations.iter().map(|x| x.val).sum();
    assert_close(
        tie_euler_sum,
        tie_rep.apc_initial_margin.val,
        1e-13,
        1e-13,
        "Exact LookbackFloor tie Euler additivity",
    );
}

// ===========================================================================
// Oracle 5: Edge-Case Invariants, Scale Decoupling, Output Guards & Tail Weights
// ===========================================================================

#[test]
fn oracle5_large_mpor_margin_path_and_hd_es_extreme_upper_confidence() {
    let returns = generate_correlated_gaussian_2d(40, 0.01, 0.015, 0.35, 2026_5001);
    let pos = [100.0_f64, 50.0];

    // Large finite MPOR horizons exceeding sample length and usize::MAX must return empty
    // realized backtest losses without integer-overflow panics in release mode.
    for &huge_mpor in &[1e25_f64, (2.0_f64).powi(64), 40.0, 40.5] {
        let model = FhsCcpMarginModel::new(
            FhsCcpMarginConfig::default().with_mpor_days(huge_mpor),
            returns.clone(),
        )
        .unwrap();
        let path = model.margin_path(&pos, 10).unwrap();
        assert!(
            path.realized_mpor_losses.is_empty(),
            "mpor_days={huge_mpor:e} must produce empty realized_mpor_losses"
        );
        assert_eq!(path.procyclicality.backtest_observations, 0);
        assert_eq!(path.apc_margins.len(), returns.len() - 10 + 1);
        assert!(path.apc_margins.iter().all(|x| x.is_finite()));
    }

    // Harrell-Davis ES & VaR weights at confidence = 1.0_f64.next_down() (1 - 2^-53).
    let alpha_max = 1.0_f64.next_down();
    for &n in &[2usize, 10, 100] {
        let w_es = harrell_davis_es_weights(n, alpha_max).unwrap();
        let w_var = harrell_davis_var_weights(n, alpha_max).unwrap();
        assert_eq!(w_es.len(), n);
        let sum_es: f64 = w_es.iter().sum();
        assert_close(
            sum_es,
            1.0,
            1e-13,
            1e-14,
            &format!("HD ES weight sum at next_down(1.0), n={n}"),
        );
        assert!(w_es.iter().all(|&x| x.is_finite() && x >= 0.0));
        for pair in w_es.windows(2) {
            assert!(pair[1] >= pair[0], "HD ES weights must be non-decreasing");
        }
        // First-order stochastic dominance: upper tail mass of ES >= VaR.
        let mut tail_es = 0.0;
        let mut tail_var = 0.0;
        for k in (0..n).rev() {
            tail_es += w_es[k];
            tail_var += w_var[k];
            assert!(
                tail_es + 1e-12 >= tail_var,
                "ES must stochastically dominate VaR at n={n}, k={k}"
            );
        }
        assert!(w_es[n - 1] > 0.999);
    }
}

#[test]
fn oracle5b_portfolio_level_homogeneity_euler_additivity_and_zero_positions() {
    let returns = generate_heteroskedastic_3d(120, 2026_5002);
    let p0 = [120.0_f64, -75.0, 95.0];

    let specs: Vec<(&str, FhsCcpMarginConfig<f64>)> = vec![
        (
            "PortfolioLevel_EWMA_VolFloor",
            FhsCcpMarginConfig::default()
                .with_filter(VolFilterSpec::Ewma {
                    lambda: 0.94,
                    init_window: 20,
                })
                .with_scaling_mode(FhsScalingMode::PortfolioLevel)
                .with_vol_floor(Some(2.5))
                .with_measure(MarginMeasure::ExpectedShortfall)
                .with_quantile_method(QuantileMethod::HarrellDavis),
        ),
        (
            "PortfolioLevel_EWMA_SmoothVolFloor",
            FhsCcpMarginConfig::default()
                .with_filter(VolFilterSpec::Ewma {
                    lambda: 0.94,
                    init_window: 20,
                })
                .with_scaling_mode(FhsScalingMode::PortfolioLevel)
                .with_vol_floor(Some(0.02))
                .with_vol_floor_smoothing_eps(0.05)
                .with_measure(MarginMeasure::ExpectedShortfall)
                .with_quantile_method(QuantileMethod::HarrellDavis),
        ),
        (
            "PortfolioLevel_GARCH_VolFloor",
            FhsCcpMarginConfig::default()
                .with_filter(VolFilterSpec::Garch11 {
                    omega: 0.5,
                    alpha: 0.08,
                    beta: 0.86,
                })
                .with_scaling_mode(FhsScalingMode::PortfolioLevel)
                .with_vol_floor(Some(2.5))
                .with_vol_floor_smoothing_eps(0.05)
                .with_measure(MarginMeasure::ExpectedShortfall)
                .with_quantile_method(QuantileMethod::HarrellDavis)
                .with_confidence(0.95),
        ),
        (
            "PortfolioLevel_GARCH_SampleInit",
            FhsCcpMarginConfig::default()
                .with_filter(VolFilterSpec::Garch11 {
                    omega: 2.0e-5,
                    alpha: 0.08,
                    beta: 0.86,
                })
                .with_garch_init_mode(GarchInitMode::SampleVariance { init_window: 15 })
                .with_scaling_mode(FhsScalingMode::PortfolioLevel)
                .with_vol_floor(Some(0.025))
                .with_measure(MarginMeasure::ExpectedShortfall)
                .with_quantile_method(QuantileMethod::HarrellDavis),
        ),
        (
            "PortfolioLevel_EWMA_Default",
            FhsCcpMarginConfig::default().with_scaling_mode(FhsScalingMode::PortfolioLevel),
        ),
    ];

    for (name, cfg) in specs {
        let model = FhsCcpMarginModel::new(cfg, returns.clone()).unwrap();
        let rep1 = model.evaluate(&p0).unwrap();
        let euler_sum: f64 = rep1.euler_allocations.iter().sum();
        assert_close(
            euler_sum,
            rep1.apc_initial_margin,
            1e-12,
            1e-12,
            &format!("{name}: exact Euler additivity"),
        );

        for &c in &[1e-12_f64, 1.0, 10.0, 1e-120, 1e120] {
            let scaled = [p0[0] * c, p0[1] * c, p0[2] * c];
            let rep_c = model.evaluate(&scaled).unwrap();
            assert_close(
                rep_c.apc_initial_margin,
                c * rep1.apc_initial_margin,
                1e-12,
                0.0,
                &format!("{name}: degree-1 homogeneity c={c:e}"),
            );
            let sum_c: f64 = rep_c.euler_allocations.iter().sum();
            assert_close(
                sum_c,
                rep_c.apc_initial_margin,
                1e-12,
                0.0,
                &format!("{name}: Euler additivity at c={c:e}"),
            );
        }

        // Zero positions must return Ok(0.0) continuously matching c -> 0+ limit.
        let rep_zero = model.evaluate(&[0.0, 0.0, 0.0]).unwrap();
        assert_close(
            rep_zero.apc_initial_margin,
            0.0,
            1e-15,
            1e-15,
            &format!("{name}: zero positions margin == 0"),
        );
        for &alloc in &rep_zero.euler_allocations {
            assert_close(alloc, 0.0, 1e-15, 1e-15, "zero position Euler allocation");
        }
        assert!(rep_zero.marginal_im.iter().all(|x| x.is_finite()));
    }

    // Identically zero portfolio loss series with non-zero positions (perfectly hedged factor)
    // must also succeed with zero margin in PortfolioLevel mode.
    let mut zero_col0 = returns.clone();
    for row in &mut zero_col0 {
        row[0] = 0.0;
    }
    let hedged_rep = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default().with_scaling_mode(FhsScalingMode::PortfolioLevel),
        zero_col0,
    )
    .unwrap()
    .evaluate(&[100.0, 0.0, 0.0])
    .unwrap();
    assert_close(
        hedged_rep.apc_initial_margin,
        0.0,
        1e-15,
        1e-15,
        "hedged zero-loss IM",
    );

    // Verify Dual dIM/dDelta_i == analytic marginal_im for PortfolioLevel EWMA + binding vol_floor.
    let d_pos = [
        Dual::<3>::variable(p0[0], 0),
        Dual::<3>::variable(p0[1], 1),
        Dual::<3>::variable(p0[2], 2),
    ];
    let rep_d = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default()
            .with_filter(VolFilterSpec::Ewma {
                lambda: Dual::from_f64(0.94),
                init_window: 20,
            })
            .with_scaling_mode(FhsScalingMode::PortfolioLevel)
            .with_vol_floor(Some(Dual::from_f64(2.5)))
            .with_measure(MarginMeasure::ExpectedShortfall)
            .with_quantile_method(QuantileMethod::HarrellDavis),
        returns,
    )
    .unwrap()
    .evaluate(&d_pos)
    .unwrap();
    for i in 0..3 {
        assert_close(
            rep_d.marginal_im[i].val,
            rep_d.apc_initial_margin.d[i],
            1e-12,
            1e-12,
            &format!("PortfolioLevel EWMA+vol_floor marginal_im[{i}] == Dual"),
        );
    }
    let sum_d: f64 = rep_d.euler_allocations.iter().map(|x| x.val).sum();
    assert_close(
        sum_d,
        rep_d.apc_initial_margin.val,
        1e-12,
        1e-12,
        "PortfolioLevel EWMA+vol_floor Euler additivity in Dual",
    );
}

#[test]
fn zero_shocks_update_garch_variance_and_hedged_portfolio_sensitivities() {
    let c = Dual2::<1>::from_value;
    let filter = VolFilterSpec::Garch11 {
        omega: c(0.1),
        alpha: c(0.3),
        beta: c(0.6),
    };
    // v0 = 1. Each observed zero gives v_next = 0.1 + 0.6 v.
    let returns = [Dual2::variable(0., 0), c(0.), c(0.)];
    let series = filter_variance_series(
        &returns,
        &filter,
        GarchInitMode::UnconditionalVariance,
        None,
        0.,
    )
    .unwrap();
    let sigma = 0.412_f64.sqrt();
    for (vol, v) in series.historical_vols.iter().zip([1., 0.7, 0.52]) {
        assert_close(vol.val * vol.val, v, 1e-14, 0., "conditional variance");
    }
    assert_close(series.forecast_vol.val, sigma, 1e-14, 0., "forecast");
    assert_close(
        series.scaled_series[0].d1[0],
        sigma,
        1e-14,
        0.,
        "scaled shock",
    );
    assert_close(
        series.forecast_vol.d2[0][0],
        0.3 * 0.6_f64.powi(2) / sigma,
        1e-14,
        0.,
        "forecast convexity",
    );
    assert!(matches!(
        filter_variance_series(
            &returns,
            &filter,
            GarchInitMode::SampleVariance { init_window: 2 },
            None,
            0.,
        ),
        Err(FhsMarginError::ZeroFilteredVolatility { .. })
    ));

    // With nonzero positions the unit portfolio exists. All three losses tie, so
    // the first observation receives one third of the symmetric derivative.
    let model = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default()
            .with_filter(filter)
            .with_scaling_mode(FhsScalingMode::PortfolioLevel)
            .with_mpor_days(1.),
        vec![vec![-3., -3.], vec![0., 0.], vec![0., 0.]],
    )
    .unwrap();
    let report = model.evaluate(&[Dual2::variable(1., 0), c(-1.)]).unwrap();
    assert_eq!(report.raw_initial_margin.val, 0.);
    assert_close(
        report.forecast_volatilities[0].val,
        sigma,
        1e-14,
        0.,
        "hedged forecast",
    );
    assert_close(
        report.marginal_im[0].val,
        sigma,
        1e-14,
        0.,
        "hedged marginal",
    );
    assert_close(
        report.raw_initial_margin.d1[0],
        sigma,
        1e-14,
        0.,
        "hedged delta",
    );
}

#[test]
fn oracle5c_variance_filter_scale_decoupling_and_zero_variance_consistency() {
    let base_rets = generate_correlated_gaussian_2d(100, 0.01, 0.012, 0.4, 2026_5003);
    let base_1d: Vec<Vec<f64>> = base_rets.iter().map(|r| vec![r[0]]).collect();

    // 1. EWMA return scale decoupled from large vol_floor: r_scale = 1e-161, vol_floor = 10.0
    //    must agree to 12+ digits with r_scale = 1.0, vol_floor = 10.0 (forecast-only floor).
    let ref_im = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default()
            .with_filter(VolFilterSpec::Ewma {
                lambda: 0.94,
                init_window: 20,
            })
            .with_vol_floor(Some(10.0)),
        base_1d.clone(),
    )
    .unwrap()
    .evaluate(&[100.0])
    .unwrap()
    .apc_initial_margin;

    for &(r_scale, vf) in &[(1e-161_f64, 10.0_f64), (1e-150, 1e10)] {
        let scaled_1d: Vec<Vec<f64>> = base_1d.iter().map(|r| vec![r[0] * r_scale]).collect();
        let im = FhsCcpMarginModel::new(
            FhsCcpMarginConfig::default()
                .with_filter(VolFilterSpec::Ewma {
                    lambda: 0.94,
                    init_window: 20,
                })
                .with_vol_floor(Some(vf)),
            scaled_1d,
        )
        .unwrap()
        .evaluate(&[100.0])
        .unwrap()
        .apc_initial_margin;
        let expected = ref_im * (vf / 10.0);
        assert_close(
            im,
            expected,
            1e-12,
            0.0,
            &format!("EWMA decoupled scale r_scale={r_scale:e}, vol_floor={vf:e}"),
        );
    }

    // 2. GARCH(1,1) with alpha = 0 and small omega on 1e150 returns must not underflow omega_hat
    //    and must match exact unfiltered plain-HS margin.
    let huge_1d: Vec<Vec<f64>> = base_1d.iter().map(|r| vec![r[0] * 1e150]).collect();
    let plain_huge = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default().with_filter(VolFilterSpec::Unfiltered),
        huge_1d.clone(),
    )
    .unwrap()
    .evaluate(&[100.0])
    .unwrap()
    .apc_initial_margin;
    let garch_alpha0 = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default().with_filter(VolFilterSpec::Garch11 {
            omega: 1e-30,
            alpha: 0.0,
            beta: 0.9,
        }),
        huge_1d,
    )
    .unwrap()
    .evaluate(&[100.0])
    .unwrap()
    .apc_initial_margin;
    assert_close(
        garch_alpha0,
        plain_huge,
        1e-12,
        0.0,
        "Garch11(omega=1e-30, alpha=0, beta=0.9) on 1e150 returns == exact plain HS",
    );

    // 3. Calm 20-day [0..0] followed by nonzero shocks with forecast-only vol_floor returns
    //    ZeroFilteredVolatility consistently (matching the 1/eps0 -> inf blowup as eps0 -> 0+).
    let mut calm_then_shock = vec![vec![0.0_f64]; 20];
    calm_then_shock.extend([
        vec![-0.02],
        vec![0.01],
        vec![-0.015],
        vec![0.005],
        vec![-0.01],
    ]);
    let calm_res = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default()
            .with_filter(VolFilterSpec::Ewma {
                lambda: 0.94,
                init_window: 20,
            })
            .with_vol_floor(Some(0.01)),
        calm_then_shock,
    )
    .unwrap()
    .evaluate(&[100.0]);
    assert!(matches!(
        calm_res,
        Err(FhsMarginError::ZeroFilteredVolatility { .. })
    ));

    // Identically zero return series with positive vol_floor still succeeds cleanly at 0.0.
    let all_zero = vec![vec![0.0_f64]; 25];
    let zero_rep = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default()
            .with_filter(VolFilterSpec::Ewma {
                lambda: 0.94,
                init_window: 20,
            })
            .with_vol_floor(Some(0.01)),
        all_zero,
    )
    .unwrap()
    .evaluate(&[100.0])
    .unwrap();
    assert_close(
        zero_rep.apc_initial_margin,
        0.0,
        1e-15,
        1e-15,
        "all-zero floored IM",
    );
}

#[test]
fn oracle5d_non_finite_output_guards_and_tape_rollback() {
    // 1. Primal overflow in evaluate() -> Err(NumericalFailure).
    let huge_rets = vec![vec![-1e150_f64, -0.5e150]; 3];
    let huge_model = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default()
            .with_filter(VolFilterSpec::Unfiltered)
            .with_mpor_days(25.0),
        huge_rets.clone(),
    )
    .unwrap();
    assert!(matches!(
        huge_model.evaluate(&[1e158, 0.0]),
        Err(FhsMarginError::NumericalFailure { .. })
    ));
    assert!(matches!(
        huge_model.margin_path(&[1e158, 0.0], 2),
        Err(FhsMarginError::NumericalFailure { .. })
    ));

    // 2. True derivative overflow in evaluate and margin_path.
    let normal_rets = generate_correlated_gaussian_2d(20, 0.01, 0.012, 0.3, 2026_5004);
    let dual_huge_pos = [
        Dual::<1> {
            val: 100.0,
            d: [1e308],
        },
        Dual::<1>::from_f64(50.0),
    ];
    let dual_model = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default().with_mpor_days(50_000.0),
        normal_rets,
    )
    .unwrap();
    assert!(matches!(
        dual_model.evaluate(&dual_huge_pos),
        Err(FhsMarginError::NumericalFailure { .. })
    ));
    assert!(matches!(
        dual_model.margin_path(&dual_huge_pos, 10),
        Err(FhsMarginError::NumericalFailure { .. })
    ));
    // On the positive diagonal h(a,a) = (1 + eps) * a.
    let move_both = |seed| {
        let a = Dual::<1> { val: 1., d: [seed] };
        smooth_homogeneous_max(a, a, 0.5)
    };
    let finite = move_both(1e308).unwrap();
    assert_eq!(finite.val, 1.5);
    assert_eq!(finite.d, [1.5e308]);
    assert!(matches!(
        move_both(f64::MAX),
        Err(FhsMarginError::NumericalFailure { .. })
    ));

    // 3. TapeScope::rollback_on_err leaks 0 ops on NumericalFailure in evaluate, margin_path,
    //    and smooth_homogeneous_max.
    let guard = TapeScope::guard();
    let (t_huge, t_zero) = TapeScope::with_active(|t| (t.input(1e158), t.input(0.0)));
    let snap = TapeScope::with_active(|t| t.len());
    let tape_model = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default()
            .with_filter(VolFilterSpec::Unfiltered)
            .with_mpor_days(25.0),
        huge_rets,
    )
    .unwrap();
    assert!(matches!(
        tape_model.evaluate(&[t_huge, t_zero]),
        Err(FhsMarginError::NumericalFailure { .. })
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);
    assert!(matches!(
        tape_model.margin_path(&[t_huge, t_zero], 2),
        Err(FhsMarginError::NumericalFailure { .. })
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);
    let t_max = TapeScope::with_active(|t| t.input(f64::MAX));
    let snap2 = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        smooth_homogeneous_max(t_max, t_max, 0.5),
        Err(FhsMarginError::NumericalFailure { .. })
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), snap2);
    drop(guard);
}

#[test]
fn oracle5e_margin_buffer_zero_ad_and_negative_im_apc_guards() {
    // 1. margin_path with b = Dual::variable(0.0, 0) on a 200d regime-switch series matches
    //    exact right-hand FD across crisis exhaustion (d/db == 0.0) and calm rebuilding.
    let rng = PhiloxRng::new(2026_5005);
    let mut regime = Vec::with_capacity(200);
    for t in 0..200 {
        let z = rng.normal4(t as u64, 0);
        let mult = if (105..135).contains(&t) { 4.0 } else { 1.0 };
        regime.push(vec![0.008 * mult * z[0], 0.010 * mult * z[1]]);
    }
    let pos_f64 = [500_000.0_f64, 300_000.0];
    let window = 60usize;

    let run_f64 = |b: f64| -> Vec<f64> {
        FhsCcpMarginModel::new(
            FhsCcpMarginConfig::default()
                .with_apc_tool(ApcTool::margin_buffer(b))
                .with_buffer_dynamics(MarginBufferDynamics::default()),
            regime.clone(),
        )
        .unwrap()
        .margin_path(&pos_f64, window)
        .unwrap()
        .apc_margins
    };
    let h = 1e-8_f64;
    let path0 = run_f64(0.0);
    let path_h = run_f64(h);

    let path_d = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default()
            .with_apc_tool(ApcTool::margin_buffer(Dual::<1>::variable(0.0, 0)))
            .with_buffer_dynamics(MarginBufferDynamics::default()),
        regime,
    )
    .unwrap()
    .margin_path(&pos_f64.map(Dual::<1>::from_f64), window)
    .unwrap();

    let mut saw_exhausted = false;
    let mut saw_partial_rebuild = false;
    for (k, &apc_d) in path_d.apc_margins.iter().enumerate() {
        let right_fd = (path_h[k] - path0[k]) / h;
        assert_close(
            apc_d.d[0],
            right_fd,
            1e-5,
            1e-3,
            &format!("margin_path b=0 Dual d(apc_margin)/db vs right-FD at step k={k}"),
        );
        if apc_d.d[0].abs() < 1e-12 {
            saw_exhausted = true;
        } else if apc_d.d[0] > 1.0 && apc_d.d[0] < 0.9 * path0[k] {
            saw_partial_rebuild = true;
        }
    }
    assert!(
        saw_exhausted,
        "Regime-switch series must exercise crisis buffer exhaustion (d/db == 0)"
    );
    assert!(
        saw_partial_rebuild,
        "Regime-switch series must exercise rate-limited partial buffer rebuild"
    );

    // 2. Rally window with strictly negative raw_IM: smooth LookbackFloor(eps=0.20) must never
    //    drop below floor_10Y, and MarginBuffer must never invert negative raw_IM downward.
    let rally_30d: Vec<Vec<f64>> = (0..30)
        .map(|t| {
            vec![
                0.015 + 0.001 * ((t % 5) as f64),
                0.012 + 0.0008 * ((t % 4) as f64),
            ]
        })
        .collect();
    let lookback_stress = generate_correlated_gaussian_2d(100, 0.02, 0.025, 0.5, 2026_5006);
    let pos_rally = [1000.0_f64, 500.0];

    let raw_rally = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default().with_filter(VolFilterSpec::Unfiltered),
        rally_30d.clone(),
    )
    .unwrap()
    .evaluate(&pos_rally)
    .unwrap();
    assert!(
        raw_rally.raw_initial_margin < 0.0,
        "Rally window must produce negative raw_IM, got {}",
        raw_rally.raw_initial_margin
    );

    // Smooth LookbackFloor (eps = 0.20): apc_IM >= floor_10Y (exact floor_10Y when raw_IM <= 0 < floor_10Y).
    let floor_rep = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default()
            .with_filter(VolFilterSpec::Unfiltered)
            .with_apc_tool(ApcTool::lookback_floor_smooth(lookback_stress, 0.20)),
        rally_30d.clone(),
    )
    .unwrap()
    .evaluate(&pos_rally)
    .unwrap();
    let floor_10y = floor_rep.stressed_or_floor_margin.unwrap();
    assert!(floor_10y > 0.0);
    assert!(
        floor_rep.apc_initial_margin >= floor_10y - 1e-13,
        "Smooth LookbackFloor must never drop below floor_10Y: {} < {}",
        floor_rep.apc_initial_margin,
        floor_10y
    );
    assert_close(
        floor_rep.apc_initial_margin,
        floor_10y,
        1e-13,
        1e-13,
        "Smooth LookbackFloor equals exact floor_10Y when raw_IM < 0 < floor_10Y",
    );

    // smooth_homogeneous_max >= max(a, b) across all 4 quadrants including a == b < 0.
    for &(a, b) in &[
        (-10.735352_f64, 90.394745_f64),
        (90.394745, -10.735352),
        (-5.0, -5.0),
        (-5.0, -2.0),
        (0.0, 0.0),
        (0.0, 10.0),
        (10.0, 10.0),
    ] {
        let h_val = smooth_homogeneous_max(a, b, 0.20).unwrap();
        assert!(h_val.is_finite());
        assert!(
            h_val >= a.max(b) - 1e-14,
            "smooth_homogeneous_max({a}, {b}, 0.20) = {h_val} < max = {}",
            a.max(b)
        );
    }

    // MarginBuffer on negative rally raw_IM: apc_addon >= 0 (exact 0.0) in evaluate() and margin_path().
    let buf_rally = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default()
            .with_filter(VolFilterSpec::Unfiltered)
            .with_apc_tool(ApcTool::margin_buffer(0.25)),
        rally_30d.clone(),
    )
    .unwrap()
    .evaluate(&pos_rally)
    .unwrap();
    assert!(
        buf_rally.apc_addon >= 0.0,
        "MarginBuffer apc_addon must be >= 0 on negative raw_IM, got {}",
        buf_rally.apc_addon
    );
    assert_close(
        buf_rally.apc_initial_margin,
        buf_rally.raw_initial_margin,
        1e-14,
        1e-14,
        "MarginBuffer leaves negative raw_IM un-inverted",
    );
    let buf_euler: f64 = buf_rally.euler_allocations.iter().sum();
    assert_close(
        buf_euler,
        buf_rally.apc_initial_margin,
        1e-12,
        1e-12,
        "MarginBuffer negative raw_IM Euler additivity",
    );

    let buf_path = FhsCcpMarginModel::new(
        FhsCcpMarginConfig::default()
            .with_filter(VolFilterSpec::Unfiltered)
            .with_apc_tool(ApcTool::margin_buffer(0.25)),
        rally_30d,
    )
    .unwrap()
    .margin_path(&pos_rally, 10)
    .unwrap();
    for (&apc, &raw) in buf_path.apc_margins.iter().zip(buf_path.raw_margins.iter()) {
        assert!(
            apc >= raw - 1e-14,
            "margin_path MarginBuffer must never invert negative raw_IM: {apc} < {raw}"
        );
    }
}

#[test]
fn forward_backtests_require_the_complete_fractional_mpor() {
    let history = vec![vec![0.], vec![0.], vec![0.], vec![-1e16]];
    for h in [0.5, 1., 1.0_f64.next_up(), 1.5, 2.] {
        let cfg = FhsCcpMarginConfig::default()
            .with_filter(VolFilterSpec::Unfiltered)
            .with_quantile_method(QuantileMethod::Empirical)
            .with_mpor_days(h);
        let model = FhsCcpMarginModel::new(cfg, history.clone()).unwrap();
        let path = model.margin_path(&[1.], 2).unwrap();
        let expected = if h <= 1. {
            vec![0., 1e16 * h]
        } else {
            vec![1e16 * (h - 1.)]
        };
        assert_eq!(path.realized_mpor_losses, expected);
        assert_eq!(path.procyclicality.backtest_observations, expected.len());
    }
}

#[test]
fn signed_factor_losses_reconcile_live_stressed_and_backtest_cash() {
    let x = Dual2::<1>::variable(1., 0);
    for mode in [FhsScalingMode::FactorLevel, FhsScalingMode::PortfolioLevel] {
        for filter in [
            VolFilterSpec::Unfiltered,
            VolFilterSpec::Ewma {
                lambda: Dual2::from_f64(0.94),
                init_window: 3,
            },
        ] {
            let model = FhsCcpMarginModel::new(
                FhsCcpMarginConfig::default()
                    .with_filter(filter)
                    .with_scaling_mode(mode)
                    .with_confidence(0.75)
                    .with_quantile_method(QuantileMethod::Empirical)
                    .with_mpor_days(1.)
                    .with_apc_tool(ApcTool::stressed_weight(
                        Dual2::from_f64(0.25),
                        vec![vec![-2.; 3]; 6],
                    )),
                vec![vec![-1.; 3]; 6],
            )
            .unwrap();
            for offset in [Dual2::from_f64(1e17), (x * x - 1.) * 1e17] {
                let p = [offset, x * x, -offset];
                let r = model.evaluate(&p).unwrap();
                let path = model.margin_path(&p, 3).unwrap();
                let forecast = if mode == FhsScalingMode::PortfolioLevel
                    && matches!(filter, VolFilterSpec::Ewma { .. })
                {
                    1. / 1_f64.hypot(offset.val).hypot(offset.val)
                } else {
                    1.
                };
                assert!((r.forecast_volatilities[0].val / forecast - 1.).abs() < 1e-14);
                for (im, want) in [
                    (r.raw_initial_margin, 1.),
                    (r.apc_initial_margin, 1.25),
                    (r.euler_allocations[1], 1.25),
                    (path.apc_margins[0], 1.25),
                    (path.realized_mpor_losses[0], 1.),
                ] {
                    assert!((im.val - want).abs() < 2e-14, "{im:?} {mode:?}");
                    assert!((im.d1[0] - 2. * want).abs() < 2e-13, "{im:?} {mode:?}");
                    assert!((im.d2[0][0] - 2. * want).abs() < 2e-12, "{im:?} {mode:?}");
                }
            }
        }
    }
}

#[test]
fn fully_hedged_products_and_daily_forward_offsets_keep_the_small_loss() {
    let cfg = FhsCcpMarginConfig::default()
        .with_filter(VolFilterSpec::Unfiltered)
        .with_quantile_method(QuantileMethod::Empirical);
    let model =
        FhsCcpMarginModel::new(cfg.clone().with_mpor_days(1.), vec![vec![-1.1; 2]; 4]).unwrap();
    let r = model.evaluate(&[1e17, -1e17 + 32.]).unwrap();
    assert_eq!(r.raw_initial_margin, 35.2);
    let returns = [-2., -3., -1e17, -1., 1e17].map(|r| vec![r]).to_vec();
    let path = FhsCcpMarginModel::new(cfg.with_mpor_days(3.), returns)
        .unwrap()
        .margin_path(&[1.], 2)
        .unwrap();
    assert_eq!(path.realized_mpor_losses, [1.]);
}

#[test]
fn portfolio_volatility_and_tail_averages_net_before_rounding() {
    // All dates have the same shock. Unfloored EWMA rescales it by one.
    let x = Dual2::<1>::variable(1., 0);
    for mode in [FhsScalingMode::FactorLevel, FhsScalingMode::PortfolioLevel] {
        let cfg = FhsCcpMarginConfig::default()
            .with_scaling_mode(mode)
            .with_mpor_days(1.)
            .with_filter(VolFilterSpec::Ewma {
                lambda: Dual2::from_f64(0.94),
                init_window: 3,
            })
            .with_quantile_method(QuantileMethod::Empirical);
        let model = FhsCcpMarginModel::new(cfg, vec![vec![-1.1; 2]; 6]).unwrap();
        for b in [Dual2::from_f64(1e17), (x * x - 1.) * 1e17] {
            let positions = [b, x * x * 32. - b];
            let raw = model.evaluate(&positions).unwrap().raw_initial_margin;
            let realized = model
                .margin_path(&positions, 3)
                .unwrap()
                .realized_mpor_losses[0];
            for v in [raw, realized] {
                assert!((v.val - 35.2).abs() < 1e-12, "{mode:?} {v:?}");
                assert!((v.d1[0] - 70.4).abs() < 1e-12, "{mode:?} {v:?}");
                assert!((v.d2[0][0] - 70.4).abs() < 1e-11, "{mode:?} {v:?}");
            }
        }
    }
    // A 75% tail retains exactly three dates, in chronological order.
    let cfg = FhsCcpMarginConfig::default()
        .with_filter(VolFilterSpec::Unfiltered)
        .with_quantile_method(QuantileMethod::Empirical)
        .with_confidence(0.25)
        .with_measure(MarginMeasure::ExpectedShortfall)
        .with_mpor_days(1.);
    let returns = [2e17, -1e17, -1., 1e17].map(|r| vec![r]).to_vec();
    let r = FhsCcpMarginModel::new(cfg, returns)
        .unwrap()
        .evaluate(&[x * x])
        .unwrap();
    assert_eq!(r.raw_initial_margin.val, 1. / 3.);
    assert_eq!(r.raw_initial_margin.d1, [2. / 3.]);
    assert_eq!(r.raw_initial_margin.d2, [[2. / 3.]]);
    assert_eq!(r.euler_allocations[0].val, 1. / 3.);
}

#[test]
fn active_tie_at_maximum_cash_preserves_chronological_symmetry() {
    // Dividing the empirical ES weights among 14 tied dates can round
    // total mass just above one, even though the loss is constant.
    let x = Dual2::<1>::variable(f64::MAX, 0);
    let cfg = FhsCcpMarginConfig::default()
        .with_filter(VolFilterSpec::Unfiltered)
        .with_quantile_method(QuantileMethod::Empirical)
        .with_confidence(0.75)
        .with_measure(MarginMeasure::ExpectedShortfall)
        .with_mpor_days(1.);
    let r = FhsCcpMarginModel::new(cfg, vec![vec![-1.]; 14])
        .unwrap()
        .evaluate(&[x])
        .unwrap();
    assert_eq!(r.raw_initial_margin.val, f64::MAX);
    assert!((r.raw_initial_margin.d1[0] - 1.).abs() < 1e-14);
    assert_eq!(r.raw_initial_margin.d2, [[0.]]);
}

#[test]
fn portfolio_ewma_floors_track_the_unit_volatility_and_the_cash_loss() {
    let c = Dual2::<1>::from_value;
    let x = Dual2::<1>::variable(1., 0);
    let b = (x * x - 1.) * 1e17;
    let p = [b, x * x * 32. - b];
    let cfg = FhsCcpMarginConfig::default()
        .with_scaling_mode(FhsScalingMode::PortfolioLevel)
        .with_mpor_days(1.)
        .with_quantile_method(QuantileMethod::Empirical)
        .with_filter(VolFilterSpec::Ewma {
            lambda: c(0.94),
            init_window: 3,
        });
    let price = |floor| {
        FhsCcpMarginModel::new(cfg.clone().with_vol_floor(floor), vec![vec![-1.1; 2]; 6])
            .unwrap()
            .evaluate(&p)
            .unwrap()
    };
    // The true per-unit forecast without a floor is 1.1 at x=1.
    for floor in [None, Some(c(0.)), Some(c(0.1))] {
        let r = price(floor);
        let y = r.raw_initial_margin;
        assert!(
            (y.val - 35.2).abs() < 1e-12
                && (y.d1[0] - 70.4).abs() < 1e-12
                && (y.d2[0][0] - 70.4).abs() < 1e-11,
            "{floor:?} {y:?}"
        );
    }
    let floor = x * x * 1.3;
    let r = price(Some(floor));
    let report = r.forecast_volatilities[0];
    assert_eq!(
        (report.val, report.d1, report.d2),
        (floor.val, floor.d1, floor.d2)
    );
    // For identical positive losses, binding EWMA IM equals floor × ||p||.
    let norm = (p[0] * p[0] + p[1] * p[1]).sqrt();
    let expected = floor * norm;
    let m = r.raw_initial_margin;
    for (got, want) in [
        (m.val, expected.val),
        (m.d1[0], expected.d1[0]),
        (m.d2[0][0], expected.d2[0][0]),
    ] {
        assert!((got / want - 1.).abs() < 1e-13, "{got} {want}");
    }
    for i in [0, 1] {
        assert!((r.marginal_im[i].val - floor.val * p[i].val / norm.val).abs() < 1e-14);
    }
}

#[test]
fn empirical_weights_retain_the_fraction_of_a_boundary_observation() {
    // At binary64 confidence 0.7, the exact product 10*p is 7 - 2^-51.
    let gap = 2f64.powi(-51);
    let var = empirical_var_weights(11, 0.7).unwrap();
    assert_eq!(&var[6..8], &[gap, 1. - gap]);
    let es = empirical_es_weights(10, 0.7).unwrap();
    assert_eq!(es[6], gap / (3. + gap));
    assert_eq!(es[7], 1. / (3. + gap));
    for n in [2, 3, 7, 10, 250, 1000] {
        let w = empirical_es_weights(n, 0.75).unwrap();
        assert!(w.windows(2).all(|p| p[0] <= p[1]));
        assert!((w.iter().sum::<f64>() - 1.).abs() < 1e-14);
    }

    let returns = (0..10)
        .map(|i| vec![if i < 7 { 1e17 } else { -1. }])
        .collect();
    let cfg = FhsCcpMarginConfig::default()
        .with_filter(VolFilterSpec::Unfiltered)
        .with_quantile_method(QuantileMethod::Empirical)
        .with_confidence(0.7)
        .with_mpor_days(1.);
    let r = FhsCcpMarginModel::new(cfg, returns)
        .unwrap()
        .evaluate(&[1.])
        .unwrap();
    let expected = (3. - gap * 1e17) / (3. + gap);
    for cash in [r.raw_initial_margin, r.euler_allocations[0]] {
        assert_close(cash, expected, 1e-14, 0., "fractional tail cash");
    }
}

#[test]
fn apc_preserves_small_payments_and_derivatives_below_one_ulp_of_im() {
    let cfg = FhsCcpMarginConfig::default()
        .with_filter(VolFilterSpec::Unfiltered)
        .with_quantile_method(QuantileMethod::Empirical)
        .with_mpor_days(1.);
    for (tool, addon) in [
        (ApcTool::margin_buffer(1e-17), 1.),
        (ApcTool::stressed_weight(1e-17, vec![vec![-2.]; 3]), 1.),
        (ApcTool::stressed_weight(1e-17, vec![vec![-0.5]; 3]), -0.5),
        (
            ApcTool::lookback_floor_smooth(vec![vec![-0.5]; 3], 1e-10),
            0.001,
        ),
    ] {
        let r = FhsCcpMarginModel::new(cfg.clone().with_apc_tool(tool), vec![vec![-1.]; 3])
            .unwrap()
            .evaluate(&[1e17])
            .unwrap();
        assert_eq!(r.raw_initial_margin, r.apc_initial_margin);
        assert_close(r.apc_addon, addon, 1e-14, 0., "incremental cash");
    }

    // h(x,2) = 2 + eps² * 2x/(2-x) + O(eps⁴), near x=1.
    let p = [Dual2::<1>::variable(1., 0), Dual2::from_value(1.)];
    let cfg = FhsCcpMarginConfig::default()
        .with_filter(VolFilterSpec::Unfiltered)
        .with_quantile_method(QuantileMethod::Empirical)
        .with_mpor_days(1.)
        .with_apc_tool(ApcTool::lookback_floor_smooth(
            vec![vec![0., -2.]; 3],
            1e-10,
        ));
    let r = FhsCcpMarginModel::new(cfg, vec![vec![-1., 0.]; 3])
        .unwrap()
        .evaluate(&p)
        .unwrap();
    let h = r.apc_initial_margin;
    for (got, want) in [
        (h.d1[0], 4e-20),
        (h.d2[0][0], 8e-20),
        (r.euler_allocations[0].val, h.d1[0]),
        (r.marginal_im[0].d1[0], h.d2[0][0]),
        (r.marginal_im[0].d2[0][0], 24e-20),
    ] {
        assert_close(got, want, 1e-14, 0., "smooth floor sensitivity");
    }
}

#[test]
fn late_large_shocks_preserve_lagged_volatility_and_portfolio_risk() {
    let e = VolFilterSpec::Ewma {
        lambda: 1.,
        init_window: 1,
    };
    let g = GarchInitMode::default();
    let r = filter_variance_series(&[1e-300, 1.], &e, g, None, 0.).unwrap();
    assert_eq!(r.historical_vols, [1e-300; 2]);
    assert_eq!(r.scaled_series, [1e-300, 1.]);
    assert_eq!(r.standardized_residuals, [1., 1. / 1e-300]);
    // The stand-alone series promises to return the actual residuals.
    assert!(matches!(
        filter_variance_series(&[1e-300, 1e20], &e, g, None, 0.),
        Err(FhsMarginError::NumericalFailure { .. })
    ));

    let c = Dual::<1>::from_value;
    let active = VolFilterSpec::Ewma {
        lambda: Dual::<1>::variable(1., 0),
        init_window: 1,
    };
    let r = filter_variance_series(&[c(1e-300), c(1e-100)], &active, g, None, 0.).unwrap();
    assert_close(
        r.scaled_series[1].d[0],
        -5e299,
        1e-14,
        0.,
        "lambda from below",
    );

    let a = 1e-150;
    let b = 1e20;
    for (filter, history, expected) in [
        (
            VolFilterSpec::Ewma {
                lambda: 0.75,
                init_window: 1,
            },
            a,
            5e189,
        ),
        (
            VolFilterSpec::Garch11 {
                omega: 1e-300,
                alpha: 0.25,
                beta: 0.25,
            },
            1.75f64.sqrt() * a,
            5e189 / 1.75f64.sqrt(),
        ),
    ] {
        let f = filter_variance_series(&[a, b], &filter, g, None, 0.).unwrap();
        assert_close(
            f.historical_vols[1],
            history,
            1e-14,
            0.,
            "pre-shock volatility",
        );
        assert_close(f.forecast_vol, 0.5 * b, 1e-14, 0., "forecast volatility");
        let cfg = FhsCcpMarginConfig::default()
            .with_filter(filter)
            .with_scaling_mode(FhsScalingMode::PortfolioLevel)
            .with_quantile_method(QuantileMethod::Empirical)
            .with_mpor_days(1.);
        let m = FhsCcpMarginModel::new(cfg, vec![vec![-a], vec![-b]]).unwrap();
        let r = m.evaluate(&[1.]).unwrap();
        for cash in [
            r.raw_initial_margin,
            r.marginal_im[0],
            r.euler_allocations[0],
            m.margin_path(&[1.], 2).unwrap().raw_margins[0],
        ] {
            assert_close(cash, expected, 1e-14, 0., "one-factor homogeneity");
        }
    }
}

#[test]
fn ewma_fixed_point_and_rolling_prefix_survive_a_late_shock() {
    let shock = 55. / 97.;
    let config = FhsCcpMarginConfig::default()
        .with_filter(VolFilterSpec::Ewma {
            lambda: 0.94,
            init_window: 3,
        })
        .with_confidence(0.9)
        .with_quantile_method(QuantileMethod::Empirical)
        .with_mpor_days(1.)
        .with_apc_tool(ApcTool::margin_buffer(0.25));
    let short = vec![vec![-shock]; 5];
    let early = FhsCcpMarginModel::new(config.clone(), short.clone()).unwrap();
    let r = early.evaluate(&[1.]).unwrap();
    assert_eq!(r.scenario_weights, [0.2; 5]);
    let a = early.margin_path(&[1.], 3).unwrap();
    let mut longer = short;
    longer.push(vec![-1e20]);
    let b = FhsCcpMarginModel::new(config, longer)
        .unwrap()
        .margin_path(&[1.], 3)
        .unwrap();
    assert_eq!(&b.apc_margins[..3], a.apc_margins);
    assert_eq!(&b.realized_mpor_losses[..2], a.realized_mpor_losses);
    assert_eq!(b.procyclicality.breach_count, 1);
}

#[test]
fn subnormal_shocks_net_before_rounding() {
    let u = f64::from_bits(1);
    let config = FhsCcpMarginConfig::default()
        .with_filter(VolFilterSpec::Unfiltered)
        .with_confidence(0.5)
        .with_quantile_method(QuantileMethod::Empirical)
        .with_measure(MarginMeasure::Var)
        .with_mpor_days(1.);
    let m = FhsCcpMarginModel::new(config.clone(), vec![vec![-0.5, -0.5]; 3]).unwrap();
    assert_eq!(m.evaluate(&[u, u]).unwrap().raw_initial_margin, u);
    assert_eq!(m.margin_path(&[u, u], 2).unwrap().realized_mpor_losses, [u]);
    let r = FhsCcpMarginModel::new(config, vec![vec![-u], vec![-5. * u]])
        .unwrap()
        .evaluate(&[1.])
        .unwrap();
    assert_eq!(r.raw_initial_margin, 3. * u);
}

#[test]
fn signed_empirical_tail_nets_before_normalizing_the_tie_group() {
    let cash = 2f64.powi(55);
    // Take all of the worst date and 3/64 of the next rank. The first
    // exposure nets to zero. A unit hedge retains a nonzero signed slope.
    let fraction = 3. / 64.;
    let confidence = 1. - (1. + fraction) / 8.;
    let weight = 1. / (1. + fraction);
    for tied in [1, 3, 7] {
        let mut rows = vec![vec![cash * 2., 0.]; 8];
        rows[0] = vec![-fraction * cash, -1.];
        for row in &mut rows[1..=tied] {
            row[0] = cash;
        }
        if tied > 1 {
            rows[1][1] = 3.;
            rows[2][1] = -3.;
        }
        for mode in [FhsScalingMode::FactorLevel, FhsScalingMode::PortfolioLevel] {
            for filter in [
                VolFilterSpec::Unfiltered,
                VolFilterSpec::Ewma {
                    lambda: Dual2::<2>::from_value(1.),
                    init_window: 8,
                },
            ] {
                let cfg = FhsCcpMarginConfig::default()
                    .with_filter(filter)
                    .with_scaling_mode(mode)
                    .with_confidence(confidence)
                    .with_quantile_method(QuantileMethod::Empirical)
                    .with_mpor_days(1.);
                let model = FhsCcpMarginModel::new(cfg, rows.clone()).unwrap();
                let hedge = Dual2::variable(0., 1);
                let p = [Dual2::variable(1., 0), hedge - hedge * hedge];
                let r = model.evaluate(&p).unwrap();
                let im = r.raw_initial_margin;
                assert_eq!(im.val, 0., "{mode:?} {tied} {filter:?}");
                assert_eq!(im.d1, [0., weight]);
                assert_eq!(im.d2, [[0., 0.], [0., -2. * weight]]);
                assert_eq!(r.marginal_im[0].val, 0.);
                assert_eq!(r.euler_allocations[1].d1[1], weight);
                assert_eq!(r.scenario_weights[0], weight);
                for &w in &r.scenario_weights[1..=tied] {
                    assert_eq!(w, fraction / (1. + fraction) / (tied as f64));
                }
                assert!(r.scenario_weights[tied + 1..].iter().all(|&w| w == 0.));
                assert_eq!(model.margin_path(&p, 8).unwrap().raw_margins[0].d1, im.d1);
            }
        }
    }
}
