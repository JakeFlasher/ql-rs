use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::FlatForwardCurve;
use ql_math::{PhiloxRng, cir_riccati, inv_norm_cdf_f64};
use ql_models::HullWhite1F;
use ql_time::Date;
use ql_xva::{
    CollateralAccountConfig, CreditCopulaSpec, CreditMigrationCalculator, CreditMigrationConfig,
    CreditMigrationObligor, DeltaVarMethod, DimConfidenceMode, DimDynamicCreditError,
    DynamicCreditXvaCalculator, DynamicCreditXvaConfig, DynamicCreditXvaInput,
    DynamicDeltaVarDimCalculator, DynamicDeltaVarDimConfig, HazardIntensityModel,
    MvaIntegrationRule, NpvCube, RegressionDimCalculator, RegressionDimConfig,
    TransitionHorizonScaling, apply_dim_exposure_reduction, compute_mva_from_dim_profile,
    delta_gamma_var_point, simulate_collateral_account_cube,
    simulate_correlated_hazard_survival_cube, simulate_joint_gaussian_exposure_and_credit,
    smooth_positive_variance,
};

fn assert_close(actual: f64, expected: f64, rel_tol: f64, abs_tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    let bound = abs_tol.max(rel_tol * expected.abs().max(actual.abs()));
    assert!(
        diff <= bound,
        "{label}: actual={actual:.10e}, expected={expected:.10e}, diff={diff:.3e} > bound={bound:.3e}"
    );
}

#[test]
fn smooth_variance_floor_preserves_extreme_scale_values_and_curvature() {
    let tiny = smooth_positive_variance(Dual2::<1>::variable(0., 0), 1e-200, 0.);
    assert_eq!(tiny.val, 5e-201);
    assert_eq!(tiny.d1, [0.5]);
    assert_close(tiny.d2[0][0], 5e199, 1e-14, 0., "zero curvature");
    let large = smooth_positive_variance(Dual::<1>::variable(1e200, 0), 1., 0.);
    assert_eq!(large.val, 1e200);
    assert_eq!(large.d, [1.]);
    let negative = smooth_positive_variance(Dual::<1>::variable(-1e200, 0), 1e100, 0.);
    assert_close(negative.val, 0.25, 1e-14, 0., "negative tail");
    assert_close(negative.d[0], 2.5e-201, 1e-14, 0., "negative tail risk");
    let tail = smooth_positive_variance(-1e-100, 1e-200, 0.);
    assert_close(tail, 2.5e-301, 1e-14, 0., "tiny negative tail");
    let one = ql_ad::Jet1::<Dual2<1>> {
        v: Dual2::variable(1., 0),
        dv: Dual2::one(),
    };
    for scale in [1e-200, 1e200] {
        let v = smooth_positive_variance(one * scale, scale, 0.);
        assert_close(
            v.dv.d2[0][0] / scale,
            -1.5 / 2f64.powf(2.5),
            1e-14,
            0.,
            "scaled third derivative",
        );
    }
}

#[test]
fn zero_order_dim_preserves_drift_invariance_when_the_sum_overflows() {
    let calc = RegressionDimCalculator::new(RegressionDimConfig {
        max_poly_order: 0,
        ..Default::default()
    })
    .unwrap();
    let run = |drift| calc.compute(&[1.], &[vec![drift; 2]], None).unwrap();
    let large = run(f64::MAX);
    assert_eq!(large.conditional_mean_drift[0], [f64::MAX; 2]);
    assert_eq!(large.expected_dim, run(0.).expected_dim);
}

#[test]
fn test_regression_dim_drift_invariance_zero_order_anchor_mva_and_exposure_reduction() {
    let times = vec![0.25, 0.5, 1.0, 2.0];
    let n_paths = 6_000;
    let rng = PhiloxRng::new(2026_0101);

    let mut reg_1d = vec![vec![0.0_f64; n_paths]; times.len()];
    let mut delta_no_drift = vec![vec![0.0_f64; n_paths]; times.len()];
    let mut delta_with_drift = vec![vec![0.0_f64; n_paths]; times.len()];
    let mut default_cube = NpvCube::<f64>::try_new(1, times.clone(), n_paths).unwrap();
    let mut closeout_cube = NpvCube::<f64>::try_new(1, times.clone(), n_paths).unwrap();
    let mut cf_cube = NpvCube::<f64>::try_new(1, times.clone(), n_paths).unwrap();

    for (k, &t) in times.iter().enumerate() {
        let base_vol = 100.0 * (1.0 - 0.15 * t);
        for p in 0..n_paths {
            let n4 = rng.normal4(p as u64, k as u32);
            let x = n4[0];
            let z = n4[1];
            let cond_sigma = base_vol * (1.0 + 0.30 * x + 0.25 * x * x).sqrt();
            let shock = cond_sigma * z;
            let drift = 45.0 + 30.0 * x - 12.0 * x * x;

            reg_1d[k][p] = x;
            delta_no_drift[k][p] = shock;
            delta_with_drift[k][p] = drift + shock;

            let v0 = 250.0 * x;
            let cf = 5.0 * (k as f64 + 1.0);
            default_cube.set(0, k, p, v0);
            cf_cube.set(0, k, p, cf);
            closeout_cube.set(0, k, p, v0 + drift + shock - cf);
        }
    }

    // 1. Two-stage OLS (ridge = 0) strips out quadratic conditional drift identically.
    let cfg = RegressionDimConfig::<f64> {
        confidence: 0.99,
        confidence_mode: DimConfidenceMode::NormalParametric,
        max_poly_order: 2,
        ridge_lambda: 0.0,
        ..Default::default()
    };
    let calc = RegressionDimCalculator::new(cfg.clone()).unwrap();
    let rep_no_drift = calc.compute_1d(&times, &delta_no_drift, &reg_1d).unwrap();
    let rep_with_drift = calc.compute_1d(&times, &delta_with_drift, &reg_1d).unwrap();

    for k in 0..times.len() {
        assert_close(
            rep_with_drift.expected_dim[k],
            rep_no_drift.expected_dim[k],
            1e-11,
            1e-9,
            &format!("two-stage drift invariance expected_dim[{k}]"),
        );
        for p in 0..50 {
            assert_close(
                rep_with_drift.dim_cube.get(0, k, p),
                rep_no_drift.dim_cube.get(0, k, p),
                1e-11,
                1e-9,
                &format!("two-stage drift invariance path DIM[{k}][{p}]"),
            );
            assert!(rep_with_drift.dim_cube.get(0, k, p) >= 0.0);
        }
        assert!(
            rep_with_drift.quantile_dim[k] >= rep_with_drift.expected_dim[k],
            "95% DIM quantile should exceed mean DIM for heteroskedastic moves"
        );
    }

    // 2. compute_from_mpor_cubes recovers exact clean MPOR moves (V_closeout + CF - V_default).
    let reg_3d: Vec<Vec<Vec<f64>>> = reg_1d
        .iter()
        .map(|row| row.iter().map(|&x| vec![x]).collect())
        .collect();
    let rep_cubes = calc
        .compute_from_mpor_cubes(
            &default_cube,
            &closeout_cube,
            Some(&cf_cube),
            0,
            Some(&reg_3d),
        )
        .unwrap();
    for k in 0..times.len() {
        assert_close(
            rep_cubes.expected_dim[k],
            rep_with_drift.expected_dim[k],
            1e-12,
            1e-10,
            &format!("compute_from_mpor_cubes expected_dim[{k}]"),
        );
    }

    // 3. Zero-order unconditional variance mode matches zero_order_dim and needs no regressors.
    let zero_calc = RegressionDimCalculator::new(RegressionDimConfig::<f64> {
        max_poly_order: 0,
        ridge_lambda: 0.0,
        ..cfg.clone()
    })
    .unwrap();
    let rep_zero = zero_calc.compute(&times, &delta_no_drift, None).unwrap();
    for k in 0..times.len() {
        assert_close(
            rep_zero.expected_dim[k],
            rep_zero.zero_order_dim[k],
            1e-13,
            1e-12,
            &format!("zero-order mode equality[{k}]"),
        );
        assert_close(
            rep_zero.quantile_dim[k],
            rep_zero.expected_dim[k],
            1e-13,
            1e-12,
            &format!("zero-order constant across paths[{k}]"),
        );
    }

    // 4. Empirical standardized quantile mode agrees closely with NormalParametric on Gaussian moves.
    let emp_calc = RegressionDimCalculator::new(RegressionDimConfig::<f64> {
        confidence_mode: DimConfidenceMode::EmpiricalStandardized,
        ..cfg.clone()
    })
    .unwrap();
    let rep_emp = emp_calc
        .compute_1d(&times, &delta_with_drift, &reg_1d)
        .unwrap();
    for k in 0..times.len() {
        assert_close(
            rep_emp.expected_dim[k],
            rep_with_drift.expected_dim[k],
            0.08,
            1.0,
            &format!("empirical vs normal parametric DIM[{k}]"),
        );
    }

    // 5. t0 SIMM/IM anchor scaling anchors E[DIM(t0)] == IM0 and scales all steps proportionally.
    let im0 = 420.0;
    let anchored_calc = RegressionDimCalculator::new(RegressionDimConfig::<f64> {
        t0_anchor_im: Some(im0),
        ..cfg.clone()
    })
    .unwrap();
    let rep_anchored = anchored_calc
        .compute_1d(&times, &delta_with_drift, &reg_1d)
        .unwrap();
    let expected_scale = im0 / rep_with_drift.expected_dim[0];
    assert_close(
        rep_anchored.anchor_scaling_factor,
        expected_scale,
        1e-12,
        1e-12,
        "anchor_scaling_factor",
    );
    assert_close(
        rep_anchored.expected_dim[0],
        im0,
        1e-12,
        1e-10,
        "anchored t0 expected DIM == IM0",
    );
    for k in 0..times.len() {
        assert_close(
            rep_anchored.expected_dim[k],
            rep_with_drift.expected_dim[k] * expected_scale,
            1e-12,
            1e-10,
            &format!("anchored scaling step {k}"),
        );
    }

    // 6. Collateralized DIM-reduced exposure adjustment strictly lowers positive (and bilateral negative) exposure.
    let adj_uni =
        apply_dim_exposure_reduction(&default_cube, 0, &rep_anchored.dim_cube, false).unwrap();
    let adj_bi =
        apply_dim_exposure_reduction(&default_cube, 0, &rep_anchored.dim_cube, true).unwrap();
    for k in 0..times.len() {
        let raw_epe: f64 = default_cube
            .time_slice(0, k)
            .iter()
            .map(|&v| v.max(0.0))
            .sum::<f64>()
            / n_paths as f64;
        let raw_ene: f64 = default_cube
            .time_slice(0, k)
            .iter()
            .map(|&v| (-v).max(0.0))
            .sum::<f64>()
            / n_paths as f64;
        assert!(adj_uni.expected_positive_exposure[k] < raw_epe);
        assert_close(
            adj_uni.expected_negative_exposure[k],
            raw_ene,
            1e-12,
            1e-12,
            &format!("unilateral DIM leaves ENE unchanged at step {k}"),
        );
        assert!(adj_bi.expected_negative_exposure[k] < raw_ene);
    }

    // 7. Time-integrated MVA formula check.
    let r = 0.03_f64;
    let dfs: Vec<f64> = times.iter().map(|&t| (-r * t).exp()).collect();
    let spreads = vec![0.0085; times.len()];
    let mva_right = compute_mva_from_dim_profile(
        &times,
        &rep_anchored.expected_dim,
        &dfs,
        &spreads,
        None,
        MvaIntegrationRule::RightEndpoint,
    )
    .unwrap();
    let mva_trap = compute_mva_from_dim_profile(
        &times,
        &rep_anchored.expected_dim,
        &dfs,
        &spreads,
        None,
        MvaIntegrationRule::Trapezoidal,
    )
    .unwrap();
    let manual_right: f64 = times
        .iter()
        .enumerate()
        .map(|(k, &t)| {
            let dt = if k == 0 { t } else { t - times[k - 1] };
            spreads[k] * dfs[k] * rep_anchored.expected_dim[k] * dt
        })
        .sum();
    assert_close(mva_right, manual_right, 1e-13, 1e-12, "MVA right-endpoint");
    assert!(mva_trap > 0.0 && (mva_trap - mva_right).abs() / mva_right < 0.15);
}

#[test]
fn test_regression_dim_vs_delta_var_dim_gaussian_swap_and_fx_crosscheck() {
    // Cross-check 2-factor Gaussian IR Swap (Hull-White 1F) + GBM FX Forward exposure:
    // state factors = (x_t, S_t) with factor correlation rho = 0.40 over MPOR = 10/252 yr.
    let times = vec![0.5, 1.0, 2.0, 3.0];
    let mpor = 10.0 / 252.0;
    let n_paths = 10_000;
    let confidence = 0.99;

    // Hull-White 1F swap setup (5Y annual fixed payer swap).
    let hw = HullWhite1F {
        a: 0.05_f64,
        sigma: 0.012_f64,
    };
    let curve = FlatForwardCurve::new(Date::from_ymd(2025, 1, 2).unwrap(), 0.03_f64);
    let swap_notional = 1_000_000.0_f64;
    let fixed_rate = 0.03045_f64;
    let pay_times = vec![1.0, 2.0, 3.0, 4.0, 5.0];

    // FX Forward setup (notional 500k EUR at K = 1.10 USD/EUR).
    let fx_notional = 500_000.0_f64;
    let s0 = 1.10_f64;
    let fx_vol = 0.12_f64;
    let rho = 0.40_f64;
    let rho_perp = (1.0 - rho * rho).sqrt();

    let rng = PhiloxRng::new(77_8899);

    // Precompute affine swap value and its exact x-derivatives at time t:
    // V_swap(t, x) = N * (1 - Z(t, T_last; x) - c * sum_i Z(t, T_i; x)),
    // where Z(t, T; x) = A(t, T) * exp(-B(t, T) * (alpha(t) + x)).
    let eval_swap_val_delta_gamma = |t: f64, x: f64| -> (f64, f64, f64) {
        let b0 = hw.b_factor(0.0, t);
        let alpha = 0.03 + 0.5 * hw.sigma * hw.sigma * b0 * b0;
        let r_t = alpha + x;
        let mut val = 0.0;
        let mut d1 = 0.0;
        let mut d2 = 0.0;
        let mut last_z = None;
        let mut last_b = 0.0;
        for &tm in &pay_times {
            if tm > t + 1e-12 {
                let (a_c, b_c) = hw.zcb_affine_coeffs(&curve, t, tm);
                let z = a_c * (-b_c * r_t).exp();
                val -= fixed_rate * z;
                d1 -= fixed_rate * (-b_c * z);
                d2 -= fixed_rate * (b_c * b_c * z);
                last_z = Some(z);
                last_b = b_c;
            }
        }
        if let Some(zl) = last_z {
            val += 1.0 - zl;
            d1 += last_b * zl;
            d2 -= last_b * last_b * zl;
        }
        (swap_notional * val, swap_notional * d1, swap_notional * d2)
    };

    let mut delta_npv = vec![vec![0.0_f64; n_paths]; times.len()];
    let mut regressors = vec![vec![vec![0.0_f64; 2]; n_paths]; times.len()];
    let mut deltas = vec![vec![vec![0.0_f64; 2]; n_paths]; times.len()];
    let mut gammas = vec![vec![vec![vec![0.0_f64; 2]; 2]; n_paths]; times.len()];
    let mut covariances = Vec::with_capacity(times.len());

    // Exact MPOR covariance for (dx, d ln S) over [t_k, t_k + mpor].
    let e_mpor = (-hw.a * mpor).exp();
    let var_x_mpor = hw.sigma * hw.sigma * (1.0 - (-2.0 * hw.a * mpor).exp()) / (2.0 * hw.a);
    let std_x_mpor = var_x_mpor.sqrt();
    let var_fx_mpor = fx_vol * fx_vol * mpor;
    let std_fx_mpor = var_fx_mpor.sqrt();
    let cov_x_fx_mpor = rho * hw.sigma * fx_vol * (1.0 - e_mpor) / hw.a;

    for _ in &times {
        covariances.push(vec![
            vec![var_x_mpor, cov_x_fx_mpor],
            vec![cov_x_fx_mpor, var_fx_mpor],
        ]);
    }

    for p in 0..n_paths {
        let mut x = 0.0_f64;
        let mut log_s = s0.ln();
        let mut prev_t = 0.0_f64;
        for (k, &t_k) in times.iter().enumerate() {
            let dt = t_k - prev_t;
            let n4 = rng.normal4(p as u64, (2 * k) as u32);
            let z1 = n4[0];
            let z2 = rho * z1 + rho_perp * n4[1];

            let e_dt = (-hw.a * dt).exp();
            let std_x_dt = hw.sigma * ((1.0 - (-2.0 * hw.a * dt).exp()) / (2.0 * hw.a)).sqrt();
            x = e_dt * x + std_x_dt * z1;
            log_s += -0.5 * fx_vol * fx_vol * dt + fx_vol * dt.sqrt() * z2;
            let s_t = log_s.exp();

            // Independent MPOR shock from t_k to t_k + mpor (clean move at fixed t_k pricing).
            let m4 = rng.normal4(p as u64, (2 * k + 1) as u32);
            let zm1 = m4[0];
            let zm2 = rho * zm1 + rho_perp * m4[1];
            let dx = (e_mpor - 1.0) * x + std_x_mpor * zm1;
            let d_log_s = -0.5 * fx_vol * fx_vol * mpor + std_fx_mpor * zm2;
            let s_mpor = s_t * d_log_s.exp();

            let (v_swap_0, d_swap, g_swap) = eval_swap_val_delta_gamma(t_k, x);
            let (v_swap_1, _, _) = eval_swap_val_delta_gamma(t_k, x + dx);
            let dv_total = (v_swap_1 - v_swap_0) + fx_notional * (s_mpor - s_t);

            delta_npv[k][p] = dv_total;
            regressors[k][p] = vec![x, s_t];

            // Sensitivities with respect to (dx, d ln S):
            // d(N * S_t * exp(d ln S))/d(d ln S) = N * S_t, d^2 = N * S_t.
            deltas[k][p] = vec![d_swap, fx_notional * s_t];
            gammas[k][p] = vec![vec![g_swap, 0.0], vec![0.0, fx_notional * s_t]];
            prev_t = t_k;
        }
    }

    let reg_calc = RegressionDimCalculator::new(RegressionDimConfig::<f64> {
        confidence,
        max_poly_order: 2,
        ridge_lambda: 1e-6,
        ..Default::default()
    })
    .unwrap();
    let reg_rep = reg_calc
        .compute(&times, &delta_npv, Some(&regressors))
        .unwrap();

    let ddvar_calc = DynamicDeltaVarDimCalculator::new(DynamicDeltaVarDimConfig::<f64> {
        confidence,
        method: DeltaVarMethod::DeltaGammaNormal,
        include_convexity_mean: false,
        ..Default::default()
    })
    .unwrap();
    let ddvar_rep = ddvar_calc
        .compute(&times, &deltas, Some(&gammas), &covariances)
        .unwrap();

    for k in 0..times.len() {
        assert_close(
            reg_rep.expected_dim[k],
            ddvar_rep.expected_dim[k],
            0.03,
            250.0,
            &format!(
                "2-factor swap+FX expected DIM cross-check at t={}",
                times[k]
            ),
        );
        // Check pathwise RMS relative agreement across paths.
        let mut sq_err = 0.0;
        let mut sq_ref = 0.0;
        for p in 0..n_paths {
            let a = reg_rep.dim_cube.get(0, k, p);
            let b = ddvar_rep.dim_cube.get(0, k, p);
            sq_err += (a - b) * (a - b);
            sq_ref += b * b;
        }
        let rel_rms = (sq_err / sq_ref).sqrt();
        assert!(
            rel_rms < 0.04,
            "pathwise Regression vs Delta-Gamma-Normal DIM RMS diff too large at step {k}: {rel_rms:.4}"
        );
    }
}

#[test]
fn test_delta_gamma_var_moments_and_cornish_fisher_skewness() {
    // 1. Exact pure-gamma chi-square(1) moment identities:
    // dV = 0.5 * gamma * sigma^2 * Z^2 => skew = sqrt(8), excess kurtosis = 12.
    let gamma_pos = vec![vec![4.0_f64]];
    let gamma_neg = vec![vec![-4.0_f64]];
    let cov_1d = vec![vec![0.25_f64]];
    let pt_pos = delta_gamma_var_point(
        &[0.0],
        Some(&gamma_pos),
        &cov_1d,
        0.99,
        DeltaVarMethod::DeltaGammaCornishFisherFull,
        true,
        1e-12,
        1e-16,
    )
    .unwrap();
    let pt_neg = delta_gamma_var_point(
        &[0.0],
        Some(&gamma_neg),
        &cov_1d,
        0.99,
        DeltaVarMethod::DeltaGammaCornishFisherFull,
        true,
        1e-12,
        1e-16,
    )
    .unwrap();
    assert_close(pt_pos.mean, 0.5, 1e-12, 1e-12, "chi2 mean");
    assert_close(pt_pos.variance, 0.5, 1e-12, 1e-12, "chi2 variance");
    assert_close(
        pt_pos.skewness,
        8.0_f64.sqrt(),
        1e-10,
        1e-10,
        "chi2 positive skewness",
    );
    assert_close(
        pt_neg.skewness,
        -8.0_f64.sqrt(),
        1e-10,
        1e-10,
        "chi2 negative skewness",
    );
    assert_close(
        pt_pos.excess_kurtosis,
        12.0,
        1e-10,
        1e-10,
        "chi2 excess kurtosis",
    );

    // 2. 2D correlated portfolio: compare DeltaNormal, DeltaGammaNormal, Cornish-Fisher vs MC.
    let delta = vec![120.0_f64, -80.0_f64];
    let gamma = vec![vec![500.0_f64, 150.0_f64], vec![150.0_f64, 400.0_f64]];
    let cov = vec![vec![0.04_f64, 0.015_f64], vec![0.015_f64, 0.03_f64]];
    let alpha = 0.99;

    let pt_dn = delta_gamma_var_point(
        &delta,
        Some(&gamma),
        &cov,
        alpha,
        DeltaVarMethod::DeltaNormal,
        false,
        1e-12,
        1e-16,
    )
    .unwrap();
    let pt_dgn = delta_gamma_var_point(
        &delta,
        Some(&gamma),
        &cov,
        alpha,
        DeltaVarMethod::DeltaGammaNormal,
        true,
        1e-12,
        1e-16,
    )
    .unwrap();
    let pt_cf_skew = delta_gamma_var_point(
        &delta,
        Some(&gamma),
        &cov,
        alpha,
        DeltaVarMethod::DeltaGammaCornishFisherSkew,
        true,
        1e-12,
        1e-16,
    )
    .unwrap();
    let pt_cf_full = delta_gamma_var_point(
        &delta,
        Some(&gamma),
        &cov,
        alpha,
        DeltaVarMethod::DeltaGammaCornishFisherFull,
        true,
        1e-12,
        1e-16,
    )
    .unwrap();

    // Positive convexity gamma => positive skewness => Cornish-Fisher multiplier > normal z.
    let z = inv_norm_cdf_f64(alpha);
    assert!(pt_dgn.variance > pt_dn.variance);
    assert!(pt_cf_skew.skewness > 0.2);
    assert!(pt_cf_skew.effective_multiplier > z);
    assert!(pt_cf_skew.var > pt_dgn.var);

    // Monte Carlo cross-check of exact quadratic distribution moments and 99% quantile.
    let mc_n = 120_000;
    let rng = PhiloxRng::new(99_001);
    let l00 = cov[0][0].sqrt();
    let l10 = cov[1][0] / l00;
    let l11 = (cov[1][1] - l10 * l10).sqrt();

    let mut samples = Vec::with_capacity(mc_n);
    let mut sum1 = 0.0;
    for p in 0..mc_n {
        let n4 = rng.normal4(p as u64, 0);
        let x0 = l00 * n4[0];
        let x1 = l10 * n4[0] + l11 * n4[1];
        let pl = delta[0] * x0
            + delta[1] * x1
            + 0.5 * (gamma[0][0] * x0 * x0 + 2.0 * gamma[0][1] * x0 * x1 + gamma[1][1] * x1 * x1);
        samples.push(pl);
        sum1 += pl;
    }
    let mc_mean = sum1 / mc_n as f64;
    let mut m2 = 0.0;
    let mut m3 = 0.0;
    let mut m4 = 0.0;
    for &pl in &samples {
        let d = pl - mc_mean;
        let d2 = d * d;
        m2 += d2;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    let mc_var = m2 / mc_n as f64;
    let mc_skew = (m3 / mc_n as f64) / mc_var.powf(1.5);
    let mc_kurt = (m4 / mc_n as f64) / (mc_var * mc_var) - 3.0;

    assert_close(pt_cf_full.mean, mc_mean, 0.02, 0.5, "2D MC mean");
    assert_close(pt_cf_full.variance, mc_var, 0.02, 10.0, "2D MC variance");
    assert_close(pt_cf_full.skewness, mc_skew, 0.04, 0.03, "2D MC skewness");
    assert_close(
        pt_cf_full.excess_kurtosis,
        mc_kurt,
        0.08,
        0.10,
        "2D MC excess kurtosis",
    );

    samples.sort_by(f64::total_cmp);
    let mc_var99 = samples[(alpha * mc_n as f64) as usize];
    // Cornish-Fisher beats plain Delta-Gamma-Normal on skewed right tail.
    assert!(
        (pt_cf_skew.var - mc_var99).abs() < (pt_dgn.var - mc_var99).abs(),
        "Cornish-Fisher skewness VaR ({:.2}) should be closer to MC 99% VaR ({:.2}) than Delta-Gamma-Normal ({:.2})",
        pt_cf_skew.var,
        mc_var99,
        pt_dgn.var
    );
}

#[test]
fn slow_hazard_reversion_preserves_initial_state_and_finite_drift() {
    for (kappa, expected) in [(0., 0.02), (1e-20, 1.02)] {
        let model = HazardIntensityModel::OrnsteinUhlenbeck {
            initial_intensity: 0.02,
            kappa,
            theta: 1e20,
            sigma: 0.,
        };
        let sim = simulate_correlated_hazard_survival_cube(&model, &[1.], &[vec![0.]], 0., 1, 2026)
            .unwrap();
        let hazard = |x| smooth_positive_variance(x, 1e-7, 0.);
        let survival = (-0.5_f64 * (hazard(0.02) + hazard(expected))).exp();
        assert_close(
            sim.hazard_cube.data[0],
            hazard(expected),
            1e-14,
            0.,
            "OU hazard",
        );
        assert_close(sim.average_survival[0], survival, 1e-14, 0., "OU survival");
    }
}

#[test]
fn joint_exposure_bridge_uses_the_conditional_variance_without_changing_draws() {
    let model = HazardIntensityModel::OrnsteinUhlenbeck {
        initial_intensity: 0.02,
        kappa: 0.1,
        theta: 0.03,
        sigma: 0.01,
    };
    let times = [0., 0.25, 0.75];
    let simulate = |bridge| {
        simulate_joint_gaussian_exposure_and_credit(
            &times, 3., 2., bridge, &model, 0.6, None, 7, 3, 104,
        )
        .unwrap()
    };
    let free = simulate(None);
    let pinned = simulate(Some(1.));
    assert_eq!(free.exposure_normals, pinned.exposure_normals);
    assert_eq!(free.cpty_hazard, pinned.cpty_hazard);
    for p in 0..7 {
        let z1 = pinned.exposure_normals[1][p];
        let z2 = pinned.exposure_normals[2][p];
        assert_eq!(pinned.exposure_cube.get(0, 0, p), 3.);
        // A unit bridge at t = 1/4 and 3/4 has variance 3/16 at both
        // dates and covariance 1/16. Use its independent Cholesky factors.
        let x1 = 3_f64.sqrt() / 4. * z1;
        let x2 = x1 / 3. + z2 / 6_f64.sqrt();
        assert_close(
            pinned.exposure_cube.get(0, 1, p),
            2.25 + 2. * x1,
            0.,
            1e-14,
            "first",
        );
        assert_close(
            pinned.exposure_cube.get(0, 2, p),
            0.75 + 2. * x2,
            0.,
            1e-14,
            "second",
        );
        assert_close(
            free.exposure_cube.get(0, 2, p),
            3. + z1 + 2_f64.sqrt() * z2,
            0.,
            1e-14,
            "free",
        );
    }
}

#[test]
fn joint_credit_simulation_rejects_unrepresentable_dimensions_and_cash() {
    let model = HazardIntensityModel::OrnsteinUhlenbeck {
        initial_intensity: 0.02,
        kappa: 0.1,
        theta: 0.03,
        sigma: 0.01,
    };
    let simulate = |paths, steps, vol| {
        simulate_joint_gaussian_exposure_and_credit(
            &[0.5, 1.],
            0.,
            vol,
            None,
            &model,
            0.4,
            None,
            paths,
            steps,
            982,
        )
    };
    assert!(simulate(usize::MAX, 1, 1.).is_err());
    assert!(simulate(1, usize::MAX, 1.).is_err());
    assert!(simulate(128, 1, f64::MAX).is_err());
}

#[test]
fn test_dynamic_credit_xva_wwr_monotonicity_cir_ou_lognormal_and_pipeline() {
    let times: Vec<f64> = (1..=20).map(|i| 0.25 * i as f64).collect();
    let r = 0.025_f64;
    let dfs: Vec<f64> = times.iter().map(|&t| (-r * t).exp()).collect();
    let n_paths = 6_000;
    let sub_steps = 4;

    // 1. CIR++ hazard model: check marginal survival against exact CIR Riccati solution
    //    and verify strict monotonicity of CVA in rho in [-0.8, 0.0, +0.8].
    let y0 = 0.015_f64;
    let kappa = 0.40_f64;
    let theta = 0.025_f64;
    let sigma = 0.14_f64;
    let psi = 0.005_f64;
    let cir_model = HazardIntensityModel::CirPlusPlus {
        initial_y: y0,
        kappa,
        theta,
        sigma,
        deterministic_shift: vec![psi; times.len()],
    };
    let own_model = HazardIntensityModel::OrnsteinUhlenbeck {
        initial_intensity: 0.012,
        kappa: 0.30,
        theta: 0.015,
        sigma: 0.008,
    };

    let xva_calc = DynamicCreditXvaCalculator::new(DynamicCreditXvaConfig {
        cpty_lgd: 0.60,
        own_lgd: 0.55,
        funding_borrow_spread: 0.0075,
        funding_lend_spread: 0.0040,
        im_funding_spread: 0.0090,
        bilateral: true,
        apply_dim_to_exposure: false,
        bilateral_im_reduction: false,
    })
    .unwrap();

    let rhos = [-0.8_f64, -0.4, 0.0, 0.4, 0.8];
    let mut cvas = Vec::new();
    let mut uplifts = Vec::new();
    let mut sim_zero = None;

    for &rho in &rhos {
        let sim = simulate_joint_gaussian_exposure_and_credit(
            &times,
            0.0,
            100_000.0,
            Some(5.5),
            &cir_model,
            rho,
            Some((&own_model, -0.2)),
            n_paths,
            sub_steps,
            123_456,
        )
        .unwrap();

        if rho == 0.0 {
            // Check CIR++ simulated survival matches analytical Riccati survival across the curve.
            for (k, &t) in times.iter().enumerate() {
                let ric = cir_riccati(kappa, sigma, t).unwrap();
                let analytic_surv = (-y0 * ric.b - kappa * theta * ric.integral - psi * t).exp();
                assert_close(
                    sim.cpty_hazard.average_survival[k],
                    analytic_surv,
                    0.004,
                    0.001,
                    &format!("CIR++ average survival vs exact Riccati at t={t}"),
                );
            }
        }

        let rep = xva_calc
            .calculate(&DynamicCreditXvaInput {
                exposure_cube: &sim.exposure_cube,
                netting_set_idx: 0,
                discount_factors: &dfs,
                stochastic_discount_cube: None,
                cpty_survival_cube: &sim.cpty_hazard.survival_cube,
                own_survival_cube: sim.own_hazard.as_ref().map(|h| &h.survival_cube),
                dim_cube: None,
                funding_borrow_spreads: None,
                funding_lend_spreads: None,
                im_funding_spreads: None,
            })
            .unwrap();

        assert!(rep.bilateral_cva <= rep.unilateral_cva + 1e-12);
        assert!(rep.bilateral_dva <= rep.unilateral_dva + 1e-12);
        assert!(rep.fca > 0.0 && rep.fba > 0.0 && rep.dva > 0.0);
        assert_close(
            rep.total_xva,
            rep.cva - rep.dva + rep.fca - rep.fba + rep.mva,
            1e-13,
            1e-12,
            "total_xva identity",
        );

        cvas.push(rep.cva);
        uplifts.push(rep.cva_wwr_uplift);
        if rho == 0.0 {
            // At rho = 0, stochastic-credit CVA matches marginal-survival independent_cva.
            assert_close(
                rep.cva,
                rep.independent_cva,
                0.015,
                25.0,
                "rho=0 CVA matches independent_cva",
            );
            sim_zero = Some(sim);
        }
    }

    // Strict monotonicity across rho in [-0.8, -0.4, 0.0, +0.4, +0.8].
    for w in cvas.windows(2) {
        assert!(
            w[1] > w[0],
            "CVA must strictly increase with exposure-hazard correlation: {cvas:?}"
        );
    }
    assert!(
        uplifts[0] < 0.0 && uplifts[1] < 0.0,
        "RWR uplift must be negative: {uplifts:?}"
    );
    assert!(
        uplifts[3] > 0.0 && uplifts[4] > 0.0,
        "WWR uplift must be positive: {uplifts:?}"
    );

    // 2. Deterministic survival cube yields exact zero WWR uplift.
    let sim0 = sim_zero.unwrap();
    let mut det_surv = NpvCube::<f64>::try_new(1, times.clone(), n_paths).unwrap();
    for (k, &t) in times.iter().enumerate() {
        let s = (-0.025 * t).exp();
        for p in 0..n_paths {
            det_surv.set(0, k, p, s);
        }
    }
    let rep_det = xva_calc
        .calculate(&DynamicCreditXvaInput {
            exposure_cube: &sim0.exposure_cube,
            netting_set_idx: 0,
            discount_factors: &dfs,
            stochastic_discount_cube: None,
            cpty_survival_cube: &det_surv,
            own_survival_cube: None,
            dim_cube: None,
            funding_borrow_spreads: None,
            funding_lend_spreads: None,
            im_funding_spreads: None,
        })
        .unwrap();
    assert_close(
        rep_det.cva_wwr_uplift,
        0.0,
        1e-12,
        1e-8,
        "deterministic survival WWR uplift == 0",
    );
    assert_close(
        rep_det.unilateral_cva,
        rep_det.bilateral_cva,
        1e-13,
        1e-12,
        "no own survival => bilateral == unilateral CVA",
    );

    // 3. Lognormal hazard model also exhibits strict WWR monotonicity.
    let lognorm_model = HazardIntensityModel::Lognormal {
        initial_intensity: 0.02,
        kappa: 0.25,
        log_theta: (0.02_f64).ln(),
        sigma: 0.55,
    };
    let ln_cvas: Vec<f64> = [-0.8_f64, 0.0, 0.8]
        .iter()
        .map(|&rho| {
            let hz = simulate_correlated_hazard_survival_cube(
                &lognorm_model,
                &times,
                &sim0.exposure_normals,
                rho,
                2,
                555_001,
            )
            .unwrap();
            xva_calc
                .calculate(&DynamicCreditXvaInput {
                    exposure_cube: &sim0.exposure_cube,
                    netting_set_idx: 0,
                    discount_factors: &dfs,
                    stochastic_discount_cube: None,
                    cpty_survival_cube: &hz.survival_cube,
                    own_survival_cube: None,
                    dim_cube: None,
                    funding_borrow_spreads: None,
                    funding_lend_spreads: None,
                    im_funding_spreads: None,
                })
                .unwrap()
                .cva
        })
        .collect();
    assert!(
        ln_cvas[0] < ln_cvas[1] && ln_cvas[1] < ln_cvas[2],
        "Lognormal hazard CVA must strictly increase in rho: {ln_cvas:?}"
    );

    // 4. End-to-end CSA collateral + Regression DIM + DynamicCreditXva pipeline:
    //    CSA VM + DIM reduces CVA while generating positive MVA.
    let csa_sim = simulate_collateral_account_cube(
        &sim0.exposure_cube,
        &CollateralAccountConfig::zero_threshold(0.25),
    )
    .unwrap();
    let mpor_moves: Vec<Vec<f64>> = (0..times.len())
        .map(|k| {
            (0..n_paths)
                .map(|p| {
                    let v_curr = sim0.exposure_cube.get(0, k, p);
                    let v_prev = if k == 0 {
                        0.0
                    } else {
                        sim0.exposure_cube.get(0, k - 1, p)
                    };
                    v_curr - v_prev
                })
                .collect()
        })
        .collect();
    let dim_rep = RegressionDimCalculator::new(RegressionDimConfig::<f64> {
        max_poly_order: 0,
        ..Default::default()
    })
    .unwrap()
    .compute(&times, &mpor_moves, None)
    .unwrap();

    let xva_with_dim = DynamicCreditXvaCalculator::new(DynamicCreditXvaConfig {
        cpty_lgd: 0.60,
        own_lgd: 0.55,
        funding_borrow_spread: 0.0075,
        funding_lend_spread: 0.0040,
        im_funding_spread: 0.0090,
        bilateral: true,
        apply_dim_to_exposure: true,
        bilateral_im_reduction: true,
    })
    .unwrap();
    let rep_uncoll = xva_calc
        .calculate(&DynamicCreditXvaInput {
            exposure_cube: &sim0.exposure_cube,
            netting_set_idx: 0,
            discount_factors: &dfs,
            stochastic_discount_cube: None,
            cpty_survival_cube: &sim0.cpty_hazard.survival_cube,
            own_survival_cube: sim0.own_hazard.as_ref().map(|h| &h.survival_cube),
            dim_cube: None,
            funding_borrow_spreads: None,
            funding_lend_spreads: None,
            im_funding_spreads: None,
        })
        .unwrap();
    let rep_csa_dim = xva_with_dim
        .calculate(&DynamicCreditXvaInput {
            exposure_cube: &csa_sim.collateralized_exposure_cube,
            netting_set_idx: 0,
            discount_factors: &dfs,
            stochastic_discount_cube: None,
            cpty_survival_cube: &sim0.cpty_hazard.survival_cube,
            own_survival_cube: sim0.own_hazard.as_ref().map(|h| &h.survival_cube),
            dim_cube: Some(&dim_rep.dim_cube),
            funding_borrow_spreads: None,
            funding_lend_spreads: None,
            im_funding_spreads: None,
        })
        .unwrap();
    assert!(
        rep_csa_dim.cva < rep_uncoll.cva,
        "CSA VM + DIM must reduce CVA ({:.2} vs {:.2})",
        rep_csa_dim.cva,
        rep_uncoll.cva
    );
    assert!(
        rep_csa_dim.mva > 0.0,
        "MVA must be strictly positive with DIM"
    );
}

#[test]
fn migration_scaling_checks_overflow_and_preserves_a_large_finite_hazard() {
    let m = [vec![1., 0.], vec![0., 1.]];
    let scaled = |h: f64| {
        CreditMigrationCalculator::scale_transition_matrix(
            &m,
            &TransitionHorizonScaling::ExplicitGenerator {
                generator: vec![vec![-h, h], vec![0., 0.]],
                horizon_years: 1.,
            },
        )
    };
    assert!(matches!(
        scaled(f64::MAX),
        Err(DimDynamicCreditError::NumericalFailure(_))
    ));
    let (p, _) = scaled(f64::MAX / 4.).unwrap();
    assert_eq!(p[0], [0., 1.]);

    // A tolerated input roundoff can be amplified beyond any stochastic row.
    let drifted = [vec![1. + 1e-12, 0.], vec![0., 1.]];
    assert!(
        CreditMigrationCalculator::scale_transition_matrix(
            &drifted,
            &TransitionHorizonScaling::DiscretePower(usize::MAX)
        )
        .is_err()
    );
}

#[test]
fn test_credit_migration_validation_scaling_probit_and_copula_risk() {
    // 4-state credit rating matrix: 0=IG-High, 1=IG-Mid, 2=HY, 3=Default (absorbing).
    let base_p = vec![
        vec![0.910, 0.075, 0.013, 0.002],
        vec![0.040, 0.870, 0.080, 0.010],
        vec![0.005, 0.055, 0.860, 0.080],
        vec![0.000, 0.000, 0.000, 1.000],
    ];

    // 1. Validation rejections.
    assert!(CreditMigrationCalculator::validate_transition_matrix(&base_p).is_ok());
    assert!(matches!(
        CreditMigrationCalculator::validate_transition_matrix(&[vec![1.0]]),
        Err(DimDynamicCreditError::InvalidConfig(_))
    ));
    assert!(matches!(
        CreditMigrationCalculator::validate_transition_matrix(&[vec![1.05, -0.05], vec![0.0, 1.0]]),
        Err(DimDynamicCreditError::InvalidConfig(_))
    ));
    assert!(matches!(
        CreditMigrationCalculator::validate_transition_matrix(&[vec![0.8, 0.15], vec![0.0, 1.0]]),
        Err(DimDynamicCreditError::InvalidConfig(_))
    ));
    assert!(matches!(
        CreditMigrationCalculator::validate_transition_matrix(&[vec![0.9, 0.1], vec![0.05, 0.95]]),
        Err(DimDynamicCreditError::InvalidConfig(_))
    ));

    // 2. Horizon scaling: exact embeddable continuous generator vs discrete powers.
    let true_q = vec![
        vec![-0.10, 0.08, 0.018, 0.002],
        vec![0.04, -0.15, 0.095, 0.015],
        vec![0.005, 0.06, -0.165, 0.100],
        vec![0.0, 0.0, 0.0, 0.0],
    ];
    let (p_1y, _) = CreditMigrationCalculator::scale_transition_matrix(
        &base_p,
        &TransitionHorizonScaling::ExplicitGenerator {
            generator: true_q.clone(),
            horizon_years: 1.0,
        },
    )
    .unwrap();
    let (p_3y_pow, _) = CreditMigrationCalculator::scale_transition_matrix(
        &p_1y,
        &TransitionHorizonScaling::DiscretePower(3),
    )
    .unwrap();
    let (p_3y_gen, recovered_q) = CreditMigrationCalculator::scale_transition_matrix(
        &p_1y,
        &TransitionHorizonScaling::ContinuousGenerator { horizon_years: 3.0 },
    )
    .unwrap();
    let rec_q = recovered_q.unwrap();
    for i in 0..4 {
        for j in 0..4 {
            assert_close(
                rec_q[i][j],
                true_q[i][j],
                1e-9,
                1e-10,
                &format!("recovered generator Q[{i}][{j}]"),
            );
            assert_close(
                p_3y_gen[i][j],
                p_3y_pow[i][j],
                1e-10,
                1e-11,
                &format!("exp(3Q) vs P^3 [{i}][{j}]"),
            );
        }
    }
    // Semigroup property for fractional horizon: P(0.5)^2 == P(1.0).
    let (p_half, _) = CreditMigrationCalculator::scale_transition_matrix(
        &p_1y,
        &TransitionHorizonScaling::ContinuousGenerator { horizon_years: 0.5 },
    )
    .unwrap();
    let (p_half_sq, _) = CreditMigrationCalculator::scale_transition_matrix(
        &p_half,
        &TransitionHorizonScaling::DiscretePower(2),
    )
    .unwrap();
    for i in 0..4 {
        for j in 0..4 {
            assert_close(
                p_half_sq[i][j],
                p_1y[i][j],
                1e-10,
                1e-11,
                &format!("semigroup P(0.5)^2 == P(1.0) [{i}][{j}]"),
            );
        }
    }

    // 3. Ordered probit thresholds match Phi^{-1}(sum_{j >= r} P_{r0, j}).
    let thresholds = CreditMigrationCalculator::ordered_probit_thresholds(&base_p).unwrap();
    assert!(thresholds[1][0].is_infinite() && thresholds[1][0].is_sign_positive());
    assert_close(
        thresholds[1][3],
        inv_norm_cdf_f64(0.010),
        1e-12,
        1e-12,
        "probit default threshold",
    );
    assert_close(
        thresholds[1][2],
        inv_norm_cdf_f64(0.010 + 0.080),
        1e-12,
        1e-12,
        "probit HY-or-worse threshold",
    );
    assert_close(
        thresholds[1][1],
        inv_norm_cdf_f64(0.010 + 0.080 + 0.870),
        1e-12,
        1e-12,
        "probit IG-Mid-or-worse threshold",
    );

    // 4. Multi-obligor bond portfolio: verify analytical expectations, P&L attribution,
    //    MTM vs default-only risk, and tail-risk monotonicity in copula correlation.
    let n_obl = 20;
    let obligors: Vec<CreditMigrationObligor> = (0..n_obl)
        .map(|i| {
            let init_r = if i < 12 { 1 } else { 2 };
            CreditMigrationObligor {
                name: format!("OBL_{i:02}"),
                initial_rating: init_r,
                current_value: 100.0,
                // State-contingent 1Y horizon bond values (carry to 101 if unchanged IG-Mid,
                // upgrade to 103.5, downgrade to 91.0, default recovery 42.0).
                state_horizon_values: vec![103.5, 101.0, 91.0, 42.0],
            }
        })
        .collect();

    let mut vars_by_rho = Vec::new();
    let mut ess_by_rho = Vec::new();
    for &rho in &[0.0_f64, 0.25, 0.60] {
        let calc = CreditMigrationCalculator::new(CreditMigrationConfig {
            transition_matrix: base_p.clone(),
            horizon_scaling: TransitionHorizonScaling::DiscretePower(1),
            copula: CreditCopulaSpec::homogeneous_single_factor(n_obl, rho).unwrap(),
            confidence: 0.99,
            n_paths: 30_000,
            seed: 42_000,
            antithetic: true,
        })
        .unwrap();
        let rep = calc.evaluate(&obligors).unwrap();

        // Exact additive P&L attribution identity.
        assert_close(
            rep.expected_total_pnl,
            rep.expected_carry_pnl + rep.expected_mtm_migration_pnl + rep.expected_default_only_pnl,
            1e-12,
            1e-10,
            &format!("P&L attribution sum at rho={rho}"),
        );
        // MC expected portfolio value & P&L components match exact analytical values.
        assert_close(
            rep.expected_portfolio_value,
            rep.analytical_expected_portfolio_value,
            0.002,
            2.5,
            &format!("expected portfolio value vs analytical at rho={rho}"),
        );
        assert_close(
            rep.expected_mtm_migration_pnl,
            rep.analytical_expected_mtm_migration_pnl,
            0.08,
            1.5,
            &format!("MTM migration P&L vs analytical at rho={rho}"),
        );
        assert_close(
            rep.expected_default_only_pnl,
            rep.analytical_expected_default_only_pnl,
            0.08,
            2.5,
            &format!("default-only P&L vs analytical at rho={rho}"),
        );

        // Coherent ES >= VaR bounds.
        assert!(rep.credit_es >= rep.credit_var - 1e-12);
        assert!(rep.unexpected_loss_es >= rep.unexpected_loss_var - 1e-12);
        assert!(rep.default_only_credit_es >= rep.default_only_credit_var - 1e-12);
        assert!(rep.migration_only_credit_es >= rep.migration_only_credit_var - 1e-12);

        // Non-default downgrade MTM losses are material and add to total risk vs default-only.
        assert!(
            rep.credit_es > rep.default_only_credit_es * 0.90
                && rep.migration_only_credit_es > 10.0,
            "migration spread risk must be material at rho={rho}: credit_es={}, def_es={}, mig_es={}",
            rep.credit_es,
            rep.default_only_credit_es,
            rep.migration_only_credit_es
        );

        // Empirical rating frequencies match P_{r0, .} for obligor 0 (IG-Mid).
        for r_idx in 0..4 {
            assert_close(
                rep.empirical_rating_frequencies[0][r_idx],
                base_p[1][r_idx],
                0.10,
                0.006,
                &format!("obligor 0 empirical freq state {r_idx} at rho={rho}"),
            );
        }

        vars_by_rho.push(rep.credit_var);
        ess_by_rho.push(rep.credit_es);
    }

    assert!(
        vars_by_rho[0] < vars_by_rho[1] && vars_by_rho[1] < vars_by_rho[2],
        "99% Credit VaR must strictly increase with asset correlation: {vars_by_rho:?}"
    );
    assert!(
        ess_by_rho[0] < ess_by_rho[1] && ess_by_rho[1] < ess_by_rho[2],
        "99% Credit ES must strictly increase with asset correlation: {ess_by_rho:?}"
    );

    // 5. Pure default-only payoff => migration P&L == 0 and credit_var == default_only_credit_var.
    let default_only_obligors: Vec<CreditMigrationObligor> = (0..n_obl)
        .map(|i| CreditMigrationObligor {
            name: format!("LOAN_{i:02}"),
            initial_rating: 2,
            current_value: 100.0,
            state_horizon_values: vec![100.0, 100.0, 100.0, 40.0],
        })
        .collect();
    let multi_factor_calc = CreditMigrationCalculator::new(CreditMigrationConfig {
        transition_matrix: base_p.clone(),
        horizon_scaling: TransitionHorizonScaling::ContinuousGenerator { horizon_years: 2.0 },
        copula: CreditCopulaSpec::MultiFactor {
            factor_correlation: vec![vec![1.0, 0.35], vec![0.35, 1.0]],
            loadings: (0..n_obl)
                .map(|i| {
                    if i < 10 {
                        vec![0.55, 0.15]
                    } else {
                        vec![0.15, 0.55]
                    }
                })
                .collect(),
        },
        confidence: 0.99,
        n_paths: 10_000,
        seed: 88_008,
        antithetic: true,
    })
    .unwrap();
    let rep_def_only = multi_factor_calc.evaluate(&default_only_obligors).unwrap();
    assert_close(
        rep_def_only.expected_mtm_migration_pnl,
        0.0,
        1e-13,
        1e-13,
        "pure default-only migration P&L == 0",
    );
    assert_close(
        rep_def_only.credit_var,
        rep_def_only.default_only_credit_var,
        1e-12,
        1e-12,
        "pure default-only Credit VaR == default_only_credit_var",
    );
    assert_close(
        rep_def_only.credit_es,
        rep_def_only.default_only_credit_es,
        1e-12,
        1e-12,
        "pure default-only Credit ES == default_only_credit_es",
    );
}

#[test]
fn test_ad_dual_and_reverse_tape_sensitivities_and_rollback() {
    // 1. Verify smooth_positive_variance exact derivative for negative, zero, and positive v.
    for &v0 in &[-1.5e-4_f64, 0.0, 2.5e-4] {
        let eps = 1e-4;
        let floor = 1e-8;
        let dual_res = smooth_positive_variance(Dual::<1>::variable(v0, 0), eps, floor);
        let h = 1e-7;
        let fd = (smooth_positive_variance(v0 + h, eps, floor)
            - smooth_positive_variance(v0 - h, eps, floor))
            / (2.0 * h);
        assert_close(
            dual_res.d[0],
            fd,
            1e-6,
            1e-9,
            &format!("smooth_positive_variance Dual deriv at v={v0}"),
        );
    }

    // 2. RegressionDimCalculator + MVA forward-mode Dual and reverse-mode TapeVar sensitivities.
    let times = vec![0.5, 1.0];
    let n_paths = 64;
    let rng = PhiloxRng::new(31_415);
    let base_x: Vec<Vec<f64>> = (0..times.len())
        .map(|k| {
            (0..n_paths)
                .map(|p| rng.normal4(p as u64, k as u32)[0])
                .collect()
        })
        .collect();
    let base_z: Vec<Vec<f64>> = (0..times.len())
        .map(|k| {
            (0..n_paths)
                .map(|p| rng.normal4(p as u64, k as u32)[1])
                .collect()
        })
        .collect();

    let eval_reg_mva = |scale: f64, im0: f64, spread: f64| -> f64 {
        let dv: Vec<Vec<f64>> = (0..times.len())
            .map(|k| {
                (0..n_paths)
                    .map(|p| scale * (1.0 + 0.3 * base_x[k][p]) * base_z[k][p])
                    .collect()
            })
            .collect();
        let calc = RegressionDimCalculator::new(RegressionDimConfig {
            confidence: 0.99,
            max_poly_order: 2,
            ridge_lambda: 1e-3,
            t0_anchor_im: Some(im0),
            ..Default::default()
        })
        .unwrap();
        let rep = calc.compute_1d(&times, &dv, &base_x).unwrap();
        let dfs = vec![0.98, 0.96];
        let sps = vec![spread; times.len()];
        compute_mva_from_dim_profile(
            &times,
            &rep.expected_dim,
            &dfs,
            &sps,
            None,
            MvaIntegrationRule::RightEndpoint,
        )
        .unwrap()
    };

    let scale0 = 100.0;
    let im0 = 260.0;
    let spread0 = 0.01;
    let h_im = 1e-4;
    let h_sp = 1e-6;
    let fd_im = (eval_reg_mva(scale0, im0 + h_im, spread0)
        - eval_reg_mva(scale0, im0 - h_im, spread0))
        / (2.0 * h_im);
    let fd_sp = (eval_reg_mva(scale0, im0, spread0 + h_sp)
        - eval_reg_mva(scale0, im0, spread0 - h_sp))
        / (2.0 * h_sp);

    let guard = TapeScope::guard();
    let (v_scale, v_im0, v_spread) =
        TapeScope::with_active(|tape| (tape.input(scale0), tape.input(im0), tape.input(spread0)));
    let dv_tape: Vec<Vec<TapeVar<f64>>> = (0..times.len())
        .map(|k| {
            (0..n_paths)
                .map(|p| v_scale * TapeVar::from_f64((1.0 + 0.3 * base_x[k][p]) * base_z[k][p]))
                .collect()
        })
        .collect();
    let reg_tape: Vec<Vec<TapeVar<f64>>> = base_x
        .iter()
        .map(|row| row.iter().map(|&x| TapeVar::from_f64(x)).collect())
        .collect();
    let rep_tape = RegressionDimCalculator::new(RegressionDimConfig {
        confidence: 0.99,
        max_poly_order: 2,
        ridge_lambda: 1e-3,
        t0_anchor_im: Some(v_im0),
        ..Default::default()
    })
    .unwrap()
    .compute_1d(&times, &dv_tape, &reg_tape)
    .unwrap();
    let dfs_tape = vec![TapeVar::from_f64(0.98), TapeVar::from_f64(0.96)];
    let sps_tape = vec![v_spread; times.len()];
    let mva_tape = compute_mva_from_dim_profile(
        &times,
        &rep_tape.expected_dim,
        &dfs_tape,
        &sps_tape,
        None,
        MvaIntegrationRule::RightEndpoint,
    )
    .unwrap();
    let adj = TapeScope::gradient_from(mva_tape);
    assert_close(adj.gradient(v_im0), fd_im, 1e-7, 1e-9, "TapeVar dMVA/dIM0");
    assert_close(
        adj.gradient(v_spread),
        fd_sp,
        1e-7,
        1e-9,
        "TapeVar dMVA/dSpread",
    );

    // Rollback-on-err checks: both early validation and mid-computation AD failures
    // must roll back all tape ops recorded inside the failed call.
    let len_before = TapeScope::with_active(|tape| tape.len());
    let err_res = RegressionDimCalculator::new(RegressionDimConfig {
        confidence: 0.99,
        max_poly_order: 2,
        ridge_lambda: 1e-3,
        t0_anchor_im: Some(TapeVar::from_f64(-1.0)),
        ..Default::default()
    });
    assert!(err_res.is_err());
    assert_eq!(
        len_before,
        TapeScope::with_active(|tape| tape.len()),
        "TapeScope::rollback_on_err must preserve tape length on config error"
    );
    let zero_dv = vec![vec![TapeVar::from_f64(0.0); n_paths]; times.len()];
    let err_mid = RegressionDimCalculator::new(RegressionDimConfig {
        confidence: 0.99,
        max_poly_order: 2,
        ridge_lambda: 1e-3,
        variance_smooth_eps: 1e-34,
        variance_floor_min: 1e-34,
        t0_anchor_im: Some(v_im0),
        ..Default::default()
    })
    .unwrap()
    .compute_1d(&times, &zero_dv, &reg_tape);
    assert!(matches!(
        err_mid,
        Err(DimDynamicCreditError::InvalidInput(_))
    ));
    assert_eq!(
        len_before,
        TapeScope::with_active(|tape| tape.len()),
        "TapeScope::rollback_on_err must unwind mid-computation tape ops on error"
    );

    // 3. DynamicDeltaVarDimCalculator (Cornish-Fisher Full) reverse-mode TapeVar vs FD.
    let (vd0, vg00) = TapeScope::with_active(|tape| (tape.input(120.0), tape.input(350.0)));
    let pt_tape = delta_gamma_var_point(
        &[vd0, TapeVar::from_f64(-75.0)],
        Some(&[
            vec![vg00, TapeVar::from_f64(80.0)],
            vec![TapeVar::from_f64(80.0), TapeVar::from_f64(220.0)],
        ]),
        &[
            vec![TapeVar::from_f64(0.04), TapeVar::from_f64(0.01)],
            vec![TapeVar::from_f64(0.01), TapeVar::from_f64(0.03)],
        ],
        0.99,
        DeltaVarMethod::DeltaGammaCornishFisherFull,
        true,
        1e-12,
        1e-16,
    )
    .unwrap();
    let adj_ddv = TapeScope::gradient_from(pt_tape.var);
    let eval_ddv = |d0: f64, g00: f64| {
        delta_gamma_var_point(
            &[d0, -75.0],
            Some(&[vec![g00, 80.0], vec![80.0, 220.0]]),
            &[vec![0.04, 0.01], vec![0.01, 0.03]],
            0.99,
            DeltaVarMethod::DeltaGammaCornishFisherFull,
            true,
            1e-12,
            1e-16,
        )
        .unwrap()
        .var
    };
    let h_d = 1e-5;
    let fd_d0 = (eval_ddv(120.0 + h_d, 350.0) - eval_ddv(120.0 - h_d, 350.0)) / (2.0 * h_d);
    let fd_g00 = (eval_ddv(120.0, 350.0 + h_d) - eval_ddv(120.0, 350.0 - h_d)) / (2.0 * h_d);
    assert_close(
        adj_ddv.gradient(vd0),
        fd_d0,
        1e-6,
        1e-8,
        "TapeVar DeltaGamma CF dVaR/dDelta0",
    );
    assert_close(
        adj_ddv.gradient(vg00),
        fd_g00,
        1e-6,
        1e-8,
        "TapeVar DeltaGamma CF dVaR/dGamma00",
    );

    // 4. DynamicCreditXvaCalculator + CIR++ WWR reverse-mode TapeVar sensitivities vs FD.
    let xva_times = vec![0.5, 1.0, 1.5, 2.0];
    let eval_wwr_cva = |rho: f64, lgd: f64, sigma: f64| -> f64 {
        let model = HazardIntensityModel::CirPlusPlus {
            initial_y: 0.02,
            kappa: 0.4,
            theta: 0.025,
            sigma,
            deterministic_shift: vec![0.005; xva_times.len()],
        };
        let sim = simulate_joint_gaussian_exposure_and_credit(
            &xva_times,
            5_000.0,
            40_000.0,
            Some(2.5),
            &model,
            rho,
            None,
            256,
            2,
            909,
        )
        .unwrap();
        let dfs: Vec<f64> = xva_times.iter().map(|&t| (-0.03 * t).exp()).collect();
        DynamicCreditXvaCalculator::new(DynamicCreditXvaConfig {
            cpty_lgd: lgd,
            bilateral: false,
            ..Default::default()
        })
        .unwrap()
        .calculate(&DynamicCreditXvaInput {
            exposure_cube: &sim.exposure_cube,
            netting_set_idx: 0,
            discount_factors: &dfs,
            stochastic_discount_cube: None,
            cpty_survival_cube: &sim.cpty_hazard.survival_cube,
            own_survival_cube: None,
            dim_cube: None,
            funding_borrow_spreads: None,
            funding_lend_spreads: None,
            im_funding_spreads: None,
        })
        .unwrap()
        .cva
    };

    let (v_rho, v_lgd, v_sig) =
        TapeScope::with_active(|tape| (tape.input(0.5), tape.input(0.6), tape.input(0.12)));
    let cir_tape = HazardIntensityModel::CirPlusPlus {
        initial_y: TapeVar::from_f64(0.02),
        kappa: TapeVar::from_f64(0.4),
        theta: TapeVar::from_f64(0.025),
        sigma: v_sig,
        deterministic_shift: vec![TapeVar::from_f64(0.005); xva_times.len()],
    };
    let sim_tape = simulate_joint_gaussian_exposure_and_credit(
        &xva_times,
        TapeVar::from_f64(5_000.0),
        TapeVar::from_f64(40_000.0),
        Some(2.5),
        &cir_tape,
        v_rho,
        None,
        256,
        2,
        909,
    )
    .unwrap();
    let dfs_xva: Vec<TapeVar<f64>> = xva_times
        .iter()
        .map(|&t| TapeVar::from_f64((-0.03 * t).exp()))
        .collect();
    let rep_xva_tape = DynamicCreditXvaCalculator::new(DynamicCreditXvaConfig {
        cpty_lgd: v_lgd,
        bilateral: false,
        ..Default::default()
    })
    .unwrap()
    .calculate(&DynamicCreditXvaInput {
        exposure_cube: &sim_tape.exposure_cube,
        netting_set_idx: 0,
        discount_factors: &dfs_xva,
        stochastic_discount_cube: None,
        cpty_survival_cube: &sim_tape.cpty_hazard.survival_cube,
        own_survival_cube: None,
        dim_cube: None,
        funding_borrow_spreads: None,
        funding_lend_spreads: None,
        im_funding_spreads: None,
    })
    .unwrap();

    let adj_xva = TapeScope::gradient_from(rep_xva_tape.cva);

    // Cross-check forward-mode Dual<3> against reverse-mode TapeVar and central FD.
    let d_rho = Dual::<3>::variable(0.5, 0);
    let d_lgd = Dual::<3>::variable(0.6, 1);
    let d_sig = Dual::<3>::variable(0.12, 2);
    let cir_dual = HazardIntensityModel::CirPlusPlus {
        initial_y: Dual::from_f64(0.02),
        kappa: Dual::from_f64(0.4),
        theta: Dual::from_f64(0.025),
        sigma: d_sig,
        deterministic_shift: vec![Dual::from_f64(0.005); xva_times.len()],
    };
    let sim_dual = simulate_joint_gaussian_exposure_and_credit(
        &xva_times,
        Dual::from_f64(5_000.0),
        Dual::from_f64(40_000.0),
        Some(2.5),
        &cir_dual,
        d_rho,
        None,
        256,
        2,
        909,
    )
    .unwrap();
    let dfs_dual: Vec<Dual<3>> = xva_times
        .iter()
        .map(|&t| Dual::from_f64((-0.03 * t).exp()))
        .collect();
    let rep_xva_dual = DynamicCreditXvaCalculator::new(DynamicCreditXvaConfig {
        cpty_lgd: d_lgd,
        bilateral: false,
        ..Default::default()
    })
    .unwrap()
    .calculate(&DynamicCreditXvaInput {
        exposure_cube: &sim_dual.exposure_cube,
        netting_set_idx: 0,
        discount_factors: &dfs_dual,
        stochastic_discount_cube: None,
        cpty_survival_cube: &sim_dual.cpty_hazard.survival_cube,
        own_survival_cube: None,
        dim_cube: None,
        funding_borrow_spreads: None,
        funding_lend_spreads: None,
        im_funding_spreads: None,
    })
    .unwrap();

    assert_close(
        adj_xva.gradient(v_rho),
        rep_xva_dual.cva.d[0],
        1e-11,
        1e-10,
        "TapeVar vs Dual dCVA/drho",
    );
    assert_close(
        adj_xva.gradient(v_lgd),
        rep_xva_dual.cva.d[1],
        1e-11,
        1e-10,
        "TapeVar vs Dual dCVA/dLGD",
    );
    assert_close(
        adj_xva.gradient(v_sig),
        rep_xva_dual.cva.d[2],
        1e-11,
        1e-10,
        "TapeVar vs Dual dCVA/dSigma",
    );

    let eps_fd = 1e-7;
    let fd_rho = (eval_wwr_cva(0.5 + eps_fd, 0.6, 0.12) - eval_wwr_cva(0.5 - eps_fd, 0.6, 0.12))
        / (2.0 * eps_fd);
    let fd_lgd = (eval_wwr_cva(0.5, 0.6 + eps_fd, 0.12) - eval_wwr_cva(0.5, 0.6 - eps_fd, 0.12))
        / (2.0 * eps_fd);
    let fd_sig = (eval_wwr_cva(0.5, 0.6, 0.12 + eps_fd) - eval_wwr_cva(0.5, 0.6, 0.12 - eps_fd))
        / (2.0 * eps_fd);

    assert!(
        adj_xva.gradient(v_rho) > 0.0,
        "dCVA/drho must be strictly positive"
    );
    assert_close(
        adj_xva.gradient(v_rho),
        fd_rho,
        1e-4,
        1e-4,
        "TapeVar dCVA/drho",
    );
    assert_close(
        adj_xva.gradient(v_lgd),
        fd_lgd,
        1e-5,
        1e-5,
        "TapeVar dCVA/dLGD",
    );
    assert_close(
        adj_xva.gradient(v_sig),
        fd_sig,
        1e-4,
        1e-4,
        "TapeVar dCVA/dSigma",
    );

    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

#[test]
fn red_team_constant_t0_regressor_unilateral_dva_and_probit_invariants() {
    // 1. Constant large-magnitude t0 regressor (50_000.3) with zero ridge lambda must not fit 1-ULP noise.
    let times = vec![0.0, 0.5];
    let n_paths = 37;
    let mut def_c = NpvCube::try_new(1, times.clone(), n_paths).unwrap();
    let mut co_c = NpvCube::try_new(1, times.clone(), n_paths).unwrap();
    for p in 0..n_paths {
        let z = (p as f64 - 18.0) * 0.1;
        def_c.time_slice_mut(0, 0)[p] = 50_000.3;
        co_c.time_slice_mut(0, 0)[p] = 50_000.3 + 12.0 * z;
        def_c.time_slice_mut(0, 1)[p] = 50_000.3 + 40.0 * z;
        co_c.time_slice_mut(0, 1)[p] = 50_000.3 + 40.0 * z + (8.0 + 0.5 * z * z);
    }
    let reg_calc = RegressionDimCalculator::new(RegressionDimConfig {
        max_poly_order: 2,
        ridge_lambda: 0.0,
        ..Default::default()
    })
    .unwrap();
    let rep = reg_calc
        .compute_from_mpor_cubes(&def_c, &co_c, None, 0, None)
        .unwrap();
    let d0 = rep.dim_cube.time_slice(0, 0);
    for &v in d0 {
        assert!((v - rep.zero_order_dim[0]).abs() < 1e-10);
    }

    // 2. Unilateral DynamicCreditXvaCalculator (bilateral: false) keeps dva == 0 even if own_survival_cube is supplied.
    let mut cpty_surv = NpvCube::try_new(1, vec![0.5, 1.0], 4).unwrap();
    let mut own_surv = NpvCube::try_new(1, vec![0.5, 1.0], 4).unwrap();
    let mut exp_c = NpvCube::try_new(1, vec![0.5, 1.0], 4).unwrap();
    for p in 0..4 {
        exp_c.time_slice_mut(0, 0)[p] = if p % 2 == 0 { 100.0 } else { -80.0 };
        exp_c.time_slice_mut(0, 1)[p] = if p % 2 == 0 { 120.0 } else { -90.0 };
        cpty_surv.time_slice_mut(0, 0)[p] = 0.98;
        cpty_surv.time_slice_mut(0, 1)[p] = 0.95;
        own_surv.time_slice_mut(0, 0)[p] = 0.99;
        own_surv.time_slice_mut(0, 1)[p] = 0.97;
    }
    let uni_rep = DynamicCreditXvaCalculator::new(DynamicCreditXvaConfig {
        bilateral: false,
        cpty_lgd: 0.60,
        own_lgd: 0.60,
        ..Default::default()
    })
    .unwrap()
    .calculate(&DynamicCreditXvaInput {
        exposure_cube: &exp_c,
        netting_set_idx: 0,
        cpty_survival_cube: &cpty_surv,
        own_survival_cube: Some(&own_surv),
        dim_cube: None,
        discount_factors: &[0.985, 0.970],
        stochastic_discount_cube: None,
        funding_borrow_spreads: None,
        funding_lend_spreads: None,
        im_funding_spreads: None,
    })
    .unwrap();
    assert_eq!(uni_rep.dva, 0.0);
    assert!(uni_rep.unilateral_dva > 0.0);
    assert_close(
        uni_rep.total_xva,
        uni_rep.cva + uni_rep.fca - uni_rep.fba + uni_rep.mva,
        1e-14,
        1e-14,
        "unilateral total_xva excludes DVA",
    );

    // 3. Mixed-scale negative diagonal rejected by PSD check; slightly unnormalized transition row gives +inf top threshold.
    assert!(
        delta_gamma_var_point(
            &[1.0, 1.0],
            None,
            &[vec![-1e-5, 0.0], vec![0.0, 1e6]],
            0.99,
            DeltaVarMethod::DeltaNormal,
            false,
            1e-12,
            1e-16,
        )
        .is_err()
    );
    let th = CreditMigrationCalculator::ordered_probit_thresholds(&[
        vec![0.90 - 5e-9, 0.08, 0.02],
        vec![0.05, 0.90, 0.05],
        vec![0.0, 0.0, 1.0],
    ])
    .unwrap();
    assert_eq!(th[0][0], f64::INFINITY);
}

#[test]
fn test_credit_migration_generic_real_dual_tapevar_and_rollback() {
    // 4-rating transition matrix with ||P - I||_inf = 0.28 > 0.25 so ContinuousGenerator exercises
    // matrix square root + exact Sylvester IFT lift + matrix exponential + ordered probit inv_norm_cdf.
    let p_def0 = 0.012_f64;
    let p_down0 = 0.082_f64;
    let horizon0 = 2.0_f64;
    let spread_val0 = 91.5_f64; // rating-2 MTM horizon value (spread sensitivity)
    let lgd0 = 0.58_f64; // default recovery = (1 - lgd) * notional
    let exposure0 = 100.0_f64; // base notional / current exposure

    let build_and_eval =
        |p_def: f64, p_down: f64, horizon: f64, spread_val: f64, lgd: f64, exposure: f64| {
            let p_stay = 1.0 - 0.040 - p_down - p_def;
            let trans = vec![
                vec![0.910, 0.075, 0.013, 0.002],
                vec![0.040, p_stay, p_down, p_def],
                vec![0.005, 0.055, 0.860, 0.080],
                vec![0.000, 0.000, 0.000, 1.000],
            ];
            let obligors: Vec<CreditMigrationObligor<f64>> = (0..6)
                .map(|i| {
                    let scale = 1.0 + 0.07 * (i as f64);
                    let not = exposure * scale;
                    CreditMigrationObligor {
                        name: format!("OBL_{i}"),
                        initial_rating: if i < 4 { 1 } else { 2 },
                        current_value: not,
                        state_horizon_values: vec![
                            not * 1.035,
                            not * 1.010,
                            spread_val * scale,
                            not * (1.0 - lgd),
                        ],
                    }
                })
                .collect();
            let calc = CreditMigrationCalculator::new(CreditMigrationConfig {
                transition_matrix: trans,
                horizon_scaling: TransitionHorizonScaling::ContinuousGenerator {
                    horizon_years: horizon,
                },
                copula: CreditCopulaSpec::homogeneous_single_factor(6, 0.25).unwrap(),
                confidence: 0.95,
                n_paths: 512,
                seed: 2_026_777,
                antithetic: true,
            })
            .unwrap();
            calc.evaluate(&obligors).unwrap()
        };

    // 1. Forward-mode Dual<6>:
    // lanes: [0]=p_def, [1]=p_down, [2]=horizon, [3]=spread_val, [4]=lgd, [5]=exposure
    let d_pdef = Dual::<6>::variable(p_def0, 0);
    let d_pdown = Dual::<6>::variable(p_down0, 1);
    let d_hor = Dual::<6>::variable(horizon0, 2);
    let d_sp = Dual::<6>::variable(spread_val0, 3);
    let d_lgd = Dual::<6>::variable(lgd0, 4);
    let d_exp = Dual::<6>::variable(exposure0, 5);
    let d_stay = Dual::one() - 0.040 - d_pdown - d_pdef;
    let trans_d = vec![
        vec![
            Dual::from_f64(0.910),
            Dual::from_f64(0.075),
            Dual::from_f64(0.013),
            Dual::from_f64(0.002),
        ],
        vec![Dual::from_f64(0.040), d_stay, d_pdown, d_pdef],
        vec![
            Dual::from_f64(0.005),
            Dual::from_f64(0.055),
            Dual::from_f64(0.860),
            Dual::from_f64(0.080),
        ],
        vec![Dual::zero(), Dual::zero(), Dual::zero(), Dual::one()],
    ];
    let obligors_d: Vec<CreditMigrationObligor<Dual<6>>> = (0..6)
        .map(|i| {
            let scale = 1.0 + 0.07 * (i as f64);
            let not = d_exp * scale;
            CreditMigrationObligor {
                name: format!("OBL_{i}"),
                initial_rating: if i < 4 { 1 } else { 2 },
                current_value: not,
                state_horizon_values: vec![
                    not * 1.035,
                    not * 1.010,
                    d_sp * scale,
                    not * (Dual::one() - d_lgd),
                ],
            }
        })
        .collect();
    let calc_d = CreditMigrationCalculator::new(CreditMigrationConfig {
        transition_matrix: trans_d,
        horizon_scaling: TransitionHorizonScaling::ContinuousGenerator {
            horizon_years: d_hor,
        },
        copula: CreditCopulaSpec::homogeneous_single_factor(6, Dual::from_f64(0.25)).unwrap(),
        confidence: 0.95,
        n_paths: 512,
        seed: 2_026_777,
        antithetic: true,
    })
    .unwrap();
    let rep_d = calc_d.evaluate(&obligors_d).unwrap();

    // 2. Central finite differences in f64 for all 6 parameters (scale-matched step sizes
    //    avoid catastrophic cancellation on O(600) portfolio values while keeping O(h^2) tiny).
    let hp = 1e-6;
    let hv = 1e-4;
    let fd6 = |f: &dyn Fn(&ql_xva::CreditMigrationReport<f64>) -> f64| -> [f64; 6] {
        [
            (f(&build_and_eval(
                p_def0 + hp,
                p_down0,
                horizon0,
                spread_val0,
                lgd0,
                exposure0,
            )) - f(&build_and_eval(
                p_def0 - hp,
                p_down0,
                horizon0,
                spread_val0,
                lgd0,
                exposure0,
            ))) / (2.0 * hp),
            (f(&build_and_eval(
                p_def0,
                p_down0 + hp,
                horizon0,
                spread_val0,
                lgd0,
                exposure0,
            )) - f(&build_and_eval(
                p_def0,
                p_down0 - hp,
                horizon0,
                spread_val0,
                lgd0,
                exposure0,
            ))) / (2.0 * hp),
            (f(&build_and_eval(
                p_def0,
                p_down0,
                horizon0 + hp,
                spread_val0,
                lgd0,
                exposure0,
            )) - f(&build_and_eval(
                p_def0,
                p_down0,
                horizon0 - hp,
                spread_val0,
                lgd0,
                exposure0,
            ))) / (2.0 * hp),
            (f(&build_and_eval(
                p_def0,
                p_down0,
                horizon0,
                spread_val0 + hv,
                lgd0,
                exposure0,
            )) - f(&build_and_eval(
                p_def0,
                p_down0,
                horizon0,
                spread_val0 - hv,
                lgd0,
                exposure0,
            ))) / (2.0 * hv),
            (f(&build_and_eval(
                p_def0,
                p_down0,
                horizon0,
                spread_val0,
                lgd0 + hv,
                exposure0,
            )) - f(&build_and_eval(
                p_def0,
                p_down0,
                horizon0,
                spread_val0,
                lgd0 - hv,
                exposure0,
            ))) / (2.0 * hv),
            (f(&build_and_eval(
                p_def0,
                p_down0,
                horizon0,
                spread_val0,
                lgd0,
                exposure0 + hv,
            )) - f(&build_and_eval(
                p_def0,
                p_down0,
                horizon0,
                spread_val0,
                lgd0,
                exposure0 - hv,
            ))) / (2.0 * hv),
        ]
    };

    // Analytical expectations, scaled transition probabilities, and ordered probit thresholds
    // match central FD across ALL 6 inputs (transition probs, horizon, spread, LGD, exposure).
    let fd_ana_v = fd6(&|r| r.analytical_expected_portfolio_value);
    let fd_ana_mig = fd6(&|r| r.analytical_expected_mtm_migration_pnl);
    let fd_ana_def = fd6(&|r| r.analytical_expected_default_only_pnl);
    let fd_p13 = fd6(&|r| r.scaled_transition_matrix[1][3]);
    let fd_th13 = fd6(&|r| r.ordered_probit_thresholds[1][3]);
    let fd_th12 = fd6(&|r| r.ordered_probit_thresholds[1][2]);
    for lane in 0..6 {
        assert_close(
            rep_d.analytical_expected_portfolio_value.d[lane],
            fd_ana_v[lane],
            1e-6,
            1e-7,
            &format!("Dual d(ana_v)/d(param[{lane}])"),
        );
        assert_close(
            rep_d.analytical_expected_mtm_migration_pnl.d[lane],
            fd_ana_mig[lane],
            1e-6,
            1e-7,
            &format!("Dual d(ana_mig)/d(param[{lane}])"),
        );
        assert_close(
            rep_d.analytical_expected_default_only_pnl.d[lane],
            fd_ana_def[lane],
            1e-6,
            1e-7,
            &format!("Dual d(ana_def)/d(param[{lane}])"),
        );
        assert_close(
            rep_d.scaled_transition_matrix[1][3].d[lane],
            fd_p13[lane],
            1e-6,
            1e-8,
            &format!("Dual d(P_scaled[1][3])/d(param[{lane}])"),
        );
        assert_close(
            rep_d.ordered_probit_thresholds[1][3].d[lane],
            fd_th13[lane],
            1e-6,
            1e-7,
            &format!("Dual d(threshold[1][3])/d(param[{lane}])"),
        );
        assert_close(
            rep_d.ordered_probit_thresholds[1][2].d[lane],
            fd_th12[lane],
            1e-6,
            1e-7,
            &format!("Dual d(threshold[1][2])/d(param[{lane}])"),
        );
    }

    // Monte Carlo risk measures match central FD w.r.t. spread value, LGD, and exposure (lanes 3..6).
    let fd_exp_v = fd6(&|r| r.expected_portfolio_value);
    let fd_std = fd6(&|r| r.portfolio_value_std);
    let fd_var = fd6(&|r| r.credit_var);
    let fd_es = fd6(&|r| r.credit_es);
    let fd_def_es = fd6(&|r| r.default_only_credit_es);
    let fd_mig_es = fd6(&|r| r.migration_only_credit_es);
    for lane in 3..6 {
        assert_close(
            rep_d.expected_portfolio_value.d[lane],
            fd_exp_v[lane],
            1e-7,
            1e-7,
            &format!("Dual d(MC exp_v)/d(param[{lane}])"),
        );
        assert_close(
            rep_d.portfolio_value_std.d[lane],
            fd_std[lane],
            1e-7,
            1e-7,
            &format!("Dual d(MC std)/d(param[{lane}])"),
        );
        assert_close(
            rep_d.credit_var.d[lane],
            fd_var[lane],
            1e-7,
            1e-7,
            &format!("Dual d(credit_var)/d(param[{lane}])"),
        );
        assert_close(
            rep_d.credit_es.d[lane],
            fd_es[lane],
            1e-7,
            1e-7,
            &format!("Dual d(credit_es)/d(param[{lane}])"),
        );
        assert_close(
            rep_d.default_only_credit_es.d[lane],
            fd_def_es[lane],
            1e-7,
            1e-7,
            &format!("Dual d(def_es)/d(param[{lane}])"),
        );
        assert_close(
            rep_d.migration_only_credit_es.d[lane],
            fd_mig_es[lane],
            1e-7,
            1e-7,
            &format!("Dual d(mig_es)/d(param[{lane}])"),
        );
    }

    // 3. Second-order Dual2<2> verification on ContinuousGenerator (validates 2nd-order Sylvester lift).
    let d2_pdef = Dual2::<2>::variable(p_def0, 0);
    let d2_hor = Dual2::<2>::variable(horizon0, 1);
    let trans_d2 = vec![
        vec![
            Dual2::from_f64(0.910),
            Dual2::from_f64(0.075),
            Dual2::from_f64(0.013),
            Dual2::from_f64(0.002),
        ],
        vec![
            Dual2::from_f64(0.040),
            Dual2::one() - 0.040 - p_down0 - d2_pdef,
            Dual2::from_f64(p_down0),
            d2_pdef,
        ],
        vec![
            Dual2::from_f64(0.005),
            Dual2::from_f64(0.055),
            Dual2::from_f64(0.860),
            Dual2::from_f64(0.080),
        ],
        vec![Dual2::zero(), Dual2::zero(), Dual2::zero(), Dual2::one()],
    ];
    let (p_scaled_d2, _) = CreditMigrationCalculator::scale_transition_matrix(
        &trans_d2,
        &TransitionHorizonScaling::ContinuousGenerator {
            horizon_years: d2_hor,
        },
    )
    .unwrap();
    let h2 = 1e-4;
    let p_c = build_and_eval(p_def0, p_down0, horizon0, spread_val0, lgd0, exposure0)
        .scaled_transition_matrix[1][3];
    let p_pp = build_and_eval(p_def0 + h2, p_down0, horizon0, spread_val0, lgd0, exposure0)
        .scaled_transition_matrix[1][3];
    let p_mm = build_and_eval(p_def0 - h2, p_down0, horizon0, spread_val0, lgd0, exposure0)
        .scaled_transition_matrix[1][3];
    let fd_d2 = (p_pp - 2.0 * p_c + p_mm) / (h2 * h2);
    assert_close(
        p_scaled_d2[1][3].d2[0][0],
        fd_d2,
        1e-4,
        1e-5,
        "Dual2 d2(P_scaled[1][3])/d(p_def)^2",
    );

    // 4. Reverse-mode TapeVar parity with Dual<6> to machine precision + TapeScope::rollback_on_err!
    let guard = TapeScope::guard();
    let (t_pdef, t_pdown, t_hor, t_sp, t_lgd, t_exp) = TapeScope::with_active(|t| {
        (
            t.input(p_def0),
            t.input(p_down0),
            t.input(horizon0),
            t.input(spread_val0),
            t.input(lgd0),
            t.input(exposure0),
        )
    });
    let t_stay = TapeVar::one() - 0.040 - t_pdown - t_pdef;
    let trans_t = vec![
        vec![
            TapeVar::from_f64(0.910),
            TapeVar::from_f64(0.075),
            TapeVar::from_f64(0.013),
            TapeVar::from_f64(0.002),
        ],
        vec![TapeVar::from_f64(0.040), t_stay, t_pdown, t_pdef],
        vec![
            TapeVar::from_f64(0.005),
            TapeVar::from_f64(0.055),
            TapeVar::from_f64(0.860),
            TapeVar::from_f64(0.080),
        ],
        vec![
            TapeVar::zero(),
            TapeVar::zero(),
            TapeVar::zero(),
            TapeVar::one(),
        ],
    ];
    let obligors_t: Vec<CreditMigrationObligor<TapeVar<f64>>> = (0..6)
        .map(|i| {
            let scale = 1.0 + 0.07 * (i as f64);
            let not = t_exp * scale;
            CreditMigrationObligor {
                name: format!("OBL_{i}"),
                initial_rating: if i < 4 { 1 } else { 2 },
                current_value: not,
                state_horizon_values: vec![
                    not * 1.035,
                    not * 1.010,
                    t_sp * scale,
                    not * (TapeVar::one() - t_lgd),
                ],
            }
        })
        .collect();
    let calc_t = CreditMigrationCalculator::new(CreditMigrationConfig {
        transition_matrix: trans_t.clone(),
        horizon_scaling: TransitionHorizonScaling::ContinuousGenerator {
            horizon_years: t_hor,
        },
        copula: CreditCopulaSpec::homogeneous_single_factor(6, TapeVar::from_f64(0.25)).unwrap(),
        confidence: 0.95,
        n_paths: 512,
        seed: 2_026_777,
        antithetic: true,
    })
    .unwrap();
    let rep_t = calc_t.evaluate(&obligors_t).unwrap();

    let tv_inputs = [t_pdef, t_pdown, t_hor, t_sp, t_lgd, t_exp];
    let adj_ana_v = TapeScope::gradient_from(rep_t.analytical_expected_portfolio_value);
    let adj_th13 = TapeScope::gradient_from(rep_t.ordered_probit_thresholds[1][3]);
    let adj_es = TapeScope::gradient_from(rep_t.credit_es);
    let adj_var = TapeScope::gradient_from(rep_t.credit_var);
    for (lane, &var_in) in tv_inputs.iter().enumerate() {
        assert_close(
            adj_ana_v.gradient(var_in),
            rep_d.analytical_expected_portfolio_value.d[lane],
            1e-11,
            1e-11,
            &format!("TapeVar vs Dual ana_v lane {lane}"),
        );
        assert_close(
            adj_th13.gradient(var_in),
            rep_d.ordered_probit_thresholds[1][3].d[lane],
            1e-11,
            1e-11,
            &format!("TapeVar vs Dual th13 lane {lane}"),
        );
        assert_close(
            adj_es.gradient(var_in),
            rep_d.credit_es.d[lane],
            1e-11,
            1e-11,
            &format!("TapeVar vs Dual credit_es lane {lane}"),
        );
        assert_close(
            adj_var.gradient(var_in),
            rep_d.credit_var.d[lane],
            1e-11,
            1e-11,
            &format!("TapeVar vs Dual credit_var lane {lane}"),
        );
    }

    // 5. TapeScope::rollback_on_err must leave zero leaked ops on error paths.
    let snap = TapeScope::with_active(|t| t.len());
    // Error in new() AFTER scale_transition_matrix & ordered_probit_thresholds have recorded ops:
    let bad_cfg = CreditMigrationConfig {
        transition_matrix: trans_t,
        horizon_scaling: TransitionHorizonScaling::ContinuousGenerator {
            horizon_years: t_hor,
        },
        copula: CreditCopulaSpec::SingleFactor {
            loadings: vec![TapeVar::from_f64(1.5); 6],
        },
        confidence: 0.95,
        n_paths: 64,
        seed: 1,
        antithetic: false,
    };
    assert!(matches!(
        CreditMigrationCalculator::new(bad_cfg),
        Err(DimDynamicCreditError::InvalidConfig(_))
    ));
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        snap,
        "CreditMigrationCalculator::new Err leaked tape ops"
    );

    // Error in evaluate() mid-loop (first obligor records ops, second has out-of-range initial_rating):
    let mut bad_obligors = obligors_t;
    bad_obligors[1].initial_rating = 99;
    assert!(matches!(
        calc_t.evaluate(&bad_obligors),
        Err(DimDynamicCreditError::InvalidInput(_))
    ));
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        snap,
        "CreditMigrationCalculator::evaluate Err leaked tape ops"
    );

    // Error in homogeneous_single_factor:
    assert!(matches!(
        CreditCopulaSpec::homogeneous_single_factor(4, TapeVar::from_f64(1.25)),
        Err(DimDynamicCreditError::InvalidConfig(_))
    ));
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        snap,
        "CreditCopulaSpec::homogeneous_single_factor Err leaked tape ops"
    );
    drop(guard);
}

#[test]
fn half_year_migration_matches_the_survival_root_through_third_order() {
    type J = ql_ad::Jet1<Dual2<1>>;
    for p in [0.8, 0.5, 0.01] {
        let x = J {
            v: Dual2::variable(p, 0),
            dv: Dual2::one(),
        };
        let (m, _) = CreditMigrationCalculator::scale_transition_matrix(
            &[vec![x, J::one() - x], vec![J::zero(), J::one()]],
            &TransitionHorizonScaling::ContinuousGenerator {
                horizon_years: J::from_f64(0.5),
            },
        )
        .unwrap();
        let y = m[0][0];
        for (got, want) in [
            (y.v.val, p.sqrt()),
            (y.dv.val, 0.5 / p.sqrt()),
            (y.dv.d1[0], -0.25 / p.powf(1.5)),
            (y.dv.d2[0][0], 0.375 / p.powf(2.5)),
        ] {
            assert_close(got, want, 1e-10, 0., "migration root");
        }
    }
}

#[test]
fn dim_retains_signed_cashflows_when_closeout_matches_a_large_mark() {
    let calc = RegressionDimCalculator::new(RegressionDimConfig {
        max_poly_order: 0,
        ..Default::default()
    })
    .unwrap();
    let mut marks = NpvCube::new(1, vec![1.], 2);
    marks.data.fill(1e20);
    let mut cash = marks.clone();
    cash.data.copy_from_slice(&[-1., 1.]);
    let actual = calc
        .compute_from_mpor_cubes(&marks, &marks, Some(&cash), 0, None)
        .unwrap();
    let expected = calc.compute(&[1.], &[cash.data], None).unwrap();
    assert_eq!(actual, expected);
}

#[test]
fn dim_regression_removes_a_large_common_drift_before_fitting() {
    let shocks = [-2., 1., 3., -4., 1., -1., 5.];
    let factors = [vec![-1., -1., -0.5, 0., 0.5, 1., 1.]];
    for order in 0..=2 {
        for mode in [
            DimConfidenceMode::NormalParametric,
            DimConfidenceMode::EmpiricalStandardized,
        ] {
            let calc = RegressionDimCalculator::new(RegressionDimConfig {
                max_poly_order: order,
                confidence_mode: mode,
                ..Default::default()
            })
            .unwrap();
            let run = |shift| {
                calc.compute_1d(&[1.], &[shocks.map(|x| x + shift).to_vec()], &factors)
                    .unwrap()
            };
            let base = run(0.);
            let shifted = run(1e15);
            assert_close(
                shifted.expected_dim[0],
                base.expected_dim[0],
                1e-12,
                0.,
                "DIM",
            );
            assert_close(
                shifted.zero_order_dim[0],
                base.zero_order_dim[0],
                1e-12,
                0.,
                "base DIM",
            );
            for (&x, &y) in shifted.conditional_variance[0]
                .iter()
                .zip(&base.conditional_variance[0])
            {
                assert_close(x, y, 1e-12, 0., "conditional variance");
            }
        }
    }
}

#[test]
fn dim_regression_is_independent_of_factor_units_and_mpor_partial_sums() {
    let calc = RegressionDimCalculator::new(RegressionDimConfig {
        max_poly_order: 1,
        ridge_lambda: 0.0,
        ..Default::default()
    })
    .unwrap();
    let moves = [vec![-2., -1., 1., 2.]];
    let ordinary = calc.compute_1d(&[0.], &moves, &moves).unwrap();
    for scale in [1e-310, 1e-14, 1e160, 1e300] {
        let regressor = [moves[0].iter().map(|x| x * scale).collect()];
        let large = calc.compute_1d(&[0.], &moves, &regressor).unwrap();
        assert_close(
            large.expected_dim[0],
            ordinary.expected_dim[0],
            1e-14,
            0.,
            "regressor units",
        );
        for (fitted, expected) in large.conditional_mean_drift[0].iter().zip(&moves[0]) {
            assert_close(*fitted, *expected, 1e-14, 0., "conditional mean");
        }
    }
    let mut cube = NpvCube::new(1, vec![0.], 4);
    cube.data.fill(1e308);
    let r = calc
        .compute_from_mpor_cubes(&cube, &cube, Some(&cube), 0, None)
        .unwrap();
    assert_eq!(r.conditional_mean_drift[0], [1e308; 4]);
    assert!(r.zero_order_dim[0].is_finite());

    for (dim, df, spread, dt, expected) in [
        (1e308, 1., 1., 1., 1e308),
        (1e200, 1e-200, 1e-200, 1., 1e-200),
        (1e308, 10., 1., 0.01, 1e307),
    ] {
        let mva = compute_mva_from_dim_profile(
            &[0., dt],
            &[dim; 2],
            &[df; 2],
            &[spread; 2],
            None,
            MvaIntegrationRule::Trapezoidal,
        )
        .unwrap();
        assert_close(mva, expected, 1e-15, 0., "trapezoidal MVA");
    }
}

#[test]
fn delta_gamma_mean_retains_offsetting_diagonals_with_correlated_shocks() {
    let gross = 1e16;
    let rho = -0.99999;
    for scale in [0.125, 1., 32.] {
        let r = delta_gamma_var_point(
            &[0., 0.],
            Some(&[vec![gross, 0.], vec![0., (2. - gross) / (scale * scale)]]),
            &[vec![1., scale * rho], vec![scale * rho, scale * scale]],
            0.99,
            DeltaVarMethod::DeltaGammaCornishFisherFull,
            true,
            0.,
            0.,
        )
        .unwrap();
        assert_eq!(r.mean, 1.);
        let variance = 2. + gross * (gross - 2.) * (1. - rho) * (1. + rho);
        assert_close(r.variance, variance, 5e-14, 0., "hedged variance");
    }
}

#[test]
fn common_shock_moments_keep_small_trades_between_gross_hedges() {
    let calc = |d: &[f64], g: &[Vec<f64>]| {
        delta_gamma_var_point(
            d,
            Some(g),
            &vec![vec![1.; d.len()]; d.len()],
            0.99,
            DeltaVarMethod::DeltaGammaCornishFisherFull,
            true,
            0.,
            0.,
        )
        .unwrap()
    };
    let expected = calc(&[1.], &[vec![1.]]);
    for mut d in [[1e16, 1., -1e16], [-1e16, 1., 1e16]] {
        for _ in 0..3 {
            d.rotate_left(1);
            let mut g = vec![vec![0.; 3]; 3];
            for i in 0..3 {
                g[i][i] = d[i];
            }
            assert_eq!(calc(&d, &g), expected);
        }
    }
}

fn opposing_gammas<T: Real>(
    gross: f64,
    scale: T,
    dx: T,
    covariance: T,
) -> ql_xva::DeltaGammaVarPoint<T> {
    let zero = T::zero();
    delta_gamma_var_point(
        &[zero; 2],
        Some(&[vec![scale * gross, zero], vec![zero, scale * (2. - gross)]]),
        &[vec![scale + dx, covariance], vec![covariance, scale]],
        0.99,
        DeltaVarMethod::DeltaGammaCornishFisherFull,
        true,
        0.,
        0.,
    )
    .unwrap()
}

#[test]
fn two_factor_cornish_fisher_keeps_shape_and_scale_risks_separate() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let c = J::from_f64;
    let x = J {
        v: Dual2::variable(0., 0),
        dv: Dual2::one(),
    };
    // At a single Gaussian shock both standardized shape derivatives
    // vanish. The fourth cumulant is 12 - 6 (det(ΓΣ) / variance)².
    let gross = 1e8;
    let r = opposing_gammas(gross, c(1.), c(0.), x + 1.);
    assert_eq!(r.skewness.dv.val, 0.);
    assert_eq!(r.excess_kurtosis.dv.val, 0.);
    let curvature = -12. * (gross * (gross - 2.)).powi(2);
    assert_close(r.excess_kurtosis.dv.d1[0], curvature, 1e-14, 0., "shape");

    // Scaling both gamma and covariance by s multiplies the whole
    // quadratic P&L by s², so VaR has zero third derivative.
    for unit in [1., 2f64.powi(-64)] {
        let s = (x + 1.) * unit;
        let r = opposing_gammas(1e16, s, c(0.), s * -0.5);
        assert_eq!(r.var.dv.val, 2. * r.var.v.val);
        assert_eq!(r.var.dv.d1[0], 2. * r.var.v.val);
        assert_eq!(r.var.dv.d2[0][0], 0.);
    }
}

#[test]
fn three_factor_pure_gamma_var_scales_quadratically() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let s = J {
        v: Dual2::variable(1., 0),
        dv: Dual2::one(),
    };
    let mut gamma = vec![vec![J::zero(); 3]; 3];
    for (i, g) in [1e16, 2e16, -1e16].into_iter().enumerate() {
        gamma[i][i] = s * g;
    }
    for rho in [-0.3, 0., 0.999_999, 1.] {
        let mut cov = vec![vec![s * rho; 3]; 3];
        for (i, row) in cov.iter_mut().enumerate() {
            row[i] = s;
        }
        let p = delta_gamma_var_point(
            &[J::zero(); 3],
            Some(&gamma),
            &cov,
            0.99,
            DeltaVarMethod::DeltaGammaCornishFisherFull,
            true,
            0.,
            0.,
        )
        .unwrap();
        // X scales as √s, gamma as s, so every path scales as s².
        assert_eq!(p.var.dv.d2[0][0], 0.);
    }
}

#[test]
fn delta_normal_dim_matches_the_quoted_covariance_of_a_three_to_one_spread() {
    let edge = 0.03_f64.next_down();
    for r in [edge, 0.03 * (1. - 1e-8)] {
        let p = delta_gamma_var_point(
            &[1e8, -3e8],
            None,
            &[vec![0.09, r], vec![r, 0.01_f64.next_down()]],
            0.99,
            DeltaVarMethod::DeltaNormal,
            false,
            0.,
            0.,
        )
        .unwrap();
        let gap = 3. * 2f64.powi(-58) + 6. * (edge - r);
        assert_close(p.variance, 1e16 * gap, 1e-14, 0., "spread variance");
        assert_close(
            p.var,
            p.effective_multiplier * 1e8 * gap.sqrt(),
            1e-14,
            0.,
            "spread VaR",
        );
    }
}

#[test]
fn outward_rounding_keeps_the_same_projected_spread_in_all_dim_methods() {
    // At the tolerated outward quote the projected factors are 0.3 and 0.7.
    let r = 0.21_f64.next_up().next_up();
    let cov = [vec![0.09, r], vec![r, 0.49]];
    let weights = [1e8_f64 / 0.3, -1e8 / 0.7];
    let net = weights[0].mul_add(0.3, -1e8) + weights[1].mul_add(0.7, 1e8);
    for method in [
        DeltaVarMethod::DeltaGammaNormal,
        DeltaVarMethod::DeltaGammaCornishFisherFull,
    ] {
        for gamma in [0., 1.] {
            let p = delta_gamma_var_point(
                &weights,
                Some(&[vec![gamma, 0.], vec![0., 0.]]),
                &cov,
                0.99,
                method,
                true,
                0.,
                0.,
            )
            .unwrap();
            let tr = gamma * 0.09;
            assert_close(
                p.variance,
                net * net + 0.5 * tr * tr,
                1e-14,
                0.,
                "projected variance",
            );
        }
    }
}

#[test]
fn independent_linear_and_squared_shocks_retain_small_third_var_derivatives() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let s = J {
        v: Dual2::variable(1., 0),
        dv: Dual2::one(),
    };
    let c = J::from_f64;
    let g = 1e16;
    let d = 1e12;
    let p = delta_gamma_var_point(
        &[s * d, c(0.)],
        Some(&[vec![c(0.), c(0.)], vec![c(0.), s * g]]),
        &[vec![s, c(0.)], vec![c(0.), s]],
        0.99,
        DeltaVarMethod::DeltaGammaCornishFisherFull,
        true,
        0.,
        0.,
    )
    .unwrap();
    // In the independent case the tail is g s² F(u/s)/√2. Differentiating
    // three times at one gives −g u³ F'''(u)/√2 with u = 2(d/g)².
    let z = ql_math::try_inv_norm_cdf_f64(0.99).unwrap();
    let u = 2. * (d / g).powi(2);
    let deriv = |a: f64| a * (a - 1.) * (a - 2.) * (1. + u).powf(a - 3.);
    let third = z * deriv(0.5)
        + 2_f64.sqrt() * (z * z - 1.) / 3. * deriv(-1.)
        + 0.5 * z * (z * z - 3.) * deriv(-1.5)
        - 2. * z * (2. * z * z - 5.) / 9. * deriv(-2.5);
    assert_close(
        p.var.dv.d2[0][0],
        -g * u.powi(3) * third / 2_f64.sqrt(),
        1e-6,
        0.,
        "third VaR",
    );
}

#[test]
fn nearly_cancelled_spread_has_the_shape_of_one_normal_plus_its_square() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let c = J::from_f64;
    // Y = X - nZ, P&L = cash (Y + Y²/2). The binary inputs give V = Var(Y)
    // exactly. Excess kurtosis is 12 - 48/(2+V)² and dV/dVar(X) = 1.
    for (n, x, y, r, v) in [
        (1., 1., 1., 1_f64.next_down(), f64::EPSILON),
        (
            3.,
            1.,
            1. / 9.,
            (1_f64 / 3.).next_down(),
            7. * 2f64.powi(-54),
        ),
        (
            3.,
            0.09,
            0.01_f64.next_down(),
            0.03_f64.next_down(),
            3. * 2f64.powi(-58),
        ),
    ] {
        let x = J {
            v: Dual2::variable(x, 0),
            dv: Dual2::one(),
        };
        let r = c(r);
        for cash in [1., 2f64.powi(-380), 2f64.powi(380)] {
            let g = c(cash);
            let p = delta_gamma_var_point(
                &[g, -g * n],
                Some(&[vec![g, -g * n], vec![-g * n, g * (n * n)]]),
                &[vec![x, r], vec![r, c(y)]],
                0.99,
                DeltaVarMethod::DeltaGammaCornishFisherFull,
                true,
                0.,
                0.,
            )
            .unwrap();
            let e = p.excess_kurtosis;
            let w = 2. + v;
            assert_close(e.v.val, 12. * v * (4. + v) / (w * w), 2e-13, 0., "kurtosis");
            assert_close(e.dv.val, 96. / w.powi(3), 2e-13, 0., "slope");
            assert_close(e.dv.d1[0], -288. / w.powi(4), 2e-13, 0., "curvature");
            assert_close(e.dv.d2[0][0], 1152. / w.powi(5), 2e-13, 0., "third");
        }
    }
}

#[test]
fn kurtosis_retains_a_new_gamma_on_the_orthogonal_shock() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let t = J {
        v: Dual2::variable(0., 0),
        dv: Dual2::one(),
    };
    let r = J::from_f64(1_f64.next_down());
    let p = delta_gamma_var_point(
        &[J::one(), -J::one()],
        Some(&[vec![t + 1., t - 1.], vec![t - 1., t + 1.]]),
        &[vec![t + 1., r], vec![r, t + 1.]],
        0.99,
        DeltaVarMethod::DeltaGammaCornishFisherFull,
        true,
        0.,
        0.,
    )
    .unwrap();
    // U = X-Y and W = X+Y are independent with variances u = ε+2t
    // and w = 4-ε+2t. P&L = U + (U²+tW²)/2. Differentiate
    // (12u³+3u⁴+3t⁴w⁴)/(u+u²/2+t²w²/2)² three times at zero.
    assert_close(p.excess_kurtosis.dv.d2[0][0], 2016., 1e-13, 0., "third");
}

#[test]
fn covariance_risk_preserves_mixed_zeros_and_quadratic_var_homogeneity() {
    type J = ql_ad::Jet1<Dual2<2>>;
    let s = J::variable(Dual2::one());
    let x = J::constant(Dual2::variable(0., 0));
    let y = J::constant(Dual2::variable(0., 1));
    let r = s * (1. - 1e-8_f64).next_down() + y;
    let p = opposing_gammas(1e8, s, x, r);
    // Diagonal gamma gives no product of the covariance and first variance.
    assert_eq!(p.variance.v.d2[0][1], 0.);
    // The second partials of a degree-two function are scale invariant.
    assert_eq!(p.var.dv.d2[0][1], 0.);
}

#[test]
fn opposing_gammas_keep_the_third_covariance_derivative() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let x = J {
        v: Dual2::variable(0., 0),
        dv: Dual2::one(),
    };
    let r = J::from_f64((1. - 1e-8_f64).next_down());
    let p = opposing_gammas(1e8, J::one(), x, r);
    // Exact rational differentiation of 12 - 6(D/V)² at x = 1 with
    // D = g(2-g)(x-r²), V = (gx+2-g)²/2-D.
    assert_close(
        p.excess_kurtosis.dv.d2[0][0],
        6.8571101528866265,
        1e-10,
        0.,
        "third",
    );
}

#[test]
fn third_partials_of_pure_gamma_var_scale_inversely() {
    type I = ql_ad::Jet1<Dual2<1>>;
    type J = ql_ad::Jet1<I>;
    let s = J::variable(I::one());
    let x = J::constant(I {
        v: Dual2::variable(0., 0),
        dv: Dual2::one(),
    });
    let r = s * (1. - 1e-8_f64).next_down();
    let p = opposing_gammas(1e8, s, x, r);
    // VaR(sΓ, sΣ+xE) = s² VaR(Γ, Σ+(x/s)E). Three x partials give a 1/s factor.
    assert_close(
        p.var.dv.dv.d2[0][0],
        -p.var.v.dv.d2[0][0],
        1e-12,
        0.,
        "degree -1",
    );
}

#[test]
fn delta_gamma_dim_retains_curvature_after_a_factor_hedge() {
    let f = Dual2::<2>::from_value;
    for sign in [1., -1.] {
        for gross in [1e9, 1e16] {
            let v = Dual2::variable(1., 0);
            let g = Dual2::variable(2. - gross, 1);
            let r = delta_gamma_var_point(
                &[f(0.), f(0.)],
                Some(&[vec![f(gross), f(0.)], vec![f(0.), g]]),
                &[vec![v, v * sign], vec![v * sign, v]],
                0.99,
                DeltaVarMethod::DeltaGammaCornishFisherFull,
                true,
                0.,
                0.,
            )
            .unwrap();
            // Both branches reduce to one squared normal with coefficient (gross+g)v/2.
            let single = delta_gamma_var_point(
                &[f(0.)],
                Some(&[vec![f(gross) + g]]),
                &[vec![v]],
                0.99,
                DeltaVarMethod::DeltaGammaCornishFisherFull,
                true,
                0.,
                0.,
            )
            .unwrap();
            for (x, y) in [
                (r.mean, single.mean),
                (r.variance, single.variance),
                (r.skewness, single.skewness),
                (r.excess_kurtosis, single.excess_kurtosis),
                (r.var, single.var),
            ] {
                for (u, w) in [x.val, x.d1[0], x.d1[1], x.d2[0][0], x.d2[0][1], x.d2[1][1]]
                    .into_iter()
                    .zip([y.val, y.d1[0], y.d1[1], y.d2[0][0], y.d2[0][1], y.d2[1][1]])
                {
                    assert_close(u, w, 1e-12, 1e-12, "one-factor gamma");
                }
            }
        }
    }
}

#[test]
fn covariance_validation_and_scaled_chi_square_moments_cover_extreme_units() {
    let delta = |cov: &[Vec<f64>]| {
        delta_gamma_var_point(
            &[1., -1.],
            None,
            cov,
            0.99,
            DeltaVarMethod::DeltaNormal,
            false,
            1e-12,
            1e-16,
        )
    };
    for covariance in [
        [vec![1e-20, 2e-20], vec![2e-20, 1e-20]],
        [vec![1e-40, 1e-20], vec![1e-20, 0.]],
        [vec![-1e-13, 0.], vec![0., 1.]],
    ] {
        assert!(delta(&covariance).is_err());
    }
    assert!(delta(&[vec![1e-32, 1e-16], vec![1e-16, 1.]]).is_ok());
    // A computed covariance may round by one ULP at the PSD boundary.
    let near = 1.0_f64.next_up();
    assert!(delta(&[vec![1., near], vec![near, 1.]]).unwrap().variance >= 0.);
    for rho in [1_f64.next_down(), 1., near] {
        let gross = 1e8;
        let r = delta_gamma_var_point(
            &[1., -1.],
            Some(&[vec![gross, 0.], vec![0., -gross]]),
            &[vec![1., rho], vec![rho, 1.]],
            0.99,
            DeltaVarMethod::DeltaGammaNormal,
            false,
            0.,
            0.,
        )
        .unwrap();
        let gap = (1. - rho).max(0.);
        assert_close(
            r.variance,
            gap * (2. + gross * gross * (1. + rho)),
            1e-14,
            0.,
            "outward covariance rounding",
        );
    }
    let point = |gamma: f64, eps: f64| {
        delta_gamma_var_point(
            &[0.],
            Some(&[vec![gamma]]),
            &[vec![1.]],
            0.99,
            DeltaVarMethod::DeltaGammaCornishFisherFull,
            true,
            eps,
            1e-290,
        )
    };
    for gamma in [1e-120, 1e120, -1e120] {
        let r = point(gamma, 1e-290).unwrap();
        assert_close(r.mean / gamma, 0.5, 1e-14, 0., "mean");
        assert_close(r.variance / gamma / gamma, 0.5, 1e-14, 0., "variance");
        assert_close(
            r.skewness,
            gamma.signum() * 8.0_f64.sqrt(),
            1e-14,
            0.,
            "skew",
        );
        assert_close(r.excess_kurtosis, 12., 1e-14, 0., "excess kurtosis");
    }
    assert!(point(1., f64::NAN).is_err());
    assert!(point(1., -1.).is_err());
    assert!(point(1e308, 1e-12).is_err());

    let _guard = TapeScope::guard();
    let g = TapeScope::with_active(|t| t.input(1e308));
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        delta_gamma_var_point(
            &[TapeVar::zero()],
            Some(&[vec![g]]),
            &[vec![TapeVar::one()]],
            0.99,
            DeltaVarMethod::DeltaGammaNormal,
            true,
            1e-12,
            1e-16,
        )
        .is_err()
    );
    assert_eq!(before, TapeScope::with_active(|t| t.len()));
}

#[test]
fn migration_losses_are_invariant_to_a_large_riskless_position() {
    let calc = CreditMigrationCalculator::new(CreditMigrationConfig {
        transition_matrix: vec![vec![0.5, 0.5], vec![0., 1.]],
        horizon_scaling: TransitionHorizonScaling::DiscretePower(1),
        copula: CreditCopulaSpec::SingleFactor {
            loadings: vec![0.; 2],
        },
        confidence: 0.75,
        n_paths: 16,
        seed: 42,
        antithetic: true,
    })
    .unwrap();
    let constant = CreditMigrationObligor {
        name: "fixed".into(),
        initial_rating: 0,
        current_value: 1e20,
        state_horizon_values: vec![1e20; 2],
    };
    for carry in [0., 0.25] {
        let binary = CreditMigrationObligor {
            name: "binary".into(),
            initial_rating: 0,
            current_value: 1. - carry,
            state_horizon_values: vec![1., 0.],
        };
        let r = calc.evaluate(&[constant.clone(), binary]).unwrap();
        assert_eq!(r.expected_carry_pnl, carry);
        assert_eq!(r.expected_default_only_pnl, -0.5);
        assert_eq!(r.expected_total_pnl, carry - 0.5);
        assert_eq!(r.portfolio_value_std, 0.5);
        assert_eq!(r.credit_var, 1. - carry);
        assert_eq!(r.credit_es, 1. - carry);
        assert_eq!(r.unexpected_loss_es, 0.5);
    }
}

#[test]
fn migration_preserves_tiny_tail_thresholds_and_full_scale_loss_moments() {
    let threshold =
        CreditMigrationCalculator::ordered_probit_thresholds(&[vec![1e-18, 1.], vec![0., 1.]])
            .unwrap();
    assert_eq!(threshold[0][0], f64::INFINITY);
    assert_eq!(threshold[0][1], -inv_norm_cdf_f64(1e-18));

    let config = CreditMigrationConfig {
        transition_matrix: vec![vec![0.5, 0.5], vec![0., 1.]],
        horizon_scaling: TransitionHorizonScaling::DiscretePower(1),
        copula: CreditCopulaSpec::SingleFactor { loadings: vec![0.] },
        confidence: 0.75,
        n_paths: 16,
        seed: 42,
        antithetic: true,
    };
    let calc = CreditMigrationCalculator::new(config.clone()).unwrap();
    for scale in [1e-200, 1., 1e160, 1e308] {
        let r = calc
            .evaluate(&[CreditMigrationObligor {
                name: "binary".into(),
                initial_rating: 0,
                current_value: scale,
                state_horizon_values: vec![scale, 0.],
            }])
            .unwrap();
        // Each antithetic pair contains one default and one survivor.
        assert_close(r.expected_portfolio_value / scale, 0.5, 1e-15, 0., "mean");
        assert_close(
            r.portfolio_value_std / scale,
            0.5,
            1e-15,
            0.,
            "standard deviation",
        );
        assert_eq!(r.credit_es, scale);
    }
    assert!(
        CreditMigrationCalculator::new(CreditMigrationConfig {
            n_paths: usize::MAX,
            ..config.clone()
        })
        .is_err()
    );

    let factors = |rho: f64, x: f64| {
        CreditMigrationCalculator::new(CreditMigrationConfig {
            copula: CreditCopulaSpec::MultiFactor {
                factor_correlation: vec![vec![1., rho, x], vec![rho, 1., 0.], vec![x, 0., 1.]],
                loadings: vec![vec![0.1, 0., 0.]],
            },
            ..config.clone()
        })
    };
    for sign in [1., -1.] {
        assert!(factors(sign, 0.).is_ok());
        assert!(factors(sign, 1e-14).is_err());
        assert!(factors(sign * 1.0_f64.next_up(), 0.).is_err());
        assert!(factors(sign * 1.0_f64.next_down(), 1e-10).is_ok());
    }
}
