use ql_ad::Dual2;
use ql_mc::PhiloxRng;
use ql_xva::{
    AbsdeSimmXvaError, AnticipatedBsdeXvaSpec, CsaMarginCallRegime, MporCashflowMode,
    PathwiseDynamicSimmMvaSpec, PrudentValuationAvaSpec, SimmMvaSensitivitySpec,
    SimmRiskClassBucketSpec, SimmRiskClassConfig, ZeroToParJacobian, certify_absde_twin_mc_error,
    compute_crr_art105_ava_mori, compute_pathwise_dynamic_simm_mva,
    compute_simm_mva_from_sensitivities, fit_hermite_ridge_regression,
    par_swap_rates_from_zero_pillars, solve_anticipated_bsde_xva, solve_picard_reference_bsde_xva,
};

fn build_multi_factor_absde_fixture(
    fungible_capital_offset: bool,
    borrowing_spread: f64,
    lending_spread: f64,
    hurdle_rate: f64,
) -> AnticipatedBsdeXvaSpec {
    let n_steps = 12_usize; // quarterly over 3Y
    let nt = n_steps + 1;
    let n_paths = 1_600_usize;
    let state_dim = 2_usize;
    let dt = 0.25_f64;
    let times: Vec<f64> = (0..nt).map(|k| k as f64 * dt).collect();

    let rng = PhiloxRng::new(0x0002_4011_3314_u64);
    let mut states = vec![0.0; nt * n_paths * state_dim];
    let mut clean_mtm = vec![0.0; nt * n_paths];
    let mut collateral = vec![0.0; nt * n_paths];
    let mut initial_margin = vec![0.0; nt * n_paths];
    let mut short_rates = vec![0.03; nt * n_paths];
    let bank_hazard_rates = vec![0.012; nt * n_paths];
    let mut cpty_hazard_rates = vec![0.022; nt * n_paths];

    let kappa_1 = 0.25_f64;
    let kappa_2 = 0.60_f64;
    let vol_1 = 0.012_f64;
    let vol_2 = 0.25_f64;

    for p in 0..n_paths {
        let mut x1 = 0.0_f64;
        let mut x2 = 0.0_f64;
        for (k, &t) in times.iter().enumerate() {
            let rem = (3.0 - t).max(0.0);
            let idx = k * n_paths + p;
            states[idx * state_dim] = x1;
            states[idx * state_dim + 1] = x2;

            // Multi-factor swap + cross-currency style exposure with positive drift so FCA is active.
            let v = rem * (4.5 + 180.0 * x1 + 14.0 * x2);
            clean_mtm[idx] = v;
            // Partial threshold CSA leaving realistic uncollateralized positive & negative exposure.
            collateral[idx] = if v > 8.0 {
                v - 8.0
            } else if v < -8.0 {
                v + 8.0
            } else {
                0.0
            };
            initial_margin[idx] = 3.5 * rem.sqrt() * (1.0 + 0.20 * x2.abs());
            short_rates[idx] = (0.03 + 0.5 * x1).max(0.001);
            cpty_hazard_rates[idx] = (0.022 + 0.008 * x2.max(-1.5)).max(0.002);

            if k < n_steps {
                let z = rng.normal4(p as u64, k as u32);
                x1 = x1 * (-kappa_1 * dt).exp() + vol_1 * dt.sqrt() * z[0];
                x2 = x2 * (-kappa_2 * dt).exp()
                    + vol_2 * dt.sqrt() * (0.35 * z[0] + 0.9367496997597597 * z[1]);
            }
        }
    }

    AnticipatedBsdeXvaSpec {
        times,
        n_paths,
        state_dim,
        states,
        clean_mtm,
        collateral,
        initial_margin,
        short_rates,
        bank_hazard_rates,
        cpty_hazard_rates,
        bank_lgd: 0.60,
        cpty_lgd: 0.60,
        bilateral_default: false,
        borrowing_spread,
        lending_spread,
        im_funding_spread: 0.0085,
        hurdle_rate,
        kva_confidence_alpha: 0.975,
        lookahead_steps_1y: 4,
        fungible_capital_offset,
        unhedged_clean_fraction: 0.10,
        polynomial_degree: 2,
        ridge_lambda: 1e-8,
        huber_epsilon: 1e-4,
        default_jump_seed: 0xABCD_1234,
    }
}

#[test]
fn absde_single_sweep_matches_picard_reference_without_outer_loops() {
    let spec = build_multi_factor_absde_fixture(true, 0.015, 0.004, 0.10);

    let absde = solve_anticipated_bsde_xva(&spec).expect("single-sweep ABSDE should succeed");
    assert_eq!(absde.backward_sweeps, 1);
    assert!(absde.ca_t0 > 0.0 && absde.kva_t0 > 0.0 && absde.ec_t0 > 0.0);

    // 1-iteration Picard ignores coupled future CA/KVA offsets, whereas 8 Picard sweeps contract
    // tightly onto the exact single-sweep ABSDE solution.
    let picard_1 =
        solve_picard_reference_bsde_xva(&spec, 1, 0.0).expect("1-step Picard should succeed");
    let picard_ref =
        solve_picard_reference_bsde_xva(&spec, 8, 1e-10).expect("multi-step Picard should succeed");
    assert!(picard_ref.backward_sweeps > 1);

    let err_1 = (picard_1.total_xva_t0 - absde.total_xva_t0).abs() / absde.total_xva_t0;
    let rel_ca = (picard_ref.ca_t0 - absde.ca_t0).abs() / absde.ca_t0;
    let rel_kva = (picard_ref.kva_t0 - absde.kva_t0).abs() / absde.kva_t0;
    let rel_total = (picard_ref.total_xva_t0 - absde.total_xva_t0).abs() / absde.total_xva_t0;

    assert!(
        err_1 > rel_total * 50.0,
        "Picard iteration must materially contract toward ABSDE: err_1={err_1:.3e}, rel_total={rel_total:.3e}"
    );
    assert!(
        rel_ca < 1e-4 && rel_kva < 1e-4 && rel_total < 1e-4,
        "ABSDE vs Picard parity violated: rel_ca={rel_ca:.3e}, rel_kva={rel_kva:.3e}, rel_total={rel_total:.3e}"
    );
}

#[test]
fn fungible_capital_offset_and_zero_funding_hurdle_reduction_invariants() {
    let spec_fungible = build_multi_factor_absde_fixture(true, 0.018, 0.005, 0.11);
    let spec_stacked = build_multi_factor_absde_fixture(false, 0.018, 0.005, 0.11);

    let rep_fungible = solve_anticipated_bsde_xva(&spec_fungible).expect("fungible ABSDE");
    let rep_stacked = solve_anticipated_bsde_xva(&spec_stacked).expect("non-fungible ABSDE");

    assert!(
        rep_fungible.kva_t0 < rep_stacked.kva_t0,
        "fungible capital offset max(EC - KVA, 0) must strictly reduce KVA ({:.6} vs {:.6})",
        rep_fungible.kva_t0,
        rep_stacked.kva_t0
    );
    assert!(
        rep_fungible.fca_t0 < rep_stacked.fca_t0,
        "fungible CA + KVA reserve offset must strictly reduce borrowing FCA ({:.6} vs {:.6})",
        rep_fungible.fca_t0,
        rep_stacked.fca_t0
    );

    // Exact linear component conservation at t0.
    let decomp_sum = rep_fungible.cva_t0 - rep_fungible.dva_t0 + rep_fungible.fca_t0
        - rep_fungible.fba_t0
        + rep_fungible.mva_t0;
    assert!(
        (rep_fungible.ca_t0 - decomp_sum).abs() < 1e-12,
        "CA decomposition mismatch: ca={} vs sum={decomp_sum}",
        rep_fungible.ca_t0
    );

    // Setting borrowing/lending spreads and hurdle rate to zero reduces cleanly to unilateral CVA + MVA.
    let spec_cva_mva = build_multi_factor_absde_fixture(true, 0.0, 0.0, 0.0);
    let rep_cva_mva = solve_anticipated_bsde_xva(&spec_cva_mva).expect("zero-spread/hurdle ABSDE");
    assert!(rep_cva_mva.kva_t0.abs() < 1e-15);
    assert!(rep_cva_mva.fca_t0.abs() < 1e-15 && rep_cva_mva.fba_t0.abs() < 1e-15);
    assert!(rep_cva_mva.dva_t0.abs() < 1e-15);
    assert!(
        (rep_cva_mva.ca_t0 - (rep_cva_mva.cva_t0 + rep_cva_mva.mva_t0)).abs() < 1e-12,
        "zero funding/hurdle must reduce to unilateral CVA + MVA: ca={} vs cva+mva={}",
        rep_cva_mva.ca_t0,
        rep_cva_mva.cva_t0 + rep_cva_mva.mva_t0
    );
    assert!((rep_cva_mva.total_xva_t0 - (rep_cva_mva.cva_t0 + rep_cva_mva.mva_t0)).abs() < 1e-12);
}

#[test]
fn twin_mc_regression_certificate_matches_analytical_l2_error_and_decreases_by_degree() {
    let n_train = 4_000_usize;
    let n_eval = 6_000_usize;
    let sigma_noise = 0.35_f64;
    let rng = PhiloxRng::new(0x7714_9988);

    // Analytical nonlinear conditional expectation: g*(x) = 1.2 + 0.8 x + 0.45 (x^2 - 1) + 0.25 (x^3 - 3x) + 0.06 cos(1.5 x)
    let true_g = |x: f64| -> f64 {
        1.2 + 0.8 * x + 0.45 * (x * x - 1.0) + 0.25 * (x * x * x - 3.0 * x) + 0.06 * (1.5 * x).cos()
    };

    let mut x_train = Vec::with_capacity(n_train);
    let mut y_train = Vec::with_capacity(n_train);
    for p in 0..n_train {
        let z = rng.normal4(p as u64, 10);
        let x = z[0];
        x_train.push(x);
        y_train.push(true_g(x) + sigma_noise * z[1]);
    }

    let mut x_eval = Vec::with_capacity(n_eval);
    let mut y_twin_1 = Vec::with_capacity(n_eval);
    let mut y_twin_2 = Vec::with_capacity(n_eval);
    let mut g_exact = Vec::with_capacity(n_eval);
    for p in 0..n_eval {
        let z = rng.normal4(p as u64, 20);
        let x = z[0];
        let gx = true_g(x);
        x_eval.push(x);
        g_exact.push(gx);
        y_twin_1.push(gx + sigma_noise * z[1]);
        y_twin_2.push(gx + sigma_noise * z[2]);
    }

    let mut twin_estimates = Vec::new();
    for deg in 1..=3 {
        let g_hat = fit_hermite_ridge_regression(&x_train, &y_train, &x_eval, 1, deg, 1e-9)
            .expect("Hermite regression should succeed");
        let cert = certify_absde_twin_mc_error(&g_hat, &y_twin_1, &y_twin_2)
            .expect("twin-MC certificate should succeed");

        let exact_l2_sq: f64 = g_hat
            .iter()
            .zip(&g_exact)
            .map(|(gh, ge)| (gh - ge) * (gh - ge))
            .sum::<f64>()
            / n_eval as f64;

        let z_score = (cert.l2_error_squared - exact_l2_sq).abs() / cert.standard_error;
        assert!(
            z_score <= 2.5,
            "degree {deg}: twin-MC L2^2 {:.6e} outside 2.5 SE ({:.6e}) of exact {:.6e} (z={z_score:.2})",
            cert.l2_error_squared,
            cert.standard_error,
            exact_l2_sq
        );
        assert!(
            (cert.conditional_noise_variance - sigma_noise * sigma_noise).abs() < 0.015,
            "twin-MC noise variance {:.4} should match sigma^2 = {:.4}",
            cert.conditional_noise_variance,
            sigma_noise * sigma_noise
        );
        twin_estimates.push(cert.l2_error_squared);
    }

    assert!(
        twin_estimates[2] < twin_estimates[1] && twin_estimates[1] < twin_estimates[0],
        "twin-MC L2 error must decrease monotonically across degrees 1 -> 2 -> 3: {twin_estimates:?}"
    );
}

#[test]
fn twin_mc_preserves_signed_products_and_scaled_sampling_error() {
    let zero = [0.0; 2];
    for x in [1e-100, 1e100, 1.5e154] {
        let report = certify_absde_twin_mc_error(&[x, 0.0], &zero, &zero).unwrap();
        let expected = 0.5 * x * x;
        assert_eq!(report.l2_error_squared, expected);
        assert_eq!(report.standard_error, expected);
        assert_eq!(report.conditional_noise_variance, 0.0);
    }

    let x = 8e153;
    let report = certify_absde_twin_mc_error(&zero, &[x; 2], &[-x; 2]).unwrap();
    assert_eq!(report.l2_error_squared, -x * x);
    assert_eq!(report.l2_rmse, 0.0);
    assert_eq!(report.standard_error, 0.0);
    assert_eq!(report.conditional_noise_variance, 2.0 * x * x);

    let tiny = f64::from_bits(2).sqrt();
    let a = [0.0, tiny];
    let b = [2e154, tiny];
    let report = certify_absde_twin_mc_error(&zero, &a, &b).unwrap();
    assert_eq!(report, certify_absde_twin_mc_error(&zero, &b, &a).unwrap());
    assert_eq!(report.l2_error_squared, f64::from_bits(1));
    assert_eq!(report.standard_error, f64::from_bits(1));
    assert_eq!(report.conditional_noise_variance, 1e308);

    for (g, y) in [(1.5e154, 0.0), (1e200, 0.0), (0.0, 1e200)] {
        assert!(matches!(
            certify_absde_twin_mc_error(&[g; 2], &[y; 2], &zero),
            Err(AbsdeSimmXvaError::NonFiniteExposure(_))
        ));
    }
}

fn build_six_class_simm_fixture(
    tenors: &[f64],
    zero_rates: &[f64],
) -> ([SimmRiskClassConfig; 6], ZeroToParJacobian) {
    let k = tenors.len();
    let jac = ZeroToParJacobian::from_par_swap_zero_pillars(tenors, zero_rates, 2)
        .expect("IR zero-to-par Jacobian");

    let mut ir_intra = vec![vec![1.0; k]; k];
    for i in 0..k {
        for j in 0..k {
            if i != j {
                ir_intra[i][j] = (-0.12 * (tenors[i] - tenors[j]).abs()).exp().max(0.40);
            }
        }
    }
    let ir_cfg = SimmRiskClassConfig {
        buckets: vec![SimmRiskClassBucketSpec {
            risk_weights: vec![50.0; k],
            concentration_threshold: 250.0,
            intra_corr: ir_intra,
        }],
        inter_bucket_corr: vec![vec![1.0]],
    };

    let single_factor_class = |rw: f64, thr: f64| SimmRiskClassConfig {
        buckets: vec![SimmRiskClassBucketSpec {
            risk_weights: vec![rw],
            concentration_threshold: thr,
            intra_corr: vec![vec![1.0]],
        }],
        inter_bucket_corr: vec![vec![1.0]],
    };

    let configs = [
        ir_cfg,
        single_factor_class(85.0, 50.0),
        single_factor_class(140.0, 25.0),
        single_factor_class(22.0, 120.0),
        single_factor_class(18.0, 80.0),
        single_factor_class(7.5, 400.0),
    ];
    (configs, jac)
}

#[test]
fn csa_margin_regimes_mpor_cashflow_spike_and_zero_to_par_jacobian_parity() {
    let tenors = vec![0.5, 1.0, 2.0, 3.0, 5.0, 10.0];
    let zero_rates = vec![0.030, 0.031, 0.033, 0.0345, 0.036, 0.038];
    let (risk_classes, ir_jac) = build_six_class_simm_fixture(&tenors, &zero_rates);

    // 1. Verify ZeroToParJacobian pullback < 1e-8 parity against bumped & rebootstrapped par swaps!
    let price_off_market_book = |z: &[f64]| -> f64 {
        let eval_df = |t: f64| -> f64 {
            let k = tenors.len();
            let z_t = if t <= tenors[0] {
                z[0]
            } else if t >= tenors[k - 1] {
                z[k - 1]
            } else {
                let hi = tenors.partition_point(|&tau| tau < t);
                let lo = hi - 1;
                let w = (t - tenors[lo]) / (tenors[hi] - tenors[lo]);
                z[lo] * (1.0 - w) + z[hi] * w
            };
            (-z_t * t).exp()
        };
        // Netting set of off-market payer & receiver swaps across multiple maturities.
        let mut pv = 0.0;
        for &(notional, fixed_rate, mat, is_payer) in &[
            (10_000.0_f64, 0.028_f64, 5.0_f64, true),
            (6_500.0_f64, 0.041_f64, 10.0_f64, false),
            (4_000.0_f64, 0.032_f64, 2.5_f64, true),
        ] {
            let n_cpn = (mat * 2.0).round() as usize;
            let mut fixed_leg = 0.0;
            for c in 1..=n_cpn {
                let u = c as f64 * 0.5;
                fixed_leg += 0.5 * fixed_rate * eval_df(u);
            }
            let flt_leg = 1.0 - eval_df(mat);
            let sign = if is_payer { 1.0 } else { -1.0 };
            pv += notional * sign * (flt_leg - fixed_leg);
        }
        pv
    };

    let eps_zero = 1e-5;
    let mut s_zero = vec![0.0; tenors.len()];
    for (j, sz) in s_zero.iter_mut().enumerate() {
        let mut z_p1 = zero_rates.clone();
        let mut z_m1 = zero_rates.clone();
        let mut z_p2 = zero_rates.clone();
        let mut z_m2 = zero_rates.clone();
        z_p1[j] += eps_zero;
        z_m1[j] -= eps_zero;
        z_p2[j] += 2.0 * eps_zero;
        z_m2[j] -= 2.0 * eps_zero;
        *sz = (-price_off_market_book(&z_p2) + 8.0 * price_off_market_book(&z_p1)
            - 8.0 * price_off_market_book(&z_m1)
            + price_off_market_book(&z_m2))
            / (12.0 * eps_zero);
    }
    let s_par_pullback = ir_jac
        .pullback_zero_to_par(&s_zero)
        .expect("pullback should succeed");

    let eps_par = 1e-5;
    let base_par = par_swap_rates_from_zero_pillars(&tenors, &zero_rates, 2).expect("base par");
    for m in 0..tenors.len() {
        let eval_par_shift = |shift: f64| -> f64 {
            let mut par_s = base_par.clone();
            par_s[m] += shift;
            let z_s = ZeroToParJacobian::bootstrap_zero_rates_from_par_swaps(&tenors, &par_s, 2)
                .expect("bootstrap shifted par curve");
            price_off_market_book(&z_s)
        };
        let fd_par = (-eval_par_shift(2.0 * eps_par) + 8.0 * eval_par_shift(eps_par)
            - 8.0 * eval_par_shift(-eps_par)
            + eval_par_shift(-2.0 * eps_par))
            / (12.0 * eps_par);
        let rel_or_abs = (s_par_pullback[m] - fd_par).abs() / fd_par.abs().max(1.0);
        assert!(
            rel_or_abs < 1e-8,
            "tenor {}: pullback par delta {} vs bumped par swap FD {} (err={rel_or_abs:.3e})",
            tenors[m],
            s_par_pullback[m],
            fd_par
        );
    }

    // 2. Dynamic pathwise 6-class SIMM MVA + all 4 CsaMarginCallRegime orderings + MPoR coupon spike!
    let nt = 10_usize;
    let n_paths = 400_usize;
    let dt = 0.05_f64; // ~12.6 business days step, MPoR = 0.06Y covers 1 lookback step
    let times: Vec<f64> = (1..=nt).map(|k| k as f64 * dt).collect();
    let coupon_step = 4_usize; // bank pays large scheduled coupon at step 4!
    let bank_paid_coupon = 15.0_f64;

    let rng = PhiloxRng::new(0x5144_2026);
    let mut clean_mtm = vec![0.0; nt * n_paths];
    let mut scheduled_cashflows = vec![0.0; nt * n_paths];
    let mut class_sensitivities: [Vec<f64>; 6] = [
        vec![0.0; nt * n_paths * tenors.len()],
        vec![0.0; nt * n_paths],
        vec![0.0; nt * n_paths],
        vec![0.0; nt * n_paths],
        vec![0.0; nt * n_paths],
        vec![0.0; nt * n_paths],
    ];

    for p in 0..n_paths {
        let mut w = 0.0_f64;
        for k in 0..nt {
            let z = rng.normal4(p as u64, k as u32);
            w += dt.sqrt() * z[0];
            // Before coupon_step, upcoming bank-paid coupon depresses ex-ante MTM by -15;
            // once paid at coupon_step, clean ex-dividend MTM jumps up by +15!
            let pre_coupon_liability = if k < coupon_step {
                -bank_paid_coupon
            } else {
                0.0
            };
            clean_mtm[k * n_paths + p] = 18.0 * w + pre_coupon_liability;
            if k == coupon_step {
                scheduled_cashflows[k * n_paths + p] = -bank_paid_coupon;
            }

            let decay = (1.0 - 0.06 * k as f64).max(0.2);
            let ir_base = (k * n_paths + p) * tenors.len();
            for (j, &sz) in s_zero.iter().enumerate() {
                class_sensitivities[0][ir_base + j] = decay * (0.01 * sz) * (1.0 + 0.15 * z[1]);
            }
            class_sensitivities[1][k * n_paths + p] = decay * 1.8 * (1.0 + 0.1 * z[2].abs());
            class_sensitivities[2][k * n_paths + p] = decay * 0.7;
            class_sensitivities[3][k * n_paths + p] = decay * 4.5 * (1.0 + 0.2 * z[3].abs());
            class_sensitivities[4][k * n_paths + p] = decay * 2.2;
            class_sensitivities[5][k * n_paths + p] = decay * 9.0;
        }
    }

    let ir_jacs = vec![ir_jac.clone(); nt];
    let run_case = |regime: CsaMarginCallRegime, mode: MporCashflowMode| {
        let spec = PathwiseDynamicSimmMvaSpec {
            times: times.clone(),
            n_paths,
            mpor_years: 0.06,
            csa_regime: regime,
            mpor_cashflow_mode: mode,
            threshold_cpty: 1.5,
            threshold_bank: 1.5,
            mta: 0.25,
            initial_mtm_t0: -bank_paid_coupon,
            clean_mtm: clean_mtm.clone(),
            scheduled_cashflows: scheduled_cashflows.clone(),
            risk_classes: risk_classes.clone(),
            class_sensitivities: class_sensitivities.clone(),
            ir_zero_to_par_jacobians: Some(ir_jacs.clone()),
            credit_q_zero_to_par_jacobians: None,
            risk_free_rate: 0.03,
            cpty_hazard_rate: 0.02,
            bank_hazard_rate: 0.01,
            cpty_lgd: 0.60,
            im_funding_spread: 0.009,
        };
        compute_pathwise_dynamic_simm_mva(&spec).expect("pathwise SIMM MVA")
    };

    let rep_both_actual = run_case(CsaMarginCallRegime::BothPay, MporCashflowMode::ActualDate);
    let rep_both_sticky = run_case(CsaMarginCallRegime::BothPay, MporCashflowMode::StickyDate);
    let rep_none_actual = run_case(CsaMarginCallRegime::NonePay, MporCashflowMode::ActualDate);
    let rep_we_actual = run_case(CsaMarginCallRegime::WePay, MporCashflowMode::ActualDate);
    let rep_they_actual = run_case(CsaMarginCallRegime::TheyPay, MporCashflowMode::ActualDate);

    assert!(rep_both_actual.mva > 0.0);
    for k in 0..nt {
        assert!(
            rep_they_actual.epe_profile[k] <= rep_none_actual.epe_profile[k] + 1e-12,
            "step {k}: EPE(TheyPay)={} must be <= EPE(NonePay)={}",
            rep_they_actual.epe_profile[k],
            rep_none_actual.epe_profile[k]
        );
        assert!(
            rep_both_actual.epe_profile[k] <= rep_we_actual.epe_profile[k] + 1e-12,
            "step {k}: EPE(BothPay)={} must be <= EPE(WePay)={}",
            rep_both_actual.epe_profile[k],
            rep_we_actual.epe_profile[k]
        );
        assert!(rep_both_actual.im_quantile_95_profile[k] >= rep_both_actual.im_mean_profile[k]);
    }
    assert!(rep_they_actual.cva < rep_none_actual.cva);
    assert!(rep_both_actual.cva < rep_we_actual.cva);

    // At coupon_step, ActualDate pays out the bank coupon while VM reflects pre-coupon MTM,
    // creating a sharp upward exposure spike compared to StickyDate!
    assert!(
        rep_both_actual.epe_profile[coupon_step] > rep_both_sticky.epe_profile[coupon_step] + 8.0,
        "ActualDate coupon spike {} must strictly exceed StickyDate {} at coupon date",
        rep_both_actual.epe_profile[coupon_step],
        rep_both_sticky.epe_profile[coupon_step]
    );
    assert!(rep_both_actual.cva > rep_both_sticky.cva);

    // 3. Generic Dual2<2> MVA sensitivity parity (gradient & Hessian) wrt IR zero sensitivity scale and FX sensitivity!
    let eval_mva_dual2 = |ir_scale: Dual2<2>, fx_sens: Dual2<2>| -> Dual2<2> {
        let mut slices = Vec::with_capacity(3);
        let t_sub = vec![0.25, 0.50, 1.00];
        for (idx_t, _) in t_sub.iter().enumerate() {
            let decay = 1.0 - 0.15 * idx_t as f64;
            let ir_vec: Vec<Dual2<2>> = s_zero
                .iter()
                .map(|&sz| ir_scale * (0.01 * decay * sz))
                .collect();
            slices.push([
                ir_vec,
                vec![Dual2::from_value(1.5 * decay)],
                vec![Dual2::from_value(0.6 * decay)],
                vec![Dual2::from_value(3.2 * decay)],
                vec![Dual2::from_value(1.9 * decay)],
                vec![fx_sens * decay],
            ]);
        }
        let spec_ad = SimmMvaSensitivitySpec {
            times: t_sub,
            risk_classes: risk_classes.clone(),
            slice_sensitivities: slices,
            ir_zero_to_par_jacobians: Some(vec![ir_jac.clone(); 3]),
            risk_free_rate: Dual2::from_value(0.03),
            cpty_hazard_rate: Dual2::from_value(0.02),
            bank_hazard_rate: Dual2::from_value(0.01),
            im_funding_spread: Dual2::from_value(0.009),
        };
        compute_simm_mva_from_sensitivities(&spec_ad)
            .expect("Dual2 SIMM MVA")
            .mva
    };

    let x0 = 1.25_f64;
    let y0 = 11.0_f64;
    let jet = eval_mva_dual2(Dual2::variable(x0, 0), Dual2::variable(y0, 1));

    let f_val = |x: f64, y: f64| eval_mva_dual2(Dual2::from_value(x), Dual2::from_value(y)).val;
    let h1 = 1e-3;
    let fd_dx = (-f_val(x0 + 2.0 * h1, y0) + 8.0 * f_val(x0 + h1, y0) - 8.0 * f_val(x0 - h1, y0)
        + f_val(x0 - 2.0 * h1, y0))
        / (12.0 * h1);
    let fd_dy = (-f_val(x0, y0 + 2.0 * h1) + 8.0 * f_val(x0, y0 + h1) - 8.0 * f_val(x0, y0 - h1)
        + f_val(x0, y0 - 2.0 * h1))
        / (12.0 * h1);

    let h = 5e-3;
    let f_00 = jet.val;
    let fd_dxx = (-f_val(x0 + 2.0 * h, y0) + 16.0 * f_val(x0 + h, y0) - 30.0 * f_00
        + 16.0 * f_val(x0 - h, y0)
        - f_val(x0 - 2.0 * h, y0))
        / (12.0 * h * h);
    let fd_dyy = (-f_val(x0, y0 + 2.0 * h) + 16.0 * f_val(x0, y0 + h) - 30.0 * f_00
        + 16.0 * f_val(x0, y0 - h)
        - f_val(x0, y0 - 2.0 * h))
        / (12.0 * h * h);
    let fd_dxy = (f_val(x0 + h, y0 + h) - f_val(x0 + h, y0 - h) - f_val(x0 - h, y0 + h)
        + f_val(x0 - h, y0 - h))
        / (4.0 * h * h);

    assert!(
        (jet.d1[0] - fd_dx).abs() / fd_dx.abs().max(1.0) < 1e-8,
        "d1[0]={} vs fd={fd_dx}",
        jet.d1[0]
    );
    assert!(
        (jet.d1[1] - fd_dy).abs() / fd_dy.abs().max(1.0) < 1e-8,
        "d1[1]={} vs fd={fd_dy}",
        jet.d1[1]
    );
    assert!(
        (jet.d2[0][0] - fd_dxx).abs() / fd_dxx.abs().max(1.0) < 1e-6,
        "d2[0][0]={} vs fd={fd_dxx}",
        jet.d2[0][0]
    );
    assert!(
        (jet.d2[1][1] - fd_dyy).abs() / fd_dyy.abs().max(1.0) < 1e-6,
        "d2[1][1]={} vs fd={fd_dyy}",
        jet.d2[1][1]
    );
    assert!(
        (jet.d2[0][1] - fd_dxy).abs() / fd_dxy.abs().max(1.0) < 1e-6,
        "d2[0][1]={} vs fd={fd_dxy}",
        jet.d2[0][1]
    );
}

#[test]
fn crr_art105_ava_mori_monotonicity_and_statutory_diversification() {
    let base_spec = |valuations: Vec<f64>, ci_spread: f64| PrudentValuationAvaSpec {
        fair_value: 100.0,
        candidate_model_valuations: valuations,
        parameter_calibration_ci_spread: ci_spread,
        ava_mpu: 1.40,
        ava_coc: 0.80,
        ava_ucs: 0.35,
        ava_ifc: 0.25,
        ava_conc: 0.50,
        ava_fac: 0.15,
        ava_et: 0.10,
        ava_op_risk: 0.22,
    };

    // Zero model dispersion and zero parameter CI spread => AVA_MoRi == 0.
    let rep_zero =
        compute_crr_art105_ava_mori(&base_spec(vec![100.0; 6], 0.0)).expect("zero-dispersion AVA");
    assert_eq!(rep_zero.ava_mori, 0.0);
    let expected_non_div = 0.35 + 0.25 + 0.50 + 0.15 + 0.10 + 0.22;
    let expected_zero_cet1 = 0.5 * (1.40 + 0.80) + expected_non_div;
    assert!((rep_zero.total_cet1_ava_deduction - expected_zero_cet1).abs() < 1e-14);
    assert!((rep_zero.prudent_value - (100.0 - expected_zero_cet1)).abs() < 1e-14);

    // Wider SV/LV/SLV model-ensemble dispersion strictly and monotonically increases AVA_MoRi
    // and total_cet1_ava_deduction with exact 0.5 diversification weight!
    let rep_narrow =
        compute_crr_art105_ava_mori(&base_spec(vec![98.6, 99.2, 100.0, 100.4, 101.1], 0.15))
            .expect("narrow SV/LV ensemble");
    let rep_wide =
        compute_crr_art105_ava_mori(&base_spec(vec![95.0, 97.0, 100.0, 101.5, 103.5], 0.15))
            .expect("wide SV/LV ensemble");

    assert!(rep_narrow.ava_mori > rep_zero.ava_mori);
    assert!(rep_wide.ava_mori > rep_narrow.ava_mori);
    assert!(rep_wide.total_cet1_ava_deduction > rep_narrow.total_cet1_ava_deduction);

    let delta_mori = rep_wide.ava_mori - rep_narrow.ava_mori;
    let delta_cet1 = rep_wide.total_cet1_ava_deduction - rep_narrow.total_cet1_ava_deduction;
    assert!(
        (delta_cet1 - 0.5 * delta_mori).abs() < 1e-14,
        "statutory EBA RTS alpha = 0.5 weight violated: delta_cet1={delta_cet1} vs 0.5*delta_mori={}",
        0.5 * delta_mori
    );
}

#[test]
fn error_variants_and_input_guards_are_enforced() {
    let mut bad_spec = build_multi_factor_absde_fixture(true, 0.01, 0.005, 0.10);
    bad_spec.kva_confidence_alpha = 0.80;
    assert!(matches!(
        solve_anticipated_bsde_xva(&bad_spec),
        Err(AbsdeSimmXvaError::InvalidInput(_))
    ));

    let mut dim_spec = build_multi_factor_absde_fixture(true, 0.01, 0.005, 0.10);
    dim_spec.clean_mtm.pop();
    assert!(matches!(
        solve_anticipated_bsde_xva(&dim_spec),
        Err(AbsdeSimmXvaError::DimensionMismatch(_))
    ));

    let mut nan_spec = build_multi_factor_absde_fixture(true, 0.01, 0.005, 0.10);
    nan_spec.clean_mtm[0] = f64::NAN;
    assert!(matches!(
        solve_anticipated_bsde_xva(&nan_spec),
        Err(AbsdeSimmXvaError::NonFiniteExposure(_))
    ));

    // Rank-deficient regression with ridge_lambda == 0.0 triggers SingularRegressionBasis.
    let x_collinear = vec![0.0, 1.0, 1.0, 2.0, 2.0, 3.0]; // 3 paths in 2D where x2 = x1 + 1
    let y_collinear = vec![1.0, 2.0, 3.0];
    assert!(matches!(
        fit_hermite_ridge_regression(&x_collinear, &y_collinear, &x_collinear, 2, 2, 0.0),
        Err(AbsdeSimmXvaError::SingularRegressionBasis(_))
    ));

    // Singular Jacobian row triggers SingularParJacobian.
    let err_jac = ZeroToParJacobian::from_jacobian_matrix(
        vec![1.0, 2.0],
        vec![vec![1.0, 2.0], vec![2.0, 4.0]],
    );
    assert!(matches!(
        err_jac,
        Err(AbsdeSimmXvaError::SingularParJacobian(_))
    ));
}

#[test]
fn simm_mva_rejects_non_psd_corr_overflow_and_unconverged_bootstrap() {
    use ql_ad::{Real, TapeScope, TapeVar};

    // 1. Symmetric unit-diagonal non-PSD intra_corr must be rejected instead of clamping IM to 0.
    let non_psd_ir = SimmRiskClassConfig {
        buckets: vec![SimmRiskClassBucketSpec {
            risk_weights: vec![1.0, 1.0, 1.0],
            concentration_threshold: 1e9,
            intra_corr: vec![
                vec![1.0, 0.9, 0.9],
                vec![0.9, 1.0, -0.9],
                vec![0.9, -0.9, 1.0],
            ],
        }],
        inter_bucket_corr: vec![vec![1.0]],
    };
    let mut risk_classes: [SimmRiskClassConfig; 6] = std::array::from_fn(|_| Default::default());
    risk_classes[0] = non_psd_ir;
    let spec_non_psd = SimmMvaSensitivitySpec {
        times: vec![1.0],
        risk_free_rate: 0.02,
        cpty_hazard_rate: 0.01,
        bank_hazard_rate: 0.005,
        im_funding_spread: 0.005,
        risk_classes,
        ir_zero_to_par_jacobians: None,
        slice_sensitivities: vec![[
            vec![100.0, -100.0, -100.0],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
        ]],
    };
    assert!(matches!(
        compute_simm_mva_from_sensitivities(&spec_non_psd),
        Err(AbsdeSimmXvaError::InvalidInput(_))
    ));

    // Asymmetric inter_bucket_corr must also be rejected.
    let mut asym_classes: [SimmRiskClassConfig; 6] = std::array::from_fn(|_| Default::default());
    asym_classes[0] = SimmRiskClassConfig {
        buckets: vec![
            SimmRiskClassBucketSpec {
                risk_weights: vec![1.0],
                concentration_threshold: 1e9,
                intra_corr: vec![vec![1.0]],
            },
            SimmRiskClassBucketSpec {
                risk_weights: vec![1.0],
                concentration_threshold: 1e9,
                intra_corr: vec![vec![1.0]],
            },
        ],
        inter_bucket_corr: vec![vec![1.0, 0.5], vec![0.2, 1.0]],
    };
    let spec_asym = SimmMvaSensitivitySpec {
        times: vec![1.0],
        risk_free_rate: 0.02,
        cpty_hazard_rate: 0.01,
        bank_hazard_rate: 0.005,
        im_funding_spread: 0.005,
        risk_classes: asym_classes,
        ir_zero_to_par_jacobians: None,
        slice_sensitivities: vec![[vec![10.0, 20.0], vec![], vec![], vec![], vec![], vec![]]],
    };
    assert!(matches!(
        compute_simm_mva_from_sensitivities(&spec_asym),
        Err(AbsdeSimmXvaError::InvalidInput(_))
    ));

    // 2. Overflowing sensitivity (1e220) with 0 funding spread must return NonFiniteExposure, not Ok(inf/NaN).
    let mut ovf_classes: [SimmRiskClassConfig; 6] = std::array::from_fn(|_| Default::default());
    ovf_classes[0] = SimmRiskClassConfig {
        buckets: vec![SimmRiskClassBucketSpec {
            risk_weights: vec![1.0],
            concentration_threshold: 1e9,
            intra_corr: vec![vec![1.0]],
        }],
        inter_bucket_corr: vec![vec![1.0]],
    };
    let spec_ovf = SimmMvaSensitivitySpec {
        times: vec![1.0],
        risk_free_rate: 0.02,
        cpty_hazard_rate: 0.01,
        bank_hazard_rate: 0.005,
        im_funding_spread: 0.0,
        risk_classes: ovf_classes.clone(),
        ir_zero_to_par_jacobians: None,
        slice_sensitivities: vec![[vec![1e220], vec![], vec![], vec![], vec![], vec![]]],
    };
    assert!(matches!(
        compute_simm_mva_from_sensitivities(&spec_ovf),
        Err(AbsdeSimmXvaError::NonFiniteExposure(_))
    ));

    // Verify TapeScope rollback on overflow error.
    let _guard = TapeScope::guard();
    let tv_big = TapeScope::with_active(|t| t.input(1e220));
    let tv_zero = TapeVar::from_f64(0.0);
    let before = TapeScope::with_active(|t| t.len());
    let spec_ovf_tv = SimmMvaSensitivitySpec {
        times: vec![1.0],
        risk_free_rate: TapeVar::from_f64(0.02),
        cpty_hazard_rate: TapeVar::from_f64(0.01),
        bank_hazard_rate: TapeVar::from_f64(0.005),
        im_funding_spread: tv_zero,
        risk_classes: ovf_classes,
        ir_zero_to_par_jacobians: None,
        slice_sensitivities: vec![[vec![tv_big], vec![], vec![], vec![], vec![], vec![]]],
    };
    assert!(matches!(
        compute_simm_mva_from_sensitivities(&spec_ovf_tv),
        Err(AbsdeSimmXvaError::NonFiniteExposure(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 3. Unconverged par-swap zero-rate bootstrap must return Err instead of silent unconverged Ok.
    let bad_boot =
        ZeroToParJacobian::bootstrap_zero_rates_from_par_swaps(&[1.0, 2.0], &[0.05, 50.0], 2);
    assert!(bad_boot.is_err());
}

#[test]
fn absde_zero_loss_and_unconditional_tail_are_independent_of_huber_width() {
    let mut spec = AnticipatedBsdeXvaSpec {
        times: vec![0., 0.5, 1.],
        n_paths: 2,
        state_dim: 1,
        states: vec![0.; 6],
        clean_mtm: vec![0.; 6],
        collateral: vec![0.; 6],
        initial_margin: vec![0.; 6],
        short_rates: vec![0.; 6],
        bank_hazard_rates: vec![0.; 6],
        cpty_hazard_rates: vec![0.; 6],
        bank_lgd: 0.6,
        cpty_lgd: 0.6,
        bilateral_default: false,
        borrowing_spread: 0.,
        lending_spread: 0.,
        im_funding_spread: 0.,
        hurdle_rate: 0.1,
        kva_confidence_alpha: 0.99,
        lookahead_steps_1y: 2,
        fungible_capital_offset: false,
        unhedged_clean_fraction: 1.,
        polynomial_degree: 1,
        ridge_lambda: 1e-8,
        huber_epsilon: 0.1,
        default_jump_seed: 0,
    };
    for epsilon in [1e-8, 0.1] {
        spec.huber_epsilon = epsilon;
        let rep = solve_anticipated_bsde_xva(&spec).unwrap();
        assert_eq!(rep.mean_ec_profile, [0.; 3]);
        assert_eq!(rep.total_xva_t0, 0.);
    }
    spec.lookahead_steps_1y = usize::MAX;
    let rep = solve_picard_reference_bsde_xva(&spec, usize::MAX, 1e-8).unwrap();
    assert_eq!(rep.backward_sweeps, 1);
    // Conditional on a constant regressor the 1% tail consists entirely of
    // the worst terminal loss, even with multiple observations at the atom.
    spec.clean_mtm[4..].copy_from_slice(&[-1., 1.]);
    let rep = solve_anticipated_bsde_xva(&spec).unwrap();
    assert_eq!(rep.mean_ec_profile, [1., 1., 0.]);
    assert_eq!(rep.kva_t0, 0.1);
    spec.clean_mtm.fill(f64::MAX);
    spec.borrowing_spread = 4.;
    assert!(matches!(
        solve_anticipated_bsde_xva(&spec),
        Err(AbsdeSimmXvaError::NonFiniteExposure(_))
    ));
}

#[test]
fn hermite_regression_checks_shapes_and_is_invariant_to_state_scale() {
    let fit = fit_hermite_ridge_regression;
    assert!(matches!(
        fit(&[], &[1., 2.], &[1.], usize::MAX, 1, 0.),
        Err(AbsdeSimmXvaError::DimensionMismatch(_))
    ));
    let mut states = [0.; 256];
    states[128..].fill(1.);
    assert!(matches!(
        fit(&states, &[1., 2.], &[1.; 128], 128, 8, 1e-6),
        Err(AbsdeSimmXvaError::DimensionMismatch(_))
    ));
    for scale in [1., 1e200] {
        let x = [-scale, scale];
        assert_eq!(fit(&x, &[-1., 1.], &x, 1, 1, 0.).unwrap(), [-1., 1.]);
    }
    assert_eq!(
        fit(&[0., 0.], &[f64::MAX; 2], &[0.], 1, 1, 0.).unwrap(),
        [f64::MAX]
    );
    assert!(matches!(
        fit(&[-1., 0., 1.], &[1., 0., 1.], &[1e200], 1, 2, 0.),
        Err(AbsdeSimmXvaError::NonFiniteExposure(_))
    ));
}

#[test]
fn checked_swap_rates_and_pullbacks_respect_finite_limits_and_rollback() {
    use ql_ad::TapeScope;
    let par = par_swap_rates_from_zero_pillars;
    assert_eq!(par(&[1.], &[1e-20], 1).unwrap(), [1e-20]);
    assert!(matches!(
        par(&[1.], &[1000.], 1),
        Err(AbsdeSimmXvaError::NonFiniteExposure(_))
    ));
    let j = ZeroToParJacobian::from_jacobian_matrix(vec![1.], vec![vec![0.5]]).unwrap();
    for result in [
        j.solve_direct(&[f64::MAX]),
        j.pullback_zero_to_par(&[f64::MAX]),
    ] {
        assert!(matches!(
            result,
            Err(AbsdeSimmXvaError::NonFiniteExposure(_))
        ));
    }
    let _guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(f64::MAX));
    let before = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        j.pullback_zero_to_par_generic(&[x]),
        Err(AbsdeSimmXvaError::NonFiniteExposure(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn credit_jacobian_integrates_linear_instantaneous_hazards_across_coupon_stubs() {
    let build = ZeroToParJacobian::from_par_cds_hazard_pillars;
    let jac = build(&[1., 2.], &[0.; 2], &[0.; 2], 0.6, 1).unwrap();
    assert_eq!(jac.jacobian_matrix()[0], [0.6, 0.]);
    // The total hazard through year 2 is 1.5 h1 + 0.5 h2.
    let row = &jac.jacobian_matrix()[1];
    assert!(
        (row[0] - 0.45).abs() < 1e-14 && (row[1] - 0.15).abs() < 1e-14,
        "{row:?}"
    );
    let h = [0.2, 0.01];
    let jac = build(&[0.75, 1.25], &[0.02; 2], &h, 0.6, 2).unwrap();
    // Independent coupon-date survival from integrated endpoint weights.
    let par = |[a, b]: [f64; 2]| {
        let mut premium = 0.;
        let mut protection = 0.;
        let mut prev = 1.;
        for (t, accrual, integral) in [
            (0.5, 0.5, a * 0.5),
            (1., 0.5, a * 0.9375 + b * 0.0625),
            (1.25, 0.25, a + b * 0.25),
        ] {
            let df = (-0.02_f64 * t).exp();
            let survival = (-integral).exp();
            protection += 0.6 * df * (prev - survival);
            premium += accrual * df * survival;
            prev = survival;
        }
        protection / premium
    };
    for j in 0..2 {
        let mut up = h;
        let mut down = h;
        up[j] += 1e-5;
        down[j] -= 1e-5;
        let fd = (par(up) - par(down)) / 2e-5;
        assert!((fd - jac.jacobian_matrix()[1][j]).abs() < 1e-9);
    }
}

fn collateral_case() -> PathwiseDynamicSimmMvaSpec {
    PathwiseDynamicSimmMvaSpec {
        times: vec![1., 2., 3., 4.],
        n_paths: 1,
        mpor_years: 0.,
        csa_regime: CsaMarginCallRegime::BothPay,
        mpor_cashflow_mode: MporCashflowMode::StickyDate,
        threshold_cpty: 0.,
        threshold_bank: 0.,
        mta: 10.,
        initial_mtm_t0: 0.,
        clean_mtm: vec![100., 105., 110., 109.],
        scheduled_cashflows: vec![0.; 4],
        risk_classes: Default::default(),
        class_sensitivities: Default::default(),
        ir_zero_to_par_jacobians: None,
        credit_q_zero_to_par_jacobians: None,
        risk_free_rate: 0.,
        cpty_hazard_rate: 0.1,
        bank_hazard_rate: 0.,
        cpty_lgd: 0.6,
        im_funding_spread: 0.,
    }
}

#[test]
fn mta_applies_to_signed_transfers_and_mpor_freezes_each_path_at_last_call() {
    let mut s = collateral_case();
    let price = compute_pathwise_dynamic_simm_mva;
    let r = price(&s).unwrap();
    assert_eq!(r.epe_profile, [0., 5., 0., 0.]);
    assert_eq!(r.ene_profile, [0., 0., 0., 1.]);
    s.scheduled_cashflows[3] = 4.;
    s.mpor_years = 1.;
    let r = price(&s).unwrap();
    assert_eq!(r.epe_profile, [100., 5., 10., 3.]);
    s.mpor_cashflow_mode = MporCashflowMode::ActualDate;
    assert_eq!(price(&s).unwrap().ene_profile, [0., 0., 0., 1.]);
    // t=2 and a one-year MPoR include the t=1 event precisely at the cutoff.
    for (mpor, epe) in [(1_f64.next_down(), 5.), (1., 5.), (1_f64.next_up(), 105.)] {
        s.mpor_years = mpor;
        assert_eq!(price(&s).unwrap().epe_profile[1], epe);
    }
    s.mpor_years = 1e-13;
    assert_eq!(price(&s).unwrap().epe_profile[0], 100.);
}

#[test]
fn exposure_means_and_diversified_ava_keep_representable_values_finite() {
    let mut s = collateral_case();
    s.n_paths = 2;
    s.clean_mtm = vec![f64::MAX; 8];
    s.scheduled_cashflows = vec![0.; 8];
    s.csa_regime = CsaMarginCallRegime::NonePay;
    let r = compute_pathwise_dynamic_simm_mva(&s).unwrap();
    assert_eq!(r.epe_profile, [f64::MAX; 4]);
    assert!(r.cva.is_finite());
    s.risk_free_rate = -1000.;
    assert!(matches!(
        compute_pathwise_dynamic_simm_mva(&s),
        Err(AbsdeSimmXvaError::NonFiniteExposure(_))
    ));

    let mut a = PrudentValuationAvaSpec {
        fair_value: 0.,
        candidate_model_valuations: vec![0.],
        parameter_calibration_ci_spread: 0.,
        ava_mpu: 1e308,
        ava_coc: 1e308,
        ava_ucs: 0.,
        ava_ifc: 0.,
        ava_conc: 0.,
        ava_fac: 0.,
        ava_et: 0.,
        ava_op_risk: 0.,
    };
    assert_eq!(
        compute_crr_art105_ava_mori(&a)
            .unwrap()
            .total_cet1_ava_deduction,
        1e308
    );
    a.ava_ucs = 1e308;
    assert!(matches!(
        compute_crr_art105_ava_mori(&a),
        Err(AbsdeSimmXvaError::NonFiniteExposure(_))
    ));
}

fn bucketed_model(n: usize, buckets: usize) -> ql_xva::CheckedBucketedVegaCurvatureImModel {
    use ql_xva::{
        BucketedCurvatureConvention, BucketedVegaCurvatureImSpec, BucketedVegaFactor,
        BucketedVolQuoteUnit, CheckedBucketedVegaCurvatureImModel, SimmRiskClass,
    };
    let k = n / buckets;
    let between = vec![vec![1.; buckets]; buckets];
    let within = vec![vec![vec![1.; k]; k]; buckets];
    CheckedBucketedVegaCurvatureImModel::new(BucketedVegaCurvatureImSpec {
        parameter_version: "v14".into(),
        factors: (0..n)
            .map(|i| BucketedVegaFactor {
                id: i.to_string(),
                risk_class: SimmRiskClass::Equity,
                bucket_id: (i / k).to_string(),
                underlying_id: "eq".into(),
                expiry_days: 14.,
                underlying_tenor_years: 1.,
                unit: BucketedVolQuoteUnit::DecimalLognormal,
                risk_weight: 1.,
                concentration_group: 0,
            })
            .collect(),
        concentration_thresholds: vec![f64::MAX],
        within_bucket_correlations: within.clone(),
        between_bucket_correlations: between.clone(),
        curvature_within_bucket_correlations: within,
        curvature_between_bucket_correlations: between,
        curvature_convention: BucketedCurvatureConvention::SymmetricRepricingProxy,
    })
    .unwrap()
}

#[test]
fn bucketed_vega_keeps_full_correlation_hedges_and_identity_jets() {
    use ql_xva::{BucketedCurvatureRepricing, BucketedVegaInput, MarginDerivativeScope};
    let price = |v: &[f64], b, base| {
        let c = Dual2::<1>::from_value;
        let vegas = v
            .iter()
            .enumerate()
            .map(|(i, &s)| BucketedVegaInput {
                factor_id: i.to_string(),
                volatility: c(1.),
                cash_vega_per_unit_vol: if i == 0 { Dual2::variable(s, 0) } else { c(s) },
            })
            .collect::<Vec<_>>();
        let marks = (0..v.len())
            .map(|i| BucketedCurvatureRepricing {
                factor_id: i.to_string(),
                base_value: c(base),
                up_value: c(base),
                down_value: c(base),
            })
            .collect::<Vec<_>>();
        bucketed_model(v.len(), b)
            .evaluate(
                c(0.),
                &vegas,
                Some(&marks),
                MarginDerivativeScope::FixedPrimitiveInputs,
            )
            .unwrap()
    };
    for b in [1, 2] {
        let residual = price(&[1e8, -99_999_999.], b, 0.);
        assert_eq!(residual.total.val, 1.);
        assert_eq!(residual.total.d1, [1.]);
        assert!(!residual.non_differentiable);
        let kink = price(&[1., -1.], b, 0.);
        assert!(kink.non_differentiable);
        assert_eq!(kink.total.d1, [0.]);
    }
    for x in [0.3, 1e-200, 1e200] {
        let r = price(&[x], 1, f64::MAX);
        assert_eq!(r.total.val, x);
        assert_eq!(r.total.d1, [1.]);
        assert_eq!(r.total.d2, [[0.]]);
        assert!(!r.non_differentiable);
    }
}

fn one_interval_spec(n: usize) -> AnticipatedBsdeXvaSpec {
    let zero = || vec![0.; 2 * n];
    AnticipatedBsdeXvaSpec {
        times: vec![0., 1.],
        n_paths: n,
        state_dim: 1,
        states: zero(),
        clean_mtm: zero(),
        collateral: zero(),
        initial_margin: zero(),
        short_rates: zero(),
        bank_hazard_rates: zero(),
        cpty_hazard_rates: zero(),
        bank_lgd: 0.6,
        cpty_lgd: 0.6,
        bilateral_default: false,
        borrowing_spread: 0.,
        lending_spread: 0.,
        im_funding_spread: 0.,
        hurdle_rate: 0.1,
        kva_confidence_alpha: 0.90,
        lookahead_steps_1y: 1,
        fungible_capital_offset: false,
        unhedged_clean_fraction: 1.,
        polynomial_degree: 1,
        ridge_lambda: 0.,
        huber_epsilon: 0.1,
        default_jump_seed: 0,
    }
}

#[test]
fn absde_empirical_tail_includes_the_fractional_boundary_atom() {
    let mut s = one_interval_spec(12);
    s.clean_mtm[12..15].copy_from_slice(&[-10., -3., 13.]);
    // At 90% confidence the tail includes 1.2 observations.
    let r = solve_anticipated_bsde_xva(&s).unwrap();
    assert!((r.ec_t0 - (10. + 0.2 * 3.) / 1.2).abs() < 1e-13);
    assert!((r.kva_t0 - 0.1 * r.ec_t0).abs() < 1e-15);
}

#[test]
fn absde_averages_large_finite_flows_and_rejects_an_unrepresentable_total() {
    let mut s = one_interval_spec(2);
    s.clean_mtm.fill(f64::MAX);
    s.borrowing_spread = 1.;
    let r = solve_anticipated_bsde_xva(&s).unwrap();
    assert_eq!(r.ca_t0, f64::MAX);
    assert_eq!(r.fca_t0, f64::MAX);
    assert_eq!(r.total_xva_t0, f64::MAX);
    s.clean_mtm[2..].copy_from_slice(&[0., f64::MAX]);
    assert!(matches!(
        solve_anticipated_bsde_xva(&s),
        Err(AbsdeSimmXvaError::NonFiniteExposure(_))
    ));
}

#[test]
fn mpor_replays_intermediate_calls_separately_for_each_path() {
    let mut s = collateral_case();
    s.n_paths = 2;
    s.times = vec![1., 1.1, 1.2, 3.];
    s.mpor_years = 0.5;
    s.clean_mtm = vec![100., -100., 105., -105., 109., -110., 108., -109.];
    s.scheduled_cashflows = vec![0.; 8];
    let r = compute_pathwise_dynamic_simm_mva(&s).unwrap();
    // By the final date, the first account is still 100, the second is −110.
    assert_eq!(r.epe_profile, [50., 52.5, 54.5, 4.5]);
    assert_eq!(r.ene_profile, [50., 52.5, 55., 0.]);
}

#[test]
fn mva_single_factor_is_linear_even_when_the_ordinary_square_cannot_fit() {
    let c = Dual2::<1>::from_value;
    for (x, t, spread) in [(1e-200, 1., 0.5), (1e200, 1., 0.5), (1e200, 1e-100, 1e150)] {
        let mut classes: [SimmRiskClassConfig; 6] = Default::default();
        classes[0] = SimmRiskClassConfig {
            buckets: vec![SimmRiskClassBucketSpec {
                risk_weights: vec![1.],
                concentration_threshold: f64::MAX,
                intra_corr: vec![vec![1.]],
            }],
            inter_bucket_corr: vec![vec![1.]],
        };
        let spec = SimmMvaSensitivitySpec {
            times: vec![t],
            risk_classes: classes.clone(),
            slice_sensitivities: vec![[
                vec![Dual2::variable(x, 0)],
                vec![],
                vec![],
                vec![],
                vec![],
                vec![],
            ]],
            ir_zero_to_par_jacobians: None,
            risk_free_rate: c(0.),
            bank_hazard_rate: c(0.),
            cpty_hazard_rate: c(0.),
            im_funding_spread: c(spread),
        };
        let jet = compute_simm_mva_from_sensitivities(&spec).unwrap().mva;
        assert!((jet.val / (spread * t * x) - 1.).abs() < 1e-14);
        assert!((jet.d1[0] / (spread * t) - 1.).abs() < 1e-14);
        assert_eq!(jet.d2, [[0.]]);

        let mut path = collateral_case();
        path.times = vec![t];
        path.clean_mtm = vec![0.];
        path.scheduled_cashflows = vec![0.];
        path.cpty_hazard_rate = 0.;
        path.im_funding_spread = spread;
        path.class_sensitivities[0] = vec![x];
        path.risk_classes = classes;
        assert_eq!(
            compute_pathwise_dynamic_simm_mva(&path).unwrap().mva,
            jet.val
        );
    }
}

#[test]
fn par_jacobian_condition_is_independent_of_quote_scale() {
    for s in [1., 1e-200, 1e300] {
        let j =
            ZeroToParJacobian::from_jacobian_matrix(vec![1., 2.], vec![vec![s, s], vec![s, -s]])
                .unwrap();
        assert_eq!(j.solve_direct(&[s, s]).unwrap(), [1., 0.]);
        assert_eq!(j.pullback_zero_to_par(&[s, -s]).unwrap(), [0., 1.]);
    }
    let par = par_swap_rates_from_zero_pillars;
    assert_eq!(par(&[1e-310], &[1e-20], 1).unwrap(), [1e-20]);
    assert!(par(&[1.], &[0.01], usize::MAX).is_err());
}

#[test]
fn sticky_cash_survives_a_large_offsetting_variation_margin_balance() {
    let mut s = collateral_case();
    s.mpor_years = 0.5;
    s.initial_mtm_t0 = 1e16;
    s.clean_mtm.fill(1e16);
    s.scheduled_cashflows.fill(1.);
    let r = compute_pathwise_dynamic_simm_mva(&s).unwrap();
    assert_eq!(r.epe_profile, [1.; 4]);
    assert_eq!(r.ene_profile, [0.; 4]);
}

#[test]
fn an_identical_model_ensemble_has_no_dispersion_charge_at_any_scale() {
    let s = PrudentValuationAvaSpec {
        fair_value: f64::MAX,
        candidate_model_valuations: vec![f64::MAX; 4],
        parameter_calibration_ci_spread: 0.,
        ava_mpu: 0.,
        ava_coc: 0.,
        ava_ucs: 0.,
        ava_ifc: 0.,
        ava_conc: 0.,
        ava_fac: 0.,
        ava_et: 0.,
        ava_op_risk: 0.,
    };
    let r = compute_crr_art105_ava_mori(&s).unwrap();
    assert_eq!(r.ava_mori, 0.);
    assert_eq!(r.prudent_value, f64::MAX);
}

#[test]
fn bucketed_volatility_units_and_weighted_cash_limits() {
    use ql_xva::{
        BucketedCurvatureConvention, BucketedVegaCurvatureImError, BucketedVegaInput,
        CheckedBucketedVegaCurvatureImModel, MarginDerivativeScope,
    };
    let c = Dual2::<1>::from_value;
    let x = Dual2::<1>::variable(1., 0);
    let price = |p: &[Dual2<1>], vol: f64, w: f64, th: f64| {
        let mut spec = bucketed_model(p.len(), 1).spec().clone();
        spec.curvature_convention = BucketedCurvatureConvention::VegaMappedProxy;
        spec.concentration_thresholds[0] = th;
        for f in &mut spec.factors {
            f.risk_weight = w;
        }
        let v = p
            .iter()
            .enumerate()
            .map(|(i, &s)| BucketedVegaInput {
                factor_id: i.to_string(),
                volatility: c(vol),
                cash_vega_per_unit_vol: s,
            })
            .collect::<Vec<_>>();
        CheckedBucketedVegaCurvatureImModel::new(spec)
            .unwrap()
            .evaluate(
                c(-1.),
                &v,
                None,
                MarginDerivativeScope::FixedPrimitiveInputs,
            )
    };
    assert_eq!(
        price(&[x], -0.01, 1., 2.),
        Err(BucketedVegaCurvatureImError::InvalidUnits)
    );
    assert_eq!(price(&[x], 0., 1., 2.).unwrap().total.val, -1.);
    assert_eq!(price(&[-x], 1., 1., 2.).unwrap().total.val, 0.5);
    let b = (x * x - 1.) * 1e17;
    let r = price(&[b, x * x, -b], 1., 1., 0.25).unwrap();
    // With unit correlations one net x² receives concentration 2x.
    assert_eq!(
        (r.vega_margin.val, r.vega_margin.d1, r.vega_margin.d2),
        (2., [6.], [[12.]])
    );
    assert!(!r.non_differentiable);
    let tiny = price(&[x * 1e-200], 1e-150, 1e150, 1.).unwrap();
    assert!((tiny.vega_margin.val / 1e-200 - 1.).abs() < 1e-13);
    assert!((tiny.curvature_margin.d1[0] / 5e-201 - 1.).abs() < 1e-13);
    let concentrated = price(&[Dual2::<1>::variable(1e-200, 0)], 1., 1e-150, 1e-300)
        .unwrap()
        .vega_margin;
    for (a, b) in [
        (concentrated.val, 1e-300),
        (concentrated.d1[0], 1.5e-100),
        (concentrated.d2[0][0], 7.5e99),
    ] {
        assert!((a / b - 1.).abs() < 1e-13, "{a} {b}");
    }
}

#[test]
fn absde_signed_projection_and_cash_steps_recover_small_balances() {
    for h in [1e17, 1e200, f64::MAX] {
        let y = [h, 1., -h];
        for states in [[0., 0., 0.], [-1., 0., 1.]] {
            let at_center = fit_hermite_ridge_regression(&states, &y, &[0.], 1, 1, 0.).unwrap()[0];
            assert!((at_center - 1. / 3.).abs() < 1e-14, "{h:e} {at_center}");
        }
        let mut s = one_interval_spec(3);
        s.clean_mtm[..3].copy_from_slice(&y);
        s.clean_mtm[3..].copy_from_slice(&y);
        s.borrowing_spread = 1.;
        s.lending_spread = 1.;
        let r = solve_anticipated_bsde_xva(&s).unwrap();
        assert_eq!(r.ca_t0, 1. / 3.);
        assert_eq!(r.fva_t0, r.ca_t0);
    }
    for (cash, spread, time, expected) in
        [(1e-250, 1e-130, 1e300, 1e-80), (1e250, 1e130, 1e-300, 1e80)]
    {
        let mut s = one_interval_spec(3);
        s.times[1] = time;
        s.im_funding_spread = spread;
        s.initial_margin.fill(cash);
        for r in [
            solve_anticipated_bsde_xva(&s).unwrap(),
            solve_picard_reference_bsde_xva(&s, 2, 0.).unwrap(),
        ] {
            assert!((r.mva_t0 / expected - 1.).abs() < 1e-14);
            assert_eq!(r.ca_t0, r.mva_t0);
        }
    }
}

#[test]
fn absde_centers_tiny_hazards_and_retains_the_sampled_jump_tail() {
    let mut s = one_interval_spec(2);
    s.clean_mtm.fill(1e17);
    s.clean_mtm[2] = 1e17 - 64.;
    s.clean_mtm[3] = 1e17 + 64.;
    s.cpty_lgd = 0.1;
    for h in [0., 1e-16, 1e-15, 1e-14, 1.1e-14] {
        s.cpty_hazard_rates.fill(h);
        // Neither path defaults, so the centered jump is minus its expectation.
        let expected = (64. + 1e16 * (-h).exp_m1()).max(0.);
        let r = solve_anticipated_bsde_xva(&s).unwrap();
        assert!((r.ec_t0 - expected).abs() < 2e-13, "{h} {}", r.ec_t0);
    }
    let n = 123;
    let mut s = one_interval_spec(n);
    s.clean_mtm.fill(125.);
    s.initial_margin.fill(25.);
    s.cpty_hazard_rates.fill(0.04);
    let p = -(-0.04_f64).exp_m1();
    let rng = PhiloxRng::new(s.default_jump_seed);
    let jumps = (0..n)
        .filter(|&i| ql_math::norm_cdf(rng.normal4(i as u64, 0)[0]) < p)
        .count();
    let tail = n as f64 * (1. - s.kva_confidence_alpha);
    assert!(jumps > 0 && (jumps as f64) < tail);
    let expected = 60. * (jumps as f64 / tail - p);
    for r in [
        solve_anticipated_bsde_xva(&s).unwrap(),
        solve_picard_reference_bsde_xva(&s, 2, 0.).unwrap(),
    ] {
        assert!((r.ec_t0 - expected).abs() < 2e-12);
        assert!((r.kva_t0 - 0.1 * expected).abs() < 2e-13);
    }
}

#[test]
fn discounted_simm_charges_and_rate_greeks_survive_large_joint_rates() {
    let c = Dual2::<1>::from_value;
    for (r, bank, margin, joint) in [
        (799., 0., 1e200, 800.),
        (735., 0., 1e200, 736.),
        (-1e17, 1e17, 1., 1.),
    ] {
        let mut path = collateral_case();
        path.risk_classes[0] = SimmRiskClassConfig {
            buckets: vec![SimmRiskClassBucketSpec {
                risk_weights: vec![1.],
                concentration_threshold: f64::MAX,
                intra_corr: vec![vec![1.]],
            }],
            inter_bucket_corr: vec![vec![1.]],
        };
        path.class_sensitivities[0] = vec![margin];
        path.times = vec![1.];
        path.clean_mtm = vec![margin];
        path.scheduled_cashflows = vec![0.];
        path.csa_regime = CsaMarginCallRegime::NonePay;
        path.risk_free_rate = r;
        path.cpty_hazard_rate = 1.;
        path.bank_hazard_rate = bank;
        path.im_funding_spread = 0.3;
        let s = SimmMvaSensitivitySpec {
            times: vec![1.],
            risk_classes: path.risk_classes.clone(),
            slice_sensitivities: vec![[vec![c(margin)], vec![], vec![], vec![], vec![], vec![]]],
            ir_zero_to_par_jacobians: None,
            risk_free_rate: Dual2::<1>::variable(r, 0),
            cpty_hazard_rate: c(1.),
            bank_hazard_rate: c(bank),
            im_funding_spread: c(0.3),
        };
        let y = compute_simm_mva_from_sensitivities(&s).unwrap().mva;
        let p = compute_pathwise_dynamic_simm_mva(&path).unwrap();
        // Two half-interval discounts each fit in ordinary binary64.
        let half = (-0.5_f64 * joint).exp();
        let expected = 0.3 * margin * half * half;
        for value in [p.mva, p.cva / 2., y.val, -y.d1[0], y.d2[0][0]] {
            assert!((value / expected - 1.).abs() < 1e-13, "{value} {expected}");
        }
        assert_eq!(p.im_mitigated_cva, 0.);
    }
}
