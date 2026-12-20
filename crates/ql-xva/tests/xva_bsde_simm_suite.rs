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
