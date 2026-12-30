use ql_ad::{Dual2, Real};
use ql_fixed_income::{
    CatIntensitySchedule, CatSeverityLaw, CocoCatCouponSchedule, CocoCatError, CocoCatMcConfig,
    ConversionPriceRule, IlCocoCatSpec, SeverityConvolutionMethod,
    evaluate_tilted_severity_convolutions, longstaff_dsr_zcb, price_il_cococat_bond,
    simulate_il_cococat_mc,
};
use std::f64::consts::TAU;

fn baseline_gamma_spec<T: Real>(
    [
        r0,
        spot,
        rho,
        alpha_dilution,
        conversion_fraction,
        nu,
        trigger_threshold,
    ]: [T; 7],
) -> IlCocoCatSpec<T> {
    IlCocoCatSpec {
        face_value: T::from_f64(100.0),
        maturity: T::from_f64(3.0),
        coupons: CocoCatCouponSchedule::DiscreteFloatingSpread {
            spread: T::from_f64(0.045),
            payment_times: vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
        },
        r0,
        theta_r: T::from_f64(0.08),
        sigma_r: T::from_f64(0.06),
        spot,
        sigma_s: T::from_f64(0.22),
        rho,
        alpha_dilution,
        intensity: CatIntensitySchedule::SeasonalTrend {
            base: T::from_f64(1.4),
            trend: T::from_f64(0.05),
            amplitude: T::from_f64(0.35),
            phase: T::from_f64(0.4),
            frequency: T::from_f64(TAU),
        },
        severity: CatSeverityLaw::Gamma {
            shape: T::from_f64(2.4),
            rate: T::from_f64(1.2),
        },
        trigger_threshold,
        conversion_fraction,
        write_down_recovery: T::zero(),
        conversion_rule: ConversionPriceRule::SpotPower {
            strike_coeff: T::from_f64(2.5),
            nu,
        },
        convolution_method: SeverityConvolutionMethod::Auto,
        time_quadrature_nodes: 64,
    }
}

fn baseline_burr_spec<T: Real>(
    [
        r0,
        spot,
        rho,
        alpha_dilution,
        conversion_fraction,
        nu,
        trigger_threshold,
    ]: [T; 7],
) -> IlCocoCatSpec<T> {
    IlCocoCatSpec {
        face_value: T::from_f64(100.0),
        maturity: T::from_f64(2.5),
        coupons: CocoCatCouponSchedule::DiscreteFixed {
            coupon_rate: T::from_f64(0.06),
            payment_times: vec![0.5, 1.0, 1.5, 2.0, 2.5],
        },
        r0,
        theta_r: T::from_f64(0.07),
        sigma_r: T::from_f64(0.05),
        spot,
        sigma_s: T::from_f64(0.20),
        rho,
        alpha_dilution,
        intensity: CatIntensitySchedule::Constant(T::from_f64(1.1)),
        severity: CatSeverityLaw::BurrTypeXii {
            alpha: T::from_f64(2.6),
            c: T::from_f64(1.8),
            scale: T::from_f64(1.5),
        },
        trigger_threshold,
        conversion_fraction,
        write_down_recovery: T::from_f64(0.10),
        conversion_rule: ConversionPriceRule::SpotPower {
            strike_coeff: T::from_f64(2.0),
            nu,
        },
        convolution_method: SeverityConvolutionMethod::DampedFft { grid_power: 12 },
        time_quadrature_nodes: 64,
    }
}

#[test]
fn longstaff_dsr_zcb_satisfies_boundary_and_exact_pde_residual() {
    for &(r0, theta_r, sigma_r) in &[
        (0.005, 0.02, 0.03),
        (0.02, 0.04, 0.10),
        (0.045, 0.12, 0.08),
        (0.08, 0.20, 0.15),
    ] {
        // Initial condition P(r0, 0) = 1 and initial instantaneous yield -d/dtau ln P|_{tau=0} = r0.
        let r_jet = Dual2::<2>::variable(r0, 0);
        let tau0_jet = Dual2::<2>::variable(0.0, 1);
        let p0 = longstaff_dsr_zcb(
            r_jet,
            tau0_jet,
            Dual2::from_f64(theta_r),
            Dual2::from_f64(sigma_r),
        )
        .unwrap();
        assert!((p0.val - 1.0).abs() < 1e-15, "P(r0, 0) = {}", p0.val);
        let neg_dlnp_dtau0 = -p0.d1[1] / p0.val;
        assert!(
            (neg_dlnp_dtau0 - r0).abs() < 1e-14,
            "-d/dtau ln P|_0 = {neg_dlnp_dtau0}, expected {r0}"
        );

        let mr = sigma_r * sigma_r / (4.0 * theta_r);
        for &tau in &[1e-5, 0.1, 0.5, 1.25, 3.0, 10.0, 25.0] {
            let r = Dual2::<2>::variable(r0, 0);
            let s = Dual2::<2>::variable(tau, 1);
            let p = longstaff_dsr_zcb(r, s, Dual2::from_f64(theta_r), Dual2::from_f64(sigma_r))
                .unwrap();

            let p_tau = p.d1[1];
            let p_r = p.d1[0];
            let p_rr = p.d2[0][0];
            let generator =
                theta_r * (mr - r0.sqrt()) * p_r + 0.5 * sigma_r * sigma_r * r0 * p_rr - r0 * p.val;
            let residual = (p_tau - generator).abs();
            assert!(
                residual < 1e-13,
                "DSR PDE residual {residual:.3e} >= 1e-13 at r0={r0}, tau={tau}, theta_r={theta_r}, sigma_r={sigma_r}"
            );
        }
    }
}

#[test]
fn zero_conversion_fraction_reduces_identically_to_dsr_principal_writedown_cat_bond() {
    let base_params = [0.025, 12.0, -0.45, 0.08, 0.0, 0.55, 4.5];
    for recovery in [0.0, 0.35, 1.0] {
        let mut spec = baseline_gamma_spec(base_params);
        spec.write_down_recovery = recovery;
        let rep = price_il_cococat_bond(&spec).unwrap();
        assert_eq!(rep.conversion_equity_pv, 0.0);

        // Changing spot, sigma_s, rho, alpha_dilution, strike, or nu cannot alter a zeta = 0 CAT bond.
        let mut perturbed = spec.clone();
        perturbed.spot = 95.0;
        perturbed.sigma_s = 0.65;
        perturbed.rho = 0.4;
        perturbed.alpha_dilution = 0.35;
        perturbed.conversion_rule = ConversionPriceRule::FixedStrike(5.0);
        let rep_pert = price_il_cococat_bond(&perturbed).unwrap();
        assert!((rep.total_price - rep_pert.total_price).abs() < 1e-14);
        assert!((rep.redemption_survival_pv - rep_pert.redemption_survival_pv).abs() < 1e-14);
        assert!((rep.coupon_stream_pv - rep_pert.coupon_stream_pv).abs() < 1e-14);

        // Direct closed-form DSR principal-write-down CAT bond check.
        let p_mat = longstaff_dsr_zcb(spec.r0, spec.maturity, spec.theta_r, spec.sigma_r).unwrap();
        let surv_mat = 1.0 - rep.risk_neutral_trigger_prob;
        let expected_redemption =
            spec.face_value * p_mat * (surv_mat + recovery * rep.risk_neutral_trigger_prob);
        assert!((rep.redemption_survival_pv - expected_redemption).abs() < 1e-13);
        assert!((rep.total_price - (expected_redemption + rep.coupon_stream_pv)).abs() < 1e-13);
    }
}

#[test]
fn spot_power_converges_smoothly_to_theorem5_rate_independent_fixed_strike_as_nu_vanishes() {
    let k_strike = 8.5;
    let params = [0.03, 10.0, -0.5, 0.12, 0.45, 0.0, 3.8];

    for mut base in [baseline_gamma_spec(params), baseline_burr_spec(params)] {
        base.conversion_rule = ConversionPriceRule::FixedStrike(k_strike);
        let fixed_rep = price_il_cococat_bond(&base).unwrap();

        // Theorem 5 invariance: conversion_equity_pv = Z * zeta * (S0 / K) * P^(0)(tau <= T)
        // is completely independent of DSR short-rate parameters and equity volatility / correlation.
        let expected_conv = base.face_value
            * base.conversion_fraction
            * (base.spot / k_strike)
            * fixed_rep.tilted_trigger_prob;
        assert!((fixed_rep.conversion_equity_pv - expected_conv).abs() < 1e-13);

        let mut shifted_rates = base.clone();
        shifted_rates.r0 = 0.09;
        shifted_rates.theta_r = 0.25;
        shifted_rates.sigma_r = 0.14;
        shifted_rates.sigma_s = 0.45;
        shifted_rates.rho = 0.6;
        let shifted_rep = price_il_cococat_bond(&shifted_rates).unwrap();
        assert!((fixed_rep.conversion_equity_pv - shifted_rep.conversion_equity_pv).abs() < 1e-13);

        // Exact match at nu = 0.0 and smooth O(nu) convergence at nu = 1e-7.
        let mut power_zero = base.clone();
        power_zero.conversion_rule = ConversionPriceRule::SpotPower {
            strike_coeff: k_strike,
            nu: 0.0,
        };
        let rep_zero = price_il_cococat_bond(&power_zero).unwrap();
        assert!((rep_zero.conversion_equity_pv - fixed_rep.conversion_equity_pv).abs() < 1e-12);
        assert!((rep_zero.total_price - fixed_rep.total_price).abs() < 1e-12);

        let eps = 1e-7;
        let mut power_tiny = base.clone();
        power_tiny.conversion_rule = ConversionPriceRule::SpotPower {
            strike_coeff: k_strike,
            nu: eps,
        };
        let rep_tiny = price_il_cococat_bond(&power_tiny).unwrap();
        let rel_diff = (rep_tiny.conversion_equity_pv - fixed_rep.conversion_equity_pv).abs()
            / fixed_rep.conversion_equity_pv;
        assert!(
            rel_diff < 5e-7,
            "nu=1e-7 conversion {} vs FixedStrike {} (rel_diff={rel_diff:.3e})",
            rep_tiny.conversion_equity_pv,
            fixed_rep.conversion_equity_pv
        );

        // Verify the O(nu) approach matches the exact analytical tangent dI_2/dnu|_{nu=0}.
        let nu_jet = Dual2::<1>::variable(0.0, 0);
        let lift_params = params.map(Dual2::<1>::from_f64);
        let mut jet_spec = if matches!(base.severity, CatSeverityLaw::Gamma { .. }) {
            baseline_gamma_spec(lift_params)
        } else {
            baseline_burr_spec(lift_params)
        };
        jet_spec.conversion_rule = ConversionPriceRule::SpotPower {
            strike_coeff: Dual2::from_f64(k_strike),
            nu: nu_jet,
        };
        let rep_jet0 = price_il_cococat_bond(&jet_spec).unwrap();
        let slope0 = rep_jet0.conversion_equity_pv.d1[0];
        let curv0 = rep_jet0.conversion_equity_pv.d2[0][0];
        let taylor2 = rep_zero.conversion_equity_pv + eps * slope0 + 0.5 * eps * eps * curv0;
        assert!(
            (rep_tiny.conversion_equity_pv - taylor2).abs() < 5e-11,
            "nu->0+ 2nd-order Taylor {} vs actual {}",
            taylor2,
            rep_tiny.conversion_equity_pv
        );
    }
}

#[test]
fn closed_form_gamma_matches_damped_fft_to_1e9() {
    for &(shape, rate, tilt_u, threshold_d) in &[
        (2.4, 1.2, 0.0, 5.0),
        (2.4, 1.2, 0.18, 5.0),
        (1.0, 0.85, 0.10, 4.2),
        (3.2, 1.5, 0.25, 6.5),
    ] {
        let sev = CatSeverityLaw::Gamma { shape, rate };
        let exact = evaluate_tilted_severity_convolutions(
            &sev,
            tilt_u,
            threshold_d,
            20,
            SeverityConvolutionMethod::ClosedFormGamma,
        )
        .unwrap();
        let fft = evaluate_tilted_severity_convolutions(
            &sev,
            tilt_u,
            threshold_d,
            20,
            SeverityConvolutionMethod::DampedFft { grid_power: 12 },
        )
        .unwrap();
        for n in 0..=20 {
            let diff = (exact[n] - fft[n]).abs();
            assert!(
                diff < 1e-9,
                "n={n} Gamma({shape}, {rate}) conv diff {diff:.3e} >= 1e-9 (exact={}, fft={})",
                exact[n],
                fft[n]
            );
        }
    }

    for rule in [
        ConversionPriceRule::FixedStrike(9.0),
        ConversionPriceRule::SpotPower {
            strike_coeff: 2.2,
            nu: 0.5,
        },
        ConversionPriceRule::SpotPower {
            strike_coeff: 1.0,
            nu: 1.0,
        },
    ] {
        let mut spec_exact = baseline_gamma_spec([0.025, 10.0, -0.5, 0.11, 0.4, 0.5, 5.0]);
        spec_exact.conversion_rule = rule;
        spec_exact.convolution_method = SeverityConvolutionMethod::ClosedFormGamma;

        let mut spec_fft = spec_exact.clone();
        spec_fft.convolution_method = SeverityConvolutionMethod::DampedFft { grid_power: 12 };

        let r_exact = price_il_cococat_bond(&spec_exact).unwrap();
        let r_fft = price_il_cococat_bond(&spec_fft).unwrap();

        assert!(
            (r_exact.total_price - r_fft.total_price).abs() < 1e-9,
            "total_price diff {:.3e}",
            (r_exact.total_price - r_fft.total_price).abs()
        );
        assert!((r_exact.redemption_survival_pv - r_fft.redemption_survival_pv).abs() < 1e-9);
        assert!((r_exact.conversion_equity_pv - r_fft.conversion_equity_pv).abs() < 1e-9);
        assert!((r_exact.coupon_stream_pv - r_fft.coupon_stream_pv).abs() < 1e-9);
        assert!((r_exact.risk_neutral_trigger_prob - r_fft.risk_neutral_trigger_prob).abs() < 1e-9);
        assert!((r_exact.tilted_trigger_prob - r_fft.tilted_trigger_prob).abs() < 1e-9);
    }
}

#[test]
fn mc_counts_each_path_once_in_prices_legs_triggers_and_errors() {
    let spec = baseline_gamma_spec([0.03, 10.0, -0.55, 0.09, 0.55, 0.5, 4.2]);
    let price = |num_paths, antithetic| {
        simulate_il_cococat_mc(
            &spec,
            &CocoCatMcConfig {
                num_paths,
                steps_per_year: 4,
                seed: 0,
                antithetic,
            },
        )
        .unwrap()
    };
    let [one, two, three] = [1, 2, 3].map(|n| price(n, false));
    let [pair, four, five] = [2, 4, 5].map(|n| price(n, true));
    assert_eq!(price(1, true), one);
    assert_eq!(pair.total_price_std_err, 0.0);
    let fields = |p: ql_fixed_income::CocoCatMcReport| {
        [
            p.total_price,
            p.redemption_survival_pv,
            p.conversion_equity_pv,
            p.coupon_stream_pv,
            p.risk_neutral_trigger_prob,
        ]
    };
    // The fifth draw is the third independent draw, with no inverted partner.
    for (i, value) in fields(five).into_iter().enumerate() {
        let last = 3.0 * fields(three)[i] - 2.0 * fields(two)[i];
        let expected = (4.0 * fields(four)[i] + last) / 5.0;
        assert!((value - expected).abs() < 1e-12);
    }
    assert_eq!(five.risk_neutral_trigger_prob, 3.0 / 5.0);

    let second = 2.0 * two.total_price - one.total_price;
    let other_pair = 2.0 * four.total_price - pair.total_price;
    let pair_var = (pair.total_price - other_pair).powi(2) / 2.0;
    let half_diff_sq =
        ((one.total_price - pair.total_price).powi(2) + (second - other_pair).powi(2)) / 2.0;
    let expected_se = (9.0 * pair_var + half_diff_sq).sqrt() / 5.0;
    assert!((two.total_price_std_err - (one.total_price - second).abs() / 2.0).abs() < 1e-12);
    assert!((four.total_price_std_err - (pair_var / 2.0).sqrt()).abs() < 1e-12);
    assert!((five.total_price_std_err - expected_se).abs() < 1e-12);
}

#[test]
fn mc_checks_grid_size_and_keeps_large_finite_cashflows_representable() {
    let mut spec = baseline_gamma_spec([0.03, 10.0, -0.55, 0.09, 0.55, 0.5, 4.2]);
    let cfg = CocoCatMcConfig {
        num_paths: 4,
        steps_per_year: 4,
        seed: 0,
        antithetic: true,
    };
    for (num_paths, steps_per_year) in [(0, 4), (4, 0), (4, u32::MAX as usize), (4, usize::MAX)] {
        let invalid = CocoCatMcConfig {
            num_paths,
            steps_per_year,
            ..cfg
        };
        assert!(matches!(
            simulate_il_cococat_mc(&spec, &invalid),
            Err(CocoCatError::InvalidNumericalConfig(_))
        ));
    }
    spec.coupons = CocoCatCouponSchedule::ZeroCoupon;
    spec.intensity = CatIntensitySchedule::Constant(1e-12);
    let base = simulate_il_cococat_mc(&spec, &cfg).unwrap();
    spec.face_value = f64::MAX;
    let large = simulate_il_cococat_mc(&spec, &cfg).unwrap();
    assert_eq!(large.total_price, large.redemption_survival_pv);
    assert!((large.total_price / f64::MAX - base.total_price / 100.0).abs() < 1e-14);
    assert!(
        (large.total_price_std_err / f64::MAX - base.total_price_std_err / 100.0).abs() < 1e-14
    );
    spec.coupons = CocoCatCouponSchedule::Continuous { coupon_rate: 2.0 };
    assert_eq!(
        simulate_il_cococat_mc(&spec, &cfg),
        Err(CocoCatError::NonFiniteOutput)
    );
}

#[test]
fn analytical_engine_matches_3factor_monte_carlo_across_severities_correlations_and_nu() {
    let mc_cfg = CocoCatMcConfig {
        num_paths: 50_000,
        steps_per_year: 64,
        seed: 0x2018_0407_9970_1234,
        antithetic: true,
    };

    for (case_idx, (is_burr, rho, nu_case)) in [
        (false, -0.55, 0.0),
        (false, 0.45, 0.5),
        (false, -0.40, 1.0),
        (true, -0.50, 0.0),
        (true, -0.50, 0.5),
        (true, 0.35, 1.0),
    ]
    .into_iter()
    .enumerate()
    {
        let params = [0.03, 10.0, rho, 0.09, 0.55, nu_case, 4.2];
        let mut spec = if is_burr {
            baseline_burr_spec(params)
        } else {
            baseline_gamma_spec(params)
        };
        if nu_case == 0.0 && !is_burr {
            spec.conversion_rule = ConversionPriceRule::FixedStrike(8.0);
        } else {
            spec.conversion_rule = ConversionPriceRule::SpotPower {
                strike_coeff: if nu_case == 1.0 { 1.0 } else { 2.5 },
                nu: nu_case,
            };
        }
        if is_burr && nu_case == 0.5 {
            // Also exercise the continuous coupon schedule in MC vs analytical.
            spec.coupons = CocoCatCouponSchedule::Continuous { coupon_rate: 0.05 };
        }

        let analytic = price_il_cococat_bond(&spec).unwrap();
        let mut cfg = mc_cfg;
        cfg.seed = mc_cfg
            .seed
            .wrapping_add((case_idx as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let mc = simulate_il_cococat_mc(&spec, &cfg).unwrap();

        let z_score = (analytic.total_price - mc.total_price).abs() / mc.total_price_std_err;
        assert!(
            z_score < 2.5,
            "is_burr={is_burr}, rho={rho}, nu={nu_case}: analytic={} vs mc={} +- {} (z={z_score:.3})",
            analytic.total_price,
            mc.total_price,
            mc.total_price_std_err
        );
        assert!((analytic.conversion_equity_pv - mc.conversion_equity_pv).abs() < 1.0);
        assert!((analytic.redemption_survival_pv - mc.redemption_survival_pv).abs() < 1.0);
        assert!((analytic.coupon_stream_pv - mc.coupon_stream_pv).abs() < 0.6);
        assert!((analytic.risk_neutral_trigger_prob - mc.risk_neutral_trigger_prob).abs() < 0.015);
    }
}

#[test]
fn dual2_first_and_second_sensitivities_match_central_finite_differences() {
    let base = [0.028, 10.5, -0.42, 0.085, 0.45, 0.48, 4.6];
    let steps_d1 = [1e-5, 1e-3, 1e-4, 1e-5, 1e-5, 1e-5, 1e-4];
    let steps_d2 = [2e-4, 1e-2, 5e-3, 5e-3, 5e-3, 5e-3, 1.5e-2];

    for is_burr in [false, true] {
        let eval_f64 = |p: [f64; 7]| -> f64 {
            let spec = if is_burr {
                baseline_burr_spec(p)
            } else {
                baseline_gamma_spec(p)
            };
            price_il_cococat_bond(&spec).unwrap().total_price
        };

        let jets: [Dual2<7>; 7] = std::array::from_fn(|i| Dual2::variable(base[i], i));
        let ad_rep = if is_burr {
            price_il_cococat_bond(&baseline_burr_spec(jets)).unwrap()
        } else {
            price_il_cococat_bond(&baseline_gamma_spec(jets)).unwrap()
        };
        let p0 = eval_f64(base);
        assert!(
            (ad_rep.total_price.val - p0).abs() < 1e-9,
            "is_burr={is_burr} ad_val={} vs p0={p0} (diff={:.3e})",
            ad_rep.total_price.val,
            (ad_rep.total_price.val - p0).abs()
        );

        for i in 0..7 {
            let h1 = steps_d1[i];
            let mut up1 = base;
            let mut dn1 = base;
            up1[i] += h1;
            dn1[i] -= h1;
            let fd_d1 = (eval_f64(up1) - eval_f64(dn1)) / (2.0 * h1);

            let err_d1 = (ad_rep.total_price.d1[i] - fd_d1).abs();
            let scale_d1 = 1.0_f64.max(fd_d1.abs());
            assert!(
                err_d1 < 1e-7 * scale_d1,
                "is_burr={is_burr} param[{i}] d1 AD={} vs FD={fd_d1} (err={err_d1:.3e})",
                ad_rep.total_price.d1[i]
            );

            // Second-derivative diagonal agreement via 4th-order 5-point central stencil.
            let h2 = steps_d2[i];
            let mut up2 = base;
            let mut dn2 = base;
            let mut up4 = base;
            let mut dn4 = base;
            up2[i] += h2;
            dn2[i] -= h2;
            up4[i] += 2.0 * h2;
            dn4[i] -= 2.0 * h2;
            let fd_d2 = (-eval_f64(up4) + 16.0 * eval_f64(up2) - 30.0 * p0 + 16.0 * eval_f64(dn2)
                - eval_f64(dn4))
                / (12.0 * h2 * h2);
            let err_d2 = (ad_rep.total_price.d2[i][i] - fd_d2).abs();
            let scale_d2 = 1.0_f64.max(fd_d2.abs());
            assert!(
                err_d2 < 1e-6 * scale_d2,
                "is_burr={is_burr} param[{i}] d2 AD={} vs FD={fd_d2} (err={err_d2:.3e})",
                ad_rep.total_price.d2[i][i]
            );
        }
    }
}

#[test]
fn cococat_error_failure_contracts_reject_invalid_domains() {
    let valid = baseline_gamma_spec([0.025, 10.0, -0.4, 0.08, 0.4, 0.5, 4.5]);
    assert!(price_il_cococat_bond(&valid).is_ok());

    let mut bad = valid.clone();
    bad.face_value = 0.0;
    assert!(matches!(
        price_il_cococat_bond(&bad),
        Err(CocoCatError::InvalidContract(_))
    ));

    let mut bad = valid.clone();
    bad.maturity = -1.0;
    assert!(matches!(
        price_il_cococat_bond(&bad),
        Err(CocoCatError::InvalidContract(_))
    ));

    let mut bad = valid.clone();
    bad.r0 = -0.001;
    assert!(matches!(
        price_il_cococat_bond(&bad),
        Err(CocoCatError::InvalidRateParameter(_))
    ));

    let mut bad = valid.clone();
    bad.theta_r = 0.0;
    assert!(matches!(
        price_il_cococat_bond(&bad),
        Err(CocoCatError::InvalidRateParameter(_))
    ));

    let mut bad = valid.clone();
    bad.sigma_r = 0.0;
    assert!(matches!(
        price_il_cococat_bond(&bad),
        Err(CocoCatError::InvalidRateParameter(_))
    ));

    let mut bad = valid.clone();
    bad.spot = 0.0;
    assert!(matches!(
        price_il_cococat_bond(&bad),
        Err(CocoCatError::InvalidEquityParameter(_))
    ));

    let mut bad = valid.clone();
    bad.sigma_s = -0.1;
    assert!(matches!(
        price_il_cococat_bond(&bad),
        Err(CocoCatError::InvalidEquityParameter(_))
    ));

    for bad_rho in [-1.0, 1.0, 1.2] {
        let mut bad = valid.clone();
        bad.rho = bad_rho;
        assert!(matches!(
            price_il_cococat_bond(&bad),
            Err(CocoCatError::InvalidEquityParameter(_))
        ));
    }

    let mut bad = valid.clone();
    bad.trigger_threshold = 0.0;
    assert!(matches!(
        price_il_cococat_bond(&bad),
        Err(CocoCatError::InvalidCatastropheParameter(_))
    ));

    for bad_zeta in [-0.01, 1.01] {
        let mut bad = valid.clone();
        bad.conversion_fraction = bad_zeta;
        assert!(matches!(
            price_il_cococat_bond(&bad),
            Err(CocoCatError::InvalidContract(_))
        ));
    }

    for bad_nu in [-0.05, 1.05] {
        let mut bad = valid.clone();
        bad.conversion_rule = ConversionPriceRule::SpotPower {
            strike_coeff: 2.0,
            nu: bad_nu,
        };
        assert!(matches!(
            price_il_cococat_bond(&bad),
            Err(CocoCatError::InvalidContract(_))
        ));
    }

    // Violate theta_r > sigma_r * rho * sigma_s * (1 - nu).
    let mut bad = valid.clone();
    bad.theta_r = 0.01;
    bad.sigma_r = 0.25;
    bad.rho = 0.85;
    bad.sigma_s = 0.40;
    bad.conversion_rule = ConversionPriceRule::SpotPower {
        strike_coeff: 1.0,
        nu: 0.2,
    };
    assert_eq!(
        price_il_cococat_bond(&bad),
        Err(CocoCatError::NonPositiveGirsanovDrift)
    );

    // Divergent Gamma Laplace transform: rate + alpha <= 0.
    let mut bad = valid.clone();
    bad.alpha_dilution = -1.25;
    assert!(matches!(
        price_il_cococat_bond(&bad),
        Err(CocoCatError::DivergentSeverityLaplaceTransform(_))
    ));

    // Heavy-tailed BurrTypeXii and Pareto reject negative alpha_dilution (alpha * (1 - nu) < 0).
    let mut bad = baseline_burr_spec([0.025, 10.0, -0.3, -0.01, 0.4, 0.5, 4.0]);
    assert!(matches!(
        price_il_cococat_bond(&bad),
        Err(CocoCatError::DivergentSeverityLaplaceTransform(_))
    ));
    bad.severity = CatSeverityLaw::Pareto {
        alpha: 2.2,
        xm: 1.0,
    };
    assert!(matches!(
        price_il_cococat_bond(&bad),
        Err(CocoCatError::DivergentSeverityLaplaceTransform(_))
    ));

    // Non-positive seasonal intensity on [0, T].
    let mut bad = valid.clone();
    bad.intensity = CatIntensitySchedule::SeasonalTrend {
        base: 0.3,
        trend: 0.0,
        amplitude: 0.5,
        phase: 0.0,
        frequency: TAU,
    };
    assert!(matches!(
        price_il_cococat_bond(&bad),
        Err(CocoCatError::InvalidCatastropheParameter(_))
    ));

    // ClosedFormGamma rejected for Pareto / BurrTypeXii.
    let mut bad = baseline_burr_spec([0.025, 10.0, -0.3, 0.05, 0.4, 0.5, 4.0]);
    bad.convolution_method = SeverityConvolutionMethod::ClosedFormGamma;
    assert!(matches!(
        price_il_cococat_bond(&bad),
        Err(CocoCatError::InvalidNumericalConfig(_))
    ));

    // ArenaTape rollback on NonPositiveGirsanovDrift after theta_star computation.
    use ql_ad::{TapeScope, TapeVar};
    let guard = TapeScope::guard();
    let vars = TapeScope::with_active(|t| {
        [
            t.input(0.025),
            t.input(10.0),
            t.input(0.95),
            t.input(0.05),
            t.input(0.4),
            t.input(0.5),
            t.input(4.0),
        ]
    });
    let before = TapeScope::with_active(|t| t.len());
    let mut bad_tv = baseline_gamma_spec(vars);
    bad_tv.theta_r = TapeVar::from_f64(0.001);
    bad_tv.sigma_r = TapeVar::from_f64(0.5);
    bad_tv.sigma_s = TapeVar::from_f64(0.8);
    assert!(matches!(
        price_il_cococat_bond(&bad_tv),
        Err(CocoCatError::NonPositiveGirsanovDrift)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();
}

fn one_year_gamma() -> IlCocoCatSpec<f64> {
    let mut spec = baseline_gamma_spec([0.025, 10.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
    spec.coupons = CocoCatCouponSchedule::ZeroCoupon;
    spec.maturity = 1.0;
    spec.severity = CatSeverityLaw::Gamma {
        shape: 1.0,
        rate: 1.0,
    };
    spec.intensity = CatIntensitySchedule::Constant(1e-20);
    spec
}

#[test]
fn gamma_convolution_central_mass_and_rare_trigger_are_retained() {
    let method = SeverityConvolutionMethod::Auto;
    let gamma = CatSeverityLaw::Gamma {
        shape: 1e6,
        rate: 1.0,
    };
    let conv = evaluate_tilted_severity_convolutions(&gamma, 0.0, 1e6, 1, method).unwrap();
    // Independently computed using Boost.Math gamma_p(1e6, 1e6).
    assert!((conv[1] - 0.500_132_980_760_872_6).abs() < 2e-14);

    let mut spec = one_year_gamma();
    spec.face_value = 1e20;
    spec.conversion_rule = ConversionPriceRule::FixedStrike(spec.spot);
    for threshold in [1.0, 50.0] {
        spec.trigger_threshold = threshold;
        // A single jump suffices to this relative accuracy. P(X >= D) = exp(-D).
        let price = price_il_cococat_bond(&spec).unwrap();
        let tail = (-threshold).exp();
        assert!((price.risk_neutral_trigger_prob / (1e-20 * tail) - 1.0).abs() < 1e-12);
        assert!((price.conversion_equity_pv / tail - 1.0).abs() < 1e-12);
        assert_eq!(price.risk_neutral_trigger_prob, price.tilted_trigger_prob);
    }
}

#[test]
fn seasonal_extrema_cover_first_last_and_unresolved_grid_minima() {
    let mut spec = one_year_gamma();
    for frequency in [TAU, -TAU, 1e24, -1e24] {
        spec.intensity = CatIntensitySchedule::SeasonalTrend {
            base: 2.0,
            trend: 0.0,
            amplitude: 1.0,
            phase: 0.01,
            frequency,
        };
        assert_eq!(spec.validate().unwrap().0, 3.0);
    }
    // A secular drift shifts the highest peak to the second of two cycles.
    spec.intensity = CatIntensitySchedule::SeasonalTrend {
        base: 2.0,
        trend: 0.5,
        amplitude: -1.0,
        phase: 0.0,
        frequency: -2.0 * TAU,
    };
    let a = (-0.25 / TAU).acos();
    let expected = 2.0 + 0.5 * (a + TAU) / (2.0 * TAU) + a.sin();
    assert!((spec.validate().unwrap().0 - expected).abs() < 1e-14);
    spec.intensity = CatIntensitySchedule::SeasonalTrend {
        base: 9.9999e-18,
        trend: 0.0,
        amplitude: 1e-17,
        phase: 0.01,
        frequency: TAU,
    };
    assert!(matches!(
        spec.validate(),
        Err(CocoCatError::InvalidCatastropheParameter(_))
    ));
}

#[test]
fn cococat_config_overflow_is_checked_before_allocating_or_sampling() {
    let mut spec = one_year_gamma();
    for method in [
        SeverityConvolutionMethod::Auto,
        SeverityConvolutionMethod::DampedFft { grid_power: 8 },
    ] {
        assert!(matches!(
            evaluate_tilted_severity_convolutions(&spec.severity, 0.0, 1.0, usize::MAX, method),
            Err(CocoCatError::InvalidNumericalConfig(_))
        ));
    }
    spec.time_quadrature_nodes = usize::MAX;
    assert!(matches!(
        spec.validate(),
        Err(CocoCatError::InvalidNumericalConfig(_))
    ));
    spec.time_quadrature_nodes = 64;
    spec.intensity = CatIntensitySchedule::Constant(1e308);
    assert!(matches!(
        price_il_cococat_bond(&spec),
        Err(CocoCatError::InvalidNumericalConfig(_))
    ));
    assert!(matches!(
        simulate_il_cococat_mc(&spec, &CocoCatMcConfig::default()),
        Err(CocoCatError::InvalidNumericalConfig(_))
    ));
}

#[test]
fn unit_spot_power_cancels_the_equity_path_and_short_cashflows_are_paid() {
    let mut spec = one_year_gamma();
    let cfg = CocoCatMcConfig {
        num_paths: 8,
        steps_per_year: 4,
        seed: 42,
        antithetic: true,
    };
    spec.intensity = CatIntensitySchedule::Constant(10.0);
    spec.trigger_threshold = 0.001;
    spec.sigma_s = 0.0;
    let first = simulate_il_cococat_mc(&spec, &cfg).unwrap();
    assert_eq!(first.risk_neutral_trigger_prob, 1.0);
    spec.sigma_s = 1e4;
    let second = simulate_il_cococat_mc(&spec, &cfg).unwrap();
    assert_eq!(first, second);

    spec = one_year_gamma();
    spec.maturity = 1e-14;
    spec.face_value = 1e16;
    spec.coupons = CocoCatCouponSchedule::DiscreteFixed {
        coupon_rate: 1.0,
        payment_times: vec![spec.maturity],
    };
    let short = simulate_il_cococat_mc(&spec, &cfg).unwrap();
    assert!((short.coupon_stream_pv - 100.0).abs() < 1e-10);
}

#[test]
fn short_floating_coupon_retains_the_forward_rate_on_both_paths() {
    let mut spec = one_year_gamma();
    spec.maturity = 1e-16;
    spec.face_value = 1. / spec.maturity;
    let config = CocoCatMcConfig {
        num_paths: 8,
        steps_per_year: 4,
        seed: 42,
        antithetic: true,
    };
    for spread in [0., 0.045] {
        spec.coupons = CocoCatCouponSchedule::DiscreteFloatingSpread {
            spread,
            payment_times: vec![spec.maturity],
        };
        let expected = spec.r0 + spread;
        let analytical = price_il_cococat_bond(&spec).unwrap();
        let mc = simulate_il_cococat_mc(&spec, &config).unwrap();
        assert!((analytical.coupon_stream_pv - expected).abs() < 1e-14);
        assert!((mc.coupon_stream_pv - expected).abs() < 1e-14);
    }
}

#[test]
fn zero_spot_power_recovers_the_exact_trigger_mass_even_for_early_loss() {
    let mut spec = one_year_gamma();
    spec.intensity = CatIntensitySchedule::Constant(500.);
    spec.trigger_threshold = 0.001;
    spec.time_quadrature_nodes = 16;
    spec.conversion_rule = ConversionPriceRule::FixedStrike(10.);
    let fixed = price_il_cococat_bond(&spec).unwrap();
    assert!((fixed.conversion_equity_pv - 100.).abs() < 1e-12);
    for nu in [0., 1e-14] {
        spec.conversion_rule = ConversionPriceRule::SpotPower {
            strike_coeff: 10.,
            nu,
        };
        let power = price_il_cococat_bond(&spec).unwrap();
        assert!((fixed.conversion_equity_pv - power.conversion_equity_pv).abs() < 1e-10);
    }
}
