use ql_ad::{Dual2, Real};
use ql_xva::*;

fn close(got: f64, expected: f64) {
    assert!(
        (got - expected).abs() <= 2e-12 * expected.abs(),
        "{got:.17e} vs {expected:.17e}"
    );
}

#[test]
fn default_fund_scales_once_with_im_and_zero_mpor_has_no_residual() {
    let report = |ratio, mpor, term| {
        evaluate_brigo_pallavicini_ccp_default_fund_cva_mva(&BrigoPallaviciniCcpXvaSpec {
            portfolio_mtm_volatility_sigma_v: 25.,
            margin_period_of_risk_years: mpor,
            im_confidence_alpha: 0.99,
            im_funding_spread_s_im: 0.02,
            clearing_member_hazard_lambda_cm: 0.01,
            default_fund_scaling_theta_df: ratio,
            default_fund_mutualization_spread_s_df: 0.03,
            ois_discount_rate_r: -0.01,
            maturity_years_t: term,
        })
    };
    for ratio in [0., 0.25, 1.] {
        let v = report(ratio, 10. / 252., 5.);
        close(
            v.default_fund_mutualization_cost,
            1.5 * ratio * v.initial_margin_mva,
        );
        close(
            v.total_ccp_clearing_xva,
            (1. + 1.5 * ratio) * v.initial_margin_mva + v.residual_mpor_breach_cva,
        );
        assert_eq!(report(ratio, 0., 5.).total_ccp_clearing_xva, 0.);
        assert_eq!(report(ratio, 0.1, 0.).total_ccp_clearing_xva, 0.);
    }
}

#[test]
fn equal_remuneration_eliminates_margin_drag_even_with_signed_discount() {
    let report = |funding| {
        evaluate_gregory_kenyon_simm_mva_funding(&GregoryKenyonSimmMvaFundingSpec {
            initial_simm_margin_im0: 20.,
            ccp_cleared_margin_ratio: 0.6,
            bank_funding_spread_s_f: funding,
            custodian_remuneration_spread_s_c: 0.01,
            bank_hazard_rate_lambda_b: 0.,
            counterparty_hazard_rate_lambda_c: 0.01,
            ois_discount_rate_r: -0.01,
            maturity_years_t: 0.1,
        })
    };
    let flat = report(0.01);
    let mut profile = 0.;
    for i in 0..4 {
        let f = (i as f64 + 0.5) * 0.25;
        profile += (1. - f).sqrt() * (1. + 0.15 * f);
    }
    close(flat.bilateral_simm_expected_im_pv, profile / 2.);
    assert_eq!(flat.bilateral_simm_mva_charge, 0.);
    close(report(0.).ccp_cleared_mva_charge, -0.003 * profile);
}

#[test]
fn signed_discount_cancels_joint_intensity_including_both_rate_jets() {
    type J = Dual2<1>;
    let c = J::from_value;
    let r = J::variable(-(0.02 + 0.015 - 0.005), 0);
    let v = evaluate_gregory_brigo_first_to_default_bilateral_cva_dva(
        &GregoryBrigoBilateralCvaDvaSpec {
            expected_positive_exposure_epe: c(100.),
            expected_negative_exposure_ene: c(10.),
            counterparty_hazard_lambda_c: c(0.02),
            bank_own_hazard_lambda_b: c(0.015),
            common_shock_hazard_lambda_cb: c(0.005),
            counterparty_lgd_c: c(0.6),
            bank_own_lgd_b: c(0.6),
            risk_free_rate_r: r,
            maturity_years_t: c(5.),
        },
    );
    // Discounted density is constant, with duration T/2 and second moment T²/3.
    for (x, pv) in [
        (v.bilateral_first_to_default_cva, 5.25),
        (v.bilateral_first_to_default_dva, 0.375),
    ] {
        close(x.val, pv);
        close(x.d1[0], -2.5 * pv);
        close(x.d2[0][0], 25. / 3. * pv);
    }
}

#[test]
fn no_default_no_credit_charge_and_liquidity_survives_a_large_windfall() {
    let v =
        evaluate_burgard_kjaer_semi_replication_fva_cva_dva(&BurgardKjaerSemiReplicationXvaSpec {
            expected_positive_exposure_epe: 2_000_000.,
            expected_negative_exposure_ene: 10.,
            counterparty_hazard_rate_lambda_c: 0.,
            counterparty_lgd_c: 0.6,
            bank_hazard_rate_lambda_b: 0.01,
            bank_lgd_b: 0.6,
            bank_funding_shortfall_fraction_gamma_f: 1.,
            ois_discount_rate_r: -0.01,
            maturity_years_t: 2.,
        });
    assert_eq!(v.bilateral_cva_charge, 0.);
    assert_eq!(v.joint_survival_risky_annuity, 2.);
    close(v.bilateral_dva_benefit, 0.12);
    let w = evaluate_hull_white_burgard_kjaer_fva_dva2_separation(
        &HullWhiteBurgardKjaerFvaWindfallSpec {
            expected_positive_exposure_epe: 1e20,
            expected_negative_exposure_ene: 1e19,
            bank_default_hazard_lambda_b: 0.01,
            bank_loss_given_default_lgd_b: 0.6,
            pure_liquidity_funding_spread_s_liq: 1e-20,
            counterparty_hazard_lambda_c: 0.,
            ois_risk_free_rate_r: -0.01,
            maturity_years_t: 2.,
        },
    );
    close(w.shareholder_liquidity_fva, 1.8);
}

#[test]
fn normal_euler_matches_deterministic_signed_and_nearly_offsetting_books() {
    let net = |m1, m2, s1, s2, rho| {
        evaluate_pykhtin_rosen_euler_marginal_cva_netting_allocation(&PykhtinRosenMarginalCvaSpec {
            subportfolio_1_expected_mtm_mu1: m1,
            subportfolio_2_expected_mtm_mu2: m2,
            subportfolio_1_volatility_sigma1: s1,
            subportfolio_2_volatility_sigma2: s2,
            mtm_correlation_rho12: rho,
            counterparty_hazard_lambda_c: 0.03,
            counterparty_recovery_rate_rc: 0.4,
            risk_free_rate_r: -0.03,
        })
    };
    let v = net(10., -1., 0., 0., 0.);
    close(v.netting_set_epe, 9.);
    close(v.marginal_cva_subportfolio_1, 0.9);
    close(v.marginal_cva_subportfolio_2, -0.09);
    close(v.total_netting_set_cva, 0.81);
    assert_eq!(net(2., -2., 4., 4., -1.).netting_set_epe, 0.);
    for s in [1e-200_f64, 1., 1e200] {
        let residual = s - s.next_down();
        close(
            net(0., 0., s, s.next_down(), -1.).netting_set_epe,
            residual / (2. * std::f64::consts::PI).sqrt(),
        );
    }
}

#[test]
fn euler_marginals_agree_with_incremental_pricer_at_common_horizon() {
    let marginal = |scale| {
        evaluate_gregory_incremental_marginal_netting_set_cva(
            &GregoryIncrementalMarginalNettingCvaSpec {
                existing_portfolio_mtm_m1: 2.,
                new_trade_mtm_m2: -1.5 * scale,
                existing_portfolio_vol_sigma1: 3.,
                new_trade_vol_sigma2: 1.2 * scale,
                exposure_correlation_rho12: -0.995,
                counterparty_hazard_rate_lambda: 0.03,
                counterparty_recovery_rate_r: 0.4,
                ois_discount_rate_r: -0.03,
                maturity_years_t: 5.,
            },
        )
    };
    let v = marginal(1.);
    close(
        v.netted_portfolio_total_cva,
        v.euler_marginal_existing_cva + v.euler_marginal_trade_cva,
    );
    let h = 1e-5;
    let fd = (marginal(1. + h).netted_portfolio_total_cva
        - marginal(1. - h).netted_portfolio_total_cva)
        / (2. * h);
    assert!((v.euler_marginal_trade_cva - fd).abs() < 3e-11);
    assert_eq!(marginal(0.).standalone_new_trade_cva, 0.);
    close(
        v.incremental_trade_cva,
        v.netted_portfolio_total_cva - marginal(0.).netted_portfolio_total_cva,
    );
}

#[test]
fn ccp_and_rwa_inputs_are_currency_and_risk_weights() {
    let report = |mtm, notional| {
        evaluate_albanese_crepey_sa_ccr_kadd_capital_xva(&AlbaneseCrepeySaCcrKvaSpec {
            trade_notional: notional,
            current_mtm_value_v0: mtm,
            collateral_balance_c0: 0.,
            counterparty_risk_weight_w: 0.5,
            capital_hurdle_rate_h: 0.1,
            ois_discount_rate_r: 0.,
            joint_hazard_rate_lambda: 0.,
            maturity_years_t: 0.25,
        })
    };
    let addon = 100. * 0.005 * (-(-0.0125_f64).exp_m1()) / 0.05 * 0.5;
    for mtm in [-0.5, 0., 0.5] {
        let v = report(mtm, 100.);
        let m = (0.05 + 0.95 * (mtm / (1.9 * addon)).exp()).min(1.);
        let ead = 1.4 * (mtm.max(0.) + m * addon);
        close(v.initial_sa_ccr_exposure_at_default, ead);
        close(v.sa_ccr_pfe_multiplier, m);
        close(v.initial_regulatory_capital_k0, 0.105 * 0.50 * ead);
        close(
            report(1e-6 * mtm, 1e-4).lifetime_sa_ccr_kva,
            1e-6 * v.lifetime_sa_ccr_kva,
        );
    }
    close(report(0., 0.).initial_sa_ccr_exposure_at_default, 0.);
    let green =
        evaluate_green_basel_leverage_ratio_rwa_hurdle_kva(&GreenBaselLeverageRatioKvaSpec {
            initial_sa_ccr_ead0: 100.,
            gross_trade_notional: 500.,
            sa_ccr_addon_factor_psi: 0.04,
            counterparty_risk_weight_w: 0.5,
            cet1_capital_ratio_k: 0.105,
            leverage_ratio_requirement_gamma: 0.035,
            cva_capital_loading_beta: 0.,
            capital_hurdle_rate_h: 0.1,
            capital_funding_offset_phi: 0.,
            counterparty_hazard_rate_lambda: 0.,
            ois_discount_rate_r: -0.1,
            maturity_years_t: 2.,
        });
    // The linearly decaying EAD averages 50 over two years.
    close(green.rwa_only_kva_charge, 0.1 * 2. * 0.105 * 0.5 * 50.);
    close(green.leverage_ratio_only_kva_charge, 0.1 * 2. * 0.035 * 60.);
}

#[test]
fn independence_multiplier_is_invariant_to_scale_and_discount() {
    let report = |mu, sigma, hazard| {
        evaluate_gregory_hull_white_wrong_way_risk_cva(&GregoryHullWhiteWwrCvaSpec {
            baseline_exposure_mu: mu,
            exposure_volatility_sigma_x: sigma,
            baseline_hazard_rate_lambda0: hazard,
            log_intensity_vol_sigma_lambda: 0.3,
            exposure_credit_corr_rho: 0.,
            recovery_rate: 0.4,
            risk_free_rate: 0.,
            maturity_years_t: 2.,
        })
    };
    close(report(0., 0., 0.01).independent_epe, 0.);
    let v = report(2., 0., 1e-20);
    close(v.wwr_cva_multiplier, 1.);
    close(v.independent_cva, 2.4e-20);
    // 100-decimal Gaussian integral, with density below the f64 minimum.
    let tail = report(-39e100, 1e100, 0.01);
    close(tail.independent_epe, 1.370_795_690_407_386e-234);
    close(tail.wwr_cva_multiplier, 1.);
}

fn contagion<T: Real>(
    primary: T,
    secondary: T,
    jump: T,
    t: T,
) -> JarrowYuPrimarySecondaryContagionMetrics<T> {
    evaluate_jarrow_yu_primary_secondary_contagion_counterparty_cva(
        &JarrowYuPrimarySecondaryContagionSpec {
            primary_firm_hazard_rate: primary,
            secondary_firm_baseline_hazard: secondary,
            contagion_hazard_jump: jump,
            contract_maturity_years: t,
            reference_exposure: T::from_f64(20.),
        },
    )
}

#[test]
fn contagion_requires_a_primary_default_then_a_secondary_jump() {
    // Independent quadrature over the primary default time, including survival to T.
    let (a, b, j, t) = (0.025_f64, 0.018_f64, 0.065_f64, 5.);
    let v = contagion(a, b, j, t);
    let density = |u: f64| a * (-a * u - b * t - j * (t - u)).exp();
    let step = t / 256.;
    let mut survival = (-(a + b) * t).exp();
    for i in 0..256 {
        let left = i as f64 * step;
        survival +=
            step * (density(left) + 4. * density(left + step * 0.5) + density(left + step)) / 6.;
    }
    close(v.secondary_unconditional_survival_prob, survival);
    close(
        v.contagion_default_prob_increment,
        (-b * t).exp() - survival,
    );
    close(v.jarrow_yu_contagion_cva, 12. * (1. - survival));
    close(
        v.contagion_spread_surcharge_bps,
        6000. * (-survival.ln() / t - b),
    );
    for v in [
        contagion(0., b, j, t),
        contagion(a, b, 0., t),
        contagion(a, b, j, 0.),
    ] {
        close(v.contagion_default_prob_increment, 0.);
        close(v.contagion_spread_surcharge_bps, 0.);
    }
    let short = contagion(a, b, j, 1e-20);
    close(short.contagion_default_prob_increment, 0.5 * a * j * 1e-40);
    close(short.contagion_spread_surcharge_bps, 3000. * a * j * 1e-20);
}

#[test]
fn equal_contagion_rates_give_erlang_survival_and_smooth_risk() {
    type J = Dual2<2>;
    let a = 0.025;
    let t = 5.;
    let s = contagion(
        J::variable(a, 0),
        J::from_value(0.),
        J::variable(a, 1),
        J::from_value(t),
    )
    .secondary_unconditional_survival_prob;
    let df = (-a * t).exp();
    close(s.val, (1. + a * t) * df);
    for i in 0..2 {
        close(s.d1[i], -0.5 * a * t * t * df);
        close(s.d2[i][i], a * t.powi(3) * df / 3.);
        close(s.d2[i][1 - i], (-0.5 + a * t / 6.) * t * t * df);
    }
}

#[test]
fn short_bilateral_closeout_and_overlap_are_direct_cash_differences() {
    // At vanishing maturity Vrep - Vrf = -V s_rep (λ + s_f - s_rep) T²/2 + O(T³).
    let t = 1e-14;
    let v = evaluate_brigo_francischello_pallavicini_closeout_xva(
        &BrigoFrancischelloPallaviciniCloseoutXvaSpec {
            risk_free_mark_to_market_v0: 0.1,
            counterparty_hazard_rate_lambda_c: 0.02,
            institution_hazard_rate_lambda_b: 0.01,
            counterparty_lgd_c: 0.6,
            institution_lgd_b: 0.6,
            uncollateralized_funding_spread_sf: 0.004,
            maturity_years_t: t,
        },
    );
    close(
        v.closeout_convention_xva_wedge,
        -0.05 * 0.016 * 0.018 * t * t,
    );

    let b = evaluate_gregory_albanese_bilateral_cva_dva_first_to_default_survival(
        &GregoryAlbaneseBilateralFtdCvaDvaSpec {
            expected_positive_exposure_epe: 100.,
            expected_negative_exposure_ene: 0.,
            counterparty_hazard_rate_lambda_c: 0.02,
            own_bank_hazard_rate_lambda_b: 1e-20,
            counterparty_lgd_c: 0.5,
            own_bank_lgd_b: 0.5,
            ois_discount_rate_r: -0.02,
            maturity_years_t: 4.,
        },
    );
    let overlap: f64 = [0.5_f64, 1.5, 2.5, 3.5]
        .into_iter()
        .map(|u| u * u.sqrt() * 1e-20)
        .sum();
    close(b.first_to_default_survival_overlap_reduction, overlap);
    close(b.bilateral_ftd_dva_benefit, 0.);
}

#[test]
fn unilateral_swap_adjustment_ignores_own_default_and_respects_swaption_units() {
    let report = |bank, vol| {
        evaluate_sorensen_bollier_swap_default_replacement_cva(&SorensenBollierSwapDefaultSpec {
            forward_par_swap_rate: 0.0007,
            contract_swap_coupon: 0.0002,
            swap_rate_volatility: vol,
            counterparty_hazard_rate: 0.02,
            own_institution_hazard_rate: bank,
        })
    };
    let p = report(0.1, 0.);
    close(p.payer_swaption_replacement_value_pct, 0.22);
    close(p.receiver_swaption_replacement_value_pct, 0.);
    close(
        p.unilateral_swap_cva_bps,
        60. * 0.22 * (-(-0.1_f64).exp_m1()),
    );
    close(
        p.bilateral_net_swap_cva_bps,
        p.unilateral_swap_cva_bps * (-0.25_f64).exp(),
    );
    let q = report(0.1, 0.5);
    close(
        q.payer_swaption_replacement_value_pct - q.receiver_swaption_replacement_value_pct,
        0.22,
    );
    close(
        q.unilateral_swap_cva_bps,
        report(0., 0.5).unilateral_swap_cva_bps,
    );
}

#[test]
fn zero_basis_is_a_regular_point_for_the_funding_surcharge() {
    let report = |spread| {
        evaluate_kenyon_post_crisis_stochastic_basis_xva(&KenyonPostCrisisBasisXvaSpec {
            ois_discount_rate: 0.,
            libor_ois_basis_spread: spread,
            basis_spread_volatility: 0.004,
            basis_hazard_correlation: 0.25,
            counterparty_hazard_rate: 0.01,
            maturity_years: 4.,
        })
    };
    let flat = report(0.);
    close(flat.deterministic_basis_exposure_bps, 0.);
    close(
        flat.basis_wrong_way_cva_surcharge_bps,
        0.6 * (-(-0.04_f64).exp_m1()) * 40_000. * 0.25 * 0.004 * 2. * 0.45,
    );
    close(report(-0.005).deterministic_basis_exposure_bps, -200.);
    close(
        report(0.005).basis_wrong_way_cva_surcharge_bps,
        flat.basis_wrong_way_cva_surcharge_bps,
    );
}

#[test]
fn cds_gap_separates_replacement_jump_and_simultaneous_loss() {
    let report = |seller, jump, simultaneous, spread| {
        evaluate_brigo_capponi_cds_contagion_gap_cva(&BrigoCapponiCdsContagionGapCvaSpec {
            reference_hazard_rate_lambda_ref: 0.02,
            protection_seller_hazard_rate_lambda_c: seller,
            contractual_running_spread_s_cds: spread,
            contagion_spread_jump_gamma: jump,
            simultaneous_default_prob_p_sim: simultaneous,
            reference_recovery_rate_r_ref: 0.4,
            counterparty_recovery_rate_r_c: 0.4,
            ois_discount_rate_r: -0.02,
            maturity_years_t: 2.,
        })
    };
    close(
        report(0., 0.5, 1., 0.012).total_contagion_adjusted_cds_cva,
        0.,
    );
    close(report(0.01, 0., 0., 0.012).independent_replacement_cva, 0.);
    let jump = report(0.01, 0.5, 0., 0.012);
    let weight = 0.6 * (1. - (-0.06_f64).exp()) / 3. * 0.02_f64.exp();
    close(
        jump.contagion_jump_gap_cva_addon,
        weight * 0.006 * (-(-0.01_f64).exp_m1()) / 0.01,
    );
    let simultaneous = report(0.01, 0., 1., 0.001);
    close(simultaneous.simultaneous_double_default_loss, weight * 0.6);
    close(simultaneous.total_contagion_adjusted_cds_cva, weight * 0.6);
    let mixture = report(0.01, 0., 0.25, 0.001);
    close(
        mixture.total_contagion_adjusted_cds_cva,
        weight * (0.75 * 0.011 + 0.25 * 0.6),
    );
}

#[test]
fn exponential_tilt_matches_deterministic_exposure_and_recovery_boundaries() {
    let report = |lgd, t| {
        evaluate_hull_white_exponential_hazard_wrong_way_risk_cva(&HullWhiteExponentialWwrCvaSpec {
            portfolio_expected_mtm_mu_v: 2.,
            portfolio_exposure_vol_sigma_v: 0.,
            baseline_cds_hazard_rate_lambda0: 0.025,
            wwr_exponential_sensitivity_b: 0.5,
            counterparty_lgd: lgd,
            ois_discount_rate_r: -0.025,
            maturity_years_t: t,
        })
    };
    for (lgd, t) in [(0.6, 5.), (0., 5.), (0.6, 0.)] {
        let v = report(lgd, t);
        close(v.calibration_intercept_a_t, 0.025_f64.ln() - 1.);
        close(v.independent_expected_positive_exposure, 2.);
        close(v.wwr_girsanov_shifted_epe, 2.);
        close(v.wwr_cva_multiplier_ratio, 1.);
        close(v.wrong_way_risk_adjusted_cva, lgd * 2. * 0.025 * t);
    }
}

#[test]
fn partial_single_class_clearing_uses_residual_weights() {
    let report = |alpha, rho| {
        evaluate_duffie_zhu_central_clearing_netting_efficiency(
            &DuffieZhuCentralClearingNettingEfficiencySpec {
                clearing_member_count_n: 2.,
                asset_class_count_k: 2.,
                cleared_class_share_alpha: alpha,
                bilateral_exposure_volatility_sigma: (2. * std::f64::consts::PI).sqrt(),
                cross_asset_correlation_rho: rho,
                default_fund_mutualization_weight_phi: 0.,
            },
        )
    };
    for rho in [-1., -0.8, 0., 0.4, 1.] {
        for alpha in [0., 0.5, 1.] {
            let v = report(alpha, rho);
            let remaining = 1. - alpha;
            close(v.bilateral_cross_asset_epe, (2. + 2. * rho).sqrt());
            close(
                v.fragmented_single_ccp_plus_bilateral_epe,
                alpha + (1. + remaining * remaining + 2. * rho * remaining).sqrt(),
            );
            close(v.multilateral_netting_efficiency_ratio, 1.);
        }
    }
}

#[test]
fn capital_fungibility_saturates_at_funding_need() {
    let report = |fraction| {
        evaluate_crepey_sabbagh_song_capital_funding_kva_fva_overlap(
            &CrepeySabbaghSongCapitalFundingXvaSpec {
                uncollateralized_funding_need_m: 5.,
                economic_capital_at_risk_ec: 10.,
                capital_fungibility_fraction_phi: fraction,
                unsecured_funding_spread_lambda_f: 0.02,
                shareholder_hurdle_rate_h: 0.08,
                maturity_years_t: 2.,
            },
        )
    };
    close(report(0.).capital_fungibility_fva_deduction, 0.);
    close(
        report(0.25).capital_adjusted_fva,
        report(0.).naive_unadjusted_fva * 0.5,
    );
    close(report(0.5).capital_adjusted_fva, 0.);
    close(report(1.).capital_adjusted_fva, 0.);
    close(
        report(1.).capital_fungibility_fva_deduction,
        report(0.).naive_unadjusted_fva,
    );
}

#[test]
fn initial_margin_carry_preserves_bps_and_certain_survival() {
    let report = |survival| {
        evaluate_kenyon_green_simm_mva_replication(&KenyonGreenSimmMvaSpec {
            expected_initial_margin_bps: 2.,
            hedger_funding_spread_bps: 4.,
            im_custodian_haircut_bps: 1.,
            joint_survival_probability: survival,
            effective_duration_years: 0.1,
        })
    };
    let v = report(1.);
    close(v.replicated_simm_mva_bps, 1e-4);
    close(v.im_cva_mitigation_benefit_bps, 0.);
    close(report(0.).replicated_simm_mva_bps, 0.);
}

#[test]
fn unilateral_contagion_charge_excludes_own_hazard() {
    let report = |bank| {
        evaluate_bo_capponi_portfolio_contagion_bilateral_cva(&BoCapponiContagionBilateralCvaSpec {
            portfolio_notional_exposure_n: 10.,
            counterparty_baseline_hazard_lambda_c: 0.03,
            institution_baseline_hazard_lambda_i: bank,
            reference_to_counterparty_contagion_alpha: 0.,
            portfolio_reference_hazard_lambda_ref: 0.02,
            horizon_years_t: 5.,
        })
    };
    let uni = report(0.);
    close(uni.contagion_effective_counterparty_hazard, 0.03);
    close(
        uni.contagion_unilateral_cva,
        3.6 * (-0.1_f64).exp_m1() * (-0.15_f64).exp_m1(),
    );
    close(
        uni.contagion_unilateral_cva,
        uni.net_bo_capponi_bilateral_cva,
    );
    close(
        uni.contagion_unilateral_cva,
        report(0.1).contagion_unilateral_cva,
    );
    assert!(report(0.1).net_bo_capponi_bilateral_cva < uni.net_bo_capponi_bilateral_cva);
}

fn structural<T: Real>(dr: T, dc: T, r: T, l: T, n: T) -> LiptonSeppStructuralJumpCdsCvaMetrics<T> {
    evaluate_lipton_sepp_structural_correlated_jump_cds_cva(&LiptonSeppStructuralJumpCdsCvaSpec {
        reference_distance_to_default: dr,
        counterparty_distance_to_default: dc,
        diffusive_asset_correlation: r,
        simultaneous_downward_jump_intensity: l,
        reference_cds_lgd_notional: n,
    })
}

#[test]
fn common_shocks_replace_diffusive_defaults_once() {
    // Independent 120-decimal integration over the counterparty Gaussian factor.
    for (dr, dc, r, l, cond, loss) in [
        (
            0.4,
            0.4,
            0.9,
            0.03,
            0.822_797_798_342_314,
            4.479_614_322_853_137,
        ),
        (
            2.1,
            2.35,
            0.42,
            0.045,
            0.509_609_609_887_906_5,
            0.124_291_954_134_478_15,
        ),
        (2., 8., 0.65, 0.03, 1., 0.006_205_256_797_944_605),
    ] {
        let v = structural(dr, dc, r, l, 25.);
        close(v.conditional_joint_default_probability, cond);
        close(v.total_structural_jump_cds_cva, loss);
        close(
            v.diffusive_structural_cds_cva + v.cojump_wrong_way_cva_surcharge,
            loss,
        );
        let swapped = structural(dc, dr, r, l, 25.);
        close(swapped.total_structural_jump_cds_cva, loss);
        assert!(v.conditional_joint_default_probability <= 1.);
    }
    close(
        structural(1., 2., 1., 0., 25.).conditional_joint_default_probability,
        1.,
    );
    close(
        structural(1., 2., -1., 0., 25.).conditional_joint_default_probability,
        0.,
    );
}

#[test]
fn conditioned_structural_tail_retains_cash_and_correlation_jets() {
    type J = Dual2<1>;
    let c = J::from_value;
    let v = structural(c(2.), c(39.), J::variable(0., 0), c(0.), c(1e100));
    close(
        v.diffusive_structural_cds_cva.val,
        7.307_049_968_145_236e-235,
    );
    close(v.cojump_wrong_way_cva_surcharge.val, 0.);
    let p = v.conditional_joint_default_probability;
    close(p.val, 0.022_750_131_948_179_21);
    // Plackett at ρ=0 gives φ(2) φ(39) / Φ(−39) and a second derivative 2·39 times that.
    close(p.d1[0], 2.107_030_263_366_115);
    close(p.d2[0][0], 78. * p.d1[0]);
    let v = structural(40., 39., 1., 0., 1e100);
    close(
        v.conditional_joint_default_probability,
        6.829_464_213_894_634e-18,
    );
    close(v.total_structural_jump_cds_cva, 2.193_536_124_549_018e-250);
}

#[test]
fn signed_funding_rates_and_ambiguity_have_separate_derivatives() {
    type J = Dual2<3>;
    for (cash, rate) in [(-0.65, 0.048), (0.65, 0.032)] {
        let c = J::from_value;
        let v = evaluate_el_karoui_peng_quenez_asymmetric_rate_bsde_xva(
            &ElKarouiPengQuenezNonlinearBsdeFundingConfig {
                uncollateralized_borrowing_rate: J::variable(0.048, 0),
                lending_placement_rate: J::variable(0.032, 1),
                net_cash_account_balance: J::variable(cash, 2),
                hedging_portfolio_volatility_z: c(0.2),
                ambiguity_aversion_kappa: c(0.1),
            },
        );
        let driver = v.asymmetric_funding_driver_bps;
        close(driver.val, -10_000. * cash * rate);
        let side = usize::from(cash > 0.);
        close(driver.d1[side], -10_000. * cash);
        close(driver.d1[1 - side], 0.);
        close(driver.d2[2][side], -10_000.);
        close(v.ambiguity_volatility_penalty_bps.val, 200.);
        let upper = 2.4 * (driver.val + 200.) * (1. + 0.8 * 0.02);
        close(v.comparison_theorem_upper_price_wedge_bps.val, upper);
        close(
            v.nonlinear_bsde_total_xva_bps.val,
            driver.val + 200. + 0.35 * upper,
        );
    }
}

#[test]
fn game_price_stays_within_both_obstacles_and_reconciles_cash() {
    for upper in [99.02, 100., 107.] {
        for value in [-1000., 98., 99., 100., 103., 1000.] {
            let v = evaluate_dumitrescu_quenez_sulem_defaultable_game_bsde_xva(
                &DumitrescuQuenezSulemGameBsdeSpec {
                    continuation_derivative_value: value,
                    holder_lower_exercise_obstacle: 99.,
                    issuer_upper_cancellation_obstacle: upper,
                    bilateral_default_intensity_bps: 155.,
                    imperfect_funding_spread_bps: 48.,
                },
            );
            assert!((99.0..=upper).contains(&v.equilibrium_game_option_value));
            close(
                v.equilibrium_game_option_value,
                value + v.holder_early_exercise_premium
                    - v.issuer_cancellation_value_reduction
                    - v.drbsde_default_funding_adjustment,
            );
        }
    }
}

#[test]
fn full_recognition_of_default_component_removes_shareholder_charge() {
    let v = evaluate_hull_white_fva_dva_funding_spread_irrelevance_wedge(
        &HullWhiteFvaDvaIrrelevanceWedgeSpec {
            expected_funding_exposure: 2.,
            dealer_total_funding_spread_bps: 120.,
            dealer_default_risk_spread_bps: 120.,
            effective_funding_maturity: 5.,
            dva2_accounting_offset_fraction: 1.,
        },
    );
    close(v.gross_desk_fva_charge, 0.12);
    close(v.dealer_default_dva2_benefit, 0.12);
    close(v.pure_liquidity_basis_fva, 0.);
    close(v.shareholder_economic_valuation_wedge, 0.);
}

#[test]
fn collateral_basis_uses_signed_mark_and_bps() {
    for mark in [-12., 0., 12.] {
        let v = evaluate_bielecki_rutkowski_hedger_funding_collateral_bsde(
            &BieleckiRutkowskiHedgerFundingSpec {
                clean_derivative_mtm: mark,
                collateralization_fraction: 1.,
                treasury_borrowing_lending_spread_bps: 120.,
                collateral_remuneration_basis_bps: -15.,
                hedge_repo_basis_bps: 0.,
            },
        );
        close(v.hedger_asymmetric_fva, 0.);
        close(v.hedger_replicated_price, mark * (1. + 3.8 * 0.0015));
    }
}

#[test]
fn running_cds_loss_converts_gap_per_hundred_to_annual_basis_points() {
    let gap = |alpha, seller| {
        evaluate_bielecki_cialenco_iyigunler_collateralized_cds_wwr(
            &BieleckiCialencoIyigunlerCdsWwrSpec {
                reference_default_intensity: 0.022,
                counterparty_default_intensity: seller,
                contagion_intensity_multiplier: alpha,
                collateralization_fraction: 1.,
                cure_period_years: 0.04,
            },
        )
    };
    let flat = gap(1., 0.015);
    close(flat.cure_period_gap_exposure, 0.);
    close(flat.residual_unhedged_wwr_share, 0.);
    let jump = gap(3.4, 0.015);
    close(
        jump.contagion_cds_spread_jump_bps,
        10_000. * 0.6 * 0.022 * 2.4,
    );
    close(jump.residual_unhedged_wwr_share, 1.);
    let loss_pv = 0.6 * 0.015 * jump.cure_period_gap_exposure * 4.2;
    close(jump.wwr_collateralized_cva_bps * 1e-4 * 100. * 4.2, loss_pv);
    close(gap(3.4, 0.).wwr_collateralized_cva_bps, 0.);
}

#[test]
fn cleared_member_buffers_stop_the_network_shortfall_and_margin_floor() {
    let report = |buffer| {
        evaluate_cont_minca_cds_network_clearing_spiral_xva(&ContMincaCdsNetworkClearingXvaSpec {
            gross_network_cds_notional_g: 10.,
            multilateral_compression_ratio_nu: 0.5,
            reference_credit_shock_fraction_delta: 0.02,
            dealer_liquid_collateral_buffer_b: buffer,
            network_receivables_spectral_radius_rho: 0.99,
            fire_sale_deadweight_loss_alpha: 0.5,
        })
    };
    let stressed = report(0.06);
    close(stressed.net_post_compression_cds_payable, 0.1);
    close(stressed.first_round_liquidity_shortfall, 0.04);
    close(stressed.systemic_network_xva_charge, 2.);
    close(report(0.2).systemic_network_xva_charge, 0.);
    let im = evaluate_capponi_cheng_clearinghouse_margin_skin_in_game(
        &CapponiChengClearinghouseMarginSpec {
            member_position_volatility_sigma: 0.4,
            tail_loss_decay_alpha: 1.,
            member_default_probability_pi: 0.01,
            collateral_funding_cost_lambda_c: 0.03,
            default_waterfall_penalty_gamma_d: 1.,
            ccp_skin_in_the_game_share_s: 0.,
        },
    );
    close(im.optimal_initial_margin_requirement, 0.);
    close(im.expected_default_waterfall_shortfall, 0.004);
    close(im.ccp_skin_in_the_game_exposure, 0.);
}

#[test]
fn clearing_amounts_scale_but_basis_points_and_savings_ratios_do_not() {
    let margin = |vol, share| {
        evaluate_duffie_scheicher_vuillemey_ccp_collateral_demand(
            &DuffieScheicherVuillemeyCollateralDemandSpec {
                gross_bilateral_exposure_vol: vol,
                dealer_network_count: 14.,
                central_clearing_share: share,
                cross_asset_netting_correlation: 0.35,
                collateral_funding_spread_bps: 42.,
            },
        )
    };
    for share in [0., 0.68, 1.] {
        let v = margin(1., share);
        let micro = margin(1e-10, share);
        close(v.clearing_adjusted_mva_bps, micro.clearing_adjusted_mva_bps);
        close(
            v.net_collateral_saving_ratio,
            micro.net_collateral_saving_ratio,
        );
        close(
            v.ccp_initial_margin_demand * 1e-10,
            micro.ccp_initial_margin_demand,
        );
        close(
            v.bilateral_initial_margin_demand * 1e-10,
            micro.bilateral_initial_margin_demand,
        );
    }
    close(margin(1., 0.).ccp_initial_margin_demand, 0.);
    close(margin(1., 1.).bilateral_initial_margin_demand, 0.);
}

#[test]
fn loan_equivalent_buffer_and_rating_mitigation_require_actual_excess_risk() {
    let v =
        evaluate_picoult_calibrated_loan_equivalent_exposure_cva(&PicoultLoanEquivalentCvaSpec {
            expected_positive_exposure: 0.01,
            peak_potential_future_exposure: 0.012,
            loan_equivalent_alpha_multiplier: 1.5,
            counterparty_cds_spread_bps: 0.2,
            effective_risky_duration: 0.1,
        });
    close(v.calibrated_loan_equivalent_exposure, 0.015);
    close(v.unexpected_exposure_capital_buffer, 0.);
    close(v.total_cva_and_capital_charge, 2e-8);
    let swap =
        evaluate_huge_lando_rating_based_two_sided_swap_credit(&HugeLandoRatingBasedSwapSpec {
            payer_default_intensity_bps: 100.,
            receiver_default_intensity_bps: 0.,
            rating_downgrade_trigger_intensity: 0.,
            swap_rate_volatility_bps: 50.,
            swap_maturity_years: 4.,
        });
    close(swap.downgrade_clause_spread_reduction_bps, 0.);
    close(swap.rating_adjusted_swap_spread_bps, 22.);
}

#[test]
fn conditional_bridge_prices_the_positive_part_at_relative_volatility() {
    let report = |sigma, scale| {
        evaluate_lomibao_zhu_conditional_valuation_bridge_cva(&LomibaoZhuConditionalBridgeCvaSpec {
            terminal_node_exposure: 12.5 * scale,
            initial_node_exposure: 8. * scale,
            bridge_exposure_volatility: sigma,
            counterparty_hazard_rate: 0.022,
            loss_given_default: 0.6,
            bridge_horizon_years: 2.,
        })
    };
    // 90-digit independent quadrature of the negative tail at σ=26%.
    let premium = 8.725_921_622_690_434e-9;
    for scale in [1., 0., 1e-180, 1e306] {
        let v = report(0.26, scale);
        close(v.bridge_convexity_epe_increment, premium * scale);
        close(v.midpoint_bridge_epe, (10.25 + premium) * scale);
        close(v.integrated_bridge_epe, (10.25 + 2. * premium / 3.) * scale);
        close(
            v.conditional_bridge_cva,
            0.6 * v.integrated_bridge_epe * (-(-0.044_f64).exp_m1()),
        );
        close(report(0., scale).bridge_convexity_epe_increment, 0.);
    }
}

#[test]
fn conditional_bridge_sigma_risk_and_zero_horizon_limit() {
    type J = Dual2<1>;
    let c = J::from_value;
    let mut spec = LomibaoZhuConditionalBridgeCvaSpec {
        terminal_node_exposure: c(12.5),
        initial_node_exposure: c(8.),
        bridge_exposure_volatility: J::variable(0.26, 0),
        counterparty_hazard_rate: c(1e-20),
        loss_given_default: c(0.6),
        bridge_horizon_years: c(2.),
    };
    let v = evaluate_lomibao_zhu_conditional_valuation_bridge_cva(&spec);
    let z = 2.0_f64.sqrt() / 0.26;
    let vega = 10.25 / 2.0_f64.sqrt() * z.norm_pdf();
    close(v.midpoint_bridge_epe.d1[0], vega);
    close(v.midpoint_bridge_epe.d2[0][0], vega * z * z / 0.26);
    close(
        v.conditional_bridge_cva.val,
        1.2e-20 * v.integrated_bridge_epe.val,
    );
    spec.bridge_horizon_years = J::variable(0., 0);
    let v = evaluate_lomibao_zhu_conditional_valuation_bridge_cva(&spec);
    assert_eq!(v.midpoint_bridge_epe.into_parts(), c(10.25).into_parts());
    close(v.conditional_bridge_cva.val, 0.);
    close(v.conditional_bridge_cva.d1[0], 0.6e-20 * 10.25);
}

#[test]
fn pykhtin_margin_period_cva_is_the_default_weighted_residual_call() {
    let report = |v, sigma, t, hazard, lgd, fraction| {
        evaluate_pykhtin_mpor_exposure(&PykhtinMporExposureSpec {
            mark_to_market: v,
            exposure_volatility: sigma,
            mpor_years: t,
            hazard_rate: hazard,
            loss_given_default: lgd,
            collateral_fraction: fraction,
        })
    };
    for v in [-12., 0., 12.] {
        let r = report(v, 4.5, 0.04, 1e-20, 0.6, 1.);
        let epe = 0.9 / std::f64::consts::TAU.sqrt();
        close(r.epe, epe);
        close(r.cva, 0.6 * 4e-22 * epe);
        close(r.collateral_benefit, v);
        close(report(v, 4.5, 0.04, 0., 0.6, 0.65).cva, 0.);
        close(report(v, 4.5, 0.04, 0.025, 0., 0.65).cva, 0.);
        close(report(v, 4.5, 0., 0.025, 0.6, 0.65).cva, 0.);
        let det = report(v, 0., 0.04, 0.025, 0.6, 0.65);
        close(det.epe, (v * 0.35).max(0.));
        close(det.cva / 0.6 + det.discounted_exposure, det.epe);
    }
}

#[test]
fn pykhtin_validates_credit_terms_and_live_derivatives() {
    type J = Dual2<1>;
    let c = J::from_value;
    let mut s = PykhtinMporExposureSpec {
        mark_to_market: c(-1.),
        exposure_volatility: c(0.),
        mpor_years: c(1.),
        hazard_rate: c(0.),
        loss_given_default: c(1.),
        collateral_fraction: c(1.),
    };
    s.validate().unwrap();
    s.loss_given_default = c(1.1);
    assert!(s.validate().is_err());
    s.loss_given_default = c(0.6);
    s.mpor_years = c(-1.);
    assert!(s.validate().is_err());
    s.mpor_years = c(1.);
    s.hazard_rate.d2[0][0] = f64::NAN;
    assert!(s.validate().is_err());
}

#[test]
fn zero_discount_csa_liquidity_and_disputed_margin_limits() {
    let r = evaluate_kenyon_green_asymmetric_csa_collateral_liquidity_lva(&KenyonGreenCsaLvaSpec {
        expected_portfolio_mtm_mu: -10.,
        portfolio_mtm_volatility_sigma: 0.,
        csa_receive_threshold_h_rec: 1.,
        csa_post_threshold_h_post: 2.,
        posted_collateral_liquidity_spread: 0.01,
        received_collateral_remuneration_drag: 0.02,
        ois_discount_rate_r: 0.,
        maturity_years_t: 5.,
    });
    close(r.total_asymmetric_csa_lva_charge, 0.4);
    let r = evaluate_andersen_pykhtin_sokol_mpor_dispute_spike_cva(
        &AndersenPykhtinSokolMporDisputeSpec {
            portfolio_mtm_volatility_sigma: 0.,
            base_mpor_years_delta: 0.04,
            unpaid_cashflow_spike_c: 3.,
            variation_margin_receipt_fraction_alpha: 0.,
            initial_margin_cushion_i0: 1.,
            counterparty_hazard_lambda: 0.02,
            counterparty_lgd: 0.6,
            ois_discount_rate_r: -0.02,
        },
    );
    close(r.aps_mpor_adjusted_cva, 0.6 * 2. * 0.02 * 5.);
    let r = evaluate_lou_economic_value_of_collateral_xva(&LouEconomicCollateralValueSpec {
        expected_collateral_balance: 100.,
        ois_rate: -0.01,
        csa_collateral_rate: -0.008,
        bank_funding_spread: 0.02,
        collateral_encumbrance_haircut: 0.5,
        maturity_years: 2.,
    });
    close(r.economic_value_of_collateral, 1.6);
}

#[test]
fn deterministic_collateral_currency_switch_charges_no_time_value() {
    for sigma in [0., 0.001] {
        let r = evaluate_piterbarg_lou_multicurrency_csa_ctd_collateral(
            &PiterbargLouMulticurrencyCsaCtdSpec {
                collateralized_exposure_e0: 0.25,
                domestic_collateral_spread_s1: 0.002,
                foreign_swapped_collateral_spread_s2: 0.003,
                collateral_spread_diff_vol_sigma: sigma,
                switch_horizon_years_t: 4.,
                operational_switching_friction_c: 0.001,
            },
        );
        let option = sigma * 2. / std::f64::consts::TAU.sqrt();
        close(r.ctd_switch_option_convexity_bps, 1e4 * option);
        close(r.multicurrency_ctd_colva, 0.002 + option);
    }
    for (basis, probability) in [(-0.02, 0.), (0., 0.5), (0.02, 1.)] {
        let r = evaluate_piterbarg_choice_of_collateral_currency_csa_convexity(
            &PiterbargCollateralCurrencyCsaSpec {
                expected_collateral_basis_spread: basis,
                collateral_basis_volatility: 0.,
                derivative_exposure_volatility: 0.5,
                payoff_collateral_correlation: 0.4,
                maturity_years: 3.,
            },
        );
        close(r.foreign_collateral_switch_probability, probability);
        close(r.total_ctd_csa_adjustment_bps, 3e4 * basis.max(0.));
    }
}

#[test]
fn margin_basis_cancels_the_common_market_risk_premium() {
    for beta in [0., 0.75, -0.5] {
        let r = evaluate_garleanu_pedersen_margin_capm_csa_basis(
            &GarleanuPedersenMarginCapmBasisSpec {
                cash_asset_haircut: 0.28,
                csa_derivative_margin: 0.04,
                shadow_funding_cost_bps: 185.,
                consumption_capm_beta: beta,
                market_risk_premium_bps: 520.,
            },
        );
        close(r.margin_basis_spread_bps, 0.24 * 185.);
        close(r.cash_asset_required_return_bps, beta * 520. + 0.28 * 185.);
        close(
            r.csa_derivative_required_return_bps,
            beta * 520. + 0.04 * 185.,
        );
    }
}

#[test]
fn asymmetric_collateral_sweep_nets_the_reported_dva() {
    for (i, ratio) in [0., 0.35, 0.70, 1.].into_iter().enumerate() {
        let r = evaluate_fujii_takahashi_asymmetric_collateral_cva(
            &FujiiTakahashiAsymmetricCollateralXvaConfig {
                counterparty_posting_ratio: ratio,
                institution_posting_ratio: 0.2,
                foreign_collateral_basis_spread: 0.002,
                counterparty_hazard_rate: 0.02,
                institution_hazard_rate: 0.01,
            },
        );
        close(
            r.total_asymmetric_xva_bps,
            r.asymmetric_cva_bps - r.asymmetric_dva_bps + r.asymmetric_csa_basis_adjustment_bps,
        );
        close(
            r.counterparty_posting_sweep_xva_bps[i],
            r.total_asymmetric_xva_bps,
        );
    }
}

#[test]
fn collateral_optimizer_minimizes_the_reported_cost_including_initial_margin() {
    for (im, gamma, optimum) in [
        (0.01, 0.04, 0.5),
        (0.04, 0.04, 0.),
        (0., 0.01, 1.),
        (0., 0., 1.),
    ] {
        let r = evaluate_capponi_frei_dynamic_collateral_optimization_xva(
            &CapponiFreiCollateralXvaSpec {
                gross_notional_exposure: 0.25,
                compression_efficiency: 0.4,
                funding_spread_ois: 0.01,
                initial_margin_spread: im,
                counterparty_lgd_intensity: 0.02,
                collateral_posting_convexity: gamma,
                maturity_years: 2.,
            },
        );
        let cost = |x: f64| 2e4 * 0.25 * ((1. - x) * 0.03 + im * x + 0.5 * gamma * x * x);
        close(r.optimal_collateralization_ratio, optimum);
        close(r.optimized_total_xva_bps, 0.6 * cost(optimum));
        close(r.compression_xva_savings_bps, 0.4 * cost(optimum));
        for x in 0..=100 {
            assert!(cost(optimum) <= cost(x as f64 / 100.) + 1e-13);
        }
    }
}

#[test]
fn credit_downgrade_and_break_probabilities_include_exact_endpoints() {
    for lambda in [0., 0.02] {
        let r = evaluate_elouerkhaoui_credit_trigger_csa_xva(&ElouerkhaouiCreditTriggerCsaSpec {
            uncollateralized_epe_bps: 100.,
            pre_downgrade_threshold_ratio: 0.5,
            downgrade_trigger_hazard: lambda,
            counterparty_default_hazard: 0.02,
            unsecured_funding_spread: 0.,
        });
        let pd = -(-0.1_f64).exp_m1();
        // With identical clocks, half of joint events have downgrade first.
        let joint = if lambda == 0. { 0. } else { pd * pd * 0.5 };
        close(r.trigger_cva_reduction_bps, 0.6 * 50. * 0.82 * joint);
        close(r.contingent_downgrade_fva_bps, 0.);
    }
    for p in [0., 1.] {
        let r = evaluate_gregory_break_clause_extinguishable_cva(
            &GregoryBreakClauseExtinguishableCvaSpec {
                unmitigated_swap_epe_profile: [1.; 3],
                break_clause_date_years_tb: 1.,
                final_maturity_years_t: 5.,
                counterparty_hazard_rate_lambda: 0.02,
                break_execution_probability_p_exec: p,
                break_settlement_slippage_fraction: 0.,
                recovery_rate_r: 0.,
                ois_discount_rate_r: 0.,
            },
        );
        let horizon = if p == 0. { 5. } else { 1. };
        close(
            r.break_clause_mitigated_cva,
            -(-0.02_f64 * horizon).exp_m1(),
        );
    }
}

#[test]
fn bilateral_threshold_mpor_matches_independent_conditioning_in_cash_units() {
    // At each margin date, integrate the mark inside the unsecured band
    // and two conditional normal close-out calls outside it (65 digits).
    for unit in [1., 1e-100, 1e100] {
        let v =
            evaluate_gregory_pykhtin_csa_threshold_mta_cva(&GregoryPykhtinCsaThresholdMtaCvaSpec {
                uncollateralized_exposure_vol_sigma_v: 4. * unit,
                current_mtm_value_v0: 3. * unit,
                csa_threshold_h: 2. * unit,
                minimum_transfer_amount_mta: unit,
                independent_amount_ia: unit,
                margin_period_of_risk_days: 0.04 * 252.,
                counterparty_hazard_rate_lambda: 0.02,
                recovery_rate_r: 0.4,
                ois_discount_rate_r: 0.,
                horizon_years_t: 2.,
            });
        close(v.effective_csa_threshold_buffer, 1.5 * unit);
        close(v.collateralized_epe, 1.082_006_000_813_957_8 * unit);
        close(
            v.mpor_residual_epe_floor,
            0.8 * unit / std::f64::consts::TAU.sqrt(),
        );
    }
}

#[test]
fn time_averaged_margin_exposure_recovers_zero_and_unlimited_thresholds() {
    let report = |threshold, lag| {
        evaluate_pykhtin_zhu_mpor_threshold_exposure_cva(&PykhtinZhuMporCvaSpec {
            portfolio_volatility: 4.,
            collateral_threshold: threshold,
            minimum_transfer_amount: 0.,
            margin_period_of_risk_years: lag,
            counterparty_hazard_rate: 1e-20,
            loss_given_default: 0.6,
            maturity_years: 2.,
        })
    };
    let r = report(1.5, 0.04);
    // Numerical integration over t in [0,2] of the conditional close-out exposure.
    close(r.collateralized_mpor_epe, 0.614_031_314_791_239);
    close(
        r.collateralized_cva_bps,
        r.collateralized_mpor_epe * 1.2e-16,
    );
    close(report(0., 0.).collateralized_mpor_epe, 0.);
    close(
        report(0., 0.04).collateralized_mpor_epe,
        0.8 / std::f64::consts::TAU.sqrt(),
    );
    close(
        report(1e20, 0.04).collateralized_mpor_epe,
        r.uncollateralized_epe,
    );
    close(report(1e-20, 0.).collateralized_mpor_epe, 0.5e-20);
}

#[test]
fn no_spike_without_lookback_or_intermediate_cashflows() {
    let r = evaluate_pykhtin_brownian_bridge_mpor_cashflow_spike_epe(
        &PykhtinMporCashflowSpikeEpeSpec {
            annualized_portfolio_mtm_volatility_sigma: 1.,
            margin_period_of_risk_years_tau_mpor: 0.,
            csa_threshold_plus_mta: 1.,
            independent_amount_held_ia: 1.,
            contractual_cashflow_paid_in_mpor: 20.,
            post_payment_lookback_weight_theta: 0.,
            counterparty_hazard_rate_lambda: 0.02,
            counterparty_recovery_rate_r: 0.4,
            ois_discount_rate_r: 0.,
            maturity_years_t: 2.,
        },
    );
    close(r.mpor_exposure_volatility_sigma_mpor, 0.);
    close(r.epe_spike_amplification_ratio, 1.);
    close(r.total_mpor_collateralized_cva, 0.);
    let r =
        evaluate_de_prisco_rosen_stochastic_exposure_bridge_cva(&DePriscoRosenExposureBridgeSpec {
            coarse_grid_epe: 0.,
            intermediate_cashflow_spike: 0.,
            bridge_exposure_volatility: 0.,
            settlement_grace_period_years: 0.04,
            counterparty_hazard_rate: 0.02,
        });
    close(r.bridge_exposure_increment, 0.);
    close(r.coarse_grid_cva_underestimation_pct, 0.);
    close(r.bridge_adjusted_cva, 0.);
}

#[test]
fn full_collateral_and_no_rehypothecation_eliminate_residual_charges() {
    let r =
        evaluate_kenyon_stamm_double_collateral_funding_xva(&KenyonStammDoubleCollateralXvaSpec {
            uncollateralized_epe: 0.055,
            csa_collateral_coverage_fraction: 1.,
            counterparty_credit_spread_bps: 145.,
            treasury_funding_spread_bps: 65.,
            collateral_ctd_spread_bps: 14.,
        });
    close(r.net_double_collateral_xva_bps, -0.055 * 14.);
    let r = evaluate_brigo_capponi_pallavicini_papatheodorou_collateral_cva(
        &BcppCollateralRehypothecationCvaSpec {
            uncollateralized_epe: 0.06,
            collateralization_fraction: 1.,
            rehypothecation_fraction: 0.,
            overcollateralization_ratio: 0.1,
            counterparty_hazard_rate: 1e-20,
            maturity_years: 2.,
        },
    );
    close(r.total_rehypothecated_cva_bps, 0.);
    close(r.rehypothecation_cva_surcharge_bps, 0.);
    close(r.cva_mitigation_efficiency, 1.);
}

#[test]
fn zero_cost_and_deterministic_limits_for_collateral_proxies() {
    let r = evaluate_fujii_takahashi_multi_currency_collateral_choice(
        &FujiiTakahashiCollateralChoiceSpec {
            expected_collateral_balance: 0.,
            foreign_csa_basis_spread_bps: -5.,
            csa_basis_volatility_bps: 0.,
            mtm_basis_correlation: 0.4,
            horizon_years: 2.,
        },
    );
    close(r.ctd_collateral_option_pv, 0.);
    close(r.expected_ctd_spread_pickup_bps, 0.);
    close(r.foreign_currency_ctd_probability, 0.);
    let r = evaluate_biffis_blake_pitotti_sun_collateralized_longevity_swap_cva(
        &BiffisBlakePitottiSunLongevitySwapCvaSpec {
            uncollateralized_longevity_epe_pct: 0.,
            csa_collateral_threshold_pct: 0.,
            longevity_improvement_volatility: 0.,
            counterparty_hazard_rate: 0.02,
            longevity_credit_wwr_correlation: 0.4,
        },
    );
    close(r.total_collateral_and_cva_cost_bps, 0.);
    let r = evaluate_ghamami_goldberg_bilateral_collateral_cva(&GhamamiGoldbergBilateralCvaSpec {
        counterparty_hazard_rate: 0.,
        investor_hazard_rate: 0.02,
        mpor_exposure_volatility: 0.1,
        counterparty_wrong_way_corr: 0.2,
        counterparty_hazard_volatility: 0.,
        maturity_years: 1.,
    });
    close(r.bilateral_cva_component_bps, 0.);
    close(r.wrong_way_cva_surcharge_bps, 0.);
}
