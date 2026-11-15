use ql_ad::Dual;
use ql_benches::{
    balduzzi_das_foresi_sundaram_central_tendency_campbell_cocco_mortgage_choice_cremers_driessen_maenhout_option_credit_ait_sahalia_karaman_mancini_varswap_term_elliott_golub_jackson_cross_holdings_xva_bessembinder_futures_mean_reversion_jurek_crash_neutral_fx_carry_gerber_shiu_discounted_penalty_lookback_chamberlain_rothschild_approximate_factor_schied_schoneborn_cara_liquidation_podolskij_vetter_modulated_bipower_croce_long_run_productivity_sdf_workloads as suite_90,
    filipovic_larsson_trolle_linear_rational_duffie_krishnamurthy_special_repo_duffie_saita_wang_stochastic_default_carr_madan_neuberger_log_contract_hull_white_burgard_kjaer_fva_windfall_casassus_collin_dufresne_convenience_yield_lustig_roussanov_verdelhan_fx_carry_carr_lee_corridor_varswap_garlappi_uppal_wang_multi_prior_mcneil_frey_evt_garch_patton_sjc_copula_pastor_veronesi_political_uncertainty_workloads as suite_74,
    filipovic_trolle_interbank_risk_korkeamaki_moore_convertible_call_kalemanova_schmid_werner_nig_cdo_egloff_leippold_wu_varswap_term_cherubini_contingent_cds_cva_fama_french_commodity_storage_basis_colacito_riddiough_sarno_business_cycle_fx_howison_steinberg_matched_asymptotic_barrier_hou_xue_zhang_q_factor_foucault_kadan_kandel_lob_resiliency_corsi_reno_persistent_leverage_har_belo_lin_vitorino_brand_capital_sdf_workloads as suite_102,
    froot_survey_expectations_hypothesis_deng_quigley_van_order_mbs_hazard_ericsson_jacobs_oviedo_cds_determinants_bondarenko_price_weighted_variance_acemoglu_ozdaglar_tahbaz_salehi_network_xva_hong_yogo_commodity_open_interest_ready_roussanov_ward_commodity_fx_fusai_abrahams_sgarra_wiener_hopf_barrier_maccheroni_marinacci_ruffino_ambiguity_portfolio_cherny_madan_acceptability_index_zhang_mykland_ait_sahalia_tsrv_kaltenbrunner_lochstoer_production_lrr_workloads as suite_89,
    gefang_koop_potter_libor_ois_decomposition_fuster_lo_willen_intermediary_mortgage_spread_schonbucher_schubert_copula_intensity_jump_forde_jacquier_lee_small_time_heston_smile_bielecki_rutkowski_hedger_funding_collateral_bsde_sockin_xiong_informational_friction_commodity_futures_coffey_hrung_sarkar_capital_constraint_cip_hardy_regime_switching_gmmb_ratchet_pukthuanthong_roll_subrahmanyam_cca_factor_protocol_ohara_high_frequency_quote_to_trade_toxicity_boswijk_laeven_lalu_self_exciting_jump_test_constantinides_ghosh_household_skewness_lrr_sdf_workloads as suite_115,
    hu_pan_wang_treasury_noise_he_milbradt_endogenous_bond_liquidity_cousin_laurent_local_intensity_cdo_gatheral_jaisson_rosenbaum_rough_vol_el_karoui_peng_quenez_bsde_xva_geman_nguyen_soybean_scarcity_bakshi_panayotov_carry_predictability_vecer_tradable_account_asian_clarke_de_silva_thorley_min_variance_brogaard_hendershott_riordan_hft_discovery_christensen_podolskij_vetter_preaveraged_cov_kuehn_simutin_wang_labor_capm_sdf_workloads as suite_100,
    klingler_syrstad_sofr_repo_spike_longstaff_mithal_neis_cds_bond_basis_pan_singleton_sovereign_cds_medvedev_scaillet_short_maturity_smile_duffie_zhu_ccp_netting_gorton_hayashi_rouwenhorst_inventory_basis_della_corte_ramadorai_sarno_fx_vrp_pelsser_laplace_double_barrier_moreira_muir_volatility_managed_budish_cramton_shim_fba_ait_sahalia_mykland_zhang_tsrv_gertler_karadi_credit_policy_workloads as suite_79,
    rudebusch_wu_macro_taylor_yield_curve_duarte_mortgage_convexity_hedging_vol_berndt_douglas_duffie_ferguson_cds_risk_premium_alos_leon_vives_short_time_mallavin_skew_duffie_huang_asymmetric_defaultable_swap_benth_kallsen_meyer_brandis_non_gaussian_ou_electricity_maggiori_neiman_schreger_currency_capital_allocation_di_graziano_rogers_markov_modulated_cliquet_chopra_ziemba_mean_variance_estimation_sensitivity_basak_shapiro_var_risk_management_horizon_christensen_kinnebrock_podolskij_pre_averaging_cov_gourio_time_varying_disaster_business_cycle_sdf_workloads as suite_107,
    schwarz_mind_the_gap_liquidity_credit_spread_chakraborty_yilmaz_adverse_selection_convertible_frey_backhaus_interacting_intensity_cdo_de_marco_hillairet_jacquier_atom_zero_smile_castagna_asymmetric_funding_liquidity_value_baker_financialization_commodity_futures_cenedese_della_corte_wang_dealer_leverage_cip_milevsky_salisbury_gmwb_withdrawal_guarantee_koijen_rodriguez_sbuelz_momentum_mean_reversion_allocation_parlour_queue_depth_limit_order_game_patton_imperfect_proxy_robust_volatility_loss_koijen_lustig_van_nieuwerburgh_bond_stock_cyclical_sdf_workloads as suite_117,
};

fn check_partials<const M: usize>(
    suite: u32,
    x0: [f64; 4],
    scalar: impl Fn([f64; 4]) -> [f64; M],
    dual: impl Fn([Dual<4>; 4]) -> [Dual<4>; M],
) {
    let h = 1e-5;
    for offset in -10..=10 {
        let x: [f64; 4] =
            std::array::from_fn(|i| x0[i] + f64::from(offset) * 0.0007 * (i + 1) as f64);
        let ad = dual(std::array::from_fn(|i| Dual::variable(x[i], i)));
        assert!(ad.iter().all(|out| out.val.is_finite()), "suite {suite}");
        for lane in 0..4 {
            let mut up = x;
            let mut down = x;
            up[lane] += h;
            down[lane] -= h;
            let up = scalar(up);
            let down = scalar(down);
            for output in 0..M {
                let ad_partial = ad[output].d[lane];
                let fd_partial = (up[output] - down[output]) / (2.0 * h);
                assert!(
                    ad_partial.is_finite()
                        && fd_partial.is_finite()
                        && (ad_partial - fd_partial).abs() <= 1e-7,
                    "suite {suite}, x={x:?}, output {output}, lane {lane}: AD={ad_partial}, FD={fd_partial}"
                );
            }
        }
    }
}

#[test]
fn inlined_catalog_workloads_have_finite_ad_fd_partials() {
    for (suite, scalar, dual) in [
        (
            74,
            suite_74::<f64> as fn(_) -> _,
            suite_74::<Dual<4>> as fn(_) -> _,
        ),
        (79, suite_79::<f64>, suite_79::<Dual<4>>),
    ] {
        check_partials(suite, [0.2, -0.1, 0.3, -0.2], scalar, dual);
    }
    for (suite, scalar, dual) in [
        (
            89,
            suite_89::<f64> as fn(_) -> _,
            suite_89::<Dual<4>> as fn(_) -> _,
        ),
        (90, suite_90::<f64>, suite_90::<Dual<4>>),
        (100, suite_100::<f64>, suite_100::<Dual<4>>),
        (102, suite_102::<f64>, suite_102::<Dual<4>>),
        (107, suite_107::<f64>, suite_107::<Dual<4>>),
        (115, suite_115::<f64>, suite_115::<Dual<4>>),
        (117, suite_117::<f64>, suite_117::<Dual<4>>),
    ] {
        check_partials(suite, [0.5, 0.4, 0.3, 0.6], |x| [scalar(x)], |x| [dual(x)]);
    }
}

/// Exercise every numerical workload with a short deterministic configuration.
#[test]
fn all_benchmark_suites_have_numerical_parity() {
    let rows = ql_benches::run_all_benchmark_suites_with_config(0, 1);
    assert!(!rows.is_empty());
    assert_eq!(rows.len(), 164);
    assert_eq!(
        rows.last().unwrap().id,
        "164_xcy_curve_quote_sa_ccr_capital_bnb_v15"
    );
    for row in rows {
        assert!(row.parity_ok, "{} parity flag is false", row.id);
        assert!(row.max_abs_diff.is_finite());
        assert!(
            row.max_abs_diff <= row.parity_tol,
            "{} parity error",
            row.id
        );
    }
}

#[test]
#[ignore = "release timing, both real orders; does not publish"]
fn capital_margin_bnb_v15_primary_timing() {
    for reversed in [false, true] {
        let row = ql_benches::benchmark_capital_margin_bnb_v15_ordered(5, reversed);
        println!(
            "Suite 164 reversed={reversed}: baseline={} ns, optimized={} ns, speedup={}x",
            row.baseline_median_ns, row.sota_median_ns, row.speedup
        );
        assert!(row.parity_ok);
        assert_eq!((row.parity_diff, row.max_abs_diff), (0.0, 0.0));
        assert!(row.speedup >= 1.8, "Suite 164 timing floor missed: {row:?}");
    }
}

#[test]
fn panel_ift_calibration_has_native_quote_and_parameter_parity() {
    let row = ql_benches::harness::with_config_override(0, 1, || {
        ql_benches::benchmark_ccb_panel_ift_calibration(1)
    });
    assert_eq!(row.id, "154_ccb_panel_ift_calibration");
    assert!(row.parity_ok && row.max_abs_diff <= 1e-6);
}

#[test]
fn netting_surface_xva_checks_each_component_against_conditional_amc() {
    let row = ql_benches::harness::with_config_override(0, 1, || {
        ql_benches::benchmark_ccb_netting_set_surface_xva(1)
    });
    assert_eq!(row.id, "155_ccb_netting_set_surface_xva");
    assert!(row.parity_ok && row.max_abs_diff <= row.parity_tol);
}

#[test]
fn netting_greeks_and_allocation_have_componentwise_cached_ledger_parity() {
    let row = ql_benches::harness::with_config_override(0, 1, || {
        ql_benches::benchmark_ccb_netting_set_xva_greeks_and_allocation(1)
    });
    assert_eq!(row.id, "156_ccb_netting_set_xva_greeks_and_allocation");
    assert!(row.parity_ok && row.max_abs_diff <= 1e-7);
}

#[test]
fn dynamic_margin_incremental_suite_is_componentwise_checked() {
    let row = ql_benches::harness::with_config_override(0, 1, || {
        ql_benches::benchmark_ccb_dynamic_im_mva_and_incremental_xva(1)
    });
    assert_eq!(row.id, "157_ccb_dynamic_im_mva_and_incremental_xva");
    assert!(row.parity_ok && row.max_abs_diff <= row.parity_tol);
}

#[test]
fn predeal_routing_greeks_and_hedge_sizing_have_full_vector_parity() {
    let row = ql_benches::harness::with_config_override(0, 1, || {
        ql_benches::benchmark_ccb_batch_predeal_xva_greeks_and_hedge_sizing(1)
    });
    assert_eq!(row.id, "158_ccb_batch_predeal_xva_greeks_and_hedge_sizing");
    assert_eq!(row.category, "8");
    assert!(row.parity_ok && row.max_abs_diff <= 1e-10);
}
#[cfg(debug_assertions)]
fn check_primary_timing(_row: ql_benches::ComparisonRow, _reversed: bool, _target: f64) {
    panic!("run timing acceptance in release mode");
}
#[cfg(not(debug_assertions))]
fn check_primary_timing(row: ql_benches::ComparisonRow, reversed: bool, target: f64) {
    assert!(row.parity_ok);
    assert_eq!((row.max_abs_diff, row.parity_diff), (0.0, 0.0));
    assert!(row.baseline_median_ns.is_finite() && row.baseline_median_ns > 0.0);
    assert!(row.sota_median_ns.is_finite() && row.sota_median_ns > 0.0);
    assert!(row.speedup >= 1.05, "hard timing floor missed: {row:?}");
    assert!(row.speedup >= target, "controlled target missed: {row:?}");
    eprintln!(
        "guard {} reversed={reversed}: baseline {:.6} ms (IQR {:.6}), optimized {:.6} ms (IQR {:.6}), {:.6}x parity_ok={} parity_diff={}",
        row.id,
        row.baseline_median_ns / 1e6,
        row.baseline_iqr_ns / 1e6,
        row.sota_median_ns / 1e6,
        row.sota_iqr_ns / 1e6,
        row.speedup,
        row.parity_ok,
        row.parity_diff,
    );
}

#[test]
#[ignore = "release timing, both real orders, 16 invocations per side; does not publish"]
fn predeal_primary_scale_five_timing() {
    for reversed in [false, true] {
        check_primary_timing(
            ql_benches::benchmark_ccb_batch_predeal_xva_greeks_and_hedge_sizing_ordered(
                5, reversed,
            ),
            reversed,
            1.05,
        );
    }
}

#[test]
fn third_order_im_gamma_and_downgrade_csa_have_full_vector_parity() {
    let row = ql_benches::harness::with_config_override(0, 1, || {
        ql_benches::benchmark_ccb_third_order_im_gamma_and_downgrade_csa_xva(1)
    });
    assert_eq!(row.id, "159_ccb_third_order_im_gamma_and_downgrade_csa_xva");
    assert_eq!(row.category, "8");
    assert!(row.parity_ok && row.max_abs_diff <= 1e-10);
}
#[test]
#[ignore = "release timing only; does not publish"]
fn third_order_downgrade_primary_scale_five_timing() {
    for scale in [1, 5] {
        for reversed in [false, true] {
            let row = ql_benches::benchmark_ccb_third_order_im_gamma_and_downgrade_csa_xva_ordered(
                scale, reversed,
            );
            eprintln!("159 scale {scale}");
            check_primary_timing(row, reversed, 1.05);
        }
    }
}

#[test]
fn multiequity_compression_has_complete_bitwise_parity() {
    let row = ql_benches::harness::with_config_override(0, 1, || {
        ql_benches::benchmark_ccb_multiequity_curvature_and_exact_compression(1)
    });
    assert_eq!(
        row.id,
        "160_ccb_multiequity_curvature_and_exact_compression"
    );
    assert_eq!(row.category, "8");
    assert!(row.parity_ok);
    assert_eq!(
        (row.max_abs_diff, row.parity_diff, row.parity_tol),
        (0.0, 0.0, 0.0)
    );
}
#[test]
#[ignore = "controlled release timing, both real orders; does not publish"]
fn multiequity_compression_primary_scale_five_timing() {
    for reversed in [false, true] {
        let row = ql_benches::benchmark_ccb_multiequity_curvature_and_exact_compression_ordered(
            5, reversed,
        );
        assert_eq!(row.parity_tol, 0.0);
        check_primary_timing(row, reversed, 1.15);
    }
}

#[test]
fn crossfactor_compression_hedge_complete_bitwise_parity() {
    let r = ql_benches::harness::with_config_override(0, 1, || {
        ql_benches::benchmark_ccb_crossfactor_curvature_and_exact_compression_hedge_coopt(1)
    });
    assert!(r.parity_ok);
    assert_eq!(r.parity_diff, 0.0);
}
#[test]
#[ignore = "release scale-five timing in both actual orders; does not publish"]
fn crossfactor_compression_hedge_primary_scale_five_timing() {
    for reversed in [false, true] {
        check_primary_timing(
            ql_benches::benchmark_ccb_crossfactor_curvature_and_exact_compression_hedge_coopt_ordered(
                5, reversed,
            ),
            reversed,
            1.50,
        );
    }
}

#[test]
fn quote_novation_bnb_production_bitwise_parity() {
    let row = ql_benches::harness::with_config_override(0, 1, || {
        ql_benches::benchmark_ccb_quote_pullback_curvature_and_certified_bnb_compression_novation_hedge(1)
    });
    assert!(row.parity_ok);
    assert_eq!(row.parity_diff, 0.0);
}
#[test]
#[ignore = "release two warmups/seven paired samples, both orders; never publishes"]
fn quote_novation_bnb_primary_timing() {
    for reversed in [false, true] {
        let row = ql_benches::benchmark_ccb_quote_pullback_curvature_and_certified_bnb_compression_novation_hedge_ordered(5, reversed);
        check_primary_timing(row, reversed, 1.5);
    }
}

#[test]
#[ignore = "release Suite 163 timing in both execution orders; does not publish"]
fn multipillar_curve_quote_upfront_bnb_primary_timing() {
    for reversed in [false, true] {
        let row =
            ql_benches::benchmark_ccb_multipillar_curve_quote_ift_and_upfront_hedge_bnb_ordered(
                5, reversed,
            );
        check_primary_timing(row, reversed, 1.8);
    }
}
