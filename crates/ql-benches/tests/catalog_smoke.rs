use ql_ad::Dual;
use ql_benches::{
    balduzzi_das_foresi_sundaram_central_tendency_campbell_cocco_mortgage_choice_cremers_driessen_maenhout_option_credit_ait_sahalia_karaman_mancini_varswap_term_elliott_golub_jackson_cross_holdings_xva_bessembinder_futures_mean_reversion_jurek_crash_neutral_fx_carry_gerber_shiu_discounted_penalty_lookback_chamberlain_rothschild_approximate_factor_schied_schoneborn_cara_liquidation_podolskij_vetter_modulated_bipower_croce_long_run_productivity_sdf_workloads as suite_90,
    bauer_rudebusch_qe_signaling_boyarchenko_fuster_lucca_mbs_oas_azizpour_giesecke_schwenkler_default_clustering_bollerslev_todorov_jump_fear_ghamami_glasserman_clearing_mva_szymanowska_de_roon_nijman_commodity_premia_menkhoff_sarno_schmeling_schrimpf_fx_vol_milevsky_posner_reciprocal_gamma_asian_kozak_nagel_santosh_sdf_shrinkage_acharya_pedersen_philippon_richardson_ses_bnhls_realized_kernel_brunnermeier_pedersen_margin_spiral_workloads as suite_80,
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
    let row = ql_benches::harness::with_config_override(0, 1, || {
        ql_benches::benchmark_suite_registry()[suite as usize - 1](1)
    });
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
                let error = (ad_partial - fd_partial).abs();
                assert!(
                    ad_partial.is_finite() && fd_partial.is_finite() && error <= 1e-7,
                    "suite {suite}, x={x:?}, output {output}, lane {lane}: AD={ad_partial}, FD={fd_partial}"
                );
                // At the benchmark input, opposite errors can cancel in the checksum.
                if offset == 0 {
                    assert!(
                        row.max_abs_diff >= error,
                        "suite {suite}, output {output}, lane {lane}: {error} exceeds reported {}",
                        row.max_abs_diff
                    );
                }
            }
        }
    }
}

#[test]
fn weighted_workloads_report_individual_derivative_errors_even_when_the_sum_is_closer() {
    // The last contribution to suite 126 is the uncertainty premium.
    fn premium<T: ql_ad::Real>(persistence_shift: T) -> T {
        ql_models::evaluate_bekaert_engstrom_xing_uncertainty_risk_aversion_sdf(
            &ql_models::BekaertEngstromXingUncertaintyConfig {
                macro_uncertainty_variance: T::from_f64(0.5 * 0.00003 + 0.0004),
                local_risk_aversion_q: T::from_f64(0.4 * 0.2 + 3.8),
                uncertainty_persistence: persistence_shift * 0.005 + 0.92,
                risk_aversion_persistence: T::from_f64(0.6 * 0.005 + 0.88),
                dividend_leverage_phi: T::from_f64(3.2),
            },
        )
        .uncertainty_equity_premium_bps
            * 0.04
    }

    let h = 1e-5;
    let fd = (premium(0.3 + h) - premium(0.3 - h)) / (2. * h);
    let ad = premium(Dual::<1>::variable(0.3, 0)).d[0];
    let row = ql_benches::harness::with_config_override(0, 1, || {
        ql_benches::benchmark_suite_registry()[125](1)
    });
    assert!(row.id.starts_with("126_"));
    assert!(row.max_abs_diff >= (ad - fd).abs());
}

#[test]
fn autocall_parity_includes_the_individual_rate_derivative() {
    use ql_scripting::{BytecodeProgram, ScriptMcEngine, ScriptedProduct};
    let program = BytecodeProgram::compile(&ScriptedProduct::autocallable(
        vec![0.25, 0.5, 0.75, 1.0],
        105.,
        95.,
        0.04,
        100.,
        85.,
        2.,
    ));
    let engine = ScriptMcEngine {
        n_paths: 256,
        seed: 19,
    };
    let h = 1e-4;
    let price = |rate| engine.price_gbm(&program, 100., 0.2, rate, 0.);
    let fd = (price(0.03 + h) - price(0.03 - h)) / (2. * h);
    let ad = engine.price_gbm(
        &program,
        Dual::from_value(100.),
        Dual::from_value(0.2),
        Dual::<1>::variable(0.03, 0),
        Dual::from_value(0.),
    );
    let error = (ad.d[0] - fd).abs();
    let row = ql_benches::harness::with_config_override(0, 1, || {
        ql_benches::benchmark_suite_registry()[6](1)
    });
    assert!(
        row.parity_ok && row.max_abs_diff >= error,
        "{error} vs {row:?}"
    );
}

fn check_component_error(suite: usize, error: f64) {
    let row = ql_benches::harness::with_config_override(0, 1, || {
        ql_benches::benchmark_suite_registry()[suite - 1](1)
    });
    assert!(
        row.parity_ok && row.max_abs_diff >= error,
        "{error} vs {row:?}"
    );
}

#[test]
fn margin_parity_covers_the_profile_before_integration() {
    use ql_curves::FlatForwardCurve;
    use ql_models::HullWhite1F;
    use ql_xva::{NettingSetSwap, compute_bruteforce_dim_and_mva, compute_chebyshev_dim_and_mva};

    let model = HullWhite1F {
        a: 0.05,
        sigma: 0.01,
    };
    let curve = FlatForwardCurve::new(ql_time::Date::from_ymd(2024, 1, 1).unwrap(), 0.02);
    let swaps: Vec<_> = (0..5)
        .map(|i| NettingSetSwap {
            notional: 1e6,
            fixed_rate: 0.02 + i as f64 * 0.0001,
            payment_times: (1..=10).map(f64::from).collect(),
            accruals: vec![1.; 10],
            is_payer: i % 2 == 0,
        })
        .collect();
    let times: Vec<_> = (1..=12).map(|i| i as f64 * 5. / 12.).collect();
    let direct = compute_bruteforce_dim_and_mva(&model, &curve, &swaps, &times, 128, 6, 0.01, 13);
    let proxy = compute_chebyshev_dim_and_mva(&model, &curve, &swaps, &times, 128, 6, 0.01, 13);
    check_component_error(12, (direct.pfe_im_95[7] - proxy.pfe_im_95[7]).abs());
}

#[test]
fn caplet_parity_covers_an_individual_strike_delta() {
    use ql_rates::{RfrCapletSpec, RfrRateType, willems_backward_sabr_caplet_price};
    fn price<T: ql_ad::Real>(forward: T) -> T {
        let c = T::from_f64;
        willems_backward_sabr_caplet_price(
            &RfrCapletSpec {
                notional: T::one(),
                forward_rate: forward,
                strike: c(0.02 + 0.06 * 8. / 31.),
                tau_0: c(0.5),
                tau_1: T::one(),
                accrual_fraction: c(0.5),
                discount_tau_1: c(0.98),
                is_caplet: true,
                rate_type: RfrRateType::BackwardLooking,
            },
            c(0.08),
            c(0.5),
            c(-0.35),
            c(0.45),
            T::one(),
        )
    }
    let h = 1e-5;
    let fd = (price(0.045 + h) - price(0.045 - h)) / (2. * h);
    let ad = price(Dual::<1>::variable(0.045, 0)).d[0];
    check_component_error(17, (fd - ad).abs());
}

#[test]
fn allocation_parity_covers_a_single_sabr_quote_before_the_weighted_sum() {
    use ql_vol::{AdSabrSmile, CalibratedSabrSmile, SmileStrikeQuote};
    let true_smile = AdSabrSmile::new(0.03, 2., 0.012, 0.5, -0.25, 0.45);
    let quotes: Vec<_> = (0..7)
        .map(|i| {
            let k = 0.022 + i as f64 * 0.0025;
            SmileStrikeQuote {
                strike: k,
                market_vol: true_smile.vol(k),
                weight: 0.5 + i as f64 * 0.25,
            }
        })
        .collect();
    let base = CalibratedSabrSmile::calibrate(0.03, 2., 0.5, (0.011, -0.2, 0.4), &quotes).unwrap();
    let seed = (base.smile.alpha, base.smile.rho, base.smile.nu);
    let k = quotes[3].strike;
    let bumped = |shift| {
        let mut strip = quotes.clone();
        strip[6].market_vol += shift;
        CalibratedSabrSmile::calibrate(0.03, 2., 0.5, seed, &strip)
            .unwrap()
            .smile
            .vol(k)
    };
    let h = 1e-5;
    let fd = (bumped(h) - bumped(-h)) / (2. * h);
    check_component_error(22, (fd - base.vol_and_quote_vega(k).1[6]).abs());
}

#[test]
fn parisian_window_partial_is_distinct_from_volatility() {
    use ql_exotics::{
        BarrierType, ExcursionClockKind, ParisianBarrierOptionSpec, price_parisian_option_mc_ad,
    };
    fn price<T: ql_ad::Real>(window_duration: T) -> T {
        let c = T::from_f64;
        price_parisian_option_mc_ad(
            &ParisianBarrierOptionSpec {
                option_type: ql_instruments::OptionType::Call,
                barrier_type: BarrierType::DownOut,
                clock_kind: ExcursionClockKind::ParisianConsecutive,
                spot: c(100.),
                strike: c(100.),
                barrier: c(90.),
                rebate: T::zero(),
                window_duration,
                rate: c(0.02),
                div_yield: T::zero(),
                vol: c(0.20),
                expiry: T::one(),
            },
            64,
            16,
            0.01,
            23,
        )
    }
    let h = 1e-5;
    let fd = (price(0.20 + h) - price(0.20 - h)) / (2. * h);
    let ad = price(Dual::<1>::variable(0.20, 0)).d[0];
    check_component_error(25, (fd - ad).abs());
}

#[test]
fn jy_partial_is_checked_separately_from_mortgages_and_bergomi() {
    use ql_inflation::{
        JarrowYildirimParams, YoYInflationCapFloor, YoYInflationCapFloorType, ZeroInflationCurve,
        price_yoy_capfloor_jarrow_yildirim,
    };
    fn price<T: ql_ad::Real>(sigma_nom: T) -> T {
        let c = T::from_f64;
        let d = ql_time::Date::from_ymd(2024, 1, 1).unwrap();
        price_yoy_capfloor_jarrow_yildirim(
            &YoYInflationCapFloor {
                notional: T::one(),
                maturity_years: 10,
                cap_rate: Some(c(0.025)),
                floor_rate: None,
                gearing: T::one(),
                spread: T::zero(),
                cap_floor_type: YoYInflationCapFloorType::Cap,
            },
            &ql_curves::FlatForwardCurve::new(d, c(0.025)),
            &ZeroInflationCurve::new(d, 100., vec![1., 2., 5., 10.], vec![c(0.02); 4], None),
            &JarrowYildirimParams {
                a_nom: c(0.1),
                sigma_nom,
                a_real: c(0.08),
                sigma_real: c(0.015),
                sigma_cpi: c(0.012),
                rho_nom_real: c(0.2),
                rho_nom_cpi: c(0.1),
                rho_real_cpi: c(-0.2),
            },
        )
        .0
    }
    let h = 1e-5;
    let fd = (price(0.01 + h) - price(0.01 - h)) / (2. * h);
    let ad = price(Dual::<1>::variable(0.01, 0)).d[0];
    check_component_error(27, (fd - ad).abs());
}

#[test]
fn contour_strip_parity_includes_the_separate_cos_derivative() {
    use ql_ad::Real;
    use ql_models::{BatesParams, CertifiedCosConfig, HestonParams, try_certified_cos_price_strip};

    // The compact strip uses a single direction for all six market shifts.
    fn cos<T: Real>(x: T) -> T {
        let c = T::from_f64;
        let model = BatesParams {
            heston: HestonParams {
                v0: c(0.045) + x * 0.01,
                kappa: c(1.8) + x * 0.2,
                theta: c(0.04) + x * 0.01,
                sigma_v: c(0.55) + x * 0.04,
                rho: c(-0.7),
            },
            lambda: c(0.6) + x * 0.05,
            mu_j: c(-0.05),
            sigma_j: c(0.09),
        };
        let config = CertifiedCosConfig {
            eps_trunc: 1e-9,
            eps_series: 1e-9,
            ..Default::default()
        };
        try_certified_cos_price_strip(
            &model,
            c(100.) + x,
            &[c(102.)],
            c(0.03),
            c(0.01),
            c(0.25),
            true,
            &config,
        )
        .unwrap()
        .0[0]
    }

    let h = 1e-4;
    let fd = (cos(0.25 + h) - cos(0.25 - h)) / (2. * h);
    let ad = cos(Dual::<1>::variable(0.25, 0)).d[0];
    let error = (ad - fd).abs();
    for reversed in [false, true] {
        let row = ql_benches::harness::with_config_override(0, 1, || {
            ql_benches::benchmark_optimal_contour_certified_cos_ordered(1, reversed)
        });
        assert!(
            row.parity_ok && row.max_abs_diff >= error,
            "{error} vs {row:?}"
        );
    }
}

#[test]
fn suite_80_rates_use_the_volatility_magnitude_only() {
    // The second shock enters both rates reports only through its absolute value.
    let rates = |shock| {
        let mut x = [0.2, 0., 0.3, -0.2].map(Dual::<1>::from_value);
        x[1] = Dual::variable(shock, 0);
        let [qe, mbs, ..] = suite_80(x);
        [qe, mbs]
    };
    for (up, down) in rates(0.1).into_iter().zip(rates(-0.1)) {
        assert_eq!(up.val, down.val);
        assert_eq!(up.d[0], -down.d[0]);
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
        (80, suite_80::<f64>, suite_80::<Dual<4>>),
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

#[test]
fn catalog_has_unique_ordered_registration() {
    let registry = ql_benches::benchmark_suite_registry();
    assert_eq!(registry.len(), 210);
    let unique: std::collections::BTreeSet<_> = registry.iter().map(|f| *f as usize).collect();
    assert_eq!(unique.len(), registry.len());
}

fn check_catalog_smoke(index: usize, scale: usize) {
    let row = ql_benches::harness::with_config_override(0, 1, || {
        ql_benches::benchmark_suite_registry()[index](scale)
    });
    assert_eq!(
        row.id.split('_').next().unwrap().parse::<usize>().unwrap(),
        index + 1,
        "catalog order"
    );
    assert!(row.parity_ok, "{} parity flag", row.id);
    assert!(
        row.max_abs_diff.is_finite() && row.max_abs_diff <= row.parity_tol,
        "{} parity error",
        row.id
    );
}

macro_rules! catalog_smokes {
    (@one $name:ident, $index:expr $(, $reason:literal)?) => {
        #[test]
        $(#[cfg_attr(debug_assertions, ignore = $reason)])?
        fn $name() {
            check_catalog_smoke($index, 1);
        }
    };
    ($($name:ident => $index:expr $(=> $reason:literal)?),* $(,)?) => {
        $(catalog_smokes!(@one $name, $index $(, $reason)?);)*
    };
}

catalog_smokes! {
    catalog_suite_001 => 0, catalog_suite_002 => 1, catalog_suite_003 => 2, catalog_suite_004 => 3, catalog_suite_005 => 4,
    catalog_suite_006 => 5, catalog_suite_007 => 6, catalog_suite_008 => 7, catalog_suite_009 => 8, catalog_suite_010 => 9,
    catalog_suite_011 => 10, catalog_suite_012 => 11, catalog_suite_013 => 12 => "full barrier bump grid; run with --release",
    catalog_suite_014 => 13, catalog_suite_015 => 14, catalog_suite_016 => 15, catalog_suite_017 => 16, catalog_suite_018 => 17,
    catalog_suite_019 => 18, catalog_suite_020 => 19, catalog_suite_021 => 20, catalog_suite_022 => 21, catalog_suite_023 => 22,
    catalog_suite_024 => 23, catalog_suite_025 => 24, catalog_suite_026 => 25, catalog_suite_027 => 26, catalog_suite_028 => 27,
    catalog_suite_029 => 28, catalog_suite_030 => 29, catalog_suite_031 => 30, catalog_suite_032 => 31, catalog_suite_033 => 32,
    catalog_suite_034 => 33, catalog_suite_035 => 34, catalog_suite_036 => 35, catalog_suite_037 => 36, catalog_suite_038 => 37,
    catalog_suite_039 => 38, catalog_suite_040 => 39, catalog_suite_041 => 40, catalog_suite_042 => 41, catalog_suite_043 => 42,
    catalog_suite_044 => 43, catalog_suite_045 => 44, catalog_suite_046 => 45, catalog_suite_047 => 46, catalog_suite_048 => 47,
    catalog_suite_049 => 48, catalog_suite_050 => 49, catalog_suite_051 => 50, catalog_suite_052 => 51, catalog_suite_053 => 52,
    catalog_suite_054 => 53, catalog_suite_055 => 54, catalog_suite_056 => 55, catalog_suite_057 => 56, catalog_suite_058 => 57,
    catalog_suite_059 => 58, catalog_suite_060 => 59, catalog_suite_061 => 60, catalog_suite_062 => 61, catalog_suite_063 => 62,
    catalog_suite_064 => 63, catalog_suite_065 => 64, catalog_suite_066 => 65, catalog_suite_067 => 66, catalog_suite_068 => 67,
    catalog_suite_069 => 68, catalog_suite_070 => 69, catalog_suite_071 => 70, catalog_suite_072 => 71, catalog_suite_073 => 72,
    catalog_suite_074 => 73, catalog_suite_075 => 74, catalog_suite_076 => 75, catalog_suite_077 => 76, catalog_suite_078 => 77,
    catalog_suite_079 => 78, catalog_suite_080 => 79, catalog_suite_081 => 80, catalog_suite_082 => 81, catalog_suite_083 => 82,
    catalog_suite_084 => 83, catalog_suite_085 => 84, catalog_suite_086 => 85, catalog_suite_087 => 86, catalog_suite_088 => 87,
    catalog_suite_089 => 88, catalog_suite_090 => 89, catalog_suite_091 => 90, catalog_suite_092 => 91, catalog_suite_093 => 92,
    catalog_suite_094 => 93, catalog_suite_095 => 94, catalog_suite_096 => 95, catalog_suite_097 => 96, catalog_suite_098 => 97,
    catalog_suite_099 => 98, catalog_suite_100 => 99, catalog_suite_101 => 100, catalog_suite_102 => 101, catalog_suite_103 => 102,
    catalog_suite_104 => 103, catalog_suite_105 => 104, catalog_suite_106 => 105, catalog_suite_107 => 106, catalog_suite_108 => 107,
    catalog_suite_109 => 108, catalog_suite_110 => 109, catalog_suite_111 => 110, catalog_suite_112 => 111, catalog_suite_113 => 112,
    catalog_suite_114 => 113, catalog_suite_115 => 114, catalog_suite_116 => 115, catalog_suite_117 => 116, catalog_suite_118 => 117,
    catalog_suite_119 => 118, catalog_suite_120 => 119, catalog_suite_121 => 120, catalog_suite_122 => 121, catalog_suite_123 => 122,
    catalog_suite_124 => 123, catalog_suite_125 => 124, catalog_suite_126 => 125, catalog_suite_127 => 126, catalog_suite_128 => 127,
    catalog_suite_129 => 128, catalog_suite_130 => 129, catalog_suite_131 => 130, catalog_suite_132 => 131, catalog_suite_133 => 132,
    catalog_suite_134 => 133, catalog_suite_135 => 134, catalog_suite_136 => 135, catalog_suite_137 => 136, catalog_suite_138 => 137,
    catalog_suite_139 => 138, catalog_suite_140 => 139, catalog_suite_141 => 140, catalog_suite_142 => 141, catalog_suite_143 => 142,
    catalog_suite_144 => 143, catalog_suite_145 => 144, catalog_suite_146 => 145, catalog_suite_147 => 146, catalog_suite_148 => 147,
    catalog_suite_149 => 148, catalog_suite_150 => 149, catalog_suite_151 => 150,
    catalog_suite_152 => 151 => "full legacy CCB workload; run with --release",
    catalog_suite_153 => 152 => "full legacy CCB workload; run with --release",
    catalog_suite_154 => 153 => "full legacy CCB workload; run with --release",
    catalog_suite_155 => 154 => "full legacy CCB workload; run with --release",
    catalog_suite_156 => 155 => "full legacy CCB workload; run with --release",
    catalog_suite_157 => 156 => "full legacy CCB workload; run with --release",
    catalog_suite_158 => 157 => "full legacy CCB workload; run with --release",
    catalog_suite_159 => 158 => "full legacy CCB workload; run with --release",
    catalog_suite_160 => 159 => "full legacy CCB workload; run with --release",
    catalog_suite_161 => 160 => "full legacy CCB workload; run with --release",
    catalog_suite_162 => 161 => "full legacy CCB workload; run with --release",
    catalog_suite_163 => 162 => "full legacy CCB workload; run with --release",
    catalog_suite_164 => 163, catalog_suite_165 => 164, catalog_suite_166 => 165, catalog_suite_167 => 166, catalog_suite_168 => 167,
    catalog_suite_169 => 168, catalog_suite_170 => 169, catalog_suite_171 => 170, catalog_suite_172 => 171, catalog_suite_173 => 172,
    catalog_suite_174 => 173, catalog_suite_175 => 174, catalog_suite_176 => 175, catalog_suite_177 => 176, catalog_suite_178 => 177,
    catalog_suite_179 => 178, catalog_suite_180 => 179, catalog_suite_181 => 180, catalog_suite_182 => 181, catalog_suite_183 => 182,
    catalog_suite_184 => 183, catalog_suite_185 => 184, catalog_suite_186 => 185, catalog_suite_187 => 186, catalog_suite_188 => 187,
    catalog_suite_189 => 188, catalog_suite_190 => 189, catalog_suite_191 => 190, catalog_suite_192 => 191, catalog_suite_193 => 192,
    catalog_suite_194 => 193, catalog_suite_195 => 194, catalog_suite_196 => 195, catalog_suite_197 => 196, catalog_suite_198 => 197,
    catalog_suite_199 => 198, catalog_suite_200 => 199, catalog_suite_201 => 200, catalog_suite_202 => 201, catalog_suite_203 => 202,
    catalog_suite_204 => 203, catalog_suite_205 => 204, catalog_suite_206 => 205, catalog_suite_207 => 206, catalog_suite_208 => 207,
    catalog_suite_209 => 208, catalog_suite_210 => 209,
}

#[test]
fn wide_suite_182_signature_stopping_greeks_match() {
    check_catalog_smoke(181, 5);
}

fn run_legacy_ccb_parity(
    bench: fn(usize) -> ql_benches::ComparisonRow,
    expected_id: Option<&str>,
    expected_category: Option<&str>,
    max_diff: Option<f64>,
    exact_zero_tol: bool,
) {
    let row = ql_benches::harness::with_config_override(0, 1, || bench(1));
    if let Some(id) = expected_id {
        assert_eq!(row.id, id);
    }
    if let Some(cat) = expected_category {
        assert_eq!(row.category, cat);
    }
    assert!(row.parity_ok);
    if exact_zero_tol {
        assert_eq!(
            (row.max_abs_diff, row.parity_diff, row.parity_tol),
            (0.0, 0.0, 0.0)
        );
    } else if let Some(limit) = max_diff {
        assert!(row.max_abs_diff <= limit);
        if limit == 0.0 {
            assert_eq!(row.parity_diff, 0.0);
        }
    } else {
        assert!(row.max_abs_diff <= row.parity_tol);
    }
}

macro_rules! legacy_ccb_parity_tests {
    ($($name:ident => ($bench:path, $id:expr, $cat:expr, $max:expr, $zero_tol:expr)),* $(,)?) => {
        $(
            #[test]
            #[cfg_attr(debug_assertions, ignore = "full legacy CCB workload; run with --release")]
            fn $name() {
                run_legacy_ccb_parity($bench, $id, $cat, $max, $zero_tol);
            }
        )*
    };
}

legacy_ccb_parity_tests! {
    panel_ift_calibration_has_native_quote_and_parameter_parity => (ql_benches::benchmark_ccb_panel_ift_calibration, Some("154_ccb_panel_ift_calibration"), None, Some(1e-6), false),
    netting_surface_xva_checks_each_component_against_conditional_amc => (ql_benches::benchmark_ccb_netting_set_surface_xva, Some("155_ccb_netting_set_surface_xva"), None, None, false),
    netting_greeks_and_allocation_have_componentwise_cached_ledger_parity => (ql_benches::benchmark_ccb_netting_set_xva_greeks_and_allocation, Some("156_ccb_netting_set_xva_greeks_and_allocation"), None, Some(1e-7), false),
    dynamic_margin_incremental_suite_is_componentwise_checked => (ql_benches::benchmark_ccb_dynamic_im_mva_and_incremental_xva, Some("157_ccb_dynamic_im_mva_and_incremental_xva"), None, None, false),
    predeal_routing_greeks_and_hedge_sizing_have_full_vector_parity => (ql_benches::benchmark_ccb_batch_predeal_xva_greeks_and_hedge_sizing, Some("158_ccb_batch_predeal_xva_greeks_and_hedge_sizing"), Some("8"), Some(1e-10), false),
    third_order_im_gamma_and_downgrade_csa_have_full_vector_parity => (ql_benches::benchmark_ccb_third_order_im_gamma_and_downgrade_csa_xva, Some("159_ccb_third_order_im_gamma_and_downgrade_csa_xva"), Some("8"), Some(1e-10), false),
    multiequity_compression_has_complete_bitwise_parity => (ql_benches::benchmark_ccb_multiequity_curvature_and_exact_compression, Some("160_ccb_multiequity_curvature_and_exact_compression"), Some("8"), Some(0.0), true),
    crossfactor_compression_hedge_complete_bitwise_parity => (ql_benches::benchmark_ccb_crossfactor_curvature_and_exact_compression_hedge_coopt, None, None, Some(0.0), false),
    quote_novation_bnb_production_bitwise_parity => (ql_benches::benchmark_ccb_quote_pullback_curvature_and_certified_bnb_compression_novation_hedge, None, None, Some(0.0), false),
}

#[cfg(debug_assertions)]
fn check_timing(_row: ql_benches::ComparisonRow, _reversed: bool, _target: f64, _exact_zero: bool) {
    panic!("run timing acceptance in release mode");
}

#[cfg(not(debug_assertions))]
fn check_timing(row: ql_benches::ComparisonRow, reversed: bool, target: f64, exact_zero: bool) {
    assert!(row.parity_ok, "parity_ok failed: {row:?}");
    if exact_zero {
        assert_eq!((row.max_abs_diff, row.parity_diff), (0.0, 0.0));
    } else {
        assert!(
            row.max_abs_diff.is_finite() && row.max_abs_diff <= row.parity_tol,
            "numerical parity exceeded tolerance: {row:?}"
        );
    }
    assert!(row.baseline_median_ns.is_finite() && row.baseline_median_ns > 0.0);
    assert!(row.sota_median_ns.is_finite() && row.sota_median_ns > 0.0);
    assert!(row.speedup >= 1.05, "hard timing floor missed: {row:?}");
    assert!(row.speedup >= target, "controlled target missed: {row:?}");
    eprintln!(
        "guard {} reversed={reversed}: baseline {:.6} ms (IQR {:.6}), optimized {:.6} ms (IQR {:.6}), {:.6}x parity_ok={} max_abs_diff={:.3e} tol={:.3e}",
        row.id,
        row.baseline_median_ns / 1e6,
        row.baseline_iqr_ns / 1e6,
        row.sota_median_ns / 1e6,
        row.sota_iqr_ns / 1e6,
        row.speedup,
        row.parity_ok,
        row.max_abs_diff,
        row.parity_tol,
    );
}

fn run_primary_timing(
    bench: fn(usize, bool) -> ql_benches::ComparisonRow,
    scales: &[usize],
    target: f64,
    expected_id: Option<&str>,
    expected_category: Option<&str>,
    check_zero_tol: bool,
) {
    for &scale in scales {
        for reversed in [false, true] {
            let row = bench(scale, reversed);
            if let Some(id) = expected_id {
                assert_eq!(row.id, id);
            }
            if let Some(cat) = expected_category {
                assert_eq!(row.category, cat);
            }
            if check_zero_tol {
                assert_eq!(row.parity_tol, 0.0);
            }
            check_timing(row, reversed, target, true);
        }
    }
}

macro_rules! primary_timing_tests {
    ($($name:ident => ($reason:literal, $bench:path, $scales:expr, $target:expr, $id:expr, $cat:expr, $zero_tol:expr)),* $(,)?) => {
        $(
            #[test]
            #[ignore = $reason]
            fn $name() {
                run_primary_timing($bench, $scales, $target, $id, $cat, $zero_tol);
            }
        )*
    };
}

primary_timing_tests! {
    capital_margin_bnb_v15_primary_timing => ("release timing, both real orders; does not publish", ql_benches::benchmark_capital_margin_bnb_v15_ordered, &[5], 1.8, None, None, false),
    predeal_primary_scale_five_timing => ("release timing, both real orders, 16 invocations per side; does not publish", ql_benches::benchmark_ccb_batch_predeal_xva_greeks_and_hedge_sizing_ordered, &[5], 1.05, None, None, false),
    third_order_downgrade_primary_scale_five_timing => ("release timing only; does not publish", ql_benches::benchmark_ccb_third_order_im_gamma_and_downgrade_csa_xva_ordered, &[1, 5], 1.05, None, None, false),
    multiequity_compression_primary_scale_five_timing => ("controlled release timing, both real orders; does not publish", ql_benches::benchmark_ccb_multiequity_curvature_and_exact_compression_ordered, &[5], 1.15, None, None, true),
    crossfactor_compression_hedge_primary_scale_five_timing => ("release scale-five timing in both actual orders; does not publish", ql_benches::benchmark_ccb_crossfactor_curvature_and_exact_compression_hedge_coopt_ordered, &[5], 1.50, None, None, false),
    quote_novation_bnb_primary_timing => ("release two warmups/seven paired samples, both orders; never publishes", ql_benches::benchmark_ccb_quote_pullback_curvature_and_certified_bnb_compression_novation_hedge_ordered, &[5], 1.5, None, None, false),
    multipillar_curve_quote_upfront_bnb_primary_timing => ("release Suite 163 timing in both execution orders; does not publish", ql_benches::benchmark_ccb_multipillar_curve_quote_ift_and_upfront_hedge_bnb_ordered, &[5], 1.8, None, None, false),
    sa_cva_collateral_bnb_v16_primary_timing => ("release timing on unloaded CPU 2, both real orders; does not publish", ql_benches::benchmark_sa_cva_collateral_bnb_v16_ordered, &[5], 1.8, Some("165_sa_cva_collateral_hedge_bnb_v16"), None, false),
    qccp_clearing_frtb_bnb_v17_primary_timing => ("release timing on unloaded CPU 2, both real orders; does not publish", ql_benches::benchmark_qccp_clearing_frtb_bnb_v17_ordered, &[5], 1.8, Some("166_frtb_sbm_qccp_clearing_bnb_v17"), Some("8"), false),
    frtb_drc_clearing_bnb_primary_timing => ("release timing on unloaded CPU 2, both real orders; does not publish", ql_benches::benchmark_frtb_drc_clearing_bnb_ordered, &[5], 1.8, Some("167_frtb_sa_drc_qccp_clearing_bnb"), Some("8"), false),
    frtb_sec_ctp_ima_dag_bnb_primary_timing => ("release timing on unloaded CPU 2 for Suite 183, both real orders; does not publish", ql_benches::benchmark_frtb_sec_ctp_ima_dag_bnb_ordered, &[5], 1.8, Some("183_frtb_sec_ctp_ima_dag_bnb"), Some("8"), false),
}

#[test]
#[ignore = "release timing on unloaded CPU 2 across Suites 168-182, both real orders; does not publish"]
fn suites_168_to_182_primary_timing() {
    let ordered_suites: [fn(usize, bool) -> ql_benches::ComparisonRow; 15] = [
        ql_benches::benchmark_composite_spline_xccy_ift_gamma_ordered,
        ql_benches::benchmark_forest_magic_strike_zabr_pde_ordered,
        ql_benches::benchmark_optimal_contour_certified_cos_ordered,
        ql_benches::benchmark_pdv_four_factor_spx_vix_ift_ordered,
        ql_benches::benchmark_cheyette_rhw_affine_rfr_ordered,
        ql_benches::benchmark_ctmc_parisian_schur_ordered,
        ql_benches::benchmark_levy_bproj_aproj_exotics_ordered,
        ql_benches::benchmark_bespoke_copula_concave_etl_ordered,
        ql_benches::benchmark_il_cococat_dsr_fft_ordered,
        ql_benches::benchmark_ccb_regime_delisting_lending_pide_ordered,
        ql_benches::benchmark_qis_spectral_shrinkage_loewner_ad_ordered,
        ql_benches::benchmark_schur_nco_bridge_kkt_ift_ordered,
        ql_benches::benchmark_volterra_propagator_spectral_glft_ordered,
        ql_benches::benchmark_discontinuous_lrm_gamma_dml_ordered,
        ql_benches::benchmark_signature_primal_dual_stopping_ordered,
    ];
    for suite_fn in ordered_suites {
        for reversed in [false, true] {
            let row = suite_fn(5, reversed);
            check_timing(row, reversed, 1.5, false);
        }
    }
}
