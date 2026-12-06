use super::macros_and_helpers::def_dual4_benchmark;
use ql_ad::Real;

pub fn smith_wilson_ufr_kalotay_williams_fabozzi_callable_schonbucher_clayton_cdo_buehler_variance_curve_pykhtin_rosen_marginal_cva_hilliard_reis_jump_futures_gabaix_maggiori_fx_carry_cheuk_vorst_shout_option_grossman_zhou_drawdown_kelly_gls_tasche_cornish_fisher_raroc_andrews_ploberger_wald_break_jermann_quadrini_financial_shock_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let dx0 = x[0] * T::from_f64(0.01);
    let dx1 = x[1] * T::from_f64(0.01);
    let dx2 = x[2] * T::from_f64(0.01);
    let dx3 = x[3] * T::from_f64(0.01);

    let sw_ufr = ql_curves::evaluate_smith_wilson_eiopa_ultimate_forward_rate_extrapolation(
        &ql_curves::SmithWilsonUfrExtrapolationSpec {
            intermediate_pillar_years_u1: T::from_f64(10.0) + dx0,
            last_liquid_point_years_u2: T::from_f64(20.0) + dx1,
            extrapolated_maturity_years_t_ext: T::from_f64(50.0),
            intermediate_zero_rate_r1: T::from_f64(0.026) + dx2 * T::from_f64(0.2),
            last_liquid_point_zero_rate_r2: T::from_f64(0.029) + dx3 * T::from_f64(0.2),
            ultimate_forward_rate_omega: T::from_f64(0.036),
            convergence_speed_alpha: T::from_f64(0.12),
        },
    );

    let kwf_cb =
        ql_fixed_income::evaluate_kalotay_williams_fabozzi_callable_bond_refunding_efficiency(
            &ql_fixed_income::KalotayWilliamsFabozziCallableSpec {
                initial_short_rate_r0: T::from_f64(0.040) + dx0 * T::from_f64(0.2),
                short_rate_drift_mu: T::from_f64(0.002) + dx1 * T::from_f64(0.1),
                lognormal_short_rate_volatility_sigma: T::from_f64(0.22) + dx2,
                option_adjusted_spread_oas: T::from_f64(0.010) + dx3 * T::from_f64(0.2),
                coupon_rate_c: T::from_f64(0.058),
                call_strike_price_k: T::from_f64(100.2),
                refunding_transaction_cost: T::from_f64(0.35),
                step_years_dt: T::one(),
            },
        );

    let sc_cdo = ql_credit::evaluate_schonbucher_archimedean_clayton_copula_cdo_tranche_loss(
        &ql_credit::SchonbucherClaytonCopulaCdoSpec {
            pool_hazard_rate_lambda: T::from_f64(0.022) + dx0 * T::from_f64(0.1),
            recovery_rate_r: T::from_f64(0.40) + dx1 * T::from_f64(0.2),
            clayton_dependence_theta: T::from_f64(0.65) + dx2,
            attachment_point_ka: T::from_f64(0.03),
            detachment_point_kb: T::from_f64(0.07),
            risk_free_rate_r: T::from_f64(0.035) + dx3 * T::from_f64(0.2),
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let bue_vc = ql_vol::evaluate_buehler_consistent_double_exponential_variance_curve(
        &ql_vol::BuehlerVarianceCurveSpec {
            short_variance_xi0: T::from_f64(0.040) + dx0 * T::from_f64(0.2),
            long_variance_xi_inf: T::from_f64(0.048) + dx1 * T::from_f64(0.2),
            hump_variance_amplitude_xi_hump: T::from_f64(0.015) + dx2 * T::from_f64(0.2),
            fast_mean_reversion_kappa1: T::from_f64(2.4),
            slow_mean_reversion_kappa2: T::from_f64(0.55),
            fast_factor_vol_of_vol_omega1: T::from_f64(1.35) + dx3,
            slow_factor_vol_of_vol_omega2: T::from_f64(0.45),
            factor_correlation_rho12: T::from_f64(0.35),
            maturity_years_t: T::from_f64(1.5),
        },
    );

    let pr_cva = ql_xva::evaluate_pykhtin_rosen_euler_marginal_cva_netting_allocation(
        &ql_xva::PykhtinRosenMarginalCvaSpec {
            subportfolio_1_expected_mtm_mu1: T::from_f64(12.0) + x[0],
            subportfolio_2_expected_mtm_mu2: T::from_f64(-4.5) + x[1],
            subportfolio_1_volatility_sigma1: T::from_f64(28.0) + x[2],
            subportfolio_2_volatility_sigma2: T::from_f64(22.0),
            mtm_correlation_rho12: T::from_f64(-0.35) + dx3,
            counterparty_hazard_lambda_c: T::from_f64(0.024),
            counterparty_recovery_rate_rc: T::from_f64(0.40),
            risk_free_rate_r: T::from_f64(0.032),
        },
    );

    let hr_fut =
        ql_commodities::evaluate_hilliard_reis_stochastic_convenience_yield_jump_futures_option(
            &ql_commodities::HilliardReisJumpFuturesSpec {
                futures_price_f0: T::from_f64(78.0) + x[0],
                strike_price_k: T::from_f64(80.0) + x[1],
                spot_volatility_sigma_s: T::from_f64(0.32) + dx2,
                convenience_yield_volatility_sigma_delta: T::from_f64(0.24),
                convenience_yield_mean_reversion_kappa: T::from_f64(1.60),
                spot_convenience_correlation_rho: T::from_f64(0.65),
                jump_intensity_lambda_j: T::from_f64(0.85) + dx3 * T::from_f64(2.0),
                jump_volatility_v_j: T::from_f64(0.18),
                risk_free_rate_r: T::from_f64(0.038),
            },
        );

    let gm_fx = ql_fx::evaluate_gabaix_maggiori_imperfect_financial_markets_fx_carry_risk_premium(
        &ql_fx::GabaixMaggioriFxCarrySpec {
            home_gross_interest_rate_r: T::from_f64(1.045) + dx0,
            foreign_gross_interest_rate_r_star: T::from_f64(1.015) + dx1,
            financier_friction_gamma: T::from_f64(0.85) + dx2 * T::from_f64(2.0),
            fx_volatility_sigma: T::from_f64(0.14) + dx3,
            capital_flow_demand_f0: T::from_f64(0.22),
            trade_flow_elasticity_iota0: T::one(),
            period_1_trade_elasticity_iota1: T::from_f64(1.05),
        },
    );

    let cv_shout = ql_exotics::evaluate_cheuk_vorst_haug_strike_reset_shout_call_option(
        &ql_exotics::CheukVorstShoutResetSpec {
            spot_s0: T::from_f64(100.0) + x[0],
            initial_strike_k0: T::from_f64(102.0) + x[1],
            reset_monitoring_time_t1: T::from_f64(0.45) + dx2,
            maturity_years_t: T::one(),
            risk_free_rate_r: T::from_f64(0.04),
            dividend_yield_q: T::from_f64(0.015),
            volatility_sigma: T::from_f64(0.24) + dx3,
        },
    );

    let gz_kelly =
        ql_portfolio::evaluate_maclean_thorp_ziemba_grossman_zhou_fractional_kelly_drawdown(
            &ql_portfolio::GrossmanZhouDrawdownKellySpec {
                expected_return_mu: T::from_f64(0.115) + dx0,
                risk_free_rate_r: T::from_f64(0.035) + dx1,
                asset_volatility_sigma: T::from_f64(0.19) + dx2,
                max_drawdown_floor_delta: T::from_f64(0.25) + dx3,
                cushion_risk_aversion_gamma: T::from_f64(2.0),
                current_drawdown_from_peak: T::from_f64(0.06),
            },
        );

    let gls_raroc =
        ql_portfolio::evaluate_gourieroux_laurent_scaillet_tasche_cornish_fisher_euler_var_raroc(
            &ql_portfolio::GlsTascheCornishFisherRarocSpec {
                portfolio_expected_excess_return_mu_p: T::from_f64(0.082) + dx0,
                portfolio_volatility_sigma_p: T::from_f64(0.145) + dx1,
                portfolio_skewness_s_p: T::from_f64(-0.65) + dx2,
                portfolio_excess_kurtosis_k_p: T::from_f64(2.40),
                normal_tail_quantile_z_alpha: T::from_f64(2.326_347_874),
                subportfolio_expected_excess_return_mu_i: T::from_f64(0.105) + dx3,
                subportfolio_volatility_sigma_i: T::from_f64(0.180),
                subportfolio_portfolio_correlation_rho: T::from_f64(0.72),
            },
        );

    let ap_wald = ql_dml::evaluate_andrews_ploberger_hansen_sup_exp_ave_wald_structural_break_test(
        &ql_dml::AndrewsPlobergerStructuralBreakSpec {
            sample_size_t_obs: T::from_f64(120.0) + x[0],
            pre_break_slope_beta1: T::from_f64(0.45) + dx1,
            post_break_slope_beta2: T::from_f64(0.72) + dx2,
            break_profile_dispersion_delta: T::from_f64(0.14) + dx3,
            residual_variance_sigma2: T::from_f64(0.55),
            regressor_second_moment_q_xx: T::from_f64(1.15),
            trimming_fraction_pi0: T::from_f64(0.15),
        },
    );

    let jq_fin =
        ql_models::evaluate_jermann_quadrini_financial_shocks_enforcement_constraint_credit_cycle(
            &ql_models::JermannQuadriniFinancialShockSpec {
                capital_stock_k: T::from_f64(10.0) + dx0,
                working_capital_output_y: T::from_f64(2.4) + dx1,
                financial_enforcement_xi: T::from_f64(0.42) + dx2,
                risk_free_rate_r: T::from_f64(0.032) + dx3 * T::from_f64(0.2),
                corporate_tax_shield_tau: T::from_f64(0.28),
                household_discount_factor_beta: T::from_f64(0.960),
                equity_payout_cost_phi: T::from_f64(0.18),
                equity_payout_gap_d: T::from_f64(-0.15),
            },
        );

    [
        sw_ufr.extrapolated_zero_yield * T::from_f64(100.0),
        kwf_cb.refunding_efficiency_ratio * T::from_f64(10.0),
        sc_cdo.fair_tranche_par_spread * T::from_f64(100.0),
        bue_vc.fair_variance_swap_volatility_strike * T::from_f64(10.0),
        pr_cva.total_netting_set_cva,
        hr_fut.jump_diffusion_futures_call_price,
        gm_fx.expected_fx_carry_excess_return * T::from_f64(100.0),
        cv_shout.strike_reset_call_value,
        gz_kelly.expected_geometric_growth_rate * T::from_f64(100.0),
        gls_raroc.subportfolio_euler_raroc * T::from_f64(10.0),
        ap_wald.exponential_wald_statistic_exp_w,
        jq_fin.endogenous_financial_labor_wedge * T::from_f64(100.0),
    ]
}

def_dual4_benchmark! { [12] benchmark_smith_wilson_ufr_kalotay_williams_fabozzi_callable_schonbucher_clayton_cdo_buehler_variance_curve_pykhtin_rosen_marginal_cva_hilliard_reis_jump_futures_gabaix_maggiori_fx_carry_cheuk_vorst_shout_option_grossman_zhou_drawdown_kelly_gls_tasche_cornish_fisher_raroc_andrews_ploberger_wald_break_jermann_quadrini_financial_shock => "70_smith_wilson_ufr_kalotay_williams_fabozzi_callable_schonbucher_clayton_cdo_buehler_variance_curve_pykhtin_rosen_marginal_cva_hilliard_reis_jump_futures_gabaix_maggiori_fx_carry_cheuk_vorst_shout_option_grossman_zhou_drawdown_kelly_gls_tasche_cornish_fisher_raroc_andrews_ploberger_wald_break_jermann_quadrini_financial_shock", "Smith-Wilson-UFR / Kalotay-Williams-Fabozzi-Callable / Schonbucher-Clayton-CDO / Buehler-Variance-Curve / Pykhtin-Rosen-Marginal-CVA / Hilliard-Reis-Jump-Futures / Gabaix-Maggiori-FX-Carry / Cheuk-Vorst-Shout-Option / Grossman-Zhou-Drawdown-Kelly / GLS-Tasche-Cornish-Fisher-RAROC / Andrews-Ploberger-Wald-Break / Jermann-Quadrini-Financial-Shock AD", 1e-3, smith_wilson_ufr_kalotay_williams_fabozzi_callable_schonbucher_clayton_cdo_buehler_variance_curve_pykhtin_rosen_marginal_cva_hilliard_reis_jump_futures_gabaix_maggiori_fx_carry_cheuk_vorst_shout_option_grossman_zhou_drawdown_kelly_gls_tasche_cornish_fisher_raroc_andrews_ploberger_wald_break_jermann_quadrini_financial_shock_workloads }

pub fn mcculloch_tax_curve_andersen_buffum_cb_okane_recovery_lock_cds_derman_kani_implied_tree_kenyon_green_csa_lva_boogert_de_jong_gas_ratchet_garman_kohlhagen_baw_fx_hui_haug_binary_barrier_kan_robotti_hj_distance_cartea_jaimungal_order_flow_ait_sahalia_jacod_jump_test_wachter_disaster_volatility_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let dx0 = x[0] * T::from_f64(0.01);
    let dx1 = x[1] * T::from_f64(0.01);
    let dx2 = x[2] * T::from_f64(0.01);
    let dx3 = x[3] * T::from_f64(0.01);

    let mc_tax = ql_curves::evaluate_mcculloch_litzenberger_tax_clientele_discount_curve(
        &ql_curves::McCullochTaxClienteleCurveSpec {
            low_coupon_rate_c_low: T::from_f64(0.025) + dx0 * T::from_f64(0.2),
            high_coupon_rate_c_high: T::from_f64(0.060) + dx1 * T::from_f64(0.2),
            low_coupon_bond_price_p_low: T::from_f64(0.985),
            high_coupon_bond_price_p_high: T::from_f64(1.010),
            marginal_income_tax_rate_tau_inc: T::from_f64(0.28) + dx2,
            capital_gains_tax_rate_tau_cg: T::from_f64(0.15),
            municipal_credit_liquidity_spread: T::from_f64(0.0035) + dx3 * T::from_f64(0.1),
        },
    );

    let ab_cb = ql_fixed_income::evaluate_andersen_buffum_equity_linked_hazard_convertible_bond(
        &ql_fixed_income::AndersenBuffumConvertibleBondSpec {
            spot_price_s0: T::from_f64(95.0) + x[0],
            conversion_ratio: T::from_f64(1.05) + dx1,
            baseline_hazard_lambda0: T::from_f64(0.028) + dx2 * T::from_f64(0.2),
            hazard_power_elasticity_p: T::from_f64(1.25),
            bond_recovery_rate_r: T::from_f64(0.40),
            coupon_rate_c: T::from_f64(0.045),
            risk_free_rate_r: T::from_f64(0.038),
            stock_volatility_sigma: T::from_f64(0.28) + dx3,
        },
    );

    let ok_rl = ql_credit::evaluate_okane_brigo_recovery_lock_and_digital_default_swap(
        &ql_credit::OkaneBrigoRecoveryLockCdsSpec {
            market_cds_spread_s_mkt: T::from_f64(0.0180) + dx0 * T::from_f64(0.1),
            conventional_quoting_recovery_r_conv: T::from_f64(0.40),
            expected_physical_recovery_r_bar: T::from_f64(0.34) + dx1,
            recovery_lock_strike_r_lock: T::from_f64(0.38) + dx2,
            hazard_recovery_correlation_rho: T::from_f64(-0.45),
            recovery_volatility_sigma_r: T::from_f64(0.18) + dx3,
            risk_free_rate_r: T::from_f64(0.035),
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let dk_tree = ql_vol::evaluate_derman_kani_implied_tree_arrow_debreu_local_volatility(
        &ql_vol::DermanKaniImpliedTreeSpec {
            central_node_spot_si: T::from_f64(100.0) + x[0],
            arrow_debreu_state_price_lambda: T::from_f64(0.96) + dx1,
            atm_implied_volatility_sigma: T::from_f64(0.22) + dx2,
            smile_skew_slope_beta: T::from_f64(-0.15) + dx3,
            risk_free_rate_r: T::from_f64(0.04),
            dividend_yield_q: T::from_f64(0.015),
            step_years_dt: T::from_f64(0.25),
        },
    );

    let kg_lva = ql_xva::evaluate_kenyon_green_asymmetric_csa_collateral_liquidity_lva(
        &ql_xva::KenyonGreenCsaLvaSpec {
            expected_portfolio_mtm_mu: T::from_f64(6.0) + x[0],
            portfolio_mtm_volatility_sigma: T::from_f64(24.0) + x[1],
            csa_receive_threshold_h_rec: T::from_f64(5.0) + x[2],
            csa_post_threshold_h_post: T::from_f64(2.0) + x[3],
            posted_collateral_liquidity_spread: T::from_f64(0.0045),
            received_collateral_remuneration_drag: T::from_f64(0.0020),
            ois_discount_rate_r: T::from_f64(0.035),
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let bdj_gas =
        ql_commodities::evaluate_boogert_de_jong_gas_storage_ratchet_injection_withdrawal_spread(
            &ql_commodities::BoogertDeJongGasRatchetSpec {
                summer_injection_forward_f_sum: T::from_f64(2.85) + dx0 * T::from_f64(5.0),
                winter_withdrawal_forward_f_win: T::from_f64(4.10) + dx1 * T::from_f64(5.0),
                working_gas_fill_fraction: T::from_f64(0.45) + dx2,
                ratchet_pressure_attenuation_alpha: T::from_f64(0.35),
                variable_injection_withdrawal_cost: T::from_f64(0.12),
                calendar_spread_normal_volatility_sigma: T::from_f64(0.85) + dx3 * T::from_f64(5.0),
                risk_free_rate_r: T::from_f64(0.038),
            },
        );

    let gk_baw = ql_fx::evaluate_garman_kohlhagen_biger_hull_fx_early_exercise_premium(
        &ql_fx::GarmanKohlhagenBawFxSpec {
            spot_fx_s0: T::from_f64(1.10) + dx0,
            strike_k: T::from_f64(1.08) + dx1,
            domestic_rate_rd: T::from_f64(0.032) + dx2 * T::from_f64(0.2),
            foreign_rate_rf: T::from_f64(0.055),
            fx_volatility_sigma: T::from_f64(0.12) + dx3,
            maturity_years_t: T::one(),
        },
    );

    let hh_bin = ql_exotics::evaluate_hui_haug_one_touch_and_no_touch_binary_barrier(
        &ql_exotics::HuiHaugBinaryBarrierSpec {
            spot_price_s0: T::from_f64(105.0) + x[0],
            down_barrier_h: T::from_f64(92.0) + x[1],
            cash_rebate_k: T::from_f64(10.0) + x[2],
            risk_free_rate_r: T::from_f64(0.045),
            dividend_yield_q: T::from_f64(0.015),
            volatility_sigma: T::from_f64(0.22) + dx3,
            maturity_years_t: T::one(),
        },
    );

    let kr_hj = ql_portfolio::evaluate_kan_robotti_misspecification_robust_hj_factor_distance(
        &ql_portfolio::KanRobottiHjDistanceSpec {
            traded_factor_mean_mu1: T::from_f64(0.068) + dx0,
            nontraded_factor_price_lambda2: T::from_f64(0.045) + dx1,
            test_asset_1_pricing_error_alpha1: T::from_f64(0.018) + dx2 * T::from_f64(0.2),
            test_asset_2_pricing_error_alpha2: T::from_f64(-0.014) + dx3 * T::from_f64(0.2),
            test_asset_1_variance_v1: T::from_f64(0.036),
            test_asset_2_variance_v2: T::from_f64(0.044),
            test_asset_correlation_rho12: T::from_f64(0.30),
            sample_observations_t_obs: T::from_f64(180.0),
        },
    );

    let cj_of = ql_portfolio::evaluate_cartea_jaimungal_order_flow_alpha_optimal_liquidation(
        &ql_portfolio::CarteaJaimungalOrderFlowLiquidationSpec {
            initial_inventory_q0: T::from_f64(100.0) + x[0],
            order_flow_signal_mu0: T::from_f64(0.35) + dx1,
            signal_mean_reversion_kappa: T::from_f64(2.50) + dx2 * T::from_f64(5.0),
            temporary_impact_k: T::from_f64(0.0040) + dx3 * T::from_f64(0.02),
            running_inventory_penalty_phi: T::from_f64(0.012),
            terminal_liquidation_penalty_a: T::from_f64(0.080),
            horizon_t: T::one(),
        },
    );

    let asj_jmp = ql_dml::evaluate_ait_sahalia_jacod_power_variation_jump_activity_test(
        &ql_dml::AitSahaliaJacodJumpTestSpec {
            fine_grid_power_variation_b_fine: T::from_f64(0.0085) + dx0 * T::from_f64(0.05),
            coarse_grid_power_variation_b_coarse: T::from_f64(0.0092) + dx1 * T::from_f64(0.05),
            power_exponent_p: T::from_f64(4.0) + dx2,
            subsampling_multiplier_k: T::from_f64(2.0),
            multipower_quarticity_scale_a2p: T::from_f64(0.00018),
            high_frequency_sample_size_n: T::from_f64(390.0) + x[3],
        },
    );

    let wac_dis = ql_models::evaluate_wachter_time_varying_disaster_intensity_equity_volatility(
        &ql_models::WachterDisasterVolatilitySpec {
            current_disaster_intensity_lambda: T::from_f64(0.0355) + dx0 * T::from_f64(0.2),
            long_run_disaster_intensity_lambda_bar: T::from_f64(0.0355) + dx1 * T::from_f64(0.2),
            intensity_mean_reversion_kappa: T::from_f64(0.080) + dx2 * T::from_f64(0.2),
            intensity_volatility_sigma_lambda: T::from_f64(0.067) + dx3 * T::from_f64(0.2),
            diffusive_consumption_volatility_sigma_c: T::from_f64(0.020),
            relative_risk_aversion_gamma: T::from_f64(3.0),
            disaster_contraction_fraction_b: T::from_f64(0.22),
            dividend_leverage_phi: T::from_f64(2.6),
        },
    );

    [
        mc_tax.municipal_to_treasury_yield_ratio * T::from_f64(10.0),
        ab_cb.convertible_bond_value * T::from_f64(0.1),
        ok_rl.recovery_adjusted_digital_protection_pv * T::from_f64(100.0),
        dk_tree.implied_node_local_volatility * T::from_f64(10.0),
        kg_lva.total_asymmetric_csa_lva_charge * T::from_f64(10.0),
        bdj_gas.ratchet_adjusted_storage_option_value * T::from_f64(10.0),
        gk_baw.american_fx_call_value * T::from_f64(100.0),
        hh_bin.cash_at_hit_one_touch_value,
        kr_hj.kan_robotti_hj_t_statistic * T::from_f64(10.0),
        cj_of.optimal_initial_trading_speed * T::from_f64(0.1),
        asj_jmp.standardized_asj_jump_z_statistic,
        wac_dis.equilibrium_equity_risk_premium * T::from_f64(100.0),
    ]
}

def_dual4_benchmark! { [12] benchmark_mcculloch_tax_curve_andersen_buffum_cb_okane_recovery_lock_cds_derman_kani_implied_tree_kenyon_green_csa_lva_boogert_de_jong_gas_ratchet_garman_kohlhagen_baw_fx_hui_haug_binary_barrier_kan_robotti_hj_distance_cartea_jaimungal_order_flow_ait_sahalia_jacod_jump_test_wachter_disaster_volatility => "71_mcculloch_tax_curve_andersen_buffum_cb_okane_recovery_lock_cds_derman_kani_implied_tree_kenyon_green_csa_lva_boogert_de_jong_gas_ratchet_garman_kohlhagen_baw_fx_hui_haug_binary_barrier_kan_robotti_hj_distance_cartea_jaimungal_order_flow_ait_sahalia_jacod_jump_test_wachter_disaster_volatility", "McCulloch-Tax-Curve / Andersen-Buffum-CB / OKane-Recovery-Lock-CDS / Derman-Kani-Implied-Tree / Kenyon-Green-CSA-LVA / Boogert-de-Jong-Gas-Ratchet / Garman-Kohlhagen-BAW-FX / Hui-Haug-Binary-Barrier / Kan-Robotti-HJ-Distance / Cartea-Jaimungal-Order-Flow / Ait-Sahalia-Jacod-Jump-Test / Wachter-Disaster-Volatility AD", 1e-3, mcculloch_tax_curve_andersen_buffum_cb_okane_recovery_lock_cds_derman_kani_implied_tree_kenyon_green_csa_lva_boogert_de_jong_gas_ratchet_garman_kohlhagen_baw_fx_hui_haug_binary_barrier_kan_robotti_hj_distance_cartea_jaimungal_order_flow_ait_sahalia_jacod_jump_test_wachter_disaster_volatility_workloads }

pub fn hagan_west_monotone_convex_fabozzi_effective_duration_oas_frye_altman_downturn_lgd_gatheral_jacquier_svi_arbitrage_gregory_brigo_ftd_bilateral_cva_brennan_schwartz_mine_hysteresis_wystup_fx_fader_broadie_detemple_capped_call_meucci_entropy_pooling_cont_deguest_scandolo_robust_risk_pesaran_shin_smith_ardl_christiano_eichenbaum_evans_nk_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let dx0 = x[0] * T::from_f64(0.01);
    let dx1 = x[1] * T::from_f64(0.01);
    let dx2 = x[2] * T::from_f64(0.01);
    let dx3 = x[3] * T::from_f64(0.01);

    let hw_mc = ql_curves::evaluate_hagan_west_monotone_convex_forward_interpolation(
        &ql_curves::HaganWestMonotoneConvexSpec {
            interval_start_years_t0: T::from_f64(2.0),
            interval_end_years_t1: T::from_f64(5.0),
            target_maturity_years_t: T::from_f64(3.4) + dx0,
            start_zero_rate_r0: T::from_f64(0.031) + dx1 * T::from_f64(0.2),
            previous_discrete_forward_f_prev: T::from_f64(0.032) + dx2 * T::from_f64(0.2),
            current_discrete_forward_f_curr: T::from_f64(0.038) + dx3 * T::from_f64(0.2),
            next_discrete_forward_f_next: T::from_f64(0.044),
            node_blending_weight_w: T::from_f64(0.50),
        },
    );

    let fab_oas = ql_fixed_income::evaluate_fabozzi_tuckman_effective_duration_and_convexity_oas(
        &ql_fixed_income::FabozziEffectiveDurationOasSpec {
            benchmark_yield_y0: T::from_f64(0.042) + dx0 * T::from_f64(0.2),
            option_adjusted_spread_oas: T::from_f64(0.0085) + dx1 * T::from_f64(0.2),
            coupon_rate_c: T::from_f64(0.056) + dx2 * T::from_f64(0.2),
            call_price_k: T::from_f64(100.5),
            bond_price_volatility_sigma: T::from_f64(0.065) + dx3 * T::from_f64(0.2),
            parallel_yield_shift_dy: T::from_f64(0.0025),
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let fa_lgd = ql_credit::evaluate_frye_altman_procyclical_downturn_lgd_credit_loss(
        &ql_credit::FryeAltmanDownturnLgdSpec {
            default_threshold_z_pd: T::from_f64(-2.0537) + dx0,
            asset_factor_correlation_rho: T::from_f64(0.18) + dx1,
            expected_recovery_rate_mu_r: T::from_f64(0.45) + dx2,
            recovery_volatility_sigma_r: T::from_f64(0.20) + dx3,
            recovery_factor_loading_q_r: T::from_f64(0.55),
            adverse_macro_quantile_z_alpha: T::from_f64(2.3263),
        },
    );

    let gj_svi = ql_vol::evaluate_gatheral_jacquier_svi_calendar_and_butterfly_arbitrage(
        &ql_vol::GatheralJacquierSviSurfaceArbitrageSpec {
            log_moneyness_k: T::from_f64(-0.10) + dx0,
            svi_level_a: T::from_f64(0.024) + dx1 * T::from_f64(0.2),
            svi_slope_b: T::from_f64(0.14) + dx2,
            svi_correlation_rho: T::from_f64(-0.45) + dx3,
            svi_center_m: T::from_f64(0.02),
            svi_smoothness_sigma: T::from_f64(0.18),
            maturity_years_t1: T::one(),
            calendar_variance_growth_dw_dt: T::from_f64(0.048),
        },
    );

    let gb_bcva = ql_xva::evaluate_gregory_brigo_first_to_default_bilateral_cva_dva(
        &ql_xva::GregoryBrigoBilateralCvaDvaSpec {
            expected_positive_exposure_epe: T::from_f64(18.0) + x[0],
            expected_negative_exposure_ene: T::from_f64(11.0) + x[1],
            counterparty_hazard_lambda_c: T::from_f64(0.026) + dx2 * T::from_f64(0.2),
            bank_own_hazard_lambda_b: T::from_f64(0.015) + dx3 * T::from_f64(0.2),
            common_shock_hazard_lambda_cb: T::from_f64(0.004),
            counterparty_lgd_c: T::from_f64(0.60),
            bank_own_lgd_b: T::from_f64(0.60),
            risk_free_rate_r: T::from_f64(0.035),
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let bs_mine = ql_commodities::evaluate_brennan_schwartz_natural_resource_mine_hysteresis_option(
        &ql_commodities::BrennanSchwartzMineHysteresisSpec {
            commodity_spot_price_p0: T::from_f64(4.10) + dx0 * T::from_f64(5.0),
            variable_extraction_cost_c: T::from_f64(2.40) + dx1 * T::from_f64(5.0),
            reopening_investment_cost_i: T::from_f64(8.50) + x[2],
            suspension_closure_cost_k: T::from_f64(1.80),
            convenience_yield_delta: T::from_f64(0.045),
            risk_free_rate_r: T::from_f64(0.040),
            commodity_volatility_sigma: T::from_f64(0.26) + dx3,
        },
    );

    let wys_fad = ql_fx::evaluate_wystup_fx_corridor_fader_option_and_forward(
        &ql_fx::WystupFxFaderOptionSpec {
            spot_fx_s0: T::from_f64(1.09) + dx0,
            strike_k: T::from_f64(1.07) + dx1,
            corridor_lower_bound_l: T::from_f64(1.03) + dx2,
            corridor_upper_bound_u: T::from_f64(1.16),
            domestic_rate_rd: T::from_f64(0.036),
            foreign_rate_rf: T::from_f64(0.024),
            fx_volatility_sigma: T::from_f64(0.11) + dx3,
            maturity_years_t: T::one(),
        },
    );

    let bd_cap = ql_exotics::evaluate_broadie_detemple_american_capped_call_option(
        &ql_exotics::BroadieDetempleAmericanCappedCallSpec {
            spot_price_s0: T::from_f64(100.0) + x[0],
            strike_k: T::from_f64(96.0) + x[1],
            cap_level_l: T::from_f64(118.0) + x[2],
            risk_free_rate_r: T::from_f64(0.045),
            dividend_yield_q: T::from_f64(0.025),
            volatility_sigma: T::from_f64(0.24) + dx3,
            maturity_years_t: T::one(),
        },
    );

    let meu_ep = ql_portfolio::evaluate_meucci_satchell_scowcroft_entropy_pooling_view_allocation(
        &ql_portfolio::MeucciEntropyPoolingAllocationSpec {
            prior_mean_asset1_mu1: T::from_f64(0.065) + dx0,
            prior_mean_asset2_mu2: T::from_f64(0.050) + dx1,
            prior_variance_asset1_v1: T::from_f64(0.040),
            prior_variance_asset2_v2: T::from_f64(0.030),
            prior_correlation_rho12: T::from_f64(0.35),
            spread_view_target_v: T::from_f64(0.032) + dx2,
            spread_view_variance_tau2: T::from_f64(0.022),
            view_confidence_c: T::from_f64(0.65) + dx3,
        },
    );

    let cds_rob = ql_portfolio::evaluate_cont_deguest_scandolo_tail_risk_influence_sensitivity(
        &ql_portfolio::ContDeguestScandoloRobustRiskSpec {
            loss_location_mu: T::from_f64(0.012) + dx0 * T::from_f64(0.2),
            tail_scale_s: T::from_f64(0.025) + dx1 * T::from_f64(0.2),
            tail_index_xi: T::from_f64(0.24) + dx2,
            tail_probability_p: T::from_f64(0.025),
            contamination_epsilon: T::from_f64(0.002),
            stress_outlier_loss_z: T::from_f64(0.28) + dx3,
        },
    );

    let pss_ardl = ql_dml::evaluate_pesaran_shin_smith_ardl_bounds_cointegration_test(
        &ql_dml::PesaranShinSmithArdlBoundsSpec {
            lagged_dependent_coef_pi_yy: T::from_f64(-0.24) + dx0,
            lagged_regressor_coef_pi_yx: T::from_f64(0.36) + dx1,
            lagged_y_variance_s_yy: T::from_f64(1.45) + dx2,
            lagged_x_variance_s_xx: T::from_f64(1.80) + dx3,
            lagged_yx_covariance_s_yx: T::from_f64(0.95),
            residual_variance_sigma2: T::from_f64(0.085),
            sample_size_t_obs: T::from_f64(120.0),
        },
    );

    let cee_nk = ql_models::evaluate_christiano_eichenbaum_evans_calvo_investment_nk_impulse(
        &ql_models::ChristianoEichenbaumEvansNkSpec {
            calvo_price_stickiness_xi_p: T::from_f64(0.68) + dx0,
            inflation_indexation_iota_p: T::from_f64(0.45) + dx1,
            discount_factor_beta: T::from_f64(0.99),
            habit_persistence_h: T::from_f64(0.70) + dx2,
            investment_adjustment_curvature_kappa_i: T::from_f64(4.50) + x[3],
            steady_state_investment_share: T::from_f64(0.22),
            real_interest_rate_shock: T::from_f64(0.010),
        },
    );

    [
        hw_mc.interpolated_zero_rate * T::from_f64(100.0),
        fab_oas.effective_duration,
        fa_lgd.procyclical_downturn_stressed_loss * T::from_f64(100.0),
        gj_svi.dupire_local_volatility * T::from_f64(10.0),
        gb_bcva.net_bilateral_cva_charge,
        bs_mine.operating_mine_total_value * T::from_f64(0.1),
        wys_fad.fade_in_corridor_call_value * T::from_f64(100.0),
        bd_cap.american_capped_call_value,
        meu_ep.posterior_squared_sharpe_ratio * T::from_f64(10.0),
        cds_rob.contaminated_median_to_expected_shortfall_ratio * T::from_f64(10.0),
        pss_ardl.long_run_multiplier_standard_error * T::from_f64(10.0),
        cee_nk.contractionary_inflation_impulse_response * T::from_f64(100.0),
    ]
}

def_dual4_benchmark! { [12] benchmark_hagan_west_monotone_convex_fabozzi_effective_duration_oas_frye_altman_downturn_lgd_gatheral_jacquier_svi_arbitrage_gregory_brigo_ftd_bilateral_cva_brennan_schwartz_mine_hysteresis_wystup_fx_fader_broadie_detemple_capped_call_meucci_entropy_pooling_cont_deguest_scandolo_robust_risk_pesaran_shin_smith_ardl_christiano_eichenbaum_evans_nk => "72_hagan_west_monotone_convex_fabozzi_effective_duration_oas_frye_altman_downturn_lgd_gatheral_jacquier_svi_arbitrage_gregory_brigo_ftd_bilateral_cva_brennan_schwartz_mine_hysteresis_wystup_fx_fader_broadie_detemple_capped_call_meucci_entropy_pooling_cont_deguest_scandolo_robust_risk_pesaran_shin_smith_ardl_christiano_eichenbaum_evans_nk", "Hagan-West-Monotone-Convex / Fabozzi-Effective-Duration-OAS / Frye-Altman-Downturn-LGD / Gatheral-Jacquier-SVI-Arbitrage / Gregory-Brigo-FtD-Bilateral-CVA / Brennan-Schwartz-Mine-Hysteresis / Wystup-FX-Fader / Broadie-Detemple-Capped-Call / Meucci-Entropy-Pooling / Cont-Deguest-Scandolo-Robust-Risk / Pesaran-Shin-Smith-ARDL / Christiano-Eichenbaum-Evans-NK AD", 1e-3, hagan_west_monotone_convex_fabozzi_effective_duration_oas_frye_altman_downturn_lgd_gatheral_jacquier_svi_arbitrage_gregory_brigo_ftd_bilateral_cva_brennan_schwartz_mine_hysteresis_wystup_fx_fader_broadie_detemple_capped_call_meucci_entropy_pooling_cont_deguest_scandolo_robust_risk_pesaran_shin_smith_ardl_christiano_eichenbaum_evans_nk_workloads }

pub fn mercurio_russo_ibor_ois_basis_jarrow_yildirim_yoy_inflation_duffie_lando_hybrid_cds_bayer_friz_gatheral_rough_skew_andersen_pykhtin_sokol_mpor_bjerksund_stensland_321_crack_carr_chou_symmetry_barrier_chesney_jeanblanc_yor_parisian_demiguel_brodie_norm_shrinkage_gueant_lehalle_tapia_mm_hansen_white_spa_test_brunnermeier_sannikov_paradox_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let dx0 = x[0] * T::from_f64(0.01);
    let dx1 = x[1] * T::from_f64(0.01);
    let dx2 = x[2] * T::from_f64(0.01);
    let dx3 = x[3] * T::from_f64(0.01);

    let mr_basis = ql_curves::evaluate_mercurio_russo_ibor_ois_credit_liquidity_basis(
        &ql_curves::MercurioRussoIborOisCreditLiquiditySpec {
            ois_rate_r: T::from_f64(0.034) + dx0 * T::from_f64(0.2),
            interbank_credit_hazard_lambda: T::from_f64(0.0045) + dx1 * T::from_f64(0.1),
            interbank_loss_given_default: T::from_f64(0.60) + dx2,
            term_liquidity_spread_l: T::from_f64(0.0018) + dx3 * T::from_f64(0.1),
            credit_liquidity_covariance_gamma: T::from_f64(0.0008),
            accrual_tenor_tau: T::from_f64(0.50),
        },
    );

    let jy_yoy = ql_fixed_income::evaluate_jarrow_yildirim_yoy_inflation_swap_convexity_adjustment(
        &ql_fixed_income::JarrowYildirimYoyInflationConvexitySpec {
            nominal_forward_rate_f_n: T::from_f64(0.041) + dx0 * T::from_f64(0.2),
            real_forward_rate_f_r: T::from_f64(0.017) + dx1 * T::from_f64(0.2),
            nominal_rate_volatility_sigma_n: T::from_f64(0.0085) + dx2 * T::from_f64(0.1),
            real_rate_volatility_sigma_r: T::from_f64(0.0065) + dx3 * T::from_f64(0.1),
            cpi_index_volatility_sigma_i: T::from_f64(0.012),
            nominal_real_correlation_rho_nr: T::from_f64(0.55),
            real_cpi_correlation_rho_ri: T::from_f64(-0.25),
            period_start_years_t_prev: T::from_f64(4.0),
        },
    );

    let dl_cds = ql_credit::evaluate_duffie_lando_das_sundaram_imperfect_information_cds_spread(
        &ql_credit::DuffieLandoDasSundaramHybridCdsSpec {
            reported_log_distance_to_default: T::from_f64(0.55) + dx0,
            asset_volatility_sigma_v: T::from_f64(0.25) + dx1,
            accounting_noise_std_a: T::from_f64(0.18) + dx2,
            surprise_jump_hazard_lambda0: T::from_f64(0.032) + dx3 * T::from_f64(0.2),
            jump_leverage_sensitivity_eta: T::from_f64(1.40),
            recovery_rate_r: T::from_f64(0.40),
            maturity_years_t: T::one(),
        },
    );

    let bfg_skew = ql_vol::evaluate_bayer_friz_gatheral_rough_bergomi_power_law_skew(
        &ql_vol::BayerFrizGatheralRoughSkewSpec {
            initial_forward_variance_xi0: T::from_f64(0.040) + dx0 * T::from_f64(0.2),
            hurst_exponent_h: T::from_f64(0.12) + dx1 * T::from_f64(0.5),
            vol_of_vol_eta: T::from_f64(1.85) + dx2,
            spot_vol_correlation_rho: T::from_f64(-0.75) + dx3,
            log_moneyness_k: T::from_f64(-0.08),
            maturity_years_t: T::from_f64(0.25),
        },
    );

    let aps_mpor = ql_xva::evaluate_andersen_pykhtin_sokol_mpor_dispute_spike_cva(
        &ql_xva::AndersenPykhtinSokolMporDisputeSpec {
            portfolio_mtm_volatility_sigma: T::from_f64(42.0) + x[0],
            base_mpor_years_delta: T::from_f64(0.040),
            unpaid_cashflow_spike_c: T::from_f64(3.20) + x[1] * T::from_f64(0.2),
            variation_margin_receipt_fraction_alpha: T::from_f64(0.25) + dx2,
            initial_margin_cushion_i0: T::from_f64(4.50),
            counterparty_hazard_lambda: T::from_f64(0.024) + dx3 * T::from_f64(0.2),
            counterparty_lgd: T::from_f64(0.60),
            ois_discount_rate_r: T::from_f64(0.035),
        },
    );

    let bs_crack =
        ql_commodities::evaluate_bjerksund_stensland_three_asset_321_refinery_crack_option(
            &ql_commodities::BjerksundStenslandRefineryCrack321Spec {
                crude_futures_price_f_c: T::from_f64(76.0) + x[0],
                gasoline_futures_price_f_g: T::from_f64(94.0) + x[1],
                distillate_futures_price_f_h: T::from_f64(98.0) + x[2],
                refining_strike_k: T::from_f64(16.0),
                refined_basket_volatility_sigma_p: T::from_f64(0.29) + dx3,
                crude_volatility_sigma_c: T::from_f64(0.27),
                basket_crude_correlation_rho: T::from_f64(0.86),
                risk_free_rate_r: T::from_f64(0.038),
            },
        );

    let cc_pcs = ql_fx::evaluate_carr_chou_put_call_symmetry_static_barrier_replication(
        &ql_fx::CarrChouSymmetryBarrierReplicationSpec {
            spot_fx_s0: T::from_f64(1.12) + dx0,
            strike_k: T::from_f64(1.10) + dx1,
            down_barrier_h: T::from_f64(1.02),
            domestic_rate_rd: T::from_f64(0.034),
            foreign_rate_rf: T::from_f64(0.028),
            call_strike_volatility_sigma_k: T::from_f64(0.115) + dx2,
            reflected_put_volatility_sigma_star: T::from_f64(0.132) + dx3,
            maturity_years_t: T::one(),
        },
    );

    let cjy_par = ql_exotics::evaluate_chesney_jeanblanc_yor_parisian_excursion_barrier_call(
        &ql_exotics::ChesneyJeanblancYorParisianBarrierSpec {
            spot_price_s0: T::from_f64(105.0) + x[0],
            strike_k: T::from_f64(100.0) + x[1],
            down_barrier_h: T::from_f64(92.0),
            excursion_window_years_d: T::from_f64(0.06) + dx2 * T::from_f64(0.2),
            risk_free_rate_r: T::from_f64(0.042),
            dividend_yield_q: T::from_f64(0.015),
            volatility_sigma: T::from_f64(0.24) + dx3,
            maturity_years_t: T::one(),
        },
    );

    let dmb_norm =
        ql_portfolio::evaluate_demiguel_brodie_norm_constrained_minimum_variance_shrinkage(
            &ql_portfolio::DeMiguelBrodieNormConstrainedPortfolioSpec {
                asset_1_variance_v1: T::from_f64(0.055) + dx0 * T::from_f64(0.2),
                asset_2_variance_v2: T::from_f64(0.028) + dx1 * T::from_f64(0.2),
                asset_correlation_rho12: T::from_f64(0.25),
                ridge_norm_penalty_lambda2: T::from_f64(0.018) + dx2 * T::from_f64(0.2),
                gross_exposure_penalty_lambda1: T::from_f64(0.008),
                asset_1_expected_return_mu1: T::from_f64(0.075) + dx3,
                asset_2_expected_return_mu2: T::from_f64(0.052),
            },
        );

    let glft_mm = ql_portfolio::evaluate_gueant_lehalle_tapia_inventory_market_making_quotes(
        &ql_portfolio::GueantLehalleTapiaMarketMakingSpec {
            current_inventory_q: T::from_f64(3.0) + x[0],
            mid_price_volatility_sigma: T::from_f64(0.45) + dx1,
            risk_aversion_gamma: T::from_f64(0.12) + dx2,
            order_intensity_decay_kappa: T::from_f64(1.60) + dx3,
            baseline_arrival_intensity_a: T::from_f64(18.0),
            remaining_horizon_tau: T::from_f64(0.50),
        },
    );

    let hw_spa = ql_dml::evaluate_hansen_white_superior_predictive_ability_test(
        &ql_dml::HansenWhiteSuperiorPredictiveAbilitySpec {
            model_1_mean_loss_reduction_d1: T::from_f64(0.045) + dx0,
            model_2_mean_loss_reduction_d2: T::from_f64(-0.024) + dx1,
            model_1_hac_variance_w1: T::from_f64(0.065) + dx2,
            model_2_hac_variance_w2: T::from_f64(0.080),
            cross_model_correlation_rho12: T::from_f64(0.35) + dx3,
            out_of_sample_observations_n: T::from_f64(150.0),
        },
    );

    let bs_par = ql_models::evaluate_brunnermeier_sannikov_intermediary_volatility_paradox(
        &ql_models::BrunnermeierSannikovVolatilityParadoxSpec {
            intermediary_wealth_share_eta: T::from_f64(0.24) + dx0,
            fundamental_capital_volatility_sigma: T::from_f64(0.025) + dx1 * T::from_f64(0.2),
            expert_productivity_wedge_delta_a: T::from_f64(0.055) + dx2 * T::from_f64(0.2),
            fire_sale_illiquidity_sensitivity_phi: T::from_f64(2.20),
            household_discount_rate_rho: T::from_f64(0.050),
            intermediary_leverage_ratio: T::from_f64(3.20) + x[3],
        },
    );

    [
        mr_basis.total_ibor_ois_additive_basis * T::from_f64(1000.0),
        jy_yoy.discounted_yoy_swaplet_value,
        dl_cds.fair_short_maturity_cds_spread * T::from_f64(100.0),
        bfg_skew.rough_bergomi_implied_volatility * T::from_f64(10.0),
        aps_mpor.aps_mpor_adjusted_cva,
        bs_crack.refinery_321_crack_call_value,
        cc_pcs.static_replicated_down_and_out_call * T::from_f64(100.0),
        cjy_par.parisian_down_and_out_call_value,
        dmb_norm.regularized_portfolio_sharpe_ratio * T::from_f64(10.0),
        glft_mm.expected_instantaneous_spread_capture,
        hw_spa.hansen_spa_adjusted_p_value * T::from_f64(100.0),
        bs_par.volatility_paradox_amplification_ratio,
    ]
}

def_dual4_benchmark! { [12] benchmark_mercurio_russo_ibor_ois_basis_jarrow_yildirim_yoy_inflation_duffie_lando_hybrid_cds_bayer_friz_gatheral_rough_skew_andersen_pykhtin_sokol_mpor_bjerksund_stensland_321_crack_carr_chou_symmetry_barrier_chesney_jeanblanc_yor_parisian_demiguel_brodie_norm_shrinkage_gueant_lehalle_tapia_mm_hansen_white_spa_test_brunnermeier_sannikov_paradox => "73_mercurio_russo_ibor_ois_basis_jarrow_yildirim_yoy_inflation_duffie_lando_hybrid_cds_bayer_friz_gatheral_rough_skew_andersen_pykhtin_sokol_mpor_bjerksund_stensland_321_crack_carr_chou_symmetry_barrier_chesney_jeanblanc_yor_parisian_demiguel_brodie_norm_shrinkage_gueant_lehalle_tapia_mm_hansen_white_spa_test_brunnermeier_sannikov_paradox", "Mercurio-Russo-IBOR-OIS-Basis / Jarrow-Yildirim-YoY-Inflation / Duffie-Lando-Hybrid-CDS / Bayer-Friz-Gatheral-Rough-Skew / Andersen-Pykhtin-Sokol-MPoR / Bjerksund-Stensland-321-Crack / Carr-Chou-Symmetry-Barrier / Chesney-Jeanblanc-Yor-Parisian / DeMiguel-Brodie-Norm-Shrinkage / Gueant-Lehalle-Tapia-MM / Hansen-White-SPA-Test / Brunnermeier-Sannikov-Paradox AD", 1e-3, mercurio_russo_ibor_ois_basis_jarrow_yildirim_yoy_inflation_duffie_lando_hybrid_cds_bayer_friz_gatheral_rough_skew_andersen_pykhtin_sokol_mpor_bjerksund_stensland_321_crack_carr_chou_symmetry_barrier_chesney_jeanblanc_yor_parisian_demiguel_brodie_norm_shrinkage_gueant_lehalle_tapia_mm_hansen_white_spa_test_brunnermeier_sannikov_paradox_workloads }

#[inline(always)]
pub fn filipovic_larsson_trolle_linear_rational_duffie_krishnamurthy_special_repo_duffie_saita_wang_stochastic_default_carr_madan_neuberger_log_contract_hull_white_burgard_kjaer_fva_windfall_casassus_collin_dufresne_convenience_yield_lustig_roussanov_verdelhan_fx_carry_carr_lee_corridor_varswap_garlappi_uppal_wang_multi_prior_mcneil_frey_evt_garch_patton_sjc_copula_pastor_veronesi_political_uncertainty_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let dx0 = x[0] * T::from_f64(0.01);
    let dx1 = x[1] * T::from_f64(0.01);
    let dx2 = x[2] * T::from_f64(0.01);
    let dx3 = x[3] * T::from_f64(0.01);

    let flt_lr = ql_curves::evaluate_filipovic_larsson_trolle_linear_rational_zlb_curve(
        &ql_curves::FilipovicLarssonTrolleLinearRationalCurveSpec {
            asymptotic_rate_alpha: T::from_f64(0.042) + dx0 * T::from_f64(0.2),
            factor_1_state_x1: T::from_f64(0.35) + dx1,
            factor_2_state_x2: T::from_f64(0.25) + dx2,
            factor_1_mean_theta1: T::from_f64(0.30),
            factor_2_mean_theta2: T::from_f64(0.20),
            factor_1_speed_kappa1: T::from_f64(0.45),
            factor_2_speed_kappa2: T::from_f64(0.18),
            factor_1_volatility_sigma1: T::from_f64(0.14) + dx3,
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let dk_repo = ql_fixed_income::evaluate_duffie_krishnamurthy_on_the_run_special_repo_premium(
        &ql_fixed_income::DuffieKrishnamurthySpecialRepoTreasurySpec {
            general_collateral_repo_rate: T::from_f64(0.045) + dx0 * T::from_f64(0.2),
            initial_repo_specialness_s0: T::from_f64(0.0110) + dx1 * T::from_f64(0.2),
            specialness_decay_rate_kappa: T::from_f64(3.20) + x[2],
            short_squeeze_sensitivity_gamma: T::from_f64(0.0085),
            short_to_float_ratio_q: T::from_f64(0.35),
            remaining_auction_cycle_years: T::from_f64(0.25),
            modified_duration_d_mod: T::from_f64(7.80) + x[3],
            dealer_intermediation_haircut_h: T::from_f64(0.18),
        },
    );

    let dsw_def = ql_credit::evaluate_duffie_saita_wang_stochastic_covariate_survival(
        &ql_credit::DuffieSaitaWangMultiPeriodDefaultSpec {
            baseline_log_hazard_beta0: T::from_f64(-2.40) + dx0,
            initial_distance_to_default_dd0: T::from_f64(2.60) + dx1,
            long_run_distance_to_default_bar: T::from_f64(2.20) + dx2,
            dd_mean_reversion_kappa: T::from_f64(0.38),
            dd_volatility_sigma: T::from_f64(0.45) + dx3,
            dd_hazard_loading_beta_d: T::from_f64(0.85),
            horizon_years_t: T::from_f64(3.0),
        },
    );

    let cmn_log = ql_vol::evaluate_carr_madan_neuberger_log_contract_variance_replication(
        &ql_vol::CarrMadanNeubergerLogContractReplicationSpec {
            atm_implied_volatility_sigma: T::from_f64(0.20) + dx0,
            smile_skew_slope_psi: T::from_f64(-0.22) + dx1,
            smile_wing_curvature_kappa: T::from_f64(0.45) + dx2,
            strike_grid_spacing_dk: T::from_f64(0.025) + dx3 * T::from_f64(0.2),
            discrete_rebalancing_count_n: T::from_f64(252.0),
            maturity_years_t: T::one(),
        },
    );

    let hwbk_fva = ql_xva::evaluate_hull_white_burgard_kjaer_fva_dva2_separation(
        &ql_xva::HullWhiteBurgardKjaerFvaWindfallSpec {
            expected_positive_exposure_epe: T::from_f64(22.0) + x[0],
            expected_negative_exposure_ene: T::from_f64(9.5) + x[1],
            bank_default_hazard_lambda_b: T::from_f64(0.016) + dx2 * T::from_f64(0.2),
            bank_loss_given_default_lgd_b: T::from_f64(0.60),
            pure_liquidity_funding_spread_s_liq: T::from_f64(0.0045) + dx3 * T::from_f64(0.1),
            counterparty_hazard_lambda_c: T::from_f64(0.020),
            ois_risk_free_rate_r: T::from_f64(0.035),
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let ccd_cy =
        ql_commodities::evaluate_casassus_collin_dufresne_level_dependent_convenience_yield(
            &ql_commodities::CasassusCollinDufresneConvenienceYieldSpec {
                spot_price_s0: T::from_f64(82.0) + x[0],
                equilibrium_spot_anchor_s_bar: T::from_f64(70.0) + x[1],
                baseline_convenience_yield_delta0: T::from_f64(0.035) + dx2 * T::from_f64(0.2),
                spot_level_sensitivity_alpha_x: T::from_f64(0.42),
                rate_sensitivity_alpha_r: T::from_f64(0.30),
                risk_free_rate_r0: T::from_f64(0.040),
                spot_volatility_sigma_s: T::from_f64(0.28) + dx3,
                market_price_of_risk_lambda_s: T::from_f64(0.35),
                maturity_years_t: T::from_f64(1.5),
            },
        );

    let lrv_fx = ql_fx::evaluate_lustig_roussanov_verdelhan_fx_carry_factor_pricing(
        &ql_fx::LustigRoussanovVerdelhanFxCarryFactorSpec {
            interest_rate_differential_di: T::from_f64(0.038) + dx0,
            dollar_factor_beta_dol: T::from_f64(0.95) + dx1,
            carry_slope_beta_hml: T::from_f64(0.65) + dx2,
            global_vol_beta_vol: T::from_f64(-0.42) + dx3,
            dollar_factor_risk_price_lambda_dol: T::from_f64(0.015),
            carry_slope_risk_price_lambda_hml: T::from_f64(0.048),
            global_vol_risk_price_lambda_vol: T::from_f64(-0.025),
            carry_factor_volatility_sigma_hml: T::from_f64(0.095),
        },
    );

    let cl_corr = ql_exotics::evaluate_carr_lee_corridor_conditional_variance_swap(
        &ql_exotics::CarrLeeCorridorVarianceSwapSpec {
            forward_price_f0: T::from_f64(100.0) + x[0],
            lower_corridor_barrier_b: T::from_f64(94.0) + x[1],
            atmf_volatility_sigma0: T::from_f64(0.21) + dx2,
            skew_slope_psi: T::from_f64(-0.18) + dx3,
            risk_free_rate_r: T::from_f64(0.036),
            maturity_years_t: T::one(),
        },
    );

    let guw_mp = ql_portfolio::evaluate_garlappi_uppal_wang_multi_prior_ambiguity_portfolio(
        &ql_portfolio::GarlappiUppalWangMultiPriorPortfolioSpec {
            sample_mean_asset1_mu1: T::from_f64(0.085) + dx0,
            sample_mean_asset2_mu2: T::from_f64(0.050) + dx1,
            variance_asset1_v1: T::from_f64(0.048) + dx2 * T::from_f64(0.2),
            variance_asset2_v2: T::from_f64(0.026),
            correlation_rho12: T::from_f64(0.25),
            risk_aversion_gamma: T::from_f64(3.0),
            ambiguity_radius_epsilon: T::from_f64(0.42) + dx3,
            estimation_sample_size_t: T::from_f64(60.0),
        },
    );

    let mf_evt = ql_portfolio::evaluate_mcneil_frey_garch_filtered_evt_pot_tail_risk(
        &ql_portfolio::McNeilFreyConditionalEvtGarchRiskSpec {
            conditional_loss_mean_mu: T::from_f64(0.0005) + dx0 * T::from_f64(0.1),
            garch_omega: T::from_f64(0.000012),
            garch_arch_shock_term: T::from_f64(0.00018) + dx1 * T::from_f64(0.005),
            garch_lagged_variance_term: T::from_f64(0.00022),
            standardized_pot_threshold_u: T::from_f64(1.65) + dx2,
            threshold_exceedance_rate_pu: T::from_f64(0.060),
            gpd_shape_index_xi: T::from_f64(0.22) + dx3,
            gpd_scale_beta: T::from_f64(0.52),
        },
    );

    let pat_sjc = ql_dml::evaluate_patton_symmetrized_joe_clayton_tail_dependence(
        &ql_dml::PattonSymmetrizedJoeClaytonCopulaSpec {
            lower_tail_intercept_omega_l: T::from_f64(-0.35) + dx0,
            lower_tail_persistence_beta_l: T::from_f64(1.40) + dx1,
            lagged_lower_tail_tau_l: T::from_f64(0.38),
            upper_tail_intercept_omega_u: T::from_f64(-0.85) + dx2,
            upper_tail_persistence_beta_u: T::from_f64(1.10),
            lagged_upper_tail_tau_u: T::from_f64(0.24),
            pit_discrepancy_forcing_delta: T::from_f64(0.18) + dx3,
            forcing_sensitivity_alpha: T::from_f64(-1.60),
        },
    );

    let pv_pol = ql_models::evaluate_pastor_veronesi_political_uncertainty_risk_premium(
        &ql_models::PastorVeronesiPoliticalUncertaintySpec {
            perceived_policy_impact_g_hat: T::from_f64(-0.012) + dx0 * T::from_f64(0.2),
            prior_policy_uncertainty_sigma_g0: T::from_f64(0.035) + dx1 * T::from_f64(0.2),
            fundamental_macro_volatility_sigma_m: T::from_f64(0.14) + dx2,
            political_cost_dispersion_sigma_pol: T::from_f64(0.085) + dx3,
            investor_risk_aversion_gamma: T::from_f64(3.50),
            bayesian_learning_duration_tau: T::from_f64(2.0),
        },
    );

    [
        flt_lr.state_dependent_yield_volatility * T::from_f64(10.0),
        dk_repo.annualized_specialness_pickup_rate,
        dsw_def.multi_period_default_probability * T::from_f64(10.0),
        cmn_log.discrete_replication_rmse * T::from_f64(1000.0),
        hwbk_fva.funding_benefit_adjustment_fba,
        ccd_cy.equilibrium_futures_price * T::from_f64(0.1),
        lrv_fx.carry_factor_sharpe_ratio * T::from_f64(10.0),
        cl_corr.corridor_variance_swap_pv,
        guw_mp.max_min_certainty_equivalent * T::from_f64(100.0),
        mf_evt.conditional_evt_garch_es99 * T::from_f64(100.0),
        pat_sjc.symmetrized_tail_asymmetry_wedge * T::from_f64(10.0),
        pv_pol.political_uncertainty_equity_risk_premium * T::from_f64(100.0),
    ]
}

def_dual4_benchmark! { [12] benchmark_filipovic_larsson_trolle_linear_rational_duffie_krishnamurthy_special_repo_duffie_saita_wang_stochastic_default_carr_madan_neuberger_log_contract_hull_white_burgard_kjaer_fva_windfall_casassus_collin_dufresne_convenience_yield_lustig_roussanov_verdelhan_fx_carry_carr_lee_corridor_varswap_garlappi_uppal_wang_multi_prior_mcneil_frey_evt_garch_patton_sjc_copula_pastor_veronesi_political_uncertainty => "74_filipovic_larsson_trolle_linear_rational_duffie_krishnamurthy_special_repo_duffie_saita_wang_stochastic_default_carr_madan_neuberger_log_contract_hull_white_burgard_kjaer_fva_windfall_casassus_collin_dufresne_convenience_yield_lustig_roussanov_verdelhan_fx_carry_carr_lee_corridor_varswap_garlappi_uppal_wang_multi_prior_mcneil_frey_evt_garch_patton_sjc_copula_pastor_veronesi_political_uncertainty", "Filipovic-Larsson-Trolle-LRTSM / Duffie-Krishnamurthy-Repo / Duffie-Saita-Wang-Default / Carr-Madan-Neuberger-LogContract / Hull-White-Burgard-Kjaer-FVA / Casassus-Collin-Dufresne-CY / Lustig-Roussanov-Verdelhan-FX / Carr-Lee-Corridor-VarSwap / Garlappi-Uppal-Wang-MultiPrior / McNeil-Frey-EVT-GARCH / Patton-SJC-Copula / Pastor-Veronesi-Political-Risk AD", 1e-3, filipovic_larsson_trolle_linear_rational_duffie_krishnamurthy_special_repo_duffie_saita_wang_stochastic_default_carr_madan_neuberger_log_contract_hull_white_burgard_kjaer_fva_windfall_casassus_collin_dufresne_convenience_yield_lustig_roussanov_verdelhan_fx_carry_carr_lee_corridor_varswap_garlappi_uppal_wang_multi_prior_mcneil_frey_evt_garch_patton_sjc_copula_pastor_veronesi_political_uncertainty_workloads }

pub fn lyashenko_mercurio_rfr_in_arrears_pennacchi_sundaresan_coco_at1_pedersen_brigo_cds_index_fep_broadie_jain_sepp_svj_volswap_brigo_capponi_pallavicini_contagion_wwr_routledge_seppi_spatt_storage_piterbarg_prdc_hybrid_broadie_glasserman_kou_discrete_barrier_brandt_santa_clara_valkanov_ppp_gatheral_schied_slynko_transient_impact_corsi_bpq_harq_lettau_ludvigson_cay_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let dx0 = x[0] * T::from_f64(0.01);
    let dx1 = x[1] * T::from_f64(0.01);
    let dx2 = x[2] * T::from_f64(0.01);
    let dx3 = x[3] * T::from_f64(0.01);

    let lm_rfr = ql_curves::evaluate_lyashenko_mercurio_rfr_in_arrears_caplet_convexity(
        &ql_curves::LyashenkoMercurioRfrInArrearsCapletSpec {
            forward_rfr_rate_f0: T::from_f64(0.042) + dx0 * T::from_f64(0.2),
            strike_rate_k: T::from_f64(0.040) + dx1 * T::from_f64(0.2),
            fixing_start_years_t_prev: T::from_f64(0.50) + dx2,
            accrual_fraction_tau: T::from_f64(0.25),
            rfr_forward_volatility_sigma: T::from_f64(0.24) + dx3,
            discount_factor_p_ti: T::from_f64(0.968),
        },
    );

    let ps_coco = ql_fixed_income::evaluate_pennacchi_sundaresan_coco_at1_trigger_valuation(
        &ql_fixed_income::PennacchiSundaresanCocoAt1TriggerSpec {
            current_cet1_ratio_c0: T::from_f64(0.132) + dx0 * T::from_f64(0.5),
            trigger_cet1_ratio_c_trig: T::from_f64(0.070) + dx1 * T::from_f64(0.2),
            cet1_drift_mu_c: T::from_f64(0.008),
            cet1_volatility_sigma_c: T::from_f64(0.19) + dx2,
            at1_coupon_rate_q: T::from_f64(0.068) + dx3 * T::from_f64(0.5),
            equity_conversion_share_chi: T::from_f64(0.45),
            write_down_loss_severity_lwd: T::from_f64(0.85),
            risk_free_rate_r: T::from_f64(0.038),
            horizon_years_t: T::from_f64(5.0),
        },
    );

    let pb_cdx = ql_credit::evaluate_pedersen_brigo_cds_index_option_fep_swaption(
        &ql_credit::PedersenBrigoCdsIndexOptionFepSpec {
            current_index_spread_s0: T::from_f64(0.0095) + dx0 * T::from_f64(0.1),
            strike_spread_k: T::from_f64(0.0108) + dx1 * T::from_f64(0.1),
            index_running_coupon_c: T::from_f64(0.0100),
            forward_rpv01_annuity_a0: T::from_f64(4.15) + x[2],
            spread_volatility_sigma_s: T::from_f64(0.48) + dx3,
            recovery_rate_r: T::from_f64(0.40),
            risk_free_rate_rf: T::from_f64(0.036),
            option_expiry_years_te: T::from_f64(0.50),
        },
    );

    let bjs_svj = ql_vol::evaluate_broadie_jain_sepp_svj_volatility_swap_convexity(
        &ql_vol::BroadieJainSeppSvjVolatilitySwapSpec {
            initial_variance_v0: T::from_f64(0.044) + dx0 * T::from_f64(0.2),
            long_run_variance_theta: T::from_f64(0.036) + dx1 * T::from_f64(0.2),
            mean_reversion_kappa: T::from_f64(2.10),
            vol_of_vol_xi: T::from_f64(0.45) + dx2,
            jump_intensity_lambda_j: T::from_f64(0.65) + dx3,
            jump_mean_mu_j: T::from_f64(-0.075),
            jump_std_sigma_j: T::from_f64(0.095),
            maturity_years_t: T::one(),
        },
    );

    let bcp_wwr = ql_xva::evaluate_brigo_capponi_pallavicini_cds_contagion_wwr_cva(
        &ql_xva::BrigoCapponiPallaviciniCdsContagionWwrSpec {
            counterparty_hazard_lambda_c: T::from_f64(0.022) + dx0 * T::from_f64(0.2),
            reference_hazard_lambda_r: T::from_f64(0.018) + dx1 * T::from_f64(0.2),
            reference_spread_vol_sigma_r: T::from_f64(0.52) + dx2,
            spread_correlation_rho_rc: T::from_f64(0.55),
            contagion_hazard_jump_eta: T::from_f64(0.65) + dx3,
            counterparty_lgd: T::from_f64(0.60),
            risk_free_rate_r: T::from_f64(0.035),
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let rss_store = ql_commodities::evaluate_routledge_seppi_spatt_competitive_storage_equilibrium(
        &ql_commodities::RoutledgeSeppiSpattCompetitiveStorageSpec {
            spot_price_s0: T::from_f64(78.0) + x[0],
            current_inventory_i0: T::from_f64(28.0) + x[1],
            critical_stockout_inventory_i_star: T::from_f64(22.0),
            stockout_convenience_spike_delta: T::from_f64(0.28) + dx2,
            storage_cost_rate_c: T::from_f64(0.075),
            base_spot_volatility_sigma: T::from_f64(0.24) + dx3,
            stockout_vol_amplification_beta: T::from_f64(0.85),
            maturity_years_t: T::one(),
        },
    );

    let pit_prdc = ql_fx::evaluate_piterbarg_prdc_fx_ir_hybrid_coupon_valuation(
        &ql_fx::PiterbargPrdcHybridSmileCouponSpec {
            spot_fx_s0: T::from_f64(104.0) + x[0],
            domestic_rate_rd: T::from_f64(0.008),
            foreign_rate_rf: T::from_f64(0.044) + dx1 * T::from_f64(0.2),
            foreign_coupon_gearing_gf: T::from_f64(0.12),
            domestic_coupon_strike_gd: T::from_f64(0.08),
            fx_spot_volatility_sigma_s: T::from_f64(0.115) + dx2,
            rate_diff_volatility_sigma_ir: T::from_f64(0.012),
            fx_ir_correlation_rho: T::from_f64(0.35) + dx3,
            maturity_years_t: T::from_f64(10.0),
        },
    );

    let bgk_bar = ql_exotics::evaluate_broadie_glasserman_kou_discrete_barrier_call(
        &ql_exotics::BroadieGlassermanKouDiscreteBarrierCallSpec {
            spot_price_s0: T::from_f64(100.0) + x[0],
            strike_price_k: T::from_f64(100.0) + x[1],
            lower_barrier_h: T::from_f64(88.0) + x[2],
            risk_free_rate_r: T::from_f64(0.045),
            volatility_sigma: T::from_f64(0.24) + dx3,
            maturity_years_t: T::one(),
            monitoring_intervals_m: T::from_f64(52.0),
        },
    );

    let bsv_ppp = ql_portfolio::evaluate_brandt_santa_clara_valkanov_parametric_portfolio_policy(
        &ql_portfolio::BrandtSantaClaraValkanovPppSpec {
            value_characteristic_mean_return: T::from_f64(0.045) + dx0,
            momentum_characteristic_mean_return: T::from_f64(0.062) + dx1,
            value_characteristic_variance: T::from_f64(0.018) + dx2 * T::from_f64(0.1),
            momentum_characteristic_variance: T::from_f64(0.024),
            value_momentum_covariance: T::from_f64(-0.008),
            benchmark_value_covariance: T::from_f64(0.002),
            benchmark_momentum_covariance: T::from_f64(-0.001),
            relative_risk_aversion_gamma: T::from_f64(5.0) + x[3] * T::from_f64(0.1),
        },
    );

    let gss_imp = ql_portfolio::evaluate_gatheral_schied_slynko_transient_impact_execution(
        &ql_portfolio::GatheralSchiedSlynkoTransientImpactSpec {
            order_size_shares_x0: T::from_f64(10.0) + x[0],
            transient_impact_coeff_eta: T::from_f64(0.085) + dx1,
            resilience_decay_rate_rho: T::from_f64(1.60) + dx2,
            permanent_impact_coeff_gamma: T::from_f64(0.025),
            price_volatility_sigma: T::from_f64(0.32) + dx3,
            risk_aversion_lambda: T::from_f64(0.15),
            execution_horizon_hours_t: T::from_f64(4.0),
        },
    );

    let bpq_harq = ql_dml::evaluate_corsi_bollerslev_patton_quaedvlieg_harq_volatility(
        &ql_dml::CorsiBollerslevPattonQuaedvliegHarqSpec {
            intercept_beta0: T::from_f64(0.000018),
            daily_persistence_beta_d: T::from_f64(0.42) + dx0,
            weekly_persistence_beta_w: T::from_f64(0.34) + dx1,
            monthly_persistence_beta_m: T::from_f64(0.20) + dx2,
            quarticity_attenuation_beta_q: T::from_f64(-0.16) + dx3,
            daily_realized_variance_rv_d: T::from_f64(0.00024),
            weekly_realized_variance_rv_w: T::from_f64(0.00018),
            monthly_realized_variance_rv_m: T::from_f64(0.00015),
            realized_quarticity_excess_rq: T::from_f64(0.65),
        },
    );

    let ll_cay = ql_models::evaluate_lettau_ludvigson_cay_conditional_equity_premium(
        &ql_models::LettauLudvigsonCayConditionalRiskPremiumSpec {
            log_consumption_c: T::from_f64(10.24) + dx0,
            log_asset_wealth_a: T::from_f64(10.05) + dx1,
            log_labor_income_y: T::from_f64(10.28),
            asset_wealth_cointegration_share_omega: T::from_f64(0.32),
            baseline_risk_aversion_gamma0: T::from_f64(12.0) + x[2],
            cay_conditioning_sensitivity_gamma1: T::from_f64(185.0),
            consumption_volatility_sigma_c: T::from_f64(0.018),
            equity_return_volatility_sigma_m: T::from_f64(0.165) + dx3,
        },
    );

    [
        lm_rfr.in_arrears_rfr_caplet_pv * T::from_f64(10.0),
        ps_coco.coco_at1_fair_price_pct * T::from_f64(0.1),
        pb_cdx.cds_index_payer_swaption_pv_pct * T::from_f64(10.0),
        bjs_svj.svj_fair_volatility_strike * T::from_f64(10.0),
        bcp_wwr.total_contagion_wwr_cva_pct * T::from_f64(10.0),
        rss_store.equilibrium_futures_price * T::from_f64(0.1),
        pit_prdc.cancelable_prdc_net_value,
        bgk_bar.discrete_bgk_down_and_out_call,
        bsv_ppp.certainty_equivalent_utility_gain_bps * T::from_f64(0.01),
        gss_imp.expected_implementation_shortfall_cost,
        bpq_harq.annualized_harq_volatility_forecast * T::from_f64(10.0),
        ll_cay.conditional_equity_risk_premium * T::from_f64(100.0),
    ]
}

def_dual4_benchmark! { [12] benchmark_lyashenko_mercurio_rfr_in_arrears_pennacchi_sundaresan_coco_at1_pedersen_brigo_cds_index_fep_broadie_jain_sepp_svj_volswap_brigo_capponi_pallavicini_contagion_wwr_routledge_seppi_spatt_storage_piterbarg_prdc_hybrid_broadie_glasserman_kou_discrete_barrier_brandt_santa_clara_valkanov_ppp_gatheral_schied_slynko_transient_impact_corsi_bpq_harq_lettau_ludvigson_cay => "75_lyashenko_mercurio_rfr_in_arrears_pennacchi_sundaresan_coco_at1_pedersen_brigo_cds_index_fep_broadie_jain_sepp_svj_volswap_brigo_capponi_pallavicini_contagion_wwr_routledge_seppi_spatt_storage_piterbarg_prdc_hybrid_broadie_glasserman_kou_discrete_barrier_brandt_santa_clara_valkanov_ppp_gatheral_schied_slynko_transient_impact_corsi_bpq_harq_lettau_ludvigson_cay", "Lyashenko-Mercurio-RFR / Pennacchi-Sundaresan-CoCo / Pedersen-Brigo-CDX-FEP / Broadie-Jain-Sepp-SVJ-VolSwap / Brigo-Capponi-Pallavicini-WWR / Routledge-Seppi-Spatt-Storage / Piterbarg-PRDC-Hybrid / Broadie-Glasserman-Kou-Barrier / Brandt-Santa-Clara-Valkanov-PPP / Gatheral-Schied-Slynko-Impact / Corsi-BPQ-HARQ / Lettau-Ludvigson-CAY AD", 1e-3, lyashenko_mercurio_rfr_in_arrears_pennacchi_sundaresan_coco_at1_pedersen_brigo_cds_index_fep_broadie_jain_sepp_svj_volswap_brigo_capponi_pallavicini_contagion_wwr_routledge_seppi_spatt_storage_piterbarg_prdc_hybrid_broadie_glasserman_kou_discrete_barrier_brandt_santa_clara_valkanov_ppp_gatheral_schied_slynko_transient_impact_corsi_bpq_harq_lettau_ludvigson_cay_workloads }

pub fn cieslak_povala_trend_inflation_cycle_gabaix_krishnamurthy_vigneron_mbs_oas_errais_giesecke_goldberg_hawkes_credit_martin_bondarenko_svix_lower_bound_crepey_bichuch_capponi_xva_bsde_trolle_schwartz_usv_commodity_ivashina_scharfstein_stein_cip_wilmott_windcliff_cliquet_skew_ledoit_wolf_nonlinear_shrinkage_adrian_brunnermeier_delta_covar_bollerslev_tauchen_zhou_vrp_campbell_vuolteenaho_bad_good_beta_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let dx0 = x[0] * T::from_f64(0.01);
    let dx1 = x[1] * T::from_f64(0.01);
    let dx2 = x[2] * T::from_f64(0.01);
    let dx3 = x[3] * T::from_f64(0.01);

    let cp_cycle = ql_curves::evaluate_cieslak_povala_trend_inflation_bond_cycle(
        &ql_curves::CieslakPovalaTrendInflationCycleSpec {
            short_rate_y1: T::from_f64(0.042) + dx0 * T::from_f64(0.2),
            intermediate_yield_y5: T::from_f64(0.046) + dx1 * T::from_f64(0.2),
            long_yield_y10: T::from_f64(0.049) + dx2 * T::from_f64(0.2),
            discounted_cpi_trend_tau: T::from_f64(0.026) + dx3 * T::from_f64(0.2),
            short_rate_inflation_loading_b1: T::from_f64(1.05),
            long_yield_inflation_loading_b10: T::from_f64(0.92),
            real_rate_cycle_return_loading_gamma_c: T::from_f64(0.28),
            short_rate_cycle_return_loading_gamma_1: T::from_f64(0.14),
        },
    );

    let gkv_mbs = ql_fixed_income::evaluate_gabaix_krishnamurthy_vigneron_mbs_intermediary_oas(
        &ql_fixed_income::GabaixKrishnamurthyVigneronMbsOasSpec {
            mortgage_coupon_wac: T::from_f64(0.055) + dx0 * T::from_f64(0.2),
            current_refi_rate_r: T::from_f64(0.050) + dx1 * T::from_f64(0.2),
            prepayment_s_curve_slope_beta: T::from_f64(25.0),
            rate_volatility_sigma_r: T::from_f64(0.012) + dx2 * T::from_f64(0.1),
            aggregate_mbs_outstanding_share_w: T::from_f64(0.65) + dx3,
            intermediary_risk_aversion_gamma: T::from_f64(18.0),
            pass_through_duration_d0: T::from_f64(5.4),
            liquidity_hedging_cost_lambda: T::from_f64(3.5),
        },
    );

    let egg_hawkes = ql_credit::evaluate_errais_giesecke_goldberg_hawkes_contagion_credit_loss(
        &ql_credit::ErraisGieseckeGoldbergHawkesCreditSpec {
            initial_default_intensity_lambda0: T::from_f64(0.035) + dx0 * T::from_f64(0.2),
            long_run_baseline_intensity_mu: T::from_f64(0.025) + dx1 * T::from_f64(0.2),
            mean_reversion_speed_kappa: T::from_f64(1.40),
            self_exciting_contagion_impact_delta: T::from_f64(0.95) + dx2,
            expected_loss_per_default_ell: T::from_f64(0.60) + dx3,
            horizon_years_t: T::from_f64(5.0),
            tranche_detachment_fraction_d: T::from_f64(0.12),
        },
    );

    let mb_svix = ql_vol::evaluate_martin_bondarenko_simple_variance_svix_lower_bound(
        &ql_vol::MartinBondarenkoSimpleVarianceSvixSpec {
            forward_price_f0: T::from_f64(4500.0) + x[0] * T::from_f64(10.0),
            risk_free_rate_r: T::from_f64(0.042),
            atm_volatility_sigma: T::from_f64(0.175) + dx1,
            downside_skew_slope_psi: T::from_f64(-0.18) + dx2,
            crash_jump_intensity_lambda: T::from_f64(0.45),
            crash_log_jump_mean_mu_j: T::from_f64(-0.14),
            relative_risk_aversion_gamma: T::from_f64(2.5) + x[3] * T::from_f64(0.2),
            horizon_years_t: T::from_f64(0.25),
        },
    );

    let cbc_bsde = ql_xva::evaluate_crepey_bichuch_capponi_nonlinear_xva_bsde(
        &ql_xva::CrepeyBichuchCapponiNonlinearXvaBsdeSpec {
            clean_derivative_mtm_v0: T::from_f64(12.5) + x[0],
            collateralization_fraction_alpha: T::from_f64(0.35) + dx1,
            unsecured_borrowing_spread_s_b: T::from_f64(0.0145) + dx2 * T::from_f64(0.2),
            unsecured_lending_spread_s_l: T::from_f64(0.0040),
            counterparty_default_spread_s_c: T::from_f64(0.0120) + dx3 * T::from_f64(0.2),
            hedger_default_spread_s_h: T::from_f64(0.0065),
            exposure_volatility_sigma_v: T::from_f64(8.5),
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let ts_usv = ql_commodities::evaluate_trolle_schwartz_unspanned_stochastic_volatility_commodity(
        &ql_commodities::TrolleSchwartzUnspannedStochasticVolatilitySpec {
            futures_price_f0: T::from_f64(76.0) + x[0],
            forward_cost_of_carry_y0: T::from_f64(-0.035) + dx1,
            carry_decay_kappa_y: T::from_f64(1.25),
            initial_stochastic_variance_v0: T::from_f64(0.095) + dx2,
            long_run_variance_theta_v: T::from_f64(0.080),
            variance_mean_reversion_kappa_v: T::from_f64(1.80),
            vol_of_vol_sigma_v: T::from_f64(0.42) + dx3,
            option_expiry_years_t: T::from_f64(0.50),
        },
    );

    let iss_cip = ql_fx::evaluate_ivashina_scharfstein_stein_dollar_funding_cip_basis(
        &ql_fx::IvashinaScharfsteinSteinDollarFundingCipSpec {
            direct_usd_commercial_paper_rate_r_usd: T::from_f64(0.052) + dx0 * T::from_f64(0.2),
            foreign_domestic_deposit_rate_r_for: T::from_f64(0.034) + dx1 * T::from_f64(0.2),
            wholesale_usd_deposit_outflow_shock_delta: T::from_f64(0.25) + dx2,
            dollar_loan_book_rigidity_theta: T::from_f64(0.55),
            fx_swap_dealer_balance_sheet_cost_eta: T::from_f64(0.018),
            spot_fx_s0: T::from_f64(1.08) + dx3,
            credit_worthiness_haircut_alpha: T::from_f64(0.012),
            tenor_years_t: T::from_f64(0.50),
        },
    );

    let ww_cliq = ql_exotics::evaluate_wilmott_windcliff_cliquet_forward_skew_valuation(
        &ql_exotics::WilmottWindcliffCliquetForwardSkewSpec {
            notional_amount: T::from_f64(100.0) + x[0],
            local_floor_f_loc: T::zero(),
            local_cap_c_loc: T::from_f64(0.08) + dx1 * T::from_f64(0.5),
            global_floor_f_glob: T::from_f64(0.16),
            risk_free_rate_r: T::from_f64(0.038),
            atm_reset_volatility_sigma: T::from_f64(0.20) + dx2,
            upper_cap_skew_slope_beta: T::from_f64(-0.35) + dx3,
            reset_periods_m: T::from_f64(5.0),
        },
    );

    let lw_nl = ql_portfolio::evaluate_ledoit_wolf_analytical_nonlinear_eigenvalue_shrinkage(
        &ql_portfolio::LedoitWolfNonlinearEigenvalueShrinkageSpec {
            sample_eigenvalue_lambda: T::from_f64(0.42) + dx0,
            concentration_ratio_c: T::from_f64(0.35) + dx1,
            bulk_spectral_mean_bar_lambda: T::one(),
            local_spectral_density_f: T::from_f64(0.68) + dx2,
            hilbert_transform_stieltjes_h: T::from_f64(0.45) + dx3,
            tail_regularization_weight_xi: T::from_f64(0.08),
        },
    );

    let ab_covar = ql_portfolio::evaluate_adrian_brunnermeier_systemic_delta_covar(
        &ql_portfolio::AdrianBrunnermeierSystemicCoVarSpec {
            institution_mean_loss_mu_i: T::from_f64(0.004),
            institution_volatility_sigma_i: T::from_f64(0.032) + dx0 * T::from_f64(0.5),
            system_mean_loss_mu_s: T::from_f64(0.003),
            system_volatility_sigma_s: T::from_f64(0.024) + dx1 * T::from_f64(0.5),
            normal_correlation_rho: T::from_f64(0.58),
            distress_quantile_slope_delta_beta: T::from_f64(0.22) + dx2,
            leverage_maturity_mismatch_m: T::from_f64(1.45) + dx3,
            tail_quantile_z_q: T::from_f64(2.3263),
        },
    );

    let btz_vrp = ql_dml::evaluate_bollerslev_tauchen_zhou_variance_risk_premium_predictability(
        &ql_dml::BollerslevTauchenZhouVarianceRiskPremiumSpec {
            model_free_implied_variance_iv: T::from_f64(0.042) + dx0 * T::from_f64(0.5),
            high_frequency_realized_variance_rv: T::from_f64(0.024) + dx1 * T::from_f64(0.5),
            variance_persistence_rho_v: T::from_f64(0.62),
            vol_of_vol_persistence_rho_q: T::from_f64(0.82) + dx2,
            vol_of_vol_shock_variance_varphi: T::from_f64(0.18),
            consumption_volatility_sensitivity_a_q: T::from_f64(2.40) + dx3,
            recursive_risk_aversion_gamma: T::from_f64(6.5),
            forecast_horizon_quarters_h: T::from_f64(2.0),
        },
    );

    let cv_beta = ql_models::evaluate_campbell_vuolteenaho_bad_beta_good_beta_icapm(
        &ql_models::CampbellVuolteenahoBadGoodBetaIcapmSpec {
            cash_flow_news_covariance_cov_cf: T::from_f64(0.0115) + dx0 * T::from_f64(0.2),
            discount_rate_news_covariance_cov_dr: T::from_f64(0.0145) + dx1 * T::from_f64(0.2),
            market_return_variance_var_m: T::from_f64(0.0250) + dx2 * T::from_f64(0.2),
            investor_relative_risk_aversion_gamma: T::from_f64(7.5) + x[3] * T::from_f64(0.2),
            log_linearization_discount_rho: T::from_f64(0.95),
            return_forecasting_var_persistence_phi: T::from_f64(0.88),
            idiosyncratic_alpha_adjustment_xi: T::from_f64(0.015),
        },
    );

    [
        cp_cycle.expected_10y_bond_excess_return * T::from_f64(100.0),
        gkv_mbs.equilibrium_mbs_total_oas_bps * T::from_f64(0.1),
        egg_hawkes.contagion_adjusted_tranche_risk_charge * T::from_f64(10.0),
        mb_svix.martin_generalized_equity_premium_bound * T::from_f64(10.0),
        cbc_bsde.nonlinear_bsde_total_xva,
        ts_usv.usv_atm_futures_option_value,
        iss_cip.segmented_fx_forward_rate * T::from_f64(10.0),
        ww_cliq.cliquet_forward_skew_fair_value * T::from_f64(0.1),
        lw_nl.nonlinear_shrunk_eigenvalue * T::from_f64(10.0),
        ab_covar.system_covar_in_distress * T::from_f64(100.0),
        btz_vrp.predicted_annualized_excess_return * T::from_f64(10.0),
        cv_beta.icapm_two_beta_required_risk_premium * T::from_f64(100.0),
    ]
}

def_dual4_benchmark! { [12] benchmark_cieslak_povala_trend_inflation_cycle_gabaix_krishnamurthy_vigneron_mbs_oas_errais_giesecke_goldberg_hawkes_credit_martin_bondarenko_svix_lower_bound_crepey_bichuch_capponi_xva_bsde_trolle_schwartz_usv_commodity_ivashina_scharfstein_stein_cip_wilmott_windcliff_cliquet_skew_ledoit_wolf_nonlinear_shrinkage_adrian_brunnermeier_delta_covar_bollerslev_tauchen_zhou_vrp_campbell_vuolteenaho_bad_good_beta => "76_cieslak_povala_trend_inflation_cycle_gabaix_krishnamurthy_vigneron_mbs_oas_errais_giesecke_goldberg_hawkes_credit_martin_bondarenko_svix_lower_bound_crepey_bichuch_capponi_xva_bsde_trolle_schwartz_usv_commodity_ivashina_scharfstein_stein_cip_wilmott_windcliff_cliquet_skew_ledoit_wolf_nonlinear_shrinkage_adrian_brunnermeier_delta_covar_bollerslev_tauchen_zhou_vrp_campbell_vuolteenaho_bad_good_beta", "Cieslak-Povala-Cycle / Gabaix-Krishnamurthy-Vigneron-MBS / Errais-Giesecke-Goldberg-Hawkes / Martin-Bondarenko-SVIX / Crepey-Bichuch-Capponi-BSDE / Trolle-Schwartz-USV / Ivashina-Scharfstein-Stein-CIP / Wilmott-Windcliff-Cliquet / Ledoit-Wolf-Nonlinear-Shrinkage / Adrian-Brunnermeier-CoVaR / Bollerslev-Tauchen-Zhou-VRP / Campbell-Vuolteenaho-Beta AD", 1e-3, cieslak_povala_trend_inflation_cycle_gabaix_krishnamurthy_vigneron_mbs_oas_errais_giesecke_goldberg_hawkes_credit_martin_bondarenko_svix_lower_bound_crepey_bichuch_capponi_xva_bsde_trolle_schwartz_usv_commodity_ivashina_scharfstein_stein_cip_wilmott_windcliff_cliquet_skew_ledoit_wolf_nonlinear_shrinkage_adrian_brunnermeier_delta_covar_bollerslev_tauchen_zhou_vrp_campbell_vuolteenaho_bad_good_beta_workloads }

pub fn bianchetti_mercurio_multi_curve_fra_quanto_acharya_amihud_bharath_liquidity_stress_brigo_alfonsi_correlated_cir_cds_fukasawa_asymptotic_skew_varswap_andersen_duffie_song_debt_overhang_fva_pirrong_structural_inventory_spread_lipton_castagna_fx_dnt_vanna_volga_linetsky_step_barrier_koijen_yogo_demand_system_kyle_obizhaeva_invariance_gu_kelly_xiu_oos_r2_drechsler_savov_schnabl_deposit_channel_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let dx0 = x[0] * T::from_f64(0.01);
    let dx1 = x[1] * T::from_f64(0.01);
    let dx2 = x[2] * T::from_f64(0.01);
    let dx3 = x[3] * T::from_f64(0.01);

    let bm_fra = ql_curves::evaluate_bianchetti_mercurio_multi_curve_fra_quanto_convexity(
        &ql_curves::BianchettiMercurioMultiCurveFraQuantoSpec {
            ois_forward_rate_f_d: T::from_f64(0.038) + dx0 * T::from_f64(0.2),
            ibor_funding_spread_s0: T::from_f64(0.0045) + dx1 * T::from_f64(0.1),
            fixed_fra_rate_k: T::from_f64(0.040) + dx2 * T::from_f64(0.2),
            ois_forward_volatility_sigma_d: T::from_f64(0.22),
            spread_volatility_sigma_s: T::from_f64(0.35) + dx3,
            ois_spread_correlation_rho: T::from_f64(-0.25),
            fixing_time_years_t1: T::from_f64(1.5),
            accrual_fraction_tau: T::from_f64(0.50),
        },
    );

    let aab_liq = ql_fixed_income::evaluate_acharya_amihud_bharath_liquidity_stress_bond_spread(
        &ql_fixed_income::AcharyaAmihudBharathLiquidityStressBondSpec {
            structural_default_spread_s_def: T::from_f64(0.018) + dx0 * T::from_f64(0.2),
            bond_illiquidity_level_illiq: T::from_f64(0.012) + dx1 * T::from_f64(0.2),
            normal_regime_liquidity_beta_1: T::from_f64(0.25),
            stress_regime_liquidity_beta_2: T::from_f64(0.85) + dx2,
            stress_regime_probability_pi_s: T::from_f64(0.30) + dx3,
            market_illiquidity_risk_price_lambda_l: T::from_f64(0.015),
            flight_to_quality_treasury_wedge_psi: T::from_f64(0.004),
            modified_duration_d: T::from_f64(6.2),
        },
    );

    let ba_cds = ql_credit::evaluate_brigo_alfonsi_correlated_cir_stochastic_intensity_cds(
        &ql_credit::BrigoAlfonsiCorrelatedCirCdsSpec {
            initial_short_rate_r0: T::from_f64(0.036) + dx0 * T::from_f64(0.2),
            initial_default_intensity_lambda0: T::from_f64(0.022) + dx1 * T::from_f64(0.2),
            intensity_mean_reversion_kappa: T::from_f64(0.65),
            intensity_long_run_theta: T::from_f64(0.028) + dx2 * T::from_f64(0.2),
            intensity_volatility_sigma_lambda: T::from_f64(0.18),
            rate_volatility_sigma_r: T::from_f64(0.08),
            rate_intensity_correlation_rho: T::from_f64(-0.35) + dx3,
            loss_given_default_lgd: T::from_f64(0.60),
        },
    );

    let fuk_skew = ql_vol::evaluate_fukasawa_asymptotic_moneyness_skew_varswap(
        &ql_vol::FukasawaAsymptoticImpliedSkewVarswapSpec {
            atm_implied_volatility_sigma0: T::from_f64(0.20) + dx0,
            standardized_moneyness_skew_a1: T::from_f64(-0.035) + dx1 * T::from_f64(0.5),
            standardized_moneyness_curvature_a2: T::from_f64(0.018) + dx2 * T::from_f64(0.5),
            third_order_wing_asymmetry_a3: T::from_f64(-0.006),
            risk_free_rate_r: T::from_f64(0.040),
            maturity_years_t: T::from_f64(0.50) + dx3,
            target_standardized_moneyness_z: T::from_f64(-1.25),
        },
    );

    let ads_fva = ql_xva::evaluate_andersen_duffie_song_debt_overhang_fva(
        &ql_xva::AndersenDuffieSongShareholderFvaOverhangSpec {
            uncollateralized_funding_need_phi: T::from_f64(100.0) + x[0],
            dealer_credit_spread_s_d: T::from_f64(0.0125) + dx1 * T::from_f64(0.2),
            upfront_marginal_debt_issuance_share_q: T::from_f64(0.80) + dx2,
            existing_creditor_recovery_dilution_alpha: T::from_f64(0.25) + dx3,
            asset_swap_covariance_beta_v: T::from_f64(0.08),
            risk_free_rate_r: T::from_f64(0.038),
            marginal_capital_return_hurdle_eta: T::from_f64(0.018),
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let pir_sprd = ql_commodities::evaluate_pirrong_structural_inventory_skew_spread_option(
        &ql_commodities::PirrongStructuralInventorySkewSpreadSpec {
            prompt_futures_f1: T::from_f64(82.0) + x[0],
            deferred_futures_f2: T::from_f64(79.5) + x[1],
            spread_strike_k: T::from_f64(2.0),
            normalized_inventory_scarcity_z_inv: T::from_f64(1.15) + dx2,
            baseline_prompt_vol_sigma1: T::from_f64(0.28) + dx3,
            deferred_vol_sigma2: T::from_f64(0.22),
            baseline_correlation_rho0: T::from_f64(0.92),
            scarcity_decorrelation_sensitivity_psi: T::from_f64(0.18),
        },
    );

    let lc_dnt = ql_fx::evaluate_lipton_castagna_fx_double_no_touch_vanna_volga(
        &ql_fx::LiptonCastagnaFxDoubleNoTouchVannaVolgaSpec {
            spot_fx_s0: T::from_f64(1.092) + dx0 * T::from_f64(0.5),
            lower_barrier_l: T::from_f64(1.030) + dx1 * T::from_f64(0.5),
            upper_barrier_u: T::from_f64(1.150),
            domestic_rate_rd: T::from_f64(0.048),
            foreign_rate_rf: T::from_f64(0.032),
            atm_volatility_sigma: T::from_f64(0.088) + dx2 * T::from_f64(0.5),
            risk_reversal_25d_rr: T::from_f64(-0.012),
            butterfly_25d_bf: T::from_f64(0.0045) + dx3 * T::from_f64(0.2),
        },
    );

    let lin_step = ql_exotics::evaluate_linetsky_occupation_time_step_barrier_option(
        &ql_exotics::LinetskyStepBarrierOccupationSpec {
            spot_price_s0: T::from_f64(100.0) + x[0],
            strike_price_k: T::from_f64(100.0) + x[1],
            lower_step_barrier_h: T::from_f64(88.0) + x[2],
            risk_free_rate_r: T::from_f64(0.042),
            volatility_sigma: T::from_f64(0.24),
            occupation_killing_rate_rho: T::from_f64(8.0) + x[3],
            maturity_years_t: T::one(),
        },
    );

    let ky_dem = ql_portfolio::evaluate_koijen_yogo_characteristic_demand_system_elasticity(
        &ql_portfolio::KoijenYogoDemandSystemAssetPricingSpec {
            log_market_to_book_me_be: T::from_f64(0.65) + dx0,
            beta_loading_beta_m: T::from_f64(1.05),
            profitability_characteristic_prof: T::from_f64(0.32) + dx1,
            institutional_price_elasticity_coeff_beta0: T::from_f64(-0.45) + dx2,
            characteristic_tilt_strength_beta_x: T::from_f64(1.20),
            outside_asset_portfolio_weight_w0: T::from_f64(0.22),
            active_institutional_aum_share_theta: T::from_f64(0.68),
            inelastic_passive_flow_shock_f: T::from_f64(0.025) + dx3 * T::from_f64(0.5),
        },
    );

    let ko_inv = ql_portfolio::evaluate_kyle_obizhaeva_microstructure_invariance_execution(
        &ql_portfolio::KyleObizhaevaMicrostructureInvarianceSpec {
            order_size_shares_q: T::from_f64(25_000.0) + x[0] * T::from_f64(100.0),
            daily_trading_volume_v: T::from_f64(1_200_000.0),
            stock_price_p: T::from_f64(85.0) + x[1],
            daily_return_volatility_sigma: T::from_f64(0.018) + dx2 * T::from_f64(0.2),
            invariance_dollar_bet_var_i_star: T::from_f64(25_000.0),
            linear_impact_calibration_c_lambda: T::from_f64(0.32) + dx3,
            bid_ask_spread_calibration_c_s: T::from_f64(0.08),
        },
    );

    let gkx_r2 = ql_dml::evaluate_gu_kelly_xiu_nonlinear_characteristic_oos_r2(
        &ql_dml::GuKellyXiuPredictiveOosR2InteractionSpec {
            momentum_signal_z_mom: T::from_f64(0.75) + dx0,
            value_signal_z_val: T::from_f64(0.55) + dx1,
            macro_equity_premium_spread_x_m: T::from_f64(0.028) + dx2 * T::from_f64(0.5),
            linear_feature_weight_w1: T::from_f64(0.42),
            nonlinear_interaction_weight_w12: T::from_f64(0.35) + dx3,
            l2_ridge_penalization_lambda: T::from_f64(0.15),
            realized_excess_return_r_next: T::from_f64(0.019),
            cross_sectional_return_dispersion_s2: T::from_f64(0.0085),
        },
    );

    let dss_dep = ql_models::evaluate_drechsler_savov_schnabl_deposit_channel_liquidity_premium(
        &ql_models::DrechslerSavovSchnablDepositChannelSpec {
            fed_funds_policy_rate_f: T::from_f64(0.0525) + dx0 * T::from_f64(0.2),
            bank_branch_herfindahl_hhi: T::from_f64(0.24) + dx1,
            household_cash_substitution_elasticity_eps: T::from_f64(0.55) + dx2,
            bank_liquidity_management_cost_c: T::from_f64(0.0045),
            wholesale_funding_sensitivity_delta: T::from_f64(0.35),
            loan_illiquidity_spread_alpha: T::from_f64(1.80),
            aggregate_liquidity_demand_kappa: T::from_f64(1.25),
            policy_rate_hike_shock_df: T::from_f64(0.010) + dx3 * T::from_f64(0.2),
        },
    );

    [
        bm_fra.multi_curve_payer_fra_pv * T::from_f64(1000.0),
        aab_liq.stress_adjusted_corporate_bond_spread * T::from_f64(100.0),
        ba_cds.correlated_ssrd_par_cds_spread_bps * T::from_f64(0.01),
        fuk_skew.fukasawa_variance_swap_fair_strike * T::from_f64(100.0),
        ads_fva.shareholder_indifference_fva,
        pir_sprd.pirrong_calendar_spread_call_value,
        lc_dnt.vanna_volga_dnt_fair_value * T::from_f64(10.0),
        lin_step.step_barrier_down_and_out_call,
        ky_dem.equilibrium_log_price_impact * T::from_f64(100.0),
        ko_inv.invariance_total_dollar_execution_cost * T::from_f64(1e-3),
        gkx_r2.out_of_sample_predictive_r2 * T::from_f64(10.0),
        dss_dep.equilibrium_liquidity_premium_wedge * T::from_f64(100.0),
    ]
}

def_dual4_benchmark! { [12] benchmark_bianchetti_mercurio_multi_curve_fra_quanto_acharya_amihud_bharath_liquidity_stress_brigo_alfonsi_correlated_cir_cds_fukasawa_asymptotic_skew_varswap_andersen_duffie_song_debt_overhang_fva_pirrong_structural_inventory_spread_lipton_castagna_fx_dnt_vanna_volga_linetsky_step_barrier_koijen_yogo_demand_system_kyle_obizhaeva_invariance_gu_kelly_xiu_oos_r2_drechsler_savov_schnabl_deposit_channel => "77_bianchetti_mercurio_multi_curve_fra_quanto_acharya_amihud_bharath_liquidity_stress_brigo_alfonsi_correlated_cir_cds_fukasawa_asymptotic_skew_varswap_andersen_duffie_song_debt_overhang_fva_pirrong_structural_inventory_spread_lipton_castagna_fx_dnt_vanna_volga_linetsky_step_barrier_koijen_yogo_demand_system_kyle_obizhaeva_invariance_gu_kelly_xiu_oos_r2_drechsler_savov_schnabl_deposit_channel", "Bianchetti-Mercurio-FRA-Quanto / Acharya-Amihud-Bharath-Liq / Brigo-Alfonsi-SSRD-CDS / Fukasawa-Skew-VarSwap / Andersen-Duffie-Song-FVA / Pirrong-Inventory-Spread / Lipton-Castagna-FX-DNT / Linetsky-Step-Barrier / Koijen-Yogo-Demand-System / Kyle-Obizhaeva-Invariance / Gu-Kelly-Xiu-OOS-R2 / Drechsler-Savov-Schnabl-Deposit AD", 1e-3, bianchetti_mercurio_multi_curve_fra_quanto_acharya_amihud_bharath_liquidity_stress_brigo_alfonsi_correlated_cir_cds_fukasawa_asymptotic_skew_varswap_andersen_duffie_song_debt_overhang_fva_pirrong_structural_inventory_spread_lipton_castagna_fx_dnt_vanna_volga_linetsky_step_barrier_koijen_yogo_demand_system_kyle_obizhaeva_invariance_gu_kelly_xiu_oos_r2_drechsler_savov_schnabl_deposit_channel_workloads }

pub fn hanson_stein_greenwood_vayanos_duration_supply_fleckenstein_longstaff_lustig_tips_puzzle_collin_dufresne_goldstein_yang_super_senior_cdo_todorov_option_spot_volatility_albanese_caenazzo_crepey_bilateral_kva_acharya_lochstoer_ramadorai_hedging_pressure_brunnermeier_nagel_pedersen_fx_crash_broadie_yamamoto_fgt_asian_kelly_pruitt_su_ipca_brownlees_engle_srisk_andersen_bollerslev_diebold_labys_arfima_farhi_gabaix_disaster_fx_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let dx0 = x[0] * T::from_f64(0.01);
    let dx1 = x[1] * T::from_f64(0.01);
    let dx2 = x[2] * T::from_f64(0.01);
    let dx3 = x[3] * T::from_f64(0.01);

    let hs_dur = ql_curves::evaluate_hanson_stein_greenwood_vayanos_duration_term_premium(
        &ql_curves::HansonSteinGreenwoodVayanosDurationSupplySpec {
            short_real_rate_r1: T::from_f64(0.018) + dx0 * T::from_f64(0.2),
            expected_future_short_rate_er2: T::from_f64(0.020) + dx1 * T::from_f64(0.2),
            net_duration_supply_s: T::from_f64(4.5) + x[2],
            mbs_convexity_supply_shock_m: T::from_f64(0.85) + dx3 * T::from_f64(5.0),
            arbitrageur_risk_aversion_gamma: T::from_f64(22.0),
            short_rate_volatility_sigma_r: T::from_f64(0.014),
            yield_oriented_investor_share_alpha: T::from_f64(0.45),
            reaching_for_yield_sensitivity_theta: T::from_f64(18.0),
        },
    );

    let fll_tips = ql_fixed_income::evaluate_fleckenstein_longstaff_lustig_tips_treasury_puzzle(
        &ql_fixed_income::FleckensteinLongstaffLustigTipsTreasuryPuzzleSpec {
            nominal_treasury_yield_y_nom: T::from_f64(0.042) + dx0 * T::from_f64(0.2),
            tips_real_yield_y_tips: T::from_f64(0.021) + dx1 * T::from_f64(0.2),
            zero_coupon_inflation_swap_rate_s_cpi: T::from_f64(0.024) + dx2 * T::from_f64(0.2),
            tips_deflation_floor_strike_k_floor: T::zero(),
            cpi_inflation_volatility_sigma_pi: T::from_f64(0.015) + dx3 * T::from_f64(0.2),
            repo_specialness_differential_delta_repo: T::from_f64(0.0012),
            dealer_balance_sheet_leverage_cost_eta: T::from_f64(0.35),
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let cdgy_cdo = ql_credit::evaluate_collin_dufresne_goldstein_yang_super_senior_cdo(
        &ql_credit::CollinDufresneGoldsteinYangSuperSeniorCdoSpec {
            idiosyncratic_hazard_rate_lambda_i: T::from_f64(0.015) + dx0 * T::from_f64(0.2),
            catastrophic_macro_jump_intensity_lambda_m: T::from_f64(0.018) + dx1 * T::from_f64(0.2),
            macro_crisis_conditional_default_prob_p_m: T::from_f64(0.36) + dx2,
            loss_given_default_lgd: T::from_f64(0.60),
            super_senior_attachment_a: T::from_f64(0.15),
            super_senior_detachment_d: T::from_f64(0.30),
            risk_free_rate_r: T::from_f64(0.036) + dx3 * T::from_f64(0.2),
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let tod_vol = ql_vol::evaluate_todorov_characteristic_option_spot_volatility(
        &ql_vol::TodorovOptionImpliedSpotVolatilityJumpSpec {
            short_tenor_years_tau: T::from_f64(0.020) + dx0 * T::from_f64(0.1),
            characteristic_wavenumber_u: T::from_f64(2.5) + dx1,
            empirical_log_characteristic_modulus_l_u: T::from_f64(0.125) + dx2,
            high_frequency_wavenumber_ratio_k: T::from_f64(1.6),
            jump_activity_blumenthal_getoor_beta: T::from_f64(1.25),
            tail_jump_intensity_scale_c_j: T::from_f64(0.035) + dx3 * T::from_f64(0.5),
            risk_free_rate_r: T::from_f64(0.040),
        },
    );

    let acc_kva = ql_xva::evaluate_albanese_caenazzo_crepey_bilateral_kva_mva(
        &ql_xva::AlbaneseCaenazzoCrepeyBilateralKvaMvaSpec {
            regulatory_capital_ead: T::from_f64(120.0) + x[0],
            counterparty_risk_weight_rw: T::from_f64(0.08) + dx1 * T::from_f64(0.5),
            cva_capital_charge_k_cva: T::from_f64(3.5) + x[2],
            shareholder_hurdle_rate_h: T::from_f64(0.105),
            initial_margin_posted_im0: T::from_f64(45.0) + x[3],
            im_funding_spread_s_im: T::from_f64(0.0085),
            capital_decay_rate_lambda_k: T::from_f64(0.18),
            horizon_years_t: T::from_f64(7.0),
        },
    );

    let alr_hp = ql_commodities::evaluate_acharya_lochstoer_ramadorai_commodity_hedging_pressure(
        &ql_commodities::AcharyaLochstoerRamadoraiHedgingPressureSpec {
            expected_future_spot_e_s1: T::from_f64(80.0) + x[0],
            spot_price_volatility_sigma_s: T::from_f64(14.0) + x[1],
            producer_default_prob_zm_score: T::from_f64(0.45) + dx2,
            producer_inventory_endowment_q_p: T::from_f64(2.5),
            producer_distress_aversion_gamma_p: T::from_f64(1.8),
            speculator_capital_risk_aversion_gamma_s: T::from_f64(0.65),
            speculator_wealth_constraint_tightness_w: T::from_f64(0.55) + dx3,
            risk_free_rate_r: T::from_f64(0.038),
        },
    );

    let bnp_fx = ql_fx::evaluate_brunnermeier_nagel_pedersen_fx_carry_crash_skew(
        &ql_fx::BrunnermeierNagelPedersenFxCarryCrashSpec {
            interest_rate_differential_idiff: T::from_f64(0.045) + dx0 * T::from_f64(0.5),
            speculator_carry_position_size_x: T::from_f64(1.40) + dx1,
            funding_liquidity_ted_spread_s_ted: T::from_f64(0.018) + dx2 * T::from_f64(0.2),
            margin_spiral_amplification_phi: T::from_f64(4.5),
            baseline_fx_volatility_sigma_fx: T::from_f64(0.115) + dx3,
            crash_arrival_sensitivity_kappa: T::from_f64(2.2),
            risk_reversal_put_skew_cost_c_rr: T::from_f64(0.35),
            horizon_years_t: T::from_f64(0.50),
        },
    );

    let by_asian = ql_exotics::evaluate_broadie_yamamoto_fast_gauss_discrete_asian_option(
        &ql_exotics::BroadieYamamotoFastGaussDiscreteAsianSpec {
            spot_price_s0: T::from_f64(100.0) + x[0],
            strike_price_k: T::from_f64(100.0) + x[1],
            risk_free_rate_r: T::from_f64(0.045) + dx2 * T::from_f64(0.2),
            dividend_yield_q: T::from_f64(0.015),
            volatility_sigma: T::from_f64(0.22) + dx3,
            discrete_fixings_m: T::from_f64(12.0),
            maturity_years_t: T::one(),
        },
    );

    let kps_ipca = ql_portfolio::evaluate_kelly_pruitt_su_instrumented_pca_dynamic_beta(
        &ql_portfolio::KellyPruittSuInstrumentedPcaDynamicBetaSpec {
            characteristic_value_z1: T::from_f64(0.65) + dx0,
            characteristic_momentum_z2: T::from_f64(0.80) + dx1,
            characteristic_investment_z3: T::from_f64(0.40) + dx2,
            gamma_beta_loading_1: T::from_f64(0.55),
            gamma_beta_loading_2: T::from_f64(0.72),
            gamma_alpha_anomaly_intercept: T::from_f64(0.015),
            latent_factor_realized_return_f: T::from_f64(0.068) + dx3,
            cross_sectional_idiosyncratic_var_sigma2: T::from_f64(0.042),
        },
    );

    let be_srisk = ql_portfolio::evaluate_brownlees_engle_srisk_capital_shortfall(
        &ql_portfolio::BrownleesEngleSystemicSriskCapitalShortfallSpec {
            book_value_of_debt_d: T::from_f64(950.0) + x[0],
            market_value_of_equity_w: T::from_f64(85.0) + x[1],
            prudential_capital_ratio_k: T::from_f64(0.08),
            dynamic_conditional_beta_rho: T::from_f64(1.35) + dx2,
            systemic_crisis_market_decline_c: T::from_f64(0.40) + dx3,
            idiosyncratic_tail_amplification_theta: T::from_f64(0.18),
            funding_run_haircut_psi: T::from_f64(0.05),
        },
    );

    let abdl_rv = ql_dml::evaluate_andersen_bollerslev_diebold_labys_fractional_rv(
        &ql_dml::AndersenBollerslevDieboldLabysArfimaRvSpec {
            current_realized_variance_rv0: T::from_f64(0.00022) + dx0 * T::from_f64(1e-4),
            lag1_realized_variance_rv1: T::from_f64(0.00018) + dx1 * T::from_f64(1e-4),
            long_run_mean_log_rv_mu: T::from_f64(-8.85),
            fractional_differencing_d: T::from_f64(0.40) + dx2,
            short_run_ar1_phi: T::from_f64(0.18) + dx3,
            log_rv_innovation_std_sigma_u: T::from_f64(0.32),
            forecast_horizon_days_h: T::from_f64(5.0),
        },
    );

    let fg_uip = ql_models::evaluate_farhi_gabaix_rare_disaster_exchange_rate_uip(
        &ql_models::FarhiGabaixRareDisasterExchangeRatePuzzleSpec {
            global_disaster_probability_p: T::from_f64(0.036) + dx0 * T::from_f64(0.2),
            world_disaster_recovery_b_star: T::from_f64(2.40) + dx1,
            home_country_resilience_h: T::from_f64(0.15) + dx2,
            foreign_country_resilience_h_star: T::from_f64(0.45) + dx3,
            resilience_mean_reversion_phi_h: T::from_f64(0.18),
            domestic_productivity_growth_g: T::from_f64(0.018),
            real_discount_rate_r_bar: T::from_f64(0.040),
        },
    );

    [
        hs_dur.equilibrium_long_real_yield * T::from_f64(100.0),
        fll_tips.tips_treasury_arbitrage_wedge_per_100,
        cdgy_cdo.super_senior_tranche_par_spread_bps * T::from_f64(0.01),
        tod_vol.jump_robust_spot_volatility * T::from_f64(10.0),
        acc_kva.total_bilateral_kva_plus_mva,
        alr_hp.equilibrium_futures_price * T::from_f64(0.1),
        bnp_fx.crash_adjusted_expected_carry_return * T::from_f64(100.0),
        by_asian.fast_gauss_discrete_asian_call,
        kps_ipca.ipca_precision_weighted_expected_return * T::from_f64(100.0),
        be_srisk.conditional_capital_shortfall_srisk * T::from_f64(0.1),
        abdl_rv.annualized_arfima_volatility_forecast * T::from_f64(10.0),
        fg_uip.expected_disaster_fx_carry_excess_return * T::from_f64(100.0),
    ]
}

def_dual4_benchmark! { [12] benchmark_hanson_stein_greenwood_vayanos_duration_supply_fleckenstein_longstaff_lustig_tips_puzzle_collin_dufresne_goldstein_yang_super_senior_cdo_todorov_option_spot_volatility_albanese_caenazzo_crepey_bilateral_kva_acharya_lochstoer_ramadorai_hedging_pressure_brunnermeier_nagel_pedersen_fx_crash_broadie_yamamoto_fgt_asian_kelly_pruitt_su_ipca_brownlees_engle_srisk_andersen_bollerslev_diebold_labys_arfima_farhi_gabaix_disaster_fx => "78_hanson_stein_greenwood_vayanos_duration_supply_fleckenstein_longstaff_lustig_tips_puzzle_collin_dufresne_goldstein_yang_super_senior_cdo_todorov_option_spot_volatility_albanese_caenazzo_crepey_bilateral_kva_acharya_lochstoer_ramadorai_hedging_pressure_brunnermeier_nagel_pedersen_fx_crash_broadie_yamamoto_fgt_asian_kelly_pruitt_su_ipca_brownlees_engle_srisk_andersen_bollerslev_diebold_labys_arfima_farhi_gabaix_disaster_fx", "Hanson-Stein-Duration / Fleckenstein-Longstaff-Lustig-TIPS / Collin-Dufresne-Goldstein-Yang-CDO / Todorov-Spot-Vol / Albanese-Caenazzo-Crepey-KVA / Acharya-Lochstoer-Ramadorai-Hedging / Brunnermeier-Nagel-Pedersen-FX / Broadie-Yamamoto-FGT-Asian / Kelly-Pruitt-Su-IPCA / Brownlees-Engle-SRISK / ABDL-ARFIMA-RV / Farhi-Gabaix-Disaster-FX AD", 1e-3, hanson_stein_greenwood_vayanos_duration_supply_fleckenstein_longstaff_lustig_tips_puzzle_collin_dufresne_goldstein_yang_super_senior_cdo_todorov_option_spot_volatility_albanese_caenazzo_crepey_bilateral_kva_acharya_lochstoer_ramadorai_hedging_pressure_brunnermeier_nagel_pedersen_fx_crash_broadie_yamamoto_fgt_asian_kelly_pruitt_su_ipca_brownlees_engle_srisk_andersen_bollerslev_diebold_labys_arfima_farhi_gabaix_disaster_fx_workloads }

#[inline(always)]
pub fn klingler_syrstad_sofr_repo_spike_longstaff_mithal_neis_cds_bond_basis_pan_singleton_sovereign_cds_medvedev_scaillet_short_maturity_smile_duffie_zhu_ccp_netting_gorton_hayashi_rouwenhorst_inventory_basis_della_corte_ramadorai_sarno_fx_vrp_pelsser_laplace_double_barrier_moreira_muir_volatility_managed_budish_cramton_shim_fba_ait_sahalia_mykland_zhang_tsrv_gertler_karadi_credit_policy_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let dx0 = x[0] * T::from_f64(0.01);
    let dx1 = x[1] * T::from_f64(0.01);
    let dx2 = x[2] * T::from_f64(0.01);
    let dx3 = x[3] * T::from_f64(0.01);

    let ks_sofr = ql_curves::evaluate_klingler_syrstad_sofr_repo_balance_sheet_spike(
        &ql_curves::KlinglerSyrstadSofrRepoSpecialnessSpikeSpec {
            ois_policy_rate_r_ois: T::from_f64(0.048) + dx0 * T::from_f64(0.2),
            treasury_collateral_specialness_s_spec: T::from_f64(0.0018) + dx1 * T::from_f64(0.05),
            dealer_treasury_inventory_congestion_q: T::from_f64(0.65) + dx2,
            quarter_end_balance_sheet_spike_a_qe: T::from_f64(0.0085) + dx3 * T::from_f64(0.1),
            reporting_date_weight_omega_qe: T::from_f64(0.08),
            bank_credit_sensitive_spread_s_cr: T::from_f64(0.0032),
            repo_rate_volatility_sigma_repo: T::from_f64(0.012),
            tenor_years_tau: T::from_f64(0.25),
        },
    );

    let lmn_basis = ql_fixed_income::evaluate_longstaff_mithal_neis_cds_bond_liquidity_basis(
        &ql_fixed_income::LongstaffMithalNeisCdsBondLiquidityBasisSpec {
            corporate_bond_yield_y_corp: T::from_f64(0.058) + dx0 * T::from_f64(0.2),
            treasury_benchmark_yield_y_tsy: T::from_f64(0.040) + dx1 * T::from_f64(0.2),
            cds_default_spread_s_cds: T::from_f64(0.0115) + dx2 * T::from_f64(0.1),
            corporate_coupon_rate_c: T::from_f64(0.055),
            state_tax_differential_tau: T::from_f64(0.065),
            bond_bid_ask_spread_s_ba: T::from_f64(0.0048) + dx3 * T::from_f64(0.1),
            issue_turnover_liquidity_factor_l: T::from_f64(1.25),
            modified_duration_d: T::from_f64(6.0),
        },
    );

    let ps_sov = ql_credit::evaluate_pan_singleton_sovereign_cds_distress_risk_premium(
        &ql_credit::PanSingletonSovereignCdsDistressRiskSpec {
            physical_hazard_rate_lambda0_p: T::from_f64(0.018) + dx0 * T::from_f64(0.2),
            physical_mean_reversion_kappa_p: T::from_f64(0.55) + dx1,
            log_intensity_volatility_sigma: T::from_f64(0.42) + dx2,
            distress_risk_price_eta: T::from_f64(0.45) + dx3,
            risk_neutral_loss_given_default_lgd: T::from_f64(0.75),
            short_cds_tenor_t1: T::one(),
            long_cds_tenor_t2: T::from_f64(5.0),
            risk_free_rate_r: T::from_f64(0.038),
        },
    );

    let ms_smile = ql_vol::evaluate_medvedev_scaillet_short_maturity_smile_expansion(
        &ql_vol::MedvedevScailletShortMaturitySmileExpansionSpec {
            spot_volatility_sigma0: T::from_f64(0.21) + dx0,
            vol_of_vol_nu: T::from_f64(0.55) + dx1,
            spot_vol_correlation_rho: T::from_f64(-0.68) + dx2,
            volatility_drift_mu_v: T::from_f64(0.015),
            normalized_moneyness_theta: T::from_f64(-1.20) + dx3,
            maturity_years_tau: T::from_f64(0.25),
            risk_free_rate_r: T::from_f64(0.045),
            dividend_yield_q: T::from_f64(0.015),
        },
    );

    let dz_ccp = ql_xva::evaluate_duffie_zhu_central_clearing_netting_efficiency(
        &ql_xva::DuffieZhuCentralClearingNettingEfficiencySpec {
            clearing_member_count_n: T::from_f64(12.0) + x[0],
            asset_class_count_k: T::from_f64(4.0) + x[1] * T::from_f64(0.5),
            cleared_class_share_alpha: T::from_f64(0.85) + dx2,
            bilateral_exposure_volatility_sigma: T::from_f64(25.0) + x[3],
            cross_asset_correlation_rho: T::from_f64(0.20),
            default_fund_mutualization_weight_phi: T::from_f64(0.35),
        },
    );

    let ghr_inv = ql_commodities::evaluate_gorton_hayashi_rouwenhorst_commodity_inventory_basis(
        &ql_commodities::GortonHayashiRouwenhorstInventoryBasisSpec {
            normalized_inventory_level_i: T::from_f64(0.72) + dx0,
            convenience_yield_scarcity_alpha: T::from_f64(0.085) + dx1 * T::from_f64(0.2),
            stockout_convexity_exponent_beta: T::from_f64(1.65) + dx2,
            interest_plus_storage_cost_rc: T::from_f64(0.075),
            prior_futures_momentum_signal_m: T::from_f64(0.14) + dx3,
            inventory_risk_premium_loading_lambda: T::from_f64(0.80),
            spot_volatility_sigma_s: T::from_f64(0.26),
        },
    );

    let drs_vrp = ql_fx::evaluate_della_corte_ramadorai_sarno_fx_volatility_premium(
        &ql_fx::DellaCorteRamadoraiSarnoFxVolatilityPremiumSpec {
            realized_fx_volatility_rv: T::from_f64(0.118) + dx0,
            model_free_implied_fx_vol_iv: T::from_f64(0.092) + dx1,
            butterfly_25d_smile_convexity_bf: T::from_f64(0.0038) + dx2 * T::from_f64(0.1),
            forward_discount_carry_idiff: T::from_f64(0.025) + dx3,
            vrp_spot_predictability_beta: T::from_f64(0.65),
            volatility_insurance_hedging_gamma: T::from_f64(0.40),
            horizon_years_tau: T::from_f64(0.50),
        },
    );

    let pel_db = ql_exotics::evaluate_pelsser_laplace_double_barrier_knockout_option(
        &ql_exotics::PelsserLaplaceDoubleBarrierKnockoutSpec {
            spot_price_s0: T::from_f64(100.0) + x[0],
            lower_barrier_l: T::from_f64(82.0) + x[1],
            upper_barrier_u: T::from_f64(122.0) + x[2],
            knockout_rebate_r_reb: T::from_f64(15.0),
            risk_free_rate_r: T::from_f64(0.042),
            dividend_yield_q: T::from_f64(0.015),
            volatility_sigma: T::from_f64(0.20) + dx3,
            maturity_years_t: T::from_f64(0.75),
        },
    );

    let mm_vmp = ql_portfolio::evaluate_moreira_muir_volatility_managed_portfolio_alpha(
        &ql_portfolio::MoreiraMuirVolatilityManagedPortfolioSpec {
            unconditional_factor_expected_return_mu: T::from_f64(0.075) + dx0,
            unconditional_factor_variance_bar_var: T::from_f64(0.032) + dx1 * T::from_f64(0.2),
            lagged_realized_variance_rv_prev: T::from_f64(0.022) + dx2 * T::from_f64(0.2),
            volatility_scaling_constant_c: T::from_f64(0.030),
            return_variance_predictability_slope_phi: T::from_f64(-0.05),
            turnover_transaction_cost_kappa: T::from_f64(0.0020),
            variance_persistence_rho: T::from_f64(0.72) + dx3,
        },
    );

    let bcs_fba = ql_portfolio::evaluate_budish_cramton_shim_frequent_batch_auction_sniping(
        &ql_portfolio::BudishCramtonShimFrequentBatchAuctionSpec {
            fundamental_jump_intensity_lambda_j: T::from_f64(1.8) + x[0] * T::from_f64(0.2),
            investor_arrival_intensity_lambda_i: T::from_f64(8.5) + x[1] * T::from_f64(0.2),
            mean_jump_size_sigma_j: T::from_f64(0.045) + dx2,
            competing_hft_count_n: T::from_f64(6.0) + x[3] * T::from_f64(0.5),
            speed_technology_cost_c_speed: T::from_f64(0.012),
            reaction_latency_delta: T::from_f64(0.001),
            batch_auction_interval_tau: T::from_f64(0.100),
        },
    );

    let amz_tsrv = ql_dml::evaluate_ait_sahalia_mykland_zhang_two_scales_rv(
        &ql_dml::AitSahaliaMyklandZhangTwoScalesRvSpec {
            full_grid_realized_variance_rv_all: T::from_f64(0.00052) + dx0 * T::from_f64(1e-4),
            subsampled_average_rv_avg: T::from_f64(0.00021) + dx1 * T::from_f64(1e-4),
            total_intraday_ticks_n: T::from_f64(4800.0) + x[2] * T::from_f64(50.0),
            subsampling_grids_k: T::from_f64(30.0) + x[3],
            integrated_quarticity_iq: T::from_f64(1.5e-7),
        },
    );

    let gk_qe = ql_models::evaluate_gertler_karadi_intermediary_credit_policy(
        &ql_models::GertlerKaradiUnconventionalMonetaryPolicySpec {
            risk_free_deposit_rate_r: T::from_f64(0.035) + dx0 * T::from_f64(0.2),
            moral_hazard_divertible_fraction_lambda: T::from_f64(0.38) + dx1,
            franchise_net_worth_multiplier_nu: T::from_f64(1.55) + dx2,
            excess_return_shadow_value_mu: T::from_f64(0.042),
            central_bank_intermediation_share_psi: T::from_f64(0.18) + dx3,
            central_bank_efficiency_cost_tau: T::from_f64(0.0015),
            capital_quality_shock_xi: T::from_f64(0.25),
        },
    );

    [
        ks_sofr.credit_vs_sofr_term_basis_bps * T::from_f64(0.1),
        lmn_basis.adjusted_cds_bond_basis_bps * T::from_f64(0.1),
        ps_sov.long_tenor_sovereign_cds_bps * T::from_f64(0.05),
        ms_smile.asymptotic_implied_volatility * T::from_f64(10.0),
        dz_ccp.unified_multilateral_ccp_epe * T::from_f64(0.1),
        ghr_inv.expected_commodity_futures_excess_return * T::from_f64(10.0),
        drs_vrp.vrp_strategy_expected_excess_return * T::from_f64(100.0),
        pel_db.pelsser_double_barrier_total_value * T::from_f64(0.1),
        mm_vmp.volatility_managed_spanning_alpha * T::from_f64(10.0),
        bcs_fba.sniping_latency_tax_elimination_gain * T::from_f64(100.0),
        amz_tsrv.annualized_tsrv_volatility * T::from_f64(10.0),
        gk_qe.equilibrium_credit_spread_bps * T::from_f64(0.05),
    ]
}

def_dual4_benchmark! { [12] benchmark_klingler_syrstad_sofr_repo_spike_longstaff_mithal_neis_cds_bond_basis_pan_singleton_sovereign_cds_medvedev_scaillet_short_maturity_smile_duffie_zhu_ccp_netting_gorton_hayashi_rouwenhorst_inventory_basis_della_corte_ramadorai_sarno_fx_vrp_pelsser_laplace_double_barrier_moreira_muir_volatility_managed_budish_cramton_shim_fba_ait_sahalia_mykland_zhang_tsrv_gertler_karadi_credit_policy => "79_klingler_syrstad_sofr_repo_spike_longstaff_mithal_neis_cds_bond_basis_pan_singleton_sovereign_cds_medvedev_scaillet_short_maturity_smile_duffie_zhu_ccp_netting_gorton_hayashi_rouwenhorst_inventory_basis_della_corte_ramadorai_sarno_fx_vrp_pelsser_laplace_double_barrier_moreira_muir_volatility_managed_budish_cramton_shim_fba_ait_sahalia_mykland_zhang_tsrv_gertler_karadi_credit_policy", "Klingler-Syrstad-SOFR-Spike / Longstaff-Mithal-Neis-CDS-Bond / Pan-Singleton-Sovereign-CDS / Medvedev-Scaillet-Short-Smile / Duffie-Zhu-CCP-Netting / Gorton-Hayashi-Rouwenhorst-Inventory / Della-Corte-Ramadorai-Sarno-FX-VRP / Pelsser-Laplace-Double-Barrier / Moreira-Muir-Vol-Managed / Budish-Cramton-Shim-FBA / AMZ-Two-Scales-RV / Gertler-Karadi-QE AD", 1e-3, klingler_syrstad_sofr_repo_spike_longstaff_mithal_neis_cds_bond_basis_pan_singleton_sovereign_cds_medvedev_scaillet_short_maturity_smile_duffie_zhu_ccp_netting_gorton_hayashi_rouwenhorst_inventory_basis_della_corte_ramadorai_sarno_fx_vrp_pelsser_laplace_double_barrier_moreira_muir_volatility_managed_budish_cramton_shim_fba_ait_sahalia_mykland_zhang_tsrv_gertler_karadi_credit_policy_workloads }

pub fn bauer_rudebusch_qe_signaling_boyarchenko_fuster_lucca_mbs_oas_azizpour_giesecke_schwenkler_default_clustering_bollerslev_todorov_jump_fear_ghamami_glasserman_clearing_mva_szymanowska_de_roon_nijman_commodity_premia_menkhoff_sarno_schmeling_schrimpf_fx_vol_milevsky_posner_reciprocal_gamma_asian_kozak_nagel_santosh_sdf_shrinkage_acharya_pedersen_philippon_richardson_ses_bnhls_realized_kernel_brunnermeier_pedersen_margin_spiral_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let dx0 = x[0] * T::from_f64(0.01);
    let dx1 = x[1] * T::from_f64(0.01);
    let dx2 = x[2] * T::from_f64(0.01);
    let dx3 = x[3] * T::from_f64(0.01);

    let br_qe = ql_curves::evaluate_bauer_rudebusch_qe_signaling_term_premium(
        &ql_curves::BauerRudebuschQeSignalingTermPremiumSpec {
            shadow_short_rate_s0: T::from_f64(0.005) + dx0,
            effective_lower_bound_r_elb: T::zero(),
            shadow_rate_volatility_sigma_s: T::from_f64(0.02) + dx1.abs(),
            lsap_purchase_shock_q: T::from_f64(0.35) + dx2,
            signaling_path_sensitivity_beta_sig: T::from_f64(0.45) + dx3,
            portfolio_balance_sensitivity_beta_pb: T::from_f64(0.012),
            baseline_term_premium_tp0: T::from_f64(0.02),
            maturity_years_tau: T::from_f64(10.0),
        },
    );

    let bfl_mbs = ql_fixed_income::evaluate_boyarchenko_fuster_lucca_mortgage_spread_oas(
        &ql_fixed_income::BoyarchenkoFusterLuccaMortgageSpreadOasSpec {
            coupon_moneyness_m: T::from_f64(0.020) + dx0,
            interest_rate_volatility_sigma_r: T::from_f64(0.0115) + dx1.abs(),
            prepayment_incentive_slope_gamma: T::from_f64(12.5),
            prepayment_risk_smile_factor_xi: T::from_f64(0.42) + dx2,
            dealer_balance_sheet_cost_s_cap: T::from_f64(0.0055) + dx3.abs(),
            originator_pipeline_markup_s_orig: T::from_f64(0.0065),
            effective_mbs_duration_d: T::from_f64(5.0),
        },
    );

    let ags_cdo = ql_credit::evaluate_azizpour_giesecke_schwenkler_default_clustering(
        &ql_credit::AzizpourGieseckeSchwenklerDefaultClusteringSpec {
            baseline_macro_intensity_lambda0: T::from_f64(0.015) + dx0 * T::from_f64(0.1),
            latent_frailty_intensity_y: T::from_f64(0.012) + dx1 * T::from_f64(0.1),
            contagion_self_excitation_delta: T::from_f64(0.035) + dx2 * T::from_f64(0.2),
            contagion_decay_speed_kappa: T::from_f64(1.25),
            recent_default_cluster_shock_n: T::from_f64(3.0),
            loss_given_default_lgd: T::from_f64(0.60),
            senior_tranche_attachment_k: T::from_f64(0.60),
            horizon_years_t: T::from_f64(5.0) + dx3 * T::from_f64(2.0),
        },
    );

    let bt_fear = ql_vol::evaluate_bollerslev_todorov_jump_tail_fear_premium(
        &ql_vol::BollerslevTodorovJumpTailFearPremiumSpec {
            physical_left_tail_scale_phi_minus_p: T::from_f64(0.0085) + dx0 * T::from_f64(0.05),
            risk_neutral_left_tail_scale_phi_minus_q: T::from_f64(0.014) + dx1 * T::from_f64(0.05),
            physical_right_tail_scale_phi_plus_p: T::from_f64(0.006) + dx2 * T::from_f64(0.03),
            risk_neutral_right_tail_scale_phi_plus_q: T::from_f64(0.008) + dx3 * T::from_f64(0.03),
            left_tail_decay_exponent_alpha_minus: T::from_f64(2.60),
            right_tail_decay_exponent_alpha_plus: T::from_f64(3.10),
            tail_jump_cutoff_k0: T::from_f64(0.045),
            diffusive_variance_risk_premium_vrp_c: T::from_f64(0.0065),
        },
    );

    let gg_mva = ql_xva::evaluate_ghamami_glasserman_clearing_incentive_mva(
        &ql_xva::GhamamiGlassermanClearingIncentiveMvaSpec {
            bilateral_netting_set_volatility_sigma_b: T::from_f64(140.0) + x[0],
            ccp_multilateral_volatility_sigma_c: T::from_f64(95.0) + x[1],
            bilateral_mpor_days_m_b: T::from_f64(10.0),
            ccp_mpor_days_m_c: T::from_f64(5.0),
            im_funding_spread_s_im: T::from_f64(0.0085) + dx2 * T::from_f64(0.05),
            ccp_default_fund_cost_rate_c_df: T::from_f64(0.0040),
            bilateral_capital_surcharge_c_kva: T::from_f64(0.0095) + dx3 * T::from_f64(0.05),
        },
    );

    let sdrn_comm = ql_commodities::evaluate_szymanowska_de_roon_nijman_commodity_premia(
        &ql_commodities::SzymanowskaDeRoonNijmanCommodityPremiaSpec {
            nearby_log_basis_y1: T::from_f64(-0.042) + dx0,
            curve_curvature_spreading_basis_y2: T::from_f64(0.015) + dx1,
            spot_premium_basis_loading_beta_s: T::from_f64(1.35) + dx2,
            term_premium_curvature_loading_beta_t1: T::from_f64(0.75),
            high_minus_low_basis_factor_f_carry: T::from_f64(0.068) + dx3,
            contract_maturity_periods_n: T::from_f64(4.0),
        },
    );

    let msss_fx = ql_fx::evaluate_menkhoff_sarno_schmeling_schrimpf_fx_carry_vol(
        &ql_fx::MenkhoffSarnoSchmelingSchrimpfFxCarryVolSpec {
            current_global_fx_volatility_sigma_t: T::from_f64(0.095) + dx0,
            expected_global_fx_volatility_sigma_hat: T::from_f64(0.082),
            carry_portfolio_rank_z: T::from_f64(0.85) + dx1,
            volatility_beta_asymmetry_gamma: T::from_f64(1.40) + dx2,
            global_vol_risk_price_lambda_v: T::from_f64(-0.052) + dx3 * T::from_f64(0.2),
            global_fx_bid_ask_shock_dba: T::from_f64(0.004),
            dollar_factor_expected_return_mu_dol: T::from_f64(0.015),
        },
    );

    let mp_asian = ql_exotics::evaluate_milevsky_posner_reciprocal_gamma_asian_option(
        &ql_exotics::MilevskyPosnerReciprocalGammaAsianSpec {
            spot_price_s0: T::from_f64(100.0) + x[0],
            strike_price_k: T::from_f64(100.0) + x[1],
            risk_free_rate_r: T::from_f64(0.05) + dx2 * T::from_f64(0.2),
            dividend_yield_q: T::from_f64(0.015),
            volatility_sigma: T::from_f64(0.22) + dx3,
            maturity_years_t: T::one(),
        },
    );

    let kns_sdf = ql_portfolio::evaluate_kozak_nagel_santosh_sdf_eigen_shrinkage(
        &ql_portfolio::KozakNagelSantoshSdfEigenShrinkageSpec {
            pc1_eigenvalue_d1: T::from_f64(0.085) + dx0 * T::from_f64(0.2),
            pc2_eigenvalue_d2: T::from_f64(0.008) + dx1 * T::from_f64(0.05),
            pc1_mean_return_mu1: T::from_f64(0.092) + dx2 * T::from_f64(0.2),
            pc2_mean_return_mu2: T::from_f64(0.035),
            ridge_l2_penalty_gamma2: T::from_f64(0.025) + dx3 * T::from_f64(0.1),
            lasso_l1_penalty_gamma1: T::from_f64(0.008),
        },
    );

    let appr_ses = ql_portfolio::evaluate_acharya_pedersen_philippon_richardson_ses(
        &ql_portfolio::AcharyaPedersenPhilipponRichardsonSesSpec {
            initial_equity_capital_w0: T::from_f64(90.0) + x[0],
            quasi_market_leverage_ratio_l0: T::from_f64(14.5) + x[1] * T::from_f64(0.2),
            required_capital_ratio_z: T::from_f64(0.08),
            normal_tail_mes_5pct: T::from_f64(0.038) + dx2 * T::from_f64(0.1),
            systemic_crisis_tail_multiplier_k: T::from_f64(12.5) + x[3] * T::from_f64(0.2),
            systemic_crisis_probability_pi: T::from_f64(0.035),
            systemic_externality_weight_tau: T::from_f64(0.45),
        },
    );

    let bnhls_rk = ql_dml::evaluate_barndorff_nielsen_hansen_lunde_shephard_realized_kernel(
        &ql_dml::BarndorffNielsenHansenLundeShephardRealizedKernelSpec {
            lag0_realized_variance_gamma0: T::from_f64(0.00048) + dx0 * T::from_f64(1e-4),
            lag1_realized_autocovariance_gamma1: T::from_f64(-0.00014) + dx1 * T::from_f64(1e-5),
            lag2_realized_autocovariance_gamma2: T::from_f64(-0.00002) + dx2 * T::from_f64(1e-5),
            parzen_kernel_bandwidth_h: T::from_f64(18.0) + x[3],
            intraday_sample_size_n: T::from_f64(4680.0),
            integrated_quarticity_iq: T::from_f64(1.4e-7),
        },
    );

    let bp_spiral = ql_models::evaluate_brunnermeier_pedersen_margin_spiral_liquidity(
        &ql_models::BrunnermeierPedersenMarginSpiralLiquiditySpec {
            customer_order_imbalance_z0: T::from_f64(1.50) + dx0,
            speculator_liquid_wealth_w: T::from_f64(4.20) + x[1] * T::from_f64(0.1),
            baseline_margin_requirement_m0: T::from_f64(0.12),
            margin_illiquidity_sensitivity_psi: T::from_f64(0.35) + dx2,
            funding_shadow_cost_phi: T::from_f64(0.85),
            fundamental_volatility_sigma_v: T::from_f64(0.18) + dx3,
        },
    );

    let coupling = (x[0] + x[1] + x[2] + x[3]) * T::from_f64(1e-3);
    [
        br_qe.qe_signaling_channel_change_bps
            + br_qe.qe_portfolio_balance_change_bps * T::from_f64(0.05)
            + coupling,
        bfl_mbs.primary_secondary_mortgage_spread_bps * T::from_f64(0.05) + coupling,
        ags_cdo.senior_tranche_clustered_loss_bps * T::from_f64(0.01) + coupling,
        bt_fear.total_variance_risk_premium * T::from_f64(100.0) + coupling,
        gg_mva.central_clearing_cost_saving * T::from_f64(5.0) + coupling,
        sdrn_comm.total_deferred_futures_risk_premium * T::from_f64(10.0) + coupling,
        msss_fx.conditional_realized_fx_excess_return * T::from_f64(10.0) + coupling,
        mp_asian.milevsky_posner_asian_call * T::from_f64(0.2) + coupling,
        kns_sdf.regularized_sdf_sharpe_ratio * T::from_f64(2.0) + coupling,
        appr_ses.pigouvian_systemic_risk_tax * T::from_f64(1.0) + coupling,
        bnhls_rk.annualized_realized_kernel_volatility * T::from_f64(10.0) + coupling,
        bp_spiral.equilibrium_market_illiquidity_lambda * T::from_f64(10.0) + coupling,
    ]
}

def_dual4_benchmark! { [12] benchmark_bauer_rudebusch_qe_signaling_boyarchenko_fuster_lucca_mbs_oas_azizpour_giesecke_schwenkler_default_clustering_bollerslev_todorov_jump_fear_ghamami_glasserman_clearing_mva_szymanowska_de_roon_nijman_commodity_premia_menkhoff_sarno_schmeling_schrimpf_fx_vol_milevsky_posner_reciprocal_gamma_asian_kozak_nagel_santosh_sdf_shrinkage_acharya_pedersen_philippon_richardson_ses_bnhls_realized_kernel_brunnermeier_pedersen_margin_spiral => "80_bauer_rudebusch_qe_signaling_boyarchenko_fuster_lucca_mbs_oas_azizpour_giesecke_schwenkler_default_clustering_bollerslev_todorov_jump_fear_ghamami_glasserman_clearing_mva_szymanowska_de_roon_nijman_commodity_premia_menkhoff_sarno_schmeling_schrimpf_fx_vol_milevsky_posner_reciprocal_gamma_asian_kozak_nagel_santosh_sdf_shrinkage_acharya_pedersen_philippon_richardson_ses_bnhls_realized_kernel_brunnermeier_pedersen_margin_spiral", "Bauer-Rudebusch-QE / Boyarchenko-Fuster-Lucca-MBS-OAS / Azizpour-Giesecke-Schwenkler-Clustering / Bollerslev-Todorov-Jump-Fear / Ghamami-Glasserman-Clearing-MVA / Szymanowska-de-Roon-Nijman-Commodity / Menkhoff-Sarno-Schmeling-Schrimpf-FX-Vol / Milevsky-Posner-Reciprocal-Gamma-Asian / Kozak-Nagel-Santosh-SDF-Shrinkage / APPR-Systemic-SES / BNHLS-Realized-Kernel / Brunnermeier-Pedersen-Margin-Spiral AD", 1e-3, bauer_rudebusch_qe_signaling_boyarchenko_fuster_lucca_mbs_oas_azizpour_giesecke_schwenkler_default_clustering_bollerslev_todorov_jump_fear_ghamami_glasserman_clearing_mva_szymanowska_de_roon_nijman_commodity_premia_menkhoff_sarno_schmeling_schrimpf_fx_vol_milevsky_posner_reciprocal_gamma_asian_kozak_nagel_santosh_sdf_shrinkage_acharya_pedersen_philippon_richardson_ses_bnhls_realized_kernel_brunnermeier_pedersen_margin_spiral_workloads }

pub fn gurkaynak_sack_swanson_fomc_path_bao_pan_wang_bond_illiquidity_collin_dufresne_goldstein_martin_credit_determinants_andersen_fusari_todorov_left_tail_capponi_cheng_ccp_margin_kang_rouwenhorst_tang_two_premiums_lustig_roussanov_verdelhan_dollar_carry_geman_yor_bessel_asian_tu_zhou_markowitz_talmud_biais_foucault_moinas_fast_trading_christensen_oomen_podolskij_uhf_jumps_gabaix_granular_residual_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let dx0 = x[0] * T::from_f64(0.01);
    let dx1 = x[1] * T::from_f64(0.01);
    let dx2 = x[2] * T::from_f64(0.01);
    let dx3 = x[3] * T::from_f64(0.01);

    let gss_fomc = ql_curves::evaluate_gurkaynak_sack_swanson_fomc_target_path_factors(
        &ql_curves::GurkaynakSackSwansonFomcTargetPathSpec {
            pre_fomc_treasury_yield_y0: T::from_f64(0.0415) + dx0 * T::from_f64(0.2),
            fed_funds_target_surprise_dmp1: T::from_f64(0.0005) + dx1 * T::from_f64(0.05),
            year_ahead_futures_surprise_ded4: T::from_f64(0.0022) + dx2 * T::from_f64(0.05),
            target_to_path_projection_alpha: T::from_f64(0.72),
            target_factor_decay_kappa_t: T::from_f64(0.65),
            path_factor_hump_decay_kappa_p: T::from_f64(0.35) + dx3,
            maturity_years_tau: T::from_f64(5.0),
        },
    );

    let bpw_bond = ql_fixed_income::evaluate_bao_pan_wang_corporate_bond_autocovariance_illiquidity(
        &ql_fixed_income::BaoPanWangBondAutocovarianceIlliquiditySpec {
            lag1_log_price_autocovariance_cov1: T::from_f64(-0.00011) - dx0 * T::from_f64(1e-4),
            quoted_bid_ask_spread_s_ba: T::from_f64(0.0045) + dx1 * T::from_f64(0.05),
            market_vix_stress_sigma_vix: T::from_f64(0.22) + dx2,
            bond_age_years_a: T::from_f64(3.5),
            structural_default_spread_s_def: T::from_f64(0.0095) + dx3 * T::from_f64(0.1),
            illiquidity_yield_loading_beta_gamma: T::from_f64(38.0),
        },
    );

    let cdgm_cred = ql_credit::evaluate_collin_dufresne_goldstein_martin_credit_spread_determinants(
        &ql_credit::CollinDufresneGoldsteinMartinCreditDeterminantsSpec {
            firm_leverage_change_dl: T::from_f64(0.015) + dx0,
            treasury_rate_change_dr: T::from_f64(-0.0020) + dx1 * T::from_f64(0.1),
            yield_curve_slope_change_dslope: T::from_f64(-0.0010),
            vix_volatility_change_dvix: T::from_f64(0.018) + dx2,
            equity_jump_skew_change_djump: T::from_f64(0.012),
            latent_common_credit_factor_f_cdgm: T::from_f64(0.0038) + dx3 * T::from_f64(0.1),
            latent_factor_loading_beta_cdgm: T::from_f64(1.25),
        },
    );

    let aft_tail = ql_vol::evaluate_andersen_fusari_todorov_left_tail_jump_factor_surface(
        &ql_vol::AndersenFusariTodorovLeftTailFactorSpec {
            diffusive_spot_variance_v: T::from_f64(0.025) + dx0 * T::from_f64(0.2),
            left_tail_jump_factor_u: T::from_f64(1.35) + dx1,
            mean_left_jump_size_mu_j: T::from_f64(-0.065) - dx2 * T::from_f64(0.2),
            risk_neutral_tail_reversion_kappa_u: T::from_f64(1.80),
            tail_risk_premium_wedge_theta_u: T::from_f64(0.62),
            standardized_otm_put_moneyness_m: T::from_f64(-1.50) + dx3,
            maturity_years_tau: T::from_f64(0.25),
        },
    );

    let cc_ccp = ql_xva::evaluate_capponi_cheng_clearinghouse_margin_skin_in_game(
        &ql_xva::CapponiChengClearinghouseMarginSpec {
            member_position_volatility_sigma: T::from_f64(85.0) + x[0],
            tail_loss_decay_alpha: T::from_f64(1.40) + dx1,
            member_default_probability_pi: T::from_f64(0.025) + dx2 * T::from_f64(0.2),
            collateral_funding_cost_lambda_c: T::from_f64(0.0080) + dx3 * T::from_f64(0.05),
            default_waterfall_penalty_gamma_d: T::from_f64(1.65),
            ccp_skin_in_the_game_share_s: T::from_f64(0.25),
        },
    );

    let krt_comm =
        ql_commodities::evaluate_kang_rouwenhorst_tang_hedger_speculator_commodity_premia(
            &ql_commodities::KangRouwenhorstTangTwoPremiumsSpec {
                long_horizon_commercial_hedging_pressure_hp: T::from_f64(0.28) + dx0,
                short_horizon_speculator_flow_dq: T::from_f64(0.045) + dx1,
                hedging_pressure_risk_premium_beta_hp: T::from_f64(0.18) + dx2,
                liquidity_provision_reversal_beta_liq: T::from_f64(0.42),
                commodity_futures_basis_b: T::from_f64(-0.035) + dx3,
                commodity_volatility_sigma: T::from_f64(0.24),
            },
        );

    let lrv_dc = ql_fx::evaluate_lustig_roussanov_verdelhan_countercyclical_dollar_carry(
        &ql_fx::LustigRoussanovVerdelhanDollarCarrySpec {
            us_short_rate_r_usd: T::from_f64(0.025) + dx0 * T::from_f64(0.2),
            basket_foreign_short_rate_r_star: T::from_f64(0.048) + dx1 * T::from_f64(0.2),
            us_sdf_volatility_sigma_us: T::from_f64(0.42) + dx2,
            foreign_sdf_volatility_sigma_star: T::from_f64(0.34),
            us_recession_macro_slowdown_z: T::from_f64(0.65) + dx3,
            afd_predictability_slope_beta: T::from_f64(1.85),
        },
    );

    let gy_asian = ql_exotics::evaluate_geman_yor_bessel_laplace_asian_option(
        &ql_exotics::GemanYorBesselLaplaceAsianSpec {
            spot_price_s0: T::from_f64(100.0) + x[0],
            strike_price_k: T::from_f64(98.0) + x[1],
            risk_free_rate_r: T::from_f64(0.055) + dx2 * T::from_f64(0.2),
            dividend_yield_q: T::from_f64(0.015) + dx3,
            volatility_sigma: T::from_f64(0.24),
            maturity_years_t: T::one(),
        },
    );

    let tz_comb = ql_portfolio::evaluate_tu_zhou_markowitz_talmud_combination(
        &ql_portfolio::TuZhouMarkowitzTalmudCombinationSpec {
            asset_count_n: T::from_f64(25.0) + x[0],
            sample_size_t: T::from_f64(120.0) + x[1],
            risk_aversion_gamma: T::from_f64(3.0) + dx2,
            true_tangency_squared_sharpe_theta2: T::from_f64(0.28) + dx3,
            naive_equal_weight_squared_sharpe_theta_ew2: T::from_f64(0.11),
            cross_sectional_mean_dispersion_d2: T::from_f64(0.045),
        },
    );

    let bfm_fast = ql_portfolio::evaluate_biais_foucault_moinas_equilibrium_fast_trading(
        &ql_portfolio::BiaisFoucaultMoinasFastTradingSpec {
            fast_search_gains_from_trade_g: T::from_f64(0.42) + dx0,
            adverse_selection_rent_a: T::from_f64(0.28) + dx1,
            fast_trading_technology_cost_c: T::from_f64(0.38) + dx2,
            institutional_type_dispersion_sigma: T::from_f64(0.25) + dx3,
            illiquidity_deadweight_multiplier_lambda: T::from_f64(0.35),
        },
    );

    let cop_uhf = ql_dml::evaluate_christensen_oomen_podolskij_uhf_preaveraged_jump_test(
        &ql_dml::ChristensenOomenPodolskijUhfJumpSpec {
            coarse_5min_realized_variance_rv5m: T::from_f64(0.000240) + dx0 * T::from_f64(1e-4),
            coarse_5min_bipower_variation_bv5m: T::from_f64(0.000212) + dx1 * T::from_f64(1e-4),
            uhf_preaveraged_quadratic_variation_pqv: T::from_f64(0.000232)
                + dx2 * T::from_f64(1e-4),
            uhf_preaveraged_bipower_variation_pbv: T::from_f64(0.000224) + dx3 * T::from_f64(1e-4),
            microstructure_noise_adjustment_omega2: T::from_f64(0.0000012),
            preaveraging_horizon_theta: T::one(),
        },
    );

    let gab_gran = ql_models::evaluate_gabaix_granular_residual_macro_volatility(
        &ql_models::GabaixGranularOriginsMacroVolatilitySpec {
            economy_firm_count_n: T::from_f64(1_000_000.0) + x[0] * T::from_f64(1_000.0),
            firm_idiosyncratic_volatility_sigma_f: T::from_f64(0.12) + dx1,
            pareto_size_tail_exponent_zeta: T::from_f64(1.08) + dx2,
            domar_input_output_multiplier_mu: T::from_f64(2.10) + dx3,
            realized_granular_residual_gamma: T::from_f64(0.0085),
        },
    );

    [
        gss_fomc.post_fomc_treasury_yield * T::from_f64(10.0),
        bpw_bond.total_corporate_bond_spread_bps * T::from_f64(0.01),
        cdgm_cred.total_credit_spread_change_bps * T::from_f64(0.05),
        aft_tail.aft_otm_put_implied_volatility * T::from_f64(10.0),
        cc_ccp.total_clearing_social_cost * T::from_f64(0.5),
        krt_comm.two_premiums_sharpe_ratio * T::from_f64(5.0),
        lrv_dc.conditional_dollar_carry_expected_return * T::from_f64(10.0),
        gy_asian.geman_yor_asian_call_price * T::from_f64(0.2),
        tz_comb.combined_expected_out_of_sample_utility * T::from_f64(20.0),
        bfm_fast.fast_trading_overinvestment_wedge * T::from_f64(10.0),
        cop_uhf.spurious_coarse_jump_illusion_wedge * T::from_f64(10.0),
        gab_gran.granular_aggregate_gdp_volatility * T::from_f64(20.0),
    ]
}

def_dual4_benchmark! { [12] benchmark_gurkaynak_sack_swanson_fomc_path_bao_pan_wang_bond_illiquidity_collin_dufresne_goldstein_martin_credit_determinants_andersen_fusari_todorov_left_tail_capponi_cheng_ccp_margin_kang_rouwenhorst_tang_two_premiums_lustig_roussanov_verdelhan_dollar_carry_geman_yor_bessel_asian_tu_zhou_markowitz_talmud_biais_foucault_moinas_fast_trading_christensen_oomen_podolskij_uhf_jumps_gabaix_granular_residual => "81_gurkaynak_sack_swanson_fomc_path_bao_pan_wang_bond_illiquidity_collin_dufresne_goldstein_martin_credit_determinants_andersen_fusari_todorov_left_tail_capponi_cheng_ccp_margin_kang_rouwenhorst_tang_two_premiums_lustig_roussanov_verdelhan_dollar_carry_geman_yor_bessel_asian_tu_zhou_markowitz_talmud_biais_foucault_moinas_fast_trading_christensen_oomen_podolskij_uhf_jumps_gabaix_granular_residual", "Gurkaynak-Sack-Swanson-FOMC / Bao-Pan-Wang-Bond-Illiquidity / CDGM-Credit-Determinants / Andersen-Fusari-Todorov-Left-Tail / Capponi-Cheng-CCP-Margin / Kang-Rouwenhorst-Tang-Two-Premiums / LRV-Dollar-Carry / Geman-Yor-Bessel-Asian / Tu-Zhou-Markowitz-Talmud / Biais-Foucault-Moinas-Fast-Trading / COP-UHF-Preaveraged-Jumps / Gabaix-Granular-Residual AD", 1e-3, gurkaynak_sack_swanson_fomc_path_bao_pan_wang_bond_illiquidity_collin_dufresne_goldstein_martin_credit_determinants_andersen_fusari_todorov_left_tail_capponi_cheng_ccp_margin_kang_rouwenhorst_tang_two_premiums_lustig_roussanov_verdelhan_dollar_carry_geman_yor_bessel_asian_tu_zhou_markowitz_talmud_biais_foucault_moinas_fast_trading_christensen_oomen_podolskij_uhf_jumps_gabaix_granular_residual_workloads }

pub fn nakamura_steinsson_fomc_info_dick_nielsen_feldhutter_lando_illiquidity_berndt_duffie_credit_premia_christoffersen_heston_jacobs_variance_kernel_brigo_francischello_pallavicini_closeout_xva_boons_prado_basis_momentum_colacito_croce_gavazzoni_ready_recursive_fx_fusai_meucci_erlang_asian_freyberger_neuhierl_weber_characteristics_kelly_jiang_tail_risk_jacod_li_mykland_podolskij_vetter_preaveraging_adrian_etula_muir_broker_dealer_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let dx0 = x[0] * T::from_f64(0.01);
    let dx1 = x[1] * T::from_f64(0.01);
    let dx2 = x[2] * T::from_f64(0.01);
    let dx3 = x[3] * T::from_f64(0.01);

    let ns_info = ql_curves::evaluate_nakamura_steinsson_fomc_information_effect(
        &ql_curves::NakamuraSteinssonFomcInformationEffectSpec {
            policy_news_composite_shock_ds: T::from_f64(0.0018) + dx0 * T::from_f64(0.05),
            fed_information_share_omega: T::from_f64(0.62) + dx1,
            natural_rate_information_loading_psi: T::from_f64(0.85) + dx2,
            information_decay_kappa_info: T::from_f64(0.22),
            monetary_gap_decay_kappa_mp: T::from_f64(0.55) + dx3,
            information_inflation_loading_gamma_inf: T::from_f64(0.45),
            monetary_disinflation_loading_gamma_mp: T::from_f64(0.30),
            maturity_years_tau: T::from_f64(3.0),
        },
    );

    let dfl_illiq = ql_fixed_income::evaluate_dick_nielsen_feldhutter_lando_bond_illiquidity(
        &ql_fixed_income::DickNielsenFeldhutterLandoBondIlliquiditySpec {
            amihud_price_impact_bp_per_mn: T::from_f64(6.2) + x[0],
            imputed_roundtrip_cost_bps: T::from_f64(31.0) + x[1],
            amihud_volatility_bp_per_mn: T::from_f64(4.8) + dx2 * T::from_f64(10.0),
            irc_volatility_bps: T::from_f64(18.5),
            turnover_rate_zeta: T::from_f64(0.18) + dx3,
            credit_rating_speculative_multiplier_m: T::from_f64(1.45),
            crisis_regime_slope_beta_dfl: T::from_f64(42.0),
        },
    );

    let bd_drp = ql_credit::evaluate_berndt_duffie_credit_risk_premium_ratio(
        &ql_credit::BerndtDuffieCreditRiskPremiumSpec {
            moodys_kmv_physical_edf_intensity: T::from_f64(0.0085) + dx0 * T::from_f64(0.1),
            physical_loss_given_default_lgd: T::from_f64(0.58) + dx1,
            risk_neutral_lgd_markup_xi: T::from_f64(1.12),
            macro_cycle_distress_z: T::from_f64(0.40) + dx2,
            default_event_jump_risk_aversion_gamma: T::from_f64(7.5) + dx3 * T::from_f64(10.0),
            cds_maturity_years_t: T::from_f64(5.0),
        },
    );

    let chj_kern = ql_vol::evaluate_christoffersen_heston_jacobs_variance_dependent_kernel(
        &ql_vol::ChristoffersenHestonJacobsVarianceKernelSpec {
            equity_risk_aversion_gamma: T::from_f64(2.2) + dx0 * T::from_f64(10.0),
            variance_preference_xi: T::from_f64(14.0) + x[1],
            spot_variance_v0: T::from_f64(0.032) + dx2 * T::from_f64(0.2),
            variance_of_variance_sigma_v: T::from_f64(0.38),
            return_variance_correlation_rho: T::from_f64(-0.72),
            physical_mean_reversion_kappa_p: T::from_f64(3.50),
            standardized_log_return_z: T::from_f64(2.40) + dx3 * T::from_f64(10.0),
        },
    );

    let bfp_xva = ql_xva::evaluate_brigo_francischello_pallavicini_closeout_xva(
        &ql_xva::BrigoFrancischelloPallaviciniCloseoutXvaSpec {
            risk_free_mark_to_market_v0: T::from_f64(100.0) + x[0],
            counterparty_hazard_rate_lambda_c: T::from_f64(0.032) + dx1 * T::from_f64(0.2),
            institution_hazard_rate_lambda_b: T::from_f64(0.018) + dx2 * T::from_f64(0.2),
            counterparty_lgd_c: T::from_f64(0.60),
            institution_lgd_b: T::from_f64(0.60),
            uncollateralized_funding_spread_sf: T::from_f64(0.012) + dx3 * T::from_f64(0.1),
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let bp_bm = ql_commodities::evaluate_boons_prado_commodity_basis_momentum(
        &ql_commodities::BoonsPradoCommodityBasisMomentumSpec {
            first_nearby_12m_return_r1: T::from_f64(0.145) + dx0,
            second_nearby_12m_return_r2: T::from_f64(0.082) + dx1,
            current_front_log_basis_b1: T::from_f64(-0.025) + dx2,
            current_second_log_basis_b2: T::from_f64(0.012),
            speculator_spreading_imbalance_q_sp: T::from_f64(0.65) + dx3,
            clearing_intermediary_risk_aversion_gamma: T::from_f64(1.80),
        },
    );

    let ccgr_fx = ql_fx::evaluate_colacito_croce_gavazzoni_ready_recursive_fx_factors(
        &ql_fx::ColacitoCroceGavazzoniReadyRecursiveFxSpec {
            relative_risk_aversion_gamma: T::from_f64(6.5) + x[0],
            intertemporal_elasticity_psi: T::from_f64(1.5) + dx1 * T::from_f64(5.0),
            home_lrr_exposure_beta_h: T::from_f64(1.25) + dx2,
            foreign_lrr_exposure_beta_f: T::from_f64(0.72) + dx3,
            global_lrr_volatility_sigma_x: T::from_f64(0.0042),
            short_run_output_volatility_sigma_c: T::from_f64(0.015),
            lrr_persistence_rho_x: T::from_f64(0.94),
        },
    );

    let fm_asian = ql_exotics::evaluate_fusai_meucci_erlang_canadized_asian_option(
        &ql_exotics::FusaiMeucciErlangCanadizedAsianSpec {
            spot_price_s0: T::from_f64(100.0) + x[0],
            strike_price_k: T::from_f64(98.0) + x[1],
            risk_free_rate_r: T::from_f64(0.045) + dx2 * T::from_f64(0.2),
            volatility_sigma: T::from_f64(0.25) + dx3,
            maturity_years_t: T::one(),
            monitoring_dates_n: T::from_f64(12.0),
            erlang_stages_m: T::from_f64(8.0),
        },
    );

    let fnw_char = ql_portfolio::evaluate_freyberger_neuhierl_weber_nonparametric_characteristics(
        &ql_portfolio::FreybergerNeuhierlWeberNonparametricSpec {
            characteristic_quantile_c: T::from_f64(0.88) + dx0,
            linear_characteristic_slope_b1: T::from_f64(0.085) + dx1,
            extreme_tail_spline_curvature_b2: T::from_f64(0.195) + dx2,
            knot_threshold_tau_k: T::from_f64(0.70),
            group_lasso_penalty_lambda_g: T::from_f64(0.012) + dx3 * T::from_f64(0.1),
            adaptive_weight_exponent_nu: T::from_f64(1.50),
        },
    );

    let kj_tail = ql_portfolio::evaluate_kelly_jiang_cross_sectional_tail_risk_factor(
        &ql_portfolio::KellyJiangTailRiskFactorSpec {
            mean_log_exceedance_ratio_hill: T::from_f64(0.42) + dx0,
            tail_threshold_magnitude_u: T::from_f64(0.048) + dx1 * T::from_f64(0.2),
            exceedance_count_k: T::from_f64(180.0) + x[2],
            asset_tail_beta_loading_beta_tail: T::from_f64(1.35) + dx3,
            tail_factor_market_price_of_risk_gamma_kj: T::from_f64(0.14),
            tail_persistence_rho_lambda: T::from_f64(0.88),
        },
    );

    let jlmpv_rv = ql_dml::evaluate_jacod_li_mykland_podolskij_vetter_preaveraging_rv(
        &ql_dml::JacodLiMyklandPodolskijVetterPreaveragingSpec {
            observation_count_n: T::from_f64(23_400.0) + x[0] * T::from_f64(100.0),
            preaveraging_window_theta: T::from_f64(0.80) + dx1,
            sum_squared_preaveraged_returns_sbar: T::from_f64(0.00245) + dx2 * T::from_f64(1e-3),
            microstructure_noise_variance_omega2: T::from_f64(0.0000015) + dx3 * T::from_f64(1e-6),
            integrated_quarticity_iq: T::from_f64(0.00000012),
        },
    );

    let aem_sdf = ql_models::evaluate_adrian_etula_muir_broker_dealer_leverage_sdf(
        &ql_models::AdrianEtulaMuirBrokerDealerLeverageSpec {
            broker_dealer_leverage_ratio_l0: T::from_f64(22.0) + x[0],
            seasonally_adjusted_leverage_growth_dl: T::from_f64(0.045) + dx1,
            leverage_factor_price_of_risk_lambda_lev: T::from_f64(0.068) + dx2,
            leverage_shock_variance_sigma_l2: T::from_f64(0.012),
            asset_leverage_beta_loading_beta_i: T::from_f64(1.25) + dx3,
            shadow_var_constraint_tightness_phi: T::from_f64(0.18),
        },
    );

    [
        ns_info.nominal_forward_rate_response_bps * T::from_f64(0.05),
        dfl_illiq.liquidity_yield_spread_component_bps * T::from_f64(0.01),
        bd_drp.credit_risk_premium_wedge_bps * T::from_f64(0.01),
        chj_kern.state_price_density_kernel_ratio * T::from_f64(0.5),
        bfp_xva.closeout_convention_xva_wedge * T::from_f64(0.2),
        bp_bm.expected_front_month_excess_return * T::from_f64(10.0),
        ccgr_fx.equilibrium_fx_carry_risk_premium * T::from_f64(10.0),
        fm_asian.erlang_canadized_asian_call_price * T::from_f64(0.2),
        fnw_char.nonparametric_characteristic_expected_return * T::from_f64(15.0),
        kj_tail.required_tail_risk_premium * T::from_f64(10.0),
        jlmpv_rv.preaveraging_standard_error * T::from_f64(1_000.0),
        aem_sdf.cross_sectional_expected_excess_return * T::from_f64(10.0),
    ]
}

def_dual4_benchmark! { [12] benchmark_nakamura_steinsson_fomc_info_dick_nielsen_feldhutter_lando_illiquidity_berndt_duffie_credit_premia_christoffersen_heston_jacobs_variance_kernel_brigo_francischello_pallavicini_closeout_xva_boons_prado_basis_momentum_colacito_croce_gavazzoni_ready_recursive_fx_fusai_meucci_erlang_asian_freyberger_neuhierl_weber_characteristics_kelly_jiang_tail_risk_jacod_li_mykland_podolskij_vetter_preaveraging_adrian_etula_muir_broker_dealer_sdf => "82_nakamura_steinsson_fomc_info_dick_nielsen_feldhutter_lando_illiquidity_berndt_duffie_credit_premia_christoffersen_heston_jacobs_variance_kernel_brigo_francischello_pallavicini_closeout_xva_boons_prado_basis_momentum_colacito_croce_gavazzoni_ready_recursive_fx_fusai_meucci_erlang_asian_freyberger_neuhierl_weber_characteristics_kelly_jiang_tail_risk_jacod_li_mykland_podolskij_vetter_preaveraging_adrian_etula_muir_broker_dealer_sdf", "Nakamura-Steinsson-FOMC-Info / Dick-Nielsen-Feldhutter-Lando-Illiquidity / Berndt-Duffie-Credit-Premia / Christoffersen-Heston-Jacobs-Variance-Kernel / Brigo-Francischello-Pallavicini-Closeout-XVA / Boons-Prado-Basis-Momentum / Colacito-Croce-Gavazzoni-Ready-Recursive-FX / Fusai-Meucci-Erlang-Asian / Freyberger-Neuhierl-Weber-Characteristics / Kelly-Jiang-Tail-Risk / JLMPV-Preaveraging / Adrian-Etula-Muir-Broker-Dealer-SDF AD", 1e-3, nakamura_steinsson_fomc_info_dick_nielsen_feldhutter_lando_illiquidity_berndt_duffie_credit_premia_christoffersen_heston_jacobs_variance_kernel_brigo_francischello_pallavicini_closeout_xva_boons_prado_basis_momentum_colacito_croce_gavazzoni_ready_recursive_fx_fusai_meucci_erlang_asian_freyberger_neuhierl_weber_characteristics_kelly_jiang_tail_risk_jacod_li_mykland_podolskij_vetter_preaveraging_adrian_etula_muir_broker_dealer_sdf_workloads }

pub fn wright_inflation_uncertainty_damico_fan_kitsul_tips_liquidity_culp_nozawa_veronesi_pseudo_firm_bollerslev_todorov_xu_tail_predictability_piterbarg_lou_multicurrency_csa_ctd_basak_pavlova_commodity_financialization_mueller_tahbaz_salehi_vedolin_fomc_fx_kou_wang_jump_first_passage_barrier_ao_li_zheng_maxser_portfolio_menkveld_multi_venue_hft_patton_sheppard_realized_semivariance_bksy_macro_volatility_lrr_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let dx0 = x[0] * T::from_f64(0.01);
    let dx1 = x[1] * T::from_f64(0.01);
    let dx2 = x[2] * T::from_f64(0.01);
    let dx3 = x[3] * T::from_f64(0.01);

    let w_tp = ql_curves::evaluate_wright_inflation_uncertainty_term_premium(
        &ql_curves::WrightInflationUncertaintyTermPremiumSpec {
            survey_inflation_forecast_dispersion_sigma_pi: T::from_f64(0.0045)
                + dx0 * T::from_f64(0.05),
            survey_growth_forecast_dispersion_sigma_g: T::from_f64(0.0060)
                + dx1 * T::from_f64(0.05),
            inflation_targeting_credibility_theta_it: T::from_f64(0.65) + dx2,
            inflation_growth_uncertainty_correlation_rho: T::from_f64(0.35),
            inflation_uncertainty_slope_beta_pi: T::from_f64(0.85) + dx3,
            real_growth_uncertainty_slope_beta_g: T::from_f64(0.32),
            maturity_decay_kappa_pi: T::from_f64(0.18),
            maturity_years_tau: T::from_f64(10.0),
        },
    );

    let dfk_tips = ql_fixed_income::evaluate_damico_fan_kitsul_tips_liquidity_inflation_wedge(
        &ql_fixed_income::DamicoFanKitsulTipsLiquidityPremiumSpec {
            nominal_treasury_yield_y_nom: T::from_f64(0.0425) + dx0 * T::from_f64(0.2),
            tips_real_yield_y_tips: T::from_f64(0.0210) + dx1 * T::from_f64(0.2),
            tips_repo_bid_ask_wedge_s_repo: T::from_f64(0.0022) + dx2 * T::from_f64(0.05),
            flight_to_safety_stress_v_fts: T::from_f64(0.24) + dx3,
            inflation_volatility_sigma_pi: T::from_f64(0.0065),
            inflation_risk_premium_loading_beta: T::from_f64(0.55),
            liquidity_decay_kappa_l: T::from_f64(0.25),
            maturity_years_tau: T::from_f64(10.0),
        },
    );

    let cnv_cred = ql_credit::evaluate_culp_nozawa_veronesi_pseudo_firm_credit_spread(
        &ql_credit::CulpNozawaVeronesiPseudoFirmCreditSpec {
            asset_spot_value_a0: T::from_f64(100.0) + x[0],
            pseudo_debt_face_value_k: T::from_f64(65.0) + x[1],
            risk_free_rate_r: T::from_f64(0.040) + dx2 * T::from_f64(0.2),
            left_tail_put_implied_vol_sigma: T::from_f64(0.34) + dx3,
            maturity_years_t: T::from_f64(2.0),
            observed_corporate_spread_bps: T::from_f64(165.0),
        },
    );

    let btx_tail = ql_vol::evaluate_bollerslev_todorov_xu_tail_variance_predictability(
        &ql_vol::BollerslevTodorovXuTailPredictabilitySpec {
            risk_neutral_continuous_variance_cv_q: T::from_f64(0.0220) + dx0 * T::from_f64(0.1),
            physical_continuous_variance_cv_p: T::from_f64(0.0175) + dx1 * T::from_f64(0.1),
            risk_neutral_left_jump_variation_jv_q: T::from_f64(0.0145) + dx2 * T::from_f64(0.1),
            physical_left_jump_variation_jv_p: T::from_f64(0.0035),
            diffusive_vrp_predictive_slope_beta_d: T::from_f64(1.80),
            left_tail_vrp_predictive_slope_beta_t: T::from_f64(6.40) + dx3 * T::from_f64(10.0),
            forecast_horizon_years_h: T::from_f64(0.50),
        },
    );

    let pl_csa = ql_xva::evaluate_piterbarg_lou_multicurrency_csa_ctd_collateral(
        &ql_xva::PiterbargLouMulticurrencyCsaCtdSpec {
            collateralized_exposure_e0: T::from_f64(120.0) + x[0],
            domestic_collateral_spread_s1: T::from_f64(0.0015) + dx1 * T::from_f64(0.05),
            foreign_swapped_collateral_spread_s2: T::from_f64(0.0028) + dx2 * T::from_f64(0.05),
            collateral_spread_diff_vol_sigma: T::from_f64(0.0020) + dx3 * T::from_f64(0.02),
            switch_horizon_years_t: T::from_f64(3.0),
            operational_switching_friction_c: T::from_f64(0.0004),
        },
    );

    let bp_fin = ql_commodities::evaluate_basak_pavlova_commodity_index_financialization(
        &ql_commodities::BasakPavlovaCommodityFinancializationSpec {
            fundamental_futures_price_f0: T::from_f64(75.0) + x[0],
            institutional_wealth_share_lambda: T::from_f64(0.38) + dx1,
            benchmark_importance_theta: T::from_f64(1.65) + dx2,
            index_commodity_weight_alpha: T::from_f64(0.30) + dx3,
            fundamental_supply_volatility_sigma_f: T::from_f64(0.24),
            equity_market_volatility_sigma_eq: T::from_f64(0.18),
        },
    );

    let mtsv_fx = ql_fx::evaluate_mueller_tahbaz_salehi_vedolin_fomc_fx_uncertainty(
        &ql_fx::MuellerTahbazSalehiVedolinFomcFxSpec {
            monetary_policy_uncertainty_sigma_mpu: T::from_f64(0.85) + dx0,
            foreign_minus_us_rate_differential_di: T::from_f64(0.024) + dx1 * T::from_f64(0.2),
            baseline_fomc_drift_alpha: T::from_f64(0.0008),
            mpu_return_loading_beta_mpu: T::from_f64(0.0022) + dx2 * T::from_f64(0.01),
            carry_mpu_interaction_slope_beta_c: T::from_f64(0.065) + dx3 * T::from_f64(0.2),
            dealer_intermediary_risk_aversion_gamma: T::from_f64(1.35),
        },
    );

    let kw_bar = ql_exotics::evaluate_kou_wang_double_exponential_jump_first_passage_barrier(
        &ql_exotics::KouWangJumpFirstPassageBarrierSpec {
            spot_price_s0: T::from_f64(100.0) + x[0],
            upper_barrier_h: T::from_f64(120.0) + x[1],
            risk_free_rate_r: T::from_f64(0.05) + dx2 * T::from_f64(0.2),
            diffusive_volatility_sigma: T::from_f64(0.22) + dx3,
            jump_intensity_lambda: T::from_f64(1.50),
            upward_jump_probability_p: T::from_f64(0.45),
            upward_jump_decay_eta1: T::from_f64(10.0),
            downward_jump_decay_eta2: T::from_f64(8.0),
        },
    );

    let alz_max = ql_portfolio::evaluate_ao_li_zheng_maxser_sparse_portfolio(
        &ql_portfolio::AoLiZhengMaxserSparsePortfolioSpec {
            asset_count_n: T::from_f64(50.0) + x[0],
            sample_size_t: T::from_f64(240.0) + x[1],
            sample_squared_sharpe_theta_s2: T::from_f64(0.65) + dx2,
            target_volatility_sigma_target: T::from_f64(0.12) + dx3,
            lasso_sparsity_tuning_ratio_zeta: T::from_f64(0.45),
        },
    );

    let menk_hft = ql_portfolio::evaluate_menkveld_multi_venue_hft_market_making(
        &ql_portfolio::MenkveldMultiVenueHftMarketMakingSpec {
            quoted_half_spread_bps: T::from_f64(1.85) + dx0 * T::from_f64(5.0),
            passive_venue_volume_v: T::from_f64(25_000.0) + x[1] * T::from_f64(100.0),
            adverse_selection_fill_fraction_alpha: T::from_f64(0.36) + dx2,
            entrant_venue_maker_rebate_bps: T::from_f64(0.28),
            rms_inventory_position_i: T::from_f64(42.0) + x[3],
            inventory_mean_reversion_speed_kappa: T::from_f64(8.5),
            intraday_volatility_sigma: T::from_f64(0.018),
        },
    );

    let ps_semi = ql_dml::evaluate_patton_sheppard_good_bad_realized_semivariance(
        &ql_dml::PattonSheppardRealizedSemivarianceSpec {
            upside_realized_semivariance_rs_plus: T::from_f64(0.000085) + dx0 * T::from_f64(1e-4),
            downside_realized_semivariance_rs_minus: T::from_f64(0.000165)
                + dx1 * T::from_f64(1e-4),
            weekly_realized_variance_rv_w: T::from_f64(0.000210) + dx2 * T::from_f64(1e-4),
            monthly_realized_variance_rv_m: T::from_f64(0.000190) + dx3 * T::from_f64(1e-4),
            upside_semivariance_loading_beta_plus: T::from_f64(0.12),
            downside_semivariance_loading_beta_minus: T::from_f64(0.58),
        },
    );

    let bksy_lrr = ql_models::evaluate_bansal_kiku_shaliastovich_yaron_macro_volatility_lrr(
        &ql_models::BansalKikuShaliastovichYaronVolatilityLrrSpec {
            relative_risk_aversion_gamma: T::from_f64(7.5) + x[0],
            intertemporal_elasticity_psi: T::from_f64(1.5) + dx1 * T::from_f64(5.0),
            growth_news_persistence_rho_x: T::from_f64(0.975),
            volatility_persistence_nu_sigma: T::from_f64(0.985),
            spot_macro_variance_sigma2: T::from_f64(0.000064) + dx2 * T::from_f64(1e-4),
            volatility_of_variance_sigma_w: T::from_f64(0.00025) + dx3 * T::from_f64(1e-4),
            dividend_leverage_phi_d: T::from_f64(3.2),
        },
    );

    [
        w_tp.total_nominal_term_premium_bps * T::from_f64(0.02),
        dfk_tips.true_expected_inflation_bps * T::from_f64(0.01),
        cnv_cred.illiquidity_and_bankruptcy_friction_wedge_bps * T::from_f64(0.02),
        btx_tail.predicted_market_excess_return * T::from_f64(10.0),
        pl_csa.multicurrency_ctd_colva * T::from_f64(0.5),
        bp_fin.financialized_futures_price * T::from_f64(0.05),
        mtsv_fx.total_fomc_announcement_fx_premium_bps * T::from_f64(0.05),
        kw_bar.first_passage_laplace_transform * T::from_f64(5.0),
        alz_max.expected_out_of_sample_sharpe_ratio * T::from_f64(5.0),
        menk_hft.net_hft_market_making_profit * T::from_f64(0.2),
        ps_semi.shar_realized_variance_forecast * T::from_f64(2_000.0),
        bksy_lrr.total_bksy_equity_risk_premium * T::from_f64(10.0),
    ]
}

def_dual4_benchmark! { [12] benchmark_wright_inflation_uncertainty_damico_fan_kitsul_tips_liquidity_culp_nozawa_veronesi_pseudo_firm_bollerslev_todorov_xu_tail_predictability_piterbarg_lou_multicurrency_csa_ctd_basak_pavlova_commodity_financialization_mueller_tahbaz_salehi_vedolin_fomc_fx_kou_wang_jump_first_passage_barrier_ao_li_zheng_maxser_portfolio_menkveld_multi_venue_hft_patton_sheppard_realized_semivariance_bksy_macro_volatility_lrr => "83_wright_inflation_uncertainty_damico_fan_kitsul_tips_liquidity_culp_nozawa_veronesi_pseudo_firm_bollerslev_todorov_xu_tail_predictability_piterbarg_lou_multicurrency_csa_ctd_basak_pavlova_commodity_financialization_mueller_tahbaz_salehi_vedolin_fomc_fx_kou_wang_jump_first_passage_barrier_ao_li_zheng_maxser_portfolio_menkveld_multi_venue_hft_patton_sheppard_realized_semivariance_bksy_macro_volatility_lrr", "Wright-Inflation-Uncertainty / DAmico-Fan-Kitsul-TIPS-Liquidity / Culp-Nozawa-Veronesi-Pseudo-Firm / Bollerslev-Todorov-Xu-Tail-Predictability / Piterbarg-Lou-Multicurrency-CSA-CTD / Basak-Pavlova-Commodity-Financialization / Mueller-Tahbaz-Salehi-Vedolin-FOMC-FX / Kou-Wang-Jump-First-Passage-Barrier / Ao-Li-Zheng-MAXSER-Portfolio / Menkveld-Multi-Venue-HFT / Patton-Sheppard-Realized-Semivariance / BKSY-Macro-Volatility-LRR AD", 1e-3, wright_inflation_uncertainty_damico_fan_kitsul_tips_liquidity_culp_nozawa_veronesi_pseudo_firm_bollerslev_todorov_xu_tail_predictability_piterbarg_lou_multicurrency_csa_ctd_basak_pavlova_commodity_financialization_mueller_tahbaz_salehi_vedolin_fomc_fx_kou_wang_jump_first_passage_barrier_ao_li_zheng_maxser_portfolio_menkveld_multi_venue_hft_patton_sheppard_realized_semivariance_bksy_macro_volatility_lrr_workloads }

pub fn duffie_singleton_swap_spread_chen_lesmond_wei_lot_illiquidity_giesecke_longstaff_schaefer_strebulaev_default_regime_drechsler_yaron_uncertainty_jump_vrp_glasserman_yang_entropy_wwr_cva_hamilton_wu_affine_commodity_premia_hassan_country_size_currency_safety_linetsky_whittaker_spectral_asian_barillas_shanken_factor_squared_sharpe_giglio_kelly_pruitt_systemic_pqr_mancini_threshold_realized_variance_constantinides_duffie_heterogeneous_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let dx0 = x[0] * T::from_f64(0.01);
    let dx1 = x[1] * T::from_f64(0.01);
    let dx2 = x[2] * T::from_f64(0.01);
    let dx3 = x[3] * T::from_f64(0.01);

    let ds_swap = ql_curves::evaluate_duffie_singleton_swap_spread_credit_liquidity(
        &ql_curves::DuffieSingletonSwapSpreadCreditLiquiditySpec {
            spot_interbank_credit_loss_rate_sc: T::from_f64(0.0024) + dx0 * T::from_f64(0.05),
            long_run_credit_loss_rate_theta_c: T::from_f64(0.0018),
            credit_mean_reversion_kappa_c: T::from_f64(0.35) + dx1,
            spot_treasury_specialness_convenience_sl: T::from_f64(0.0019) + dx2 * T::from_f64(0.05),
            long_run_liquidity_convenience_theta_l: T::from_f64(0.0014),
            liquidity_mean_reversion_kappa_l: T::from_f64(0.65),
            credit_liquidity_covariance_psi: T::from_f64(0.000015),
            maturity_years_tau: T::from_f64(5.0) + x[3],
        },
    );

    let clw_lot = ql_fixed_income::evaluate_chen_lesmond_wei_lot_zero_return_bond_illiquidity(
        &ql_fixed_income::ChenLesmondWeiLotBondIlliquiditySpec {
            zero_return_day_proportion_z: T::from_f64(0.28) + dx0,
            latent_daily_return_volatility_sigma: T::from_f64(0.0045) + dx1 * T::from_f64(0.05),
            quoted_bid_ask_spread_bps: T::from_f64(36.0) + x[2],
            bond_maturity_years_d: T::from_f64(6.5) + x[3],
            issuer_leverage_ratio_l: T::from_f64(0.42),
            lot_yield_spread_loading_beta: T::from_f64(0.85),
        },
    );

    let glss_def = ql_credit::evaluate_giesecke_longstaff_schaefer_strebulaev_default_regime(
        &ql_credit::GieseckeLongstaffSchaeferStrebulaevDefaultSpec {
            low_regime_hazard_rate_lambda_l: T::from_f64(0.0035) + dx0 * T::from_f64(0.05),
            high_regime_hazard_rate_lambda_h: T::from_f64(0.0420) + dx1 * T::from_f64(0.1),
            equity_market_volatility_sigma_eq: T::from_f64(0.24) + dx2,
            trailing_equity_return_r_eq: T::from_f64(-0.05) + dx3,
            real_gdp_growth_rate_g: T::from_f64(0.015),
            loss_given_default_lgd: T::from_f64(0.55),
        },
    );

    let dy_vrp = ql_vol::evaluate_drechsler_yaron_uncertainty_jump_variance_premium(
        &ql_vol::DrechslerYaronUncertaintyJumpVrpSpec {
            spot_macro_variance_sigma2: T::from_f64(0.0025) + dx0 * T::from_f64(0.02),
            jump_intensity_variance_slope_l1: T::from_f64(320.0) + x[1],
            effective_jump_risk_aversion_gamma: T::from_f64(8.5) + x[2],
            mean_variance_jump_size_mu_j: T::from_f64(0.018) + dx3 * T::from_f64(0.1),
            growth_jump_volatility_sigma_jx: T::from_f64(0.045),
            market_variance_leverage_beta: T::from_f64(1.85),
        },
    );

    let gy_wwr = ql_xva::evaluate_glasserman_yang_entropy_bounded_wrong_way_cva(
        &ql_xva::GlassermanYangEntropyBoundedWwrCvaSpec {
            baseline_expected_exposure_mu_e: T::from_f64(45.0) + x[0],
            exposure_volatility_sigma_e: T::from_f64(28.0) + x[1],
            counterparty_default_probability_pd: T::from_f64(0.045) + dx2 * T::from_f64(0.2),
            loss_given_default_lgd: T::from_f64(0.60),
            kl_divergence_radius_eta: T::from_f64(0.08) + dx3,
        },
    );

    let hw_comm = ql_commodities::evaluate_hamilton_wu_affine_commodity_index_risk_premium(
        &ql_commodities::HamiltonWuAffineCommodityRiskPremiumSpec {
            commercial_net_short_hedging_h: T::from_f64(0.42) + dx0,
            financial_index_long_share_i: T::from_f64(0.25) + dx1,
            arbitrageur_risk_aversion_gamma: T::from_f64(2.80) + x[2] * T::from_f64(0.1),
            futures_factor_volatility_sigma_f: T::from_f64(0.30) + dx3,
            curve_mean_reversion_kappa_f: T::from_f64(0.45),
            contract_maturity_years_tau: T::from_f64(0.50),
        },
    );

    let has_fx = ql_fx::evaluate_hassan_country_size_currency_safety_premium(
        &ql_fx::HassanCountrySizeCurrencySafetySpec {
            large_economy_wealth_share_omega_l: T::from_f64(0.28) + dx0,
            small_economy_wealth_share_omega_s: T::from_f64(0.03) + dx1 * T::from_f64(0.2),
            nontraded_goods_expenditure_share: T::from_f64(0.58) + dx2,
            relative_risk_aversion_gamma: T::from_f64(6.0) + x[3] * T::from_f64(0.1),
            nontraded_shock_volatility_sigma_nt: T::from_f64(0.065),
            currency_union_size_increment_domega: T::from_f64(0.12),
        },
    );

    let lin_asian = ql_exotics::evaluate_linetsky_whittaker_spectral_asian_option(
        &ql_exotics::LinetskyWhittakerSpectralAsianSpec {
            spot_price_s0: T::from_f64(100.0) + x[0],
            strike_price_k: T::from_f64(98.0) + x[1],
            risk_free_rate_r: T::from_f64(0.055) + dx2 * T::from_f64(0.2),
            dividend_yield_q: T::from_f64(0.015),
            volatility_sigma: T::from_f64(0.24) + dx3,
            maturity_years_t: T::from_f64(1.0),
        },
    );

    let bs_fac = ql_portfolio::evaluate_barillas_shanken_nested_factor_model_squared_sharpe(
        &ql_portfolio::BarillasShankenFactorComparisonSpec {
            benchmark_factor_squared_sharpe_theta_a2: T::from_f64(0.085) + dx0,
            candidate_factor_spanning_alpha: T::from_f64(0.0065) + dx1 * T::from_f64(0.05),
            candidate_factor_residual_volatility_sigma_e: T::from_f64(0.032)
                + dx2 * T::from_f64(0.2),
            sample_size_t: T::from_f64(360.0) + x[3],
            prior_variance_multiplier_c: T::from_f64(2.50),
        },
    );

    let gkp_pqr = ql_portfolio::evaluate_giglio_kelly_pruitt_partial_quantile_macro_downside(
        &ql_portfolio::GiglioKellyPruittSystemicDownsideSpec {
            covar_mes_tail_indicator_s1: T::from_f64(1.45) + x[0] * T::from_f64(0.1),
            srisk_capital_shortfall_indicator_s2: T::from_f64(1.20) + x[1] * T::from_f64(0.1),
            credit_funding_illiquidity_indicator_s3: T::from_f64(1.60) + x[2] * T::from_f64(0.1),
            unconditional_macro_growth_mean_mu: T::from_f64(0.022),
            baseline_macro_volatility_sigma_y: T::from_f64(0.015) + dx3 * T::from_f64(0.1),
            pqr_downside_quantile_slope_beta: T::from_f64(0.018),
        },
    );

    let man_trv = ql_dml::evaluate_mancini_threshold_realized_bipower_jump_separation(
        &ql_dml::ManciniThresholdRealizedVarianceSpec {
            total_realized_variance_rv: T::from_f64(0.000285) + dx0 * T::from_f64(1e-4),
            bipower_variation_proxy_bv: T::from_f64(0.000210) + dx1 * T::from_f64(1e-4),
            jump_candidate_squared_sum_jcand: T::from_f64(0.000072) + dx2 * T::from_f64(1e-4),
            threshold_multiplier_c_theta: T::from_f64(3.50) + x[3] * T::from_f64(0.1),
            sampling_interval_delta_n: T::from_f64(0.0128),
            integrated_quarticity_iq: T::from_f64(0.00000014),
        },
    );

    let cd_sdf = ql_models::evaluate_constantinides_duffie_heterogeneous_idiosyncratic_sdf(
        &ql_models::ConstantinidesDuffieHeterogeneousSdfSpec {
            subjective_discount_factor_beta: T::from_f64(0.985),
            relative_risk_aversion_gamma: T::from_f64(4.5) + x[0] * T::from_f64(0.1),
            aggregate_consumption_growth_dc: T::from_f64(-0.012) + dx1 * T::from_f64(0.2),
            baseline_idiosyncratic_variance_y02: T::from_f64(0.0085) + dx2 * T::from_f64(0.1),
            countercyclical_variance_slope_b: T::from_f64(0.65) + dx3,
            aggregate_consumption_volatility_sigma_c: T::from_f64(0.022),
        },
    );

    [
        ds_swap.total_swap_spread_bps * T::from_f64(0.02),
        clw_lot.lot_corporate_yield_spread_component_bps * T::from_f64(0.02),
        glss_def.secular_regime_credit_spread_bps * T::from_f64(0.02),
        dy_vrp.drechsler_yaron_variance_risk_premium * T::from_f64(10.0),
        gy_wwr.worst_case_entropy_wwr_cva * T::from_f64(0.2),
        hw_comm.net_futures_risk_premium * T::from_f64(10.0),
        has_fx.systemic_size_currency_premium_bps * T::from_f64(0.05),
        lin_asian.linetsky_spectral_asian_call_price * T::from_f64(0.2),
        bs_fac.log_bayes_factor_augmented_vs_benchmark * T::from_f64(0.5),
        gkp_pqr.conditional_5pct_macro_growth_quantile * T::from_f64(20.0),
        man_trv.threshold_realized_variance_trv * T::from_f64(2_000.0),
        cd_sdf.constantinides_duffie_sdf * T::from_f64(2.0),
    ]
}

def_dual4_benchmark! { [12] benchmark_duffie_singleton_swap_spread_chen_lesmond_wei_lot_illiquidity_giesecke_longstaff_schaefer_strebulaev_default_regime_drechsler_yaron_uncertainty_jump_vrp_glasserman_yang_entropy_wwr_cva_hamilton_wu_affine_commodity_premia_hassan_country_size_currency_safety_linetsky_whittaker_spectral_asian_barillas_shanken_factor_squared_sharpe_giglio_kelly_pruitt_systemic_pqr_mancini_threshold_realized_variance_constantinides_duffie_heterogeneous_sdf => "84_duffie_singleton_swap_spread_chen_lesmond_wei_lot_illiquidity_giesecke_longstaff_schaefer_strebulaev_default_regime_drechsler_yaron_uncertainty_jump_vrp_glasserman_yang_entropy_wwr_cva_hamilton_wu_affine_commodity_premia_hassan_country_size_currency_safety_linetsky_whittaker_spectral_asian_barillas_shanken_factor_squared_sharpe_giglio_kelly_pruitt_systemic_pqr_mancini_threshold_realized_variance_constantinides_duffie_heterogeneous_sdf", "Duffie-Singleton-Swap-Spread / Chen-Lesmond-Wei-LOT-Illiquidity / GLSS-Default-Regime / Drechsler-Yaron-Uncertainty-Jump-VRP / Glasserman-Yang-Entropy-WWR-CVA / Hamilton-Wu-Affine-Commodity-Premia / Hassan-Country-Size-Currency-Safety / Linetsky-Whittaker-Spectral-Asian / Barillas-Shanken-Factor-Squared-Sharpe / Giglio-Kelly-Pruitt-Systemic-PQR / Mancini-Threshold-Realized-Variance / Constantinides-Duffie-Heterogeneous-SDF AD", 1e-3, duffie_singleton_swap_spread_chen_lesmond_wei_lot_illiquidity_giesecke_longstaff_schaefer_strebulaev_default_regime_drechsler_yaron_uncertainty_jump_vrp_glasserman_yang_entropy_wwr_cva_hamilton_wu_affine_commodity_premia_hassan_country_size_currency_safety_linetsky_whittaker_spectral_asian_barillas_shanken_factor_squared_sharpe_giglio_kelly_pruitt_systemic_pqr_mancini_threshold_realized_variance_constantinides_duffie_heterogeneous_sdf_workloads }

pub fn bikbov_chernov_macro_yield_krishnamurthy_vissing_jorgensen_treasury_convenience_bhamra_kuehn_strebulaev_credit_equity_pan_implicit_jump_fear_vrp_bo_capponi_contagion_bilateral_cva_singleton_commodity_investor_flows_verdelhan_habit_fx_premium_davydov_linetsky_cev_barrier_demiguel_garlappi_uppal_naive_diversification_engle_manganelli_asymmetric_caviar_barndorff_nielsen_multipower_variation_clt_kogan_papanikolaou_ist_shock_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let dx0 = x[0] * T::from_f64(0.01);
    let dx1 = x[1] * T::from_f64(0.01);
    let dx2 = x[2] * T::from_f64(0.01);
    let dx3 = x[3] * T::from_f64(0.01);

    let bc_yield = ql_curves::evaluate_bikbov_chernov_macro_yield_curve_projection(
        &ql_curves::BikbovChernovMacroYieldCurveSpec {
            real_activity_factor_g: T::from_f64(-0.008) + dx0 * T::from_f64(0.2),
            inflation_factor_pi: T::from_f64(0.026) + dx1 * T::from_f64(0.2),
            latent_financial_factor_fl: T::from_f64(0.012) + dx2 * T::from_f64(0.2),
            real_activity_decay_kappa_g: T::from_f64(0.55),
            inflation_decay_kappa_pi: T::from_f64(0.18),
            latent_decay_kappa_l: T::from_f64(0.35),
            unconditional_short_rate_r0: T::from_f64(0.022) + dx3 * T::from_f64(0.1),
            maturity_years_tau: T::from_f64(10.0),
        },
    );

    let kvj_tsy =
        ql_fixed_income::evaluate_krishnamurthy_vissing_jorgensen_treasury_convenience_yield(
            &ql_fixed_income::KrishnamurthyVissingJorgensenTreasuryConvenienceSpec {
                treasury_debt_to_gdp_ratio_d: T::from_f64(0.65) + dx0,
                convenience_asymptote_bps_b: T::from_f64(165.0) + x[1],
                debt_supply_saturation_slope_eta: T::from_f64(1.45) + dx2,
                liquidity_share_of_convenience_omega: T::from_f64(0.62) + dx3,
                volatility_demand_shifter_v: T::from_f64(0.22),
                cyclical_default_spread_bps: T::from_f64(115.0),
            },
        );

    let bks_cred = ql_credit::evaluate_bhamra_kuehn_strebulaev_macro_default_boundary_spread(
        &ql_credit::BhamraKuehnStrebulaevCreditEquitySpec {
            cash_flow_coverage_ratio_x: T::from_f64(2.35) + dx0 * T::from_f64(5.0),
            cash_flow_volatility_sigma_x: T::from_f64(0.26) + dx1,
            risk_free_rate_r: T::from_f64(0.045) + dx2 * T::from_f64(0.2),
            risk_neutral_recession_weight_q: T::from_f64(0.32) + dx3,
            relative_risk_aversion_gamma: T::from_f64(7.5),
            bankruptcy_deadweight_loss_alpha: T::from_f64(0.45),
        },
    );

    let pan_vrp = ql_vol::evaluate_pan_implicit_jump_fear_volatility_risk_premia(
        &ql_vol::PanImplicitJumpFearVrpSpec {
            spot_diffusive_variance_v: T::from_f64(0.0225) + dx0 * T::from_f64(0.1),
            jump_intensity_variance_slope_lambda1: T::from_f64(16.5) + x[1],
            physical_mean_jump_size_mu_p: T::from_f64(-0.025) + dx2 * T::from_f64(0.2),
            risk_neutral_mean_jump_size_mu_q: T::from_f64(-0.145) + dx3 * T::from_f64(0.5),
            jump_size_volatility_sigma_j: T::from_f64(0.065),
            diffusive_variance_risk_price_eta_v: T::from_f64(0.28),
        },
    );

    let bc_cva = ql_xva::evaluate_bo_capponi_portfolio_contagion_bilateral_cva(
        &ql_xva::BoCapponiContagionBilateralCvaSpec {
            portfolio_notional_exposure_n: T::from_f64(250.0) + x[0],
            counterparty_baseline_hazard_lambda_c: T::from_f64(0.018) + dx1 * T::from_f64(0.1),
            institution_baseline_hazard_lambda_i: T::from_f64(0.009) + dx2 * T::from_f64(0.05),
            reference_to_counterparty_contagion_alpha: T::from_f64(0.45) + dx3,
            portfolio_reference_hazard_lambda_ref: T::from_f64(0.024),
            horizon_years_t: T::from_f64(5.0),
        },
    );

    let sing_flow = ql_commodities::evaluate_singleton_commodity_investor_flow_boom_bust(
        &ql_commodities::SingletonCommodityInvestorFlowSpec {
            thirteen_week_index_flow_growth_di: T::from_f64(0.14) + dx0,
            dealer_margin_repo_growth_dr: T::from_f64(0.09) + dx1,
            money_manager_spread_position_smm: T::from_f64(0.18) + dx2,
            physical_inventory_tightness_z: T::from_f64(0.08) + dx3,
            baseline_convenience_slope_b0: T::from_f64(0.035),
            informational_dispersion_multiplier_psi: T::from_f64(1.35),
        },
    );

    let verd_fx = ql_fx::evaluate_verdelhan_external_habit_fx_forward_premium(
        &ql_fx::VerdelhanHabitExchangeRateSpec {
            domestic_surplus_consumption_ratio_sd: T::from_f64(0.048) + dx0 * T::from_f64(0.1),
            foreign_surplus_consumption_ratio_sf: T::from_f64(0.068) + dx1 * T::from_f64(0.1),
            steady_state_surplus_ratio_sbar: T::from_f64(0.058) + dx2 * T::from_f64(0.1),
            utility_curvature_gamma: T::from_f64(2.20) + x[3] * T::from_f64(0.1),
            consumption_volatility_sigma_c: T::from_f64(0.015),
            international_trade_cost_wedge_tau: T::from_f64(0.25),
        },
    );

    let dl_cev = ql_exotics::evaluate_davydov_linetsky_cev_eigenfunction_barrier_option(
        &ql_exotics::DavydovLinetskyCevBarrierSpec {
            spot_price_s0: T::from_f64(100.0) + x[0],
            strike_price_k: T::from_f64(98.0) + x[1],
            upper_knockout_barrier_u: T::from_f64(128.0) + x[2],
            risk_free_rate_r: T::from_f64(0.045),
            local_volatility_at_spot_sigma0: T::from_f64(0.24) + dx3,
            cev_elasticity_beta: T::from_f64(-0.65),
            maturity_years_t: T::from_f64(1.0),
        },
    );

    let dgu_naive = ql_portfolio::evaluate_demiguel_garlappi_uppal_naive_vs_sample_sharpe_loss(
        &ql_portfolio::DeMiguelGarlappiUppalNaiveDiversificationSpec {
            asset_count_n: T::from_f64(25.0) + x[0],
            sample_window_t: T::from_f64(120.0) + x[1],
            true_tangency_squared_sharpe_theta_star2: T::from_f64(0.22) + dx2,
            naive_equal_weight_squared_sharpe_theta_ew2: T::from_f64(0.14) + dx3,
            investor_risk_aversion_gamma: T::from_f64(3.0),
        },
    );

    let em_caviar = ql_portfolio::evaluate_engle_manganelli_asymmetric_slope_caviar_quantile(
        &ql_portfolio::EngleManganelliAsymmetricCaviarSpec {
            lagged_var_quantile_q_prev: T::from_f64(0.024) + dx0 * T::from_f64(0.1),
            lagged_portfolio_return_r_prev: T::from_f64(-0.018) + dx1 * T::from_f64(0.1),
            caviar_intercept_beta0: T::from_f64(0.0012),
            autoregressive_persistence_beta1: T::from_f64(0.86) + dx2,
            positive_return_slope_beta2: T::from_f64(0.08),
            negative_return_slope_beta3: T::from_f64(0.34) + dx3,
        },
    );

    let bn_mpv = ql_dml::evaluate_barndorff_nielsen_multipower_variation_clt(
        &ql_dml::BarndorffNielsenMultipowerVariationCltSpec {
            raw_tripower_quarticity_sum: T::from_f64(0.000000048) + dx0 * T::from_f64(1e-8),
            raw_quadpower_quarticity_sum: T::from_f64(0.000000037) + dx1 * T::from_f64(1e-8),
            realized_bipower_variation_bv: T::from_f64(0.000185) + dx2 * T::from_f64(1e-4),
            total_realized_variance_rv: T::from_f64(0.000245) + dx3 * T::from_f64(1e-4),
            intraday_sample_count_n: T::from_f64(78.0),
        },
    );

    let kp_ist = ql_models::evaluate_kogan_papanikolaou_investment_specific_technology_sdf(
        &ql_models::KoganPapanikolaouIstShockSdfSpec {
            disembodied_tfp_price_of_risk_gamma_z: T::from_f64(3.20) + x[0] * T::from_f64(0.1),
            ist_negative_price_of_risk_gamma_x: T::from_f64(2.60) + x[1] * T::from_f64(0.1),
            tfp_shock_volatility_sigma_z: T::from_f64(0.14) + dx2,
            ist_shock_volatility_sigma_x: T::from_f64(0.16) + dx3,
            growth_firm_pvgo_share_fg: T::from_f64(0.68),
            value_firm_pvgo_share_fv: T::from_f64(0.18),
        },
    );

    [
        bc_yield.total_nominal_yield_bps * T::from_f64(0.01),
        kvj_tsy.predicted_baa_treasury_spread_bps * T::from_f64(0.02),
        bks_cred.unified_bks_credit_spread_bps * T::from_f64(0.02),
        pan_vrp.total_pan_variance_risk_premium * T::from_f64(20.0),
        bc_cva.net_bo_capponi_bilateral_cva * T::from_f64(0.5),
        sing_flow.flow_predicted_futures_excess_return * T::from_f64(10.0),
        verd_fx.expected_habit_fx_excess_return_bps * T::from_f64(0.02),
        dl_cev.davydov_linetsky_cev_up_and_out_call_price * T::from_f64(0.2),
        dgu_naive.naive_over_sample_ce_advantage * T::from_f64(10.0),
        em_caviar.implied_caviar_expected_shortfall * T::from_f64(20.0),
        bn_mpv.multipower_clt_jump_z_statistic * T::from_f64(0.5),
        kp_ist.unconditional_capm_value_alpha * T::from_f64(10.0),
    ]
}

def_dual4_benchmark! { [12] benchmark_bikbov_chernov_macro_yield_krishnamurthy_vissing_jorgensen_treasury_convenience_bhamra_kuehn_strebulaev_credit_equity_pan_implicit_jump_fear_vrp_bo_capponi_contagion_bilateral_cva_singleton_commodity_investor_flows_verdelhan_habit_fx_premium_davydov_linetsky_cev_barrier_demiguel_garlappi_uppal_naive_diversification_engle_manganelli_asymmetric_caviar_barndorff_nielsen_multipower_variation_clt_kogan_papanikolaou_ist_shock_sdf => "85_bikbov_chernov_macro_yield_krishnamurthy_vissing_jorgensen_treasury_convenience_bhamra_kuehn_strebulaev_credit_equity_pan_implicit_jump_fear_vrp_bo_capponi_contagion_bilateral_cva_singleton_commodity_investor_flows_verdelhan_habit_fx_premium_davydov_linetsky_cev_barrier_demiguel_garlappi_uppal_naive_diversification_engle_manganelli_asymmetric_caviar_barndorff_nielsen_multipower_variation_clt_kogan_papanikolaou_ist_shock_sdf", "Bikbov-Chernov-Macro-Yield / KVJ-Treasury-Convenience / BKS-Credit-Equity / Pan-Implicit-Jump-Fear-VRP / Bo-Capponi-Contagion-BCVA / Singleton-Commodity-Investor-Flows / Verdelhan-Habit-FX-Premium / Davydov-Linetsky-CEV-Barrier / DeMiguel-Garlappi-Uppal-Naive-1N / Engle-Manganelli-Asymmetric-CAViaR / BNGJPS-Multipower-Variation-CLT / Kogan-Papanikolaou-IST-Shock-SDF AD", 1e-3, bikbov_chernov_macro_yield_krishnamurthy_vissing_jorgensen_treasury_convenience_bhamra_kuehn_strebulaev_credit_equity_pan_implicit_jump_fear_vrp_bo_capponi_contagion_bilateral_cva_singleton_commodity_investor_flows_verdelhan_habit_fx_premium_davydov_linetsky_cev_barrier_demiguel_garlappi_uppal_naive_diversification_engle_manganelli_asymmetric_caviar_barndorff_nielsen_multipower_variation_clt_kogan_papanikolaou_ist_shock_sdf_workloads }

pub fn ang_piazzesi_macro_var_he_kelly_manela_intermediary_bond_hackbarth_miao_morellec_regime_credit_bates_two_factor_crash_skew_cont_minca_cds_network_xva_henderson_pearson_wang_cln_hedging_maggiori_financial_fragility_fx_kou_petrella_laplace_lookback_britten_jones_tangency_ols_back_baruch_glosten_kyle_andersen_dobrev_schaumburg_medrv_barro_rietz_rare_disaster_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let dx0 = x[0] * T::from_f64(0.01);
    let dx1 = x[1] * T::from_f64(0.01);
    let dx2 = x[2] * T::from_f64(0.01);
    let dx3 = x[3] * T::from_f64(0.01);

    let ap_var = ql_curves::evaluate_ang_piazzesi_macro_var_term_structure(
        &ql_curves::AngPiazzesiMacroVarTermStructureSpec {
            inflation_factor_pi: T::from_f64(0.018) + dx0 * T::from_f64(0.2),
            real_activity_factor_yg: T::from_f64(0.009) + dx1 * T::from_f64(0.2),
            latent_level_slope_factor_l: T::from_f64(0.014) + dx2 * T::from_f64(0.2),
            physical_macro_persistence_phi_p: T::from_f64(0.84),
            market_price_of_risk_slope_lambda1: T::from_f64(-0.45),
            unconditional_short_rate_delta0: T::from_f64(0.025) + dx3 * T::from_f64(0.1),
            maturity_quarters_n: T::from_f64(20.0),
        },
    );

    let hkm_bond = ql_fixed_income::evaluate_he_kelly_manela_intermediary_capital_bond_spread(
        &ql_fixed_income::HeKellyManelaIntermediaryBondSpreadSpec {
            primary_dealer_capital_ratio_eta: T::from_f64(0.062) + dx0 * T::from_f64(0.2),
            baseline_dealer_risk_aversion_gamma0: T::from_f64(2.15) + dx1,
            intermediary_capital_shock_vol_sigma_eta: T::from_f64(0.068) + dx2 * T::from_f64(0.2),
            bond_intermediary_capital_beta: T::from_f64(0.48) + dx3,
            bond_market_wealth_beta: T::from_f64(0.22),
            expected_default_loss_bps: T::from_f64(55.0),
        },
    );

    let hmm_cred = ql_credit::evaluate_hackbarth_miao_morellec_regime_capital_structure_spread(
        &ql_credit::HackbarthMiaoMorellecRegimeCreditSpec {
            idiosyncratic_cashflow_coverage_x: T::from_f64(2.15) + dx0,
            expansion_cashflow_multiplier_alpha_h: T::from_f64(1.22) + dx1,
            recession_cashflow_multiplier_alpha_l: T::from_f64(0.78) + dx2,
            expansion_to_recession_hazard_lambda_hl: T::from_f64(0.24),
            recession_to_expansion_hazard_lambda_lh: T::from_f64(0.65),
            idiosyncratic_volatility_sigma_x: T::from_f64(0.25) + dx3,
        },
    );

    let bates_2f = ql_vol::evaluate_bates_two_factor_crash_fear_skew_varswap(
        &ql_vol::BatesTwoFactorCrashFearSkewSpec {
            fast_variance_factor_v1: T::from_f64(0.014) + dx0 * T::from_f64(0.1),
            persistent_variance_factor_v2: T::from_f64(0.018) + dx1 * T::from_f64(0.1),
            diffusive_leverage_skew_slope_psi: T::from_f64(-0.26) + dx2,
            crash_jump_intensity_slope_lambda_v: T::from_f64(14.0) + x[3],
            crash_jump_mean_mu_j: T::from_f64(-0.11),
            crash_jump_std_delta_j: T::from_f64(0.075),
        },
    );

    let cm_xva = ql_xva::evaluate_cont_minca_cds_network_clearing_spiral_xva(
        &ql_xva::ContMincaCdsNetworkClearingXvaSpec {
            gross_network_cds_notional_g: T::from_f64(1_200.0) + x[0],
            multilateral_compression_ratio_nu: T::from_f64(0.65) + dx1,
            reference_credit_shock_fraction_delta: T::from_f64(0.14),
            dealer_liquid_collateral_buffer_b: T::from_f64(32.0) + x[2],
            network_receivables_spectral_radius_rho: T::from_f64(0.42) + dx3,
            fire_sale_deadweight_loss_alpha: T::from_f64(0.35),
        },
    );

    let hpw_cln = ql_commodities::evaluate_henderson_pearson_wang_commodity_linked_note_hedging(
        &ql_commodities::HendersonPearsonWangClnHedgingSpec {
            cln_issuance_notional_musd: T::from_f64(65.0) + x[0],
            embedded_note_futures_delta: T::from_f64(0.92) + dx1,
            futures_open_interest_depth_musd: T::from_f64(1_850.0) + x[2],
            arbitrageur_risk_aversion_gamma: T::from_f64(4.5),
            daily_commodity_volatility_sigma_c: T::from_f64(0.019),
            post_pricing_reversal_fraction_theta: T::from_f64(0.32) + dx3,
        },
    );

    let magg_fx = ql_fx::evaluate_maggiori_financial_fragility_reserve_currency_discount(
        &ql_fx::MaggioriFinancialFragilityReserveCurrencySpec {
            reserve_intermediary_friction_theta_us: T::from_f64(0.18) + dx0,
            foreign_intermediary_friction_theta_f: T::from_f64(0.52) + dx1,
            global_endowment_volatility_sigma_g: T::from_f64(0.14) + dx2,
            global_financial_fragility_state_z: T::from_f64(0.45) + dx3,
            world_banker_external_leverage_w: T::from_f64(2.35),
            non_tradable_consumption_share_alpha: T::from_f64(0.68),
        },
    );

    let kp_lb = ql_exotics::evaluate_kou_petrella_euler_laplace_lookback_extrema(
        &ql_exotics::KouPetrellaEulerLaplaceLookbackSpec {
            spot_price_s0: T::from_f64(100.0) + x[0],
            realized_running_maximum_m0: T::from_f64(108.0) + x[1],
            risk_free_rate_r: T::from_f64(0.045),
            diffusive_volatility_sigma: T::from_f64(0.22) + dx2,
            jump_variance_contribution_nu_j: T::from_f64(0.012),
            discrete_monitoring_count_m: T::from_f64(52.0) + x[3],
            maturity_years_t: T::from_f64(1.0),
        },
    );

    let bj_tan = ql_portfolio::evaluate_britten_jones_ols_tangency_weight_t_statistic(
        &ql_portfolio::BrittenJonesTangencyRegressionSpec {
            sample_observations_t: T::from_f64(180.0) + x[0],
            risky_asset_count_n: T::from_f64(12.0) + dx1,
            uncentered_regression_ssr: T::from_f64(152.0) + x[2],
            focal_asset_ols_coefficient_bi: T::from_f64(1.85) + dx3,
            inverse_gram_diagonal_qii: T::from_f64(0.72),
        },
    );

    let bb_kyle = ql_portfolio::evaluate_back_baruch_glosten_milgrom_kyle_equivalence(
        &ql_portfolio::BackBaruchGlostenMilgromKyleSpec {
            posterior_high_value_belief_p: T::from_f64(0.42) + dx0,
            noise_trader_arrival_intensity_beta: T::from_f64(18.0) + x[1],
            discrete_order_lot_size_dq: T::from_f64(0.25) + dx2,
            remaining_horizon_tau: T::from_f64(0.75) + dx3,
            fundamental_value_spread_dv: T::from_f64(4.50),
        },
    );

    let ads_medrv = ql_dml::evaluate_andersen_dobrev_schaumburg_medrv_minrv(
        &ql_dml::AndersenDobrevSchaumburgMedRvSpec {
            unscaled_median_squared_return_sum: T::from_f64(0.000125) + dx0 * T::from_f64(1e-4),
            unscaled_minimum_squared_return_sum: T::from_f64(0.000066) + dx1 * T::from_f64(1e-4),
            unscaled_median_quarticity_sum: T::from_f64(0.000000052) + dx2 * T::from_f64(1e-8),
            total_realized_variance_rv: T::from_f64(0.000248) + dx3 * T::from_f64(1e-4),
            intraday_return_count_n: T::from_f64(78.0),
        },
    );

    let barro_sdf = ql_models::evaluate_barro_rietz_rare_macro_disaster_partial_default_sdf(
        &ql_models::BarroRietzRareDisasterSdfSpec {
            disaster_probability_p: T::from_f64(0.017) + dx0 * T::from_f64(0.1),
            disaster_contraction_fraction_b: T::from_f64(0.29) + dx1,
            sovereign_partial_default_loss_qd: T::from_f64(0.06) + dx2 * T::from_f64(0.2),
            relative_risk_aversion_gamma: T::from_f64(4.0) + x[3] * T::from_f64(0.1),
            normal_consumption_volatility_sigma_c: T::from_f64(0.02),
            corporate_leverage_ratio_l: T::from_f64(0.50),
        },
    );

    [
        ap_var.model_implied_nominal_yield_bps * T::from_f64(0.01),
        hkm_bond.total_predicted_corporate_bond_spread_bps * T::from_f64(0.02),
        hmm_cred.hackbarth_miao_morellec_credit_spread_bps * T::from_f64(0.02),
        bates_2f.total_risk_neutral_return_skewness * T::from_f64(2.0),
        cm_xva.systemic_network_xva_charge * T::from_f64(0.1),
        hpw_cln.net_permanent_hedging_price_impact_bps * T::from_f64(0.1),
        magg_fx.total_maggiori_currency_risk_premium_bps * T::from_f64(0.02),
        kp_lb.kou_petrella_discrete_lookback_put_price * T::from_f64(0.2),
        bj_tan.individual_tangency_weight_t_statistic * T::from_f64(1.0),
        bb_kyle.glosten_milgrom_instantaneous_bid_ask_spread * T::from_f64(5.0),
        ads_medrv.nearest_neighbor_jump_test_z_statistic * T::from_f64(0.5),
        barro_sdf.levered_barro_equity_risk_premium * T::from_f64(20.0),
    ]
}

def_dual4_benchmark! { [12] benchmark_ang_piazzesi_macro_var_he_kelly_manela_intermediary_bond_hackbarth_miao_morellec_regime_credit_bates_two_factor_crash_skew_cont_minca_cds_network_xva_henderson_pearson_wang_cln_hedging_maggiori_financial_fragility_fx_kou_petrella_laplace_lookback_britten_jones_tangency_ols_back_baruch_glosten_kyle_andersen_dobrev_schaumburg_medrv_barro_rietz_rare_disaster_sdf => "86_ang_piazzesi_macro_var_he_kelly_manela_intermediary_bond_hackbarth_miao_morellec_regime_credit_bates_two_factor_crash_skew_cont_minca_cds_network_xva_henderson_pearson_wang_cln_hedging_maggiori_financial_fragility_fx_kou_petrella_laplace_lookback_britten_jones_tangency_ols_back_baruch_glosten_kyle_andersen_dobrev_schaumburg_medrv_barro_rietz_rare_disaster_sdf", "Ang-Piazzesi-Macro-VAR / He-Kelly-Manela-Intermediary-Bond / Hackbarth-Miao-Morellec-Regime-Credit / Bates-Two-Factor-Crash-Skew / Cont-Minca-CDS-Network-XVA / Henderson-Pearson-Wang-CLN-Hedging / Maggiori-Financial-Fragility-FX / Kou-Petrella-Laplace-Lookback / Britten-Jones-Tangency-OLS / Back-Baruch-Glosten-Kyle / Andersen-Dobrev-Schaumburg-MedRV / Barro-Rietz-Rare-Disaster-SDF AD", 1e-3, ang_piazzesi_macro_var_he_kelly_manela_intermediary_bond_hackbarth_miao_morellec_regime_credit_bates_two_factor_crash_skew_cont_minca_cds_network_xva_henderson_pearson_wang_cln_hedging_maggiori_financial_fragility_fx_kou_petrella_laplace_lookback_britten_jones_tangency_ols_back_baruch_glosten_kyle_andersen_dobrev_schaumburg_medrv_barro_rietz_rare_disaster_sdf_workloads }

pub fn ludvigson_ng_macro_pca_bond_gurkaynak_sack_wright_tips_breakeven_eom_helwege_huang_structural_spread_bakshi_cao_chen_svj_rate_smile_crepey_sabbagh_song_capital_xva_gorton_rouwenhorst_commodity_rebalancing_burnside_eichenbaum_rebelo_peso_carry_baldi_caramellino_iabichino_ld_barrier_jorion_bayes_stein_shrinkage_artzner_delbaen_kusuoka_coherent_risk_corsi_pirino_reno_threshold_bipower_har_gomes_kogan_zhang_production_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let dx0 = x[0] * T::from_f64(0.01);
    let dx1 = x[1] * T::from_f64(0.01);
    let dx2 = x[2] * T::from_f64(0.01);
    let dx3 = x[3] * T::from_f64(0.01);

    let ln_bond = ql_curves::evaluate_ludvigson_ng_macro_pca_bond_risk_premium(
        &ql_curves::LudvigsonNgMacroPcaBondPremiumSpec {
            real_activity_factor_f1: T::from_f64(-0.85) + dx0,
            inflation_factor_f_pi: T::from_f64(0.65) + dx1,
            stock_market_factor_f8: T::from_f64(0.40) + dx2,
            cochrane_piazzesi_tent_factor_cp: T::from_f64(1.15) + dx3,
            macro_factor_loading_beta_ln: T::from_f64(0.78),
            bond_maturity_years_n: T::from_f64(5.0),
        },
    );

    let gsw_tips =
        ql_fixed_income::evaluate_gurkaynak_sack_wright_tips_breakeven_inflation_decomposition(
            &ql_fixed_income::GurkaynakSackWrightTipsBreakevenSpec {
                nominal_svensson_yield: T::from_f64(0.0425) + dx0 * T::from_f64(0.2),
                tips_real_svensson_yield: T::from_f64(0.0195) + dx1 * T::from_f64(0.2),
                tips_bid_ask_illiquidity_wedge_bps: T::from_f64(28.0) + x[2],
                nominal_on_the_run_repo_specialness_bps: T::from_f64(18.0) + x[3],
                inflation_volatility_sigma_pi: T::from_f64(0.014),
                horizon_years_n: T::from_f64(10.0),
            },
        );

    let ehh_cred = ql_credit::evaluate_eom_helwege_huang_structural_spread_dispersion(
        &ql_credit::EomHelwegeHuangStructuralSpreadSpec {
            market_quasi_leverage_l: T::from_f64(0.32) + dx0,
            stationary_target_leverage_lbar: T::from_f64(0.48) + dx1,
            leverage_mean_reversion_kappa: T::from_f64(0.25) + dx2,
            asset_volatility_sigma_v: T::from_f64(0.24) + dx3,
            rate_asset_correlation_rho: T::from_f64(-0.25),
            write_down_loss_given_default_w: T::from_f64(0.56),
        },
    );

    let bcc_vol = ql_vol::evaluate_bakshi_cao_chen_svj_stochastic_rate_smile(
        &ql_vol::BakshiCaoChenSvjStochasticRateSpec {
            spot_variance_v0: T::from_f64(0.032) + dx0 * T::from_f64(0.1),
            vol_of_vol_sigma_v: T::from_f64(0.38) + dx1,
            spot_vol_correlation_rho: T::from_f64(-0.64) + dx2,
            jump_intensity_lambda_j: T::from_f64(0.65) + dx3,
            jump_mean_mu_j: T::from_f64(-0.09),
            short_rate_volatility_sigma_r: T::from_f64(0.018),
            log_moneyness_k: T::from_f64(-0.12),
        },
    );

    let css_xva = ql_xva::evaluate_crepey_sabbagh_song_capital_funding_kva_fva_overlap(
        &ql_xva::CrepeySabbaghSongCapitalFundingXvaSpec {
            uncollateralized_funding_need_m: T::from_f64(120.0) + x[0],
            economic_capital_at_risk_ec: T::from_f64(45.0) + x[1],
            capital_fungibility_fraction_phi: T::from_f64(0.75) + dx2,
            unsecured_funding_spread_lambda_f: T::from_f64(0.0145) + dx3 * T::from_f64(0.1),
            shareholder_hurdle_rate_h: T::from_f64(0.105),
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let gr_comm =
        ql_commodities::evaluate_gorton_rouwenhorst_commodity_rebalancing_diversification_return(
            &ql_commodities::GortonRouwenhorstCommodityDiversificationSpec {
                constituent_count_k: T::from_f64(28.0) + x[0],
                average_commodity_volatility_sigma: T::from_f64(0.29) + dx1,
                average_pairwise_correlation_rho: T::from_f64(0.16) + dx2,
                average_constituent_roll_yield: T::from_f64(0.018) + dx3 * T::from_f64(0.2),
                inflation_hedge_beta: T::from_f64(2.35),
                unexpected_inflation_shock_pi: T::from_f64(0.012),
            },
        );

    let bekr_fx = ql_fx::evaluate_burnside_eichenbaum_rebelo_hedged_carry_peso_sdf(
        &ql_fx::BurnsideEichenbaumRebeloPesoCarrySpec {
            interest_rate_differential_carry: T::from_f64(0.048) + dx0 * T::from_f64(0.2),
            peso_disaster_probability_p: T::from_f64(0.035) + dx1 * T::from_f64(0.1),
            disaster_currency_depreciation_d: T::from_f64(0.28) + dx2,
            otm_put_option_premium_cost: T::from_f64(0.0085) + dx3 * T::from_f64(0.05),
            otm_put_moneyness_floor_loss: T::from_f64(0.08),
            normal_fx_volatility_sigma: T::from_f64(0.085),
        },
    );

    let bci_bar = ql_exotics::evaluate_baldi_caramellino_iabichino_sharp_large_deviations_barrier(
        &ql_exotics::BaldiCaramellinoIabichinoLargeDeviationsBarrierSpec {
            initial_distance_to_barrier_d0: T::from_f64(0.14) + dx0,
            terminal_distance_to_barrier_d1: T::from_f64(0.11) + dx1,
            local_diffusion_volatility_sigma: T::from_f64(0.24) + dx2,
            step_horizon_dt: T::from_f64(0.25) + dx3,
            barrier_curvature_slope_kappa: T::from_f64(0.35),
            unconditional_call_payoff_value: T::from_f64(11.40),
        },
    );

    let jor_bs = ql_portfolio::evaluate_jorion_bayes_stein_grand_mean_shrinkage_portfolio(
        &ql_portfolio::JorionBayesSteinPortfolioSpec {
            asset_count_n: T::from_f64(18.0) + x[0],
            sample_length_t: T::from_f64(120.0) + x[1],
            focal_asset_sample_mean_yi: T::from_f64(0.115) + dx2,
            min_variance_grand_mean_y0: T::from_f64(0.062) + dx3,
            mahalanobis_mean_dispersion_q: T::from_f64(0.24),
        },
    );

    let adk_risk =
        ql_portfolio::evaluate_artzner_delbaen_kusuoka_coherent_spectral_scenario_envelope(
            &ql_portfolio::ArtznerDelbaenKusuokaCoherentRiskSpec {
                moderate_tail_es_alpha1: T::from_f64(18.5) + x[0],
                extreme_stress_tail_es_alpha2: T::from_f64(31.0) + x[1],
                stress_kusuoka_weight_w: T::from_f64(0.42) + dx2,
                scenario_envelope_ambiguity_radius: T::from_f64(0.14) + dx3,
                diversification_correlation_rho: T::from_f64(0.36),
            },
        );

    let cpr_har = ql_dml::evaluate_corsi_pirino_reno_threshold_bipower_har_jump_forecast(
        &ql_dml::CorsiPirinoRenoThresholdBipowerHarSpec {
            daily_threshold_bipower_tc_d: T::from_f64(0.000165) + dx0 * T::from_f64(1e-4),
            weekly_threshold_bipower_tc_w: T::from_f64(0.000148) + dx1 * T::from_f64(1e-4),
            monthly_threshold_bipower_tc_m: T::from_f64(0.000135) + dx2 * T::from_f64(1e-4),
            threshold_jump_variation_tj: T::from_f64(0.000058) + dx3 * T::from_f64(1e-4),
            daily_continuous_persistence_beta_d: T::from_f64(0.38),
            threshold_jump_forecast_slope_beta_j: T::from_f64(0.19),
        },
    );

    let gkz_sdf = ql_models::evaluate_gomes_kogan_zhang_production_equilibrium_size_bm_sdf(
        &ql_models::GomesKoganZhangProductionCrossSectionSpec {
            book_to_market_ratio_bm: T::from_f64(1.38) + dx0,
            log_market_equity_size: T::from_f64(5.40) + x[1] * T::from_f64(0.1),
            assets_in_place_beta_slope_psi_bm: T::from_f64(0.34) + dx2,
            growth_option_size_slope_psi_size: T::from_f64(0.12) + dx3,
            aggregate_productivity_risk_price_lambda_m: T::from_f64(0.064),
            cyclical_beta_premium_covariance_cov: T::from_f64(0.0085),
        },
    );

    [
        ln_bond.expected_excess_bond_return_bps * T::from_f64(0.02),
        gsw_tips.liquidity_adjusted_expected_inflation_bps * T::from_f64(0.02),
        ehh_cred.cdg_stationary_leverage_spread_bps * T::from_f64(0.02),
        bcc_vol.total_bcc_svsij_implied_volatility * T::from_f64(10.0),
        css_xva.total_crepey_sabbagh_song_fva_kva * T::from_f64(0.1),
        gr_comm.total_expected_geometric_index_return_bps * T::from_f64(0.01),
        bekr_fx.peso_adjusted_carry_sharpe_ratio * T::from_f64(5.0),
        bci_bar.large_deviations_knockout_option_value * T::from_f64(0.2),
        jor_bs.bayes_stein_shrunk_expected_return_bps * T::from_f64(0.01),
        adk_risk.total_coherent_kusuoka_risk_capital * T::from_f64(0.1),
        cpr_har.annualized_har_tc_tj_volatility * T::from_f64(10.0),
        gkz_sdf.unconditional_expected_stock_excess_return_bps * T::from_f64(0.01),
    ]
}

def_dual4_benchmark! { [12] benchmark_ludvigson_ng_macro_pca_bond_gurkaynak_sack_wright_tips_breakeven_eom_helwege_huang_structural_spread_bakshi_cao_chen_svj_rate_smile_crepey_sabbagh_song_capital_xva_gorton_rouwenhorst_commodity_rebalancing_burnside_eichenbaum_rebelo_peso_carry_baldi_caramellino_iabichino_ld_barrier_jorion_bayes_stein_shrinkage_artzner_delbaen_kusuoka_coherent_risk_corsi_pirino_reno_threshold_bipower_har_gomes_kogan_zhang_production_sdf => "87_ludvigson_ng_macro_pca_bond_gurkaynak_sack_wright_tips_breakeven_eom_helwege_huang_structural_spread_bakshi_cao_chen_svj_rate_smile_crepey_sabbagh_song_capital_xva_gorton_rouwenhorst_commodity_rebalancing_burnside_eichenbaum_rebelo_peso_carry_baldi_caramellino_iabichino_ld_barrier_jorion_bayes_stein_shrinkage_artzner_delbaen_kusuoka_coherent_risk_corsi_pirino_reno_threshold_bipower_har_gomes_kogan_zhang_production_sdf", "Ludvigson-Ng-Macro-PCA-Bond / GSW-TIPS-Breakeven / Eom-Helwege-Huang-Structural-Spread / Bakshi-Cao-Chen-SVSI-J-Smile / Crepey-Sabbagh-Song-Capital-XVA / Gorton-Rouwenhorst-Commodity-Rebalancing / BEKR-Peso-Carry / BCI-Large-Deviations-Barrier / Jorion-Bayes-Stein-Shrinkage / Artzner-Delbaen-Kusuoka-Coherent-Risk / Corsi-Pirino-Reno-Threshold-Bipower-HAR / Gomes-Kogan-Zhang-Production-SDF AD", 1e-3, ludvigson_ng_macro_pca_bond_gurkaynak_sack_wright_tips_breakeven_eom_helwege_huang_structural_spread_bakshi_cao_chen_svj_rate_smile_crepey_sabbagh_song_capital_xva_gorton_rouwenhorst_commodity_rebalancing_burnside_eichenbaum_rebelo_peso_carry_baldi_caramellino_iabichino_ld_barrier_jorion_bayes_stein_shrinkage_artzner_delbaen_kusuoka_coherent_risk_corsi_pirino_reno_threshold_bipower_har_gomes_kogan_zhang_production_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline]
pub fn dai_singleton_yang_regime_term_structure_bongaerts_de_jong_driessen_bond_liquidity_chen_collin_dufresne_goldstein_habit_credit_neuberger_realized_skewness_swap_glasserman_young_network_contagion_xva_deaton_laroque_competitive_storage_colacito_croce_long_run_fx_linetsky_spectral_lookback_giglio_xiu_three_pass_pca_predoiu_shaikhet_shreve_lob_execution_bandi_russell_microstructure_sampling_ai_kiku_growth_to_value_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let dsy = ql_curves::evaluate_dai_singleton_yang_regime_shift_term_structure(
        &ql_curves::DaiSingletonYangRegimeShiftTermStructureSpec {
            low_vol_regime_yield: T::from_f64(0.030) + T::from_f64(0.01) * x0,
            high_vol_regime_yield: T::from_f64(0.052) + T::from_f64(0.01) * x1,
            physical_transition_prob: T::from_f64(0.11) + T::from_f64(0.02) * x2,
            regime_shift_risk_price: T::from_f64(0.60) + T::from_f64(0.10) * x3,
            diffusive_risk_premium: T::from_f64(0.0032) + T::from_f64(0.001) * x0,
            maturity_years: T::from_f64(9.5) + x1,
        },
    );

    let bdd = ql_fixed_income::evaluate_bongaerts_de_jong_driessen_corporate_bond_liquidity_spread(
        &ql_fixed_income::BongaertsDeJongDriessenBondLiquiditySpec {
            transaction_cost_half_spread_bps: T::from_f64(40.0) + T::from_f64(5.0) * x0,
            holding_horizon_years: T::from_f64(1.6) + T::from_f64(0.4) * x1,
            systematic_liquidity_beta: T::from_f64(0.80) + T::from_f64(0.10) * x2,
            liquidity_risk_price_bps: T::from_f64(36.0) + T::from_f64(4.0) * x3,
            equity_market_beta: T::from_f64(0.25) + T::from_f64(0.05) * x0,
            speculative_grade_amplification: T::from_f64(0.60) + T::from_f64(0.10) * x1,
        },
    );

    let ccdg = ql_credit::evaluate_chen_collin_dufresne_goldstein_habit_credit_puzzle(
        &ql_credit::ChenCollinDufresneGoldsteinHabitCreditSpec {
            physical_distance_to_default: T::from_f64(2.5) + T::from_f64(0.3) * x0,
            asset_consumption_correlation: T::from_f64(0.38) + T::from_f64(0.08) * x1,
            habit_sharpe_ratio: T::from_f64(0.48) + T::from_f64(0.08) * x2,
            countercyclical_boundary_shift: T::from_f64(0.35) + T::from_f64(0.06) * x3,
            loss_given_default: T::from_f64(0.52) + T::from_f64(0.06) * x0,
            horizon_years: T::from_f64(3.8) + T::from_f64(0.5) * x1,
        },
    );

    let neuberger = ql_vol::evaluate_neuberger_realized_skewness_third_moment_swap(
        &ql_vol::NeubergerRealizedSkewnessSwapSpec {
            realized_return_cubed_sum: T::from_f64(-0.0014) + T::from_f64(0.0002) * x0,
            variance_return_cov_sum: T::from_f64(-0.0030) + T::from_f64(0.0003) * x1,
            implied_third_moment: T::from_f64(-0.0150) - T::from_f64(0.001) * x2,
            realized_variance: T::from_f64(0.034) + T::from_f64(0.004) * x3,
            implied_variance: T::from_f64(0.042) + T::from_f64(0.004) * x0,
        },
    );

    let gy = ql_xva::evaluate_glasserman_young_network_contagion_cva_amplification(
        &ql_xva::GlassermanYoungNetworkContagionXvaSpec {
            financial_connectivity_beta: T::from_f64(0.58) + T::from_f64(0.08) * x0,
            outside_leverage_gamma: T::from_f64(8.0) + x1,
            relative_net_worth_ratio: T::from_f64(1.6) + T::from_f64(0.4) * x2,
            deadweight_bankruptcy_loss: T::from_f64(0.20) + T::from_f64(0.04) * x3,
            standalone_cva_bps: T::from_f64(32.0) + T::from_f64(4.0) * x0,
            shock_tail_exponent: T::from_f64(2.2) + T::from_f64(0.4) * x1,
        },
    );

    let dl = ql_commodities::evaluate_deaton_laroque_competitive_storage_stockout_kink(
        &ql_commodities::DeatonLaroqueCompetitiveStorageSpec {
            spot_price: T::from_f64(82.0) + T::from_f64(4.0) * x2,
            expected_harvest_price: T::from_f64(78.0) + T::from_f64(4.0) * x3,
            real_interest_rate: T::from_f64(0.032) + T::from_f64(0.006) * x0,
            storage_depreciation_rate: T::from_f64(0.042) + T::from_f64(0.006) * x1,
            normalized_inventory: T::from_f64(0.30) + T::from_f64(0.05) * x2,
            harvest_volatility: T::from_f64(0.20) + T::from_f64(0.04) * x3,
        },
    );

    let cc = ql_fx::evaluate_colacito_croce_long_run_risk_real_fx_corr(
        &ql_fx::ColacitoCroceLongRunRiskFxSpec {
            risk_aversion_gamma: T::from_f64(8.0) + x0,
            inverse_eis: T::from_f64(0.60) + T::from_f64(0.10) * x1,
            short_run_consumption_vol: T::from_f64(0.016) + T::from_f64(0.004) * x2,
            short_run_cross_country_corr: T::from_f64(0.28) + T::from_f64(0.05) * x3,
            long_run_growth_vol: T::from_f64(0.012) + T::from_f64(0.004) * x0,
            long_run_cross_country_corr: T::from_f64(0.92) + T::from_f64(0.02) * x1,
        },
    );

    let lin = ql_exotics::evaluate_linetsky_spectral_eigenfunction_lookback_option(
        &ql_exotics::LinetskySpectralLookbackSpec {
            spot: T::from_f64(102.0) + T::from_f64(4.0) * x0,
            realized_minimum: T::from_f64(92.0) + T::from_f64(2.0) * x1,
            risk_free_rate: T::from_f64(0.042) + T::from_f64(0.006) * x2,
            dividend_yield: T::from_f64(0.012) + T::from_f64(0.004) * x3,
            volatility: T::from_f64(0.22) + T::from_f64(0.04) * x0,
            maturity: T::from_f64(0.80) + T::from_f64(0.10) * x1,
        },
    );

    let gx = ql_portfolio::evaluate_giglio_xiu_three_pass_pca_omitted_factor_premium(
        &ql_portfolio::GiglioXiuThreePassPcaFactorSpec {
            latent_factor_1_premium_bps: T::from_f64(60.0) + T::from_f64(8.0) * x0,
            latent_factor_2_premium_bps: T::from_f64(35.0) + T::from_f64(6.0) * x1,
            projection_loading_1: T::from_f64(0.52) + T::from_f64(0.06) * x2,
            projection_loading_2: T::from_f64(0.40) + T::from_f64(0.05) * x3,
            factor_spanning_r2: T::from_f64(0.65) + T::from_f64(0.06) * x0,
            omitted_factor_bias_bps: T::from_f64(17.0) + T::from_f64(3.0) * x1,
        },
    );

    let pss = ql_portfolio::evaluate_predoiu_shaikhet_shreve_general_lob_execution(
        &ql_portfolio::PredoiuShaikhetShreveOrderBookExecutionSpec {
            order_size: T::from_f64(11.0) + T::from_f64(2.0) * x2,
            horizon: T::from_f64(1.4) + T::from_f64(0.2) * x3,
            lob_depth_slope: T::from_f64(0.42) + T::from_f64(0.06) * x0,
            fast_resilience_rate: T::from_f64(4.0) + T::from_f64(0.4) * x1,
            slow_resilience_rate: T::from_f64(0.80) + T::from_f64(0.10) * x2,
            fast_resilience_weight: T::from_f64(0.58) + T::from_f64(0.05) * x3,
        },
    );

    let br = ql_dml::evaluate_bandi_russell_microstructure_noise_optimal_sampling(
        &ql_dml::BandiRussellMicrostructureNoiseSamplingSpec {
            tick_realized_variance: T::from_f64(0.00045) + T::from_f64(0.00006) * x0,
            tick_sample_count: T::from_f64(4600.0) + T::from_f64(400.0) * x1,
            integrated_quarticity: T::from_f64(2.2e-8) + T::from_f64(0.4e-8) * x2,
            sparse_realized_variance: T::from_f64(0.00016) + T::from_f64(0.00004) * x3,
            trading_session_hours: T::from_f64(6.2) + T::from_f64(0.6) * x0,
        },
    );

    let ak = ql_models::evaluate_ai_kiku_growth_to_value_option_exercise_sdf(
        &ql_models::AiKikuGrowthToValueOptionExerciseSpec {
            long_run_growth_state: T::from_f64(0.15) + T::from_f64(0.06) * x0,
            assets_in_place_beta: T::from_f64(0.92) + T::from_f64(0.06) * x1,
            growth_option_leverage_multiplier: T::from_f64(1.80) + T::from_f64(0.10) * x2,
            exercise_attenuation_sensitivity: T::from_f64(1.40) + T::from_f64(0.10) * x3,
            option_exercise_cost: T::from_f64(0.72) + T::from_f64(0.06) * x0,
            aggregate_risk_premium_bps: T::from_f64(560.0) + T::from_f64(40.0) * x1,
        },
    );

    dsy.regime_weighted_yield_bps * T::from_f64(0.01)
        + bdd.total_non_default_liquidity_spread_bps * T::from_f64(0.01)
        + ccdg.habit_risk_neutral_spread_bps * T::from_f64(0.01)
        + neuberger.skewness_risk_premium
        + gy.contagion_amplified_cva_bps * T::from_f64(0.01)
        + dl.equilibrium_futures_price * T::from_f64(0.01)
        + cc.real_exchange_rate_volatility
        + lin.spectral_lookback_call_price * T::from_f64(0.01)
        + gx.biased_two_pass_premium_bps * T::from_f64(0.01)
        + pss.minimum_execution_cost * T::from_f64(0.1)
        + br.bias_corrected_annualized_vol
        + ak.value_minus_growth_spread_bps * T::from_f64(0.01)
}

def_dual4_benchmark! { benchmark_dai_singleton_yang_regime_term_structure_bongaerts_de_jong_driessen_bond_liquidity_chen_collin_dufresne_goldstein_habit_credit_neuberger_realized_skewness_swap_glasserman_young_network_contagion_xva_deaton_laroque_competitive_storage_colacito_croce_long_run_fx_linetsky_spectral_lookback_giglio_xiu_three_pass_pca_predoiu_shaikhet_shreve_lob_execution_bandi_russell_microstructure_sampling_ai_kiku_growth_to_value_sdf => "88_dai_singleton_yang_regime_term_structure_bongaerts_de_jong_driessen_bond_liquidity_chen_collin_dufresne_goldstein_habit_credit_neuberger_realized_skewness_swap_glasserman_young_network_contagion_xva_deaton_laroque_competitive_storage_colacito_croce_long_run_fx_linetsky_spectral_lookback_giglio_xiu_three_pass_pca_predoiu_shaikhet_shreve_lob_execution_bandi_russell_microstructure_sampling_ai_kiku_growth_to_value_sdf", "Dai-Singleton-Yang-Regime-Yield / BDD-Bond-Liquidity / CCDG-Habit-Credit-Puzzle / Neuberger-Realized-Skewness / Glasserman-Young-Network-Contagion-XVA / Deaton-Laroque-Competitive-Storage / Colacito-Croce-Long-Run-FX / Linetsky-Spectral-Lookback / Giglio-Xiu-Three-Pass-PCA / PSS-General-LOB-Execution / Bandi-Russell-Microstructure-Sampling / Ai-Kiku-Growth-To-Value-SDF AD", 1e-3, [0.5_f64, 0.4_f64, 0.3_f64, 0.6_f64], 1e-5, false, dai_singleton_yang_regime_term_structure_bongaerts_de_jong_driessen_bond_liquidity_chen_collin_dufresne_goldstein_habit_credit_neuberger_realized_skewness_swap_glasserman_young_network_contagion_xva_deaton_laroque_competitive_storage_colacito_croce_long_run_fx_linetsky_spectral_lookback_giglio_xiu_three_pass_pca_predoiu_shaikhet_shreve_lob_execution_bandi_russell_microstructure_sampling_ai_kiku_growth_to_value_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn froot_survey_expectations_hypothesis_deng_quigley_van_order_mbs_hazard_ericsson_jacobs_oviedo_cds_determinants_bondarenko_price_weighted_variance_acemoglu_ozdaglar_tahbaz_salehi_network_xva_hong_yogo_commodity_open_interest_ready_roussanov_ward_commodity_fx_fusai_abrahams_sgarra_wiener_hopf_barrier_maccheroni_marinacci_ruffino_ambiguity_portfolio_cherny_madan_acceptability_index_zhang_mykland_ait_sahalia_tsrv_kaltenbrunner_lochstoer_production_lrr_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let froot = ql_curves::evaluate_froot_survey_expectations_hypothesis_decomposition(
        &ql_curves::FrootSurveyExpectationsHypothesisSpec {
            yield_spread_bps: T::from_f64(120.0) + T::from_f64(10.0) * x0,
            survey_expected_change_bps: T::from_f64(40.0) + T::from_f64(4.0) * x1,
            risk_premium_slope_bias: T::from_f64(0.82) + T::from_f64(0.06) * x2,
            expectation_error_slope_bias: T::from_f64(0.45) + T::from_f64(0.06) * x3,
            maturity_years: T::from_f64(9.5) + x0,
        },
    );

    let dqvo = ql_fixed_income::evaluate_deng_quigley_van_order_competing_risks_mbs_hazard(
        &ql_fixed_income::DengQuigleyVanOrderCompetingRisksMbsSpec {
            baseline_prepayment_hazard: T::from_f64(0.060) + T::from_f64(0.010) * x0,
            baseline_default_hazard: T::from_f64(0.011) + T::from_f64(0.002) * x1,
            call_option_moneyness: T::from_f64(0.12) + T::from_f64(0.04) * x2,
            negative_equity_probability: T::from_f64(0.16) + T::from_f64(0.04) * x3,
            borrower_heterogeneity_dispersion: T::from_f64(0.32) + T::from_f64(0.06) * x0,
            pool_age_years: T::from_f64(3.2) + T::from_f64(0.6) * x1,
        },
    );

    let ejo = ql_credit::evaluate_ericsson_jacobs_oviedo_cds_leverage_vol_rate_sensitivity(
        &ql_credit::EricssonJacobsOviedoCdsDeterminantsSpec {
            firm_leverage_ratio: T::from_f64(0.40) + T::from_f64(0.08) * x0,
            equity_volatility: T::from_f64(0.32) + T::from_f64(0.08) * x1,
            risk_free_yield: T::from_f64(0.040) + T::from_f64(0.005) * x2,
            leverage_sensitivity_bps: T::from_f64(230.0) + T::from_f64(20.0) * x3,
            volatility_sensitivity_bps: T::from_f64(300.0) + T::from_f64(20.0) * x0,
            rate_sensitivity_bps: T::from_f64(175.0) + T::from_f64(10.0) * x1,
        },
    );

    let bond = ql_vol::evaluate_bondarenko_price_weighted_corridor_variance_contract(
        &ql_vol::BondarenkoPriceWeightedVarianceSpec {
            log_contract_implied_variance: T::from_f64(0.042) + T::from_f64(0.006) * x0,
            corridor_weight: T::from_f64(0.70) + T::from_f64(0.04) * x1,
            price_weight_elasticity: T::from_f64(-0.80) - T::from_f64(0.10) * x2,
            spot_vol_correlation: T::from_f64(-0.65) - T::from_f64(0.05) * x3,
            physical_corridor_realized_variance: T::from_f64(0.022) + T::from_f64(0.004) * x0,
        },
    );

    let aots = ql_xva::evaluate_acemoglu_ozdaglar_tahbaz_salehi_network_phase_transition_xva(
        &ql_xva::AcemogluOzdaglarTahbazSalehiNetworkXvaSpec {
            aggregate_shock_magnitude: T::from_f64(26.0) + T::from_f64(4.0) * x0,
            phase_transition_buffer_threshold: T::from_f64(23.0) + T::from_f64(2.0) * x1,
            network_completeness_density: T::from_f64(0.75) + T::from_f64(0.06) * x2,
            liquidation_cost_severity: T::from_f64(0.32) + T::from_f64(0.06) * x3,
            baseline_cva_bps: T::from_f64(34.0) + T::from_f64(4.0) * x0,
        },
    );

    let hy = ql_commodities::evaluate_hong_yogo_commodity_open_interest_predictability(
        &ql_commodities::HongYogoCommodityOpenInterestSpec {
            open_interest_dollar_growth: T::from_f64(0.12) + T::from_f64(0.04) * x0,
            aggregate_commodity_basis: T::from_f64(0.028) + T::from_f64(0.008) * x1,
            industrial_production_growth: T::from_f64(0.022) + T::from_f64(0.008) * x2,
            yield_curve_slope: T::from_f64(0.012) + T::from_f64(0.006) * x3,
            open_interest_predictive_beta_bps: T::from_f64(600.0) + T::from_f64(40.0) * x0,
        },
    );

    let rrw = ql_fx::evaluate_ready_roussanov_ward_commodity_importer_exporter_fx(
        &ql_fx::ReadyRoussanovWardCommodityFxSpec {
            commodity_export_specialization: T::from_f64(0.68) + T::from_f64(0.08) * x0,
            shipping_capacity_utilization: T::from_f64(0.64) + T::from_f64(0.08) * x1,
            risk_aversion_gamma: T::from_f64(4.2) + T::from_f64(0.6) * x2,
            global_productivity_vol: T::from_f64(0.022) + T::from_f64(0.004) * x3,
            commodity_supply_vol: T::from_f64(0.030) + T::from_f64(0.004) * x0,
        },
    );

    let fas = ql_exotics::evaluate_fusai_abrahams_sgarra_wiener_hopf_discrete_barrier(
        &ql_exotics::FusaiAbrahamsSgarraWienerHopfBarrierSpec {
            spot: T::from_f64(103.0) + T::from_f64(4.0) * x0,
            strike: T::from_f64(99.0) + T::from_f64(2.0) * x1,
            down_barrier: T::from_f64(89.0) + T::from_f64(2.0) * x2,
            risk_free_rate: T::from_f64(0.038) + T::from_f64(0.004) * x3,
            volatility: T::from_f64(0.20) + T::from_f64(0.04) * x0,
            maturity: T::from_f64(0.95) + T::from_f64(0.10) * x1,
            monitoring_dates_count: T::from_f64(50.0) + T::from_f64(4.0) * x2,
        },
    );

    let mmr = ql_portfolio::evaluate_maccheroni_marinacci_ruffino_alpha_ambiguity_portfolio(
        &ql_portfolio::MaccheroniMarinacciRuffinoAmbiguityPortfolioSpec {
            expected_excess_return: T::from_f64(0.068) + T::from_f64(0.008) * x0,
            return_variance: T::from_f64(0.034) + T::from_f64(0.004) * x1,
            prior_mean_ambiguity_variance: T::from_f64(0.012) + T::from_f64(0.004) * x2,
            risk_aversion_lambda: T::from_f64(2.6) + T::from_f64(0.4) * x3,
            ambiguity_aversion_lambda: T::from_f64(6.0) + T::from_f64(0.8) * x0,
        },
    );

    let cm = ql_portfolio::evaluate_cherny_madan_minmaxvar_acceptability_index(
        &ql_portfolio::ChernyMadanAcceptabilityIndexSpec {
            expected_excess_pnl: T::from_f64(13.5) + T::from_f64(2.0) * x0,
            pnl_volatility: T::from_f64(21.0) + T::from_f64(2.0) * x1,
            downside_skewness: T::from_f64(-0.60) - T::from_f64(0.10) * x2,
            excess_kurtosis: T::from_f64(2.2) + T::from_f64(0.4) * x3,
            minmaxvar_stress_gamma: T::from_f64(0.45) + T::from_f64(0.06) * x0,
        },
    );

    let zma = ql_dml::evaluate_zhang_mykland_ait_sahalia_two_scales_realized_variance(
        &ql_dml::ZhangMyklandAitSahaliaTwoScalesRvSpec {
            subsampled_average_rv: T::from_f64(0.00020) + T::from_f64(0.00002) * x0,
            all_tick_fast_rv: T::from_f64(0.00052) + T::from_f64(0.00004) * x1,
            total_tick_count: T::from_f64(5200.0) + T::from_f64(400.0) * x2,
            subsampling_grid_count: T::from_f64(58.0) + T::from_f64(4.0) * x3,
            integrated_quarticity: T::from_f64(2.6e-8) + T::from_f64(0.4e-8) * x0,
        },
    );

    let kl = ql_models::evaluate_kaltenbrunner_lochstoer_production_consumption_smoothing_lrr(
        &ql_models::KaltenbrunnerLochstoerProductionLrrSpec {
            risk_aversion_gamma: T::from_f64(9.5) + x0,
            eis_psi: T::from_f64(1.4) + T::from_f64(0.2) * x1,
            productivity_shock_vol: T::from_f64(0.026) + T::from_f64(0.004) * x2,
            capital_adjustment_cost: T::from_f64(8.0) + x3,
            capital_persistence_phi: T::from_f64(0.93) + T::from_f64(0.02) * x0,
        },
    );

    froot.survey_ex_ante_term_premium_bps * T::from_f64(0.01)
        + dqvo.total_termination_hazard
        + ejo.model_cds_spread_bps * T::from_f64(0.01)
        + bond.corridor_variance_risk_premium
        + aots.systemic_phase_transition_xva_bps * T::from_f64(0.01)
        + hy.expected_commodity_return_bps * T::from_f64(0.01)
        + rrw.commodity_currency_carry_premium_bps * T::from_f64(0.01)
        + fas.discrete_wiener_hopf_call_price * T::from_f64(0.01)
        + mmr.optimal_ambiguity_weight
        + cm.conic_acceptability_floor * T::from_f64(0.01)
        + zma.annualized_tsrv_volatility
        + kl.unlevered_equity_premium_bps * T::from_f64(0.01)
}

def_dual4_benchmark! { benchmark_froot_survey_expectations_hypothesis_deng_quigley_van_order_mbs_hazard_ericsson_jacobs_oviedo_cds_determinants_bondarenko_price_weighted_variance_acemoglu_ozdaglar_tahbaz_salehi_network_xva_hong_yogo_commodity_open_interest_ready_roussanov_ward_commodity_fx_fusai_abrahams_sgarra_wiener_hopf_barrier_maccheroni_marinacci_ruffino_ambiguity_portfolio_cherny_madan_acceptability_index_zhang_mykland_ait_sahalia_tsrv_kaltenbrunner_lochstoer_production_lrr => "89_froot_survey_expectations_hypothesis_deng_quigley_van_order_mbs_hazard_ericsson_jacobs_oviedo_cds_determinants_bondarenko_price_weighted_variance_acemoglu_ozdaglar_tahbaz_salehi_network_xva_hong_yogo_commodity_open_interest_ready_roussanov_ward_commodity_fx_fusai_abrahams_sgarra_wiener_hopf_barrier_maccheroni_marinacci_ruffino_ambiguity_portfolio_cherny_madan_acceptability_index_zhang_mykland_ait_sahalia_tsrv_kaltenbrunner_lochstoer_production_lrr", "Froot-Survey-EH-Slope / DQVO-Competing-Risks-MBS / EJO-CDS-Determinants / Bondarenko-Price-Weighted-Variance / AOTS-Network-Phase-Transition-XVA / Hong-Yogo-Commodity-Open-Interest / RRW-Commodity-Importer-Exporter-FX / FAS-Wiener-Hopf-Discrete-Barrier / MMR-Alpha-Ambiguity-Portfolio / Cherny-Madan-MINMAXVAR-Acceptability / ZMA-Two-Scales-Realized-Variance / Kaltenbrunner-Lochstoer-Production-LRR AD", 1e-3, froot_survey_expectations_hypothesis_deng_quigley_van_order_mbs_hazard_ericsson_jacobs_oviedo_cds_determinants_bondarenko_price_weighted_variance_acemoglu_ozdaglar_tahbaz_salehi_network_xva_hong_yogo_commodity_open_interest_ready_roussanov_ward_commodity_fx_fusai_abrahams_sgarra_wiener_hopf_barrier_maccheroni_marinacci_ruffino_ambiguity_portfolio_cherny_madan_acceptability_index_zhang_mykland_ait_sahalia_tsrv_kaltenbrunner_lochstoer_production_lrr_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn balduzzi_das_foresi_sundaram_central_tendency_campbell_cocco_mortgage_choice_cremers_driessen_maenhout_option_credit_ait_sahalia_karaman_mancini_varswap_term_elliott_golub_jackson_cross_holdings_xva_bessembinder_futures_mean_reversion_jurek_crash_neutral_fx_carry_gerber_shiu_discounted_penalty_lookback_chamberlain_rothschild_approximate_factor_schied_schoneborn_cara_liquidation_podolskij_vetter_modulated_bipower_croce_long_run_productivity_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let bdfs = ql_curves::evaluate_balduzzi_das_foresi_sundaram_central_tendency_yield(
        &ql_curves::BalduzziDasForesiSundaramCentralTendencySpec {
            short_rate: T::from_f64(0.040) + T::from_f64(0.005) * x0,
            central_tendency_theta: T::from_f64(0.046) + T::from_f64(0.004) * x1,
            short_rate_variance: T::from_f64(0.00016) + T::from_f64(0.00004) * x2,
            short_rate_mean_reversion: T::from_f64(1.30) + T::from_f64(0.10) * x3,
            central_tendency_mean_reversion: T::from_f64(0.22) + T::from_f64(0.04) * x0,
            maturity_years: T::from_f64(6.5) + x1,
        },
    );

    let cc = ql_fixed_income::evaluate_campbell_cocco_frm_arm_mortgage_welfare_spread(
        &ql_fixed_income::CampbellCoccoMortgageChoiceSpec {
            inflation_volatility: T::from_f64(0.022) + T::from_f64(0.004) * x0,
            real_rate_volatility: T::from_f64(0.016) + T::from_f64(0.004) * x1,
            loan_to_income_ratio: T::from_f64(3.2) + T::from_f64(0.4) * x2,
            household_risk_aversion: T::from_f64(3.3) + T::from_f64(0.4) * x3,
            labor_income_volatility: T::from_f64(0.080) + T::from_f64(0.010) * x0,
            refinancing_cost_fraction: T::from_f64(0.014) + T::from_f64(0.002) * x1,
        },
    );

    let cdmw = ql_credit::evaluate_cremers_driessen_maenhout_option_skew_credit_spread(
        &ql_credit::CremersDriessenMaenhoutOptionCreditSpec {
            atm_implied_volatility: T::from_f64(0.29) + T::from_f64(0.04) * x0,
            otm_put_volatility_skew: T::from_f64(0.070) + T::from_f64(0.010) * x1,
            market_implied_volatility: T::from_f64(0.18) + T::from_f64(0.02) * x2,
            market_put_skew: T::from_f64(0.050) + T::from_f64(0.010) * x3,
            firm_leverage: T::from_f64(0.42) + T::from_f64(0.04) * x0,
            jump_risk_premium_multiplier: T::from_f64(2.2) + T::from_f64(0.4) * x1,
        },
    );

    let akm = ql_vol::evaluate_ait_sahalia_karaman_mancini_varswap_term_structure(
        &ql_vol::AitSahaliaKaramanManciniVarSwapTermSpec {
            fast_variance_factor: T::from_f64(0.034) + T::from_f64(0.004) * x0,
            slow_variance_factor: T::from_f64(0.042) + T::from_f64(0.004) * x1,
            risk_neutral_jump_variance: T::from_f64(0.013) + T::from_f64(0.002) * x2,
            fast_mean_reversion_q: T::from_f64(4.6) + T::from_f64(0.4) * x3,
            slow_mean_reversion_q: T::from_f64(0.52) + T::from_f64(0.06) * x0,
            maturity_years: T::from_f64(0.45) + T::from_f64(0.10) * x1,
        },
    );

    let egj = ql_xva::evaluate_elliott_golub_jackson_cross_holdings_cascade_xva(
        &ql_xva::ElliottGolubJacksonCrossHoldingsXvaSpec {
            integration_depth_c: T::from_f64(0.55) + T::from_f64(0.06) * x0,
            diversification_breadth_d: T::from_f64(4.2) + T::from_f64(0.6) * x1,
            failure_cost_fraction: T::from_f64(0.26) + T::from_f64(0.04) * x2,
            asset_shock_to_threshold_ratio: T::from_f64(1.10) + T::from_f64(0.10) * x3,
            standalone_cva_bps: T::from_f64(36.0) + T::from_f64(4.0) * x0,
        },
    );

    let bcss =
        ql_commodities::evaluate_bessembinder_coughenour_seguin_smoller_futures_mean_reversion(
            &ql_commodities::BessembinderFuturesMeanReversionSpec {
                spot_price: T::from_f64(76.0) + T::from_f64(4.0) * x0,
                long_run_marginal_cost: T::from_f64(67.0) + T::from_f64(2.0) * x1,
                mean_reversion_speed: T::from_f64(0.58) + T::from_f64(0.08) * x2,
                spot_volatility: T::from_f64(0.30) + T::from_f64(0.04) * x3,
                maturity_years: T::from_f64(1.4) + T::from_f64(0.2) * x0,
            },
        );

    let jurek = ql_fx::evaluate_jurek_crash_neutral_delta_hedged_fx_carry(
        &ql_fx::JurekCrashNeutralFxCarrySpec {
            interest_rate_differential_bps: T::from_f64(400.0) + T::from_f64(40.0) * x0,
            expected_depreciation_bps: T::from_f64(80.0) + T::from_f64(10.0) * x1,
            risk_reversal_25d_vol: T::from_f64(0.030) + T::from_f64(0.004) * x2,
            otm_put_crash_cost_bps: T::from_f64(90.0) + T::from_f64(10.0) * x3,
            put_option_abs_delta: T::from_f64(0.09) + T::from_f64(0.02) * x0,
        },
    );

    let gs = ql_exotics::evaluate_gerber_shiu_discounted_penalty_perpetual_lookback(
        &ql_exotics::GerberShiuDiscountedPenaltyLookbackSpec {
            initial_log_surplus: T::from_f64(0.20) + T::from_f64(0.04) * x0,
            discount_force_delta: T::from_f64(0.042) + T::from_f64(0.006) * x1,
            drift_mu: T::from_f64(0.028) + T::from_f64(0.004) * x2,
            volatility_sigma: T::from_f64(0.22) + T::from_f64(0.04) * x3,
            downward_jump_decay_eta: T::from_f64(4.3) + T::from_f64(0.4) * x0,
            deficit_penalty_weight: T::from_f64(0.60) + T::from_f64(0.10) * x1,
        },
    );

    let cr = ql_portfolio::evaluate_chamberlain_rothschild_approximate_factor_eigenvalue_bound(
        &ql_portfolio::ChamberlainRothschildApproximateFactorSpec {
            cross_sectional_assets_n: T::from_f64(240.0) + T::from_f64(20.0) * x0,
            factor_loading_second_moment: T::from_f64(0.030) + T::from_f64(0.004) * x1,
            idiosyncratic_variance_mean: T::from_f64(0.042) + T::from_f64(0.006) * x2,
            idiosyncratic_spillover_intensity: T::from_f64(0.16) + T::from_f64(0.04) * x3,
            factor_risk_price_norm: T::from_f64(0.40) + T::from_f64(0.04) * x0,
        },
    );

    let ss = ql_portfolio::evaluate_schied_schoneborn_cara_illiquid_liquidation(
        &ql_portfolio::SchiedSchonebornCaraLiquidationSpec {
            initial_inventory: T::from_f64(115.0) + T::from_f64(10.0) * x0,
            cara_risk_aversion: T::from_f64(0.016) + T::from_f64(0.004) * x1,
            asset_volatility: T::from_f64(1.40) + T::from_f64(0.10) * x2,
            temporary_impact_eta: T::from_f64(0.080) + T::from_f64(0.010) * x3,
            permanent_impact_gamma: T::from_f64(0.011) + T::from_f64(0.002) * x0,
            horizon_time: T::from_f64(0.95) + T::from_f64(0.10) * x1,
        },
    );

    let pv = ql_dml::evaluate_podolskij_vetter_modulated_bipower_variation(
        &ql_dml::PodolskijVetterModulatedBipowerSpec {
            raw_preaveraged_bipower: T::from_f64(0.00022) + T::from_f64(0.00004) * x0,
            microstructure_noise_variance: T::from_f64(4.2e-8) + T::from_f64(0.6e-8) * x1,
            sample_size_n: T::from_f64(6200.0) + T::from_f64(400.0) * x2,
            block_tuning_theta: T::from_f64(0.62) + T::from_f64(0.06) * x3,
            integrated_quarticity: T::from_f64(3.0e-8) + T::from_f64(0.4e-8) * x0,
        },
    );

    let croce = ql_models::evaluate_croce_long_run_productivity_rd_q_theory_sdf(
        &ql_models::CroceLongRunProductivityQTheorySpec {
            risk_aversion_gamma: T::from_f64(9.5) + x0,
            eis_psi: T::from_f64(1.7) + T::from_f64(0.2) * x1,
            long_run_productivity_vol: T::from_f64(0.0080) + T::from_f64(0.0010) * x2,
            short_run_productivity_vol: T::from_f64(0.020) + T::from_f64(0.004) * x3,
            capital_adjustment_curvature: T::from_f64(7.0) + x0,
        },
    );

    bdfs.model_zero_yield_bps * T::from_f64(0.01)
        + cc.arm_over_frm_welfare_spread_bps * T::from_f64(0.01)
        + cdmw.total_option_implied_spread_bps * T::from_f64(0.01)
        + akm.term_variance_risk_premium
        + egj.total_cross_holdings_xva_bps * T::from_f64(0.01)
        + bcss.model_futures_price * T::from_f64(0.01)
        + jurek.crash_neutral_carry_return_bps * T::from_f64(0.01)
        + gs.gerber_shiu_penalty_value
        + cr.dominant_pervasive_eigenvalue * T::from_f64(0.01)
        + ss.certainty_equivalent_shortfall * T::from_f64(0.001)
        + pv.annualized_mbv_volatility
        + croce.production_equity_premium_bps * T::from_f64(0.01)
}

def_dual4_benchmark! { benchmark_balduzzi_das_foresi_sundaram_central_tendency_campbell_cocco_mortgage_choice_cremers_driessen_maenhout_option_credit_ait_sahalia_karaman_mancini_varswap_term_elliott_golub_jackson_cross_holdings_xva_bessembinder_futures_mean_reversion_jurek_crash_neutral_fx_carry_gerber_shiu_discounted_penalty_lookback_chamberlain_rothschild_approximate_factor_schied_schoneborn_cara_liquidation_podolskij_vetter_modulated_bipower_croce_long_run_productivity_sdf => "90_balduzzi_das_foresi_sundaram_central_tendency_campbell_cocco_mortgage_choice_cremers_driessen_maenhout_option_credit_ait_sahalia_karaman_mancini_varswap_term_elliott_golub_jackson_cross_holdings_xva_bessembinder_futures_mean_reversion_jurek_crash_neutral_fx_carry_gerber_shiu_discounted_penalty_lookback_chamberlain_rothschild_approximate_factor_schied_schoneborn_cara_liquidation_podolskij_vetter_modulated_bipower_croce_long_run_productivity_sdf", "BDFS-Central-Tendency-Yield / Campbell-Cocco-Mortgage-Choice / CDMW-Option-Skew-Credit / AKM-VarSwap-Term-Structure / EGJ-Cross-Holdings-Cascade-XVA / BCSS-Futures-Mean-Reversion / Jurek-Crash-Neutral-FX-Carry / Gerber-Shiu-Discounted-Penalty-Lookback / Chamberlain-Rothschild-Factor-Bound / Schied-Schoneborn-CARA-Liquidation / Podolskij-Vetter-Modulated-Bipower / Croce-Long-Run-Productivity-SDF AD", 1e-3, balduzzi_das_foresi_sundaram_central_tendency_campbell_cocco_mortgage_choice_cremers_driessen_maenhout_option_credit_ait_sahalia_karaman_mancini_varswap_term_elliott_golub_jackson_cross_holdings_xva_bessembinder_futures_mean_reversion_jurek_crash_neutral_fx_carry_gerber_shiu_discounted_penalty_lookback_chamberlain_rothschild_approximate_factor_schied_schoneborn_cara_liquidation_podolskij_vetter_modulated_bipower_croce_long_run_productivity_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline]
pub fn bekaert_cho_moreno_new_keynesian_yield_stanton_heterogeneous_mbs_burnout_friewald_jankowitsch_subrahmanyam_bond_illiquidity_santa_clara_yan_jump_intensity_rp_duffie_scheicher_vuillemey_ccp_collateral_pindyck_inventory_convenience_yield_engel_fx_level_risk_premium_reversal_peskir_maximum_process_lookback_pastor_stambaugh_model_mispricing_follmer_knispel_coherent_entropic_risk_ait_sahalia_xiu_high_frequency_pca_garleanu_panageas_yu_displacement_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let bcm = ql_curves::evaluate_bekaert_cho_moreno_new_keynesian_inflation_target_yield(
        &ql_curves::BekaertChoMorenoNewKeynesianYieldSpec {
            shifting_inflation_target: T::from_f64(0.022) + T::from_f64(0.004) * x0,
            inflation_gap: T::from_f64(0.006) + T::from_f64(0.004) * x1,
            output_gap: T::from_f64(0.009) + T::from_f64(0.004) * x2,
            policy_rate_smoothing_rho: T::from_f64(0.75) + T::from_f64(0.05) * x3,
            target_persistence_phi: T::from_f64(0.980) + T::from_f64(0.008) * x0,
            maturity_years: T::from_f64(9.0) + x1,
        },
    );

    let stanton = ql_fixed_income::evaluate_stanton_heterogeneous_transaction_cost_mbs_burnout(
        &ql_fixed_income::StantonHeterogeneousMbsBurnoutSpec {
            refinancing_rate_incentive: T::from_f64(0.013) + T::from_f64(0.003) * x0,
            mean_transaction_cost: T::from_f64(0.030) + T::from_f64(0.004) * x1,
            transaction_cost_dispersion: T::from_f64(0.016) + T::from_f64(0.004) * x2,
            decision_arrival_intensity: T::from_f64(0.64) + T::from_f64(0.08) * x3,
            cumulative_burnout_exposure: T::from_f64(0.80) + T::from_f64(0.10) * x0,
            exogenous_turnover_hazard: T::from_f64(0.050) + T::from_f64(0.010) * x1,
        },
    );

    let fjs = ql_credit::evaluate_friewald_jankowitsch_subrahmanyam_crisis_bond_illiquidity(
        &ql_credit::FriewaldJankowitschSubrahmanyamIlliquiditySpec {
            cds_spread_bps: T::from_f64(155.0) + T::from_f64(20.0) * x0,
            roll_effective_spread_bps: T::from_f64(58.0) + T::from_f64(8.0) * x1,
            imputed_roundtrip_cost_bps: T::from_f64(44.0) + T::from_f64(8.0) * x2,
            amihud_price_impact: T::from_f64(0.35) + T::from_f64(0.06) * x3,
            crisis_regime_multiplier: T::from_f64(1.65) + T::from_f64(0.20) * x0,
            speculative_grade_intensity: T::from_f64(0.42) + T::from_f64(0.06) * x1,
        },
    );

    let scy = ql_vol::evaluate_santa_clara_yan_option_implied_jump_intensity_rp(
        &ql_vol::SantaClaraYanJumpIntensityRpSpec {
            diffusive_variance: T::from_f64(0.025) + T::from_f64(0.006) * x0,
            jump_arrival_intensity: T::from_f64(0.80) + T::from_f64(0.10) * x1,
            mean_log_jump_size: T::from_f64(-0.090) - T::from_f64(0.010) * x2,
            jump_size_volatility: T::from_f64(0.060) + T::from_f64(0.010) * x3,
            risk_aversion_gamma: T::from_f64(3.6) + T::from_f64(0.4) * x0,
        },
    );

    let dsv = ql_xva::evaluate_duffie_scheicher_vuillemey_ccp_collateral_demand(
        &ql_xva::DuffieScheicherVuillemeyCollateralDemandSpec {
            gross_bilateral_exposure_vol: T::from_f64(140.0) + T::from_f64(10.0) * x0,
            dealer_network_count: T::from_f64(13.0) + T::from_f64(2.0) * x1,
            central_clearing_share: T::from_f64(0.65) + T::from_f64(0.06) * x2,
            cross_asset_netting_correlation: T::from_f64(0.32) + T::from_f64(0.06) * x3,
            collateral_funding_spread_bps: T::from_f64(40.0) + T::from_f64(4.0) * x0,
        },
    );

    let pindyck = ql_commodities::evaluate_pindyck_inventory_convenience_yield_equilibrium(
        &ql_commodities::PindyckInventoryConvenienceYieldSpec {
            normalized_inventory_level: T::from_f64(0.78) + T::from_f64(0.08) * x0,
            spot_price_volatility: T::from_f64(0.32) + T::from_f64(0.04) * x1,
            carrying_cost_rate: T::from_f64(0.064) + T::from_f64(0.008) * x2,
            net_demand_shock: T::from_f64(0.080) + T::from_f64(0.010) * x3,
            inventory_convexity_exponent: T::from_f64(2.1) + T::from_f64(0.2) * x0,
        },
    );

    let engel = ql_fx::evaluate_engel_interest_rate_fx_level_risk_premium_reversal(
        &ql_fx::EngelFxLevelRiskPremiumReversalSpec {
            real_rate_differential_bps: T::from_f64(170.0) + T::from_f64(20.0) * x0,
            short_run_liquidity_shock: T::from_f64(0.42) + T::from_f64(0.06) * x1,
            rate_differential_persistence: T::from_f64(0.84) + T::from_f64(0.04) * x2,
            reversal_decay_speed: T::from_f64(0.30) + T::from_f64(0.04) * x3,
            horizon_years: T::from_f64(3.8) + T::from_f64(0.4) * x0,
        },
    );

    let peskir = ql_exotics::evaluate_peskir_maximum_process_free_boundary_lookback(
        &ql_exotics::PeskirMaximumProcessLookbackSpec {
            spot_price: T::from_f64(98.0) + T::from_f64(4.0) * x0,
            running_maximum: T::from_f64(110.0) + T::from_f64(4.0) * x1,
            risk_free_rate: T::from_f64(0.045) + T::from_f64(0.006) * x2,
            dividend_yield: T::from_f64(0.022) + T::from_f64(0.004) * x3,
            volatility: T::from_f64(0.24) + T::from_f64(0.04) * x0,
        },
    );

    let ps = ql_portfolio::evaluate_pastor_stambaugh_model_mispricing_bayesian_allocation(
        &ql_portfolio::PastorStambaughModelMispricingSpec {
            sample_ols_alpha: T::from_f64(0.035) + T::from_f64(0.006) * x0,
            residual_volatility: T::from_f64(0.140) + T::from_f64(0.010) * x1,
            prior_mispricing_uncertainty: T::from_f64(0.020) + T::from_f64(0.004) * x2,
            sample_years: T::from_f64(24.0) + T::from_f64(2.0) * x3,
            benchmark_squared_sharpe: T::from_f64(0.26) + T::from_f64(0.04) * x0,
            risk_aversion_gamma: T::from_f64(3.0) + T::from_f64(0.4) * x1,
        },
    );

    let fk = ql_portfolio::evaluate_follmer_knispel_coherent_entropic_ambiguity_risk(
        &ql_portfolio::FollmerKnispelCoherentEntropicRiskSpec {
            baseline_expected_gain: T::from_f64(8.0) + x0,
            baseline_volatility: T::from_f64(15.5) + x1,
            entropic_theta: T::from_f64(0.13) + T::from_f64(0.02) * x2,
            drift_ambiguity_radius: T::from_f64(2.2) + T::from_f64(0.4) * x3,
            variance_ambiguity_spread: T::from_f64(0.32) + T::from_f64(0.06) * x0,
        },
    );

    let asx = ql_dml::evaluate_ait_sahalia_xiu_high_frequency_pca_factor_variation(
        &ql_dml::AitSahaliaXiuHighFrequencyPcaSpec {
            total_realized_dominant_eigenvalue: T::from_f64(0.046) + T::from_f64(0.004) * x0,
            truncated_continuous_eigenvalue: T::from_f64(0.032) + T::from_f64(0.004) * x1,
            asset_dimension_p: T::from_f64(96.0) + T::from_f64(8.0) * x2,
            intraday_sample_size_n: T::from_f64(380.0) + T::from_f64(20.0) * x3,
            idiosyncratic_continuous_trace: T::from_f64(0.017) + T::from_f64(0.002) * x0,
        },
    );

    let gpy = ql_models::evaluate_garleanu_panageas_yu_embodied_technology_displacement_sdf(
        &ql_models::GarleanuPanageasYuDisplacementSdfSpec {
            frontier_innovation_intensity: T::from_f64(0.17) + T::from_f64(0.02) * x0,
            displacement_erosion_rate: T::from_f64(0.13) + T::from_f64(0.02) * x1,
            cohort_turnover_rate: T::from_f64(0.042) + T::from_f64(0.006) * x2,
            risk_aversion_gamma: T::from_f64(6.2) + T::from_f64(0.6) * x3,
            growth_option_firm_share: T::from_f64(0.60) + T::from_f64(0.04) * x0,
        },
    );

    bcm.model_zero_yield_bps * T::from_f64(0.01)
        + stanton.conditional_prepayment_rate
        + fjs.total_corporate_yield_spread_bps * T::from_f64(0.01)
        + scy.total_ex_ante_equity_premium_bps * T::from_f64(0.01)
        + dsv.clearing_adjusted_mva_bps * T::from_f64(0.01)
        + pindyck.equilibrium_backwardation_bps * T::from_f64(0.01)
        + engel.real_fx_level_excess_strength_bps * T::from_f64(0.01)
        + peskir.maximum_process_option_value * T::from_f64(0.01)
        + ps.dogmatic_belief_ce_loss_bps * T::from_f64(0.01)
        + fk.ambiguity_adjusted_entropic_risk * T::from_f64(0.01)
        + asx.continuous_factor_explained_share
        + gpy.displacement_value_spread_bps * T::from_f64(0.01)
}

def_dual4_benchmark! { benchmark_bekaert_cho_moreno_new_keynesian_yield_stanton_heterogeneous_mbs_burnout_friewald_jankowitsch_subrahmanyam_bond_illiquidity_santa_clara_yan_jump_intensity_rp_duffie_scheicher_vuillemey_ccp_collateral_pindyck_inventory_convenience_yield_engel_fx_level_risk_premium_reversal_peskir_maximum_process_lookback_pastor_stambaugh_model_mispricing_follmer_knispel_coherent_entropic_risk_ait_sahalia_xiu_high_frequency_pca_garleanu_panageas_yu_displacement_sdf => "91_bekaert_cho_moreno_new_keynesian_yield_stanton_heterogeneous_mbs_burnout_friewald_jankowitsch_subrahmanyam_bond_illiquidity_santa_clara_yan_jump_intensity_rp_duffie_scheicher_vuillemey_ccp_collateral_pindyck_inventory_convenience_yield_engel_fx_level_risk_premium_reversal_peskir_maximum_process_lookback_pastor_stambaugh_model_mispricing_follmer_knispel_coherent_entropic_risk_ait_sahalia_xiu_high_frequency_pca_garleanu_panageas_yu_displacement_sdf", "BCM-New-Keynesian-Yield / Stanton-MBS-Burnout / FJS-Crisis-Bond-Illiquidity / Santa-Clara-Yan-Jump-RP / DSV-CCP-Collateral-Demand / Pindyck-Inventory-Convenience / Engel-FX-Level-Reversal / Peskir-Maximum-Process-Lookback / Pastor-Stambaugh-Mispricing / Follmer-Knispel-Entropic-Risk / ASX-High-Frequency-PCA / GPY-Embodied-Technology-SDF AD", 1e-3, bekaert_cho_moreno_new_keynesian_yield_stanton_heterogeneous_mbs_burnout_friewald_jankowitsch_subrahmanyam_bond_illiquidity_santa_clara_yan_jump_intensity_rp_duffie_scheicher_vuillemey_ccp_collateral_pindyck_inventory_convenience_yield_engel_fx_level_risk_premium_reversal_peskir_maximum_process_lookback_pastor_stambaugh_model_mispricing_follmer_knispel_coherent_entropic_risk_ait_sahalia_xiu_high_frequency_pca_garleanu_panageas_yu_displacement_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline]
pub fn duffee_hidden_factor_term_premium_longstaff_callable_treasury_puzzle_coval_jurek_stafford_catastrophe_tranche_dew_becker_giglio_forward_variance_claim_garleanu_pedersen_margin_capm_basis_litzenberger_rabinowitz_extraction_backwardation_backus_foresi_telmer_affine_fx_anomaly_carr_jarrow_myneni_early_exercise_premium_lettau_pelger_risk_premium_pca_gatheral_power_law_no_arbitrage_impact_mykland_zhang_block_local_volatility_papanikolaou_two_sector_ist_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let duffee = ql_curves::evaluate_duffee_hidden_unspanned_factor_term_premium(
        &ql_curves::DuffeeHiddenFactorTermStructureSpec {
            spanned_level_factor: T::from_f64(0.042) + T::from_f64(0.004) * x0,
            spanned_slope_factor: T::from_f64(0.012) + T::from_f64(0.004) * x1,
            hidden_risk_premium_factor: T::from_f64(0.60) + T::from_f64(0.10) * x2,
            physical_expectation_loading: T::from_f64(0.40) + T::from_f64(0.05) * x3,
            market_price_of_risk_loading: T::from_f64(0.44) + T::from_f64(0.04) * x0,
            maturity_years: T::from_f64(4.5) + x1,
        },
    );

    let longstaff = ql_fixed_income::evaluate_longstaff_callable_treasury_negative_option_puzzle(
        &ql_fixed_income::LongstaffCallableTreasuryPuzzleSpec {
            strips_replicated_straight_price: T::from_f64(103.5) + x0,
            embedded_call_intrinsic_vol_value: T::from_f64(1.75) + T::from_f64(0.20) * x1,
            strips_illiquidity_premium: T::from_f64(2.05) + T::from_f64(0.25) * x2,
            deliverable_ctd_convenience_value: T::from_f64(0.44) + T::from_f64(0.08) * x3,
            tax_timing_straddle_benefit: T::from_f64(0.30) + T::from_f64(0.05) * x0,
        },
    );

    let cjs = ql_credit::evaluate_coval_jurek_stafford_economic_catastrophe_tranche(
        &ql_credit::CovalJurekStaffordCatastropheTrancheSpec {
            physical_expected_loss_bps: T::from_f64(26.0) + T::from_f64(4.0) * x0,
            asset_pool_correlation: T::from_f64(0.30) + T::from_f64(0.05) * x1,
            crash_state_price_multiplier: T::from_f64(4.4) + T::from_f64(0.4) * x2,
            index_put_skew_wedge: T::from_f64(0.080) + T::from_f64(0.010) * x3,
            tranche_attachment_point: T::from_f64(0.065) + T::from_f64(0.010) * x0,
        },
    );

    let dbg = ql_vol::evaluate_dew_becker_giglio_le_rodriguez_forward_variance_claim(
        &ql_vol::DewBeckerGiglioForwardVarianceSpec {
            spot_variance: T::from_f64(0.034) + T::from_f64(0.005) * x0,
            long_run_variance: T::from_f64(0.038) + T::from_f64(0.005) * x1,
            realized_variance_shock_price: T::from_f64(1.40) + T::from_f64(0.15) * x2,
            forward_variance_news_price: T::from_f64(0.075) + T::from_f64(0.015) * x3,
            forward_horizon_months: T::from_f64(2.8) + T::from_f64(0.4) * x0,
        },
    );

    let gp = ql_xva::evaluate_garleanu_pedersen_margin_capm_csa_basis(
        &ql_xva::GarleanuPedersenMarginCapmBasisSpec {
            cash_asset_haircut: T::from_f64(0.26) + T::from_f64(0.04) * x0,
            csa_derivative_margin: T::from_f64(0.038) + T::from_f64(0.006) * x1,
            shadow_funding_cost_bps: T::from_f64(175.0) + T::from_f64(20.0) * x2,
            consumption_capm_beta: T::from_f64(0.72) + T::from_f64(0.08) * x3,
            market_risk_premium_bps: T::from_f64(500.0) + T::from_f64(30.0) * x0,
        },
    );

    let lr = ql_commodities::evaluate_litzenberger_rabinowitz_extraction_option_backwardation(
        &ql_commodities::LitzenbergerRabinowitzExtractionOptionSpec {
            spot_price: T::from_f64(72.0) + T::from_f64(4.0) * x0,
            marginal_extraction_cost: T::from_f64(45.0) + T::from_f64(2.0) * x1,
            risk_free_rate: T::from_f64(0.040) + T::from_f64(0.005) * x2,
            spot_volatility: T::from_f64(0.31) + T::from_f64(0.04) * x3,
            maturity_years: T::from_f64(0.95) + T::from_f64(0.10) * x0,
        },
    );

    let bft = ql_fx::evaluate_backus_foresi_telmer_affine_fx_forward_anomaly(
        &ql_fx::BackusForesiTelmerAffineFxSpec {
            domestic_state_z1: T::from_f64(0.030) + T::from_f64(0.005) * x0,
            foreign_state_z2: T::from_f64(0.046) + T::from_f64(0.005) * x1,
            domestic_kernel_vol_loading: T::from_f64(1.80) + T::from_f64(0.10) * x2,
            cross_kernel_vol_loading: T::from_f64(0.40) + T::from_f64(0.05) * x3,
            state_volatility_scale: T::from_f64(0.060) + T::from_f64(0.010) * x0,
        },
    );

    let cjm = ql_exotics::evaluate_carr_jarrow_myneni_early_exercise_premium_decomposition(
        &ql_exotics::CarrJarrowMyneniEarlyExerciseSpec {
            spot_price: T::from_f64(94.0) + T::from_f64(4.0) * x0,
            strike_price: T::from_f64(98.0) + T::from_f64(4.0) * x1,
            risk_free_rate: T::from_f64(0.050) + T::from_f64(0.005) * x2,
            dividend_yield: T::from_f64(0.016) + T::from_f64(0.004) * x3,
            volatility: T::from_f64(0.22) + T::from_f64(0.04) * x0,
            maturity_years: T::from_f64(0.95) + T::from_f64(0.10) * x1,
        },
    );

    let lp = ql_portfolio::evaluate_lettau_pelger_risk_premium_pca_eigenvalue(
        &ql_portfolio::LettauPelgerRiskPremiumPcaSpec {
            factor_timeseries_variance: T::from_f64(0.016) + T::from_f64(0.004) * x0,
            factor_mean_signal_norm_sq: T::from_f64(0.0042) + T::from_f64(0.0008) * x1,
            rp_pca_penalty_gamma: T::from_f64(9.5) + x2,
            noise_eigenvalue_threshold: T::from_f64(0.022) + T::from_f64(0.004) * x3,
            aspect_ratio_n_over_t: T::from_f64(0.42) + T::from_f64(0.06) * x0,
        },
    );

    let gatheral = ql_portfolio::evaluate_gatheral_power_law_no_dynamic_arbitrage_impact(
        &ql_portfolio::GatheralPowerLawImpactSpec {
            metaorder_volume_fraction: T::from_f64(0.055) + T::from_f64(0.010) * x0,
            impact_concavity_delta: T::from_f64(0.53) + T::from_f64(0.04) * x1,
            resilience_decay_gamma: T::from_f64(0.50) + T::from_f64(0.04) * x2,
            daily_volatility: T::from_f64(0.020) + T::from_f64(0.004) * x3,
            execution_horizon_fraction: T::from_f64(0.48) + T::from_f64(0.04) * x0,
        },
    );

    let mz = ql_dml::evaluate_mykland_zhang_block_local_spot_volatility_inference(
        &ql_dml::MyklandZhangBlockLocalVolSpec {
            block_spot_variance_mean: T::from_f64(0.036) + T::from_f64(0.004) * x0,
            volatility_of_volatility: T::from_f64(0.40) + T::from_f64(0.05) * x1,
            block_tick_count_m: T::from_f64(24.0) + T::from_f64(2.0) * x2,
            total_sample_size_n: T::from_f64(1480.0) + T::from_f64(40.0) * x3,
            volatility_power_p: T::from_f64(2.8) + T::from_f64(0.4) * x0,
        },
    );

    let pap = ql_models::evaluate_papanikolaou_two_sector_investment_specific_sdf(
        &ql_models::PapanikolaouTwoSectorIstSdfSpec {
            ist_shock_volatility: T::from_f64(0.064) + T::from_f64(0.008) * x0,
            neutral_productivity_volatility: T::from_f64(0.022) + T::from_f64(0.004) * x1,
            risk_aversion_gamma: T::from_f64(8.0) + x2,
            eis_psi: T::from_f64(0.33) + T::from_f64(0.04) * x3,
            investment_growth_option_beta: T::from_f64(0.46) + T::from_f64(0.04) * x0,
        },
    );

    duffee.observed_zero_yield_bps * T::from_f64(0.01)
        + longstaff.callable_treasury_market_price * T::from_f64(0.01)
        + cjs.catastrophe_tranche_fair_spread_bps * T::from_f64(0.01)
        + dbg.forward_variance_swap_strike * T::from_f64(10.0)
        + gp.margin_basis_spread_bps * T::from_f64(0.01)
        + lr.equilibrium_futures_price * T::from_f64(0.01)
        + bft.conditional_fx_risk_premium_bps * T::from_f64(0.01)
        + cjm.american_put_price * T::from_f64(0.1)
        + lp.rp_pca_boosted_eigenvalue * T::from_f64(10.0)
        + gatheral.expected_implementation_shortfall_bps * T::from_f64(0.01)
        + mz.bias_corrected_volatility_power * T::from_f64(10.0)
        + pap.value_minus_growth_ist_premium_bps * T::from_f64(0.01)
}

def_dual4_benchmark! { benchmark_duffee_hidden_factor_term_premium_longstaff_callable_treasury_puzzle_coval_jurek_stafford_catastrophe_tranche_dew_becker_giglio_forward_variance_claim_garleanu_pedersen_margin_capm_basis_litzenberger_rabinowitz_extraction_backwardation_backus_foresi_telmer_affine_fx_anomaly_carr_jarrow_myneni_early_exercise_premium_lettau_pelger_risk_premium_pca_gatheral_power_law_no_arbitrage_impact_mykland_zhang_block_local_volatility_papanikolaou_two_sector_ist_sdf => "92_duffee_hidden_factor_term_premium_longstaff_callable_treasury_puzzle_coval_jurek_stafford_catastrophe_tranche_dew_becker_giglio_forward_variance_claim_garleanu_pedersen_margin_capm_basis_litzenberger_rabinowitz_extraction_backwardation_backus_foresi_telmer_affine_fx_anomaly_carr_jarrow_myneni_early_exercise_premium_lettau_pelger_risk_premium_pca_gatheral_power_law_no_arbitrage_impact_mykland_zhang_block_local_volatility_papanikolaou_two_sector_ist_sdf", "Duffee-Hidden-Factor-Yield / Longstaff-Callable-Treasury / CJS-Catastrophe-Tranche / DBG-Forward-Variance-Claim / GP-Margin-CAPM-Basis / LR-Extraction-Backwardation / BFT-Affine-FX-Anomaly / CJM-Early-Exercise-Premium / Lettau-Pelger-RP-PCA / Gatheral-Power-Law-Impact / Mykland-Zhang-Block-Vol / Papanikolaou-Two-Sector-IST-SDF AD", 1e-3, duffee_hidden_factor_term_premium_longstaff_callable_treasury_puzzle_coval_jurek_stafford_catastrophe_tranche_dew_becker_giglio_forward_variance_claim_garleanu_pedersen_margin_capm_basis_litzenberger_rabinowitz_extraction_backwardation_backus_foresi_telmer_affine_fx_anomaly_carr_jarrow_myneni_early_exercise_premium_lettau_pelger_risk_premium_pca_gatheral_power_law_no_arbitrage_impact_mykland_zhang_block_local_volatility_papanikolaou_two_sector_ist_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline]
pub fn ahn_dittmar_gallant_quadratic_term_structure_dunn_mcconnell_gnma_mbs_prepayment_feldhutter_schaefer_credit_spread_myth_carr_wu_short_maturity_smile_tail_brunnermeier_oehmke_maturity_rat_race_xva_carlson_khokher_titman_exhaustible_resource_bansal_dahlquist_state_dependent_uip_beaglehole_dybvig_zhou_extreme_bridge_barrier_liu_loewenstein_transaction_cost_no_trade_aumann_serrano_economic_riskiness_index_lee_mykland_nonparametric_jump_test_berk_green_naik_growth_options_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let adg = ql_curves::evaluate_ahn_dittmar_gallant_quadratic_gaussian_term_structure(
        &ql_curves::AhnDittmarGallantQuadraticTermStructureSpec {
            floor_rate_alpha0: T::from_f64(0.011) + T::from_f64(0.002) * x0,
            gaussian_state_x1: T::from_f64(0.16) + T::from_f64(0.04) * x1,
            gaussian_state_x2: T::from_f64(0.10) + T::from_f64(0.03) * x2,
            quadratic_matrix_psi: T::from_f64(0.80) + T::from_f64(0.10) * x3,
            mean_reversion_kappa_q: T::from_f64(0.32) + T::from_f64(0.04) * x0,
            maturity_years: T::from_f64(4.5) + x1,
        },
    );

    let dm = ql_fixed_income::evaluate_dunn_mcconnell_gnma_mbs_rational_prepayment(
        &ql_fixed_income::DunnMcconnellGnmaMbsPrepaymentSpec {
            mortgage_coupon_rate: T::from_f64(0.063) + T::from_f64(0.004) * x0,
            current_market_rate: T::from_f64(0.046) + T::from_f64(0.004) * x1,
            long_run_rate_mean: T::from_f64(0.050) + T::from_f64(0.004) * x2,
            rate_volatility: T::from_f64(0.013) + T::from_f64(0.002) * x3,
            mobility_prepayment_hazard: T::from_f64(0.056) + T::from_f64(0.008) * x0,
            remaining_maturity_years: T::from_f64(14.0) + T::from_f64(2.0) * x1,
        },
    );

    let fs = ql_credit::evaluate_feldhutter_schaefer_heterogeneous_black_cox_credit_spread(
        &ql_credit::FeldhutterSchaeferCreditSpreadSpec {
            mean_leverage_ratio: T::from_f64(0.32) + T::from_f64(0.04) * x0,
            mean_asset_volatility: T::from_f64(0.22) + T::from_f64(0.02) * x1,
            cross_sectional_dd_dispersion: T::from_f64(0.58) + T::from_f64(0.08) * x2,
            asset_sharpe_ratio: T::from_f64(0.26) + T::from_f64(0.04) * x3,
            loss_given_default: T::from_f64(0.53) + T::from_f64(0.04) * x0,
            maturity_years: T::from_f64(4.8) + T::from_f64(0.4) * x1,
        },
    );

    let cw = ql_vol::evaluate_carr_wu_short_maturity_smile_tail_type(
        &ql_vol::CarrWuShortMaturitySmileTailSpec {
            continuous_diffusive_vol: T::from_f64(0.16) + T::from_f64(0.02) * x0,
            jump_arrival_intensity: T::from_f64(1.10) + T::from_f64(0.10) * x1,
            mean_jump_size: T::from_f64(-0.080) - T::from_f64(0.010) * x2,
            otm_log_moneyness: T::from_f64(0.09) + T::from_f64(0.02) * x3,
            short_maturity_years: T::from_f64(0.036) + T::from_f64(0.008) * x0,
        },
    );

    let bo = ql_xva::evaluate_brunnermeier_oehmke_maturity_rat_race_rollover_xva(
        &ql_xva::BrunnermeierOehmkeMaturityRatRaceXvaSpec {
            interim_signal_volatility: T::from_f64(0.24) + T::from_f64(0.04) * x0,
            fire_sale_liquidation_discount: T::from_f64(0.30) + T::from_f64(0.04) * x1,
            short_term_debt_fraction: T::from_f64(0.62) + T::from_f64(0.04) * x2,
            baseline_long_term_spread_bps: T::from_f64(120.0) + T::from_f64(10.0) * x3,
            rollover_fragility_intensity: T::from_f64(0.45) + T::from_f64(0.06) * x0,
        },
    );

    let ckt = ql_commodities::evaluate_carlson_khokher_titman_exhaustible_resource_equilibrium(
        &ql_commodities::CarlsonKhokherTitmanResourceSpec {
            demand_state_level: T::from_f64(76.0) + T::from_f64(4.0) * x0,
            unit_extraction_cost: T::from_f64(33.0) + T::from_f64(2.0) * x1,
            adjustment_cost_convexity: T::from_f64(0.42) + T::from_f64(0.06) * x2,
            reserve_depletion_rate: T::from_f64(0.035) + T::from_f64(0.006) * x3,
            demand_volatility: T::from_f64(0.26) + T::from_f64(0.04) * x0,
        },
    );

    let bd = ql_fx::evaluate_bansal_dahlquist_state_dependent_uip_asymmetry(
        &ql_fx::BansalDahlquistStateDependentUipSpec {
            nominal_rate_differential_bps: T::from_f64(155.0) + T::from_f64(20.0) * x0,
            foreign_inflation_rate: T::from_f64(0.022) + T::from_f64(0.004) * x1,
            institutional_development_score: T::from_f64(0.80) + T::from_f64(0.04) * x2,
            global_dollar_volatility: T::from_f64(0.10) + T::from_f64(0.02) * x3,
            sovereign_risk_spread_bps: T::from_f64(42.0) + T::from_f64(6.0) * x0,
        },
    );

    let bdz = ql_exotics::evaluate_beaglehole_dybvig_zhou_extreme_bridge_barrier_option(
        &ql_exotics::BeagleholeDybvigZhouExtremeBridgeSpec {
            start_spot_price: T::from_f64(98.0) + T::from_f64(4.0) * x0,
            end_spot_price: T::from_f64(104.0) + T::from_f64(4.0) * x1,
            upper_barrier_level: T::from_f64(112.0) + T::from_f64(4.0) * x2,
            strike_price: T::from_f64(96.0) + T::from_f64(4.0) * x3,
            volatility: T::from_f64(0.24) + T::from_f64(0.04) * x0,
            step_horizon_years: T::from_f64(0.23) + T::from_f64(0.04) * x1,
        },
    );

    let ll = ql_portfolio::evaluate_liu_loewenstein_transaction_cost_no_trade_zone_allocation(
        &ql_portfolio::LiuLoewensteinTransactionCostNoTradeSpec {
            equity_excess_return: T::from_f64(0.064) + T::from_f64(0.008) * x0,
            return_volatility: T::from_f64(0.17) + T::from_f64(0.02) * x1,
            risk_aversion_gamma: T::from_f64(3.3) + T::from_f64(0.4) * x2,
            proportional_transaction_cost: T::from_f64(0.011) + T::from_f64(0.002) * x3,
            expected_horizon_years: T::from_f64(4.8) + T::from_f64(0.4) * x0,
        },
    );

    let as_risk = ql_portfolio::evaluate_aumann_serrano_economic_riskiness_index(
        &ql_portfolio::AumannSerranoEconomicRiskinessSpec {
            expected_payoff_mu: T::from_f64(4.2) + T::from_f64(0.6) * x0,
            gaussian_payoff_volatility: T::from_f64(10.5) + x1,
            tail_loss_probability: T::from_f64(0.055) + T::from_f64(0.010) * x2,
            tail_loss_severity: T::from_f64(17.0) + T::from_f64(2.0) * x3,
        },
    );

    let lm = ql_dml::evaluate_lee_mykland_nonparametric_intraday_jump_test(
        &ql_dml::LeeMyklandIntradayJumpTestSpec {
            observed_abs_log_return: T::from_f64(0.0175) + T::from_f64(0.0020) * x0,
            local_bipower_mean_product: T::from_f64(0.000013) + T::from_f64(0.000002) * x1,
            sample_size_n: T::from_f64(1520.0) + T::from_f64(80.0) * x2,
            significance_alpha: T::from_f64(0.009) + T::from_f64(0.002) * x3,
        },
    );

    let bgn = ql_models::evaluate_berk_green_naik_endogenous_growth_option_sdf(
        &ql_models::BerkGreenNaikGrowthOptionSdfSpec {
            book_to_market_ratio: T::from_f64(0.64) + T::from_f64(0.08) * x0,
            interest_rate: T::from_f64(0.042) + T::from_f64(0.004) * x1,
            active_project_systematic_beta: T::from_f64(1.08) + T::from_f64(0.08) * x2,
            project_obsolescence_hazard: T::from_f64(0.10) + T::from_f64(0.02) * x3,
            pricing_kernel_volatility: T::from_f64(0.23) + T::from_f64(0.02) * x0,
        },
    );

    adg.quadratic_zero_yield_bps * T::from_f64(0.01)
        + dm.gnma_mbs_fair_price * T::from_f64(0.01)
        + fs.heterogeneous_cohort_spread_bps * T::from_f64(0.01)
        + cw.short_maturity_implied_vol
        + bo.total_rat_race_xva_spread_bps * T::from_f64(0.01)
        + ckt.equilibrium_spot_price * T::from_f64(0.01)
        + bd.expected_currency_excess_return_bps * T::from_f64(0.01)
        + bdz.bridge_corrected_up_and_out_value * T::from_f64(0.1)
        + ll.no_trade_zone_width
        + as_risk.aumann_serrano_riskiness_index * T::from_f64(0.01)
        + lm.lee_mykland_l_statistic * T::from_f64(0.1)
        + bgn.expected_firm_excess_return_bps * T::from_f64(0.01)
}

def_dual4_benchmark! { benchmark_ahn_dittmar_gallant_quadratic_term_structure_dunn_mcconnell_gnma_mbs_prepayment_feldhutter_schaefer_credit_spread_myth_carr_wu_short_maturity_smile_tail_brunnermeier_oehmke_maturity_rat_race_xva_carlson_khokher_titman_exhaustible_resource_bansal_dahlquist_state_dependent_uip_beaglehole_dybvig_zhou_extreme_bridge_barrier_liu_loewenstein_transaction_cost_no_trade_aumann_serrano_economic_riskiness_index_lee_mykland_nonparametric_jump_test_berk_green_naik_growth_options_sdf => "93_ahn_dittmar_gallant_quadratic_term_structure_dunn_mcconnell_gnma_mbs_prepayment_feldhutter_schaefer_credit_spread_myth_carr_wu_short_maturity_smile_tail_brunnermeier_oehmke_maturity_rat_race_xva_carlson_khokher_titman_exhaustible_resource_bansal_dahlquist_state_dependent_uip_beaglehole_dybvig_zhou_extreme_bridge_barrier_liu_loewenstein_transaction_cost_no_trade_aumann_serrano_economic_riskiness_index_lee_mykland_nonparametric_jump_test_berk_green_naik_growth_options_sdf", "ADG-Quadratic-Term-Structure / Dunn-McConnell-GNMA-MBS / Feldhutter-Schaefer-Credit-Myth / Carr-Wu-Short-Maturity-Tail / Brunnermeier-Oehmke-Rat-Race-XVA / CKT-Exhaustible-Resource / Bansal-Dahlquist-State-UIP / BDZ-Extreme-Bridge-Barrier / Liu-Loewenstein-No-Trade-Zone / Aumann-Serrano-Riskiness-Index / Lee-Mykland-Jump-Test / Berk-Green-Naik-Growth-SDF AD", 1e-3, ahn_dittmar_gallant_quadratic_term_structure_dunn_mcconnell_gnma_mbs_prepayment_feldhutter_schaefer_credit_spread_myth_carr_wu_short_maturity_smile_tail_brunnermeier_oehmke_maturity_rat_race_xva_carlson_khokher_titman_exhaustible_resource_bansal_dahlquist_state_dependent_uip_beaglehole_dybvig_zhou_extreme_bridge_barrier_liu_loewenstein_transaction_cost_no_trade_aumann_serrano_economic_riskiness_index_lee_mykland_nonparametric_jump_test_berk_green_naik_growth_options_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline]
pub fn bauer_hamilton_robust_bond_premia_lou_yan_zhang_treasury_auction_concession_giesecke_incomplete_info_cdo_todorov_jump_variance_risk_premium_johannes_sundaresan_collateral_swap_basis_hirshleifer_residual_risk_futures_engel_short_long_run_real_fx_puzzle_broadie_detemple_multi_asset_american_max_daniel_mota_rottke_santos_hedged_factors_brunnermeier_pedersen_predatory_trading_bollerslev_li_todorov_continuous_jump_beta_garleanu_kogan_panageas_displacement_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let bh = ql_curves::evaluate_bauer_hamilton_robust_spanning_bond_risk_premia(
        &ql_curves::BauerHamiltonRobustSpanningBondRiskPremiaConfig {
            yield_pc1_level: T::from_f64(0.040) + T::from_f64(0.004) * x0,
            yield_pc2_slope: T::from_f64(0.016) + T::from_f64(0.003) * x1,
            yield_pc3_curvature: T::from_f64(-0.003) + T::from_f64(0.001) * x2,
            macro_predictor_z: T::from_f64(0.60) + T::from_f64(0.08) * x3,
            pc1_persistence_rho: T::from_f64(0.95) + T::from_f64(0.01) * x0,
            sample_months: T::from_f64(220.0) + T::from_f64(20.0) * x1,
        },
    );

    let lyz = ql_fixed_income::evaluate_lou_yan_zhang_treasury_auction_supply_concession(
        &ql_fixed_income::LouYanZhangTreasuryAuctionSupplyConcessionConfig {
            auction_supply_shock_ratio: T::from_f64(1.30) + T::from_f64(0.10) * x0,
            dealer_risk_aversion: T::from_f64(3.1) + T::from_f64(0.3) * x1,
            capital_mobility_speed: T::from_f64(1.35) + T::from_f64(0.15) * x2,
            treasury_yield_volatility: T::from_f64(0.0082) + T::from_f64(0.0008) * x3,
            modified_duration_years: T::from_f64(8.2) + T::from_f64(0.5) * x0,
        },
    );

    let g_cdo = ql_credit::evaluate_giesecke_incomplete_information_correlated_default_cdo(
        &ql_credit::GieseckeIncompleteInformationCorrelatedDefaultCdoConfig {
            asset_volatility: T::from_f64(0.23) + T::from_f64(0.03) * x0,
            random_barrier_rate_lambda: T::from_f64(1.75) + T::from_f64(0.20) * x1,
            observed_running_min_drawdown: T::from_f64(-0.17) - T::from_f64(0.03) * x2,
            barrier_frailty_clayton_theta: T::from_f64(0.62) + T::from_f64(0.08) * x3,
            horizon_years: T::from_f64(1.0) + T::from_f64(0.2) * x0,
        },
    );

    let tod = ql_vol::evaluate_todorov_jump_driven_variance_risk_premium(
        &ql_vol::TodorovJumpDrivenVarianceRiskPremiumConfig {
            continuous_spot_variance: T::from_f64(0.021) + T::from_f64(0.003) * x0,
            jump_intensity_state: T::from_f64(2.3) + T::from_f64(0.3) * x1,
            physical_mean_squared_jump: T::from_f64(0.0042) + T::from_f64(0.0006) * x2,
            jump_fear_pricing_tilt: T::from_f64(0.82) + T::from_f64(0.08) * x3,
            jump_intensity_mean_reversion: T::from_f64(3.1) + T::from_f64(0.3) * x0,
            continuous_vrp_wedge: T::from_f64(0.26) + T::from_f64(0.04) * x1,
        },
    );

    let js = ql_xva::evaluate_johannes_sundaresan_costly_collateral_swap_basis(
        &ql_xva::JohannesSundaresanCostlyCollateralSwapBasisConfig {
            treasury_risk_free_rate: T::from_f64(0.037) + T::from_f64(0.003) * x0,
            collateral_opportunity_cost_spread: T::from_f64(0.0031) + T::from_f64(0.0005) * x1,
            uncollateralized_bilateral_default_spread: T::from_f64(0.0017)
                + T::from_f64(0.0003) * x2,
            swap_rate_volatility: T::from_f64(0.0092) + T::from_f64(0.0010) * x3,
            collateral_swap_correlation: T::from_f64(0.40) + T::from_f64(0.06) * x0,
        },
    );

    let hir = ql_commodities::evaluate_hirshleifer_residual_risk_commodity_futures_equilibrium(
        &ql_commodities::HirshleiferResidualRiskCommodityFuturesEquilibriumConfig {
            expected_spot_price: T::from_f64(80.0) + T::from_f64(4.0) * x0,
            systematic_market_risk_premium: T::from_f64(0.024) + T::from_f64(0.004) * x1,
            net_producer_hedging_imbalance: T::from_f64(1.55) + T::from_f64(0.15) * x2,
            residual_idiosyncratic_variance: T::from_f64(0.062) + T::from_f64(0.008) * x3,
            speculator_participation_cost: T::from_f64(0.017) + T::from_f64(0.003) * x0,
            speculator_risk_aversion: T::from_f64(2.1) + T::from_f64(0.2) * x1,
        },
    );

    let eng = ql_fx::evaluate_engel_short_long_run_real_exchange_rate_puzzle(
        &ql_fx::EngelShortLongRunRealExchangeRatePuzzleConfig {
            real_interest_rate_differential: T::from_f64(0.024) + T::from_f64(0.004) * x0,
            interest_differential_persistence: T::from_f64(0.83) + T::from_f64(0.03) * x1,
            short_run_liquidity_risk_sensitivity: T::from_f64(0.70) + T::from_f64(0.06) * x2,
            risk_premium_reversal_decay: T::from_f64(0.36) + T::from_f64(0.04) * x3,
            real_rate_shock_variance: T::from_f64(0.0011) + T::from_f64(0.0002) * x0,
        },
    );

    let bd_max = ql_exotics::evaluate_broadie_detemple_multi_asset_american_max_option(
        &ql_exotics::BroadieDetempleMultiAssetAmericanMaxOptionConfig {
            spot_asset_1: T::from_f64(104.0) + T::from_f64(3.0) * x0,
            spot_asset_2: T::from_f64(99.0) + T::from_f64(3.0) * x1,
            strike_price: T::from_f64(100.0) + T::from_f64(2.0) * x2,
            risk_free_rate: T::from_f64(0.048) + T::from_f64(0.004) * x3,
            dividend_yield: T::from_f64(0.038) + T::from_f64(0.004) * x0,
            asset_volatility: T::from_f64(0.24) + T::from_f64(0.03) * x1,
            asset_correlation: T::from_f64(0.28) + T::from_f64(0.04) * x2,
            maturity_years: T::from_f64(0.95) + T::from_f64(0.10) * x3,
        },
    );

    let dmrs = ql_portfolio::evaluate_daniel_mota_rottke_santos_characteristic_hedged_factors(
        &ql_portfolio::DanielMotaRottkeSantosCharacteristicHedgedFactorsConfig {
            raw_characteristic_factor_return: T::from_f64(0.046) + T::from_f64(0.006) * x0,
            raw_characteristic_factor_variance: T::from_f64(0.014) + T::from_f64(0.002) * x1,
            unpriced_hedge_portfolio_variance: T::from_f64(0.0082) + T::from_f64(0.0010) * x2,
            factor_hedge_covariance: T::from_f64(0.0064) + T::from_f64(0.0008) * x3,
            hedge_portfolio_expected_return: T::from_f64(0.0018) + T::from_f64(0.0004) * x0,
        },
    );

    let bp_pred = ql_portfolio::evaluate_brunnermeier_pedersen_predatory_trading_execution(
        &ql_portfolio::BrunnermeierPedersenPredatoryTradingExecutionConfig {
            distressed_liquidation_size: T::from_f64(11.5) + T::from_f64(1.0) * x0,
            permanent_impact_lambda: T::from_f64(0.043) + T::from_f64(0.005) * x1,
            temporary_friction_eta: T::from_f64(0.011) + T::from_f64(0.002) * x2,
            arbitrageur_holding_cost: T::from_f64(0.14) + T::from_f64(0.02) * x3,
            number_of_predators: T::from_f64(2.0) + T::from_f64(0.4) * x0,
        },
    );

    let blt = ql_dml::evaluate_bollerslev_li_todorov_continuous_discontinuous_beta(
        &ql_dml::BollerslevLiTodorovContinuousDiscontinuousBetaConfig {
            truncated_continuous_covariation: T::from_f64(0.0175) + T::from_f64(0.0020) * x0,
            truncated_continuous_market_variation: T::from_f64(0.0195) + T::from_f64(0.0020) * x1,
            intraday_jump_covariation: T::from_f64(0.0105) + T::from_f64(0.0015) * x2,
            intraday_market_jump_variation: T::from_f64(0.0072) + T::from_f64(0.0010) * x3,
            continuous_beta_risk_price: T::from_f64(0.034) + T::from_f64(0.004) * x0,
            discontinuous_jump_beta_risk_price: T::from_f64(0.080) + T::from_f64(0.008) * x1,
        },
    );

    let gkp = ql_models::evaluate_garleanu_kogan_panageas_displacement_risk_sdf(
        &ql_models::GarleanuKoganPanageasDisplacementRiskSdfConfig {
            relative_risk_aversion: T::from_f64(4.3) + T::from_f64(0.4) * x0,
            cohort_arrival_rate_nu: T::from_f64(0.043) + T::from_f64(0.005) * x1,
            embodied_innovation_volatility: T::from_f64(0.155) + T::from_f64(0.015) * x2,
            neutral_productivity_volatility: T::from_f64(0.034) + T::from_f64(0.004) * x3,
            growth_option_share: T::from_f64(0.53) + T::from_f64(0.05) * x0,
        },
    );

    bh.ten_year_robust_bias_corrected_return
        + lyz.auction_cycle_round_trip_return_bps * T::from_f64(0.01)
        + g_cdo.short_maturity_incomplete_info_spread_bps * T::from_f64(0.01)
        + tod.jump_component_vrp
        + (js.ten_year_collateralized_swap_rate * T::from_f64(100.0)
            + js.ten_year_collateral_swap_spread_bps * T::from_f64(0.01)
            + js.csa_vs_uncollateralized_basis_bps * T::from_f64(0.01))
        + hir.one_year_equilibrium_futures_price * T::from_f64(0.01)
        + (eng.engel_horizon_sign_reversal_wedge
            + eng.horizon_profile[3].projected_real_exchange_rate_deviation)
            * T::from_f64(0.1)
        + bd_max.american_max_call_value * T::from_f64(0.01)
        + dmrs.characteristic_hedged_sharpe_ratio * T::from_f64(0.1)
        + bp_pred.predatory_distressed_liquidation_cost * T::from_f64(0.01)
        + blt.total_two_beta_expected_return
        + gkp.displacement_value_minus_growth_spread
        + gkp.cohort_profile[3].cohort_expected_excess_return
}

def_dual4_benchmark! { benchmark_bauer_hamilton_robust_bond_premia_lou_yan_zhang_treasury_auction_concession_giesecke_incomplete_info_cdo_todorov_jump_variance_risk_premium_johannes_sundaresan_collateral_swap_basis_hirshleifer_residual_risk_futures_engel_short_long_run_real_fx_puzzle_broadie_detemple_multi_asset_american_max_daniel_mota_rottke_santos_hedged_factors_brunnermeier_pedersen_predatory_trading_bollerslev_li_todorov_continuous_jump_beta_garleanu_kogan_panageas_displacement_sdf => "94_bauer_hamilton_robust_bond_premia_lou_yan_zhang_treasury_auction_concession_giesecke_incomplete_info_cdo_todorov_jump_variance_risk_premium_johannes_sundaresan_collateral_swap_basis_hirshleifer_residual_risk_futures_engel_short_long_run_real_fx_puzzle_broadie_detemple_multi_asset_american_max_daniel_mota_rottke_santos_hedged_factors_brunnermeier_pedersen_predatory_trading_bollerslev_li_todorov_continuous_jump_beta_garleanu_kogan_panageas_displacement_sdf", "Bauer-Hamilton-Robust-Bond-Premia / Lou-Yan-Zhang-Treasury-Auction / Giesecke-Incomplete-Info-CDO / Todorov-Jump-VRP / Johannes-Sundaresan-Collateral-Swap / Hirshleifer-Residual-Risk-Futures / Engel-Short-Long-Real-FX / Broadie-Detemple-Multi-Asset-American / DMRS-Characteristic-Hedged-Factors / Brunnermeier-Pedersen-Predatory-Trading / BLT-Continuous-Jump-Beta / GKP-Displacement-Risk-SDF AD", 1e-3, bauer_hamilton_robust_bond_premia_lou_yan_zhang_treasury_auction_concession_giesecke_incomplete_info_cdo_todorov_jump_variance_risk_premium_johannes_sundaresan_collateral_swap_basis_hirshleifer_residual_risk_futures_engel_short_long_run_real_fx_puzzle_broadie_detemple_multi_asset_american_max_daniel_mota_rottke_santos_hedged_factors_brunnermeier_pedersen_predatory_trading_bollerslev_li_todorov_continuous_jump_beta_garleanu_kogan_panageas_displacement_sdf_workloads }
