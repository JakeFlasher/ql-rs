impl DeskWorkstation {
    pub fn mcculloch_tax_curve_andersen_buffum_cb_okane_recovery_lock_cds_derman_kani_implied_tree_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let mc_tax = ql_curves::evaluate_mcculloch_litzenberger_tax_clientele_discount_curve(
            &ql_curves::McCullochTaxClienteleCurveSpec {
                low_coupon_rate_c_low: 0.025,
                high_coupon_rate_c_high: 0.060,
                low_coupon_bond_price_p_low: 0.985,
                high_coupon_bond_price_p_high: 1.010,
                marginal_income_tax_rate_tau_inc: 0.28 + inflation * 0.2,
                capital_gains_tax_rate_tau_cg: 0.15,
                municipal_credit_liquidity_spread: 0.0035 + credit_bump,
            },
        );
        let ab_cb = ql_fixed_income::evaluate_andersen_buffum_equity_linked_hazard_convertible_bond(
            &ql_fixed_income::AndersenBuffumConvertibleBondSpec {
                spot_price_s0: spot,
                conversion_ratio: 1.05,
                baseline_hazard_lambda0: 0.028 + credit_bump,
                hazard_power_elasticity_p: 1.25,
                bond_recovery_rate_r: 0.40,
                coupon_rate_c: 0.045,
                risk_free_rate_r: r,
                stock_volatility_sigma: vol,
            },
        );
        let ok_rl = ql_credit::evaluate_okane_brigo_recovery_lock_and_digital_default_swap(
            &ql_credit::OkaneBrigoRecoveryLockCdsSpec {
                market_cds_spread_s_mkt: 0.0180 + credit_bump,
                conventional_quoting_recovery_r_conv: 0.40,
                expected_physical_recovery_r_bar: 0.34,
                recovery_lock_strike_r_lock: 0.38,
                hazard_recovery_correlation_rho: -0.45,
                recovery_volatility_sigma_r: 0.18,
                risk_free_rate_r: r,
                maturity_years_t: 5.0,
            },
        );
        let dk_tree = ql_vol::evaluate_derman_kani_implied_tree_arrow_debreu_local_volatility(
            &ql_vol::DermanKaniImpliedTreeSpec {
                central_node_spot_si: spot,
                arrow_debreu_state_price_lambda: 0.96,
                atm_implied_volatility_sigma: vol,
                smile_skew_slope_beta: -0.15 - credit_bump,
                risk_free_rate_r: r,
                dividend_yield_q: 0.015,
                step_years_dt: 0.25,
            },
        );
        let kg_lva = ql_xva::evaluate_kenyon_green_asymmetric_csa_collateral_liquidity_lva(
            &ql_xva::KenyonGreenCsaLvaSpec {
                expected_portfolio_mtm_mu: 6.0,
                portfolio_mtm_volatility_sigma: 24.0 + credit_bump * 50.0,
                csa_receive_threshold_h_rec: 5.0,
                csa_post_threshold_h_post: 2.0,
                posted_collateral_liquidity_spread: 0.0045 + credit_bump,
                received_collateral_remuneration_drag: 0.0020,
                ois_discount_rate_r: r,
                maturity_years_t: 5.0,
            },
        );
        let bdj_gas = ql_commodities::evaluate_boogert_de_jong_gas_storage_ratchet_injection_withdrawal_spread(
            &ql_commodities::BoogertDeJongGasRatchetSpec {
                summer_injection_forward_f_sum: 2.85,
                winter_withdrawal_forward_f_win: 4.10 + inflation * 5.0,
                working_gas_fill_fraction: 0.45,
                ratchet_pressure_attenuation_alpha: 0.35,
                variable_injection_withdrawal_cost: 0.12,
                calendar_spread_normal_volatility_sigma: 0.85 + credit_bump * 2.0,
                risk_free_rate_r: r,
            },
        );
        let gk_baw = ql_fx::evaluate_garman_kohlhagen_biger_hull_fx_early_exercise_premium(
            &ql_fx::GarmanKohlhagenBawFxSpec {
                spot_fx_s0: 1.10,
                strike_k: 1.08,
                domestic_rate_rd: r,
                foreign_rate_rf: 0.055 + credit_bump,
                fx_volatility_sigma: 0.12,
                maturity_years_t: 1.0,
            },
        );
        let hh_bin = ql_exotics::evaluate_hui_haug_one_touch_and_no_touch_binary_barrier(
            &ql_exotics::HuiHaugBinaryBarrierSpec {
                spot_price_s0: spot,
                down_barrier_h: spot * 0.88,
                cash_rebate_k: 10.0,
                risk_free_rate_r: r,
                dividend_yield_q: 0.015,
                volatility_sigma: vol,
                maturity_years_t: 1.0,
            },
        );
        let kr_hj = ql_portfolio::evaluate_kan_robotti_misspecification_robust_hj_factor_distance(
            &ql_portfolio::KanRobottiHjDistanceSpec {
                traded_factor_mean_mu1: 0.068,
                nontraded_factor_price_lambda2: 0.045,
                test_asset_1_pricing_error_alpha1: 0.018 + credit_bump,
                test_asset_2_pricing_error_alpha2: -0.014,
                test_asset_1_variance_v1: 0.036,
                test_asset_2_variance_v2: 0.044,
                test_asset_correlation_rho12: 0.30,
                sample_observations_t_obs: 180.0,
            },
        );
        let cj_of = ql_portfolio::evaluate_cartea_jaimungal_order_flow_alpha_optimal_liquidation(
            &ql_portfolio::CarteaJaimungalOrderFlowLiquidationSpec {
                initial_inventory_q0: 100.0,
                order_flow_signal_mu0: 0.35 - credit_bump * 2.0,
                signal_mean_reversion_kappa: 2.50,
                temporary_impact_k: 0.0040,
                running_inventory_penalty_phi: 0.012,
                terminal_liquidation_penalty_a: 0.080,
                horizon_t: 1.0,
            },
        );
        let asj_jmp = ql_dml::evaluate_ait_sahalia_jacod_power_variation_jump_activity_test(
            &ql_dml::AitSahaliaJacodJumpTestSpec {
                fine_grid_power_variation_b_fine: 0.0085 + credit_bump * 0.02,
                coarse_grid_power_variation_b_coarse: 0.0092,
                power_exponent_p: 4.0,
                subsampling_multiplier_k: 2.0,
                multipower_quarticity_scale_a2p: 0.00018,
                high_frequency_sample_size_n: 390.0,
            },
        );
        let wac_dis = ql_models::evaluate_wachter_time_varying_disaster_intensity_equity_volatility(
            &ql_models::WachterDisasterVolatilitySpec {
                current_disaster_intensity_lambda: 0.0355 + credit_bump,
                long_run_disaster_intensity_lambda_bar: 0.0355,
                intensity_mean_reversion_kappa: 0.080,
                intensity_volatility_sigma_lambda: 0.067,
                diffusive_consumption_volatility_sigma_c: 0.020,
                relative_risk_aversion_gamma: 3.0,
                disaster_contraction_fraction_b: 0.22,
                dividend_leverage_phi: 2.6,
            },
        );

        mc_tax.municipal_to_treasury_yield_ratio * 10.0
            + ab_cb.convertible_bond_value * 0.1
            + ok_rl.recovery_adjusted_digital_protection_pv * 100.0
            + dk_tree.implied_node_local_volatility * 10.0
            + kg_lva.total_asymmetric_csa_lva_charge * 10.0
            + bdj_gas.ratchet_adjusted_storage_option_value * 10.0
            + gk_baw.american_fx_call_value * 100.0
            + hh_bin.cash_at_hit_one_touch_value
            + kr_hj.kan_robotti_hj_t_statistic * 10.0
            + cj_of.optimal_initial_trading_speed * 0.1
            + asj_jmp.standardized_asj_jump_z_statistic
            + wac_dis.equilibrium_equity_risk_premium * 100.0
    }
    pub fn mcculloch_tax_curve_andersen_buffum_cb_okane_recovery_lock_cds_derman_kani_implied_tree_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::mcculloch_tax_curve_andersen_buffum_cb_okane_recovery_lock_cds_derman_kani_implied_tree_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn hagan_west_monotone_convex_fabozzi_effective_duration_oas_frye_altman_downturn_lgd_gatheral_jacquier_svi_arbitrage_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let hw_mc = ql_curves::evaluate_hagan_west_monotone_convex_forward_interpolation(
            &ql_curves::HaganWestMonotoneConvexSpec {
                interval_start_years_t0: 2.0,
                interval_end_years_t1: 5.0,
                target_maturity_years_t: 3.4,
                start_zero_rate_r0: r,
                previous_discrete_forward_f_prev: r + 0.001,
                current_discrete_forward_f_curr: r + 0.007,
                next_discrete_forward_f_next: r + 0.013,
                node_blending_weight_w: 0.50,
            },
        );
        let fab_oas =
            ql_fixed_income::evaluate_fabozzi_tuckman_effective_duration_and_convexity_oas(
                &ql_fixed_income::FabozziEffectiveDurationOasSpec {
                    benchmark_yield_y0: r,
                    option_adjusted_spread_oas: 0.0085 + credit_bump,
                    coupon_rate_c: 0.056,
                    call_price_k: 100.5,
                    bond_price_volatility_sigma: 0.065,
                    parallel_yield_shift_dy: 0.0025,
                    maturity_years_t: 5.0,
                },
            );
        let fa_lgd = ql_credit::evaluate_frye_altman_procyclical_downturn_lgd_credit_loss(
            &ql_credit::FryeAltmanDownturnLgdSpec {
                default_threshold_z_pd: -2.0537 + credit_bump * 5.0,
                asset_factor_correlation_rho: 0.18,
                expected_recovery_rate_mu_r: 0.45,
                recovery_volatility_sigma_r: 0.20,
                recovery_factor_loading_q_r: 0.55,
                adverse_macro_quantile_z_alpha: 2.3263,
            },
        );
        let gj_svi = ql_vol::evaluate_gatheral_jacquier_svi_calendar_and_butterfly_arbitrage(
            &ql_vol::GatheralJacquierSviSurfaceArbitrageSpec {
                log_moneyness_k: -0.10,
                svi_level_a: vol * vol * 0.6,
                svi_slope_b: 0.14 + credit_bump,
                svi_correlation_rho: -0.45,
                svi_center_m: 0.02,
                svi_smoothness_sigma: 0.18,
                maturity_years_t1: 1.0,
                calendar_variance_growth_dw_dt: 0.048,
            },
        );
        let gb_bcva = ql_xva::evaluate_gregory_brigo_first_to_default_bilateral_cva_dva(
            &ql_xva::GregoryBrigoBilateralCvaDvaSpec {
                expected_positive_exposure_epe: 18.0,
                expected_negative_exposure_ene: 11.0,
                counterparty_hazard_lambda_c: 0.026 + credit_bump,
                bank_own_hazard_lambda_b: 0.015,
                common_shock_hazard_lambda_cb: 0.004,
                counterparty_lgd_c: 0.60,
                bank_own_lgd_b: 0.60,
                risk_free_rate_r: r,
                maturity_years_t: 5.0,
            },
        );
        let bs_mine =
            ql_commodities::evaluate_brennan_schwartz_natural_resource_mine_hysteresis_option(
                &ql_commodities::BrennanSchwartzMineHysteresisSpec {
                    commodity_spot_price_p0: 4.10 + inflation * 5.0,
                    variable_extraction_cost_c: 2.40,
                    reopening_investment_cost_i: 8.50,
                    suspension_closure_cost_k: 1.80,
                    convenience_yield_delta: 0.045,
                    risk_free_rate_r: r,
                    commodity_volatility_sigma: 0.26 + credit_bump,
                },
            );
        let wys_fad = ql_fx::evaluate_wystup_fx_corridor_fader_option_and_forward(
            &ql_fx::WystupFxFaderOptionSpec {
                spot_fx_s0: 1.09,
                strike_k: 1.07,
                corridor_lower_bound_l: 1.03,
                corridor_upper_bound_u: 1.16,
                domestic_rate_rd: r,
                foreign_rate_rf: 0.024,
                fx_volatility_sigma: 0.11 + credit_bump,
                maturity_years_t: 1.0,
            },
        );
        let bd_cap = ql_exotics::evaluate_broadie_detemple_american_capped_call_option(
            &ql_exotics::BroadieDetempleAmericanCappedCallSpec {
                spot_price_s0: spot,
                strike_k: spot * 0.96,
                cap_level_l: spot * 1.18,
                risk_free_rate_r: r,
                dividend_yield_q: 0.025,
                volatility_sigma: vol,
                maturity_years_t: 1.0,
            },
        );
        let meu_ep =
            ql_portfolio::evaluate_meucci_satchell_scowcroft_entropy_pooling_view_allocation(
                &ql_portfolio::MeucciEntropyPoolingAllocationSpec {
                    prior_mean_asset1_mu1: 0.065,
                    prior_mean_asset2_mu2: 0.050,
                    prior_variance_asset1_v1: 0.040,
                    prior_variance_asset2_v2: 0.030,
                    prior_correlation_rho12: 0.35,
                    spread_view_target_v: 0.032 + credit_bump,
                    spread_view_variance_tau2: 0.022,
                    view_confidence_c: 0.65,
                },
            );
        let cds_rob = ql_portfolio::evaluate_cont_deguest_scandolo_tail_risk_influence_sensitivity(
            &ql_portfolio::ContDeguestScandoloRobustRiskSpec {
                loss_location_mu: 0.012,
                tail_scale_s: 0.025 + credit_bump,
                tail_index_xi: 0.24,
                tail_probability_p: 0.025,
                contamination_epsilon: 0.002,
                stress_outlier_loss_z: 0.28,
            },
        );
        let pss_ardl = ql_dml::evaluate_pesaran_shin_smith_ardl_bounds_cointegration_test(
            &ql_dml::PesaranShinSmithArdlBoundsSpec {
                lagged_dependent_coef_pi_yy: -0.24,
                lagged_regressor_coef_pi_yx: 0.36 + credit_bump,
                lagged_y_variance_s_yy: 1.45,
                lagged_x_variance_s_xx: 1.80,
                lagged_yx_covariance_s_yx: 0.95,
                residual_variance_sigma2: 0.085,
                sample_size_t_obs: 120.0,
            },
        );
        let cee_nk = ql_models::evaluate_christiano_eichenbaum_evans_calvo_investment_nk_impulse(
            &ql_models::ChristianoEichenbaumEvansNkSpec {
                calvo_price_stickiness_xi_p: 0.68,
                inflation_indexation_iota_p: 0.45,
                discount_factor_beta: 0.99,
                habit_persistence_h: 0.70,
                investment_adjustment_curvature_kappa_i: 4.50,
                steady_state_investment_share: 0.22,
                real_interest_rate_shock: 0.010 + credit_bump,
            },
        );

        hw_mc.interpolated_zero_rate * 100.0
            + fab_oas.effective_duration
            + fa_lgd.procyclical_downturn_stressed_loss * 100.0
            + gj_svi.dupire_local_volatility * 10.0
            + gb_bcva.net_bilateral_cva_charge
            + bs_mine.operating_mine_total_value * 0.1
            + wys_fad.fade_in_corridor_call_value * 100.0
            + bd_cap.american_capped_call_value * 0.5
            + meu_ep.posterior_squared_sharpe_ratio * 10.0
            + cds_rob.contaminated_median_to_expected_shortfall_ratio * 10.0
            + pss_ardl.long_run_multiplier_standard_error * 10.0
            + cee_nk.contractionary_inflation_impulse_response * 100.0
    }
    pub fn hagan_west_monotone_convex_fabozzi_effective_duration_oas_frye_altman_downturn_lgd_gatheral_jacquier_svi_arbitrage_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::hagan_west_monotone_convex_fabozzi_effective_duration_oas_frye_altman_downturn_lgd_gatheral_jacquier_svi_arbitrage_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn mercurio_russo_ibor_ois_basis_jarrow_yildirim_yoy_inflation_duffie_lando_hybrid_cds_bayer_friz_gatheral_rough_skew_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let mr_basis = ql_curves::evaluate_mercurio_russo_ibor_ois_credit_liquidity_basis(
            &ql_curves::MercurioRussoIborOisCreditLiquiditySpec {
                ois_rate_r: r,
                interbank_credit_hazard_lambda: 0.0045 + credit_bump * 0.5,
                interbank_loss_given_default: 0.60,
                term_liquidity_spread_l: 0.0018 + credit_bump * 0.2,
                credit_liquidity_covariance_gamma: 0.0008,
                accrual_tenor_tau: 0.50,
            },
        );
        let jy_yoy =
            ql_fixed_income::evaluate_jarrow_yildirim_yoy_inflation_swap_convexity_adjustment(
                &ql_fixed_income::JarrowYildirimYoyInflationConvexitySpec {
                    nominal_forward_rate_f_n: r + 0.006,
                    real_forward_rate_f_r: r - inflation,
                    nominal_rate_volatility_sigma_n: 0.0085,
                    real_rate_volatility_sigma_r: 0.0065,
                    cpi_index_volatility_sigma_i: 0.012 + credit_bump,
                    nominal_real_correlation_rho_nr: 0.55,
                    real_cpi_correlation_rho_ri: -0.25,
                    period_start_years_t_prev: 4.0,
                },
            );
        let dl_cds = ql_credit::evaluate_duffie_lando_das_sundaram_imperfect_information_cds_spread(
            &ql_credit::DuffieLandoDasSundaramHybridCdsSpec {
                reported_log_distance_to_default: 0.55 - credit_bump * 4.0,
                asset_volatility_sigma_v: 0.25,
                accounting_noise_std_a: 0.18,
                surprise_jump_hazard_lambda0: 0.032 + credit_bump,
                jump_leverage_sensitivity_eta: 1.40,
                recovery_rate_r: 0.40,
                maturity_years_t: 1.0,
            },
        );
        let bfg_skew = ql_vol::evaluate_bayer_friz_gatheral_rough_bergomi_power_law_skew(
            &ql_vol::BayerFrizGatheralRoughSkewSpec {
                initial_forward_variance_xi0: vol * vol,
                hurst_exponent_h: 0.12,
                vol_of_vol_eta: 1.85 + credit_bump * 5.0,
                spot_vol_correlation_rho: -0.75,
                log_moneyness_k: -0.08,
                maturity_years_t: 0.25,
            },
        );
        let aps_mpor = ql_xva::evaluate_andersen_pykhtin_sokol_mpor_dispute_spike_cva(
            &ql_xva::AndersenPykhtinSokolMporDisputeSpec {
                portfolio_mtm_volatility_sigma: 42.0,
                base_mpor_years_delta: 0.040,
                unpaid_cashflow_spike_c: 3.20,
                variation_margin_receipt_fraction_alpha: 0.25,
                initial_margin_cushion_i0: 4.50,
                counterparty_hazard_lambda: 0.024 + credit_bump,
                counterparty_lgd: 0.60,
                ois_discount_rate_r: r,
            },
        );
        let bs_crack =
            ql_commodities::evaluate_bjerksund_stensland_three_asset_321_refinery_crack_option(
                &ql_commodities::BjerksundStenslandRefineryCrack321Spec {
                    crude_futures_price_f_c: 76.0 + inflation * 50.0,
                    gasoline_futures_price_f_g: 94.0 + inflation * 60.0,
                    distillate_futures_price_f_h: 98.0 + inflation * 65.0,
                    refining_strike_k: 16.0,
                    refined_basket_volatility_sigma_p: 0.29 + credit_bump,
                    crude_volatility_sigma_c: 0.27,
                    basket_crude_correlation_rho: 0.86,
                    risk_free_rate_r: r,
                },
            );
        let cc_pcs = ql_fx::evaluate_carr_chou_put_call_symmetry_static_barrier_replication(
            &ql_fx::CarrChouSymmetryBarrierReplicationSpec {
                spot_fx_s0: 1.12,
                strike_k: 1.10,
                down_barrier_h: 1.02,
                domestic_rate_rd: r,
                foreign_rate_rf: 0.028,
                call_strike_volatility_sigma_k: 0.115 + credit_bump,
                reflected_put_volatility_sigma_star: 0.132 + credit_bump,
                maturity_years_t: 1.0,
            },
        );
        let cjy_par = ql_exotics::evaluate_chesney_jeanblanc_yor_parisian_excursion_barrier_call(
            &ql_exotics::ChesneyJeanblancYorParisianBarrierSpec {
                spot_price_s0: spot,
                strike_k: spot * 0.95,
                down_barrier_h: spot * 0.87,
                excursion_window_years_d: 0.06,
                risk_free_rate_r: r,
                dividend_yield_q: 0.015,
                volatility_sigma: vol,
                maturity_years_t: 1.0,
            },
        );
        let dmb_norm =
            ql_portfolio::evaluate_demiguel_brodie_norm_constrained_minimum_variance_shrinkage(
                &ql_portfolio::DeMiguelBrodieNormConstrainedPortfolioSpec {
                    asset_1_variance_v1: vol * vol,
                    asset_2_variance_v2: 0.028,
                    asset_correlation_rho12: 0.25,
                    ridge_norm_penalty_lambda2: 0.018 + credit_bump,
                    gross_exposure_penalty_lambda1: 0.008,
                    asset_1_expected_return_mu1: 0.075,
                    asset_2_expected_return_mu2: 0.052,
                },
            );
        let glft_mm = ql_portfolio::evaluate_gueant_lehalle_tapia_inventory_market_making_quotes(
            &ql_portfolio::GueantLehalleTapiaMarketMakingSpec {
                current_inventory_q: 3.0,
                mid_price_volatility_sigma: 0.45 + credit_bump * 5.0,
                risk_aversion_gamma: 0.12,
                order_intensity_decay_kappa: 1.60,
                baseline_arrival_intensity_a: 18.0,
                remaining_horizon_tau: 0.50,
            },
        );
        let hw_spa = ql_dml::evaluate_hansen_white_superior_predictive_ability_test(
            &ql_dml::HansenWhiteSuperiorPredictiveAbilitySpec {
                model_1_mean_loss_reduction_d1: 0.045 + credit_bump,
                model_2_mean_loss_reduction_d2: -0.024,
                model_1_hac_variance_w1: 0.065,
                model_2_hac_variance_w2: 0.080,
                cross_model_correlation_rho12: 0.35,
                out_of_sample_observations_n: 150.0,
            },
        );
        let bs_par = ql_models::evaluate_brunnermeier_sannikov_intermediary_volatility_paradox(
            &ql_models::BrunnermeierSannikovVolatilityParadoxSpec {
                intermediary_wealth_share_eta: 0.24 - credit_bump * 2.0,
                fundamental_capital_volatility_sigma: 0.025 + credit_bump * 0.5,
                expert_productivity_wedge_delta_a: 0.055,
                fire_sale_illiquidity_sensitivity_phi: 2.20,
                household_discount_rate_rho: 0.050,
                intermediary_leverage_ratio: 3.20,
            },
        );

        mr_basis.total_ibor_ois_additive_basis * 1000.0
            + jy_yoy.discounted_yoy_swaplet_value
            + dl_cds.fair_short_maturity_cds_spread * 100.0
            + bfg_skew.rough_bergomi_implied_volatility * 10.0
            + aps_mpor.aps_mpor_adjusted_cva
            + bs_crack.refinery_321_crack_call_value
            + cc_pcs.static_replicated_down_and_out_call * 100.0
            + cjy_par.parisian_down_and_out_call_value * 0.5
            + dmb_norm.regularized_portfolio_sharpe_ratio * 10.0
            + glft_mm.expected_instantaneous_spread_capture
            + hw_spa.hansen_spa_adjusted_p_value * 100.0
            + bs_par.volatility_paradox_amplification_ratio
    }
    pub fn mercurio_russo_ibor_ois_basis_jarrow_yildirim_yoy_inflation_duffie_lando_hybrid_cds_bayer_friz_gatheral_rough_skew_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::mercurio_russo_ibor_ois_basis_jarrow_yildirim_yoy_inflation_duffie_lando_hybrid_cds_bayer_friz_gatheral_rough_skew_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn filipovic_larsson_trolle_linear_rational_duffie_krishnamurthy_special_repo_duffie_saita_wang_stochastic_default_carr_madan_neuberger_log_contract_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let flt_lr = ql_curves::evaluate_filipovic_larsson_trolle_linear_rational_zlb_curve(
            &ql_curves::FilipovicLarssonTrolleLinearRationalCurveSpec {
                asymptotic_rate_alpha: r + 0.010,
                factor_1_state_x1: 0.35 + credit_bump * 2.0,
                factor_2_state_x2: 0.25,
                factor_1_mean_theta1: 0.30,
                factor_2_mean_theta2: 0.20,
                factor_1_speed_kappa1: 0.45,
                factor_2_speed_kappa2: 0.18,
                factor_1_volatility_sigma1: 0.14 + credit_bump,
                maturity_years_t: 5.0,
            },
        );
        let dk_repo =
            ql_fixed_income::evaluate_duffie_krishnamurthy_on_the_run_special_repo_premium(
                &ql_fixed_income::DuffieKrishnamurthySpecialRepoTreasurySpec {
                    general_collateral_repo_rate: r,
                    initial_repo_specialness_s0: 0.0110 + credit_bump,
                    specialness_decay_rate_kappa: 3.20,
                    short_squeeze_sensitivity_gamma: 0.0085,
                    short_to_float_ratio_q: 0.35,
                    remaining_auction_cycle_years: 0.25,
                    modified_duration_d_mod: 7.80,
                    dealer_intermediation_haircut_h: 0.18,
                },
            );
        let dsw_def = ql_credit::evaluate_duffie_saita_wang_stochastic_covariate_survival(
            &ql_credit::DuffieSaitaWangMultiPeriodDefaultSpec {
                baseline_log_hazard_beta0: -2.40 + credit_bump * 5.0,
                initial_distance_to_default_dd0: 2.60 - credit_bump * 5.0,
                long_run_distance_to_default_bar: 2.20,
                dd_mean_reversion_kappa: 0.38,
                dd_volatility_sigma: 0.45,
                dd_hazard_loading_beta_d: 0.85,
                horizon_years_t: 3.0,
            },
        );
        let cmn_log = ql_vol::evaluate_carr_madan_neuberger_log_contract_variance_replication(
            &ql_vol::CarrMadanNeubergerLogContractReplicationSpec {
                atm_implied_volatility_sigma: vol,
                smile_skew_slope_psi: -0.22 - credit_bump,
                smile_wing_curvature_kappa: 0.45,
                strike_grid_spacing_dk: 0.025,
                discrete_rebalancing_count_n: 252.0,
                maturity_years_t: 1.0,
            },
        );
        let hwbk_fva = ql_xva::evaluate_hull_white_burgard_kjaer_fva_dva2_separation(
            &ql_xva::HullWhiteBurgardKjaerFvaWindfallSpec {
                expected_positive_exposure_epe: 22.0,
                expected_negative_exposure_ene: 9.5,
                bank_default_hazard_lambda_b: 0.016 + credit_bump,
                bank_loss_given_default_lgd_b: 0.60,
                pure_liquidity_funding_spread_s_liq: 0.0045 + credit_bump * 0.5,
                counterparty_hazard_lambda_c: 0.020 + credit_bump,
                ois_risk_free_rate_r: r,
                maturity_years_t: 5.0,
            },
        );
        let ccd_cy =
            ql_commodities::evaluate_casassus_collin_dufresne_level_dependent_convenience_yield(
                &ql_commodities::CasassusCollinDufresneConvenienceYieldSpec {
                    spot_price_s0: 82.0 + inflation * 50.0,
                    equilibrium_spot_anchor_s_bar: 70.0,
                    baseline_convenience_yield_delta0: 0.035,
                    spot_level_sensitivity_alpha_x: 0.42,
                    rate_sensitivity_alpha_r: 0.30,
                    risk_free_rate_r0: r,
                    spot_volatility_sigma_s: 0.28 + credit_bump,
                    market_price_of_risk_lambda_s: 0.35,
                    maturity_years_t: 1.5,
                },
            );
        let lrv_fx = ql_fx::evaluate_lustig_roussanov_verdelhan_fx_carry_factor_pricing(
            &ql_fx::LustigRoussanovVerdelhanFxCarryFactorSpec {
                interest_rate_differential_di: 0.038 + credit_bump,
                dollar_factor_beta_dol: 0.95,
                carry_slope_beta_hml: 0.65,
                global_vol_beta_vol: -0.42,
                dollar_factor_risk_price_lambda_dol: 0.015,
                carry_slope_risk_price_lambda_hml: 0.048,
                global_vol_risk_price_lambda_vol: -0.025,
                carry_factor_volatility_sigma_hml: 0.095 + credit_bump,
            },
        );
        let cl_corr = ql_exotics::evaluate_carr_lee_corridor_conditional_variance_swap(
            &ql_exotics::CarrLeeCorridorVarianceSwapSpec {
                forward_price_f0: spot,
                lower_corridor_barrier_b: spot * 0.94,
                atmf_volatility_sigma0: vol,
                skew_slope_psi: -0.18 - credit_bump,
                risk_free_rate_r: r,
                maturity_years_t: 1.0,
            },
        );
        let guw_mp = ql_portfolio::evaluate_garlappi_uppal_wang_multi_prior_ambiguity_portfolio(
            &ql_portfolio::GarlappiUppalWangMultiPriorPortfolioSpec {
                sample_mean_asset1_mu1: 0.085,
                sample_mean_asset2_mu2: 0.050,
                variance_asset1_v1: vol * vol,
                variance_asset2_v2: 0.026,
                correlation_rho12: 0.25,
                risk_aversion_gamma: 3.0,
                ambiguity_radius_epsilon: 0.42 + credit_bump * 5.0,
                estimation_sample_size_t: 60.0,
            },
        );
        let mf_evt = ql_portfolio::evaluate_mcneil_frey_garch_filtered_evt_pot_tail_risk(
            &ql_portfolio::McNeilFreyConditionalEvtGarchRiskSpec {
                conditional_loss_mean_mu: 0.0005,
                garch_omega: 0.000012,
                garch_arch_shock_term: 0.00018 + credit_bump * 0.01,
                garch_lagged_variance_term: 0.00022,
                standardized_pot_threshold_u: 1.65,
                threshold_exceedance_rate_pu: 0.060,
                gpd_shape_index_xi: 0.22 + credit_bump,
                gpd_scale_beta: 0.52,
            },
        );
        let pat_sjc = ql_dml::evaluate_patton_symmetrized_joe_clayton_tail_dependence(
            &ql_dml::PattonSymmetrizedJoeClaytonCopulaSpec {
                lower_tail_intercept_omega_l: -0.35 + credit_bump * 5.0,
                lower_tail_persistence_beta_l: 1.40,
                lagged_lower_tail_tau_l: 0.38,
                upper_tail_intercept_omega_u: -0.85,
                upper_tail_persistence_beta_u: 1.10,
                lagged_upper_tail_tau_u: 0.24,
                pit_discrepancy_forcing_delta: 0.18,
                forcing_sensitivity_alpha: -1.60,
            },
        );
        let pv_pol = ql_models::evaluate_pastor_veronesi_political_uncertainty_risk_premium(
            &ql_models::PastorVeronesiPoliticalUncertaintySpec {
                perceived_policy_impact_g_hat: -0.012 - credit_bump,
                prior_policy_uncertainty_sigma_g0: 0.035 + credit_bump,
                fundamental_macro_volatility_sigma_m: 0.14,
                political_cost_dispersion_sigma_pol: 0.085,
                investor_risk_aversion_gamma: 3.50,
                bayesian_learning_duration_tau: 2.0,
            },
        );

        flt_lr.state_dependent_yield_volatility * 10.0
            + dk_repo.annualized_specialness_pickup_rate
            + dsw_def.multi_period_default_probability * 10.0
            + cmn_log.discrete_replication_rmse * 1000.0
            + hwbk_fva.funding_benefit_adjustment_fba
            + ccd_cy.equilibrium_futures_price * 0.1
            + lrv_fx.carry_factor_sharpe_ratio * 10.0
            + cl_corr.corridor_variance_swap_pv
            + guw_mp.max_min_certainty_equivalent * 100.0
            + mf_evt.conditional_evt_garch_es99 * 100.0
            + pat_sjc.symmetrized_tail_asymmetry_wedge * 10.0
            + pv_pol.political_uncertainty_equity_risk_premium * 100.0
    }
    pub fn filipovic_larsson_trolle_linear_rational_duffie_krishnamurthy_special_repo_duffie_saita_wang_stochastic_default_carr_madan_neuberger_log_contract_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::filipovic_larsson_trolle_linear_rational_duffie_krishnamurthy_special_repo_duffie_saita_wang_stochastic_default_carr_madan_neuberger_log_contract_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn lyashenko_mercurio_rfr_in_arrears_pennacchi_sundaresan_coco_at1_pedersen_brigo_cds_index_fep_broadie_jain_sepp_svj_volswap_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let lm_rfr = ql_curves::evaluate_lyashenko_mercurio_rfr_in_arrears_caplet_convexity(
            &ql_curves::LyashenkoMercurioRfrInArrearsCapletSpec {
                forward_rfr_rate_f0: r + 0.010,
                strike_rate_k: 0.040,
                fixing_start_years_t_prev: 0.50,
                accrual_fraction_tau: 0.25,
                rfr_forward_volatility_sigma: 0.24 + credit_bump * 2.0,
                discount_factor_p_ti: (-0.75 * r).exp(),
            },
        );
        let ps_coco = ql_fixed_income::evaluate_pennacchi_sundaresan_coco_at1_trigger_valuation(
            &ql_fixed_income::PennacchiSundaresanCocoAt1TriggerSpec {
                current_cet1_ratio_c0: 0.132 - credit_bump,
                trigger_cet1_ratio_c_trig: 0.070,
                cet1_drift_mu_c: 0.008,
                cet1_volatility_sigma_c: 0.19 + credit_bump * 2.0,
                at1_coupon_rate_q: 0.068,
                equity_conversion_share_chi: 0.45,
                write_down_loss_severity_lwd: 0.85,
                risk_free_rate_r: r,
                horizon_years_t: 5.0,
            },
        );
        let pb_cdx = ql_credit::evaluate_pedersen_brigo_cds_index_option_fep_swaption(
            &ql_credit::PedersenBrigoCdsIndexOptionFepSpec {
                current_index_spread_s0: 0.0095 + credit_bump,
                strike_spread_k: 0.0108,
                index_running_coupon_c: 0.0100,
                forward_rpv01_annuity_a0: 4.15,
                spread_volatility_sigma_s: 0.48 + credit_bump * 2.0,
                recovery_rate_r: 0.40,
                risk_free_rate_rf: r,
                option_expiry_years_te: 0.50,
            },
        );
        let bjs_svj = ql_vol::evaluate_broadie_jain_sepp_svj_volatility_swap_convexity(
            &ql_vol::BroadieJainSeppSvjVolatilitySwapSpec {
                initial_variance_v0: vol * vol,
                long_run_variance_theta: 0.036,
                mean_reversion_kappa: 2.10,
                vol_of_vol_xi: 0.45 + credit_bump * 2.0,
                jump_intensity_lambda_j: 0.65 + credit_bump * 5.0,
                jump_mean_mu_j: -0.075,
                jump_std_sigma_j: 0.095,
                maturity_years_t: 1.0,
            },
        );
        let bcp_wwr = ql_xva::evaluate_brigo_capponi_pallavicini_cds_contagion_wwr_cva(
            &ql_xva::BrigoCapponiPallaviciniCdsContagionWwrSpec {
                counterparty_hazard_lambda_c: 0.022 + credit_bump,
                reference_hazard_lambda_r: 0.018 + credit_bump,
                reference_spread_vol_sigma_r: 0.52,
                spread_correlation_rho_rc: 0.55,
                contagion_hazard_jump_eta: 0.65 + credit_bump * 4.0,
                counterparty_lgd: 0.60,
                risk_free_rate_r: r,
                maturity_years_t: 5.0,
            },
        );
        let rss_store =
            ql_commodities::evaluate_routledge_seppi_spatt_competitive_storage_equilibrium(
                &ql_commodities::RoutledgeSeppiSpattCompetitiveStorageSpec {
                    spot_price_s0: 78.0 + inflation * 40.0,
                    current_inventory_i0: 28.0 - credit_bump * 50.0,
                    critical_stockout_inventory_i_star: 22.0,
                    stockout_convenience_spike_delta: 0.28,
                    storage_cost_rate_c: 0.075,
                    base_spot_volatility_sigma: 0.24 + credit_bump,
                    stockout_vol_amplification_beta: 0.85,
                    maturity_years_t: 1.0,
                },
            );
        let pit_prdc = ql_fx::evaluate_piterbarg_prdc_fx_ir_hybrid_coupon_valuation(
            &ql_fx::PiterbargPrdcHybridSmileCouponSpec {
                spot_fx_s0: 104.0,
                domestic_rate_rd: 0.008,
                foreign_rate_rf: r + 0.012,
                foreign_coupon_gearing_gf: 0.12,
                domestic_coupon_strike_gd: 0.08,
                fx_spot_volatility_sigma_s: 0.115 + credit_bump,
                rate_diff_volatility_sigma_ir: 0.012,
                fx_ir_correlation_rho: 0.35,
                maturity_years_t: 10.0,
            },
        );
        let bgk_bar = ql_exotics::evaluate_broadie_glasserman_kou_discrete_barrier_call(
            &ql_exotics::BroadieGlassermanKouDiscreteBarrierCallSpec {
                spot_price_s0: spot,
                strike_price_k: spot,
                lower_barrier_h: spot * 0.88,
                risk_free_rate_r: r,
                volatility_sigma: vol,
                maturity_years_t: 1.0,
                monitoring_intervals_m: 52.0,
            },
        );
        let bsv_ppp =
            ql_portfolio::evaluate_brandt_santa_clara_valkanov_parametric_portfolio_policy(
                &ql_portfolio::BrandtSantaClaraValkanovPppSpec {
                    value_characteristic_mean_return: 0.045,
                    momentum_characteristic_mean_return: 0.062 - credit_bump,
                    value_characteristic_variance: 0.018,
                    momentum_characteristic_variance: 0.024,
                    value_momentum_covariance: -0.008,
                    benchmark_value_covariance: 0.002,
                    benchmark_momentum_covariance: -0.001,
                    relative_risk_aversion_gamma: 5.0,
                },
            );
        let gss_imp = ql_portfolio::evaluate_gatheral_schied_slynko_transient_impact_execution(
            &ql_portfolio::GatheralSchiedSlynkoTransientImpactSpec {
                order_size_shares_x0: 10.0,
                transient_impact_coeff_eta: 0.085 + credit_bump,
                resilience_decay_rate_rho: 1.60,
                permanent_impact_coeff_gamma: 0.025,
                price_volatility_sigma: vol,
                risk_aversion_lambda: 0.15,
                execution_horizon_hours_t: 4.0,
            },
        );
        let bpq_harq = ql_dml::evaluate_corsi_bollerslev_patton_quaedvlieg_harq_volatility(
            &ql_dml::CorsiBollerslevPattonQuaedvliegHarqSpec {
                intercept_beta0: 0.000018,
                daily_persistence_beta_d: 0.42,
                weekly_persistence_beta_w: 0.34,
                monthly_persistence_beta_m: 0.20,
                quarticity_attenuation_beta_q: -0.16,
                daily_realized_variance_rv_d: 0.00024 + credit_bump * 0.005,
                weekly_realized_variance_rv_w: 0.00018,
                monthly_realized_variance_rv_m: 0.00015,
                realized_quarticity_excess_rq: 0.65 + credit_bump * 5.0,
            },
        );
        let ll_cay = ql_models::evaluate_lettau_ludvigson_cay_conditional_equity_premium(
            &ql_models::LettauLudvigsonCayConditionalRiskPremiumSpec {
                log_consumption_c: 10.24 + inflation * 0.5,
                log_asset_wealth_a: 10.05 - credit_bump * 2.0,
                log_labor_income_y: 10.28,
                asset_wealth_cointegration_share_omega: 0.32,
                baseline_risk_aversion_gamma0: 12.0,
                cay_conditioning_sensitivity_gamma1: 185.0,
                consumption_volatility_sigma_c: 0.018,
                equity_return_volatility_sigma_m: vol,
            },
        );

        lm_rfr.in_arrears_rfr_caplet_pv * 10.0
            + ps_coco.coco_at1_fair_price_pct * 0.1
            + pb_cdx.cds_index_payer_swaption_pv_pct * 10.0
            + bjs_svj.svj_fair_volatility_strike * 10.0
            + bcp_wwr.total_contagion_wwr_cva_pct * 10.0
            + rss_store.equilibrium_futures_price * 0.1
            + pit_prdc.cancelable_prdc_net_value
            + bgk_bar.discrete_bgk_down_and_out_call
            + bsv_ppp.certainty_equivalent_utility_gain_bps * 0.01
            + gss_imp.expected_implementation_shortfall_cost
            + bpq_harq.annualized_harq_volatility_forecast * 10.0
            + ll_cay.conditional_equity_risk_premium * 100.0
    }
    pub fn lyashenko_mercurio_rfr_in_arrears_pennacchi_sundaresan_coco_at1_pedersen_brigo_cds_index_fep_broadie_jain_sepp_svj_volswap_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::lyashenko_mercurio_rfr_in_arrears_pennacchi_sundaresan_coco_at1_pedersen_brigo_cds_index_fep_broadie_jain_sepp_svj_volswap_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
}
