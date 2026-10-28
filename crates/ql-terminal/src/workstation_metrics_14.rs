impl DeskWorkstation {
    pub fn rudebusch_wu_macro_taylor_yield_curve_duarte_mortgage_convexity_hedging_vol_berndt_douglas_duffie_ferguson_cds_risk_premium_alos_leon_vives_short_time_mallavin_skew_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
        let rw = ql_curves::evaluate_rudebusch_wu_macro_taylor_yield_curve(
            &ql_curves::RudebuschWuMacroTaylorYieldSpec {
                perceived_inflation_target_level: rate.max(0.015),
                inflation_gap_deviation: 0.012 + credit_bump * 0.8,
                macroeconomic_output_gap: 0.008 - credit_bump * 0.5,
                policy_rate_smoothing_rho: 0.76,
                cyclical_risk_price_lambda: 0.34,
            },
        );
        let dua = ql_fixed_income::evaluate_duarte_mortgage_convexity_hedging_volatility(
            &ql_fixed_income::DuarteMortgageConvexityVolSpec {
                fundamental_rate_volatility_bps: 85.0 + credit_bump * 600.0,
                aggregate_mbs_negative_convexity: 1.65 + credit_bump * 5.0,
                active_dealer_hedging_share: 0.44,
                dealer_risk_absorption_friction: 0.52 + credit_bump * 2.0,
                refinancing_cusp_distance: 0.35,
            },
        );
        let bddf = ql_credit::evaluate_berndt_douglas_duffie_ferguson_cds_risk_premium(
            &ql_credit::BerndtDouglasDuffieFergusonCdsSpec {
                physical_edf_intensity_bps: 58.0 + credit_bump * 800.0,
                physical_loss_given_default: 0.56,
                diffusive_intensity_risk_multiplier: 1.65,
                jump_at_default_sdf_factor: 1.48 + credit_bump * 4.0,
                credit_cycle_volatility_factor: 0.24,
            },
        );
        let alv = ql_vol::evaluate_alos_leon_vives_short_time_malliavin_skew(
            &ql_vol::AlosLeonVivesShortTimeSkewSpec {
                spot_instantaneous_volatility: vol,
                malliavin_vol_of_vol_rho_nu: -0.58 - credit_bump * 3.0,
                hurst_regularity_exponent: 0.14,
                levy_jump_skew_contribution: -0.18,
                short_maturity_tau: 0.04,
            },
        );
        let dh = ql_xva::evaluate_duffie_huang_asymmetric_defaultable_swap(
            &ql_xva::DuffieHuangAsymmetricSwapSpec {
                default_free_swap_rate_bps: rate.max(0.01) * 10_000.0,
                party_a_credit_spread_bps: 45.0,
                party_b_credit_spread_bps: 165.0 + credit_bump * 1200.0,
                swap_rate_volatility: 0.22 + credit_bump,
                swap_duration_exposure_factor: 0.14,
            },
        );
        let bkmb = ql_commodities::evaluate_benth_kallsen_meyer_brandis_non_gaussian_ou_electricity(
            &ql_commodities::BenthKallsenMeyerBrandisPowerSpec {
                base_load_ou_level: 46.0 + credit_bump * 200.0,
                spike_subordinator_level: 14.0 + credit_bump * 80.0,
                spike_reversion_speed_lambda2: 18.0,
                spike_jump_intensity: 12.0,
                mean_spike_jump_size: 22.0,
            },
        );
        let mns = ql_fx::evaluate_maggiori_neiman_schreger_currency_capital_allocation(
            &ql_fx::MaggioriNeimanSchregerCurrencyAllocSpec {
                investor_home_currency_bias: 0.78 + credit_bump * 2.0,
                issuer_fx_hedging_cost_bps: 65.0 + credit_bump * 400.0,
                global_dollar_portfolio_share: 0.64,
                firm_international_size_factor: 1.45,
                local_currency_yield_spread_bps: 185.0 + credit_bump * 600.0,
            },
        );
        let dgr = ql_exotics::evaluate_di_graziano_rogers_markov_modulated_cliquet(
            &ql_exotics::DiGrazianoRogersMarkovCliquetSpec {
                calm_regime_volatility: 0.15,
                stressed_regime_volatility: vol + 0.15,
                calm_to_stressed_intensity_q12: 0.65 + credit_bump * 4.0,
                stressed_to_calm_intensity_q21: 1.85,
                periodic_cliquet_cap_strike: 0.07,
            },
        );
        let cz = ql_portfolio::evaluate_chopra_ziemba_mean_variance_estimation_sensitivity(
            &ql_portfolio::ChopraZiembaEstimationSensitivitySpec {
                mean_return_error_sigma: 0.024 + credit_bump * 0.3,
                variance_error_sigma: 0.018,
                covariance_error_sigma: 0.015,
                investor_risk_aversion_gamma: 5.0,
                oracle_portfolio_sharpe_ratio: 0.65,
            },
        );
        let bs_var = ql_portfolio::evaluate_basak_shapiro_var_risk_management_horizon(
            &ql_portfolio::BasakShapiroVarRiskManagementSpec {
                unconstrained_merton_weight: 0.62,
                var_constraint_tightness: 0.35 + credit_bump * 2.0,
                var_exception_probability_alpha: 0.025,
                risky_asset_volatility: vol,
                limited_expected_loss_weight: 0.42,
            },
        );
        let ckp = ql_dml::evaluate_christensen_kinnebrock_podolskij_pre_averaging_cov(
            &ql_dml::ChristensenKinnebrockPodolskijPreAvgSpec {
                raw_pre_averaged_covariation: 0.00034 + credit_bump * 0.005,
                microstructure_noise_variance: 0.000045,
                pre_averaging_bandwidth_theta: 0.65,
                refresh_time_sample_count: 1600.0,
                psd_modulation_floor: 0.000018,
            },
        );
        let gou = ql_models::evaluate_gourio_time_varying_disaster_business_cycle_sdf(
            &ql_models::GourioDisasterBusinessCycleSdfConfig {
                disaster_arrival_probability: 0.018 + credit_bump * 0.4,
                disaster_capital_destruction_fraction: 0.32,
                epstein_zin_risk_aversion: 6.5,
                intertemporal_elasticity_psi: 1.8,
                corporate_leverage_ratio: 0.42 + credit_bump * 2.0,
            },
        );
        rw.equilibrium_ten_year_yield_bps * 0.005
            + dua.equilibrium_amplified_rate_vol_bps * 0.01
            + bddf.equilibrium_par_cds_spread_bps * 0.01
            + alv.short_time_otm_put_implied_vol * 5.0
            + dh.defaultable_par_swap_rate_bps * 0.005
            + bkmb.electricity_swap_forward_price * 0.02
            + mns.currency_denomination_yield_wedge_bps * 0.01
            + dgr.markov_modulated_cliquet_price * 0.2
            + cz.net_certainty_equivalent_return_bps * 0.005
            + bs_var.optimal_regulated_risky_weight * 2.0
            + ckp.annualized_pre_averaged_vol_pct * 0.05
            + gou.countercyclical_equity_premium_bps * 0.001
    }
    pub fn rudebusch_wu_macro_taylor_yield_curve_duarte_mortgage_convexity_hedging_vol_berndt_douglas_duffie_ferguson_cds_risk_premium_alos_leon_vives_short_time_mallavin_skew_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::rudebusch_wu_macro_taylor_yield_curve_duarte_mortgage_convexity_hedging_vol_berndt_douglas_duffie_ferguson_cds_risk_premium_alos_leon_vives_short_time_mallavin_skew_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn eisenschmidt_tapking_interbank_liquidity_basis_king_mauer_callable_bond_refunding_efficiency_duffie_eckner_horel_saita_frailty_correlated_default_cont_kokholm_spot_variance_levy_varswap_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
        let et = ql_curves::evaluate_eisenschmidt_tapking_interbank_liquidity_basis(
            &ql_curves::EisenschmidtTapkingInterbankBasisSpec {
                borrower_default_probability: 0.008 + credit_bump * 0.5,
                lender_liquidity_shock_prob: 0.24 + credit_bump * 3.0,
                lender_refinancing_surcharge_bps: 145.0 + credit_bump * 1500.0,
                central_bank_collateral_haircut: 0.18 + credit_bump * 2.0,
                money_market_tenor_years: 0.25,
            },
        );
        let km = ql_fixed_income::evaluate_king_mauer_callable_bond_refunding_efficiency(
            &ql_fixed_income::KingMauerCallableRefundingSpec {
                straight_bond_market_value: 108.5 - credit_bump * 80.0,
                effective_call_price: 103.2,
                refunding_transaction_cost: 1.45 + credit_bump * 10.0,
                yield_volatility_sigma: 0.18 + credit_bump,
                credit_upgrade_refunding_incentive: 0.35,
            },
        );
        let dehs = ql_credit::evaluate_duffie_eckner_horel_saita_frailty_correlated_default(
            &ql_credit::DuffieEcknerHorelSaitaFrailtySpec {
                observable_covariate_hazard: 0.014 + credit_bump * 0.6,
                posterior_frailty_factor_mean: 0.35 + credit_bump * 4.0,
                posterior_frailty_variance: 0.22 + credit_bump * 2.0,
                frailty_loading_gamma: 0.68,
                portfolio_tail_loss_threshold: 0.10,
            },
        );
        let ck = ql_vol::evaluate_cont_kokholm_spot_variance_levy_varswap(
            &ql_vol::ContKokholmLevyVarSwapSpec {
                initial_forward_variance_swap: vol * vol,
                diffusive_vol_of_variance: 0.62 + credit_bump * 4.0,
                variance_jump_intensity: 1.25 + credit_bump * 8.0,
                mean_variance_jump_size: 0.28,
                co_jump_leverage_correlation: -0.74,
            },
        );
        let dqs = ql_xva::evaluate_dumitrescu_quenez_sulem_defaultable_game_bsde_xva(
            &ql_xva::DumitrescuQuenezSulemGameBsdeSpec {
                continuation_derivative_value: 102.4,
                holder_lower_exercise_obstacle: 98.5,
                issuer_upper_cancellation_obstacle: 106.2,
                bilateral_default_intensity_bps: 155.0 + credit_bump * 1500.0,
                imperfect_funding_spread_bps: 48.0 + credit_bump * 500.0,
            },
        );
        let ls = ql_commodities::evaluate_lucia_schwartz_seasonal_nordic_power_futures(
            &ql_commodities::LuciaSchwartzNordicPowerFuturesSpec {
                deterministic_seasonal_level: 42.0,
                short_term_deviation_x: 8.5 + credit_bump * 60.0,
                long_term_equilibrium_epsilon: 34.0 + credit_bump * 40.0,
                short_term_reversion_kappa: 3.2,
                market_price_of_short_risk_lambda: -0.35,
            },
        );
        let dis = ql_fx::evaluate_du_im_schreger_us_treasury_cip_convenience(
            &ql_fx::DuImSchregerTreasuryPremiumSpec {
                foreign_sovereign_yield_bps: 245.0 + credit_bump * 1200.0,
                us_treasury_yield_bps: rate.max(0.01) * 10_000.0,
                fx_swap_implied_rate_diff_bps: -175.0 - credit_bump * 600.0,
                sovereign_cds_differential_bps: 18.0 + credit_bump * 200.0,
                cip_intermediary_friction_bps: 24.0 + credit_bump * 300.0,
            },
        );
        let rs = ql_exotics::evaluate_roberts_shortland_time_dependent_hazard_barrier(
            &ql_exotics::RobertsShortlandHazardBarrierSpec {
                log_distance_to_barrier_b: 0.18,
                integrated_variance_vt: 0.045 + credit_bump * 0.4,
                operational_boundary_slope: -0.32,
                operational_boundary_curvature: 0.14,
                vanilla_european_option_value: 9.20,
            },
        );
        let crs = ql_portfolio::evaluate_chordia_roll_subrahmanyam_liquidity_commonality(
            &ql_portfolio::ChordiaRollSubrahmanyamCommonalitySpec {
                market_spread_change_bps: 6.5 + credit_bump * 80.0,
                industry_spread_change_bps: 4.8 + credit_bump * 50.0,
                market_liquidity_beta: 0.84,
                industry_liquidity_beta: 0.52,
                market_downturn_inventory_shock: 0.022 + credit_bump * 0.5,
            },
        );
        let hs = ql_portfolio::evaluate_handa_schwartz_limit_order_compensating_spread(
            &ql_portfolio::HandaSchwartzLimitOrderSpec {
                limit_order_distance_bps: 14.0,
                transitory_liquidity_vol_bps: 22.0 + credit_bump * 150.0,
                permanent_information_vol_bps: 12.0 + credit_bump * 200.0,
                non_execution_chase_cost_bps: 9.5 + credit_bump * 80.0,
                monitoring_horizon: 1.0,
            },
        );
        let pz = ql_dml::evaluate_podolskij_ziggel_truncated_power_jump_test(
            &ql_dml::PodolskijZiggelTruncatedJumpSpec {
                raw_power_variation_v2: 0.00038 + credit_bump * 0.004,
                truncated_continuous_variation_t2: 0.00024,
                truncated_quarticity_t4: 0.000085,
                wild_bootstrap_eta_variance: 0.36,
                sampling_frequency_n: 390.0,
            },
        );
        let gjs = ql_models::evaluate_gomes_jermann_schmid_sticky_nominal_debt_leverage_sdf(
            &ql_models::GomesJermannSchmidStickyLeverageSdfConfig {
                nominal_debt_to_output_ratio: 0.46 + credit_bump * 2.0,
                unanticipated_deflation_shock: 0.018 + credit_bump * 0.3,
                debt_maturity_stickiness: 0.82,
                default_overhang_sensitivity: 0.38,
                sdf_real_kernel_volatility: 0.44 + credit_bump * 2.0,
            },
        );
        et.total_unsecured_ibor_ois_basis_bps * 0.01
            + km.callable_bond_equilibrium_price * 0.02
            + dehs.frailty_senior_tail_loss_bps * 0.01
            + ck.fair_vix_futures_rate * 5.0
            + dqs.equilibrium_game_option_value * 0.02
            + ls.power_futures_price * 0.02
            + dis.net_sovereign_specialness_bps * 0.02
            + rs.time_dependent_knockout_price * 0.1
            + crs.total_forecasted_spread_shift_bps * 0.05
            + hs.net_limit_order_expected_return_bps * 0.05
            + pz.standardized_pz_jump_statistic * 0.1
            + gjs.sticky_leverage_equity_premium_bps * 0.002
    }
    pub fn eisenschmidt_tapking_interbank_liquidity_basis_king_mauer_callable_bond_refunding_efficiency_duffie_eckner_horel_saita_frailty_correlated_default_cont_kokholm_spot_variance_levy_varswap_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::eisenschmidt_tapking_interbank_liquidity_basis_king_mauer_callable_bond_refunding_efficiency_duffie_eckner_horel_saita_frailty_correlated_default_cont_kokholm_spot_variance_levy_varswap_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn chernov_mueller_hidden_survey_inflation_yield_boudoukh_whitelaw_richardson_stanton_mbs_pricing_blanco_brennan_marsh_cds_price_discovery_deuschel_friz_jacquier_violante_tail_smile_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
        let cm = ql_curves::evaluate_chernov_mueller_hidden_survey_inflation_yield(
            &ql_curves::ChernovMuellerSurveyInflationYieldSpec {
                real_short_rate_factor: (rate - 0.015).max(0.005),
                yield_spanned_inflation_factor: 0.024 + credit_bump * 0.6,
                hidden_survey_inflation_factor: 0.008 + credit_bump * 0.4,
                survey_factor_risk_price_lambda: 0.42 + credit_bump * 2.0,
                survey_inflation_persistence_rho: 0.88,
            },
        );
        let bwrs = ql_fixed_income::evaluate_boudoukh_whitelaw_richardson_stanton_mbs_pricing(
            &ql_fixed_income::BoudoukhWhitelawRichardsonStantonMbsSpec {
                coupon_minus_long_rate_spread: 0.012 - credit_bump,
                yield_curve_slope_factor: 0.014,
                historical_burnout_state: 0.35,
                interest_rate_level_vol: 0.011 + credit_bump * 0.3,
                option_free_mortgage_pv: 104.8 - credit_bump * 60.0,
            },
        );
        let bbm = ql_credit::evaluate_blanco_brennan_marsh_cds_price_discovery(
            &ql_credit::BlancoBrennanMarshCdsDiscoverySpec {
                cds_par_spread_bps: 135.0 + credit_bump * 1200.0,
                corporate_bond_swap_spread_bps: 118.0 + credit_bump * 900.0,
                bond_error_correction_lambda: 0.24,
                cds_error_correction_lambda: 0.05,
                bond_short_sale_repo_cost_bps: 12.0 + credit_bump * 150.0,
            },
        );
        let dfjv = ql_vol::evaluate_deuschel_friz_jacquier_violante_tail_smile(
            &ql_vol::DeuschelFrizJacquierViolanteTailSmileSpec {
                extreme_log_moneyness_k: 0.35,
                leading_rate_function_ik: (0.42 - credit_bump * 4.0).max(0.15),
                van_vleck_prefactor_ak: 1.18,
                laplace_curvature_correction_c2: 0.08,
                option_maturity_years: 0.50,
            },
        );
        let ac = ql_xva::evaluate_armenti_crepey_ccp_default_fund_mva_kva(
            &ql_xva::ArmentiCrepeyCcpDefaultFundSpec {
                member_initial_margin: 42.0 + credit_bump * 300.0,
                tail_expected_shortfall_beyond_im: 18.5 + credit_bump * 200.0,
                initial_margin_funding_spread_bps: 68.0 + credit_bump * 500.0,
                default_fund_capital_hurdle_rate: 0.105,
                mutualized_default_fund_share: 0.14,
            },
        );
        let acnt = ql_commodities::evaluate_aid_campi_nguyen_touzi_structural_electricity(
            &ql_commodities::AidCampiNguyenTouziElectricitySpec {
                residual_electricity_demand_gw: 62.0 + credit_bump * 150.0,
                available_generation_capacity_gw: 74.0,
                marginal_fuel_generation_cost: 48.0 + credit_bump * 200.0,
                peaker_fuel_cost_surcharge: 55.0,
                capacity_scarcity_curvature: 1.35,
            },
        );
        let bvw = ql_fx::evaluate_bacchetta_van_wincoop_infrequent_fx_portfolio(
            &ql_fx::BacchettaVanWincoopInfrequentFxSpec {
                interest_rate_differential_bps: 180.0 + credit_bump * 800.0,
                active_rebalancing_investor_share: 0.22,
                rate_differential_persistence_rho: 0.84,
                fx_risk_aversion_variance_product: 0.36 + credit_bump * 2.0,
                passive_portfolio_drift_factor: 0.48,
            },
        );
        let cs = ql_exotics::evaluate_cariboni_schoutens_levy_napoleon_cliquet(
            &ql_exotics::CariboniSchoutensLevyNapoleonSpec {
                guaranteed_napoleon_base_coupon: 0.085,
                diffusive_volatility_sigma: vol,
                downward_jump_intensity: 1.40 + credit_bump * 10.0,
                mean_downward_jump_severity: 0.045,
                subperiod_observation_frequency: 12.0,
            },
        );
        let mp = ql_portfolio::evaluate_mackinlay_pastor_missing_factor_portfolio(
            &ql_portfolio::MacKinlayPastorMissingFactorSpec {
                benchmark_factor_excess_return: 0.068,
                asset_mispricing_alpha: 0.022 + credit_bump * 0.4,
                missing_factor_squared_sharpe: 0.14,
                residual_idiosyncratic_variance: 0.036,
                sample_history_years: 15.0,
            },
        );
        let chi = ql_portfolio::evaluate_cuoco_he_issaenko_dynamic_var_limit(
            &ql_portfolio::CuocoHeIssaenkoDynamicVarSpec {
                unconstrained_merton_weight: 0.68,
                dynamic_var_wealth_limit: 0.085,
                risky_asset_volatility: vol,
                var_evaluation_horizon: 0.04,
                wealth_cushion_ratio: 0.28,
            },
        );
        let btl = ql_dml::evaluate_bollerslev_todorov_li_systemic_jump_tail_beta(
            &ql_dml::BollerslevTodorovLiJumpTailSpec {
                market_left_tail_decay_alpha: 4.2,
                co_jump_exceedance_intensity: 3.6 + credit_bump * 40.0,
                idiosyncratic_jump_intensity: 2.1,
                jump_truncation_threshold_kn: 0.015,
                tail_scale_ratio_kappa: 1.24,
            },
        );
        let fl = ql_models::evaluate_favilukis_lin_sticky_wage_operating_leverage_sdf(
            &ql_models::FavilukisLinStickyWageSdfConfig {
                wage_stickiness_fraction: 0.72 + credit_bump * 2.0,
                labor_cost_to_output_share: 0.64,
                capital_labor_complementarity: 1.45,
                aggregate_tfp_volatility: 0.032 + credit_bump * 0.4,
                sdf_market_price_of_risk: 0.48,
            },
        );
        cm.nominal_ten_year_yield_bps * 0.005
            + bwrs.equilibrium_mbs_passthrough_price * 0.02
            + bbm.fundamental_credit_parity_spread_bps * 0.01
            + dfjv.refined_wing_implied_volatility * 5.0
            + ac.total_ccp_clearing_xva * 0.1
            + acnt.structural_electricity_spot_price * 0.02
            + bvw.expected_currency_excess_return_bps * 0.005
            + cs.napoleon_cliquet_price_per_100 * 0.2
            + mp.optimal_active_portfolio_weight * 2.0
            + chi.optimal_dynamically_constrained_weight * 2.0
            + btl.systemic_jump_tail_premium_bps * 0.005
            + fl.sticky_wage_equity_premium_bps * 0.002
    }
    pub fn chernov_mueller_hidden_survey_inflation_yield_boudoukh_whitelaw_richardson_stanton_mbs_pricing_blanco_brennan_marsh_cds_price_discovery_deuschel_friz_jacquier_violante_tail_smile_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::chernov_mueller_hidden_survey_inflation_yield_boudoukh_whitelaw_richardson_stanton_mbs_pricing_blanco_brennan_marsh_cds_price_discovery_deuschel_friz_jacquier_violante_tail_smile_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn taylor_williams_black_swan_libor_ois_basis_constantinides_warrant_convertible_dilution_brigo_pallavicini_torresetti_gpl_cdo_javaheri_wilmott_haug_garch_volswap_convexity_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
        let tw = ql_curves::evaluate_taylor_williams_black_swan_libor_ois_basis(
            &ql_curves::TaylorWilliamsLiborOisBasisSpec {
                bank_panel_cds_spread_bps: 142.0 + credit_bump * 1500.0,
                libor_minus_repo_spread_bps: 88.0 + credit_bump * 900.0,
                taf_auction_liquidity_ratio: 0.35,
                ois_expectations_dispersion_bps: 18.0 + credit_bump * 200.0,
                term_maturity_years: 0.25,
            },
        );
        let con = ql_fixed_income::evaluate_constantinides_warrant_convertible_dilution(
            &ql_fixed_income::ConstantinidesConvertibleDilutionSpec {
                pre_conversion_firm_value_per_share: 112.0 - credit_bump * 120.0,
                conversion_strike_per_share: 95.0,
                equity_dilution_fraction_q: 0.24,
                common_dividend_yield: 0.035 + credit_bump * 0.2,
                competitive_holder_dispersion: 0.80,
            },
        );
        let bpt = ql_credit::evaluate_brigo_pallavicini_torresetti_gpl_cdo(
            &ql_credit::BrigoPallaviciniTorresettiGplCdoSpec {
                idiosyncratic_poisson_intensity: 0.012 + credit_bump * 0.4,
                sector_cluster_poisson_intensity: 0.0045 + credit_bump * 0.2,
                systemic_armageddon_intensity: 0.0012 + credit_bump * 0.08,
                portfolio_loss_given_default: 0.60,
                senior_tranche_attachment: 0.15,
            },
        );
        let jwh = ql_vol::evaluate_javaheri_wilmott_haug_garch_volswap_convexity(
            &ql_vol::JavaheriWilmottHaugGarchVolSwapSpec {
                spot_instantaneous_variance: vol * vol,
                long_run_equilibrium_variance: 0.048 + credit_bump * 0.3,
                variance_reversion_speed_kappa: 2.4,
                garch_proportional_vol_of_var_xi: 0.85 + credit_bump * 4.0,
                swap_maturity_years: 1.0,
            },
        );
        let aa = ql_xva::evaluate_albanese_andersen_fva_shareholder_wealth_transfer(
            &ql_xva::AlbaneseAndersenFvaWealthTransferSpec {
                expected_funding_borrowing_exposure: 65.0 + credit_bump * 400.0,
                expected_funding_lending_exposure: 40.0,
                bank_unsecured_credit_spread_bps: 115.0 + credit_bump * 1000.0,
                treasury_liquidity_buffer_spread_bps: 28.0 + credit_bump * 200.0,
                effective_portfolio_duration: 4.2,
            },
        );
        let drnv = ql_commodities::evaluate_de_roon_nijman_veld_cross_hedging_futures_premium(
            &ql_commodities::DeRoonNijmanVeldCrossHedgingSpec {
                own_commodity_hedging_pressure: 0.28 + credit_bump * 3.0,
                cross_commodity_hedging_pressure: 0.22 + credit_bump * 2.0,
                systematic_market_beta: 0.18,
                own_variance_risk_aversion_product: 0.16,
                cross_covariance_risk_aversion_product: 0.095,
            },
        );
        let abdv = ql_fx::evaluate_andersen_bollerslev_diebold_vega_macro_fx_jump(
            &ql_fx::AndersenBollerslevDieboldVegaFxSpec {
                standardized_macro_news_surprise: 1.65 + credit_bump * 12.0,
                conditional_mean_jump_beta_bps: 38.0,
                bad_times_uncertainty_regime: 0.45 + credit_bump * 5.0,
                pre_announcement_fx_vol_bps: 24.0 + credit_bump * 150.0,
                post_announcement_vol_decay: 0.68,
            },
        );
        let rit = ql_exotics::evaluate_ritchken_stretched_trinomial_barrier(
            &ql_exotics::RitchkenStretchedTrinomialBarrierSpec {
                log_distance_to_barrier: 0.16,
                underlying_volatility_sigma: vol,
                option_maturity_years: 0.50,
                trinomial_step_count: 80.0,
                vanilla_european_value: 8.60,
            },
        );
        let nmv = ql_portfolio::evaluate_novy_marx_velikov_anomaly_turnover_shrinkage(
            &ql_portfolio::NovyMarxVelikovAnomalyTurnoverSpec {
                gross_anomaly_alpha_bps: 68.0 + rate * 100.0,
                monthly_one_way_turnover: 0.34,
                effective_trading_spread_bps: 95.0 + credit_bump * 600.0,
                banding_mitigation_width: 0.25,
                signal_persistence_rho: 0.78,
            },
        );
        let bgpw = ql_portfolio::evaluate_bouchaud_gefen_potters_wyart_propagator_impact(
            &ql_portfolio::BouchaudGefenPottersWyartPropagatorSpec {
                order_sign_correlation_gamma: 0.46,
                bare_single_trade_impact_bps: 4.2 + credit_bump * 40.0,
                metaorder_trade_count: 120.0,
                market_maker_relaxation_kappa: 0.18,
                market_maker_spread_bps: 3.5 + credit_bump * 30.0,
            },
        );
        let abh = ql_dml::evaluate_andersen_bollerslev_huang_continuous_jump_har(
            &ql_dml::AndersenBollerslevHuangHarCjSpec {
                daily_continuous_variation_ct: 0.032 + credit_bump * 0.4,
                weekly_continuous_variation_cw: 0.036,
                monthly_continuous_variation_cm: 0.041,
                daily_realized_jump_variation_jt: 0.0085 + credit_bump * 0.2,
                jump_hazard_persistence_theta: 0.28,
            },
        );
        let jer = ql_models::evaluate_jermann_habit_capital_adjustment_cost_sdf(
            &ql_models::JermannHabitCapitalAdjustmentSdfConfig {
                habit_persistence_parameter_b: 0.82 + credit_bump,
                capital_adjustment_curvature: 4.35 + credit_bump * 20.0,
                productivity_shock_volatility: 0.018 + credit_bump * 0.2,
                utility_curvature_tau: 5.0,
                financial_leverage_multiplier: 1.65,
            },
        );
        tw.equilibrium_libor_ois_spread_bps * 0.01
            + con.equilibrium_conversion_option_value * 0.05
            + bpt.senior_tranche_par_spread_bps * 0.05
            + jwh.fair_volatility_swap_strike * 5.0
            + aa.symmetrical_accounting_fva * 0.2
            + drnv.total_futures_risk_premium_bps * 0.005
            + abdv.total_announcement_window_vol_bps * 0.02
            + rit.stretched_trinomial_barrier_price * 0.1
            + nmv.banded_net_anomaly_alpha_bps * 0.02
            + bgpw.cumulative_metaorder_impact_bps * 0.02
            + abh.forecasted_annualized_vol_pct * 0.05
            + jer.production_habit_equity_premium_bps * 0.002
    }
    pub fn taylor_williams_black_swan_libor_ois_basis_constantinides_warrant_convertible_dilution_brigo_pallavicini_torresetti_gpl_cdo_javaheri_wilmott_haug_garch_volswap_convexity_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::taylor_williams_black_swan_libor_ois_basis_constantinides_warrant_convertible_dilution_brigo_pallavicini_torresetti_gpl_cdo_javaheri_wilmott_haug_garch_volswap_convexity_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn mcandrews_sarkar_wang_taf_interbank_basis_dunn_spatt_due_on_sale_prepayment_penalty_ericsson_reneby_barrier_corporate_security_friz_gerhold_gulisashvili_sturm_refined_wing_smile_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
        let msw = ql_curves::evaluate_mcandrews_sarkar_wang_taf_interbank_basis(
            &ql_curves::McAndrewsSarkarWangTafBasisSpec {
                interbank_cds_spread_bps: 95.0 + credit_bump * 1200.0,
                funding_hoarding_intensity: 0.65 + credit_bump * 8.0,
                taf_allotment_fraction: 0.42,
                auction_participation_elasticity: 0.78,
                ois_rate_volatility_bps: 38.0 + credit_bump * 300.0,
            },
        );
        let ds = ql_fixed_income::evaluate_dunn_spatt_due_on_sale_prepayment_penalty(
            &ql_fixed_income::DunnSpattMortgageContractingSpec {
                frictionless_par_coupon: 0.068 + credit_bump * 0.5,
                prepayment_penalty_fraction: 0.025,
                borrower_mobility_hazard: 0.11,
                due_on_sale_strictness: 0.85,
                rate_volatility: 0.014 + credit_bump * 0.2,
            },
        );
        let er = ql_credit::evaluate_ericsson_reneby_barrier_corporate_security(
            &ql_credit::EricssonRenebyCorporateSecuritySpec {
                firm_asset_value: 100.0 - credit_bump * 150.0,
                default_barrier_value: 58.0,
                asset_volatility: vol,
                risk_free_rate: rate,
                debt_maturity_years: 5.0,
            },
        );
        let fggs = ql_vol::evaluate_friz_gerhold_gulisashvili_sturm_refined_wing_smile(
            &ql_vol::FrizGerholdGulisashviliSturmWingSpec {
                wing_log_moneyness: 0.45,
                critical_moment_exponent: 4.8 - credit_bump * 10.0,
                vol_of_vol: 0.52 + credit_bump * 3.0,
                spot_vol_correlation: -0.68,
                maturity_years: 1.0,
            },
        );
        let bci = ql_xva::evaluate_bielecki_cialenco_iyigunler_collateralized_cds_wwr(
            &ql_xva::BieleckiCialencoIyigunlerCdsWwrSpec {
                reference_default_intensity: 0.022 + credit_bump * 0.5,
                counterparty_default_intensity: 0.015 + credit_bump * 0.4,
                contagion_intensity_multiplier: 3.4 + credit_bump * 20.0,
                collateralization_fraction: 0.75,
                cure_period_years: 0.04,
            },
        );
        let pil = ql_commodities::evaluate_pilipovic_two_factor_energy_forward(
            &ql_commodities::PilipovicTwoFactorEnergySpec {
                spot_price: 68.0 + credit_bump * 200.0,
                equilibrium_long_term_price: 62.0,
                spot_mean_reversion_speed: 2.6,
                risk_neutral_equilibrium_drift: 0.025,
                spot_volatility: 0.44 + credit_bump * 2.0,
            },
        );
        let lv = ql_fx::evaluate_lustig_verdelhan_consumption_currency_carry(
            &ql_fx::LustigVerdelhanConsumptionCarrySpec {
                nondurable_consumption_beta: 1.15 + credit_bump * 8.0,
                durable_consumption_beta: 1.65 + credit_bump * 10.0,
                market_return_beta: 0.42,
                consumption_growth_volatility: 0.015 + credit_bump * 0.2,
                effective_risk_aversion: 52.0,
            },
        );
        let bt = ql_exotics::evaluate_boyle_tian_equity_indexed_annuity_cliquet(
            &ql_exotics::BoyleTianEquityIndexedAnnuitySpec {
                risk_free_rate: rate,
                guaranteed_floor_rate: 0.015,
                index_volatility: vol,
                annual_cap_rate: 0.11,
                reset_periods_years: 7.0,
            },
        );
        let fs = ql_portfolio::evaluate_frost_savarino_empirical_bayes_portfolio(
            &ql_portfolio::FrostSavarinoEmpiricalBayesSpec {
                sample_asset_mean: 0.095 + credit_bump,
                grand_mean_prior: 0.062,
                sample_pairwise_correlation: 0.58 + credit_bump * 4.0,
                average_correlation_prior: 0.36,
                sample_months: 60.0,
            },
        );
        let hms = ql_portfolio::evaluate_hollifield_miller_sandas_limit_order_tradeoff(
            &ql_portfolio::HollifieldMillerSandasLobSpec {
                quote_distance_ticks: 2.0,
                execution_probability: 0.48,
                conditional_pick_off_loss_ticks: 0.85 + credit_bump * 10.0,
                market_order_half_spread_ticks: 1.50 + credit_bump * 12.0,
                trader_private_valuation_ticks: 2.40,
            },
        );
        let mg = ql_dml::evaluate_mancini_gobbi_threshold_cojump_covariation(
            &ql_dml::ManciniGobbiThresholdCovSpec {
                raw_realized_covariation: 0.00032 + credit_bump * 0.004,
                truncated_continuous_covariation: 0.00021,
                truncated_variance_asset_1: 0.00028,
                truncated_variance_asset_2: 0.00025,
                threshold_power_exponent: 0.47,
            },
        );
        let tal = ql_models::evaluate_tallarini_risk_sensitive_rbc_sdf(
            &ql_models::TallariniRiskSensitiveRbcSdfConfig {
                risk_aversion_coefficient: 45.0 + credit_bump * 300.0,
                subjective_discount_factor: 0.992,
                productivity_volatility: 0.014 + credit_bump * 0.15,
                capital_share: 0.34,
                productivity_persistence: 0.95,
            },
        );
        msw.equilibrium_libor_ois_basis_bps * 0.01
            + ds.optimal_refinancing_threshold_bps * 0.02
            + er.credit_yield_spread_bps * 0.01
            + fggs.refined_wing_implied_vol * 2.0
            + bci.wwr_collateralized_cva_bps * 0.05
            + pil.pilipovic_forward_price * 0.02
            + lv.predicted_carry_excess_return_pct * 0.2
            + bt.fair_participation_rate * 1.5
            + fs.empirical_bayes_portfolio_weight * 0.8
            + hms.indifference_valuation_threshold_ticks * 0.3
            + mg.continuous_brownian_correlation * 2.0
            + tal.hansen_jagannathan_sharpe_ratio * 1.2
    }
    pub fn mcandrews_sarkar_wang_taf_interbank_basis_dunn_spatt_due_on_sale_prepayment_penalty_ericsson_reneby_barrier_corporate_security_friz_gerhold_gulisashvili_sturm_refined_wing_smile_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::mcandrews_sarkar_wang_taf_interbank_basis_dunn_spatt_due_on_sale_prepayment_penalty_ericsson_reneby_barrier_corporate_security_friz_gerhold_gulisashvili_sturm_refined_wing_smile_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
}
