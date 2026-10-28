impl DeskWorkstation {
    pub fn nakamura_steinsson_fomc_info_dick_nielsen_feldhutter_lando_illiquidity_berndt_duffie_credit_premia_christoffersen_heston_jacobs_variance_kernel_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let ns_info = ql_curves::evaluate_nakamura_steinsson_fomc_information_effect(
            &ql_curves::NakamuraSteinssonFomcInformationEffectSpec {
                policy_news_composite_shock_ds: 0.0018 + credit_bump * 0.2,
                fed_information_share_omega: 0.62,
                natural_rate_information_loading_psi: 0.85,
                information_decay_kappa_info: 0.22,
                monetary_gap_decay_kappa_mp: 0.55,
                information_inflation_loading_gamma_inf: 0.45 + inflation,
                monetary_disinflation_loading_gamma_mp: 0.30,
                maturity_years_tau: 3.0,
            },
        );
        let dfl_illiq = ql_fixed_income::evaluate_dick_nielsen_feldhutter_lando_bond_illiquidity(
            &ql_fixed_income::DickNielsenFeldhutterLandoBondIlliquiditySpec {
                amihud_price_impact_bp_per_mn: 6.2 + credit_bump * 50.0,
                imputed_roundtrip_cost_bps: 31.0 + credit_bump * 200.0,
                amihud_volatility_bp_per_mn: 4.8 + credit_bump * 30.0,
                irc_volatility_bps: 18.5,
                turnover_rate_zeta: 0.18,
                credit_rating_speculative_multiplier_m: 1.45 + credit_bump * 5.0,
                crisis_regime_slope_beta_dfl: 42.0,
            },
        );
        let bd_drp = ql_credit::evaluate_berndt_duffie_credit_risk_premium_ratio(
            &ql_credit::BerndtDuffieCreditRiskPremiumSpec {
                moodys_kmv_physical_edf_intensity: 0.0085 + credit_bump * 0.5,
                physical_loss_given_default_lgd: 0.58,
                risk_neutral_lgd_markup_xi: 1.12,
                macro_cycle_distress_z: 0.40 + credit_bump * 10.0,
                default_event_jump_risk_aversion_gamma: 7.5,
                cds_maturity_years_t: 5.0,
            },
        );
        let chj_kern = ql_vol::evaluate_christoffersen_heston_jacobs_variance_dependent_kernel(
            &ql_vol::ChristoffersenHestonJacobsVarianceKernelSpec {
                equity_risk_aversion_gamma: 2.2,
                variance_preference_xi: 14.0 + credit_bump * 50.0,
                spot_variance_v0: vol * vol * 0.8,
                variance_of_variance_sigma_v: 0.38,
                return_variance_correlation_rho: -0.72,
                physical_mean_reversion_kappa_p: 3.50,
                standardized_log_return_z: 2.40,
            },
        );
        let bfp_xva = ql_xva::evaluate_brigo_francischello_pallavicini_closeout_xva(
            &ql_xva::BrigoFrancischelloPallaviciniCloseoutXvaSpec {
                risk_free_mark_to_market_v0: 100.0,
                counterparty_hazard_rate_lambda_c: 0.032 + credit_bump,
                institution_hazard_rate_lambda_b: 0.018 + credit_bump * 0.5,
                counterparty_lgd_c: 0.60,
                institution_lgd_b: 0.60,
                uncollateralized_funding_spread_sf: 0.012 + credit_bump,
                maturity_years_t: 5.0,
            },
        );
        let bp_bm = ql_commodities::evaluate_boons_prado_commodity_basis_momentum(
            &ql_commodities::BoonsPradoCommodityBasisMomentumSpec {
                first_nearby_12m_return_r1: 0.145 + inflation,
                second_nearby_12m_return_r2: 0.082,
                current_front_log_basis_b1: -0.025 - credit_bump,
                current_second_log_basis_b2: 0.012,
                speculator_spreading_imbalance_q_sp: 0.65 + credit_bump * 5.0,
                clearing_intermediary_risk_aversion_gamma: 1.80,
            },
        );
        let ccgr_fx = ql_fx::evaluate_colacito_croce_gavazzoni_ready_recursive_fx_factors(
            &ql_fx::ColacitoCroceGavazzoniReadyRecursiveFxSpec {
                relative_risk_aversion_gamma: 6.5 + credit_bump * 20.0,
                intertemporal_elasticity_psi: 1.5,
                home_lrr_exposure_beta_h: 1.25,
                foreign_lrr_exposure_beta_f: 0.72,
                global_lrr_volatility_sigma_x: 0.0042 + credit_bump * 0.05,
                short_run_output_volatility_sigma_c: 0.015,
                lrr_persistence_rho_x: 0.94,
            },
        );
        let fm_asian = ql_exotics::evaluate_fusai_meucci_erlang_canadized_asian_option(
            &ql_exotics::FusaiMeucciErlangCanadizedAsianSpec {
                spot_price_s0: spot,
                strike_price_k: spot * 0.98,
                risk_free_rate_r: r + 0.015,
                volatility_sigma: vol,
                maturity_years_t: 1.0,
                monitoring_dates_n: 12.0,
                erlang_stages_m: 8.0,
            },
        );
        let fnw_char =
            ql_portfolio::evaluate_freyberger_neuhierl_weber_nonparametric_characteristics(
                &ql_portfolio::FreybergerNeuhierlWeberNonparametricSpec {
                    characteristic_quantile_c: 0.88,
                    linear_characteristic_slope_b1: 0.085 + credit_bump,
                    extreme_tail_spline_curvature_b2: 0.195 + credit_bump * 2.0,
                    knot_threshold_tau_k: 0.70,
                    group_lasso_penalty_lambda_g: 0.012,
                    adaptive_weight_exponent_nu: 1.50,
                },
            );
        let kj_tail = ql_portfolio::evaluate_kelly_jiang_cross_sectional_tail_risk_factor(
            &ql_portfolio::KellyJiangTailRiskFactorSpec {
                mean_log_exceedance_ratio_hill: 0.42 + credit_bump * 5.0,
                tail_threshold_magnitude_u: 0.048,
                exceedance_count_k: 180.0,
                asset_tail_beta_loading_beta_tail: 1.35,
                tail_factor_market_price_of_risk_gamma_kj: 0.14 + credit_bump,
                tail_persistence_rho_lambda: 0.88,
            },
        );
        let jlmpv_rv = ql_dml::evaluate_jacod_li_mykland_podolskij_vetter_preaveraging_rv(
            &ql_dml::JacodLiMyklandPodolskijVetterPreaveragingSpec {
                observation_count_n: 23_400.0,
                preaveraging_window_theta: 0.80,
                sum_squared_preaveraged_returns_sbar: 0.00245 + credit_bump * 0.01,
                microstructure_noise_variance_omega2: 0.0000015 + credit_bump * 0.00002,
                integrated_quarticity_iq: 0.00000012,
            },
        );
        let aem_sdf = ql_models::evaluate_adrian_etula_muir_broker_dealer_leverage_sdf(
            &ql_models::AdrianEtulaMuirBrokerDealerLeverageSpec {
                broker_dealer_leverage_ratio_l0: 22.0 + credit_bump * 50.0,
                seasonally_adjusted_leverage_growth_dl: 0.045 - credit_bump,
                leverage_factor_price_of_risk_lambda_lev: 0.068 + credit_bump,
                leverage_shock_variance_sigma_l2: 0.012,
                asset_leverage_beta_loading_beta_i: 1.25,
                shadow_var_constraint_tightness_phi: 0.18,
            },
        );

        ns_info.nominal_forward_rate_response_bps * 0.05
            + dfl_illiq.liquidity_yield_spread_component_bps * 0.01
            + bd_drp.credit_risk_premium_wedge_bps * 0.01
            + chj_kern.state_price_density_kernel_ratio * 0.5
            + bfp_xva.closeout_convention_xva_wedge * 0.2
            + bp_bm.expected_front_month_excess_return * 10.0
            + ccgr_fx.equilibrium_fx_carry_risk_premium * 10.0
            + fm_asian.erlang_canadized_asian_call_price * 0.2
            + fnw_char.nonparametric_characteristic_expected_return * 15.0
            + kj_tail.required_tail_risk_premium * 10.0
            + jlmpv_rv.preaveraging_standard_error * 1_000.0
            + aem_sdf.cross_sectional_expected_excess_return * 10.0
    }
    pub fn nakamura_steinsson_fomc_info_dick_nielsen_feldhutter_lando_illiquidity_berndt_duffie_credit_premia_christoffersen_heston_jacobs_variance_kernel_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::nakamura_steinsson_fomc_info_dick_nielsen_feldhutter_lando_illiquidity_berndt_duffie_credit_premia_christoffersen_heston_jacobs_variance_kernel_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn wright_inflation_uncertainty_damico_fan_kitsul_tips_liquidity_culp_nozawa_veronesi_pseudo_firm_bollerslev_todorov_xu_tail_predictability_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let w_tp = ql_curves::evaluate_wright_inflation_uncertainty_term_premium(
            &ql_curves::WrightInflationUncertaintyTermPremiumSpec {
                survey_inflation_forecast_dispersion_sigma_pi: 0.0045
                    + inflation * 0.1
                    + credit_bump * 0.2,
                survey_growth_forecast_dispersion_sigma_g: 0.0060 + credit_bump * 0.2,
                inflation_targeting_credibility_theta_it: 0.65,
                inflation_growth_uncertainty_correlation_rho: 0.35,
                inflation_uncertainty_slope_beta_pi: 0.85,
                real_growth_uncertainty_slope_beta_g: 0.32,
                maturity_decay_kappa_pi: 0.18,
                maturity_years_tau: 10.0,
            },
        );
        let dfk_tips = ql_fixed_income::evaluate_damico_fan_kitsul_tips_liquidity_inflation_wedge(
            &ql_fixed_income::DamicoFanKitsulTipsLiquidityPremiumSpec {
                nominal_treasury_yield_y_nom: r + 0.0125,
                tips_real_yield_y_tips: r - inflation + 0.0110,
                tips_repo_bid_ask_wedge_s_repo: 0.0022 + credit_bump * 0.5,
                flight_to_safety_stress_v_fts: vol + credit_bump * 2.0,
                inflation_volatility_sigma_pi: 0.0065,
                inflation_risk_premium_loading_beta: 0.55,
                liquidity_decay_kappa_l: 0.25,
                maturity_years_tau: 10.0,
            },
        );
        let cnv_cred = ql_credit::evaluate_culp_nozawa_veronesi_pseudo_firm_credit_spread(
            &ql_credit::CulpNozawaVeronesiPseudoFirmCreditSpec {
                asset_spot_value_a0: spot,
                pseudo_debt_face_value_k: spot * 0.65,
                risk_free_rate_r: r + 0.01,
                left_tail_put_implied_vol_sigma: vol + 0.10 + credit_bump * 2.0,
                maturity_years_t: 2.0,
                observed_corporate_spread_bps: 165.0 + credit_bump * 5_000.0,
            },
        );
        let btx_tail = ql_vol::evaluate_bollerslev_todorov_xu_tail_variance_predictability(
            &ql_vol::BollerslevTodorovXuTailPredictabilitySpec {
                risk_neutral_continuous_variance_cv_q: vol * vol * 0.55,
                physical_continuous_variance_cv_p: vol * vol * 0.44,
                risk_neutral_left_jump_variation_jv_q: 0.0145 + credit_bump * 0.5,
                physical_left_jump_variation_jv_p: 0.0035,
                diffusive_vrp_predictive_slope_beta_d: 1.80,
                left_tail_vrp_predictive_slope_beta_t: 6.40,
                forecast_horizon_years_h: 0.50,
            },
        );
        let pl_csa = ql_xva::evaluate_piterbarg_lou_multicurrency_csa_ctd_collateral(
            &ql_xva::PiterbargLouMulticurrencyCsaCtdSpec {
                collateralized_exposure_e0: 120.0 + credit_bump * 500.0,
                domestic_collateral_spread_s1: 0.0015 + credit_bump * 0.2,
                foreign_swapped_collateral_spread_s2: 0.0028 + credit_bump * 0.4,
                collateral_spread_diff_vol_sigma: 0.0020,
                switch_horizon_years_t: 3.0,
                operational_switching_friction_c: 0.0004,
            },
        );
        let bp_fin = ql_commodities::evaluate_basak_pavlova_commodity_index_financialization(
            &ql_commodities::BasakPavlovaCommodityFinancializationSpec {
                fundamental_futures_price_f0: 75.0 + inflation * 100.0,
                institutional_wealth_share_lambda: 0.38 + credit_bump * 2.0,
                benchmark_importance_theta: 1.65,
                index_commodity_weight_alpha: 0.30,
                fundamental_supply_volatility_sigma_f: 0.24,
                equity_market_volatility_sigma_eq: vol,
            },
        );
        let mtsv_fx = ql_fx::evaluate_mueller_tahbaz_salehi_vedolin_fomc_fx_uncertainty(
            &ql_fx::MuellerTahbazSalehiVedolinFomcFxSpec {
                monetary_policy_uncertainty_sigma_mpu: 0.85 + credit_bump * 10.0,
                foreign_minus_us_rate_differential_di: 0.024 + credit_bump,
                baseline_fomc_drift_alpha: 0.0008,
                mpu_return_loading_beta_mpu: 0.0022,
                carry_mpu_interaction_slope_beta_c: 0.065,
                dealer_intermediary_risk_aversion_gamma: 1.35,
            },
        );
        let kw_bar = ql_exotics::evaluate_kou_wang_double_exponential_jump_first_passage_barrier(
            &ql_exotics::KouWangJumpFirstPassageBarrierSpec {
                spot_price_s0: spot,
                upper_barrier_h: spot * 1.20,
                risk_free_rate_r: r + 0.02,
                diffusive_volatility_sigma: vol,
                jump_intensity_lambda: 1.50 + credit_bump * 10.0,
                upward_jump_probability_p: 0.45,
                upward_jump_decay_eta1: 10.0,
                downward_jump_decay_eta2: 8.0,
            },
        );
        let alz_max = ql_portfolio::evaluate_ao_li_zheng_maxser_sparse_portfolio(
            &ql_portfolio::AoLiZhengMaxserSparsePortfolioSpec {
                asset_count_n: 50.0,
                sample_size_t: 240.0,
                sample_squared_sharpe_theta_s2: 0.65 + credit_bump * 5.0,
                target_volatility_sigma_target: 0.12 + credit_bump,
                lasso_sparsity_tuning_ratio_zeta: 0.45,
            },
        );
        let menk_hft = ql_portfolio::evaluate_menkveld_multi_venue_hft_market_making(
            &ql_portfolio::MenkveldMultiVenueHftMarketMakingSpec {
                quoted_half_spread_bps: 1.85 + credit_bump * 20.0,
                passive_venue_volume_v: 25_000.0,
                adverse_selection_fill_fraction_alpha: 0.36 + credit_bump * 2.0,
                entrant_venue_maker_rebate_bps: 0.28,
                rms_inventory_position_i: 42.0,
                inventory_mean_reversion_speed_kappa: 8.5,
                intraday_volatility_sigma: 0.018 + credit_bump * 0.2,
            },
        );
        let ps_semi = ql_dml::evaluate_patton_sheppard_good_bad_realized_semivariance(
            &ql_dml::PattonSheppardRealizedSemivarianceSpec {
                upside_realized_semivariance_rs_plus: 0.000085 + credit_bump * 0.001,
                downside_realized_semivariance_rs_minus: 0.000165 + credit_bump * 0.003,
                weekly_realized_variance_rv_w: 0.000210 + credit_bump * 0.002,
                monthly_realized_variance_rv_m: 0.000190 + credit_bump * 0.001,
                upside_semivariance_loading_beta_plus: 0.12,
                downside_semivariance_loading_beta_minus: 0.58,
            },
        );
        let bksy_lrr = ql_models::evaluate_bansal_kiku_shaliastovich_yaron_macro_volatility_lrr(
            &ql_models::BansalKikuShaliastovichYaronVolatilityLrrSpec {
                relative_risk_aversion_gamma: 7.5 + credit_bump * 20.0,
                intertemporal_elasticity_psi: 1.5,
                growth_news_persistence_rho_x: 0.975,
                volatility_persistence_nu_sigma: 0.985,
                spot_macro_variance_sigma2: 0.000064 + credit_bump * 0.001,
                volatility_of_variance_sigma_w: 0.00025,
                dividend_leverage_phi_d: 3.2,
            },
        );

        w_tp.total_nominal_term_premium_bps * 0.02
            + dfk_tips.true_expected_inflation_bps * 0.01
            + cnv_cred.illiquidity_and_bankruptcy_friction_wedge_bps * 0.02
            + btx_tail.predicted_market_excess_return * 10.0
            + pl_csa.multicurrency_ctd_colva * 0.5
            + bp_fin.financialized_futures_price * 0.05
            + mtsv_fx.total_fomc_announcement_fx_premium_bps * 0.05
            + kw_bar.first_passage_laplace_transform * 5.0
            + alz_max.expected_out_of_sample_sharpe_ratio * 5.0
            + menk_hft.net_hft_market_making_profit * 0.2
            + ps_semi.shar_realized_variance_forecast * 2_000.0
            + bksy_lrr.total_bksy_equity_risk_premium * 10.0
    }
    pub fn wright_inflation_uncertainty_damico_fan_kitsul_tips_liquidity_culp_nozawa_veronesi_pseudo_firm_bollerslev_todorov_xu_tail_predictability_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::wright_inflation_uncertainty_damico_fan_kitsul_tips_liquidity_culp_nozawa_veronesi_pseudo_firm_bollerslev_todorov_xu_tail_predictability_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn duffie_singleton_swap_spread_chen_lesmond_wei_lot_illiquidity_giesecke_longstaff_schaefer_strebulaev_default_regime_drechsler_yaron_uncertainty_jump_vrp_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let ds_swap = ql_curves::evaluate_duffie_singleton_swap_spread_credit_liquidity(
            &ql_curves::DuffieSingletonSwapSpreadCreditLiquiditySpec {
                spot_interbank_credit_loss_rate_sc: 0.0024 + credit_bump * 0.3,
                long_run_credit_loss_rate_theta_c: 0.0018,
                credit_mean_reversion_kappa_c: 0.35,
                spot_treasury_specialness_convenience_sl: 0.0019 + inflation * 0.05,
                long_run_liquidity_convenience_theta_l: 0.0014,
                liquidity_mean_reversion_kappa_l: 0.65,
                credit_liquidity_covariance_psi: 0.000015,
                maturity_years_tau: 5.0,
            },
        );
        let clw_lot = ql_fixed_income::evaluate_chen_lesmond_wei_lot_zero_return_bond_illiquidity(
            &ql_fixed_income::ChenLesmondWeiLotBondIlliquiditySpec {
                zero_return_day_proportion_z: 0.28 + credit_bump * 2.0,
                latent_daily_return_volatility_sigma: 0.0045 + vol * 0.01,
                quoted_bid_ask_spread_bps: 36.0 + credit_bump * 800.0,
                bond_maturity_years_d: 6.5,
                issuer_leverage_ratio_l: 0.42,
                lot_yield_spread_loading_beta: 0.85,
            },
        );
        let glss_def = ql_credit::evaluate_giesecke_longstaff_schaefer_strebulaev_default_regime(
            &ql_credit::GieseckeLongstaffSchaeferStrebulaevDefaultSpec {
                low_regime_hazard_rate_lambda_l: 0.0035,
                high_regime_hazard_rate_lambda_h: 0.0420 + credit_bump * 0.5,
                equity_market_volatility_sigma_eq: vol + credit_bump * 2.0,
                trailing_equity_return_r_eq: -0.05 - credit_bump * 2.0,
                real_gdp_growth_rate_g: 0.015,
                loss_given_default_lgd: 0.55,
            },
        );
        let dy_vrp = ql_vol::evaluate_drechsler_yaron_uncertainty_jump_variance_premium(
            &ql_vol::DrechslerYaronUncertaintyJumpVrpSpec {
                spot_macro_variance_sigma2: 0.0025 + credit_bump * 0.05,
                jump_intensity_variance_slope_l1: 320.0,
                effective_jump_risk_aversion_gamma: 8.5 + credit_bump * 20.0,
                mean_variance_jump_size_mu_j: 0.018,
                growth_jump_volatility_sigma_jx: 0.045,
                market_variance_leverage_beta: 1.85,
            },
        );
        let gy_wwr = ql_xva::evaluate_glasserman_yang_entropy_bounded_wrong_way_cva(
            &ql_xva::GlassermanYangEntropyBoundedWwrCvaSpec {
                baseline_expected_exposure_mu_e: 45.0 + credit_bump * 200.0,
                exposure_volatility_sigma_e: 28.0 + vol * 10.0,
                counterparty_default_probability_pd: 0.045 + credit_bump,
                loss_given_default_lgd: 0.60,
                kl_divergence_radius_eta: 0.08 + credit_bump * 2.0,
            },
        );
        let hw_comm = ql_commodities::evaluate_hamilton_wu_affine_commodity_index_risk_premium(
            &ql_commodities::HamiltonWuAffineCommodityRiskPremiumSpec {
                commercial_net_short_hedging_h: 0.42 + inflation * 2.0,
                financial_index_long_share_i: 0.25 + credit_bump * 2.0,
                arbitrageur_risk_aversion_gamma: 2.80,
                futures_factor_volatility_sigma_f: 0.30,
                curve_mean_reversion_kappa_f: 0.45,
                contract_maturity_years_tau: 0.50,
            },
        );
        let has_fx = ql_fx::evaluate_hassan_country_size_currency_safety_premium(
            &ql_fx::HassanCountrySizeCurrencySafetySpec {
                large_economy_wealth_share_omega_l: 0.28,
                small_economy_wealth_share_omega_s: 0.03,
                nontraded_goods_expenditure_share: 0.58,
                relative_risk_aversion_gamma: 6.0 + credit_bump * 30.0,
                nontraded_shock_volatility_sigma_nt: 0.065 + credit_bump * 0.5,
                currency_union_size_increment_domega: 0.12,
            },
        );
        let lin_asian = ql_exotics::evaluate_linetsky_whittaker_spectral_asian_option(
            &ql_exotics::LinetskyWhittakerSpectralAsianSpec {
                spot_price_s0: spot,
                strike_price_k: spot * 0.98,
                risk_free_rate_r: r + 0.02,
                dividend_yield_q: 0.015,
                volatility_sigma: vol,
                maturity_years_t: 1.0,
            },
        );
        let bs_fac = ql_portfolio::evaluate_barillas_shanken_nested_factor_model_squared_sharpe(
            &ql_portfolio::BarillasShankenFactorComparisonSpec {
                benchmark_factor_squared_sharpe_theta_a2: 0.085,
                candidate_factor_spanning_alpha: 0.0065 + credit_bump * 0.1,
                candidate_factor_residual_volatility_sigma_e: 0.032,
                sample_size_t: 360.0,
                prior_variance_multiplier_c: 2.50,
            },
        );
        let gkp_pqr = ql_portfolio::evaluate_giglio_kelly_pruitt_partial_quantile_macro_downside(
            &ql_portfolio::GiglioKellyPruittSystemicDownsideSpec {
                covar_mes_tail_indicator_s1: 1.45 + credit_bump * 20.0,
                srisk_capital_shortfall_indicator_s2: 1.20 + credit_bump * 15.0,
                credit_funding_illiquidity_indicator_s3: 1.60 + credit_bump * 25.0,
                unconditional_macro_growth_mean_mu: 0.022,
                baseline_macro_volatility_sigma_y: 0.015,
                pqr_downside_quantile_slope_beta: 0.018,
            },
        );
        let man_trv = ql_dml::evaluate_mancini_threshold_realized_bipower_jump_separation(
            &ql_dml::ManciniThresholdRealizedVarianceSpec {
                total_realized_variance_rv: 0.000285 + credit_bump * 0.002,
                bipower_variation_proxy_bv: 0.000210 + credit_bump * 0.001,
                jump_candidate_squared_sum_jcand: 0.000072 + credit_bump * 0.001,
                threshold_multiplier_c_theta: 3.50,
                sampling_interval_delta_n: 0.0128,
                integrated_quarticity_iq: 0.00000014,
            },
        );
        let cd_sdf = ql_models::evaluate_constantinides_duffie_heterogeneous_idiosyncratic_sdf(
            &ql_models::ConstantinidesDuffieHeterogeneousSdfSpec {
                subjective_discount_factor_beta: 0.985,
                relative_risk_aversion_gamma: 4.5 + credit_bump * 20.0,
                aggregate_consumption_growth_dc: -0.012 - credit_bump,
                baseline_idiosyncratic_variance_y02: 0.0085 + credit_bump * 0.2,
                countercyclical_variance_slope_b: 0.65,
                aggregate_consumption_volatility_sigma_c: 0.022,
            },
        );

        ds_swap.total_swap_spread_bps * 0.02
            + clw_lot.lot_corporate_yield_spread_component_bps * 0.02
            + glss_def.secular_regime_credit_spread_bps * 0.02
            + dy_vrp.drechsler_yaron_variance_risk_premium * 10.0
            + gy_wwr.worst_case_entropy_wwr_cva * 0.2
            + hw_comm.net_futures_risk_premium * 10.0
            + has_fx.systemic_size_currency_premium_bps * 0.05
            + lin_asian.linetsky_spectral_asian_call_price * 0.2
            + bs_fac.log_bayes_factor_augmented_vs_benchmark * 0.5
            + gkp_pqr.conditional_5pct_macro_growth_quantile * 20.0
            + man_trv.threshold_realized_variance_trv * 2_000.0
            + cd_sdf.constantinides_duffie_sdf * 2.0
    }
    pub fn duffie_singleton_swap_spread_chen_lesmond_wei_lot_illiquidity_giesecke_longstaff_schaefer_strebulaev_default_regime_drechsler_yaron_uncertainty_jump_vrp_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::duffie_singleton_swap_spread_chen_lesmond_wei_lot_illiquidity_giesecke_longstaff_schaefer_strebulaev_default_regime_drechsler_yaron_uncertainty_jump_vrp_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn bikbov_chernov_macro_yield_krishnamurthy_vissing_jorgensen_treasury_convenience_bhamra_kuehn_strebulaev_credit_equity_pan_implicit_jump_fear_vrp_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let bc_yield = ql_curves::evaluate_bikbov_chernov_macro_yield_curve_projection(
            &ql_curves::BikbovChernovMacroYieldCurveSpec {
                real_activity_factor_g: -0.008 - credit_bump,
                inflation_factor_pi: inflation + 0.006,
                latent_financial_factor_fl: 0.012 + credit_bump * 0.8,
                real_activity_decay_kappa_g: 0.55,
                inflation_decay_kappa_pi: 0.18,
                latent_decay_kappa_l: 0.35,
                unconditional_short_rate_r0: r,
                maturity_years_tau: 10.0,
            },
        );
        let kvj_tsy =
            ql_fixed_income::evaluate_krishnamurthy_vissing_jorgensen_treasury_convenience_yield(
                &ql_fixed_income::KrishnamurthyVissingJorgensenTreasuryConvenienceSpec {
                    treasury_debt_to_gdp_ratio_d: 0.65 + credit_bump * 2.0,
                    convenience_asymptote_bps_b: 165.0 + credit_bump * 500.0,
                    debt_supply_saturation_slope_eta: 1.45,
                    liquidity_share_of_convenience_omega: 0.62,
                    volatility_demand_shifter_v: vol + credit_bump * 2.0,
                    cyclical_default_spread_bps: 115.0 + credit_bump * 3_000.0,
                },
            );
        let bks_cred = ql_credit::evaluate_bhamra_kuehn_strebulaev_macro_default_boundary_spread(
            &ql_credit::BhamraKuehnStrebulaevCreditEquitySpec {
                cash_flow_coverage_ratio_x: 2.35 - credit_bump * 10.0,
                cash_flow_volatility_sigma_x: vol + 0.04,
                risk_free_rate_r: r + 0.01,
                risk_neutral_recession_weight_q: 0.32 + credit_bump * 5.0,
                relative_risk_aversion_gamma: 7.5,
                bankruptcy_deadweight_loss_alpha: 0.45,
            },
        );
        let pan_vrp = ql_vol::evaluate_pan_implicit_jump_fear_volatility_risk_premia(
            &ql_vol::PanImplicitJumpFearVrpSpec {
                spot_diffusive_variance_v: vol * vol * 0.55,
                jump_intensity_variance_slope_lambda1: 16.5 + credit_bump * 100.0,
                physical_mean_jump_size_mu_p: -0.025,
                risk_neutral_mean_jump_size_mu_q: -0.145 - credit_bump * 2.0,
                jump_size_volatility_sigma_j: 0.065,
                diffusive_variance_risk_price_eta_v: 0.28,
            },
        );
        let bc_cva = ql_xva::evaluate_bo_capponi_portfolio_contagion_bilateral_cva(
            &ql_xva::BoCapponiContagionBilateralCvaSpec {
                portfolio_notional_exposure_n: 250.0 + credit_bump * 1_000.0,
                counterparty_baseline_hazard_lambda_c: 0.018 + credit_bump,
                institution_baseline_hazard_lambda_i: 0.009,
                reference_to_counterparty_contagion_alpha: 0.45 + credit_bump * 5.0,
                portfolio_reference_hazard_lambda_ref: 0.024 + credit_bump,
                horizon_years_t: 5.0,
            },
        );
        let sing_flow = ql_commodities::evaluate_singleton_commodity_investor_flow_boom_bust(
            &ql_commodities::SingletonCommodityInvestorFlowSpec {
                thirteen_week_index_flow_growth_di: 0.14 + inflation,
                dealer_margin_repo_growth_dr: 0.09 - credit_bump * 2.0,
                money_manager_spread_position_smm: 0.18 + credit_bump,
                physical_inventory_tightness_z: 0.08,
                baseline_convenience_slope_b0: 0.035,
                informational_dispersion_multiplier_psi: 1.35 + credit_bump * 5.0,
            },
        );
        let verd_fx = ql_fx::evaluate_verdelhan_external_habit_fx_forward_premium(
            &ql_fx::VerdelhanHabitExchangeRateSpec {
                domestic_surplus_consumption_ratio_sd: 0.048 - credit_bump * 0.5,
                foreign_surplus_consumption_ratio_sf: 0.068,
                steady_state_surplus_ratio_sbar: 0.058,
                utility_curvature_gamma: 2.20 + credit_bump * 10.0,
                consumption_volatility_sigma_c: 0.015,
                international_trade_cost_wedge_tau: 0.25,
            },
        );
        let dl_cev = ql_exotics::evaluate_davydov_linetsky_cev_eigenfunction_barrier_option(
            &ql_exotics::DavydovLinetskyCevBarrierSpec {
                spot_price_s0: spot,
                strike_price_k: spot * 0.98,
                upper_knockout_barrier_u: spot * 1.28,
                risk_free_rate_r: r + 0.015,
                local_volatility_at_spot_sigma0: vol,
                cev_elasticity_beta: -0.65 - credit_bump * 5.0,
                maturity_years_t: 1.0,
            },
        );
        let dgu_naive = ql_portfolio::evaluate_demiguel_garlappi_uppal_naive_vs_sample_sharpe_loss(
            &ql_portfolio::DeMiguelGarlappiUppalNaiveDiversificationSpec {
                asset_count_n: 25.0,
                sample_window_t: 120.0,
                true_tangency_squared_sharpe_theta_star2: 0.22 + credit_bump * 2.0,
                naive_equal_weight_squared_sharpe_theta_ew2: 0.14 + credit_bump * 3.0,
                investor_risk_aversion_gamma: 3.0,
            },
        );
        let em_caviar = ql_portfolio::evaluate_engle_manganelli_asymmetric_slope_caviar_quantile(
            &ql_portfolio::EngleManganelliAsymmetricCaviarSpec {
                lagged_var_quantile_q_prev: 0.024 + credit_bump,
                lagged_portfolio_return_r_prev: -0.018 - credit_bump * 2.0,
                caviar_intercept_beta0: 0.0012,
                autoregressive_persistence_beta1: 0.86,
                positive_return_slope_beta2: 0.08,
                negative_return_slope_beta3: 0.34 + credit_bump * 2.0,
            },
        );
        let bn_mpv = ql_dml::evaluate_barndorff_nielsen_multipower_variation_clt(
            &ql_dml::BarndorffNielsenMultipowerVariationCltSpec {
                raw_tripower_quarticity_sum: 0.000000048,
                raw_quadpower_quarticity_sum: 0.000000037,
                realized_bipower_variation_bv: 0.000185 + credit_bump * 0.001,
                total_realized_variance_rv: 0.000245 + credit_bump * 0.003,
                intraday_sample_count_n: 78.0,
            },
        );
        let kp_ist = ql_models::evaluate_kogan_papanikolaou_investment_specific_technology_sdf(
            &ql_models::KoganPapanikolaouIstShockSdfSpec {
                disembodied_tfp_price_of_risk_gamma_z: 3.20 + credit_bump * 10.0,
                ist_negative_price_of_risk_gamma_x: 2.60 + credit_bump * 15.0,
                tfp_shock_volatility_sigma_z: 0.14,
                ist_shock_volatility_sigma_x: 0.16 + credit_bump,
                growth_firm_pvgo_share_fg: 0.68,
                value_firm_pvgo_share_fv: 0.18,
            },
        );

        bc_yield.total_nominal_yield_bps * 0.01
            + kvj_tsy.predicted_baa_treasury_spread_bps * 0.02
            + bks_cred.unified_bks_credit_spread_bps * 0.02
            + pan_vrp.total_pan_variance_risk_premium * 20.0
            + bc_cva.net_bo_capponi_bilateral_cva * 0.5
            + sing_flow.flow_predicted_futures_excess_return * 10.0
            + verd_fx.expected_habit_fx_excess_return_bps * 0.02
            + dl_cev.davydov_linetsky_cev_up_and_out_call_price * 0.2
            + dgu_naive.naive_over_sample_ce_advantage * 10.0
            + em_caviar.implied_caviar_expected_shortfall * 20.0
            + bn_mpv.multipower_clt_jump_z_statistic * 0.5
            + kp_ist.unconditional_capm_value_alpha * 10.0
    }
    pub fn bikbov_chernov_macro_yield_krishnamurthy_vissing_jorgensen_treasury_convenience_bhamra_kuehn_strebulaev_credit_equity_pan_implicit_jump_fear_vrp_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::bikbov_chernov_macro_yield_krishnamurthy_vissing_jorgensen_treasury_convenience_bhamra_kuehn_strebulaev_credit_equity_pan_implicit_jump_fear_vrp_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn ang_piazzesi_macro_var_he_kelly_manela_intermediary_bond_hackbarth_miao_morellec_regime_credit_bates_two_factor_crash_skew_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let ap_var = ql_curves::evaluate_ang_piazzesi_macro_var_term_structure(
            &ql_curves::AngPiazzesiMacroVarTermStructureSpec {
                inflation_factor_pi: inflation,
                real_activity_factor_yg: 0.009 - credit_bump,
                latent_level_slope_factor_l: 0.014 + credit_bump * 0.8,
                physical_macro_persistence_phi_p: 0.84,
                market_price_of_risk_slope_lambda1: -0.45 - credit_bump * 5.0,
                unconditional_short_rate_delta0: r,
                maturity_quarters_n: 20.0,
            },
        );
        let hkm_bond = ql_fixed_income::evaluate_he_kelly_manela_intermediary_capital_bond_spread(
            &ql_fixed_income::HeKellyManelaIntermediaryBondSpreadSpec {
                primary_dealer_capital_ratio_eta: (0.062 - credit_bump).max(0.02),
                baseline_dealer_risk_aversion_gamma0: 2.15 + credit_bump * 10.0,
                intermediary_capital_shock_vol_sigma_eta: 0.068 + credit_bump,
                bond_intermediary_capital_beta: 0.48,
                bond_market_wealth_beta: 0.22,
                expected_default_loss_bps: 55.0 + credit_bump * 2_000.0,
            },
        );
        let hmm_cred = ql_credit::evaluate_hackbarth_miao_morellec_regime_capital_structure_spread(
            &ql_credit::HackbarthMiaoMorellecRegimeCreditSpec {
                idiosyncratic_cashflow_coverage_x: 2.15 - credit_bump * 8.0,
                expansion_cashflow_multiplier_alpha_h: 1.22,
                recession_cashflow_multiplier_alpha_l: 0.78 - credit_bump * 2.0,
                expansion_to_recession_hazard_lambda_hl: 0.24 + credit_bump * 5.0,
                recession_to_expansion_hazard_lambda_lh: 0.65,
                idiosyncratic_volatility_sigma_x: vol + 0.03,
            },
        );
        let bates_2f = ql_vol::evaluate_bates_two_factor_crash_fear_skew_varswap(
            &ql_vol::BatesTwoFactorCrashFearSkewSpec {
                fast_variance_factor_v1: vol * vol * 0.35,
                persistent_variance_factor_v2: vol * vol * 0.45,
                diffusive_leverage_skew_slope_psi: -0.26 - credit_bump * 2.0,
                crash_jump_intensity_slope_lambda_v: 14.0 + credit_bump * 80.0,
                crash_jump_mean_mu_j: -0.11,
                crash_jump_std_delta_j: 0.075,
            },
        );
        let cm_xva = ql_xva::evaluate_cont_minca_cds_network_clearing_spiral_xva(
            &ql_xva::ContMincaCdsNetworkClearingXvaSpec {
                gross_network_cds_notional_g: 1_200.0 + credit_bump * 5_000.0,
                multilateral_compression_ratio_nu: 0.65,
                reference_credit_shock_fraction_delta: 0.14 + credit_bump * 2.0,
                dealer_liquid_collateral_buffer_b: 32.0,
                network_receivables_spectral_radius_rho: 0.42 + credit_bump * 3.0,
                fire_sale_deadweight_loss_alpha: 0.35,
            },
        );
        let hpw_cln = ql_commodities::evaluate_henderson_pearson_wang_commodity_linked_note_hedging(
            &ql_commodities::HendersonPearsonWangClnHedgingSpec {
                cln_issuance_notional_musd: 65.0 + credit_bump * 500.0,
                embedded_note_futures_delta: 0.92,
                futures_open_interest_depth_musd: 1_850.0,
                arbitrageur_risk_aversion_gamma: 4.5 + credit_bump * 20.0,
                daily_commodity_volatility_sigma_c: 0.019 + credit_bump * 0.2,
                post_pricing_reversal_fraction_theta: 0.32,
            },
        );
        let magg_fx = ql_fx::evaluate_maggiori_financial_fragility_reserve_currency_discount(
            &ql_fx::MaggioriFinancialFragilityReserveCurrencySpec {
                reserve_intermediary_friction_theta_us: 0.18,
                foreign_intermediary_friction_theta_f: 0.52 + credit_bump * 2.0,
                global_endowment_volatility_sigma_g: 0.14 + credit_bump,
                global_financial_fragility_state_z: 0.45 + credit_bump * 8.0,
                world_banker_external_leverage_w: 2.35,
                non_tradable_consumption_share_alpha: 0.68,
            },
        );
        let kp_lb = ql_exotics::evaluate_kou_petrella_euler_laplace_lookback_extrema(
            &ql_exotics::KouPetrellaEulerLaplaceLookbackSpec {
                spot_price_s0: spot,
                realized_running_maximum_m0: spot * 1.08,
                risk_free_rate_r: r + 0.01,
                diffusive_volatility_sigma: vol,
                jump_variance_contribution_nu_j: 0.012 + credit_bump * 0.2,
                discrete_monitoring_count_m: 52.0,
                maturity_years_t: 1.0,
            },
        );
        let bj_tan = ql_portfolio::evaluate_britten_jones_ols_tangency_weight_t_statistic(
            &ql_portfolio::BrittenJonesTangencyRegressionSpec {
                sample_observations_t: 180.0,
                risky_asset_count_n: 12.0,
                uncentered_regression_ssr: 152.0 - credit_bump * 200.0,
                focal_asset_ols_coefficient_bi: 1.85 + credit_bump * 10.0,
                inverse_gram_diagonal_qii: 0.72,
            },
        );
        let bb_kyle = ql_portfolio::evaluate_back_baruch_glosten_milgrom_kyle_equivalence(
            &ql_portfolio::BackBaruchGlostenMilgromKyleSpec {
                posterior_high_value_belief_p: 0.42 + credit_bump * 2.0,
                noise_trader_arrival_intensity_beta: 18.0,
                discrete_order_lot_size_dq: 0.25,
                remaining_horizon_tau: 0.75,
                fundamental_value_spread_dv: 4.50 + credit_bump * 25.0,
            },
        );
        let ads_medrv = ql_dml::evaluate_andersen_dobrev_schaumburg_medrv_minrv(
            &ql_dml::AndersenDobrevSchaumburgMedRvSpec {
                unscaled_median_squared_return_sum: 0.000125 + credit_bump * 0.001,
                unscaled_minimum_squared_return_sum: 0.000066 + credit_bump * 0.0005,
                unscaled_median_quarticity_sum: 0.000000052,
                total_realized_variance_rv: 0.000248 + credit_bump * 0.003,
                intraday_return_count_n: 78.0,
            },
        );
        let barro_sdf = ql_models::evaluate_barro_rietz_rare_macro_disaster_partial_default_sdf(
            &ql_models::BarroRietzRareDisasterSdfSpec {
                disaster_probability_p: 0.017 + credit_bump * 0.5,
                disaster_contraction_fraction_b: 0.29 + credit_bump,
                sovereign_partial_default_loss_qd: 0.06,
                relative_risk_aversion_gamma: 4.0,
                normal_consumption_volatility_sigma_c: 0.02,
                corporate_leverage_ratio_l: 0.50 + credit_bump * 5.0,
            },
        );

        ap_var.model_implied_nominal_yield_bps * 0.01
            + hkm_bond.total_predicted_corporate_bond_spread_bps * 0.02
            + hmm_cred.hackbarth_miao_morellec_credit_spread_bps * 0.02
            + bates_2f.total_risk_neutral_return_skewness * 2.0
            + cm_xva.systemic_network_xva_charge * 0.1
            + hpw_cln.net_permanent_hedging_price_impact_bps * 0.1
            + magg_fx.total_maggiori_currency_risk_premium_bps * 0.02
            + kp_lb.kou_petrella_discrete_lookback_put_price * 0.2
            + bj_tan.individual_tangency_weight_t_statistic
            + bb_kyle.glosten_milgrom_instantaneous_bid_ask_spread * 5.0
            + ads_medrv.nearest_neighbor_jump_test_z_statistic * 0.5
            + barro_sdf.levered_barro_equity_risk_premium * 20.0
    }
    pub fn ang_piazzesi_macro_var_he_kelly_manela_intermediary_bond_hackbarth_miao_morellec_regime_credit_bates_two_factor_crash_skew_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::ang_piazzesi_macro_var_he_kelly_manela_intermediary_bond_hackbarth_miao_morellec_regime_credit_bates_two_factor_crash_skew_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
}
