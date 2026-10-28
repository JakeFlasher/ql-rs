impl DeskWorkstation {
    pub fn ludvigson_ng_macro_pca_bond_gurkaynak_sack_wright_tips_breakeven_eom_helwege_huang_structural_spread_bakshi_cao_chen_svj_rate_smile_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let vol = m.eq_vol.max(0.15);

        let ln_bond = ql_curves::evaluate_ludvigson_ng_macro_pca_bond_risk_premium(
            &ql_curves::LudvigsonNgMacroPcaBondPremiumSpec {
                real_activity_factor_f1: -0.85 - credit_bump * 10.0,
                inflation_factor_f_pi: 0.65 + inflation * 5.0,
                stock_market_factor_f8: 0.40 - credit_bump * 5.0,
                cochrane_piazzesi_tent_factor_cp: 1.15 + credit_bump * 8.0,
                macro_factor_loading_beta_ln: 0.78,
                bond_maturity_years_n: 5.0,
            },
        );
        let gsw_tips =
            ql_fixed_income::evaluate_gurkaynak_sack_wright_tips_breakeven_inflation_decomposition(
                &ql_fixed_income::GurkaynakSackWrightTipsBreakevenSpec {
                    nominal_svensson_yield: r + 0.012,
                    tips_real_svensson_yield: r - inflation + 0.008,
                    tips_bid_ask_illiquidity_wedge_bps: 28.0 + credit_bump * 500.0,
                    nominal_on_the_run_repo_specialness_bps: 18.0 + credit_bump * 300.0,
                    inflation_volatility_sigma_pi: 0.014,
                    horizon_years_n: 10.0,
                },
            );
        let ehh_cred = ql_credit::evaluate_eom_helwege_huang_structural_spread_dispersion(
            &ql_credit::EomHelwegeHuangStructuralSpreadSpec {
                market_quasi_leverage_l: 0.32 + credit_bump * 3.0,
                stationary_target_leverage_lbar: 0.48 + credit_bump * 2.0,
                leverage_mean_reversion_kappa: 0.25,
                asset_volatility_sigma_v: vol + 0.02,
                rate_asset_correlation_rho: -0.25,
                write_down_loss_given_default_w: 0.56,
            },
        );
        let bcc_vol = ql_vol::evaluate_bakshi_cao_chen_svj_stochastic_rate_smile(
            &ql_vol::BakshiCaoChenSvjStochasticRateSpec {
                spot_variance_v0: vol * vol * 0.65,
                vol_of_vol_sigma_v: 0.38 + credit_bump * 2.0,
                spot_vol_correlation_rho: -0.64,
                jump_intensity_lambda_j: 0.65 + credit_bump * 5.0,
                jump_mean_mu_j: -0.09,
                short_rate_volatility_sigma_r: 0.018 + credit_bump,
                log_moneyness_k: -0.12,
            },
        );
        let css_xva = ql_xva::evaluate_crepey_sabbagh_song_capital_funding_kva_fva_overlap(
            &ql_xva::CrepeySabbaghSongCapitalFundingXvaSpec {
                uncollateralized_funding_need_m: 120.0 + credit_bump * 500.0,
                economic_capital_at_risk_ec: 45.0 + credit_bump * 200.0,
                capital_fungibility_fraction_phi: 0.75,
                unsecured_funding_spread_lambda_f: 0.0145 + credit_bump,
                shareholder_hurdle_rate_h: 0.105,
                maturity_years_t: 5.0,
            },
        );
        let gr_comm = ql_commodities::evaluate_gorton_rouwenhorst_commodity_rebalancing_diversification_return(
            &ql_commodities::GortonRouwenhorstCommodityDiversificationSpec {
                constituent_count_k: 28.0,
                average_commodity_volatility_sigma: 0.29 + credit_bump,
                average_pairwise_correlation_rho: 0.16,
                average_constituent_roll_yield: 0.018 + inflation * 0.5,
                inflation_hedge_beta: 2.35,
                unexpected_inflation_shock_pi: 0.012 + credit_bump * 0.5,
            },
        );
        let bekr_fx = ql_fx::evaluate_burnside_eichenbaum_rebelo_hedged_carry_peso_sdf(
            &ql_fx::BurnsideEichenbaumRebeloPesoCarrySpec {
                interest_rate_differential_carry: 0.048 + credit_bump,
                peso_disaster_probability_p: 0.035 + credit_bump,
                disaster_currency_depreciation_d: 0.28,
                otm_put_option_premium_cost: 0.0085 + credit_bump * 0.2,
                otm_put_moneyness_floor_loss: 0.08,
                normal_fx_volatility_sigma: 0.085,
            },
        );
        let bci_bar =
            ql_exotics::evaluate_baldi_caramellino_iabichino_sharp_large_deviations_barrier(
                &ql_exotics::BaldiCaramellinoIabichinoLargeDeviationsBarrierSpec {
                    initial_distance_to_barrier_d0: 0.14,
                    terminal_distance_to_barrier_d1: 0.11,
                    local_diffusion_volatility_sigma: vol,
                    step_horizon_dt: 0.25,
                    barrier_curvature_slope_kappa: 0.35 + credit_bump * 2.0,
                    unconditional_call_payoff_value: 11.40,
                },
            );
        let jor_bs = ql_portfolio::evaluate_jorion_bayes_stein_grand_mean_shrinkage_portfolio(
            &ql_portfolio::JorionBayesSteinPortfolioSpec {
                asset_count_n: 18.0,
                sample_length_t: 120.0,
                focal_asset_sample_mean_yi: 0.115 - credit_bump,
                min_variance_grand_mean_y0: 0.062,
                mahalanobis_mean_dispersion_q: 0.24 + credit_bump * 2.0,
            },
        );
        let adk_risk =
            ql_portfolio::evaluate_artzner_delbaen_kusuoka_coherent_spectral_scenario_envelope(
                &ql_portfolio::ArtznerDelbaenKusuokaCoherentRiskSpec {
                    moderate_tail_es_alpha1: 18.5 + credit_bump * 50.0,
                    extreme_stress_tail_es_alpha2: 31.0 + credit_bump * 100.0,
                    stress_kusuoka_weight_w: 0.42,
                    scenario_envelope_ambiguity_radius: 0.14 + credit_bump,
                    diversification_correlation_rho: 0.36,
                },
            );
        let cpr_har = ql_dml::evaluate_corsi_pirino_reno_threshold_bipower_har_jump_forecast(
            &ql_dml::CorsiPirinoRenoThresholdBipowerHarSpec {
                daily_threshold_bipower_tc_d: 0.000165 + credit_bump * 0.001,
                weekly_threshold_bipower_tc_w: 0.000148,
                monthly_threshold_bipower_tc_m: 0.000135,
                threshold_jump_variation_tj: 0.000058 + credit_bump * 0.001,
                daily_continuous_persistence_beta_d: 0.38,
                threshold_jump_forecast_slope_beta_j: 0.19,
            },
        );
        let gkz_sdf = ql_models::evaluate_gomes_kogan_zhang_production_equilibrium_size_bm_sdf(
            &ql_models::GomesKoganZhangProductionCrossSectionSpec {
                book_to_market_ratio_bm: 1.38 + credit_bump * 5.0,
                log_market_equity_size: 5.40,
                assets_in_place_beta_slope_psi_bm: 0.34,
                growth_option_size_slope_psi_size: 0.12,
                aggregate_productivity_risk_price_lambda_m: 0.064 + credit_bump,
                cyclical_beta_premium_covariance_cov: 0.0085,
            },
        );

        ln_bond.expected_excess_bond_return_bps * 0.02
            + gsw_tips.liquidity_adjusted_expected_inflation_bps * 0.02
            + ehh_cred.cdg_stationary_leverage_spread_bps * 0.02
            + bcc_vol.total_bcc_svsij_implied_volatility * 10.0
            + css_xva.total_crepey_sabbagh_song_fva_kva * 0.1
            + gr_comm.total_expected_geometric_index_return_bps * 0.01
            + bekr_fx.peso_adjusted_carry_sharpe_ratio * 5.0
            + bci_bar.large_deviations_knockout_option_value * 0.2
            + jor_bs.bayes_stein_shrunk_expected_return_bps * 0.01
            + adk_risk.total_coherent_kusuoka_risk_capital * 0.1
            + cpr_har.annualized_har_tc_tj_volatility * 10.0
            + gkz_sdf.unconditional_expected_stock_excess_return_bps * 0.01
    }
    pub fn ludvigson_ng_macro_pca_bond_gurkaynak_sack_wright_tips_breakeven_eom_helwege_huang_structural_spread_bakshi_cao_chen_svj_rate_smile_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::ludvigson_ng_macro_pca_bond_gurkaynak_sack_wright_tips_breakeven_eom_helwege_huang_structural_spread_bakshi_cao_chen_svj_rate_smile_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn dai_singleton_yang_regime_term_structure_bongaerts_de_jong_driessen_bond_liquidity_chen_collin_dufresne_goldstein_habit_credit_neuberger_realized_skewness_swap_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
        let dsy = ql_curves::evaluate_dai_singleton_yang_regime_shift_term_structure(
            &ql_curves::DaiSingletonYangRegimeShiftTermStructureSpec {
                low_vol_regime_yield: 0.030 + rate * 0.05,
                high_vol_regime_yield: 0.052 + vol * 0.01,
                physical_transition_prob: 0.11 + credit_bump,
                regime_shift_risk_price: 0.60 + vol,
                diffusive_risk_premium: 0.0032 + rate * 0.01,
                maturity_years: 9.5,
            },
        );
        let bdd =
            ql_fixed_income::evaluate_bongaerts_de_jong_driessen_corporate_bond_liquidity_spread(
                &ql_fixed_income::BongaertsDeJongDriessenBondLiquiditySpec {
                    transaction_cost_half_spread_bps: 40.0 + credit_bump * 100.0,
                    holding_horizon_years: 1.6,
                    systematic_liquidity_beta: 0.80 + vol * 0.1,
                    liquidity_risk_price_bps: 36.0 + credit_bump * 400.0,
                    equity_market_beta: 0.25,
                    speculative_grade_amplification: 0.60 + credit_bump,
                },
            );
        let ccdg = ql_credit::evaluate_chen_collin_dufresne_goldstein_habit_credit_puzzle(
            &ql_credit::ChenCollinDufresneGoldsteinHabitCreditSpec {
                physical_distance_to_default: 2.5 - credit_bump * 5.0,
                asset_consumption_correlation: 0.38 + vol * 0.1,
                habit_sharpe_ratio: 0.48 + vol,
                countercyclical_boundary_shift: 0.35 + credit_bump,
                loss_given_default: 0.52,
                horizon_years: 3.8,
            },
        );
        let neuberger = ql_vol::evaluate_neuberger_realized_skewness_third_moment_swap(
            &ql_vol::NeubergerRealizedSkewnessSwapSpec {
                realized_return_cubed_sum: -0.0014 * (1.0 + vol),
                variance_return_cov_sum: -0.0030 * (1.0 + vol),
                implied_third_moment: -0.0150 * (1.0 + vol),
                realized_variance: 0.034 + vol * 0.01,
                implied_variance: 0.042 + vol * 0.01,
            },
        );
        let gy = ql_xva::evaluate_glasserman_young_network_contagion_cva_amplification(
            &ql_xva::GlassermanYoungNetworkContagionXvaSpec {
                financial_connectivity_beta: 0.58 + credit_bump,
                outside_leverage_gamma: 8.0 + credit_bump * 20.0,
                relative_net_worth_ratio: 1.6,
                deadweight_bankruptcy_loss: 0.20,
                standalone_cva_bps: 32.0 + credit_bump * 400.0,
                shock_tail_exponent: 2.2,
            },
        );
        let dl = ql_commodities::evaluate_deaton_laroque_competitive_storage_stockout_kink(
            &ql_commodities::DeatonLaroqueCompetitiveStorageSpec {
                spot_price: 82.0 + m.eq_spot * 0.02,
                expected_harvest_price: 78.0,
                real_interest_rate: rate,
                storage_depreciation_rate: 0.042,
                normalized_inventory: 0.30,
                harvest_volatility: 0.20 + vol * 0.1,
            },
        );
        let cc = ql_fx::evaluate_colacito_croce_long_run_risk_real_fx_corr(
            &ql_fx::ColacitoCroceLongRunRiskFxSpec {
                risk_aversion_gamma: 8.0 + vol,
                inverse_eis: 0.60,
                short_run_consumption_vol: 0.016 + vol * 0.01,
                short_run_cross_country_corr: 0.28,
                long_run_growth_vol: 0.012 + vol * 0.005,
                long_run_cross_country_corr: 0.92,
            },
        );
        let lin = ql_exotics::evaluate_linetsky_spectral_eigenfunction_lookback_option(
            &ql_exotics::LinetskySpectralLookbackSpec {
                spot: m.eq_spot.max(1.0),
                realized_minimum: (m.eq_spot * 0.90).max(0.5),
                risk_free_rate: rate,
                dividend_yield: 0.012,
                volatility: vol,
                maturity: 0.80,
            },
        );
        let gx = ql_portfolio::evaluate_giglio_xiu_three_pass_pca_omitted_factor_premium(
            &ql_portfolio::GiglioXiuThreePassPcaFactorSpec {
                latent_factor_1_premium_bps: 60.0 + vol * 20.0,
                latent_factor_2_premium_bps: 35.0 + rate * 100.0,
                projection_loading_1: 0.52,
                projection_loading_2: 0.40,
                factor_spanning_r2: 0.65,
                omitted_factor_bias_bps: 17.0 + credit_bump * 100.0,
            },
        );
        let pss = ql_portfolio::evaluate_predoiu_shaikhet_shreve_general_lob_execution(
            &ql_portfolio::PredoiuShaikhetShreveOrderBookExecutionSpec {
                order_size: 11.0,
                horizon: 1.4,
                lob_depth_slope: 0.42 + vol,
                fast_resilience_rate: 4.0,
                slow_resilience_rate: 0.80,
                fast_resilience_weight: 0.58,
            },
        );
        let br = ql_dml::evaluate_bandi_russell_microstructure_noise_optimal_sampling(
            &ql_dml::BandiRussellMicrostructureNoiseSamplingSpec {
                tick_realized_variance: 0.00045 + vol * 1e-4,
                tick_sample_count: 4600.0,
                integrated_quarticity: 2.2e-8,
                sparse_realized_variance: 0.00016 + credit_bump * 1e-4,
                trading_session_hours: 6.2,
            },
        );
        let ak = ql_models::evaluate_ai_kiku_growth_to_value_option_exercise_sdf(
            &ql_models::AiKikuGrowthToValueOptionExerciseSpec {
                long_run_growth_state: 0.15 + rate,
                assets_in_place_beta: 0.92,
                growth_option_leverage_multiplier: 1.80,
                exercise_attenuation_sensitivity: 1.40,
                option_exercise_cost: 0.72,
                aggregate_risk_premium_bps: 560.0 + credit_bump * 400.0,
            },
        );

        dsy.regime_weighted_yield_bps * 0.01
            + bdd.total_non_default_liquidity_spread_bps * 0.01
            + ccdg.habit_risk_neutral_spread_bps * 0.01
            + neuberger.skewness_risk_premium
            + gy.contagion_amplified_cva_bps * 0.01
            + dl.equilibrium_futures_price * 0.01
            + cc.real_exchange_rate_volatility
            + lin.spectral_lookback_call_price * 0.01
            + gx.biased_two_pass_premium_bps * 0.01
            + pss.minimum_execution_cost * 0.1
            + br.bias_corrected_annualized_vol
            + ak.value_minus_growth_spread_bps * 0.01
    }
    pub fn dai_singleton_yang_regime_term_structure_bongaerts_de_jong_driessen_bond_liquidity_chen_collin_dufresne_goldstein_habit_credit_neuberger_realized_skewness_swap_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::dai_singleton_yang_regime_term_structure_bongaerts_de_jong_driessen_bond_liquidity_chen_collin_dufresne_goldstein_habit_credit_neuberger_realized_skewness_swap_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn froot_survey_expectations_hypothesis_deng_quigley_van_order_mbs_hazard_ericsson_jacobs_oviedo_cds_determinants_bondarenko_price_weighted_variance_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
        let froot = ql_curves::evaluate_froot_survey_expectations_hypothesis_decomposition(
            &ql_curves::FrootSurveyExpectationsHypothesisSpec {
                yield_spread_bps: 120.0 + rate * 400.0,
                survey_expected_change_bps: 40.0 + credit_bump * 200.0,
                risk_premium_slope_bias: 0.82 + vol * 0.1,
                expectation_error_slope_bias: 0.45,
                maturity_years: 9.5,
            },
        );
        let dqvo = ql_fixed_income::evaluate_deng_quigley_van_order_competing_risks_mbs_hazard(
            &ql_fixed_income::DengQuigleyVanOrderCompetingRisksMbsSpec {
                baseline_prepayment_hazard: 0.060,
                baseline_default_hazard: 0.011 + credit_bump,
                call_option_moneyness: 0.12,
                negative_equity_probability: 0.16 + credit_bump * 2.0,
                borrower_heterogeneity_dispersion: 0.32 + vol * 0.1,
                pool_age_years: 3.2,
            },
        );
        let ejo = ql_credit::evaluate_ericsson_jacobs_oviedo_cds_leverage_vol_rate_sensitivity(
            &ql_credit::EricssonJacobsOviedoCdsDeterminantsSpec {
                firm_leverage_ratio: 0.40 + credit_bump * 2.0,
                equity_volatility: vol,
                risk_free_yield: rate,
                leverage_sensitivity_bps: 230.0,
                volatility_sensitivity_bps: 300.0,
                rate_sensitivity_bps: 175.0,
            },
        );
        let bond = ql_vol::evaluate_bondarenko_price_weighted_corridor_variance_contract(
            &ql_vol::BondarenkoPriceWeightedVarianceSpec {
                log_contract_implied_variance: 0.042 + vol * 0.02,
                corridor_weight: 0.70,
                price_weight_elasticity: -0.80,
                spot_vol_correlation: -0.65,
                physical_corridor_realized_variance: 0.022,
            },
        );
        let aots = ql_xva::evaluate_acemoglu_ozdaglar_tahbaz_salehi_network_phase_transition_xva(
            &ql_xva::AcemogluOzdaglarTahbazSalehiNetworkXvaSpec {
                aggregate_shock_magnitude: 26.0 + credit_bump * 100.0,
                phase_transition_buffer_threshold: 23.0,
                network_completeness_density: 0.75,
                liquidation_cost_severity: 0.32,
                baseline_cva_bps: 34.0 + credit_bump * 300.0,
            },
        );
        let hy = ql_commodities::evaluate_hong_yogo_commodity_open_interest_predictability(
            &ql_commodities::HongYogoCommodityOpenInterestSpec {
                open_interest_dollar_growth: 0.12 + rate,
                aggregate_commodity_basis: 0.028,
                industrial_production_growth: 0.022,
                yield_curve_slope: 0.012,
                open_interest_predictive_beta_bps: 600.0,
            },
        );
        let rrw = ql_fx::evaluate_ready_roussanov_ward_commodity_importer_exporter_fx(
            &ql_fx::ReadyRoussanovWardCommodityFxSpec {
                commodity_export_specialization: 0.68,
                shipping_capacity_utilization: 0.64,
                risk_aversion_gamma: 4.2 + vol,
                global_productivity_vol: 0.022,
                commodity_supply_vol: 0.030 + vol * 0.01,
            },
        );
        let fas = ql_exotics::evaluate_fusai_abrahams_sgarra_wiener_hopf_discrete_barrier(
            &ql_exotics::FusaiAbrahamsSgarraWienerHopfBarrierSpec {
                spot: m.eq_spot.max(2.0),
                strike: (m.eq_spot * 0.96).max(1.0),
                down_barrier: (m.eq_spot * 0.86).max(0.5),
                risk_free_rate: rate,
                volatility: vol,
                maturity: 0.95,
                monitoring_dates_count: 50.0,
            },
        );
        let mmr = ql_portfolio::evaluate_maccheroni_marinacci_ruffino_alpha_ambiguity_portfolio(
            &ql_portfolio::MaccheroniMarinacciRuffinoAmbiguityPortfolioSpec {
                expected_excess_return: 0.068,
                return_variance: 0.034 + vol * 0.01,
                prior_mean_ambiguity_variance: 0.012 + credit_bump,
                risk_aversion_lambda: 2.6,
                ambiguity_aversion_lambda: 6.0,
            },
        );
        let cm = ql_portfolio::evaluate_cherny_madan_minmaxvar_acceptability_index(
            &ql_portfolio::ChernyMadanAcceptabilityIndexSpec {
                expected_excess_pnl: 13.5,
                pnl_volatility: 21.0 + vol * 5.0,
                downside_skewness: -0.60,
                excess_kurtosis: 2.2,
                minmaxvar_stress_gamma: 0.45 + credit_bump,
            },
        );
        let zma = ql_dml::evaluate_zhang_mykland_ait_sahalia_two_scales_realized_variance(
            &ql_dml::ZhangMyklandAitSahaliaTwoScalesRvSpec {
                subsampled_average_rv: 0.00020 + vol * 1e-4,
                all_tick_fast_rv: 0.00052 + vol * 2e-4,
                total_tick_count: 5200.0,
                subsampling_grid_count: 58.0,
                integrated_quarticity: 2.6e-8,
            },
        );
        let kl = ql_models::evaluate_kaltenbrunner_lochstoer_production_consumption_smoothing_lrr(
            &ql_models::KaltenbrunnerLochstoerProductionLrrSpec {
                risk_aversion_gamma: 9.5 + vol,
                eis_psi: 1.4,
                productivity_shock_vol: 0.026,
                capital_adjustment_cost: 8.0,
                capital_persistence_phi: 0.93,
            },
        );
        froot.survey_ex_ante_term_premium_bps * 0.01
            + dqvo.total_termination_hazard
            + ejo.model_cds_spread_bps * 0.01
            + bond.corridor_variance_risk_premium
            + aots.systemic_phase_transition_xva_bps * 0.01
            + hy.expected_commodity_return_bps * 0.01
            + rrw.commodity_currency_carry_premium_bps * 0.01
            + fas.discrete_wiener_hopf_call_price * 0.01
            + mmr.optimal_ambiguity_weight
            + cm.conic_acceptability_floor * 0.01
            + zma.annualized_tsrv_volatility
            + kl.unlevered_equity_premium_bps * 0.01
    }
    pub fn froot_survey_expectations_hypothesis_deng_quigley_van_order_mbs_hazard_ericsson_jacobs_oviedo_cds_determinants_bondarenko_price_weighted_variance_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::froot_survey_expectations_hypothesis_deng_quigley_van_order_mbs_hazard_ericsson_jacobs_oviedo_cds_determinants_bondarenko_price_weighted_variance_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn balduzzi_das_foresi_sundaram_central_tendency_campbell_cocco_mortgage_choice_cremers_driessen_maenhout_option_credit_ait_sahalia_karaman_mancini_varswap_term_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
        let bdfs = ql_curves::evaluate_balduzzi_das_foresi_sundaram_central_tendency_yield(
            &ql_curves::BalduzziDasForesiSundaramCentralTendencySpec {
                short_rate: rate,
                central_tendency_theta: 0.046 + credit_bump,
                short_rate_variance: 0.00016 + vol * 1e-4,
                short_rate_mean_reversion: 1.30,
                central_tendency_mean_reversion: 0.22,
                maturity_years: 6.5,
            },
        );
        let cc = ql_fixed_income::evaluate_campbell_cocco_frm_arm_mortgage_welfare_spread(
            &ql_fixed_income::CampbellCoccoMortgageChoiceSpec {
                inflation_volatility: 0.022 + credit_bump,
                real_rate_volatility: 0.016 + vol * 0.01,
                loan_to_income_ratio: 3.2,
                household_risk_aversion: 3.3,
                labor_income_volatility: 0.080,
                refinancing_cost_fraction: 0.014,
            },
        );
        let cdmw = ql_credit::evaluate_cremers_driessen_maenhout_option_skew_credit_spread(
            &ql_credit::CremersDriessenMaenhoutOptionCreditSpec {
                atm_implied_volatility: vol,
                otm_put_volatility_skew: 0.070 + credit_bump * 2.0,
                market_implied_volatility: 0.18 + vol * 0.2,
                market_put_skew: 0.050,
                firm_leverage: 0.42 + credit_bump,
                jump_risk_premium_multiplier: 2.2,
            },
        );
        let akm = ql_vol::evaluate_ait_sahalia_karaman_mancini_varswap_term_structure(
            &ql_vol::AitSahaliaKaramanManciniVarSwapTermSpec {
                fast_variance_factor: 0.034 + vol * 0.02,
                slow_variance_factor: 0.042,
                risk_neutral_jump_variance: 0.013 + credit_bump,
                fast_mean_reversion_q: 4.6,
                slow_mean_reversion_q: 0.52,
                maturity_years: 0.45,
            },
        );
        let egj = ql_xva::evaluate_elliott_golub_jackson_cross_holdings_cascade_xva(
            &ql_xva::ElliottGolubJacksonCrossHoldingsXvaSpec {
                integration_depth_c: 0.55,
                diversification_breadth_d: 4.2,
                failure_cost_fraction: 0.26,
                asset_shock_to_threshold_ratio: 1.10 + credit_bump * 10.0,
                standalone_cva_bps: 36.0 + credit_bump * 300.0,
            },
        );
        let bcss =
            ql_commodities::evaluate_bessembinder_coughenour_seguin_smoller_futures_mean_reversion(
                &ql_commodities::BessembinderFuturesMeanReversionSpec {
                    spot_price: 76.0,
                    long_run_marginal_cost: 67.0,
                    mean_reversion_speed: 0.58,
                    spot_volatility: 0.30 + vol * 0.1,
                    maturity_years: 1.4,
                },
            );
        let jurek = ql_fx::evaluate_jurek_crash_neutral_delta_hedged_fx_carry(
            &ql_fx::JurekCrashNeutralFxCarrySpec {
                interest_rate_differential_bps: 400.0 + rate * 200.0,
                expected_depreciation_bps: 80.0,
                risk_reversal_25d_vol: 0.030 + credit_bump,
                otm_put_crash_cost_bps: 90.0 + credit_bump * 400.0,
                put_option_abs_delta: 0.09,
            },
        );
        let gs = ql_exotics::evaluate_gerber_shiu_discounted_penalty_perpetual_lookback(
            &ql_exotics::GerberShiuDiscountedPenaltyLookbackSpec {
                initial_log_surplus: 0.20,
                discount_force_delta: rate.max(0.01),
                drift_mu: 0.028,
                volatility_sigma: vol,
                downward_jump_decay_eta: 4.3,
                deficit_penalty_weight: 0.60,
            },
        );
        let cr = ql_portfolio::evaluate_chamberlain_rothschild_approximate_factor_eigenvalue_bound(
            &ql_portfolio::ChamberlainRothschildApproximateFactorSpec {
                cross_sectional_assets_n: 240.0,
                factor_loading_second_moment: 0.030 + vol * 0.01,
                idiosyncratic_variance_mean: 0.042,
                idiosyncratic_spillover_intensity: 0.16 + credit_bump * 2.0,
                factor_risk_price_norm: 0.40,
            },
        );
        let ss = ql_portfolio::evaluate_schied_schoneborn_cara_illiquid_liquidation(
            &ql_portfolio::SchiedSchonebornCaraLiquidationSpec {
                initial_inventory: 115.0,
                cara_risk_aversion: 0.016,
                asset_volatility: 1.40 + vol,
                temporary_impact_eta: 0.080 + credit_bump,
                permanent_impact_gamma: 0.011,
                horizon_time: 0.95,
            },
        );
        let pv = ql_dml::evaluate_podolskij_vetter_modulated_bipower_variation(
            &ql_dml::PodolskijVetterModulatedBipowerSpec {
                raw_preaveraged_bipower: 0.00022 + vol * 1e-4,
                microstructure_noise_variance: 4.2e-8,
                sample_size_n: 6200.0,
                block_tuning_theta: 0.62,
                integrated_quarticity: 3.0e-8,
            },
        );
        let croce = ql_models::evaluate_croce_long_run_productivity_rd_q_theory_sdf(
            &ql_models::CroceLongRunProductivityQTheorySpec {
                risk_aversion_gamma: 9.5 + vol,
                eis_psi: 1.7,
                long_run_productivity_vol: 0.0080,
                short_run_productivity_vol: 0.020,
                capital_adjustment_curvature: 7.0,
            },
        );
        bdfs.model_zero_yield_bps * 0.01
            + cc.arm_over_frm_welfare_spread_bps * 0.01
            + cdmw.total_option_implied_spread_bps * 0.01
            + akm.term_variance_risk_premium
            + egj.total_cross_holdings_xva_bps * 0.01
            + bcss.model_futures_price * 0.01
            + jurek.crash_neutral_carry_return_bps * 0.01
            + gs.gerber_shiu_penalty_value
            + cr.dominant_pervasive_eigenvalue * 0.01
            + ss.certainty_equivalent_shortfall * 0.001
            + pv.annualized_mbv_volatility
            + croce.production_equity_premium_bps * 0.01
    }
    pub fn balduzzi_das_foresi_sundaram_central_tendency_campbell_cocco_mortgage_choice_cremers_driessen_maenhout_option_credit_ait_sahalia_karaman_mancini_varswap_term_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::balduzzi_das_foresi_sundaram_central_tendency_campbell_cocco_mortgage_choice_cremers_driessen_maenhout_option_credit_ait_sahalia_karaman_mancini_varswap_term_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn bekaert_cho_moreno_new_keynesian_yield_stanton_heterogeneous_mbs_burnout_friewald_jankowitsch_subrahmanyam_bond_illiquidity_santa_clara_yan_jump_intensity_rp_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
        let bcm = ql_curves::evaluate_bekaert_cho_moreno_new_keynesian_inflation_target_yield(
            &ql_curves::BekaertChoMorenoNewKeynesianYieldSpec {
                shifting_inflation_target: 0.022 + credit_bump,
                inflation_gap: 0.006,
                output_gap: 0.009,
                policy_rate_smoothing_rho: 0.75,
                target_persistence_phi: 0.980,
                maturity_years: 9.0,
            },
        );
        let stanton = ql_fixed_income::evaluate_stanton_heterogeneous_transaction_cost_mbs_burnout(
            &ql_fixed_income::StantonHeterogeneousMbsBurnoutSpec {
                refinancing_rate_incentive: 0.013 + rate * 0.1,
                mean_transaction_cost: 0.030,
                transaction_cost_dispersion: 0.016 + vol * 0.01,
                decision_arrival_intensity: 0.64,
                cumulative_burnout_exposure: 0.80,
                exogenous_turnover_hazard: 0.050,
            },
        );
        let fjs = ql_credit::evaluate_friewald_jankowitsch_subrahmanyam_crisis_bond_illiquidity(
            &ql_credit::FriewaldJankowitschSubrahmanyamIlliquiditySpec {
                cds_spread_bps: 155.0 + credit_bump * 2000.0,
                roll_effective_spread_bps: 58.0,
                imputed_roundtrip_cost_bps: 44.0,
                amihud_price_impact: 0.35,
                crisis_regime_multiplier: 1.65 + credit_bump * 10.0,
                speculative_grade_intensity: 0.42,
            },
        );
        let scy = ql_vol::evaluate_santa_clara_yan_option_implied_jump_intensity_rp(
            &ql_vol::SantaClaraYanJumpIntensityRpSpec {
                diffusive_variance: 0.025 + vol * 0.02,
                jump_arrival_intensity: 0.80 + credit_bump * 5.0,
                mean_log_jump_size: -0.090,
                jump_size_volatility: 0.060,
                risk_aversion_gamma: 3.6,
            },
        );
        let dsv = ql_xva::evaluate_duffie_scheicher_vuillemey_ccp_collateral_demand(
            &ql_xva::DuffieScheicherVuillemeyCollateralDemandSpec {
                gross_bilateral_exposure_vol: 140.0 + vol * 20.0,
                dealer_network_count: 13.0,
                central_clearing_share: 0.65,
                cross_asset_netting_correlation: 0.32,
                collateral_funding_spread_bps: 40.0 + credit_bump * 200.0,
            },
        );
        let pindyck = ql_commodities::evaluate_pindyck_inventory_convenience_yield_equilibrium(
            &ql_commodities::PindyckInventoryConvenienceYieldSpec {
                normalized_inventory_level: 0.78,
                spot_price_volatility: 0.32 + vol * 0.1,
                carrying_cost_rate: 0.064 + rate * 0.2,
                net_demand_shock: 0.080,
                inventory_convexity_exponent: 2.1,
            },
        );
        let engel = ql_fx::evaluate_engel_interest_rate_fx_level_risk_premium_reversal(
            &ql_fx::EngelFxLevelRiskPremiumReversalSpec {
                real_rate_differential_bps: 170.0 + rate * 200.0,
                short_run_liquidity_shock: 0.42 + credit_bump * 2.0,
                rate_differential_persistence: 0.84,
                reversal_decay_speed: 0.30,
                horizon_years: 3.8,
            },
        );
        let peskir = ql_exotics::evaluate_peskir_maximum_process_free_boundary_lookback(
            &ql_exotics::PeskirMaximumProcessLookbackSpec {
                spot_price: m.eq_spot.max(10.0),
                running_maximum: (m.eq_spot * 1.12).max(12.0),
                risk_free_rate: rate.max(0.01),
                dividend_yield: 0.022,
                volatility: vol,
            },
        );
        let ps = ql_portfolio::evaluate_pastor_stambaugh_model_mispricing_bayesian_allocation(
            &ql_portfolio::PastorStambaughModelMispricingSpec {
                sample_ols_alpha: 0.035,
                residual_volatility: 0.140 + vol * 0.05,
                prior_mispricing_uncertainty: 0.020 + credit_bump,
                sample_years: 24.0,
                benchmark_squared_sharpe: 0.26,
                risk_aversion_gamma: 3.0,
            },
        );
        let fk = ql_portfolio::evaluate_follmer_knispel_coherent_entropic_ambiguity_risk(
            &ql_portfolio::FollmerKnispelCoherentEntropicRiskSpec {
                baseline_expected_gain: 8.0,
                baseline_volatility: 15.5 + vol * 5.0,
                entropic_theta: 0.13,
                drift_ambiguity_radius: 2.2 + credit_bump * 10.0,
                variance_ambiguity_spread: 0.32,
            },
        );
        let asx = ql_dml::evaluate_ait_sahalia_xiu_high_frequency_pca_factor_variation(
            &ql_dml::AitSahaliaXiuHighFrequencyPcaSpec {
                total_realized_dominant_eigenvalue: 0.046 + vol * 0.02,
                truncated_continuous_eigenvalue: 0.032,
                asset_dimension_p: 96.0,
                intraday_sample_size_n: 380.0,
                idiosyncratic_continuous_trace: 0.017,
            },
        );
        let gpy = ql_models::evaluate_garleanu_panageas_yu_embodied_technology_displacement_sdf(
            &ql_models::GarleanuPanageasYuDisplacementSdfSpec {
                frontier_innovation_intensity: 0.17,
                displacement_erosion_rate: 0.13 + credit_bump,
                cohort_turnover_rate: 0.042,
                risk_aversion_gamma: 6.2 + vol,
                growth_option_firm_share: 0.60,
            },
        );
        bcm.model_zero_yield_bps * 0.01
            + stanton.conditional_prepayment_rate
            + fjs.total_corporate_yield_spread_bps * 0.01
            + scy.total_ex_ante_equity_premium_bps * 0.01
            + dsv.clearing_adjusted_mva_bps * 0.01
            + pindyck.equilibrium_backwardation_bps * 0.01
            + engel.real_fx_level_excess_strength_bps * 0.01
            + peskir.maximum_process_option_value * 0.01
            + ps.dogmatic_belief_ce_loss_bps * 0.01
            + fk.ambiguity_adjusted_entropic_risk * 0.01
            + asx.continuous_factor_explained_share
            + gpy.displacement_value_spread_bps * 0.01
    }
    pub fn bekaert_cho_moreno_new_keynesian_yield_stanton_heterogeneous_mbs_burnout_friewald_jankowitsch_subrahmanyam_bond_illiquidity_santa_clara_yan_jump_intensity_rp_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::bekaert_cho_moreno_new_keynesian_yield_stanton_heterogeneous_mbs_burnout_friewald_jankowitsch_subrahmanyam_bond_illiquidity_santa_clara_yan_jump_intensity_rp_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
}
