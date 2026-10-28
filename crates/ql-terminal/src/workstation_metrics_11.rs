impl DeskWorkstation {
    pub fn duffee_hidden_factor_term_premium_longstaff_callable_treasury_puzzle_coval_jurek_stafford_catastrophe_tranche_dew_becker_giglio_forward_variance_claim_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
        let duffee = ql_curves::evaluate_duffee_hidden_unspanned_factor_term_premium(
            &ql_curves::DuffeeHiddenFactorTermStructureSpec {
                spanned_level_factor: 0.042 + rate * 0.2,
                spanned_slope_factor: 0.012,
                hidden_risk_premium_factor: 0.60 + credit_bump * 4.0,
                physical_expectation_loading: 0.40,
                market_price_of_risk_loading: 0.44,
                maturity_years: 5.0,
            },
        );
        let longstaff =
            ql_fixed_income::evaluate_longstaff_callable_treasury_negative_option_puzzle(
                &ql_fixed_income::LongstaffCallableTreasuryPuzzleSpec {
                    strips_replicated_straight_price: 103.5 - rate * 10.0,
                    embedded_call_intrinsic_vol_value: 1.75 + vol * 0.5,
                    strips_illiquidity_premium: 2.05 + credit_bump * 5.0,
                    deliverable_ctd_convenience_value: 0.44,
                    tax_timing_straddle_benefit: 0.30,
                },
            );
        let cjs = ql_credit::evaluate_coval_jurek_stafford_economic_catastrophe_tranche(
            &ql_credit::CovalJurekStaffordCatastropheTrancheSpec {
                physical_expected_loss_bps: 26.0 + credit_bump * 400.0,
                asset_pool_correlation: 0.30,
                crash_state_price_multiplier: 4.4 + credit_bump * 20.0,
                index_put_skew_wedge: 0.080 + vol * 0.05,
                tranche_attachment_point: 0.065,
            },
        );
        let dbg = ql_vol::evaluate_dew_becker_giglio_le_rodriguez_forward_variance_claim(
            &ql_vol::DewBeckerGiglioForwardVarianceSpec {
                spot_variance: 0.034 + vol * 0.02,
                long_run_variance: 0.038,
                realized_variance_shock_price: 1.40 + credit_bump * 5.0,
                forward_variance_news_price: 0.075,
                forward_horizon_months: 3.0,
            },
        );
        let gp = ql_xva::evaluate_garleanu_pedersen_margin_capm_csa_basis(
            &ql_xva::GarleanuPedersenMarginCapmBasisSpec {
                cash_asset_haircut: 0.26,
                csa_derivative_margin: 0.038,
                shadow_funding_cost_bps: 175.0 + credit_bump * 800.0,
                consumption_capm_beta: 0.72,
                market_risk_premium_bps: 500.0,
            },
        );
        let lr = ql_commodities::evaluate_litzenberger_rabinowitz_extraction_option_backwardation(
            &ql_commodities::LitzenbergerRabinowitzExtractionOptionSpec {
                spot_price: 72.0,
                marginal_extraction_cost: 45.0,
                risk_free_rate: rate.max(0.01),
                spot_volatility: 0.31 + vol * 0.1,
                maturity_years: 1.0,
            },
        );
        let bft = ql_fx::evaluate_backus_foresi_telmer_affine_fx_forward_anomaly(
            &ql_fx::BackusForesiTelmerAffineFxSpec {
                domestic_state_z1: 0.030 + rate * 0.1,
                foreign_state_z2: 0.046,
                domestic_kernel_vol_loading: 1.80,
                cross_kernel_vol_loading: 0.40,
                state_volatility_scale: 0.060 + credit_bump,
            },
        );
        let cjm = ql_exotics::evaluate_carr_jarrow_myneni_early_exercise_premium_decomposition(
            &ql_exotics::CarrJarrowMyneniEarlyExerciseSpec {
                spot_price: m.eq_spot.max(10.0),
                strike_price: (m.eq_spot * 1.04).max(12.0),
                risk_free_rate: rate.max(0.01),
                dividend_yield: 0.016,
                volatility: vol,
                maturity_years: 1.0,
            },
        );
        let lp = ql_portfolio::evaluate_lettau_pelger_risk_premium_pca_eigenvalue(
            &ql_portfolio::LettauPelgerRiskPremiumPcaSpec {
                factor_timeseries_variance: 0.016 + vol * 0.01,
                factor_mean_signal_norm_sq: 0.0042,
                rp_pca_penalty_gamma: 9.5 + credit_bump * 20.0,
                noise_eigenvalue_threshold: 0.022,
                aspect_ratio_n_over_t: 0.42,
            },
        );
        let gatheral = ql_portfolio::evaluate_gatheral_power_law_no_dynamic_arbitrage_impact(
            &ql_portfolio::GatheralPowerLawImpactSpec {
                metaorder_volume_fraction: 0.055,
                impact_concavity_delta: 0.53,
                resilience_decay_gamma: 0.50,
                daily_volatility: 0.020 + vol * 0.02,
                execution_horizon_fraction: 0.48,
            },
        );
        let mz = ql_dml::evaluate_mykland_zhang_block_local_spot_volatility_inference(
            &ql_dml::MyklandZhangBlockLocalVolSpec {
                block_spot_variance_mean: 0.036 + vol * 0.02,
                volatility_of_volatility: 0.40,
                block_tick_count_m: 24.0,
                total_sample_size_n: 1480.0,
                volatility_power_p: 2.8,
            },
        );
        let pap = ql_models::evaluate_papanikolaou_two_sector_investment_specific_sdf(
            &ql_models::PapanikolaouTwoSectorIstSdfSpec {
                ist_shock_volatility: 0.064 + credit_bump,
                neutral_productivity_volatility: 0.022,
                risk_aversion_gamma: 8.0 + vol,
                eis_psi: 0.33,
                investment_growth_option_beta: 0.46,
            },
        );
        duffee.observed_zero_yield_bps * 0.01
            + longstaff.callable_treasury_market_price * 0.01
            + cjs.catastrophe_tranche_fair_spread_bps * 0.01
            + dbg.forward_variance_swap_strike * 10.0
            + gp.margin_basis_spread_bps * 0.01
            + lr.equilibrium_futures_price * 0.01
            + bft.conditional_fx_risk_premium_bps * 0.01
            + cjm.american_put_price * 0.1
            + lp.rp_pca_boosted_eigenvalue * 10.0
            + gatheral.expected_implementation_shortfall_bps * 0.01
            + mz.bias_corrected_volatility_power * 10.0
            + pap.value_minus_growth_ist_premium_bps * 0.01
    }
    pub fn duffee_hidden_factor_term_premium_longstaff_callable_treasury_puzzle_coval_jurek_stafford_catastrophe_tranche_dew_becker_giglio_forward_variance_claim_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::duffee_hidden_factor_term_premium_longstaff_callable_treasury_puzzle_coval_jurek_stafford_catastrophe_tranche_dew_becker_giglio_forward_variance_claim_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn ahn_dittmar_gallant_quadratic_term_structure_dunn_mcconnell_gnma_mbs_prepayment_feldhutter_schaefer_credit_spread_myth_carr_wu_short_maturity_smile_tail_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
        let adg = ql_curves::evaluate_ahn_dittmar_gallant_quadratic_gaussian_term_structure(
            &ql_curves::AhnDittmarGallantQuadraticTermStructureSpec {
                floor_rate_alpha0: 0.011 + rate * 0.1,
                gaussian_state_x1: 0.16 + credit_bump * 2.0,
                gaussian_state_x2: 0.10,
                quadratic_matrix_psi: 0.80,
                mean_reversion_kappa_q: 0.32,
                maturity_years: 5.0,
            },
        );
        let dm = ql_fixed_income::evaluate_dunn_mcconnell_gnma_mbs_rational_prepayment(
            &ql_fixed_income::DunnMcconnellGnmaMbsPrepaymentSpec {
                mortgage_coupon_rate: 0.063,
                current_market_rate: 0.046 + rate * 0.2,
                long_run_rate_mean: 0.050,
                rate_volatility: 0.013 + vol * 0.01,
                mobility_prepayment_hazard: 0.056,
                remaining_maturity_years: 14.0,
            },
        );
        let fs = ql_credit::evaluate_feldhutter_schaefer_heterogeneous_black_cox_credit_spread(
            &ql_credit::FeldhutterSchaeferCreditSpreadSpec {
                mean_leverage_ratio: 0.32 + credit_bump * 2.0,
                mean_asset_volatility: 0.22 + vol * 0.05,
                cross_sectional_dd_dispersion: 0.58,
                asset_sharpe_ratio: 0.26,
                loss_given_default: 0.53,
                maturity_years: 5.0,
            },
        );
        let cw = ql_vol::evaluate_carr_wu_short_maturity_smile_tail_type(
            &ql_vol::CarrWuShortMaturitySmileTailSpec {
                continuous_diffusive_vol: 0.16 + vol * 0.05,
                jump_arrival_intensity: 1.10 + credit_bump * 5.0,
                mean_jump_size: -0.080,
                otm_log_moneyness: 0.09,
                short_maturity_years: 0.04,
            },
        );
        let bo = ql_xva::evaluate_brunnermeier_oehmke_maturity_rat_race_rollover_xva(
            &ql_xva::BrunnermeierOehmkeMaturityRatRaceXvaSpec {
                interim_signal_volatility: 0.24 + vol * 0.05,
                fire_sale_liquidation_discount: 0.30,
                short_term_debt_fraction: 0.62,
                baseline_long_term_spread_bps: 120.0 + credit_bump * 1000.0,
                rollover_fragility_intensity: 0.45,
            },
        );
        let ckt = ql_commodities::evaluate_carlson_khokher_titman_exhaustible_resource_equilibrium(
            &ql_commodities::CarlsonKhokherTitmanResourceSpec {
                demand_state_level: 76.0,
                unit_extraction_cost: 33.0,
                adjustment_cost_convexity: 0.42,
                reserve_depletion_rate: 0.035,
                demand_volatility: 0.26 + vol * 0.05,
            },
        );
        let bd = ql_fx::evaluate_bansal_dahlquist_state_dependent_uip_asymmetry(
            &ql_fx::BansalDahlquistStateDependentUipSpec {
                nominal_rate_differential_bps: 155.0 + rate * 200.0,
                foreign_inflation_rate: 0.022,
                institutional_development_score: 0.80,
                global_dollar_volatility: 0.10 + credit_bump,
                sovereign_risk_spread_bps: 42.0,
            },
        );
        let bdz = ql_exotics::evaluate_beaglehole_dybvig_zhou_extreme_bridge_barrier_option(
            &ql_exotics::BeagleholeDybvigZhouExtremeBridgeSpec {
                start_spot_price: m.eq_spot.max(10.0),
                end_spot_price: (m.eq_spot * 1.05).max(11.0),
                upper_barrier_level: (m.eq_spot * 1.15).max(13.0),
                strike_price: (m.eq_spot * 0.98).max(9.0),
                volatility: vol,
                step_horizon_years: 0.25,
            },
        );
        let ll = ql_portfolio::evaluate_liu_loewenstein_transaction_cost_no_trade_zone_allocation(
            &ql_portfolio::LiuLoewensteinTransactionCostNoTradeSpec {
                equity_excess_return: 0.064,
                return_volatility: 0.17 + vol * 0.05,
                risk_aversion_gamma: 3.3,
                proportional_transaction_cost: 0.011 + credit_bump * 0.1,
                expected_horizon_years: 5.0,
            },
        );
        let as_risk = ql_portfolio::evaluate_aumann_serrano_economic_riskiness_index(
            &ql_portfolio::AumannSerranoEconomicRiskinessSpec {
                expected_payoff_mu: 4.2,
                gaussian_payoff_volatility: 10.5 + vol * 2.0,
                tail_loss_probability: 0.055 + credit_bump,
                tail_loss_severity: 17.0,
            },
        );
        let lm = ql_dml::evaluate_lee_mykland_nonparametric_intraday_jump_test(
            &ql_dml::LeeMyklandIntradayJumpTestSpec {
                observed_abs_log_return: 0.0175 + credit_bump * 0.1,
                local_bipower_mean_product: 0.000013,
                sample_size_n: 1520.0,
                significance_alpha: 0.01,
            },
        );
        let bgn = ql_models::evaluate_berk_green_naik_endogenous_growth_option_sdf(
            &ql_models::BerkGreenNaikGrowthOptionSdfSpec {
                book_to_market_ratio: 0.64,
                interest_rate: rate.max(0.01),
                active_project_systematic_beta: 1.08,
                project_obsolescence_hazard: 0.10,
                pricing_kernel_volatility: 0.23 + vol * 0.05,
            },
        );
        adg.quadratic_zero_yield_bps * 0.01
            + dm.gnma_mbs_fair_price * 0.01
            + fs.heterogeneous_cohort_spread_bps * 0.01
            + cw.short_maturity_implied_vol
            + bo.total_rat_race_xva_spread_bps * 0.01
            + ckt.equilibrium_spot_price * 0.01
            + bd.expected_currency_excess_return_bps * 0.01
            + bdz.bridge_corrected_up_and_out_value * 0.1
            + ll.no_trade_zone_width
            + as_risk.aumann_serrano_riskiness_index * 0.01
            + lm.lee_mykland_l_statistic * 0.1
            + bgn.expected_firm_excess_return_bps * 0.01
    }
    pub fn ahn_dittmar_gallant_quadratic_term_structure_dunn_mcconnell_gnma_mbs_prepayment_feldhutter_schaefer_credit_spread_myth_carr_wu_short_maturity_smile_tail_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::ahn_dittmar_gallant_quadratic_term_structure_dunn_mcconnell_gnma_mbs_prepayment_feldhutter_schaefer_credit_spread_myth_carr_wu_short_maturity_smile_tail_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn bauer_hamilton_robust_bond_premia_lou_yan_zhang_treasury_auction_concession_giesecke_incomplete_info_cdo_todorov_jump_variance_risk_premium_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
        let bh = ql_curves::evaluate_bauer_hamilton_robust_spanning_bond_risk_premia(
            &ql_curves::BauerHamiltonRobustSpanningBondRiskPremiaConfig {
                yield_pc1_level: 0.040 + rate * 0.1,
                yield_pc2_slope: 0.016 + credit_bump * 0.5,
                yield_pc3_curvature: -0.003,
                macro_predictor_z: 0.60 + credit_bump * 2.0,
                pc1_persistence_rho: 0.95,
                sample_months: 240.0,
            },
        );
        let lyz = ql_fixed_income::evaluate_lou_yan_zhang_treasury_auction_supply_concession(
            &ql_fixed_income::LouYanZhangTreasuryAuctionSupplyConcessionConfig {
                auction_supply_shock_ratio: 1.30 + credit_bump * 4.0,
                dealer_risk_aversion: 3.1,
                capital_mobility_speed: 1.35,
                treasury_yield_volatility: 0.0082 + vol * 0.002,
                modified_duration_years: 8.2,
            },
        );
        let g_cdo = ql_credit::evaluate_giesecke_incomplete_information_correlated_default_cdo(
            &ql_credit::GieseckeIncompleteInformationCorrelatedDefaultCdoConfig {
                asset_volatility: 0.23 + vol * 0.05,
                random_barrier_rate_lambda: 1.75 + credit_bump * 10.0,
                observed_running_min_drawdown: -0.17,
                barrier_frailty_clayton_theta: 0.62,
                horizon_years: 1.0,
            },
        );
        let tod = ql_vol::evaluate_todorov_jump_driven_variance_risk_premium(
            &ql_vol::TodorovJumpDrivenVarianceRiskPremiumConfig {
                continuous_spot_variance: 0.021 + vol * 0.02,
                jump_intensity_state: 2.3 + credit_bump * 15.0,
                physical_mean_squared_jump: 0.0042,
                jump_fear_pricing_tilt: 0.82,
                jump_intensity_mean_reversion: 3.1,
                continuous_vrp_wedge: 0.26,
            },
        );
        let js = ql_xva::evaluate_johannes_sundaresan_costly_collateral_swap_basis(
            &ql_xva::JohannesSundaresanCostlyCollateralSwapBasisConfig {
                treasury_risk_free_rate: rate,
                collateral_opportunity_cost_spread: 0.0031 + credit_bump * 0.5,
                uncollateralized_bilateral_default_spread: 0.0017,
                swap_rate_volatility: 0.0092,
                collateral_swap_correlation: 0.40,
            },
        );
        let hir = ql_commodities::evaluate_hirshleifer_residual_risk_commodity_futures_equilibrium(
            &ql_commodities::HirshleiferResidualRiskCommodityFuturesEquilibriumConfig {
                expected_spot_price: 80.0,
                systematic_market_risk_premium: 0.024,
                net_producer_hedging_imbalance: 1.55 + credit_bump * 5.0,
                residual_idiosyncratic_variance: 0.062 + vol * 0.02,
                speculator_participation_cost: 0.017,
                speculator_risk_aversion: 2.1,
            },
        );
        let eng = ql_fx::evaluate_engel_short_long_run_real_exchange_rate_puzzle(
            &ql_fx::EngelShortLongRunRealExchangeRatePuzzleConfig {
                real_interest_rate_differential: 0.024 + rate * 0.1,
                interest_differential_persistence: 0.83,
                short_run_liquidity_risk_sensitivity: 0.70 + credit_bump * 5.0,
                risk_premium_reversal_decay: 0.36,
                real_rate_shock_variance: 0.0011,
            },
        );
        let bd_max = ql_exotics::evaluate_broadie_detemple_multi_asset_american_max_option(
            &ql_exotics::BroadieDetempleMultiAssetAmericanMaxOptionConfig {
                spot_asset_1: m.eq_spot.max(10.0),
                spot_asset_2: (m.eq_spot * 0.96).max(9.5),
                strike_price: (m.eq_spot * 0.98).max(9.8),
                risk_free_rate: rate.max(0.01),
                dividend_yield: 0.038,
                asset_volatility: vol,
                asset_correlation: 0.28,
                maturity_years: 1.0,
            },
        );
        let dmrs = ql_portfolio::evaluate_daniel_mota_rottke_santos_characteristic_hedged_factors(
            &ql_portfolio::DanielMotaRottkeSantosCharacteristicHedgedFactorsConfig {
                raw_characteristic_factor_return: 0.046,
                raw_characteristic_factor_variance: 0.014 + vol * 0.01,
                unpriced_hedge_portfolio_variance: 0.0082,
                factor_hedge_covariance: 0.0064,
                hedge_portfolio_expected_return: 0.0018,
            },
        );
        let bp_pred = ql_portfolio::evaluate_brunnermeier_pedersen_predatory_trading_execution(
            &ql_portfolio::BrunnermeierPedersenPredatoryTradingExecutionConfig {
                distressed_liquidation_size: 11.5 + credit_bump * 50.0,
                permanent_impact_lambda: 0.043,
                temporary_friction_eta: 0.011,
                arbitrageur_holding_cost: 0.14,
                number_of_predators: 2.0,
            },
        );
        let blt = ql_dml::evaluate_bollerslev_li_todorov_continuous_discontinuous_beta(
            &ql_dml::BollerslevLiTodorovContinuousDiscontinuousBetaConfig {
                truncated_continuous_covariation: 0.0175,
                truncated_continuous_market_variation: 0.0195,
                intraday_jump_covariation: 0.0105 + credit_bump * 0.1,
                intraday_market_jump_variation: 0.0072,
                continuous_beta_risk_price: 0.034,
                discontinuous_jump_beta_risk_price: 0.080,
            },
        );
        let gkp = ql_models::evaluate_garleanu_kogan_panageas_displacement_risk_sdf(
            &ql_models::GarleanuKoganPanageasDisplacementRiskSdfConfig {
                relative_risk_aversion: 4.3,
                cohort_arrival_rate_nu: 0.043,
                embodied_innovation_volatility: 0.155 + vol * 0.02,
                neutral_productivity_volatility: 0.034,
                growth_option_share: 0.53,
            },
        );
        bh.ten_year_robust_bias_corrected_return
            + lyz.auction_cycle_round_trip_return_bps * 0.01
            + g_cdo.short_maturity_incomplete_info_spread_bps * 0.01
            + tod.jump_component_vrp
            + js.ten_year_collateral_swap_spread_bps * 0.01
            + hir.one_year_equilibrium_futures_price * 0.01
            + eng.engel_horizon_sign_reversal_wedge * 0.1
            + bd_max.american_max_call_value * 0.01
            + dmrs.characteristic_hedged_sharpe_ratio * 0.1
            + bp_pred.predatory_distressed_liquidation_cost * 0.01
            + blt.total_two_beta_expected_return
            + gkp.displacement_value_minus_growth_spread
    }
    pub fn bauer_hamilton_robust_bond_premia_lou_yan_zhang_treasury_auction_concession_giesecke_incomplete_info_cdo_todorov_jump_variance_risk_premium_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::bauer_hamilton_robust_bond_premia_lou_yan_zhang_treasury_auction_concession_giesecke_incomplete_info_cdo_todorov_jump_variance_risk_premium_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn crump_eusepi_moench_survey_term_structure_chernov_dunn_longstaff_macro_prepayment_mbs_benzoni_collin_dufresne_goldstein_helwege_fragile_beliefs_buraschi_jackwerth_option_smile_spanning_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
        let cem = ql_curves::evaluate_crump_eusepi_moench_survey_anchored_term_structure(
            &ql_curves::CrumpEusepiMoenchSurveyAnchoredTermStructureConfig {
                survey_long_run_inflation_endpoint: 0.021 + rate * 0.05,
                survey_long_run_real_rate_endpoint: 0.010,
                cyclical_short_rate_gap: -0.007 + credit_bump * 0.5,
                cyclical_gap_mean_reversion: 0.40,
                survey_inflation_disagreement_vol: 0.013 + vol * 0.01,
            },
        );
        let cdl = ql_fixed_income::evaluate_chernov_dunn_longstaff_macro_prepayment_mbs(
            &ql_fixed_income::ChernovDunnLongstaffMacroPrepaymentMbsConfig {
                mortgage_coupon_rate: 0.058,
                refinancing_mortgage_rate: 0.046 + rate * 0.2,
                macro_housing_turnover_factor: 1.10,
                prepayment_risk_premium_lambda: 0.30 + credit_bump * 2.0,
                maturity_years: 12.0,
            },
        );
        let bcdgh =
            ql_credit::evaluate_benzoni_collin_dufresne_goldstein_helwege_fragile_beliefs_credit(
                &ql_credit::BenzoniCollinDufresneGoldsteinHelwegeFragileBeliefsConfig {
                    prior_bad_regime_probability: 0.11 + credit_bump * 2.0,
                    good_regime_hazard_lambda: 0.0075,
                    bad_regime_hazard_lambda: 0.062,
                    ambiguity_aversion_theta: 8.0,
                    loss_given_default: 0.58,
                },
            );
        let bj = ql_vol::evaluate_buraschi_jackwerth_option_smile_spanning_test(
            &ql_vol::BuraschiJackwerthOptionSmileSpanningTestConfig {
                atm_implied_volatility: 0.17 + vol * 0.1,
                spanned_local_vol_skew_slope: 0.20,
                unspanned_stochastic_vol_factor: 0.42 + credit_bump * 5.0,
                unspanned_smile_risk_price: 0.60,
                maturity_years: 0.25,
            },
        );
        let bhh = ql_xva::evaluate_biais_heider_hoerova_margin_incentive_xva(
            &ql_xva::BiaisHeiderHoerovaMarginIncentiveXvaConfig {
                moral_hazard_private_benefit: 1.7 + credit_bump * 10.0,
                risk_prevention_probability_gain: 0.115,
                default_state_derivative_exposure: 26.0,
                segregated_margin_opportunity_cost: 0.033 + rate * 0.1,
                counterparty_pledgeable_assets: 48.0,
            },
        );
        let kly = ql_commodities::evaluate_kogan_livdan_yaron_investment_constraint_oil_futures(
            &ql_commodities::KoganLivdanYaronInvestmentConstraintOilFuturesConfig {
                log_futures_basis_slope: -0.085 - credit_bump * 2.0,
                neutral_basis_center: 0.0,
                unconstrained_trough_volatility: 0.21,
                constraint_volatility_curvature: 1.40,
                demand_shock_persistence: 0.86,
            },
        );
        let jt = ql_fx::evaluate_jorda_taylor_feer_conditioned_fx_carry(
            &ql_fx::JordaTaylorFeerConditionedFxCarryConfig {
                nominal_interest_carry_spread: 0.040 + rate * 0.1,
                feer_real_overvaluation_gap: 0.13,
                feer_error_correction_speed: 0.36,
                fundamental_equilibrium_drift: 0.004,
                fx_return_volatility: 0.10 + vol * 0.05,
            },
        );
        let gob = ql_exotics::evaluate_gobet_killed_diffusion_barrier_bias_correction(
            &ql_exotics::GobetKilledDiffusionBarrierBiasCorrectionConfig {
                spot_price: m.eq_spot.max(10.0),
                upper_knockout_barrier: (m.eq_spot * 1.15).max(12.0),
                strike_price: (m.eq_spot * 0.98).max(9.5),
                boundary_local_volatility: vol,
                risk_free_rate: rate.max(0.01),
                maturity_years: 0.5,
                euler_time_steps: 50.0,
            },
        );
        let bl_tc =
            ql_portfolio::evaluate_balduzzi_lynch_predictability_transaction_cost_allocation(
                &ql_portfolio::BalduzziLynchPredictabilityTransactionCostAllocationConfig {
                    unconditional_excess_return: 0.058,
                    dividend_yield_predictor_state: 0.70 + credit_bump * 5.0,
                    predictor_return_loading: 0.022,
                    return_volatility: 0.155 + vol * 0.05,
                    proportional_transaction_cost: 0.0045,
                    relative_risk_aversion: 3.8,
                },
            );
        let fh = ql_portfolio::evaluate_foster_hart_operational_no_bankruptcy_riskiness(
            &ql_portfolio::FosterHartOperationalNoBankruptcyRiskinessConfig {
                upside_gain_amount: 136.0,
                upside_probability: 0.58,
                moderate_loss_amount: 43.0 + credit_bump * 100.0,
                moderate_loss_probability: 0.24,
                maximum_loss_amount: 98.0,
            },
        );
        let kl = ql_dml::evaluate_kalnina_linton_endogenous_diurnal_noise_tsrv(
            &ql_dml::KalninaLintonEndogenousDiurnalNoiseTsrvConfig {
                subsampled_slow_grid_rv: 0.00026 + credit_bump * 0.005,
                full_fast_grid_rv: 0.00140,
                endogenous_noise_correlation: -0.21,
                diurnal_noise_variance: 0.000016,
                sample_size_n: 4600.0,
                subgrid_exponent_delta: 0.71,
            },
        );
        let blb = ql_models::evaluate_belo_lin_bazdresch_labor_hiring_investment_sdf(
            &ql_models::BeloLinBazdreschLaborHiringInvestmentSdfConfig {
                net_labor_hiring_rate: 0.075,
                capital_investment_rate: 0.115,
                labor_adjustment_convexity: 2.7,
                capital_adjustment_convexity: 3.3,
                labor_operating_leverage: 0.43 + credit_bump * 2.0,
                productivity_risk_price: 0.092,
            },
        );
        (cem.ten_year_subjective_rate_expectation + cem.ten_year_survey_term_premium)
            + cdl.macro_kernel_mbs_price * 0.01
            + bcdgh.five_year_post_contagion_cds_spread_bps * 0.01
            + bj.gmm_spanning_rejection_j_stat * 0.01
            + bhh.incentive_compatible_margin_threshold * 0.01
            + kly.current_v_shaped_futures_volatility
            + jt.feer_conditioned_sharpe_ratio * 0.1
            + gob.uncorrected_euler_price * 0.1
            + bl_tc.ignoring_predictability_utility_cost_bps * 0.01
            + fh.foster_hart_critical_wealth_riskiness * 0.01
            + kl.kalnina_linton_robust_tsrv * 100.0
            + (blb.expected_equity_return + blb.low_minus_high_hiring_return_spread)
    }
    pub fn crump_eusepi_moench_survey_term_structure_chernov_dunn_longstaff_macro_prepayment_mbs_benzoni_collin_dufresne_goldstein_helwege_fragile_beliefs_buraschi_jackwerth_option_smile_spanning_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::crump_eusepi_moench_survey_term_structure_chernov_dunn_longstaff_macro_prepayment_mbs_benzoni_collin_dufresne_goldstein_helwege_fragile_beliefs_buraschi_jackwerth_option_smile_spanning_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn abrahams_adrian_crump_moench_yu_real_nominal_yield_stein_backdoor_equity_convertible_mortensen_correlated_affine_cdo_feunou_jahan_parvar_okou_downside_vrp_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
        let aacmy =
            ql_curves::evaluate_abrahams_adrian_crump_moench_yu_real_nominal_yield_decomposition(
                &ql_curves::AbrahamsAdrianCrumpMoenchYuRealNominalConfig {
                    ten_year_nominal_yield: 0.041 + rate * 0.1,
                    ten_year_observed_tips_yield: 0.018,
                    tips_illiquidity_factor: 0.0042 + credit_bump * 0.2,
                    long_run_inflation_anchor: 0.021,
                    cyclical_inflation_gap: 0.0035,
                    inflation_risk_premium_loading: 0.0032,
                },
            );
        let stein = ql_fixed_income::evaluate_stein_backdoor_equity_convertible_call_policy(
            &ql_fixed_income::SteinBackdoorEquityConvertibleConfig {
                face_value: 100.0,
                conversion_ratio: 1.04,
                initial_stock_price: m.eq_spot.max(50.0),
                seo_adverse_selection_discount: 12.0 + credit_bump * 50.0,
                financial_distress_cost: 17.5,
                downgrade_state_probability: 0.24 + credit_bump * 2.0,
            },
        );
        let mort = ql_credit::evaluate_mortensen_correlated_affine_intensity_cdo(
            &ql_credit::MortensenCorrelatedAffineIntensityCdoConfig {
                systemic_intensity_level: 0.011 + credit_bump * 0.5,
                idiosyncratic_intensity_level: 0.0095,
                systemic_factor_loading: 0.82,
                systemic_jump_arrival_rate: 0.24,
                systemic_jump_mean_size: 0.019,
                loss_given_default: 0.58,
            },
        );
        let fjpo = ql_vol::evaluate_feunou_jahan_parvar_okou_downside_variance_risk_premium(
            &ql_vol::FeunouJahanParvarOkouDownsideVrpConfig {
                risk_neutral_downside_variance: 0.025 + vol * 0.02,
                risk_neutral_upside_variance: 0.011,
                physical_expected_downside_semivariance: 0.013,
                physical_expected_upside_semivariance: 0.0115,
                downside_vrp_return_loading: 2.75,
            },
        );
        let agl = ql_xva::evaluate_arora_gandhi_longstaff_dealer_counterparty_cds_xva(
            &ql_xva::AroraGandhiLongstaffDealerCdsXvaConfig {
                reference_risk_free_cds_spread_bps: 160.0 + credit_bump * 1000.0,
                dealer_credit_spread_bps: 175.0 + credit_bump * 1500.0,
                csa_collateralization_fraction: 0.85,
                dealer_reference_wwr_correlation: 0.28,
                margin_period_of_risk_years: 0.04,
            },
        );
        let rdy = ql_commodities::evaluate_ready_oil_demand_supply_futures_decomposition(
            &ql_commodities::ReadyOilDemandSupplyFuturesConfig {
                total_oil_futures_innovation: 0.042 + credit_bump * 0.5,
                oil_producer_equity_return: 0.036,
                vix_discount_rate_innovation: -0.014,
                demand_producer_loading: 0.80,
                vix_uncertainty_loading: -0.44,
            },
        );
        let hm = ql_fx::evaluate_hassan_mano_multi_currency_forward_carry_decomposition(
            &ql_fx::HassanManoMultiCurrencyForwardCarryConfig {
                static_forward_premium_variance: 0.0017 + rate * 0.002,
                dynamic_dollar_forward_variance: 0.00048,
                dynamic_cross_currency_variance: 0.00038,
                static_carry_return_elasticity: 0.70,
                dynamic_forward_anomaly_elasticity: 1.45,
                dynamic_dollar_return_elasticity: 1.80,
            },
        );
        let wfv = ql_exotics::evaluate_windcliff_forsyth_vetzal_jump_diffusion_cliquet(
            &ql_exotics::WindcliffForsythVetzalJumpCliquetConfig {
                notional_principal: 100.0,
                local_cap_rate: 0.078,
                local_floor_rate: -0.038,
                global_floor_rate: 0.058,
                diffusive_volatility: vol,
                jump_arrival_intensity: 0.42 + credit_bump * 2.0,
                downward_jump_mean: 0.088,
            },
        );
        let dmnu =
            ql_portfolio::evaluate_demiguel_martin_utrera_nogales_uppal_characteristic_netting(
                &ql_portfolio::DeMiguelMartinUtreraNogalesUppalNettingConfig {
                    active_characteristic_count: 11.0,
                    trade_turnover_correlation: -0.04,
                    standalone_characteristic_turnover: 0.62 + credit_bump * 2.0,
                    proportional_transaction_cost: 0.0042,
                    gross_characteristic_premium: 0.082,
                    relative_risk_aversion: 3.4,
                },
            );
        let fhr = ql_portfolio::evaluate_foucault_hombert_rosu_news_speed_execution(
            &ql_portfolio::FoucaultHombertRosuNewsSpeedConfig {
                news_innovation_variance: 0.015 + credit_bump * 0.2,
                fundamental_residual_variance: 0.027,
                noise_trading_variance: 0.044,
                fundamental_decay_rate: 0.28,
                latency_advantage_factor: 0.82,
            },
        );
        let abm = ql_dml::evaluate_andersen_bollerslev_meddahi_rv_forecast_error_correction(
            &ql_dml::AndersenBollerslevMeddahiRvForecastConfig {
                raw_mincer_zarnowitz_r_squared: 0.36 + credit_bump * 0.5,
                realized_variance_sample_variance: 0.00040,
                mean_integrated_quarticity: 0.0045,
                sampling_interval_delta: 0.0120,
                mincer_zarnowitz_slope: 0.93,
            },
        );
        let acl = ql_models::evaluate_ai_croce_li_intangible_capital_growth_option_sdf(
            &ql_models::AiCroceLiIntangibleCapitalSdfConfig {
                tangible_assets_in_place_share: 0.60,
                long_run_productivity_volatility: 0.034 + credit_bump * 0.2,
                long_run_risk_market_price: 0.40,
                tangible_adjustment_convexity: 3.5,
                intangible_growth_option_hedge_elasticity: 0.52,
                short_run_productivity_risk_price: 0.082,
            },
        );
        (aacmy.liquidity_corrected_ten_year_breakeven + aacmy.ten_year_expected_inflation)
            + stein.callable_convertible_fair_value * 0.01
            + mort.mezzanine_tranche_spread_bps * 0.01
            + fjpo.downside_variance_risk_premium * 10.0
            + agl.transacted_cds_spread_bps * 0.01
            + rdy.predicted_stock_market_response * 10.0
            + hm.decomposed_portfolio_returns[3]
            + wfv.jump_diffusion_cliquet_price * 0.1
            + dmnu.netted_certainty_equivalent_utility * 10.0
            + fhr.fast_equilibrium_kyle_lambda
            + abm.corrected_latent_iv_r_squared
            + (acl.value_firm_expected_excess_return + acl.value_minus_growth_risk_premium)
    }
    pub fn abrahams_adrian_crump_moench_yu_real_nominal_yield_stein_backdoor_equity_convertible_mortensen_correlated_affine_cdo_feunou_jahan_parvar_okou_downside_vrp_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::abrahams_adrian_crump_moench_yu_real_nominal_yield_stein_backdoor_equity_convertible_mortensen_correlated_affine_cdo_feunou_jahan_parvar_okou_downside_vrp_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
}
