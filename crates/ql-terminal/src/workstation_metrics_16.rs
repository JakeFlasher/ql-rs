impl DeskWorkstation {
    pub fn schwarz_mind_the_gap_liquidity_credit_spread_chakraborty_yilmaz_adverse_selection_convertible_frey_backhaus_interacting_intensity_cdo_de_marco_hillairet_jacquier_atom_zero_smile_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
        let sch = ql_curves::evaluate_schwarz_mind_the_gap_liquidity_credit_spread(
            &ql_curves::SchwarzMindTheGapSpreadSpec {
                agency_sovereign_liquidity_bps: 34.0 + credit_bump * 600.0,
                interbank_order_book_spread_bps: 18.0 + credit_bump * 400.0,
                bank_tier_credit_differential_bps: 52.0 + credit_bump * 900.0,
                tenor_years: 0.50,
                liquidity_amplification_beta: 1.28,
            },
        );
        let cy = ql_fixed_income::evaluate_chakraborty_yilmaz_adverse_selection_convertible(
            &ql_fixed_income::ChakrabortyYilmazConvertibleSpec {
                conversion_equity_value: 124.0 - credit_bump * 200.0,
                contractual_call_price: 104.0,
                information_asymmetry_dispersion: 0.28 + credit_bump * 3.0,
                financial_distress_cost: 18.0 + credit_bump * 150.0,
                call_protection_horizon_years: 1.5,
            },
        );
        let fb = ql_credit::evaluate_frey_backhaus_interacting_intensity_cdo(
            &ql_credit::FreyBackhausInteractingCdoSpec {
                baseline_default_intensity: 0.018 + credit_bump * 0.6,
                contagion_interaction_alpha: 0.24 + credit_bump * 2.0,
                current_default_fraction: 0.04,
                tranche_attachment_point: 0.07,
                loss_given_default: 0.60,
            },
        );
        let dmhj = ql_vol::evaluate_de_marco_hillairet_jacquier_atom_zero_smile(
            &ql_vol::DeMarcoHillairetJacquierAtomSmileSpec {
                atom_at_zero_probability: 0.025 + credit_bump * 0.5,
                negative_log_moneyness_depth: 0.55,
                continuous_tail_density_exponent: 2.4,
                maturity_years: 1.0,
                diffusive_atm_volatility: vol,
            },
        );
        let cast = ql_xva::evaluate_castagna_asymmetric_funding_liquidity_value(
            &ql_xva::CastagnaFundingLiquidityXvaSpec {
                expected_positive_funding_bps: 420.0 + credit_bump * 2500.0,
                expected_negative_funding_bps: 310.0,
                bank_pure_funding_liquidity_bps: 46.0 + credit_bump * 600.0,
                bank_own_cds_spread_bps: 88.0 + credit_bump * 1000.0,
                funding_horizon_years: 3.6,
            },
        );
        let bak = ql_commodities::evaluate_baker_financialization_commodity_futures(
            &ql_commodities::BakerCommodityFinancializationSpec {
                producer_hedging_supply: 0.34,
                financial_investor_participation: 0.46 - credit_bump * 2.0,
                commodity_spot_volatility: 0.26 + credit_bump * 1.5,
                baseline_equity_correlation: 0.12,
                storage_carry_elasticity: 0.58,
            },
        );
        let cdcw = ql_fx::evaluate_cenedese_della_corte_wang_dealer_leverage_cip(
            &ql_fx::CenedeseDellaCorteWangDealerCipSpec {
                dealer_leverage_buffer_pct: 1.15 - credit_bump * 8.0,
                client_dollar_demand_imbalance: 1.65 + credit_bump * 15.0,
                quarter_end_window_dressing_intensity: 0.85,
                forward_maturity_years: 0.25,
                dealer_funding_spread_bps: 38.0 + credit_bump * 500.0,
            },
        );
        let ms = ql_exotics::evaluate_milevsky_salisbury_gmwb_withdrawal_guarantee(
            &ql_exotics::MilevskySalisburyGmwbSpec {
                guaranteed_withdrawal_rate: 0.07,
                subaccount_volatility: 0.20 + credit_bump * 1.5,
                risk_free_rate: rate.max(0.01),
                contractual_rider_fee_bps: 65.0,
                dynamic_lapse_efficiency: 0.35,
            },
        );
        let krs = ql_portfolio::evaluate_koijen_rodriguez_sbuelz_momentum_mean_reversion_allocation(
            &ql_portfolio::KoijenRodriguezSbuelzAllocationSpec {
                momentum_state_signal: 0.032 - credit_bump * 0.5,
                mean_reversion_valuation_signal: 0.048 + credit_bump * 0.8,
                equity_volatility: 0.16 + credit_bump * 1.0,
                relative_risk_aversion: 5.0,
                investment_horizon_years: 10.0,
            },
        );
        let par = ql_portfolio::evaluate_parlour_queue_depth_limit_order_game(
            &ql_portfolio::ParlourQueueLimitOrderSpec {
                own_side_queue_depth_lots: 14.0 + credit_bump * 60.0,
                opposite_side_queue_depth_lots: 9.5,
                half_tick_spread_bps: 4.2 + credit_bump * 40.0,
                order_arrival_intensity: 6.8,
                impatience_waiting_cost_bps: 0.45,
            },
        );
        let pat = ql_dml::evaluate_patton_imperfect_proxy_robust_volatility_loss(
            &ql_dml::PattonRobustVolatilityLossSpec {
                realized_variance_proxy: 142.0 + credit_bump * 1200.0,
                candidate_forecast_h1: 128.0,
                benchmark_forecast_h2: 165.0,
                patton_b_shape_parameter: -1.2,
                proxy_noise_variance_ratio: 0.35,
            },
        );
        let klvn = ql_models::evaluate_koijen_lustig_van_nieuwerburgh_bond_stock_cyclical_sdf(
            &ql_models::KoijenLustigVanNieuwerburghCyclicalSdfConfig {
                cochrane_piazzesi_bond_factor: 0.024 + credit_bump * 0.4,
                nominal_yield_level_factor: rate.max(0.01),
                value_cyclical_cashflow_beta: 2.15,
                macro_business_cycle_risk_price: 0.62 + credit_bump * 4.0,
                stock_bond_nominal_correlation: -0.34,
            },
        );
        sch.total_ibor_ois_spread_bps * 0.05
            + cy.equilibrium_convertible_value * 0.05
            + fb.interacting_tranche_spread_bps * 0.02
            + dmhj.atom_adjusted_otm_put_vol * 2.0
            + cast.net_shareholder_funding_cost_bps * 0.15
            + bak.financialization_hedging_cost_reduction_bps * 0.05
            + cdcw.dealer_quoted_cip_mispricing_bps * 0.05
            + ms.dynamic_bang_bang_fair_fee_bps * 0.03
            + krs.total_strategic_equity_weight * 1.0
            + par.optimal_order_choice_surplus_bps * 0.3
            + pat.qlike_over_mse_power_efficiency_ratio * 1.5
            + klvn.cyclical_value_premium_pct * 0.25
    }
    pub fn schwarz_mind_the_gap_liquidity_credit_spread_chakraborty_yilmaz_adverse_selection_convertible_frey_backhaus_interacting_intensity_cdo_de_marco_hillairet_jacquier_atom_zero_smile_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::schwarz_mind_the_gap_liquidity_credit_spread_chakraborty_yilmaz_adverse_selection_convertible_frey_backhaus_interacting_intensity_cdo_de_marco_hillairet_jacquier_atom_zero_smile_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn chun_survey_monetary_policy_term_structure_sarkar_callable_bond_refunding_probability_siriwardane_dealer_capital_cds_spread_demeterfi_derman_kamal_zou_varswap_strike_grid_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
        let chun = ql_curves::evaluate_chun_survey_monetary_policy_term_structure(
            &ql_curves::ChunSurveyMonetaryYieldSpec {
                baseline_short_rate: 0.015 + credit_bump * 0.5,
                survey_inflation_forecast: 0.024 + credit_bump * 0.8,
                survey_output_gap_forecast: 0.006,
                survey_fed_funds_forecast: rate.max(0.01),
                taylor_inflation_weight: 1.50,
                taylor_output_gap_weight: 0.50,
                policy_smoothing_inertia: 0.72,
                inflation_mean_reversion: 0.28,
                output_gap_mean_reversion: 0.55,
                policy_mean_reversion: 0.85,
                inflation_risk_price: 1.85 + credit_bump * 10.0,
                inflation_forecast_vol: 0.012,
                maturity: 5.0,
            },
        );
        let sarkar = ql_fixed_income::evaluate_sarkar_callable_bond_refunding_probability(
            &ql_fixed_income::SarkarCallableRefundingSpec {
                spot_short_rate: rate.max(0.01),
                coupon_rate: 0.068,
                call_price: 1.02,
                refunding_cost_rate: 0.012 + credit_bump * 0.2,
                corporate_tax_rate: 0.25,
                rate_drift: -0.015,
                rate_volatility: 0.18 + credit_bump * 1.5,
                bond_maturity: 12.0,
                refunding_horizon: 3.0,
            },
        );
        let siri = ql_credit::evaluate_siriwardane_dealer_capital_cds_spread(
            &ql_credit::SiriwardaneDealerCapitalCdsSpec {
                physical_hazard_rate: 0.018 + credit_bump * 0.8,
                recovery_rate: 0.40,
                net_protection_imbalance_ratio: 0.32 + credit_bump * 3.0,
                dealer_concentration_herfindahl: 0.22,
                dealer_capital_risk_aversion: 1.45,
                seller_capital_contraction_shock: 0.14 + credit_bump * 4.0,
                cds_spread_volatility: 0.42 + credit_bump * 2.0,
                option_strike_spread: 0.014,
                risk_free_rate: rate.max(0.01),
                option_expiry: 0.5,
                cds_tenor: 5.0,
            },
        );
        let ddkz = ql_vol::evaluate_demeterfi_derman_kamal_zou_varswap_strike_grid(
            &ql_vol::DemeterfiDermanVarswapGridSpec {
                forward_price: 100.0,
                atm_volatility: vol,
                linear_skew_slope: 0.45 + credit_bump * 4.0,
                relative_strike_spacing: 0.05,
                lower_cutoff_moneyness: 0.65,
                upper_cutoff_moneyness: 1.40,
                vol_of_vol: 0.55 + credit_bump * 3.0,
                maturity: 0.5,
            },
        );
        let bbm = ql_xva::evaluate_brigo_buescu_morini_closeout_convention_cva(
            &ql_xva::BrigoBuescuMoriniCloseoutSpec {
                risk_free_mtm_value: 0.025,
                exposure_volatility: 0.08 + credit_bump * 0.5,
                counterparty_hazard_rate: 0.028 + credit_bump * 1.2,
                institution_hazard_rate: 0.016 + credit_bump * 0.6,
                counterparty_recovery: 0.40,
                institution_recovery: 0.35,
                risk_free_rate: rate.max(0.01),
                maturity: 5.0,
            },
        );
        let shim = ql_commodities::evaluate_shimko_convenience_yield_spread_option(
            &ql_commodities::ShimkoConvenienceSpreadSpec {
                futures_leg1: 72.0,
                futures_leg2: 78.5 + credit_bump * 40.0,
                spread_strike: 4.0,
                spot_vol1: 0.28,
                spot_vol2: 0.31 + credit_bump * 1.5,
                convenience_vol1: 0.18,
                convenience_vol2: 0.22,
                convenience_mean_reversion: 1.40,
                cross_correlation: 0.82,
                spot_convenience_correlation: 0.45,
                risk_free_rate: rate.max(0.01),
                option_expiry: 0.5,
                remaining_futures_tenor: 0.5,
            },
        );
        let lmw = ql_fx::evaluate_lettau_maggiori_weber_downside_risk_fx_carry(
            &ql_fx::LettauMaggioriWeberDownsideFxSpec {
                interest_rate_differential: 0.052 + credit_bump * 0.5,
                expected_spot_change: -0.008,
                unconditional_market_beta: 0.24,
                conditional_downside_beta: 0.68 + credit_bump * 4.0,
                market_risk_price: 0.045,
                downside_beta_risk_price: 0.072 + credit_bump * 0.8,
                downside_fx_volatility: 0.115 + credit_bump * 0.6,
            },
        );
        let kwy = ql_exotics::evaluate_kwok_wu_yu_external_barrier_option(
            &ql_exotics::KwokWuYuExternalBarrierSpec {
                payoff_spot: 100.0,
                payoff_strike: 100.0,
                barrier_asset_spot: 100.0 - credit_bump * 150.0,
                external_lower_barrier: 82.0,
                payoff_volatility: vol,
                barrier_asset_volatility: 0.25 + credit_bump * 1.5,
                cross_asset_correlation: 0.55,
                risk_free_rate: rate.max(0.01),
                payoff_dividend_yield: 0.015,
                barrier_dividend_yield: 0.01,
                maturity: 1.0,
            },
        );
        let pr = ql_portfolio::evaluate_pflug_romisch_wasserstein_robust_risk(
            &ql_portfolio::PflugRomischWassersteinRiskSpec {
                portfolio_weights: [0.45, 0.35, 0.20],
                asset_expected_returns: [0.08, 0.06, 0.04],
                asset_volatilities: [vol, 0.14 + credit_bump, 0.09],
                equicorrelation: 0.35 + credit_bump * 3.0,
                tail_confidence_alpha: 0.95,
                normal_quantile_z: 1.6448536,
                wasserstein_radius: 0.012 + credit_bump * 0.3,
                dual_norm_regularization: 0.015,
            },
        );
        let hs = ql_portfolio::evaluate_huberman_stanzl_no_price_manipulation_impact(
            &ql_portfolio::HubermanStanzlNoManipulationSpec {
                order_quantity: 10.0,
                permanent_buy_slope: 0.042 + credit_bump * 0.5,
                permanent_sell_slope: 0.040 + credit_bump * 0.4,
                temporary_impact_slope: 0.085 + credit_bump * 0.8,
                volatility: vol,
                risk_aversion: 0.65,
                num_slices: 20.0,
                execution_horizon: 1.0,
            },
        );
        let med = ql_dml::evaluate_meddahi_eigenfunction_realized_volatility_noise(
            &ql_dml::MeddahiEigenfunctionRvSpec {
                mean_variance_a0: 0.04 + credit_bump * 0.4,
                first_eigenfunction_loading_a1: 0.028 + credit_bump * 0.3,
                second_eigenfunction_loading_a2: 0.012,
                eigenfunction_persistence_kappa: 0.14,
                sampling_frequency_m: 78.0,
                horizon_length: 1.0,
            },
        );
        let vbbk = ql_models::evaluate_van_binsbergen_brandt_koijen_short_dividend_strip_sdf(
            &ql_models::VanBinsbergenBrandtKoijenStripSdfConfig {
                index_spot: 1400.0,
                call_option_price: 92.0 - credit_bump * 200.0,
                put_option_price: 78.5 + credit_bump * 300.0,
                option_strike: 1400.0,
                risk_free_rate: rate.max(0.01),
                short_horizon_risk_premium: 0.095 + credit_bump * 1.5,
                long_horizon_risk_premium: 0.055 + credit_bump * 0.5,
                risk_premium_mean_reversion: 0.45,
                expected_dividend_growth: 0.022,
                strip_maturity: 1.5,
            },
        );
        chun.fitted_bond_yield_bps * 0.03
            + sarkar.callable_bond_fair_value_pct * 0.08
            + siri.payer_cds_option_value_bps * 0.12
            + ddkz.convexity_adjusted_vol_swap_pct * 0.35
            + bbm.replacement_closeout_bcva_bps * 0.08
            + shim.spread_call_option_price * 0.50
            + lmw.carry_to_downside_vol_ratio * 2.50
            + kwy.external_down_and_out_call_price * 0.40
            + pr.distributionally_robust_avar * 4.00
            + hs.manipulation_free_execution_cost * 0.80
            + med.optimal_iv_forecast_beta * 3.00
            + vbbk.implied_strip_yield_bps * 0.02
    }
    pub fn chun_survey_monetary_policy_term_structure_sarkar_callable_bond_refunding_probability_siriwardane_dealer_capital_cds_spread_demeterfi_derman_kamal_zou_varswap_strike_grid_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::chun_survey_monetary_policy_term_structure_sarkar_callable_bond_refunding_probability_siriwardane_dealer_capital_cds_spread_demeterfi_derman_kamal_zou_varswap_strike_grid_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn dubecq_monfort_renne_roussellet_quadratic_interbank_basis_mcconnell_schwartz_lyon_convertible_note_graziano_rogers_markov_cdo_tranche_figueroa_lopez_olafsson_short_time_levy_smile_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
        let dmrr = ql_curves::evaluate_dubecq_monfort_renne_roussellet_quadratic_interbank_basis(
            &ql_curves::DubecqMonfortQuadraticBasisSpec {
                credit_latent_state: 0.045 + credit_bump * 1.5,
                liquidity_latent_state: 0.055 + credit_bump * 2.0,
                cross_quadratic_interaction: 0.42,
                credit_mean_reversion: 0.65,
                liquidity_mean_reversion: 1.15,
                credit_state_vol: 0.018,
                liquidity_state_vol: 0.024,
                tenor_years: 0.5,
            },
        );
        let lyon = ql_fixed_income::evaluate_mcconnell_schwartz_lyon_convertible_note(
            &ql_fixed_income::McConnellSchwartzLyonSpec {
                stock_price: 42.0 - credit_bump * 150.0,
                conversion_ratio: 7.5,
                issue_price: 250.0,
                accreted_yield_rate: 0.06,
                put_horizon_years: 3.0,
                call_schedule_markup: 0.08,
                risk_free_rate: rate.max(0.01),
                credit_spread: 0.025 + credit_bump * 1.2,
                equity_volatility: vol,
                maturity_years: 10.0,
            },
        );
        let gr = ql_credit::evaluate_graziano_rogers_markov_cdo_tranche(
            &ql_credit::GrazianoRogersMarkovCdoSpec {
                calm_regime_intensity: 0.012 + credit_bump * 0.4,
                stressed_regime_intensity: 0.085 + credit_bump * 2.0,
                transition_rate_to_stressed: 0.25 + credit_bump * 3.0,
                transition_rate_to_calm: 0.85,
                initial_stressed_regime_prob: 0.18 + credit_bump * 4.0,
                attachment_point: 0.03,
                detachment_point: 0.07,
                loss_given_default: 0.60,
                risk_free_rate: rate.max(0.01),
                maturity_years: 5.0,
            },
        );
        let flo = ql_vol::evaluate_figueroa_lopez_olafsson_short_time_levy_smile(
            &ql_vol::FigueroaLopezOlafssonLevySmileSpec {
                spot_diffusive_vol: vol,
                levy_activity_index_y: 1.45,
                jump_intensity_scale: 0.032 + credit_bump * 0.5,
                jump_skew_asymmetry: -0.015 - credit_bump * 0.3,
                leverage_vol_of_vol: -0.28,
                log_moneyness: -0.06,
                maturity_years: 0.08,
            },
        );
        let bcs = ql_xva::evaluate_bichuch_capponi_sturm_arbitrage_free_xva_band(
            &ql_xva::BichuchCapponiSturmXvaBandSpec {
                clean_derivative_value: 0.04,
                exposure_volatility: 0.09 + credit_bump * 0.5,
                csa_collateral_fraction: 0.65,
                funding_borrowing_spread: 0.014 + credit_bump * 0.8,
                funding_lending_spread: 0.004,
                counterparty_lgd_hazard: 0.018 + credit_bump * 1.0,
                institution_lgd_hazard: 0.010,
                repo_hedge_spread: 0.003,
                maturity_years: 4.0,
            },
        );
        let ms_opt = ql_commodities::evaluate_miltersen_schwartz_convenience_futures_option(
            &ql_commodities::MiltersenSchwartzFuturesOptionSpec {
                futures_price: 82.0,
                option_strike: 80.0,
                spot_volatility: 0.30 + credit_bump * 1.5,
                convenience_yield_volatility: 0.22,
                interest_rate_volatility: 0.015,
                convenience_mean_reversion: 1.35,
                rate_mean_reversion: 0.45,
                corr_spot_convenience: 0.65,
                corr_spot_rate: 0.12,
                corr_convenience_rate: 0.18,
                discount_rate: rate.max(0.01),
                option_expiry: 0.5,
                futures_maturity: 1.0,
            },
        );
        let br = ql_fx::evaluate_bahaj_reis_central_bank_swap_line_cip_ceiling(
            &ql_fx::BahajReisSwapLineCipSpec {
                unconstrained_cip_deviation_bps: 85.0 + credit_bump * 1500.0,
                swap_line_penalty_spread_bps: 25.0,
                collateral_stigma_cost_bps: 12.0,
                auction_settlement_friction_bps: 6.0,
                dealer_arbitrage_elasticity: 1.8,
            },
        );
        let bal = ql_exotics::evaluate_ballotta_participating_cliquet_surplus_option(
            &ql_exotics::BallottaParticipatingCliquetSpec {
                initial_policy_reserve: 100.0,
                guaranteed_minimum_rate: 0.03,
                participation_rate: 0.85,
                reserve_smoothing_weight: 0.75,
                asset_diffusive_volatility: vol,
                jump_volatility: 0.09 + credit_bump * 0.5,
                risk_free_rate: rate.max(0.01),
                contract_years: 10.0,
            },
        );
        let shk = ql_portfolio::evaluate_shanken_errors_in_variables_beta_pricing(
            &ql_portfolio::ShankenErrorsInVariablesSpec {
                estimated_factor_premia: [0.0065 + credit_bump * 0.1, 0.0042],
                factor_variances: [0.0020 + credit_bump * 0.02, 0.0014],
                factor_correlation: 0.22,
                cross_sectional_beta_dispersion: 0.18,
                idiosyncratic_residual_variance: 0.0035 + credit_bump * 0.05,
                sample_size_t: 240.0,
            },
        );
        let ms_quote = ql_portfolio::evaluate_madhavan_smidt_specialist_inventory_quote_revision(
            &ql_portfolio::MadhavanSmidtInventoryQuoteSpec {
                signed_order_flow: 4.5,
                order_flow_surprise: 3.2,
                inventory_deviation: 6.0 + credit_bump * 80.0,
                fundamental_prior_variance: 0.08 + credit_bump * 1.0,
                signal_noise_variance: 0.12,
                inventory_risk_aversion: 0.35,
                order_processing_cost: 0.02,
            },
        );
        let kp = ql_dml::evaluate_kinnebrock_podolskij_bipower_clt_variance(
            &ql_dml::KinnebrockPodolskijBipowerCltSpec {
                first_power_exponent_r: 1.0,
                second_power_exponent_s: 1.0,
                realized_bipower_estimate: 0.038 + credit_bump * 0.5,
                integrated_quarticity: 0.0022 + credit_bump * 0.04,
                sample_size_n: 390.0,
            },
        );
        let sv = ql_models::evaluate_santos_veronesi_labor_income_share_sdf(
            &ql_models::SantosVeronesiLaborShareSdfConfig {
                labor_income_share: 0.82 - credit_bump * 2.0,
                steady_state_labor_share: 0.85,
                share_mean_reversion: 0.16,
                consumption_volatility: 0.022 + credit_bump * 0.3,
                share_volatility: 0.065,
                risk_aversion_gamma: 6.0,
                corr_consumption_dividend_share: 0.45,
            },
        );
        dmrr.term_ibor_ois_spread_bps * 0.15
            + lyon.lyon_fair_value * 0.03
            + gr.markov_tranche_spread_bps * 0.02
            + flo.expanded_implied_volatility * 5.00
            + bcs.seller_ask_xva_bps * 0.10
            + ms_opt.futures_call_option_price * 0.40
            + br.capped_equilibrium_cip_bps * 0.10
            + bal.total_participating_policy_value * 0.05
            + shk.shanken_adjusted_t_statistic * 1.20
            + ms_quote.effective_half_spread * 4.00
            + kp.confidence_interval_half_width * 20.0
            + sv.conditional_equity_premium_bps * 0.02
    }
    pub fn dubecq_monfort_renne_roussellet_quadratic_interbank_basis_mcconnell_schwartz_lyon_convertible_note_graziano_rogers_markov_cdo_tranche_figueroa_lopez_olafsson_short_time_levy_smile_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::dubecq_monfort_renne_roussellet_quadratic_interbank_basis_mcconnell_schwartz_lyon_convertible_note_graziano_rogers_markov_cdo_tranche_figueroa_lopez_olafsson_short_time_levy_smile_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn smith_taylor_policy_rule_term_structure_narayanan_lim_zero_coupon_call_provision_cao_yu_zhong_option_implied_cds_spread_little_pant_discrete_dividend_varswap_pde_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
        let st = ql_curves::evaluate_smith_taylor_policy_rule_term_structure(
            &ql_curves::SmithTaylorPolicyRuleYieldSpec {
                current_inflation: 0.028 + credit_bump * 0.8,
                current_output_gap: 0.008 - credit_bump * 0.4,
                policy_inflation_response: 1.65,
                policy_output_response: 0.55,
                macro_transmission_sensitivity: 0.35,
                baseline_inflation_persistence: 0.82,
                inflation_risk_price: 1.40 + credit_bump * 4.0,
                inflation_shock_vol: 0.014,
                maturity_years: 5.0,
            },
        );
        let nl = ql_fixed_income::evaluate_narayanan_lim_zero_coupon_call_provision(
            &ql_fixed_income::NarayananLimZeroCallableSpec {
                firm_asset_value: 145.0 - credit_bump * 300.0,
                bond_face_value: 100.0,
                call_redemption_price: 82.0,
                asset_volatility: 0.26 + credit_bump * 1.5,
                risk_free_rate: rate.max(0.01),
                rate_volatility: 0.018,
                agency_growth_benefit: 0.08,
                call_horizon_years: 3.0,
                maturity_years: 8.0,
            },
        );
        let cyz = ql_credit::evaluate_cao_yu_zhong_option_implied_cds_spread(
            &ql_credit::CaoYuZhongOptionImpliedCdsSpec {
                option_implied_atm_vol: 0.34 + credit_bump * 2.5,
                historical_realized_vol: 0.26 + credit_bump * 1.0,
                option_implied_put_skew: 0.08 + credit_bump * 1.5,
                firm_leverage_ratio: 0.48 + credit_bump * 2.0,
                loss_given_default: 0.60,
                cds_tenor_years: 5.0,
            },
        );
        let lp = ql_vol::evaluate_little_pant_discrete_dividend_varswap_pde(
            &ql_vol::LittlePantDiscreteDivVarswapSpec {
                spot_price: 100.0 - credit_bump * 200.0,
                diffusive_volatility: vol,
                discrete_cash_dividend: 3.5,
                ex_dividend_time: 0.25,
                risk_free_rate: rate.max(0.01),
                maturity_years: 0.5,
            },
        );
        let pz = ql_xva::evaluate_pykhtin_zhu_mpor_threshold_exposure_cva(
            &ql_xva::PykhtinZhuMporCvaSpec {
                portfolio_volatility: 0.12 + credit_bump * 0.8,
                collateral_threshold: 0.015,
                minimum_transfer_amount: 0.003,
                margin_period_of_risk_years: 0.04,
                counterparty_hazard_rate: 0.025 + credit_bump * 1.5,
                loss_given_default: 0.60,
                maturity_years: 5.0,
            },
        );
        let av = ql_commodities::evaluate_alexander_venkatramanan_compound_exchange_spread(
            &ql_commodities::AlexanderVenkatramananSpreadSpec {
                forward_asset1: 95.0,
                forward_asset2: 84.0,
                spread_strike: 8.0,
                volatility_asset1: 0.29 + credit_bump * 1.5,
                volatility_asset2: 0.25 + credit_bump * 1.2,
                correlation: 0.78,
                risk_free_rate: rate.max(0.01),
                maturity_years: 0.75,
            },
        );
        let cc = ql_fx::evaluate_campa_chang_target_zone_credibility_option(
            &ql_fx::CampaChangTargetZoneSpec {
                forward_exchange_rate: 1.12 + credit_bump * 0.5,
                upper_band_ceiling: 1.15,
                observed_outside_band_call: 0.018 + credit_bump * 0.4,
                outside_band_strike: 1.16,
                conditional_realignment_jump: 0.12 + credit_bump * 0.8,
                domestic_rate: rate.max(0.01),
                maturity_years: 0.5,
            },
        );
        let hkr = ql_exotics::evaluate_he_keirstead_rebholz_double_lookback_barrier(
            &ql_exotics::HeKeirsteadRebholzLookbackSpec {
                spot_price: 100.0,
                current_running_max: 106.0 + credit_bump * 150.0,
                current_running_min: 94.0 - credit_bump * 150.0,
                volatility: vol,
                risk_free_rate: rate.max(0.01),
                dividend_yield: 0.015,
                maturity_years: 1.0,
            },
        );
        let kus = ql_portfolio::evaluate_kusuoka_spectral_law_invariant_coherent_risk(
            &ql_portfolio::KusuokaSpectralRiskSpec {
                portfolio_expected_return: 0.065 - credit_bump * 0.5,
                portfolio_volatility: 0.16 + credit_bump * 1.2,
                portfolio_skewness: -0.45 - credit_bump * 4.0,
                weight_alpha_90: 0.25,
                weight_alpha_975: 0.45,
            },
        );
        let gh = ql_portfolio::evaluate_glosten_harris_asymmetric_spread_decomposition(
            &ql_portfolio::GlostenHarrisSpreadSpec {
                fixed_transitory_cost_c0: 0.035,
                size_transitory_slope_c1: 0.002,
                fixed_adverse_selection_z0: 0.015 + credit_bump * 0.3,
                size_adverse_selection_slope_z1: 0.006 + credit_bump * 0.1,
                trade_volume_lots: 10.0,
            },
        );
        let jpv = ql_dml::evaluate_jacod_podolskij_vetter_noisy_quadratic_variation(
            &ql_dml::JacodPodolskijVetterQvSpec {
                volatility_level: vol,
                noise_std_omega: 0.015 + credit_bump * 0.2,
                preaveraging_window_theta: 0.45,
                sample_size_n: 4000.0,
            },
        );
        let ver = ql_models::evaluate_veronesi_bayesian_regime_learning_sdf(
            &ql_models::VeronesiBayesianLearningSdfConfig {
                high_growth_posterior_prob: 0.78 - credit_bump * 3.0,
                high_state_growth_rate: 0.045,
                low_state_growth_rate: -0.010,
                dividend_signal_volatility: 0.035 + credit_bump * 0.4,
                regime_switching_intensity: 0.20,
                investor_risk_aversion: 4.5 + credit_bump * 15.0,
            },
        );
        st.policy_rule_bond_yield_bps * 0.05
            + nl.callable_zero_bond_value * 0.15
            + cyz.total_option_implied_cds_spread_bps * 0.04
            + lp.fair_volatility_strike_pct * 0.30
            + pz.collateralized_cva_bps * 0.15
            + av.spread_call_price * 0.50
            + cc.realignment_forward_premium_bps * 0.04
            + hkr.double_lookback_range_price * 0.25
            + kus.kusuoka_spectral_risk * 6.00
            + gh.total_effective_spread * 8.00
            + jpv.finite_sample_standard_error * 25.0
            + ver.learning_induced_equity_premium_bps * 0.03
    }
    pub fn smith_taylor_policy_rule_term_structure_narayanan_lim_zero_coupon_call_provision_cao_yu_zhong_option_implied_cds_spread_little_pant_discrete_dividend_varswap_pde_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::smith_taylor_policy_rule_term_structure_narayanan_lim_zero_coupon_call_provision_cao_yu_zhong_option_implied_cds_spread_little_pant_discrete_dividend_varswap_pde_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn jarrow_protter_liquidity_supply_term_structure_boudoukh_richardson_smith_whitelaw_mbs_convexity_density_glasserman_suchintabandid_correlation_copula_cdo_tranche_gobet_miri_asymptotic_time_dependent_heston_smile_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
        let jp = ql_curves::evaluate_jarrow_protter_liquidity_supply_term_structure(
            &ql_curves::JarrowProtterLiquidityCurveSpec {
                frictionless_zero_yield: rate.max(0.01),
                block_order_size: 2.5 + credit_bump * 30.0,
                linear_supply_slope: 0.0018 + credit_bump * 0.04,
                quadratic_supply_curvature: 0.0004,
                maturity_resiliency_decay: 0.25,
                maturity_years: 5.0,
            },
        );
        let brsw =
            ql_fixed_income::evaluate_boudoukh_richardson_smith_whitelaw_mbs_convexity_density(
                &ql_fixed_income::BoudoukhRichardsonMbsDensitySpec {
                    mortgage_coupon_rate: 0.058,
                    ten_year_yield_level: rate.max(0.01) + 0.01,
                    yield_curve_slope: 0.012 - credit_bump * 0.5,
                    level_volatility: 0.016 + credit_bump * 0.4,
                    slope_volatility: 0.011,
                    burnout_slope_sensitivity: 0.45,
                    effective_maturity_years: 7.0,
                },
            );
        let gs = ql_credit::evaluate_glasserman_suchintabandid_correlation_copula_cdo_tranche(
            &ql_credit::GlassermanSuchintabandidCdoSpec {
                marginal_default_prob: 0.085 + credit_bump * 2.0,
                asset_correlation: 0.24 + credit_bump * 3.0,
                systemic_factor_skewness: 0.45 + credit_bump * 5.0,
                attachment_point: 0.03,
                detachment_point: 0.07,
                loss_given_default: 0.60,
                maturity_years: 5.0,
            },
        );
        let gm = ql_vol::evaluate_gobet_miri_asymptotic_time_dependent_heston_smile(
            &ql_vol::GobetMiriTimeDependentHestonSpec {
                initial_variance: vol * vol,
                long_run_variance: 0.045 + credit_bump * 0.8,
                mean_reversion_speed: 1.8,
                initial_vol_of_vol: 0.35 + credit_bump * 2.0,
                vol_of_vol_time_slope: 0.08,
                spot_vol_correlation: -0.65,
                log_moneyness: -0.10,
                maturity_years: 1.0,
            },
        );
        let cf = ql_xva::evaluate_capponi_frei_dynamic_collateral_optimization_xva(
            &ql_xva::CapponiFreiCollateralXvaSpec {
                gross_notional_exposure: 0.14 + credit_bump * 1.5,
                compression_efficiency: 0.42,
                funding_spread_ois: 0.012 + credit_bump * 0.8,
                initial_margin_spread: 0.004,
                counterparty_lgd_intensity: 0.018 + credit_bump * 1.2,
                collateral_posting_convexity: 0.015,
                maturity_years: 4.0,
            },
        );
        let kw = ql_commodities::evaluate_kaldor_working_storage_curve_convenience_yield(
            &ql_commodities::KaldorWorkingStorageCurveSpec {
                spot_price: 78.0,
                normalized_inventory_ratio: 0.65 - credit_bump * 5.0,
                physical_storage_cost_rate: 0.035,
                scarcity_convenience_scale: 0.28 + credit_bump * 1.5,
                working_curve_steepness: 1.5,
                risk_free_rate: rate.max(0.01),
                maturity_years: 1.0,
            },
        );
        let kouri = ql_fx::evaluate_kouri_balance_of_payments_portfolio_exchange_rate(
            &ql_fx::KouriBalanceOfPaymentsFxSpec {
                net_foreign_asset_stock: 85.0 - credit_bump * 200.0,
                domestic_monetary_stock: 190.0,
                desired_foreign_portfolio_share: 0.35 + credit_bump * 2.0,
                trade_balance_elasticity: 0.65,
                current_account_shock: 0.04,
            },
        );
        let dk = ql_exotics::evaluate_detemple_kitapbayev_american_step_double_barrier(
            &ql_exotics::DetempleKitapbayevStepBarrierSpec {
                spot_price: 100.0,
                strike_price: 98.0,
                first_step_upper_barrier: 122.0,
                second_step_upper_barrier: 132.0,
                volatility: vol,
                risk_free_rate: rate.max(0.01),
                dividend_yield: 0.02,
                step_switch_time: 0.5,
                maturity_years: 1.0,
            },
        );
        let dz = ql_portfolio::evaluate_detemple_zapatero_habit_formation_portfolio_hedging(
            &ql_portfolio::DetempleZapateroHabitPortfolioSpec {
                current_consumption: 100.0 - credit_bump * 300.0,
                habit_stock_level: 72.0,
                utility_curvature_gamma: 2.0,
                habit_decay_rate: 0.35,
                habit_consumption_sensitivity: 0.15,
                market_sharpe_ratio: 0.42,
                market_volatility: vol,
            },
        );
        let stoll = ql_portfolio::evaluate_stoll_dealer_inventory_holding_cost_spread(
            &ql_portfolio::StollDealerInventorySpreadSpec {
                dealer_risk_aversion: 3.5 + credit_bump * 20.0,
                dealer_initial_wealth: 50.0,
                holding_period_return_variance: 0.008 + credit_bump * 0.2,
                transaction_dollar_size: 4.0,
                current_dollar_inventory: 2.5,
                adverse_order_cost_ratio: 0.0012,
            },
        );
        let gj = ql_dml::evaluate_gloter_jacod_diffusions_with_measurement_errors(
            &ql_dml::GloterJacodMeasurementErrorSpec {
                diffusion_volatility: vol,
                measurement_error_scale: 0.012 + credit_bump * 0.2,
                sample_size_n: 5000.0,
                horizon_t: 1.0,
            },
        );
        let kog = ql_models::evaluate_kogan_real_investment_irreversibility_production_sdf(
            &ql_models::KoganIrreversibleInvestmentSdfConfig {
                tobins_q_ratio: 1.05 - credit_bump * 4.0,
                upper_investment_trigger_q: 1.45,
                lower_irreversibility_boundary_q: 0.85,
                productivity_shock_volatility: 0.14 + credit_bump * 1.5,
                max_investment_capacity_rate: 0.18,
                risk_aversion_gamma: 4.5,
            },
        );
        jp.execution_supply_bond_price * 12.0
            + brsw.mbs_passthrough_price * 0.10
            + gs.fair_tranche_spread_bps * 0.02
            + gm.expanded_implied_volatility * 8.00
            + cf.optimized_total_xva_bps * 0.15
            + kw.equilibrium_futures_price * 0.15
            + kouri.long_run_stationary_exchange_rate * 5.00
            + dk.step_barrier_option_value * 0.40
            + dz.total_optimal_equity_weight * 10.0
            + stoll.dealer_ask_markup_bps * 0.25
            + gj.efficient_estimator_standard_error * 30.0
            + kog.conditional_equity_premium_bps * 0.01
    }
    pub fn jarrow_protter_liquidity_supply_term_structure_boudoukh_richardson_smith_whitelaw_mbs_convexity_density_glasserman_suchintabandid_correlation_copula_cdo_tranche_gobet_miri_asymptotic_time_dependent_heston_smile_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::jarrow_protter_liquidity_supply_term_structure_boudoukh_richardson_smith_whitelaw_mbs_convexity_density_glasserman_suchintabandid_correlation_copula_cdo_tranche_gobet_miri_asymptotic_time_dependent_heston_smile_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
}
