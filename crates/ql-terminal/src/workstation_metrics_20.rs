impl DeskWorkstation {
    pub fn poole_whitesell_corridor_reserve_demand_green_shoven_interest_rate_lock_in_mortgage_duration_chapovsky_rennie_tavares_stochastic_intensity_cdo_ren_madan_qian_calibrated_local_stochastic_vol_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.0425) + credit_bump;
        let vol = m.eq_vol.max(0.18) * (1.0 + credit_bump * 2.0);
        let pw = ql_curves::evaluate_poole_whitesell_corridor_reserve_demand(
            &ql_curves::PooleWhitesellCorridorReserveSpec {
                deposit_facility_rate_bps: rate * 10_000.0,
                lending_facility_rate_bps: rate * 10_000.0 + 50.0,
                aggregate_reserve_buffer: 18.0 - credit_bump * 100.0,
                payment_shock_volatility: 25.0 + credit_bump * 50.0,
                interbank_friction_wedge_bps: 6.0 + credit_bump * 20.0,
            },
        );
        let gs = ql_fixed_income::evaluate_green_shoven_interest_rate_lock_in_mortgage_duration(
            &ql_fixed_income::GreenShovenMortgageLockInSpec {
                contract_coupon_rate: 0.035,
                current_market_mortgage_rate: rate + 0.025,
                baseline_mobility_cpr: 0.11,
                lock_in_sensitivity_beta: 28.0,
                remaining_amortization_years: 22.0,
            },
        );
        let crt = ql_credit::evaluate_chapovsky_rennie_tavares_stochastic_intensity_cdo(
            &ql_credit::ChapovskyRennieTavaresCdoSpec {
                baseline_systemic_hazard_rate: 0.018 + credit_bump,
                systemic_intensity_volatility: 0.032 + credit_bump * 0.5,
                systemic_jump_arrival_rate: 0.08 + credit_bump,
                tranche_attachment_point: 0.03,
                tranche_detachment_point: 0.07,
            },
        );
        let rmq = ql_vol::evaluate_ren_madan_qian_calibrated_local_stochastic_vol(
            &ql_vol::RenMadanQianLocalStochVolSpec {
                dupire_local_volatility: vol,
                stochastic_volatility_state: 0.20,
                vol_of_vol_xi: 0.45 + credit_bump * 2.0,
                spot_vol_correlation: -0.65,
                log_moneyness_k: -0.10,
            },
        );
        let sb = ql_xva::evaluate_sorensen_bollier_swap_default_replacement_cva(
            &ql_xva::SorensenBollierSwapDefaultSpec {
                forward_par_swap_rate: rate,
                contract_swap_coupon: 0.040,
                swap_rate_volatility: 0.22 + credit_bump * 2.0,
                counterparty_hazard_rate: 0.016 + credit_bump,
                own_institution_hazard_rate: 0.009,
            },
        );
        let hhh = ql_commodities::evaluate_heinkel_howe_hughes_commodity_convenience_yield(
            &ql_commodities::HeinkelHoweHughesConvenienceSpec {
                spot_commodity_price: 78.0 + credit_bump * 50.0,
                marginal_production_cost: 74.0,
                demand_price_volatility: 0.30 + credit_bump * 2.0,
                inventory_to_consumption_ratio: 0.16,
                financing_and_storage_rate: rate + 0.02,
            },
        );
        let jr = ql_fx::evaluate_jeanne_rose_noise_trader_exchange_rate_regime(
            &ql_fx::JeanneRoseNoiseTraderFxSpec {
                fundamental_macro_volatility: 0.055,
                noise_sentiment_volatility: 0.085 + credit_bump * 2.0,
                noise_trader_entry_cost: 0.012,
                arbitrageur_risk_aversion: 3.2 + credit_bump * 10.0,
                interest_rate_differential: 0.022,
            },
        );
        let bh = ql_exotics::evaluate_ballotta_haberman_floating_ratchet_annuity_cliquet(
            &ql_exotics::BallottaHabermanAnnuityCliquetSpec {
                guaranteed_conversion_rate: 0.090,
                annual_cliquet_floor_rate: 0.025,
                reference_portfolio_volatility: vol,
                bond_yield_volatility: 0.014 + credit_bump * 0.2,
                prevailing_annuity_yield: rate,
            },
        );
        let hl = ql_portfolio::evaluate_heaton_lucas_background_income_risk_portfolio_choice(
            &ql_portfolio::HeatonLucasBackgroundRiskConfig {
                equity_excess_return: 0.065,
                equity_volatility: vol,
                background_income_volatility: 0.24 + credit_bump * 2.0,
                income_equity_correlation: 0.35 + credit_bump,
                background_income_wealth_share: 0.45,
            },
        );
        let sep = ql_portfolio::evaluate_seppi_upstairs_block_market_equilibrium_price_impact(
            &ql_portfolio::SeppiUpstairsBlockEquilibriumConfig {
                block_order_size_lots: 12.0 + credit_bump * 20.0,
                fundamental_volatility_bps: 85.0 + credit_bump * 200.0,
                upstairs_reputation_penalty_bps: 28.0,
                dealer_inventory_cost_bps_per_lot: 1.8,
                downstairs_kyle_lambda_bps_per_lot: 4.2 + credit_bump * 10.0,
            },
        );
        let gm = ql_dml::evaluate_gobbi_mancini_semimartingale_jump_truncation_covariation(
            &ql_dml::GobbiManciniJumpCovariationConfig {
                total_realized_quadratic_covariation: 0.028 + credit_bump * 0.5,
                asset_one_diffusive_volatility: vol,
                asset_two_diffusive_volatility: 0.22,
                diffusive_brownian_correlation: 0.52,
                truncation_threshold_multiplier: 3.5,
            },
        );
        let cm = ql_models::evaluate_campbell_mankiw_rule_of_thumb_consumption_sdf(
            &ql_models::CampbellMankiwRuleOfThumbConfig {
                rule_of_thumb_income_share_lambda: 0.48 + credit_bump * 2.0,
                expected_income_growth: 0.022,
                optimizer_intertemporal_elasticity: 0.45,
                disposable_income_volatility: 0.026 + credit_bump * 0.5,
                optimizer_risk_aversion_gamma: 6.5,
            },
        );
        pw.equilibrium_overnight_rate_bps * 0.05
            + gs.seasoned_pool_fair_value_pct * 0.15
            + crt.fair_tranche_spread_bps * 0.04
            + rmq.calibrated_lsv_implied_volatility * 25.0
            + sb.bilateral_net_swap_cva_bps * 0.35
            + hhh.equilibrium_one_year_futures_price * 0.18
            + jr.noise_trader_uip_risk_premium_bps * 0.06
            + bh.total_gao_liability_reserve_pct * 0.08
            + hl.optimal_heaton_lucas_equity_weight * 12.0
            + sep.total_upstairs_block_discount_bps * 0.40
            + gm.co_jump_covariation_share * 15.0
            + cm.campbell_mankiw_equity_premium_bps * 0.03
    }
    pub fn poole_whitesell_corridor_reserve_demand_green_shoven_interest_rate_lock_in_mortgage_duration_chapovsky_rennie_tavares_stochastic_intensity_cdo_ren_madan_qian_calibrated_local_stochastic_vol_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::poole_whitesell_corridor_reserve_demand_green_shoven_interest_rate_lock_in_mortgage_duration_chapovsky_rennie_tavares_stochastic_intensity_cdo_ren_madan_qian_calibrated_local_stochastic_vol_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn bernanke_reinhart_sack_monetary_policy_alternatives_yield_choi_getmansky_tookes_convertible_arbitrage_liquidity_das_hanouna_sarin_accounting_transparency_cds_spread_howison_rafailidis_rasmussen_volatility_derivatives_pde_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.032) + credit_bump;
        let vol = m.eq_vol.max(0.18) * (1.0 + credit_bump * 2.0);
        let brs = ql_curves::evaluate_bernanke_reinhart_sack_monetary_policy_alternatives_yield(
            &ql_curves::BernankeReinhartSackPolicyYieldSpec {
                zlb_forward_guidance_horizon_years: 2.2,
                unconstrained_natural_rate: rate,
                lsap_duration_extraction_share: 0.24 + credit_bump,
                bond_yield_volatility: 0.011 + credit_bump * 0.2,
                target_bond_maturity_years: 10.0,
            },
        );
        let cgt = ql_fixed_income::evaluate_choi_getmansky_tookes_convertible_arbitrage_liquidity(
            &ql_fixed_income::ChoiGetmanskyTookesConvertibleLiquiditySpec {
                convertible_issue_to_equity_cap: 0.08,
                arbitrageur_participation_share: 0.72,
                initial_conversion_delta: 0.58,
                underlying_stock_volatility: vol + 0.14,
                baseline_stock_illiquidity_bps: 18.0 + credit_bump * 40.0,
            },
        );
        let dhs = ql_credit::evaluate_das_hanouna_sarin_accounting_transparency_cds_spread(
            &ql_credit::DasHanounaSarinHybridCdsSpec {
                market_distance_to_default: 2.8 - credit_bump * 5.0,
                accounting_health_z_score: 1.65,
                accounting_opacity_index: 0.14 + credit_bump,
                firm_leverage_ratio: 0.44 + credit_bump,
                systemic_risk_premium_multiplier: 1.25 + credit_bump * 2.0,
            },
        );
        let hrr = ql_vol::evaluate_howison_rafailidis_rasmussen_volatility_derivatives_pde(
            &ql_vol::HowisonRafailidisRasmussenVolDerivSpec {
                initial_instantaneous_volatility: vol,
                long_run_mean_volatility: 0.23,
                volatility_mean_reversion_speed: 2.2,
                volatility_of_volatility: 0.36 + credit_bump * 2.0,
                discrete_sampling_interval_years: 0.004,
            },
        );
        let lm = ql_xva::evaluate_li_mercurio_jumping_with_default_wrong_way_cva(
            &ql_xva::LiMercurioJumpAtDefaultWwrSpec {
                baseline_pre_default_epe: 14.0 + credit_bump * 25.0,
                jump_at_default_proportion: 0.38 + credit_bump,
                pre_default_hazard_rate: 0.022 + credit_bump,
                diffusive_exposure_credit_correlation: 0.42,
                loss_given_default: 0.60,
            },
        );
        let cf = ql_commodities::evaluate_caldana_fusai_characteristic_function_spread_option(
            &ql_commodities::CaldanaFusaiSpreadOptionSpec {
                forward_price_leg_one: 64.0 + credit_bump * 30.0,
                forward_price_leg_two: 48.0,
                spread_strike_price: 12.0,
                volatility_leg_one: 0.32 + credit_bump,
                volatility_leg_two: 0.28,
                cross_leg_correlation: 0.68,
            },
        );
        let fr = ql_fx::evaluate_froot_ramadorai_institutional_cross_border_fx_flow(
            &ql_fx::FrootRamadoraiInstitutionalFxFlowSpec {
                standardized_institutional_flow: 1.45 + credit_bump * 10.0,
                real_interest_rate_differential_shock: 0.012 + credit_bump,
                flow_price_pressure_lambda_bps: 42.0,
                expected_return_decay_speed: 0.38,
            },
        );
        let gob = ql_exotics::evaluate_gobet_euler_scheme_killed_diffusion_barrier(
            &ql_exotics::GobetKilledDiffusionBarrierSpec {
                spot_price: 100.0,
                upper_knockout_barrier: 116.0,
                strike_price: 98.0,
                barrier_diffusion_volatility: vol,
                euler_time_step_years: 0.02,
            },
        );
        let cpv = ql_portfolio::evaluate_campbell_polk_vuolteenaho_growth_or_glamour_beta(
            &ql_portfolio::CampbellPolkVuolteenahoFundamentalBetaConfig {
                firm_cash_flow_news_beta: 0.42 + credit_bump * 2.0,
                firm_discount_rate_news_beta: 0.78,
                book_to_market_ratio: 0.85,
                icapm_risk_aversion_gamma: 6.5,
                aggregate_market_variance: 0.025 + credit_bump * 0.5,
            },
        );
        let bw = ql_portfolio::evaluate_barclay_warner_stealth_trading_medium_lot_concentration(
            &ql_portfolio::BarclayWarnerStealthTradingConfig {
                private_information_intensity: 1.35 + credit_bump * 5.0,
                small_lot_fixed_ticket_cost_bps: 14.0,
                large_block_detection_penalty_bps: 32.0 + credit_bump * 50.0,
                medium_size_trade_count_share: 0.38,
            },
        );
        let bnsw = ql_dml::evaluate_barndorff_nielsen_shephard_winkel_levy_multipower_variation(
            &ql_dml::BarndorffNielsenShephardWinkelMpvConfig {
                integrated_diffusive_variance: 0.032 + credit_bump * 0.5,
                integrated_quarticity: 0.0014,
                blumenthal_getoor_jump_index: 0.85,
                max_adjacent_power_order: 0.50,
                intraday_sampling_frequency: 78.0,
            },
        );
        let abel = ql_models::evaluate_abel_catching_up_with_the_joneses_habit_sdf(
            &ql_models::AbelCatchingUpWithTheJonesesConfig {
                relative_risk_aversion_alpha: 6.0,
                external_habit_benchmark_gamma: 0.85,
                mean_consumption_growth: 0.018,
                consumption_growth_volatility: 0.024 + credit_bump * 0.5,
                subjective_discount_beta: 0.985,
            },
        );
        brs.total_policy_yield_compression_bps * 0.15
            + cgt.post_issuance_stock_illiquidity_bps * 0.60
            + dhs.hybrid_model_cds_spread_bps * 0.06
            + hrr.fair_volatility_swap_strike * 30.0
            + lm.total_jumping_with_default_cva * 1.50
            + cf.caldana_fusai_lower_bound_call * 0.50
            + fr.long_horizon_post_reversal_return_bps * 0.08
            + gob.naive_euler_barrier_call * 0.45
            + cpv.two_beta_icapm_premium_bps * 0.03
            + bw.medium_lot_disproportionate_impact_ratio * 8.00
            + bnsw.realized_multipower_variation * 60.0
            + abel.abel_habit_equity_premium_bps * 0.03
    }
    pub fn bernanke_reinhart_sack_monetary_policy_alternatives_yield_choi_getmansky_tookes_convertible_arbitrage_liquidity_das_hanouna_sarin_accounting_transparency_cds_spread_howison_rafailidis_rasmussen_volatility_derivatives_pde_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::bernanke_reinhart_sack_monetary_policy_alternatives_yield_choi_getmansky_tookes_convertible_arbitrage_liquidity_das_hanouna_sarin_accounting_transparency_cds_spread_howison_rafailidis_rasmussen_volatility_derivatives_pde_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn carpenter_demiralp_liquidity_effect_reserve_balances_titman_torous_commercial_mortgage_contingent_claims_finger_one_factor_creditmetrics_cdo_granularity_antonov_konikov_spector_free_boundary_sabr_smile_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate_bps =
            m.ois_quotes.first().copied().unwrap_or(0.045) * 10_000.0 + credit_bump * 10_000.0;
        let vol = m.eq_vol.max(0.18) * (1.0 + credit_bump * 2.0);
        let cd = ql_curves::evaluate_carpenter_demiralp_liquidity_effect_reserve_balances(
            &ql_curves::CarpenterDemiralpLiquidityEffectSpec {
                target_fed_funds_rate_bps: rate_bps,
                unanticipated_reserve_shock: -3.5 - credit_bump * 40.0,
                baseline_reserve_balance: 22.0,
                maintenance_period_day_weight: 1.35 + credit_bump * 4.0,
                large_bank_clearing_share: 0.62,
            },
        );
        let tt = ql_fixed_income::evaluate_titman_torous_commercial_mortgage_contingent_claims(
            &ql_fixed_income::TitmanTorousCommercialMortgageSpec {
                commercial_property_ltv: 0.72 + credit_bump * 2.0,
                property_asset_volatility: 0.17 + credit_bump,
                net_operating_income_yield: 0.065,
                interest_rate_volatility: 0.014 + credit_bump * 0.2,
                remaining_balloon_maturity_years: 7.0,
            },
        );
        let fin = ql_credit::evaluate_finger_one_factor_creditmetrics_cdo_granularity(
            &ql_credit::FingerCreditMetricsGranularityCdoSpec {
                obligor_default_probability: 0.042 + credit_bump,
                asset_factor_correlation: 0.24 + credit_bump * 2.0,
                effective_obligor_count: 125.0,
                senior_tranche_attachment: 0.10,
                loss_given_default: 0.60,
            },
        );
        let aks = ql_vol::evaluate_antonov_konikov_spector_free_boundary_sabr_smile(
            &ql_vol::AntonovKonikovSpectorFreeSabrSpec {
                forward_rate: 0.008 + credit_bump,
                strike_rate: -0.002,
                initial_sabr_alpha: 0.012 + credit_bump * 0.5,
                cev_backbone_beta: 0.25,
                vol_of_vol_nu: 0.45 + credit_bump * 2.0,
                rate_vol_correlation_rho: -0.35,
            },
        );
        let jy = ql_xva::evaluate_jarrow_yu_primary_secondary_contagion_counterparty_cva(
            &ql_xva::JarrowYuPrimarySecondaryContagionSpec {
                primary_firm_hazard_rate: 0.025 + credit_bump,
                secondary_firm_baseline_hazard: 0.018 + credit_bump,
                contagion_hazard_jump: 0.065 + credit_bump * 2.0,
                contract_maturity_years: 5.0,
                reference_exposure: 20.0,
            },
        );
        let kolb = ql_commodities::evaluate_kolb_is_normal_backwardation_normal_commodity_futures(
            &ql_commodities::KolbBackwardationTestSpec {
                net_short_hedging_imbalance: 0.22 + credit_bump * 2.0,
                storage_difficulty_index: 0.65,
                cost_of_carry_rate: 0.068 + credit_bump,
                sample_return_standard_error: 0.025,
                spot_commodity_price: 85.0,
            },
        );
        let mgr = ql_fx::evaluate_mancini_griffoli_ranaldo_excess_liquidity_fx_swap_cip(
            &ql_fx::ManciniGriffoliRanaldoCipSpec {
                usd_libor_ois_spread_bps: 45.0 + credit_bump * 1_500.0,
                foreign_ibor_ois_spread_bps: 28.0 + credit_bump * 800.0,
                repo_funding_scarcity_bps: 32.0 + credit_bump * 1_200.0,
                central_bank_swap_line_relief: 0.35,
                fx_spot_volatility: 0.14 + credit_bump,
            },
        );
        let hlps =
            ql_exotics::evaluate_haastrecht_lord_pelsser_schrager_stochastic_rate_vol_cliquet(
                &ql_exotics::HaastrechtLordPelsserSchragerCliquetSpec {
                    initial_equity_volatility: vol,
                    schobel_zhu_vol_of_vol: 0.32 + credit_bump * 2.0,
                    hull_white_rate_volatility: 0.013 + credit_bump * 0.2,
                    equity_rate_correlation: 0.28,
                    equity_vol_correlation: -0.62,
                    periodic_ratchet_cap: 0.09,
                },
            );
        let vic = ql_portfolio::evaluate_viceira_labor_income_retirement_portfolio_choice(
            &ql_portfolio::ViceiraLaborIncomeRetirementConfig {
                equity_risk_premium: 0.062 + credit_bump,
                equity_volatility: vol,
                labor_income_shock_volatility: 0.10 + credit_bump,
                labor_stock_correlation: 0.25,
                retirement_hazard_probability: 0.04,
            },
        );
        let saar = ql_portfolio::evaluate_saar_institutional_order_flow_search_price_impact(
            &ql_portfolio::SaarBlockImpactAsymmetryConfig {
                block_trade_size: 5.0 + credit_bump * 20.0,
                favorable_signal_prior_prob: 0.24,
                institutional_holding_fraction: 0.12,
                prior_price_run_up_index: 0.15,
            },
        );
        let mz = ql_dml::evaluate_mykland_zhang_econometrics_of_high_frequency_data_anova(
            &ql_dml::MyklandZhangDiffusionAnovaConfig {
                dependent_realized_quadratic_variation: 0.042 + credit_bump * 0.5,
                regressor_realized_quadratic_variation: 0.028,
                realized_quadratic_covariation: 0.026,
                local_beta_variation_volatility: 0.18 + credit_bump,
                block_window_size_k: 26.0,
            },
        );
        let gali =
            ql_models::evaluate_gali_keeping_up_with_the_joneses_consumption_externalities_sdf(
                &ql_models::GaliKeepingUpWithTheJonesesConfig {
                    individual_risk_aversion_sigma: 5.5,
                    consumption_externality_gamma: 0.45,
                    mean_consumption_growth: 0.019,
                    consumption_growth_volatility: 0.022 + credit_bump * 0.5,
                    equity_dividend_volatility: 0.14 + credit_bump,
                },
            );
        cd.realized_fed_funds_rate_bps * 0.04
            + tt.total_commercial_mortgage_spread_bps * 0.08
            + fin.granularity_adjusted_senior_spread_bps * 0.15
            + aks.bachelier_payer_option_price_bps * 0.12
            + jy.jarrow_yu_contagion_cva * 2.50
            + kolb.equilibrium_futures_price * 0.18
            + mgr.total_libor_cip_deviation_bps * 0.30
            + hlps.szhw_cliquet_fair_value_pct * 0.40
            + vic.employed_investor_optimal_equity_weight * 15.0
            + saar.buy_minus_sell_asymmetry_wedge_bps * 1.20
            + mz.residual_orthogonal_quadratic_variation * 80.0
            + gali.equilibrium_risk_free_rate_bps * 0.04
    }
    pub fn carpenter_demiralp_liquidity_effect_reserve_balances_titman_torous_commercial_mortgage_contingent_claims_finger_one_factor_creditmetrics_cdo_granularity_antonov_konikov_spector_free_boundary_sabr_smile_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::carpenter_demiralp_liquidity_effect_reserve_balances_titman_torous_commercial_mortgage_contingent_claims_finger_one_factor_creditmetrics_cdo_granularity_antonov_konikov_spector_free_boundary_sabr_smile_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn kuttner_monetary_policy_surprises_bill_bond_yield_bliss_ronn_callable_treasury_implied_volatility_spread_nashikkar_subrahmanyam_mahanti_latent_liquidity_cds_basis_swishchuk_markov_modulated_stochastic_vol_variance_swap_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.045) + credit_bump;
        let vol = m.eq_vol.max(0.18) * (1.0 + credit_bump * 2.0);
        let kut = ql_curves::evaluate_kuttner_monetary_policy_surprises_bill_bond_yield(
            &ql_curves::KuttnerMonetarySurpriseYieldSpec {
                raw_target_rate_change_bps: 25.0 + credit_bump * 400.0,
                spot_month_futures_change_bps: 8.5 + credit_bump * 200.0,
                month_elapsed_day_fraction: 0.50,
                policy_persistence_factor: 0.82,
                bond_maturity_years: 5.0,
            },
        );
        let br = ql_fixed_income::evaluate_bliss_ronn_callable_treasury_implied_volatility_spread(
            &ql_fixed_income::BlissRonnCallableTreasurySpec {
                forward_tail_par_yield: rate,
                callable_bond_coupon_rate: 0.060,
                time_to_first_call_years: 3.5,
                forward_yield_volatility: 0.16 + credit_bump * 2.0,
                tail_annuity_duration: 4.35,
            },
        );
        let nsm = ql_credit::evaluate_nashikkar_subrahmanyam_mahanti_latent_liquidity_cds_basis(
            &ql_credit::NashikkarSubrahmanyamMahantiCdsBasisSpec {
                latent_bond_liquidity_score: 0.34 - credit_bump * 4.0,
                bond_short_borrowing_cost_bps: 42.0 + credit_bump * 800.0,
                cds_bid_ask_spread_bps: 14.0 + credit_bump * 300.0,
                arbitrageur_funding_spread_bps: 55.0 + credit_bump * 1_000.0,
                reference_cds_spread_bps: 165.0 + credit_bump * 3_000.0,
            },
        );
        let swi = ql_vol::evaluate_swishchuk_markov_modulated_stochastic_vol_variance_swap(
            &ql_vol::SwishchukMarkovModulatedVarswapSpec {
                initial_instantaneous_variance: vol * vol,
                calm_regime_long_run_variance: 0.032,
                stressed_regime_long_run_variance: 0.095 + credit_bump * 2.0,
                calm_to_stressed_transition_rate: 0.85 + credit_bump * 10.0,
                variance_mean_reversion_speed: 2.40,
                vol_of_variance: 0.38,
            },
        );
        let bbps = ql_xva::evaluate_biffis_blake_pitotti_sun_collateralized_longevity_swap_cva(
            &ql_xva::BiffisBlakePitottiSunLongevitySwapCvaSpec {
                uncollateralized_longevity_epe_pct: 4.2 + credit_bump * 30.0,
                csa_collateral_threshold_pct: 1.5,
                longevity_improvement_volatility: 0.14 + credit_bump,
                counterparty_hazard_rate: 0.022 + credit_bump,
                longevity_credit_wwr_correlation: 0.35,
            },
        );
        let alex = ql_commodities::evaluate_alexander_cointegration_tracking_commodity_spread(
            &ql_commodities::AlexanderCointegrationSpreadSpec {
                log_price_commodity_one: 4.35 + credit_bump * 2.0,
                log_price_commodity_two: 4.18,
                long_run_cointegrating_beta: 1.04,
                short_run_correlation_beta: 0.82,
                error_correction_speed_alpha: 0.36 + credit_bump * 2.0,
            },
        );
        let mark = ql_fx::evaluate_mark_exchange_rate_fundamentals_long_horizon_predictability(
            &ql_fx::MarkLongHorizonFxPredictabilitySpec {
                log_monetary_fundamental: 0.14 + credit_bump * 2.0,
                log_spot_exchange_rate: 0.05,
                quarterly_mean_reversion_speed: 0.075,
                forecast_horizon_quarters: 16.0,
                quarterly_exchange_rate_volatility: 0.048 + credit_bump,
            },
        );
        let pel = ql_exotics::evaluate_pelsser_analytical_contour_double_barrier_option(
            &ql_exotics::PelsserContourDoubleBarrierSpec {
                spot_price: 100.0,
                lower_barrier: 82.0,
                upper_barrier: 122.0,
                volatility: vol,
                maturity_years: 1.0,
            },
        );
        let kalk = ql_portfolio::evaluate_kalkbrener_axiomatic_capital_allocation_coherent_risk(
            &ql_portfolio::KalkbrenerAxiomaticAllocationConfig {
                subportfolio_loss_volatility: 18.0 + credit_bump * 100.0,
                total_portfolio_loss_volatility: 95.0 + credit_bump * 400.0,
                tail_loss_correlation: 0.64 + credit_bump * 2.0,
                tail_probability_complement: 0.025,
                tail_kurtosis_multiplier: 1.28,
            },
        );
        let cl = ql_portfolio::evaluate_chan_lakonishok_institutional_trade_package_price_impact(
            &ql_portfolio::ChanLakonishokTradePackageConfig {
                package_to_daily_volume_ratio: 0.35 + credit_bump * 3.0,
                package_duration_days: 4.0,
                manager_urgency_turnover_score: 0.68 + credit_bump * 5.0,
                market_cap_liquidity_depth: 1.25,
            },
        );
        let kris = ql_dml::evaluate_kristensen_nonparametric_filtered_spot_volatility(
            &ql_dml::KristensenFilteredSpotVolatilityConfig {
                local_squared_return_intensity: 0.038 + credit_bump * 0.5,
                spot_variance_curvature: 0.14,
                spot_variance_diffusion_vol: 0.35 + credit_bump * 2.0,
                high_frequency_sample_size: 390.0,
                kernel_roughness_l2_norm: 0.2821,
            },
        );
        let clm = ql_models::evaluate_cecchetti_lam_mark_markov_switching_dividend_sdf(
            &ql_models::CecchettiLamMarkMarkovSwitchingConfig {
                expansion_growth_rate: 0.028,
                contraction_growth_rate: -0.035 - credit_bump * 0.5,
                expansion_persistence_prob: 0.92,
                contraction_persistence_prob: 0.68,
                relative_risk_aversion_gamma: 4.2 + credit_bump * 10.0,
            },
        );
        kut.bond_yield_reaction_bps * 0.45
            + br.embedded_call_option_value * 0.90
            + nsm.net_negative_basis_arbitrage_carry_bps * 0.15
            + swi.fair_volatility_swap_strike * 25.0
            + bbps.total_collateral_and_cva_cost_bps * 0.35
            + alex.optimal_ecm_hedge_ratio * 8.00
            + mark.expected_cumulative_fx_return * 30.0
            + pel.double_knock_out_call_price * 0.60
            + kalk.kalkbrener_allocated_capital * 0.20
            + cl.permanent_package_impact_bps * 0.25
            + kris.filtered_spot_volatility * 20.0
            + clm.markov_regime_equity_premium_bps * 0.05
    }
    pub fn kuttner_monetary_policy_surprises_bill_bond_yield_bliss_ronn_callable_treasury_implied_volatility_spread_nashikkar_subrahmanyam_mahanti_latent_liquidity_cds_basis_swishchuk_markov_modulated_stochastic_vol_variance_swap_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::kuttner_monetary_policy_surprises_bill_bond_yield_bliss_ronn_callable_treasury_implied_volatility_spread_nashikkar_subrahmanyam_mahanti_latent_liquidity_cds_basis_swishchuk_markov_modulated_stochastic_vol_variance_swap_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn bartolini_bertola_prati_day_to_day_monetary_policy_fed_funds_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing_mortensen_intensity_gamma_structural_cdo_tranche_castagna_mercurio_consistent_vanna_volga_fx_smile_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate_bps =
            m.ois_quotes.first().copied().unwrap_or(0.045) * 10_000.0 + credit_bump * 10_000.0;
        let vol = m.eq_vol.max(0.18) * (1.0 + credit_bump * 2.0);
        let bbp = ql_curves::evaluate_bartolini_bertola_prati_day_to_day_monetary_policy_fed_funds(
            &ql_curves::BartoliniBertolaPratiFedFundsSpec {
                target_fed_funds_rate_bps: rate_bps,
                daily_liquidity_shock_vol_bps: 18.0 + credit_bump * 400.0,
                central_bank_intervention_weight: 0.72,
                days_to_settlement: 2.0,
                interbank_transaction_cost_bps: 3.5 + credit_bump * 80.0,
            },
        );
        let cft = ql_fixed_income::evaluate_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing(
            &ql_fixed_income::CaplinFreemanTracyCollateralMbsSpec {
                unconstrained_refinancing_cpr: 0.28,
                regional_house_price_change: -0.08 - credit_bump * 4.0,
                initial_pool_ltv: 0.84,
                regional_equity_dispersion: 0.14 + credit_bump,
                underwriting_ltv_cap: 0.90,
            },
        );
        let mort = ql_credit::evaluate_mortensen_intensity_gamma_structural_cdo_tranche(
            &ql_credit::MortensenIntensityGammaCdoSpec {
                obligor_mean_hazard_rate: 0.019 + credit_bump,
                systemic_intensity_loading: 0.42 + credit_bump * 2.0,
                gamma_process_shape_nu: 1.85,
                tranche_attachment_point: 0.06,
                tranche_detachment_point: 0.12,
            },
        );
        let cm = ql_vol::evaluate_castagna_mercurio_consistent_vanna_volga_fx_smile(
            &ql_vol::CastagnaMercurioVannaVolgaSpec {
                log_moneyness: 0.065,
                atm_implied_volatility: 0.115 + credit_bump * 2.0,
                risk_reversal_25d: -0.018 - credit_bump,
                butterfly_25d: 0.0085 + credit_bump * 0.5,
                pillar_log_moneyness_width: 0.082,
            },
        );
        let pic = ql_xva::evaluate_picoult_calibrated_loan_equivalent_exposure_cva(
            &ql_xva::PicoultLoanEquivalentCvaSpec {
                expected_positive_exposure: 16.5 + credit_bump * 50.0,
                peak_potential_future_exposure: 42.0 + credit_bump * 100.0,
                loan_equivalent_alpha_multiplier: 1.40,
                counterparty_cds_spread_bps: 145.0 + credit_bump * 2_500.0,
                effective_risky_duration: 4.2,
            },
        );
        let ww = ql_commodities::evaluate_wright_williams_welfare_effects_commodity_storage(
            &ql_commodities::WrightWilliamsStorageEquilibriumSpec {
                available_commodity_supply: 108.0 + credit_bump * 50.0,
                normal_consumption_benchmark: 100.0,
                inverse_demand_elasticity: 0.45,
                harvest_supply_volatility: 0.16 + credit_bump,
                storage_carry_cost_rate: 0.08 + credit_bump,
            },
        );
        let tps = ql_fx::evaluate_taylor_peel_sarno_nonlinear_mean_reversion_real_exchange_rate(
            &ql_fx::TaylorPeelSarnoEstarFxSpec {
                real_exchange_rate_misalignment: 0.16 + credit_bump * 2.0,
                estar_transition_gamma: 14.5,
                arbitrage_band_width: 0.04,
                outer_regime_reversion_speed: 0.45,
                real_exchange_rate_volatility: 0.085 + credit_bump,
            },
        );
        let bmop =
            ql_exotics::evaluate_bacinello_millossovich_olivieri_pitacco_surrender_ratchet_cliquet(
                &ql_exotics::BacinelloMillossovichVariableAnnuitySpec {
                    guaranteed_ratchet_rollup_rate: 0.025,
                    reference_fund_volatility: vol,
                    contractual_management_fee_rate: 0.014,
                    early_surrender_penalty: 0.035,
                    mortality_hazard_intensity: 0.012,
                },
            );
        let bcdg = ql_portfolio::evaluate_benzoni_collin_dufresne_goldstein_cointegrated_labor_income_portfolio(
            &ql_portfolio::BenzoniCollinDufresneGoldsteinLaborConfig {
                remaining_career_horizon_years: 28.0,
                labor_dividend_cointegration_kappa: 0.16 + credit_bump * 2.0,
                equity_risk_premium: 0.060 + credit_bump,
                equity_volatility: vol,
                relative_risk_aversion_gamma: 5.0,
            },
        );
        let cs = ql_portfolio::evaluate_chordia_subrahmanyam_order_imbalance_autocorrelation_return(
            &ql_portfolio::ChordiaSubrahmanyamOrderImbalanceConfig {
                current_order_imbalance: 1.40 + credit_bump * 10.0,
                lagged_order_imbalance: 1.15,
                order_imbalance_autocorrelation: 0.36,
                market_maker_inventory_cost_bps: 28.0 + credit_bump * 100.0,
            },
        );
        let ver = ql_dml::evaluate_veraart_realized_multipower_variation_stochastic_volatility(
            &ql_dml::VeraartJumpPartInferenceConfig {
                total_realized_variance: 0.046 + credit_bump * 0.5,
                multipower_continuous_variation: 0.032,
                diffusive_integrated_quarticity: 0.0014,
                jump_modulated_quarticity: 0.0019 + credit_bump * 0.05,
                intraday_observation_count: 78.0,
            },
        );
        let brz = ql_models::evaluate_backus_routledge_zin_exotic_preferences_ambiguity_sdf(
            &ql_models::BackusRoutledgeZinExoticPreferencesConfig {
                risk_aversion_alpha: 4.0,
                ambiguity_aversion_theta: 16.0 + credit_bump * 40.0,
                known_consumption_shock_vol: 0.020,
                ambiguous_state_volatility: 0.015 + credit_bump * 0.5,
                inverse_eis_rho: 0.75,
            },
        );
        bbp.expected_settlement_rate_bps * 0.04
            + cft.collateral_constrained_cpr * 25.0
            + mort.mortensen_tranche_spread_bps * 0.03
            + cm.consistent_vanna_volga_vol * 30.0
            + pic.total_cva_and_capital_charge * 3.00
            + ww.expected_next_period_futures_price * 0.15
            + tps.expected_real_fx_correction_bps * 0.02
            + bmop.total_variable_annuity_value_pct * 0.18
            + bcdg.optimal_financial_equity_weight * 15.0
            + cs.net_conditional_return_bps * 0.30
            + ver.studentized_jump_part_statistic * 2.50
            + brz.total_exotic_preference_equity_premium_bps * 0.02
    }
    pub fn bartolini_bertola_prati_day_to_day_monetary_policy_fed_funds_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing_mortensen_intensity_gamma_structural_cdo_tranche_castagna_mercurio_consistent_vanna_volga_fx_smile_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::bartolini_bertola_prati_day_to_day_monetary_policy_fed_funds_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing_mortensen_intensity_gamma_structural_cdo_tranche_castagna_mercurio_consistent_vanna_volga_fx_smile_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
}
