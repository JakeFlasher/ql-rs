impl DeskWorkstation {
    pub fn angelini_nobili_picillo_interbank_borrower_lender_spread_mayers_sequential_financing_convertible_call_hull_predescu_white_structural_passage_cdo_tranche_fukasawa_normalizing_transformation_smile_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
        let anp = ql_curves::evaluate_angelini_nobili_picillo_interbank_borrower_lender_spread(
            &ql_curves::AngeliniNobiliPicilloInterbankSpec {
                aggregate_risk_aversion: 0.28 + credit_bump * 4.0,
                borrower_credit_weakness: 0.06 + credit_bump * 1.2,
                lender_liquidity_hoarding: 0.05 + credit_bump * 1.0,
                loan_tenor_years: 0.25,
                relationship_lending_discount: 0.15,
            },
        );
        let may = ql_fixed_income::evaluate_mayers_sequential_financing_convertible_call(
            &ql_fixed_income::MayersSequentialConvertibleSpec {
                first_stage_asset_value: 112.0 - credit_bump * 150.0,
                follow_on_investment_capex: 40.0,
                conversion_threshold: 100.0,
                asset_volatility: 0.28 + credit_bump * 1.2,
                agency_overinvestment_cost: 0.08,
                new_issue_cost_rate: 0.05,
            },
        );
        let hpw = ql_credit::evaluate_hull_predescu_white_structural_passage_cdo_tranche(
            &ql_credit::HullPredescuWhiteStructuralCdoSpec {
                unconditional_default_prob: 0.055 + credit_bump * 1.5,
                baseline_asset_correlation: 0.20 + credit_bump * 1.0,
                systemic_stress_corr_increment: 0.18,
                systemic_factor_realization: -0.60 - credit_bump * 5.0,
                attachment_point: 0.03,
                loss_given_default: 0.60,
            },
        );
        let fuk = ql_vol::evaluate_fukasawa_normalizing_transformation_smile(
            &ql_vol::FukasawaNormalizingSmileSpec {
                log_moneyness: -0.15,
                atm_implied_volatility: vol,
                atm_smile_skew: -0.25 - credit_bump * 2.0,
                atm_smile_curvature: 0.40,
                maturity_years: 0.50,
            },
        );
        let lou = ql_xva::evaluate_lou_economic_value_of_collateral_xva(
            &ql_xva::LouEconomicCollateralValueSpec {
                expected_collateral_balance: 100.0 + credit_bump * 120.0,
                ois_rate: rate.max(0.01),
                csa_collateral_rate: rate.max(0.01) + 0.002,
                bank_funding_spread: 0.0095 + credit_bump * 0.8,
                collateral_encumbrance_haircut: 0.20,
                maturity_years: 4.0,
            },
        );
        let cb = ql_commodities::evaluate_chambers_bailey_periodic_storage_equilibrium(
            &ql_commodities::ChambersBaileyStorageSpec {
                available_supply_z: 1.35 - credit_bump * 2.0,
                seasonal_stockout_threshold: 1.00,
                stockout_threshold_price: 92.0 + credit_bump * 80.0,
                inverse_demand_elasticity: 0.65,
                physical_storage_cost: 2.20,
            },
        );
        let rss = ql_fx::evaluate_rime_schrimpf_syrstad_segmented_funding_cip_arbitrage(
            &ql_fx::RimeSchrimpfSyrstadCipSpec {
                ois_cip_basis_magnitude: 0.0038 + credit_bump * 0.4,
                marginal_usd_cp_funding_spread: 0.0022 + credit_bump * 0.2,
                foreign_cb_deposit_spread: 0.0005,
                balance_sheet_leverage_charge: 0.0014,
                bank_funding_dispersion: 0.0012,
            },
        );
        let dk = ql_exotics::evaluate_dai_kwok_holder_writer_extendible_option(
            &ql_exotics::DaiKwokExtendibleOptionSpec {
                spot_price: 100.0,
                initial_strike_k1: 102.0,
                extended_strike_k2: 104.0,
                extension_fee: 1.50,
                volatility: vol,
                risk_free_rate: rate.max(0.01),
            },
        );
        let jw = ql_portfolio::evaluate_jagannathan_wang_conditional_human_capital_capm(
            &ql_portfolio::JagannathanWangConditionalCapmSpec {
                unconditional_market_beta: 1.15 + credit_bump * 3.0,
                beta_premium_sensitivity: 12.0,
                labor_income_beta: 0.45,
                unconditional_market_premium: 0.06,
                market_premium_variance: 0.0012 + credit_bump * 0.02,
                labor_income_risk_premium: 0.025,
            },
        );
        let ap = ql_portfolio::evaluate_admati_pfleiderer_intraday_concentrated_trading(
            &ql_portfolio::AdmatiPfleidererIntradaySpec {
                fundamental_innovation_variance: 0.04 + credit_bump * 0.4,
                baseline_noise_variance: 1.50,
                discretionary_clustered_variance: 3.50,
                informed_trader_count: 4.0,
                information_acquisition_cost: 0.008,
            },
        );
        let mz = ql_dml::evaluate_mykland_zhang_block_martingale_volatility_efficiency(
            &ql_dml::MyklandZhangBlockMartingaleSpec {
                unweighted_realized_variance: 0.038 + credit_bump * 0.5,
                realized_quarticity: 0.0022 + credit_bump * 0.05,
                block_observation_size: 15.0,
                sample_size_n: 1950.0,
            },
        );
        let ks = ql_models::evaluate_krusell_smith_wealth_heterogeneity_precautionary_sdf(
            &ql_models::KrusellSmithHeterogeneityConfig {
                aggregate_capital_output_ratio: 3.10,
                constrained_household_share: 0.22 + credit_bump * 2.0,
                idiosyncratic_income_volatility: 0.14 + credit_bump * 1.0,
                aggregate_tfp_volatility: 0.018,
                risk_aversion_gamma: 4.5,
            },
        );
        anp.total_interbank_spread_bps * 0.10
            + may.sequential_financing_synergy_value * 1.20
            + hpw.structural_tranche_spread_bps * 0.04
            + fuk.normalized_variance_swap_rate * 15.0
            + lou.economic_value_of_collateral * 1.50
            + cb.expected_next_period_price * 0.12
            + rss.active_arbitrageur_bank_share * 10.0
            + dk.holder_extendible_call_value * 0.60
            + jw.total_conditional_capm_return_bps * 0.02
            + ap.discretionary_liquidity_cost * 12.0
            + mz.efficiency_weighted_iv * 50.0
            + ks.heterogeneous_wealth_equity_premium_bps * 0.08
    }
    pub fn angelini_nobili_picillo_interbank_borrower_lender_spread_mayers_sequential_financing_convertible_call_hull_predescu_white_structural_passage_cdo_tranche_fukasawa_normalizing_transformation_smile_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::angelini_nobili_picillo_interbank_borrower_lender_spread_mayers_sequential_financing_convertible_call_hull_predescu_white_structural_passage_cdo_tranche_fukasawa_normalizing_transformation_smile_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn jardet_monfort_pegoraro_near_cointegrated_term_structure_king_callable_coupon_bond_agency_tax_value_acharya_johnson_informed_bank_cds_lead_lag_broadie_kaya_exact_affine_integrated_variance_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.038) + credit_bump;
        let vol = m.eq_vol.max(0.14) * (1.0 + credit_bump * 2.0);
        let jmp = ql_curves::evaluate_jardet_monfort_pegoraro_near_cointegrated_term_structure(
            &ql_curves::JardetMonfortPegoraroTermStructureSpec {
                short_rate_level: rate.max(0.01),
                long_short_spread: 0.014 + credit_bump * 0.4,
                near_cointegration_weight: 0.68,
                stationary_persistence: 0.86,
                macro_risk_price: 0.24 + credit_bump * 2.0,
                maturity_years: 10.0,
            },
        );
        let king = ql_fixed_income::evaluate_king_callable_coupon_bond_agency_tax_value(
            &ql_fixed_income::KingCallableBondAgencyTaxSpec {
                straight_coupon_bond_price: 104.5 - credit_bump * 80.0,
                effective_call_price: 102.0,
                bond_return_volatility: 0.11 + credit_bump * 1.2,
                tax_advantage_differential: 0.08,
                agency_cost_mitigation_rate: 0.12,
                call_horizon_years: 4.0,
            },
        );
        let aj = ql_credit::evaluate_acharya_johnson_informed_bank_cds_lead_lag(
            &ql_credit::AcharyaJohnsonInformedCdsSpec {
                public_cds_spread_bps: 145.0 + credit_bump * 1500.0,
                relationship_bank_count: 12.0,
                credit_deterioration_intensity: 0.35 + credit_bump * 5.0,
                cds_market_liquidity_depth: 0.80,
                equity_noise_to_signal_ratio: 1.25,
            },
        );
        let bk = ql_vol::evaluate_broadie_kaya_exact_affine_integrated_variance(
            &ql_vol::BroadieKayaAffineVarianceSpec {
                initial_variance: 0.042 + credit_bump * 0.4,
                terminal_variance: 0.050 + credit_bump * 0.6,
                long_run_variance: 0.045,
                mean_reversion_speed: 2.20,
                vol_of_var: 0.38,
                horizon_years: 1.0,
            },
        );
        let greg = ql_xva::evaluate_gregory_two_faced_bilateral_counterparty_cva(
            &ql_xva::GregoryTwoFacedBilateralCvaSpec {
                expected_positive_exposure: 0.075 + credit_bump * 0.8,
                expected_negative_exposure: 0.068,
                counterparty_hazard_rate: 0.024 + credit_bump * 0.5,
                institution_hazard_rate: 0.016,
                default_correlation: 0.28,
                maturity_years: 5.0,
            },
        );
        let cv = ql_commodities::evaluate_cartea_villaplana_demand_capacity_power_forward(
            &ql_commodities::CarteaVillaplanaDemandCapacitySpec {
                expected_demand_load: 1.15 + credit_bump * 2.0,
                available_generation_capacity: 1.35,
                demand_volatility: 0.18 + credit_bump * 0.8,
                capacity_volatility: 0.12,
                capacity_market_price_of_risk: -0.40,
                supply_stack_convexity: 2.40,
            },
        );
        let pasq = ql_fx::evaluate_pasquariello_central_bank_intervention_microstructure_fx(
            &ql_fx::PasquarielloCentralBankFxSpec {
                intervention_order_size: 1.50 + credit_bump * 10.0,
                policy_signal_precision: 0.65,
                competing_informed_dealers: 8.0,
                liquidity_flow_volatility: 2.20,
                dealer_inventory_aversion: 0.18 + credit_bump * 1.5,
            },
        );
        let rich = ql_exotics::evaluate_rich_mathematical_foundations_barrier_rebate_option(
            &ql_exotics::RichBarrierRebateOptionSpec {
                spot_price: 105.0,
                lower_barrier: 88.0,
                strike_price: 100.0,
                knock_out_cash_rebate: 6.50,
                volatility: vol,
                risk_free_rate: rate.max(0.01),
                maturity_years: 1.0,
            },
        );
        let ruz = ql_portfolio::evaluate_rockafellar_uryasev_zabarankin_generalized_deviation_capm(
            &ql_portfolio::RockafellarUryasevZabarankinDeviationSpec {
                asset_volatility: 0.22 + credit_bump * 1.5,
                market_volatility: 0.16,
                market_correlation: 0.65,
                downside_tail_asymmetry: 0.28 + credit_bump * 2.0,
                market_risk_premium: 0.065,
            },
        );
        let bmr = ql_portfolio::evaluate_biais_martimort_rochet_competing_liquidity_supply(
            &ql_portfolio::BiaisMartimortRochetLiquiditySupplySpec {
                competing_liquidity_providers: 5.0,
                adverse_selection_volatility: 0.025 + credit_bump * 0.4,
                dealer_inventory_curvature: 0.40 + credit_bump * 2.0,
                institutional_order_quantity: 1.80,
                hedging_motive_dispersion: 1.20,
            },
        );
        let lw = ql_dml::evaluate_linton_whang_quantilogram_directional_predictability(
            &ql_dml::LintonWhangQuantilogramSpec {
                quantile_alpha: 0.10,
                joint_tail_hit_rate: 0.0185 + credit_bump * 0.1,
                lag_decay_rate: 0.78,
                sample_size_t: 2500.0,
                portmanteau_lag_count: 10.0,
            },
        );
        let cfg_m =
            ql_models::evaluate_carlson_fisher_giammarino_operating_leverage_growth_option_sdf(
                &ql_models::CarlsonFisherGiammarinoLeverageConfig {
                    unlevered_asset_beta: 0.85,
                    operating_fixed_cost_ratio: 0.34 + credit_bump * 2.0,
                    growth_option_value_share: 0.24,
                    growth_option_elasticity: 1.85,
                    aggregate_market_risk_premium: 0.062 + credit_bump * 0.5,
                },
            );
        jmp.fitted_bond_yield * 80.0
            + king.callable_coupon_bond_value * 0.10
            + aj.equilibrium_cds_spread_bps * 0.05
            + bk.conditional_volatility_pct * 0.40
            + greg.net_bilateral_cva_bps * 0.25
            + cv.equilibrium_forward_price * 0.12
            + pasq.total_intervention_fx_move_bps * 0.20
            + rich.total_barrier_rebate_option_value * 0.50
            + ruz.required_deviation_excess_return * 40.0
            + bmr.equilibrium_execution_transfer_cost * 10.0
            + lw.box_pierce_quantilogram_q_stat * 0.06
            + cfg_m.expected_equity_risk_premium * 50.0
    }
    pub fn jardet_monfort_pegoraro_near_cointegrated_term_structure_king_callable_coupon_bond_agency_tax_value_acharya_johnson_informed_bank_cds_lead_lag_broadie_kaya_exact_affine_integrated_variance_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::jardet_monfort_pegoraro_near_cointegrated_term_structure_king_callable_coupon_bond_agency_tax_value_acharya_johnson_informed_bank_cds_lead_lag_broadie_kaya_exact_affine_integrated_variance_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn bech_klee_fed_funds_bargaining_basis_archer_ling_mcgill_collateral_income_constrained_mbs_herbertsson_matrix_analytic_contagion_cdo_tranche_tehranchi_long_maturity_asymptotic_smile_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.045) + credit_bump;
        let vol = m.eq_vol.max(0.14) * (1.0 + credit_bump * 2.0);
        let bk = ql_curves::evaluate_bech_klee_fed_funds_bargaining_basis(
            &ql_curves::BechKleeFedFundsBargainingSpec {
                ioer_rate: rate.max(0.01),
                discount_window_rate: rate.max(0.01) + 0.0075 + credit_bump * 0.5,
                bank_bargaining_power: 0.62 + credit_bump * 2.0,
                reserve_scarcity_probability: 0.25 + credit_bump * 3.0,
                gse_lending_market_share: 0.58,
            },
        );
        let alm = ql_fixed_income::evaluate_archer_ling_mcgill_collateral_income_constrained_mbs(
            &ql_fixed_income::ArcherLingMcGillConstrainedMbsSpec {
                refinancing_rate_incentive: 0.014 - credit_bump * 0.4,
                current_ltv_ratio: 0.82 + credit_bump * 2.0,
                payment_to_income_ratio: 0.29 + credit_bump * 1.0,
                baseline_mobility_turnover: 0.065,
                remaining_maturity_years: 12.0,
            },
        );
        let herb = ql_credit::evaluate_herbertsson_matrix_analytic_contagion_cdo_tranche(
            &ql_credit::HerbertssonMatrixContagionCdoSpec {
                baseline_hazard_rate: 0.012 + credit_bump * 0.5,
                contagion_jump_intensity: 0.0085 + credit_bump * 0.3,
                tranche_attachment: 0.06,
                tranche_width: 0.04,
                loss_given_default: 0.60,
                maturity_years: 5.0,
            },
        );
        let tehr = ql_vol::evaluate_tehranchi_long_maturity_asymptotic_smile(
            &ql_vol::TehranchiLongMaturitySmileSpec {
                asymptotic_infinite_variance: 0.042 + credit_bump * 0.4,
                log_moneyness_k: -0.20,
                cumulant_skewness_rate: -0.015 - credit_bump * 0.2,
                finite_maturity_offset_c1: 0.028,
                maturity_years: 5.0,
            },
        );
        let lz = ql_xva::evaluate_lomibao_zhu_conditional_valuation_bridge_cva(
            &ql_xva::LomibaoZhuConditionalBridgeCvaSpec {
                terminal_node_exposure: 12.5 + credit_bump * 40.0,
                initial_node_exposure: 8.0,
                bridge_exposure_volatility: 0.26 + credit_bump * 1.5,
                counterparty_hazard_rate: 0.022 + credit_bump * 0.6,
                loss_given_default: 0.60,
                bridge_horizon_years: 2.0,
            },
        );
        let cl = ql_commodities::evaluate_considine_larson_inventory_uncertainty_convenience_yield(
            &ql_commodities::ConsidineLarsonInventoryUncertaintySpec {
                spot_oil_price: 78.0 + credit_bump * 100.0,
                normalized_inventory_ratio: 0.88,
                oil_price_volatility: 0.34 + credit_bump * 1.2,
                marginal_storage_cost_rate: 0.065,
                maturity_years: 0.50,
            },
        );
        let ars = ql_fx::evaluate_akram_rime_sarno_high_frequency_cip_arbitrage(
            &ql_fx::AkramRimeSarnoHighFrequencyCipSpec {
                midpoint_cip_deviation_bps: 6.80 + credit_bump * 50.0,
                round_trip_bid_ask_cost_bps: 2.40,
                quote_update_frequency_hz: 4.50,
                arbitrageur_arrival_intensity: 1.80,
                intraday_fx_volatility: 0.095 + credit_bump * 0.5,
            },
        );
        let bbv = ql_exotics::evaluate_bernard_boyle_vanduffel_cost_efficient_payoff(
            &ql_exotics::BernardBoyleVanduffelCostEfficientSpec {
                spot_price: 100.0,
                physical_drift_mu: 0.085,
                risk_free_rate: rate.max(0.01),
                volatility: vol,
                path_payoff_terminal_correlation: 0.84,
                horizon_years: 1.0,
            },
        );
        let ccv = ql_portfolio::evaluate_campbell_chan_viceira_multivariate_strategic_allocation(
            &ql_portfolio::CampbellChanViceiraStrategicSpec {
                expected_excess_return: 0.068,
                return_volatility: 0.165 + credit_bump * 0.8,
                relative_risk_aversion: 5.0,
                discount_rate_mean_reversion_cov: 0.42 + credit_bump * 1.5,
                predictor_persistence_phi: 0.92,
            },
        );
        let glos = ql_portfolio::evaluate_glosten_open_limit_order_book_upper_tail_spread(
            &ql_portfolio::GlostenOpenLimitOrderBookSpec {
                fundamental_value_volatility: 0.08 + credit_bump * 0.5,
                adverse_selection_intensity: 0.36 + credit_bump * 1.5,
                order_size_decay_lambda: 0.55,
                executed_order_quantity: 2.20,
            },
        );
        let car = ql_dml::evaluate_corsi_audrino_reno_har_realized_volatility_cascade(
            &ql_dml::CorsiAudrinoRenoHarCascadeSpec {
                daily_realized_vol: 0.19 + credit_bump * 1.2,
                weekly_realized_vol: 0.175 + credit_bump * 0.8,
                monthly_realized_vol: 0.162,
                negative_return_leverage_shock: 0.018 + credit_bump * 0.4,
                cascade_persistence_sum: 0.94,
            },
        );
        let yogo = ql_models::evaluate_yogo_nonseparable_durable_consumption_sdf(
            &ql_models::YogoNonseparableDurableConfig {
                nondurable_consumption_cov: 0.0022,
                durable_consumption_cov: 0.0038 + credit_bump * 0.04,
                wealth_portfolio_cov: 0.028 + credit_bump * 0.2,
                risk_aversion_gamma: 18.0,
                durable_nondurable_complementarity: 0.78,
            },
        );
        bk.ioer_effr_corridor_wedge_bps * 0.40
            + alm.constrained_mbs_pool_price * 0.10
            + herb.matrix_analytic_tranche_spread_bps * 0.04
            + tehr.long_maturity_implied_volatility * 25.0
            + lz.conditional_bridge_cva * 2.50
            + cl.equilibrium_futures_price * 0.12
            + ars.expected_realized_arbitrage_bps * 1.20
            + bbv.cost_efficiency_savings * 2.00
            + ccv.total_strategic_equity_weight * 8.00
            + glos.average_discriminatory_execution_markup * 15.0
            + car.monthly_cascade_vol_forecast * 20.0
            + yogo.total_durable_sdf_excess_return * 40.0
    }
    pub fn bech_klee_fed_funds_bargaining_basis_archer_ling_mcgill_collateral_income_constrained_mbs_herbertsson_matrix_analytic_contagion_cdo_tranche_tehranchi_long_maturity_asymptotic_smile_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::bech_klee_fed_funds_bargaining_basis_archer_ling_mcgill_collateral_income_constrained_mbs_herbertsson_matrix_analytic_contagion_cdo_tranche_tehranchi_long_maturity_asymptotic_smile_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn bansal_zhou_regime_switching_term_structure_asquith_mullins_convertible_call_cash_flow_advantage_carr_wu_joint_stock_option_cds_valuation_crosby_davis_ratio_generalized_variance_swap_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.036) + credit_bump;
        let vol = m.eq_vol.max(0.14) * (1.0 + credit_bump * 2.0);
        let bz = ql_curves::evaluate_bansal_zhou_regime_switching_term_structure(
            &ql_curves::BansalZhouRegimeTermStructureSpec {
                normal_regime_short_rate: rate.max(0.01),
                stress_regime_short_rate: rate.max(0.01) + 0.022 + credit_bump,
                stress_regime_probability: 0.28 + credit_bump * 2.5,
                regime_shift_risk_price: 0.35 + credit_bump * 1.5,
                factor_mean_reversion: 0.42,
                maturity_years: 7.0,
            },
        );
        let am = ql_fixed_income::evaluate_asquith_mullins_convertible_call_cash_flow_advantage(
            &ql_fixed_income::AsquithMullinsConvertibleCallSpec {
                conversion_value: 122.0 - credit_bump * 80.0,
                effective_call_price: 104.0,
                convertible_coupon_rate: 0.065,
                equity_dividend_yield: 0.028,
                corporate_tax_rate: 0.25,
                notice_period_volatility: vol,
            },
        );
        let cw = ql_credit::evaluate_carr_wu_joint_stock_option_cds_valuation(
            &ql_credit::CarrWuJointOptionCdsSpec {
                diffusive_equity_volatility: vol,
                default_arrival_intensity: 0.024 + credit_bump * 0.8,
                hazard_variance_co_movement: 0.45 + credit_bump * 1.5,
                put_moneyness_ratio: 0.80,
                bond_recovery_rate: 0.40,
                maturity_years: 1.0,
            },
        );
        let cd = ql_vol::evaluate_crosby_davis_ratio_generalized_variance_swap(
            &ql_vol::CrosbyDavisRatioVarswapSpec {
                primary_asset_variance: 0.048 + credit_bump * 0.4,
                numeraire_asset_variance: 0.032 + credit_bump * 0.2,
                cross_asset_correlation: 0.55 - credit_bump * 1.5,
                ratio_power_weight_p: 0.40,
                maturity_years: 1.0,
            },
        );
        let ken = ql_xva::evaluate_kenyon_post_crisis_stochastic_basis_xva(
            &ql_xva::KenyonPostCrisisBasisXvaSpec {
                ois_discount_rate: rate.max(0.01),
                libor_ois_basis_spread: 0.0042 + credit_bump * 0.3,
                basis_spread_volatility: 0.0028 + credit_bump * 0.1,
                basis_hazard_correlation: 0.62 + credit_bump * 1.5,
                counterparty_hazard_rate: 0.025 + credit_bump * 0.6,
                maturity_years: 5.0,
            },
        );
        let kr = ql_commodities::evaluate_knittel_roberts_restructured_electricity_jump_garch(
            &ql_commodities::KnittelRobertsElectricityJumpSpec {
                seasonal_baseline_price: 54.0 + credit_bump * 60.0,
                positive_demand_shock: 0.28 + credit_bump * 1.5,
                inverse_leverage_asymmetry: 0.42,
                peak_hour_jump_intensity: 0.18 + credit_bump * 0.8,
                mean_spike_jump_size: 85.0,
            },
        );
        let crs = ql_fx::evaluate_christiansen_ranaldo_soderlind_regime_fx_carry_beta(
            &ql_fx::ChristiansenRanaldoSoderlindCarrySpec {
                tranquil_equity_beta: 0.15,
                crisis_equity_beta_increment: 0.68 + credit_bump * 2.0,
                fx_volatility_regime_gap: 0.04 + credit_bump * 1.5,
                transition_steepness: 12.0,
                equity_risk_premium: 0.065,
            },
        );
        let abr = ql_exotics::evaluate_andersen_brotherton_ratcliffe_exact_barrier_bridge(
            &ql_exotics::AndersenBrothertonRatcliffeBarrierSpec {
                initial_spot_price: 100.0,
                terminal_step_price: 108.0,
                upper_knockout_barrier: 116.0,
                local_volatility: vol,
                step_horizon_years: 0.25,
                endpoint_option_payoff: 12.0,
            },
        );
        let hk = ql_portfolio::evaluate_huberman_kandel_mean_variance_spanning_test(
            &ql_portfolio::HubermanKandelSpanningSpec {
                regression_alpha_intercept: 0.018 + credit_bump * 0.2,
                beta_sum_deviation_from_unity: 0.14 + credit_bump * 0.5,
                residual_idiosyncratic_variance: 0.016,
                benchmark_squared_sharpe: 0.24,
                sample_size_t: 180.0,
            },
        );
        let hm = ql_portfolio::evaluate_hendershott_menkveld_intermediary_price_pressure(
            &ql_portfolio::HendershottMenkveldPricePressureSpec {
                intermediary_inventory_imbalance: 4.50 + credit_bump * 20.0,
                risk_aversion_fundamental_var: 0.0048 + credit_bump * 0.05,
                inventory_ar1_persistence: 0.72,
                daily_discount_rate: 0.04,
            },
        );
        let tb = ql_dml::evaluate_todorov_bollerslev_disentangled_continuous_jump_beta(
            &ql_dml::TodorovBollerslevJumpBetaSpec {
                truncated_continuous_covariation: 0.024 + credit_bump * 0.1,
                truncated_market_continuous_variance: 0.022,
                quartic_cojump_variation: 0.00042 + credit_bump * 0.004,
                quartic_market_jump_variation: 0.00031,
                jump_to_continuous_premium_ratio: 1.65,
            },
        );
        let pv = ql_models::evaluate_pastor_veronesi_technological_revolution_adoption_sdf(
            &ql_models::PastorVeronesiTechnologicalConfig {
                posterior_productivity_mean: 0.032,
                learning_uncertainty_variance: 0.018 + credit_bump * 0.1,
                economy_adoption_share: 0.42 + credit_bump * 1.2,
                risk_aversion_gamma: 4.0,
                fundamental_volatility: 0.15,
            },
        );
        bz.regime_switching_bond_yield * 100.0
            + am.convertible_bond_equilibrium_value * 0.08
            + cw.joint_par_cds_spread_bps * 0.05
            + cd.generalized_ratio_volatility_pct * 0.30
            + ken.total_stochastic_basis_xva_bps * 0.40
            + kr.restructured_peak_forward_price * 0.10
            + crs.regime_conditional_carry_premium_bps * 0.02
            + abr.exact_bridge_barrier_value * 0.80
            + hk.huberman_kandel_spanning_f_stat * 0.20
            + hm.transitory_price_pressure_bps * 1.50
            + tb.disentangled_two_beta_risk_score * 30.0
            + pv.adoption_equilibrium_risk_premium_bps * 0.01
    }
    pub fn bansal_zhou_regime_switching_term_structure_asquith_mullins_convertible_call_cash_flow_advantage_carr_wu_joint_stock_option_cds_valuation_crosby_davis_ratio_generalized_variance_swap_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::bansal_zhou_regime_switching_term_structure_asquith_mullins_convertible_call_cash_flow_advantage_carr_wu_joint_stock_option_cds_valuation_crosby_davis_ratio_generalized_variance_swap_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn hamilton_daily_reserve_maintenance_fed_funds_mattey_wallace_housing_price_dispersion_mbs_burnout_longstaff_rajan_three_factor_portfolio_credit_cdo_backus_foresi_wu_gram_charlier_yield_option_smile_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.045) + credit_bump;
        let vol = m.eq_vol.max(0.14) * (1.0 + credit_bump * 2.0);
        let ham = ql_curves::evaluate_hamilton_daily_reserve_maintenance_fed_funds(
            &ql_curves::HamiltonDailyReserveFedFundsSpec {
                baseline_fed_funds_rate: rate.max(0.01),
                discount_window_penalty_spread: 0.0075 + credit_bump * 0.4,
                reserve_deficiency_z_score: 0.32 + credit_bump * 3.0,
                line_of_defense_friction: 0.0012,
                remaining_maintenance_days: 2.0,
            },
        );
        let mw = ql_fixed_income::evaluate_mattey_wallace_housing_price_dispersion_mbs_burnout(
            &ql_fixed_income::MatteyWallaceHousingMbsSpec {
                refinancing_coupon_spread: 0.015 - credit_bump * 0.4,
                cumulative_house_price_growth: 0.08 - credit_bump * 1.5,
                regional_price_dispersion: 0.18 + credit_bump * 1.0,
                cumulative_pool_burnout: 0.35,
                effective_duration_years: 6.5,
            },
        );
        let lr = ql_credit::evaluate_longstaff_rajan_three_factor_portfolio_credit_cdo(
            &ql_credit::LongstaffRajanThreeFactorCdoSpec {
                idiosyncratic_jump_intensity: 0.85 + credit_bump * 4.0,
                sector_cluster_jump_intensity: 0.16 + credit_bump * 2.0,
                catastrophic_macro_jump_intensity: 0.018 + credit_bump * 0.5,
                tranche_attachment: 0.07,
                tranche_detachment: 0.10,
                maturity_years: 5.0,
            },
        );
        let bfw = ql_vol::evaluate_backus_foresi_wu_gram_charlier_yield_option_smile(
            &ql_vol::BackusForesiWuGramCharlierSpec {
                horizon_volatility_std: 0.15 + credit_bump * 0.8,
                standardized_skewness_gamma1: -0.65 - credit_bump * 4.0,
                excess_kurtosis_gamma2: 1.80 + credit_bump * 10.0,
                standardized_moneyness_d: 0.75,
                maturity_years: 0.50,
            },
        );
        let bc = ql_xva::evaluate_bielecki_crepey_markovian_bsde_bilateral_xva(
            &ql_xva::BieleckiCrepeyMarkovianBsdeXvaSpec {
                clean_exposure_value: 18.0 + credit_bump * 50.0,
                csa_collateralization_ratio: 0.65,
                asymmetric_funding_spread: 0.0085 + credit_bump * 0.5,
                counterparty_default_intensity: 0.022 + credit_bump * 0.8,
                unhedged_jump_residual_variance: 0.032,
                maturity_years: 4.0,
            },
        );
        let pin = ql_commodities::evaluate_pindyck_cash_and_storage_market_equilibrium(
            &ql_commodities::PindyckCashAndStorageSpec {
                net_demand_flow_shock: 0.42 + credit_bump * 2.0,
                commercial_inventory_stock: 0.78,
                spot_price_volatility: 0.32 + credit_bump * 1.5,
                unit_carrying_cost: 4.50,
                marginal_extraction_cost: 72.0,
            },
        );
        let cchv = ql_fx::evaluate_chaboud_chiquoine_hjalmarsson_vega_algorithmic_fx_arbitrage(
            &ql_fx::ChaboudChiquoineHjalmarssonVegaSpec {
                algorithmic_trading_share: 0.64,
                baseline_triangular_discrepancy_bps: 2.80 + credit_bump * 20.0,
                human_order_flow_impact_bps: 1.45 + credit_bump * 10.0,
                algorithmic_flow_correlation: 0.38,
                quote_refresh_seconds: 5.0,
            },
        );
        let ss = ql_exotics::evaluate_schoutens_symens_levy_napoleon_reverse_cliquet(
            &ql_exotics::SchoutensSymensNapoleonCliquetSpec {
                napoleon_fixed_coupon: 0.10,
                diffusive_subperiod_volatility: vol,
                downward_jump_intensity: 0.45 + credit_bump * 3.0,
                mean_downward_jump_size: 0.065 + credit_bump * 0.5,
                subperiod_resets_m: 12.0,
                risk_free_rate: rate.max(0.01),
            },
        );
        let ab = ql_portfolio::evaluate_ang_bekaert_international_regime_switching_allocation(
            &ql_portfolio::AngBekaertInternationalRegimeSpec {
                normal_regime_excess_return: 0.075,
                normal_regime_correlation: 0.42,
                bear_regime_correlation: 0.82,
                bear_regime_probability: 0.25 + credit_bump * 3.0,
                relative_risk_aversion: 5.0,
            },
        );
        let fou = ql_portfolio::evaluate_foucault_order_placement_pick_off_risk_spread(
            &ql_portfolio::FoucaultOrderPlacementPickOffSpec {
                fundamental_innovation_volatility: 0.18 + credit_bump * 1.2,
                private_valuation_dispersion: 0.65,
                order_expiration_probability: 0.28,
                pick_off_jump_probability: 0.32 + credit_bump * 1.5,
            },
        );
        let abd = ql_dml::evaluate_andersen_bollerslev_dobrev_sequential_jump_variation(
            &ql_dml::AndersenBollerslevDobrevJumpSpec {
                realized_quadratic_variation: 0.036 + credit_bump * 0.2,
                staggered_bipower_variation: 0.027,
                realized_tripower_quarticity: 0.00095,
                intraday_sampling_m: 78.0,
            },
        );
        let kps =
            ql_models::evaluate_kogan_papanikolaou_stoffman_technological_innovation_inequality_sdf(
                &ql_models::KoganPapanikolaouStoffmanTechConfig {
                    frontier_innovation_arrival_rate: 0.18,
                    incumbent_displacement_share: 0.26 + credit_bump * 1.5,
                    firm_growth_option_share: 0.62,
                    stockholder_risk_aversion: 6.5,
                    aggregate_output_volatility: 0.032 + credit_bump * 0.2,
                },
            );
        ham.equilibrium_daily_fed_funds_bps * 0.02
            + mw.pass_through_pool_price * 0.10
            + lr.three_factor_tranche_spread_bps * 0.04
            + bfw.gram_charlier_implied_volatility * 20.0
            + bc.total_markovian_bsde_xva * 1.50
            + pin.one_year_equilibrium_futures_price * 0.12
            + cchv.algorithmic_fx_efficiency_score * 3.00
            + ss.napoleon_coupon_present_value * 1.20
            + ab.ignoring_regime_shift_cost_bps * 0.15
            + fou.expected_market_trading_cost * 25.0
            + abd.sequential_jump_test_z_stat * 2.50
            + kps.firm_equilibrium_risk_premium_bps * 0.03
    }
    pub fn hamilton_daily_reserve_maintenance_fed_funds_mattey_wallace_housing_price_dispersion_mbs_burnout_longstaff_rajan_three_factor_portfolio_credit_cdo_backus_foresi_wu_gram_charlier_yield_option_smile_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::hamilton_daily_reserve_maintenance_fed_funds_mattey_wallace_housing_price_dispersion_mbs_burnout_longstaff_rajan_three_factor_portfolio_credit_cdo_backus_foresi_wu_gram_charlier_yield_option_smile_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
}
