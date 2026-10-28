impl DeskWorkstation {
    pub fn fleming_remolona_macro_announcement_yield_curve_response_green_risk_shifting_convertible_warrant_debt_bai_wu_firm_fundamentals_anchored_cds_spread_elliott_siu_chan_regime_switching_heston_volatility_swap_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let vol = m.eq_vol.max(0.18) * (1.0 + credit_bump * 2.0);
        let fr = ql_curves::evaluate_fleming_remolona_macro_announcement_yield_curve_response(
            &ql_curves::FlemingRemolonaMacroAnnouncementSpec {
                macro_surprise_z: 1.45 + credit_bump * 25.0,
                stage1_public_info_sensitivity_bps: 6.80,
                stage2_order_flow_learning_bps: 3.20 + credit_bump * 40.0,
                maturity_years: 3.0,
                dealer_liquidity_withdrawal_intensity: 0.55 + credit_bump * 5.0,
            },
        );
        let grn = ql_fixed_income::evaluate_green_risk_shifting_convertible_warrant_debt(
            &ql_fixed_income::GreenRiskShiftingConvertibleSpec {
                safe_project_present_value: 120.0 - credit_bump * 400.0,
                debt_face_value: 78.0,
                speculative_project_variance: 0.28 + credit_bump * 4.0,
                conversion_participation_ratio: 0.36,
                deadweight_loss_intensity: 0.42,
            },
        );
        let bw = ql_credit::evaluate_bai_wu_firm_fundamentals_anchored_cds_spread(
            &ql_credit::BaiWuFundamentalsAnchoredCdsSpec {
                merton_distance_to_default: 2.35 - credit_bump * 15.0,
                operating_profitability_roa: 0.065,
                asset_tangibility_ratio: 0.48,
                option_implied_downside_skew: 0.42 + credit_bump * 4.0,
                observed_market_cds_bps: 145.0 + credit_bump * 2500.0,
            },
        );
        let esc = ql_vol::evaluate_elliott_siu_chan_regime_switching_heston_volatility_swap(
            &ql_vol::ElliottSiuChanRegimeHestonVolSwapSpec {
                initial_variance: vol * vol,
                calm_regime_theta: 0.032,
                stressed_regime_theta: 0.095 + credit_bump * 2.0,
                transition_rate_calm_to_stressed: 0.65 + credit_bump * 10.0,
                transition_rate_stressed_to_calm: 1.85,
                mean_reversion_vol_of_vol_scale: 2.20,
            },
        );
        let cm = ql_xva::evaluate_cooper_mello_risky_swap_wealth_transfer_default_spread(
            &ql_xva::CooperMelloRiskySwapWealthTransferSpec {
                risk_free_swap_rate: 0.042,
                risky_bond_credit_spread_bps: 165.0 + credit_bump * 3000.0,
                swap_rate_volatility: 0.22 + credit_bump * 2.0,
                firm_rate_correlation: -0.25,
                bondholder_pari_passu_dilution_share: 0.45,
            },
        );
        let rss = ql_commodities::evaluate_routledge_seppi_spatt_equilibrium_spark_spread_storage(
            &ql_commodities::RoutledgeSeppiSpattSparkStorageSpec {
                spot_natural_gas_price: 3.85 + credit_bump * 20.0,
                normalized_gas_inventory: 0.42,
                thermal_conversion_heat_rate: 7.60,
                electricity_peak_load_shock: 1.35 + credit_bump * 10.0,
                generation_capacity_tightness: 0.58,
            },
        );
        let bh = ql_fx::evaluate_bekaert_hodrick_predictable_fx_forward_excess_return(
            &ql_fx::BekaertHodrickPredictableFxSpec {
                forward_interest_differential: 0.024 + credit_bump * 0.5,
                dividend_yield_differential: 0.015,
                lagged_fx_excess_return: 0.008,
                cross_market_covariance_beta: 0.65 + credit_bump * 3.0,
                var_forecast_horizon_months: 6.0,
            },
        );
        let fg = ql_exotics::evaluate_figlewski_gao_adaptive_mesh_barrier_option(
            &ql_exotics::FiglewskiGaoAdaptiveMeshBarrierSpec {
                spot_price: 100.0,
                down_and_out_barrier: 88.0,
                strike_price: 102.0,
                volatility: vol,
                coarse_lattice_steps: 32.0,
                adaptive_mesh_refinement_level: 2.0,
            },
        );
        let lm = ql_portfolio::evaluate_lehmann_modest_apt_factor_mimicking_portfolio(
            &ql_portfolio::LehmannModestAptMimickingSpec {
                cross_sectional_beta_dispersion: 0.22,
                average_idiosyncratic_variance: 0.045 + credit_bump * 0.5,
                residual_heteroskedasticity_dispersion: 0.65 + credit_bump * 5.0,
                cross_section_asset_count: 250.0,
                true_factor_risk_premium: 0.058 + credit_bump,
            },
        );
        let de = ql_portfolio::evaluate_dufour_engle_waiting_time_duration_price_impact(
            &ql_portfolio::DufourEngleDurationPriceImpactSpec {
                inter_trade_waiting_duration_sec: 4.5,
                baseline_volume_impact_bps: 3.80 + credit_bump * 40.0,
                duration_information_sensitivity: 1.25,
                signed_trade_volume: 2.40,
                quote_revision_var_persistence: 0.36,
            },
        );
        let lh = ql_dml::evaluate_lee_hannig_infinite_activity_levy_small_jump_test(
            &ql_dml::LeeHannigSmallJumpTestSpec {
                standardized_intraday_return: 4.35 + credit_bump * 15.0,
                local_bipower_volatility: 0.19 + credit_bump,
                levy_activity_index_beta: 1.25,
                intraday_observations_count: 390.0,
                gumbel_threshold_multiplier: 2.97,
            },
        );
        let weil = ql_models::evaluate_weil_kreps_porteus_nonexpected_utility_risk_free_puzzle_sdf(
            &ql_models::WeilKrepsPorteusPuzzleSdfSpec {
                relative_risk_aversion_gamma: 12.0 + credit_bump * 40.0,
                intertemporal_substitution_psi: 0.85,
                time_discount_rate_rho: 0.015,
                consumption_growth_mean: 0.020,
                consumption_growth_volatility: 0.018 + credit_bump * 0.2,
            },
        );
        fr.total_announcement_yield_shift_bps * 0.25
            + grn.equilibrium_convertible_bond_value * 0.08
            + bw.fundamental_anchored_cds_bps * 0.05
            + esc.fair_volatility_swap_strike * 20.0
            + cm.equilibrium_swap_default_spread_bps * 0.06
            + rss.equilibrium_electricity_price * 0.12
            + bh.multi_step_cumulative_fx_excess_return * 12.0
            + fg.adaptive_mesh_barrier_price * 0.40
            + lm.gls_estimated_factor_risk_premium * 35.0
            + de.cumulative_permanent_price_impact_bps * 0.30
            + lh.large_jump_exceedance_score * 4.00
            + weil.risk_free_rate_puzzle_relief * 15.0
    }
    pub fn fleming_remolona_macro_announcement_yield_curve_response_green_risk_shifting_convertible_warrant_debt_bai_wu_firm_fundamentals_anchored_cds_spread_elliott_siu_chan_regime_switching_heston_volatility_swap_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::fleming_remolona_macro_announcement_yield_curve_response_green_risk_shifting_convertible_warrant_debt_bai_wu_firm_fundamentals_anchored_cds_spread_elliott_siu_chan_regime_switching_heston_volatility_swap_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn ashcraft_mcandrews_skeie_precautionary_reserves_interbank_hendershott_van_order_contingent_claims_mortgage_refinancing_pykhtin_multi_factor_gaussian_copula_granularity_cdo_fouque_lorig_sircar_second_order_multiscale_vol_smile_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let vol = m.eq_vol.max(0.18) * (1.0 + credit_bump * 2.0);
        let ams = ql_curves::evaluate_ashcraft_mcandrews_skeie_precautionary_reserves_interbank(
            &ql_curves::AshcraftMcAndrewsSkeiePrecautionaryReservesSpec {
                payment_shock_volatility_bn: 8.5 + credit_bump * 100.0,
                interbank_credit_reluctance: 0.48 + credit_bump * 8.0,
                discount_window_stigma_bps: 85.0 + credit_bump * 500.0,
                aggregate_excess_reserves_bn: 24.0,
                morning_hoarding_weight: 0.62,
            },
        );
        let hvo =
            ql_fixed_income::evaluate_hendershott_van_order_contingent_claims_mortgage_refinancing(
                &ql_fixed_income::HendershottVanOrderMortgageSpec {
                    contract_coupon_rate: 0.065,
                    current_market_mortgage_rate: 0.052 + credit_bump,
                    interest_rate_volatility: 0.014 + credit_bump * 0.2,
                    refinancing_transaction_cost_pct: 0.022,
                    exogenous_turnover_hazard: 0.06,
                },
            );
        let pyk = ql_credit::evaluate_pykhtin_multi_factor_gaussian_copula_granularity_cdo(
            &ql_credit::PykhtinMultiFactorCdoSpec {
                portfolio_default_probability: 0.025 + credit_bump,
                intra_sector_correlation: 0.24 + credit_bump * 2.0,
                inter_sector_correlation: 0.55 + credit_bump * 2.0,
                effective_sector_count: 6.0,
                effective_obligor_count: 160.0,
            },
        );
        let fls = ql_vol::evaluate_fouque_lorig_sircar_second_order_multiscale_vol_smile(
            &ql_vol::FouqueLorigSircarMultiscaleSmileSpec {
                effective_homogenized_vol: vol,
                log_moneyness: -0.12,
                time_to_maturity: 0.75,
                fast_factor_skew_v3: -0.028 - credit_bump,
                slow_factor_skew_v1: -0.018,
                second_order_curvature_c2: 0.016 + credit_bump * 0.5,
            },
        );
        let ls = ql_xva::evaluate_lipton_sepp_structural_correlated_jump_cds_cva(
            &ql_xva::LiptonSeppStructuralJumpCdsCvaSpec {
                reference_distance_to_default: 2.10 - credit_bump * 10.0,
                counterparty_distance_to_default: 2.35 - credit_bump * 10.0,
                diffusive_asset_correlation: 0.42 + credit_bump * 2.0,
                simultaneous_downward_jump_intensity: 0.045 + credit_bump,
                reference_cds_lgd_notional: 25.0,
            },
        );
        let wrk = ql_commodities::evaluate_working_supply_of_storage_negative_cost_carry_curve(
            &ql_commodities::WorkingSupplyOfStorageSpec {
                spot_commodity_price: 76.0 + credit_bump * 200.0,
                commercial_inventory_ratio: 0.14,
                full_physical_carry_rate: 0.085 + credit_bump,
                working_scarcity_curvature: 0.28,
                calendar_spread_horizon_years: 0.50,
            },
        );
        let dum = ql_fx::evaluate_dumas_spatially_separated_shipping_cost_real_fx(
            &ql_fx::DumasSpatiallySeparatedRealFxSpec {
                log_capital_stock_imbalance: 0.065 + credit_bump * 2.0,
                iceberg_shipping_cost_rate: 0.12,
                relative_risk_aversion: 2.20,
                productivity_shock_volatility: 0.085 + credit_bump,
                capital_productivity_drift: 0.075,
            },
        );
        let bkr = ql_exotics::evaluate_bauer_kling_russ_universal_variable_annuity_gmb_ratchet(
            &ql_exotics::BauerKlingRussUniversalGmbSpec {
                subaccount_fund_volatility: vol,
                guaranteed_minimum_rollup_rate: 0.030,
                annual_ratchet_step_up_weight: 0.65,
                rider_fee_rate: 0.015,
                dynamic_surrender_rationality: 0.45 + credit_bump * 5.0,
            },
        );
        let wac = ql_portfolio::evaluate_wachter_exact_complete_market_mean_reverting_allocation(
            &ql_portfolio::WachterMeanRevertingAllocationSpec {
                current_sharpe_ratio_state: 0.36 + credit_bump * 2.0,
                long_run_sharpe_ratio: 0.34,
                sharpe_mean_reversion_speed: 0.25,
                return_volatility: vol,
                risk_aversion_gamma: 4.5,
                remaining_horizon_years: 10.0,
            },
        );
        let km = ql_portfolio::evaluate_keim_madhavan_upstairs_block_information_leakage_impact(
            &ql_portfolio::KeimMadhavanUpstairsBlockLeakageSpec {
                block_fraction_shares_outstanding: 0.035,
                upstairs_search_days: 2.5 + credit_bump * 20.0,
                information_leakage_intensity: 0.45,
                stock_return_volatility: vol,
                dealer_inventory_risk_aversion: 1.35 + credit_bump * 10.0,
            },
        );
        let tod = ql_dml::evaluate_todorov_multipower_characteristic_jump_stochastic_vol(
            &ql_dml::TodorovCharacteristicJumpStochVolSpec {
                realized_quadratic_variation: 0.048 + credit_bump * 0.5,
                realized_bipower_variation: 0.034,
                realized_tripower_quarticity: 0.0018 + credit_bump * 0.02,
                characteristic_transform_frequency: 2.50,
                diffusive_variance_autocorrelation: 0.76,
            },
        );
        let con = ql_models::evaluate_constantinides_internal_habit_persistence_equity_puzzle_sdf(
            &ql_models::ConstantinidesInternalHabitSdfSpec {
                utility_curvature_gamma: 2.20,
                habit_to_consumption_ratio: 0.72 + credit_bump * 2.0,
                habit_decay_rate_a: 0.45,
                habit_formation_parameter_b: 0.32,
                consumption_growth_volatility: 0.018 + credit_bump * 0.2,
            },
        );
        ams.intraday_fed_funds_volatility_bps * 0.15
            + hvo.callable_mortgage_price_pct * 0.08
            + pyk.total_multi_factor_credit_var * 20.0
            + fls.total_second_order_implied_vol * 18.0
            + ls.total_structural_jump_cds_cva * 2.50
            + wrk.equilibrium_futures_price * 0.12
            + dum.conditional_real_fx_volatility * 15.0
            + bkr.fair_equilibrium_rider_fee_bps * 0.04
            + wac.total_optimal_equity_weight * 8.00
            + km.total_initiation_to_trade_cost_bps * 0.20
            + tod.gmm_characteristic_efficiency_score * 6.00
            + con.internal_habit_equity_risk_premium * 40.0
    }
    pub fn ashcraft_mcandrews_skeie_precautionary_reserves_interbank_hendershott_van_order_contingent_claims_mortgage_refinancing_pykhtin_multi_factor_gaussian_copula_granularity_cdo_fouque_lorig_sircar_second_order_multiscale_vol_smile_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::ashcraft_mcandrews_skeie_precautionary_reserves_interbank_hendershott_van_order_contingent_claims_mortgage_refinancing_pykhtin_multi_factor_gaussian_copula_granularity_cdo_fouque_lorig_sircar_second_order_multiscale_vol_smile_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn balduzzi_bertola_foresi_target_change_term_structure_vu_nonconvertible_bond_call_delay_wealth_transfer_qiu_yu_endogenous_dealer_depth_cds_liquidity_bernard_cui_discrete_sampling_variance_swap_asymptotics_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let vol = m.eq_vol.max(0.18) * (1.0 + credit_bump * 2.0);
        let bbf = ql_curves::evaluate_balduzzi_bertola_foresi_target_change_term_structure(
            &ql_curves::BalduzziBertolaForesiTargetTermStructureSpec {
                current_target_rate_bps: 425.0 + credit_bump * 500.0,
                target_change_arrival_hazard: 2.40 + credit_bump * 10.0,
                expected_target_step_bps: 25.0,
                expectations_error_persistence: 0.58 + credit_bump * 4.0,
                maturity_years: 0.50,
            },
        );
        let vu = ql_fixed_income::evaluate_vu_nonconvertible_bond_call_delay_wealth_transfer(
            &ql_fixed_income::VuNonconvertibleBondCallDelaySpec {
                straight_bond_value_pct: 108.5 - credit_bump * 100.0,
                contractual_call_price_pct: 103.5,
                refunding_transaction_cost_pct: 1.85 + credit_bump * 20.0,
                covenant_relief_tax_gain_pct: 1.40,
                interest_rate_volatility: 0.015 + credit_bump * 0.2,
            },
        );
        let qy = ql_credit::evaluate_qiu_yu_endogenous_dealer_depth_cds_liquidity(
            &ql_credit::QiuYuEndogenousCdsLiquiditySpec {
                distinct_quoting_dealers: 6.5 - credit_bump * 50.0,
                informed_hedger_share: 0.28 + credit_bump * 5.0,
                fundamental_credit_spread_bps: 155.0 + credit_bump * 2000.0,
                dealer_entry_cost_bps: 18.0,
                hedging_demand_volatility: 0.35 + credit_bump * 3.0,
            },
        );
        let bc = ql_vol::evaluate_bernard_cui_discrete_sampling_variance_swap_asymptotics(
            &ql_vol::BernardCuiDiscreteVarianceSwapSpec {
                continuous_variance_swap_strike: vol * vol,
                initial_instantaneous_variance: 0.042 + credit_bump * 0.5,
                vol_of_variance_xi: 0.45 + credit_bump * 3.0,
                spot_vol_correlation_rho: -0.70,
                discrete_observation_count: 52.0,
                risk_free_rate: 0.035,
            },
        );
        let hw = ql_xva::evaluate_hull_white_fva_dva_funding_spread_irrelevance_wedge(
            &ql_xva::HullWhiteFvaDvaIrrelevanceWedgeSpec {
                expected_funding_exposure: 24.0 + credit_bump * 100.0,
                dealer_total_funding_spread_bps: 135.0 + credit_bump * 1500.0,
                dealer_default_risk_spread_bps: 90.0 + credit_bump * 1000.0,
                effective_funding_maturity: 4.5,
                dva2_accounting_offset_fraction: 0.35,
            },
        );
        let bg = ql_commodities::evaluate_borovkova_geman_seasonal_forward_curve_commodity_spread(
            &ql_commodities::BorovkovaGemanSeasonalForwardSpreadSpec {
                geometric_average_forward_price: 4.20 + credit_bump * 20.0,
                stochastic_convenience_spread: 0.08 + credit_bump,
                seasonal_amplitude: 0.18,
                delivery_phase_radians: 0.35,
                spread_mean_reversion_rate: 1.45,
            },
        );
        let fr = ql_fx::evaluate_flood_rose_virtual_fundamentals_exchange_rate_regime(
            &ql_fx::FloodRoseVirtualFundamentalsFxSpec {
                traditional_fundamental_volatility: 0.032,
                money_demand_interest_elasticity: 0.50,
                floating_regime_portfolio_shift_vol: 0.115 + credit_bump * 2.0,
                peg_commitment_intensity: 0.20,
                interest_differential_volatility: 0.018 + credit_bump * 0.5,
            },
        );
        let carr = ql_exotics::evaluate_carr_protected_paris_corridor_barrier_extension(
            &ql_exotics::CarrProtectedBarrierExtensionSpec {
                spot_price: 100.0,
                knock_out_barrier: 86.0,
                strike_price: 100.0,
                volatility: vol,
                protection_window_fraction: 0.25 + credit_bump * 2.0,
            },
        );
        let ch = ql_portfolio::evaluate_cherny_weighted_var_concave_distortion_capital_allocation(
            &ql_portfolio::ChernyWeightedVarAllocationSpec {
                subportfolio_loss_volatility: 22.0 + credit_bump * 100.0,
                aggregate_portfolio_volatility: 110.0 + credit_bump * 500.0,
                tail_correlation_with_portfolio: 0.58 + credit_bump * 3.0,
                distortion_concavity_gamma: 0.75,
                base_tail_probability: 0.025,
            },
        );
        let jkl = ql_portfolio::evaluate_jones_kaul_lipson_trade_frequency_versus_size_volatility(
            &ql_portfolio::JonesKaulLipsonTradeFrequencyVolSpec {
                daily_transaction_count_k: 4.2 + credit_bump * 30.0,
                average_trade_size_hundreds: 5.5,
                baseline_return_volatility_bps: 45.0 + credit_bump * 400.0,
                transaction_frequency_sensitivity: 38.0,
                conditional_trade_size_sensitivity: 2.4,
            },
        );
        let zh = ql_dml::evaluate_zhang_multiscale_realized_volatility_efficient_estimator(
            &ql_dml::ZhangMultiscaleRealizedVolSpec {
                all_tick_realized_variance: 0.068 + credit_bump * 0.6,
                coarse_subsampled_realized_variance: 0.036 + credit_bump * 0.3,
                integrated_quarticity: 0.0016,
                total_tick_count: 4800.0,
                multiscale_grid_count: 18.0,
            },
        );
        let lab =
            ql_models::evaluate_labadie_stochastic_inflation_cash_in_advance_equity_premium_sdf(
                &ql_models::LabadieStochasticInflationSdfSpec {
                    relative_risk_aversion_gamma: 4.5,
                    real_consumption_volatility: 0.020 + credit_bump * 0.2,
                    inflation_volatility: 0.018 + credit_bump * 0.2,
                    real_inflation_correlation: -0.45,
                    expected_inflation_rate: 0.025 + credit_bump,
                },
            );
        bbf.equilibrium_maturity_yield_bps * 0.02
            + vu.bondholder_announcement_wealth_transfer_pct * 0.45
            + qy.total_equilibrium_cds_spread_bps * 0.04
            + bc.discrete_variance_swap_vol_points * 0.30
            + hw.shareholder_economic_valuation_wedge * 2.50
            + bg.seasonal_forward_price * 1.20
            + fr.virtual_fundamental_volatility * 15.0
            + carr.protected_barrier_option_price * 0.35
            + ch.cherny_allocated_capital * 0.10
            + jkl.total_daily_volatility_bps * 0.05
            + zh.msrv_asymptotic_standard_error * 50.0
            + lab.equilibrium_nominal_bond_yield * 12.0
    }
    pub fn balduzzi_bertola_foresi_target_change_term_structure_vu_nonconvertible_bond_call_delay_wealth_transfer_qiu_yu_endogenous_dealer_depth_cds_liquidity_bernard_cui_discrete_sampling_variance_swap_asymptotics_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::balduzzi_bertola_foresi_target_change_term_structure_vu_nonconvertible_bond_call_delay_wealth_transfer_qiu_yu_endogenous_dealer_depth_cds_liquidity_bernard_cui_discrete_sampling_variance_swap_asymptotics_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn demiralp_preslopsky_whitesell_fed_funds_intraday_regime_constantinides_competitive_block_warrant_conversion_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo_derman_kani_stochastic_implied_tree_surface_drift_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let vol = m.eq_vol.max(0.18) * (1.0 + credit_bump * 2.0);
        let dpw = ql_curves::evaluate_demiralp_preslopsky_whitesell_fed_funds_intraday_regime(
            &ql_curves::DemiralpPreslopskyWhitesellIntradayFedFundsSpec {
                late_afternoon_flow_volatility_bps: 16.5 + credit_bump * 150.0,
                daylight_overdraft_fee_bps: 36.0 + credit_bump * 200.0,
                settlement_day_urgency_weight: 0.55 + credit_bump * 5.0,
                morning_omo_injection_bn: 6.5,
                brokered_market_share: 0.60,
            },
        );
        let cw = ql_fixed_income::evaluate_constantinides_competitive_block_warrant_conversion(
            &ql_fixed_income::ConstantinidesCompetitiveBlockWarrantSpec {
                firm_equity_value_per_share: 52.0 - credit_bump * 100.0,
                conversion_strike_price: 48.0,
                warrant_dilution_fraction: 0.25,
                dividend_payout_rate: 0.035,
                firm_asset_volatility: vol,
            },
        );
        let grd = ql_credit::evaluate_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo(
            &ql_credit::GordyAsrfPortfolioInvariantCdoSpec {
                unconditional_default_probability: 0.020 + credit_bump,
                loss_given_default: 0.45 + credit_bump * 3.0,
                systemic_asset_correlation: 0.18 + credit_bump * 2.0,
                herfindahl_exposure_index: 0.012,
                systematic_lgd_sensitivity: 0.25,
            },
        );
        let dk = ql_vol::evaluate_derman_kani_stochastic_implied_tree_surface_drift(
            &ql_vol::DermanKaniStochasticImpliedTreeSpec {
                base_local_volatility: vol,
                local_variance_factor_volatility: 0.32 + credit_bump * 2.0,
                spot_surface_correlation: -0.65,
                log_moneyness: -0.15,
                time_to_maturity: 1.0,
            },
        );
        let hl = ql_xva::evaluate_huge_lando_rating_based_two_sided_swap_credit(
            &ql_xva::HugeLandoRatingBasedSwapSpec {
                payer_default_intensity_bps: 180.0 + credit_bump * 1500.0,
                receiver_default_intensity_bps: 45.0,
                rating_downgrade_trigger_intensity: 0.40 + credit_bump * 4.0,
                swap_rate_volatility_bps: 85.0 + credit_bump * 500.0,
                swap_maturity_years: 5.0,
            },
        );
        let hir = ql_commodities::evaluate_hirshleifer_producer_quantity_risk_futures_premium(
            &ql_commodities::HirshleiferProducerQuantityFuturesSpec {
                spot_price_volatility: 0.28 + credit_bump * 2.0,
                output_quantity_volatility: 0.16,
                price_quantity_correlation: -0.35,
                speculator_entry_cost: 0.012 + credit_bump * 0.2,
                producer_risk_aversion: 2.40,
            },
        );
        let or_fx = ql_fx::evaluate_obstfeld_rogoff_redux_net_foreign_asset_exchange_rate(
            &ql_fx::ObstfeldRogoffReduxFxSpec {
                relative_money_supply_shock: 0.050 + credit_bump,
                variety_substitution_elasticity_theta: 6.0,
                intertemporal_wealth_multiplier: 20.0,
                initial_net_foreign_asset_ratio: 0.08,
                short_run_price_rigidity: 0.75,
            },
        );
        let tl = ql_exotics::evaluate_tanskanen_lukkarinen_participating_bonus_ratchet_cliquet(
            &ql_exotics::TanskanenLukkarinenParticipatingBonusSpec {
                guaranteed_technical_rate: 0.025,
                reference_portfolio_volatility: vol,
                surplus_bonus_participation: 0.75,
                reserve_smoothing_speed: 0.55,
                market_risk_free_rate: 0.038 + credit_bump,
            },
        );
        let brb =
            ql_portfolio::evaluate_barberis_parameter_uncertainty_predictable_long_run_allocation(
                &ql_portfolio::BarberisParameterUncertaintyAllocationSpec {
                    point_estimate_excess_return: 0.062,
                    point_estimate_return_variance: vol * vol,
                    predictability_mean_reversion_strength: 0.24,
                    posterior_parameter_uncertainty_variance: 0.0008 + credit_bump * 0.02,
                    relative_risk_aversion: 5.0,
                    investment_horizon_years: 10.0,
                },
            );
        let hlm = ql_portfolio::evaluate_holthausen_leftwich_mayers_block_speed_permanent_temporary(
            &ql_portfolio::HolthausenLeftwichMayersBlockSpeedSpec {
                block_to_adv_ratio: 0.25 + credit_bump * 2.0,
                post_block_elapsed_trades: 3.0,
                specialist_recovery_speed: 0.85,
                seller_initiated_asymmetry_weight: 0.60,
                information_signal_ratio: 0.70 + credit_bump * 3.0,
            },
        );
        let cc = ql_dml::evaluate_curci_corsi_discrete_sine_transform_realized_volatility(
            &ql_dml::CurciCorsiDiscreteSineRealizedVolSpec {
                low_frequency_sine_energy: 0.038 + credit_bump * 0.4,
                high_frequency_sine_energy: 0.024 + credit_bump * 0.2,
                retained_sine_mode_count: 45.0,
                total_observation_count: 1800.0,
                spectral_shrinkage_weight: 0.68,
            },
        );
        let jrm = ql_models::evaluate_jermann_production_capital_adjustment_habit_sdf(
            &ql_models::JermannProductionCapitalAdjustmentSdfSpec {
                capital_adjustment_curvature: 4.30 + credit_bump * 20.0,
                habit_persistence_parameter: 0.82,
                utility_curvature_tau: 5.0,
                tfp_shock_volatility: 0.015 + credit_bump * 0.2,
                equity_leverage_multiplier: 1.65,
            },
        );
        dpw.late_afternoon_volatility_bps * 0.15
            + cw.competitive_equilibrium_warrant_value * 0.35
            + grd.total_finite_portfolio_capital * 20.0
            + dk.stochastic_tree_implied_volatility * 18.0
            + hl.rating_adjusted_swap_spread_bps * 0.12
            + hir.total_equilibrium_futures_risk_premium * 12.0
            + or_fx.equilibrium_exchange_rate_depreciation * 35.0
            + tl.total_fair_contract_value_pct * 0.06
            + brb.bayesian_uncertainty_adjusted_weight * 8.00
            + hlm.total_remaining_impact_at_k_bps * 0.15
            + cc.dst_integrated_variance_estimate * 40.0
            + jrm.production_equity_risk_premium_pct * 0.50
    }
    pub fn demiralp_preslopsky_whitesell_fed_funds_intraday_regime_constantinides_competitive_block_warrant_conversion_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo_derman_kani_stochastic_implied_tree_surface_drift_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::demiralp_preslopsky_whitesell_fed_funds_intraday_regime_constantinides_competitive_block_warrant_conversion_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo_derman_kani_stochastic_implied_tree_surface_drift_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn poole_rasche_thornton_market_anticipation_monetary_policy_ederington_stock_refunding_call_optimal_delay_yield_campbell_taksler_idiosyncratic_equity_volatility_credit_spread_itkin_carr_generalized_power_levy_variance_swap_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let vol = m.eq_vol.max(0.18) * (1.0 + credit_bump * 2.0);
        let prt = ql_curves::evaluate_poole_rasche_thornton_market_anticipation_monetary_policy(
            &ql_curves::PooleRascheThorntonPolicyAnticipationSpec {
                unanticipated_target_shock_bps: 25.0 + credit_bump * 200.0,
                anticipated_target_change_bps: 50.0,
                policy_shock_variance_bps2: 144.0,
                futures_noise_variance_bps2: 36.0 + credit_bump * 300.0,
                maturity_years: 2.0,
            },
        );
        let es = ql_fixed_income::evaluate_ederington_stock_refunding_call_optimal_delay_yield(
            &ql_fixed_income::EderingtonStockRefundingCallDelaySpec {
                bond_coupon_rate: 0.072,
                prevailing_refunding_yield: 0.052 + credit_bump * 0.5,
                interest_rate_volatility: 0.014 + credit_bump * 0.2,
                notice_and_refunding_friction: 0.022,
                remaining_maturity_years: 8.0,
            },
        );
        let ct = ql_credit::evaluate_campbell_taksler_idiosyncratic_equity_volatility_credit_spread(
            &ql_credit::CampbellTakslerIdiosyncraticVolCreditSpec {
                idiosyncratic_equity_volatility: 0.34 + credit_bump * 3.0,
                market_equity_volatility: vol,
                financial_leverage_ratio: 0.42 + credit_bump * 2.0,
                interest_coverage_ratio: 4.5,
                operating_return_on_assets: 0.085,
            },
        );
        let ic = ql_vol::evaluate_itkin_carr_generalized_power_levy_variance_swap(
            &ql_vol::ItkinCarrGeneralizedPowerVarswapSpec {
                diffusive_variance_rate: vol * vol,
                jump_arrival_intensity: 1.8 + credit_bump * 10.0,
                mean_squared_jump_size: 0.008,
                fourth_jump_moment: 0.00025,
                variation_power_exponent: 0.5,
                maturity_years: 1.0,
            },
        );
        let litz = ql_xva::evaluate_litzenberger_swap_default_insensitivity_asymmetric_reset_cva(
            &ql_xva::LitzenbergerSwapDefaultInsensitivitySpec {
                corporate_bond_credit_spread_bps: 160.0 + credit_bump * 1500.0,
                swap_rate_volatility: 0.22 + credit_bump * 2.0,
                initial_swap_rate: 0.045,
                reset_frequency_per_year: 4.0,
                swap_maturity_years: 5.0,
            },
        );
        let ff = ql_commodities::evaluate_fama_french_business_cycle_metals_inventory_spread(
            &ql_commodities::FamaFrenchBusinessCycleMetalsSpreadSpec {
                relative_inventory_ratio: 0.68 - credit_bump * 2.0,
                baseline_forward_volatility: 0.20 + credit_bump,
                industrial_demand_cycle_shock: 0.45,
                inventory_mean_reversion_speed: 1.4,
                contract_maturity_years: 1.0,
            },
        );
        let krug = ql_fx::evaluate_krugman_target_zone_honeymoon_smooth_pasting_fx_band(
            &ql_fx::KrugmanTargetZoneHoneymoonFxSpec {
                current_fundamental: 0.045 + credit_bump * 0.5,
                upper_fundamental_boundary: 0.08,
                fundamental_volatility: 0.06 + credit_bump * 0.5,
                interest_rate_semi_elasticity: 2.5,
                fundamental_drift: 0.005,
            },
        );
        let llh = ql_exotics::evaluate_lo_lee_hui_time_dependent_moving_barrier_mirror_bound(
            &ql_exotics::LoLeeHuiMovingBarrierMirrorBoundSpec {
                spot: 100.0,
                strike: 100.0,
                initial_lower_barrier: 82.0,
                barrier_growth_rate: 0.02,
                rms_volatility: vol,
                maturity_years: 1.0,
            },
        );
        let jst =
            ql_portfolio::evaluate_jouini_schachermayer_touzi_law_invariant_inf_convolution_risk(
                &ql_portfolio::JouiniSchachermayerTouziInfConvolutionSpec {
                    aggregate_loss_volatility: 1.8 + credit_bump * 10.0,
                    agent1_risk_tolerance: 1.2,
                    agent2_risk_tolerance: 2.4,
                    tail_quantile_alpha: 0.95,
                    expected_aggregate_loss: 0.35 + credit_bump * 2.0,
                },
            );
        let sj =
            ql_portfolio::evaluate_subramanian_jarrow_liquidity_discount_block_execution_horizon(
                &ql_portfolio::SubramanianJarrowLiquidityDiscountSpec {
                    block_shares: 250_000.0,
                    execution_impact_coefficient: 0.045 + credit_bump * 0.5,
                    asset_volatility: vol,
                    trader_risk_aversion: 2.5,
                    mark_to_market_price: 50.0,
                },
            );
        let mz = ql_dml::evaluate_mykland_zhang_anova_diffusion_discretization_volatility(
            &ql_dml::MyklandZhangAnovaDiffusionVolSpec {
                raw_discrete_residual_ss: 0.024 + credit_bump * 0.2,
                covariate_integrated_quarticity: 0.006,
                slope_curvature_variation: 0.18 + credit_bump,
                sample_size_n: 390.0,
                horizon_days: 5.0,
            },
        );
        let hst = ql_models::evaluate_hansen_sargent_tallarini_robust_permanent_income_pricing_sdf(
            &ql_models::HansenSargentTallariniRobustPricingSdfSpec {
                consumption_growth_volatility: 0.018 + credit_bump * 0.2,
                baseline_risk_aversion: 2.0,
                robustness_sensitivity_inverse_theta: 12.0 + credit_bump * 50.0,
                subjective_discount_rate: 0.025,
                detection_sample_years: 50.0,
            },
        );
        prt.predicted_yield_change_bps * 0.20
            + es.callable_bond_price_pct * 0.04
            + ct.total_credit_spread_bps * 0.02
            + ic.fair_power_variation_strike * 10.0
            + litz.reset_attenuated_swap_credit_bps * 1.50
            + ff.interest_adjusted_basis_pct * 0.40
            + krug.target_zone_exchange_rate * 25.0
            + llh.moving_barrier_call_price * 0.25
            + jst.inf_convolution_shared_risk * 1.20
            + sj.liquidity_haircut_pct * 0.50
            + mz.bias_corrected_residual_qv * 50.0
            + hst.robust_market_price_of_risk * 12.0
    }
    pub fn poole_rasche_thornton_market_anticipation_monetary_policy_ederington_stock_refunding_call_optimal_delay_yield_campbell_taksler_idiosyncratic_equity_volatility_credit_spread_itkin_carr_generalized_power_levy_variance_swap_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::poole_rasche_thornton_market_anticipation_monetary_policy_ederington_stock_refunding_call_optimal_delay_yield_campbell_taksler_idiosyncratic_equity_volatility_credit_spread_itkin_carr_generalized_power_levy_variance_swap_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
}
