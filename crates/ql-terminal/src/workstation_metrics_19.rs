impl DeskWorkstation {
    pub fn buraschi_jiltsov_monetary_habit_inflation_risk_premium_kish_livingston_callable_debt_determinants_value_forte_pena_stock_implied_cds_price_discovery_carr_pelts_convexity_free_implied_volatility_surface_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.045) + credit_bump;
        let vol = m.eq_vol.max(0.14) * (1.0 + credit_bump * 2.0);
        let bj = ql_curves::evaluate_buraschi_jiltsov_monetary_habit_inflation_risk_premium(
            &ql_curves::BuraschiJiltsovMonetaryHabitSpec {
                real_short_rate: 0.022 + credit_bump * 0.5,
                expected_inflation_rate: 0.028 + credit_bump * 0.8,
                habit_surplus_consumption_ratio: (0.085 - credit_bump * 1.2).max(0.02),
                monetary_growth_volatility: 0.034 + credit_bump * 0.5,
                maturity_years: 10.0,
            },
        );
        let kl = ql_fixed_income::evaluate_kish_livingston_callable_debt_determinants_value(
            &ql_fixed_income::KishLivingstonCallableBondSpec {
                benchmark_treasury_yield: rate.max(0.01),
                interest_rate_volatility: 0.015 + credit_bump * 0.4,
                call_deferment_years: 5.0,
                maturity_years: 15.0,
                corporate_credit_spread: 0.0135 + credit_bump,
            },
        );
        let fp = ql_credit::evaluate_forte_pena_stock_implied_cds_price_discovery(
            &ql_credit::FortePenaStockCdsDiscoverySpec {
                stock_implied_credit_spread_bps: 148.0 + credit_bump * 1500.0,
                observed_cds_spread_bps: 132.0 + credit_bump * 1000.0,
                cash_bond_credit_spread_bps: 156.0 + credit_bump * 1200.0,
                cds_error_correction_speed: 0.34,
                bond_error_correction_speed: 0.52,
            },
        );
        let cp = ql_vol::evaluate_carr_pelts_convexity_free_implied_volatility_surface(
            &ql_vol::CarrPeltsConvexityFreeVolSpec {
                atm_total_variance_clock: 0.045 + credit_bump * 0.5,
                standardized_moneyness_z: -0.85,
                left_tail_asymmetry_alpha: 0.28 + credit_bump * 1.2,
                wing_convexity_nu: 0.42,
                maturity_years: 1.0,
            },
        );
        let ruiz = ql_xva::evaluate_ruiz_xva_desk_dynamic_wrong_way_multiplier(
            &ql_xva::RuizXvaDeskWrongWaySpec {
                independent_baseline_epe: 14.5 + credit_bump * 40.0,
                exposure_profile_volatility: 8.2,
                counterparty_hazard_rate: 0.024 + credit_bump * 0.8,
                credit_hazard_log_volatility: 0.55,
                market_credit_correlation: 0.48 + credit_bump * 2.0,
                maturity_years: 5.0,
            },
        );
        let pj = ql_commodities::evaluate_pirrong_jermakyan_power_load_weather_forward_skew(
            &ql_commodities::PirrongJermakyanPowerLoadSpec {
                normalized_system_load: 0.84 + credit_bump * 1.2,
                marginal_fuel_gas_price: 4.20 + credit_bump * 10.0,
                load_weather_volatility: 0.095,
                market_price_of_load_risk: 0.38,
                heat_rate_convexity_exponent: 6.5,
            },
        );
        let md = ql_fx::evaluate_muller_dacorogna_harch_multi_horizon_fx_volatility(
            &ql_fx::MullerDacorognaHarchFxSpec {
                intraday_dealer_return_sq: 0.012 + credit_bump * 0.2,
                medium_horizon_return_sq: 0.014,
                coarse_macro_return_sq: 0.018 + credit_bump * 0.4,
                coarse_to_fine_transmission: 0.46,
                baseline_fx_variance: 0.0025,
            },
        );
        let rz = ql_exotics::evaluate_rogers_zane_time_changed_curved_barrier_option(
            &ql_exotics::RogersZaneTimeChangedBarrierSpec {
                spot_price: 100.0,
                strike_price: 98.0,
                initial_lower_barrier: 84.0,
                barrier_curvature_slope: 0.06,
                integrated_variance_clock: vol * vol,
                risk_free_rate: rate.max(0.01),
            },
        );
        let tas = ql_portfolio::evaluate_tasche_euler_expected_shortfall_capital_allocation(
            &ql_portfolio::TascheEulerCapitalAllocationSpec {
                subportfolio_weight: 0.25,
                subportfolio_volatility: 0.22 + credit_bump * 1.5,
                rest_of_portfolio_volatility: 0.15,
                portfolio_tail_correlation: 0.58 + credit_bump * 2.0,
                subportfolio_expected_return: 0.038,
            },
        );
        let ps = ql_portfolio::evaluate_parlour_seppi_intermarket_liquidity_competition(
            &ql_portfolio::ParlourSeppiLiquidityCompetitionSpec {
                specialist_cost_advantage: 0.18,
                electronic_lob_depth: (1.45 - credit_bump * 5.0).max(0.2),
                routing_friction_cost: 0.08 + credit_bump * 0.5,
                large_order_arrival_share: 0.36,
            },
        );
        let bnv = ql_dml::evaluate_barndorff_nielsen_veraart_stochastic_vol_of_vol(
            &ql_dml::BarndorffNielsenVeraartVolOfVolSpec {
                local_spot_variance: 0.038 + credit_bump * 0.2,
                realized_variance_of_variance: 0.0042 + credit_bump * 0.05,
                local_window_block_size: 24.0,
                vol_of_vol_leverage_correlation: 0.52,
            },
        );
        let bky = ql_models::evaluate_bansal_kiku_yaron_cash_flow_volatility_lrr_sdf(
            &ql_models::BansalKikuYaronLrrConfig {
                expected_growth_persistence_rho: 0.975,
                stochastic_volatility_persistence_nu: 0.988,
                risk_aversion_gamma: 7.5 + credit_bump * 20.0,
                intertemporal_substitution_psi: 1.5,
                dividend_leverage_phi: 3.2,
            },
        );
        bj.nominal_habit_bond_yield * 35.0
            + kl.callable_corporate_yield * 30.0
            + fp.vecm_adjusted_cds_spread_bps * 0.04
            + cp.carr_pelts_implied_volatility * 20.0
            + ruiz.total_wrong_way_cva * 1.50
            + pj.equilibrium_power_forward_price * 0.10
            + md.harch_annualized_volatility * 25.0
            + rz.rogers_zane_curved_barrier_value * 0.40
            + tas.subportfolio_euler_rorac * 15.0
            + ps.intermarket_liquidity_index * 4.00
            + bnv.stochastic_vol_of_vol_tail_index * 2.50
            + bky.total_lrr_equity_premium_bps * 0.02
    }
    pub fn buraschi_jiltsov_monetary_habit_inflation_risk_premium_kish_livingston_callable_debt_determinants_value_forte_pena_stock_implied_cds_price_discovery_carr_pelts_convexity_free_implied_volatility_surface_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::buraschi_jiltsov_monetary_habit_inflation_risk_premium_kish_livingston_callable_debt_determinants_value_forte_pena_stock_implied_cds_price_discovery_carr_pelts_convexity_free_implied_volatility_surface_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn afonso_lagos_otc_fed_funds_search_bargaining_ambrose_buttimer_embedded_mortgage_default_prepayment_krekel_distressed_stochastic_recovery_cdo_tranche_romano_touzi_correlated_stochastic_vol_smile_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.045) + credit_bump;
        let vol = m.eq_vol.max(0.14) * (1.0 + credit_bump * 2.0);
        let al = ql_curves::evaluate_afonso_lagos_otc_fed_funds_search_bargaining(
            &ql_curves::AfonsoLagosFedFundsSearchSpec {
                discount_window_penalty_rate: 0.055 + credit_bump,
                interest_on_reserves_rate: 0.048,
                otc_meeting_intensity: 3.2,
                aggregate_excess_reserve_ratio: 0.15 - credit_bump * 2.0,
                reserve_imbalance_dispersion: 0.24 + credit_bump,
            },
        );
        let ab = ql_fixed_income::evaluate_ambrose_buttimer_embedded_mortgage_default_prepayment(
            &ql_fixed_income::AmbroseButtimerMortgageOptionsSpec {
                current_loan_to_value: 0.86 + credit_bump * 2.0,
                refinancing_rate_incentive: 0.011 - credit_bump * 0.5,
                house_price_volatility: 0.14 + credit_bump,
                interest_rate_volatility: 0.015,
                remaining_duration_years: 6.0,
            },
        );
        let kre = ql_credit::evaluate_krekel_distressed_stochastic_recovery_cdo_tranche(
            &ql_credit::KrekelStochasticRecoveryCdoSpec {
                portfolio_default_probability: 0.12 + credit_bump * 2.0,
                baseline_mean_recovery: 0.40,
                asset_default_correlation: 0.38 + credit_bump,
                stochastic_recovery_markdown_beta: 0.45,
                senior_tranche_attachment: 0.15,
                senior_tranche_detachment: 0.30,
            },
        );
        let rt = ql_vol::evaluate_romano_touzi_correlated_stochastic_vol_smile(
            &ql_vol::RomanoTouziCorrelatedStochVolSpec {
                integrated_average_variance: 0.044 + credit_bump * 0.5,
                vol_of_vol_xi: 0.36 + credit_bump,
                spot_vol_correlation_rho: -0.68,
                log_moneyness_k: -0.14,
                maturity_years: 1.0,
            },
        );
        let cd = ql_xva::evaluate_canabarro_duffie_epe_alpha_loan_equivalent_cva(
            &ql_xva::CanabarroDuffieLoanEquivalentSpec {
                current_replacement_value: 12.0 + credit_bump * 20.0,
                exposure_diffusion_volatility: 16.5,
                portfolio_granularity_correlation: 0.32,
                counterparty_credit_spread: 0.0185 + credit_bump,
                maturity_years: 5.0,
            },
        );
        let ff = ql_commodities::evaluate_frechette_fackler_hedging_carry_backwardation(
            &ql_commodities::FrechetteFacklerBackwardationSpec {
                spot_price: 640.0,
                full_carry_cost_rate: 0.068,
                stock_to_use_ratio: (0.16 - credit_bump).max(0.05),
                net_short_hedging_pressure: 0.24 + credit_bump,
                maturity_years: 0.75,
            },
        );
        let bim = ql_fx::evaluate_borio_iqbal_mccauley_fx_hedging_demand_cip_basis(
            &ql_fx::BorioIqbalMcCauleyCipBasisSpec {
                net_usd_hedging_demand: 1.85 + credit_bump * 5.0,
                dealer_balance_sheet_shadow_cost_bps: 18.0 + credit_bump * 100.0,
                fx_volatility: 0.105,
                interest_rate_differential: 0.026,
            },
        );
        let kw = ql_exotics::evaluate_kijima_wong_stochastic_rate_ratchet_eia_cliquet(
            &ql_exotics::KijimaWongRatchetEiaSpec {
                equity_participation_rate: 0.75,
                annual_ratchet_cap: 0.11,
                equity_volatility: vol,
                short_rate_volatility: 0.018,
                equity_rate_correlation: 0.28,
                baseline_yield_rate: rate.max(0.01),
            },
        );
        let bms = ql_portfolio::evaluate_bodie_merton_samuelson_labor_flexibility_allocation(
            &ql_portfolio::BodieMertonSamuelsonLaborSpec {
                financial_wealth: 1.20,
                human_capital_pv: 1.85,
                equity_risk_premium: 0.062 + credit_bump,
                equity_volatility: 0.18,
                human_capital_equity_beta: 0.22,
                labor_flexibility_elasticity: 0.45,
            },
        );
        let hs = ql_portfolio::evaluate_hasbrouck_saar_fleeting_orders_low_latency_liquidity(
            &ql_portfolio::HasbrouckSaarFleetingOrdersSpec {
                fleeting_cancellation_rate: 4.8 + credit_bump * 10.0,
                hidden_liquidity_discovery_rate: 1.6,
                displayed_half_spread_bps: 6.5 + credit_bump * 50.0,
                search_urgency_cost: 0.42,
            },
        );
        let cmp = ql_dml::evaluate_corsi_mittnik_pigorsch_volatility_of_realized_volatility(
            &ql_dml::CorsiMittnikPigorschVoVSpec {
                har_log_rv_forecast: -1.65 + credit_bump * 5.0,
                lagged_har_residual_sq: 0.085,
                lagged_vov_variance: 0.068,
                nig_tail_steepness_alpha: 2.45,
            },
        );
        let ai = ql_models::evaluate_ai_information_quality_long_run_risk_sdf(
            &ql_models::AiInformationQualityLrrConfig {
                growth_mean_reversion_kappa: 0.14,
                latent_growth_volatility: 0.016,
                signal_information_precision: (1.85 - credit_bump * 10.0).max(0.2),
                risk_aversion_gamma: 8.0,
                intertemporal_substitution_psi: 1.5,
            },
        );
        al.equilibrium_otc_fed_funds_rate * 40.0
            + ab.mortgage_contract_fair_value * 0.08
            + kre.krekel_senior_tranche_spread_bps * 0.03
            + rt.romano_touzi_implied_volatility * 20.0
            + cd.canabarro_duffie_cva_charge * 1.20
            + ff.equilibrium_futures_price * 0.015
            + bim.cip_basis_widening_bps * 0.18
            + kw.compound_ratchet_eia_value * 0.08
            + bms.optimal_bms_equity_share * 4.00
            + hs.net_fleeting_execution_cost_bps * 1.50
            + cmp.nig_upper_95_rv_bound * 12.0
            + ai.ai_equilibrium_equity_premium_bps * 0.03
    }
    pub fn afonso_lagos_otc_fed_funds_search_bargaining_ambrose_buttimer_embedded_mortgage_default_prepayment_krekel_distressed_stochastic_recovery_cdo_tranche_romano_touzi_correlated_stochastic_vol_smile_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::afonso_lagos_otc_fed_funds_search_bargaining_ambrose_buttimer_embedded_mortgage_default_prepayment_krekel_distressed_stochastic_recovery_cdo_tranche_romano_touzi_correlated_stochastic_vol_smile_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn monfort_pegoraro_switching_varma_term_structure_loncarski_ter_horst_veld_convertible_arbitrage_delta_norden_weber_stock_cds_bond_co_movement_lead_keller_ressel_muhle_karbe_variance_option_asymptotics_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.038) + credit_bump;
        let vol = m.eq_vol.max(0.18) * (1.0 + credit_bump * 2.0);
        let mp = ql_curves::evaluate_monfort_pegoraro_switching_varma_term_structure(
            &ql_curves::MonfortPegoraroSwitchingVarmaSpec {
                current_short_rate: rate,
                lagged_ma_innovation: 0.0085 + credit_bump * 0.5,
                moving_average_theta: 0.42,
                esscher_regime_risk_price: 0.36 + credit_bump * 2.0,
                maturity_years: 5.0,
            },
        );
        let ltv = ql_fixed_income::evaluate_loncarski_ter_horst_veld_convertible_arbitrage_delta(
            &ql_fixed_income::LoncarskiTerHorstVeldConvertibleSpec {
                conversion_moneyness: 1.04,
                equity_volatility: vol,
                issuer_credit_spread: 0.024 + credit_bump,
                stock_borrow_fee_rate: 0.0085 + credit_bump * 0.2,
                maturity_years: 3.5,
            },
        );
        let nw = ql_credit::evaluate_norden_weber_stock_cds_bond_co_movement_lead(
            &ql_credit::NordenWeberCoMovementSpec {
                lagged_stock_return: -0.032 - credit_bump,
                lagged_cds_spread_change_bps: 14.5 + credit_bump * 100.0,
                lagged_cds_bond_basis_bps: 18.0,
                issuer_credit_hazard_level: 0.028 + credit_bump,
            },
        );
        let krmk = ql_vol::evaluate_keller_ressel_muhle_karbe_variance_option_asymptotics(
            &ql_vol::KellerResselMuhleKarbeVarianceOptionSpec {
                expected_integrated_variance: 0.046 + credit_bump * 0.5,
                variance_strike: 0.052,
                vol_of_variance_eta: 0.38 + credit_bump,
                variance_mean_reversion: 1.85,
                maturity_years: 0.50,
            },
        );
        let dpr = ql_xva::evaluate_de_prisco_rosen_stochastic_exposure_bridge_cva(
            &ql_xva::DePriscoRosenExposureBridgeSpec {
                coarse_grid_epe: 15.0 + credit_bump * 20.0,
                intermediate_cashflow_spike: 6.5,
                bridge_exposure_volatility: 9.2,
                settlement_grace_period_years: 0.04,
                counterparty_hazard_rate: 0.022 + credit_bump,
            },
        );
        let sw = ql_commodities::evaluate_swindle_generation_stack_multi_fuel_spread(
            &ql_commodities::SwindleGenerationStackSpreadSpec {
                power_forward_price: 62.0 + credit_bump * 50.0,
                gas_generation_cost_mwh: 46.0,
                coal_carbon_cost_mwh: 49.5,
                stack_switching_volatility: 18.5,
                maturity_years: 0.50,
            },
        );
        let mt = ql_fx::evaluate_melvin_taylor_fx_crisis_liquidity_carry_drawdown(
            &ql_fx::MelvinTaylorFxCrisisSpec {
                carry_rate_differential: 0.045,
                fx_volatility_shock: 0.16 + credit_bump * 2.0,
                funding_liquidity_stress: 0.65 + credit_bump * 5.0,
                carry_crowding_intensity: 0.85,
            },
        );
        let zfv = ql_exotics::evaluate_zvan_forsyth_vetzal_penalty_pde_discrete_barrier(
            &ql_exotics::ZvanForsythVetzalBarrierPdeSpec {
                spot_price: 100.0,
                strike_price: 96.0,
                upper_knockout_barrier: 118.0,
                volatility: vol,
                monitoring_interval_years: 0.04,
                barrier_grid_spacing: 0.50,
            },
        );
        let fs = ql_portfolio::evaluate_ferguson_shockley_debt_proxy_beta_anomaly(
            &ql_portfolio::FergusonShockleyDebtProxySpec {
                firm_asset_beta: 0.92,
                firm_debt_to_equity_ratio: 0.68 + credit_bump * 5.0,
                omitted_market_debt_weight: 0.28,
                omitted_debt_beta_loading: 0.35,
                true_market_risk_premium: 0.065 + credit_bump,
            },
        );
        let har = ql_portfolio::evaluate_harris_minimum_tick_size_discrete_spread_depth(
            &ql_portfolio::HarrisMinimumTickSpreadSpec {
                minimum_tick_size: 0.01,
                latent_continuous_spread: 0.014 + credit_bump * 0.2,
                stock_price_level: 24.0,
                queue_depth_elasticity: 1.35,
            },
        );
        let bd = ql_dml::evaluate_brandt_diebold_no_arbitrage_range_covariance(
            &ql_dml::BrandtDieboldRangeCovarianceSpec {
                asset_1_high_low_range: 0.0115 + credit_bump * 0.1,
                asset_2_high_low_range: 0.0108 + credit_bump * 0.1,
                cross_rate_high_low_range: 0.0074,
                range_discretization_correction: 1.08,
            },
        );
        let hall = ql_models::evaluate_hall_capital_accumulation_intangible_tobin_q_sdf(
            &ql_models::HallCapitalAccumulationIntangibleConfig {
                net_physical_investment_rate: 0.045,
                physical_adjustment_cost_alpha: 8.5,
                intangible_capital_ratio: 0.58,
                intangible_obsolescence_rate: 0.15,
                sdf_pricing_kernel_volatility: 0.35 + credit_bump * 2.0,
            },
        );
        mp.switching_varma_bond_yield * 40.0
            + ltv.expected_arbitrage_excess_return_bps * 0.03
            + nw.predicted_cds_spread_change_bps * 0.35
            + krmk.variance_call_price_pts * 3.50
            + dpr.bridge_adjusted_cva * 1.20
            + sw.total_multi_fuel_dispatch_value * 0.18
            + mt.carry_unwind_drawdown_pct * 0.45
            + zfv.zfv_discrete_barrier_call_value * 0.28
            + fs.spurious_leverage_alpha_bps * 0.08
            + har.tick_regime_liquidity_score * 3.00
            + bd.range_based_covariance * 120.0
            + hall.hall_equilibrium_equity_premium_bps * 0.03
    }
    pub fn monfort_pegoraro_switching_varma_term_structure_loncarski_ter_horst_veld_convertible_arbitrage_delta_norden_weber_stock_cds_bond_co_movement_lead_keller_ressel_muhle_karbe_variance_option_asymptotics_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::monfort_pegoraro_switching_varma_term_structure_loncarski_ter_horst_veld_convertible_arbitrage_delta_norden_weber_stock_cds_bond_co_movement_lead_keller_ressel_muhle_karbe_variance_option_asymptotics_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn furfine_interbank_overnight_credit_tiering_lacour_little_borrower_credit_migration_prepayment_tarashev_zhu_correlation_misspecification_cdo_tranche_durrleman_spot_dynamics_local_implied_vol_surface_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.045) + credit_bump;
        let vol = m.eq_vol.max(0.18) * (1.0 + credit_bump * 2.0);
        let fur = ql_curves::evaluate_furfine_interbank_overnight_credit_tiering(
            &ql_curves::FurfineInterbankCreditTieringSpec {
                benchmark_overnight_rate: rate,
                borrower_credit_risk_ratio: 0.022 + credit_bump,
                borrower_capital_buffer: (0.035 - credit_bump * 0.5).max(0.01),
                bilateral_relationship_intensity: 0.65,
                log_transaction_size_factor: 1.20,
            },
        );
        let ll = ql_fixed_income::evaluate_lacour_little_borrower_credit_migration_prepayment(
            &ql_fixed_income::LaCourLittleCreditMigrationMbsSpec {
                credit_score_upgrade_z: 0.55 - credit_bump * 5.0,
                rate_refinancing_incentive: 0.012 - credit_bump * 0.5,
                origination_credit_spread_premium: 0.024,
                home_price_appreciation: (0.14 - credit_bump * 2.0).max(0.02),
            },
        );
        let tz = ql_credit::evaluate_tarashev_zhu_correlation_misspecification_cdo_tranche(
            &ql_credit::TarashevZhuCdoMisspecificationSpec {
                portfolio_default_probability: 0.045 + credit_bump,
                equicorrelation_parameter: 0.28 + credit_bump,
                correlation_heterogeneity_dispersion: 0.14,
                systemic_tail_kurtosis_excess: 0.85 + credit_bump * 5.0,
                senior_tranche_attachment: 0.12,
            },
        );
        let dur = ql_vol::evaluate_durrleman_spot_dynamics_local_implied_vol_surface(
            &ql_vol::DurrlemanImpliedToSpotVolSpec {
                short_atm_implied_vol: vol,
                atm_implied_skew: -0.24 - credit_bump * 2.0,
                atm_implied_convexity: 0.42 + credit_bump * 2.0,
                atm_term_structure_slope: 0.035,
                spot_vol_correlation: -0.72,
            },
        );
        let sc = ql_xva::evaluate_skoglund_chen_collateralized_wrong_way_risk_cva(
            &ql_xva::SkoglundChenCollateralWwrSpec {
                uncollateralized_epe: 24.0 + credit_bump * 40.0,
                csa_threshold_and_mta: 2.5,
                mpor_exposure_volatility: 4.8 + credit_bump * 10.0,
                wwr_default_exposure_coupling: 0.52 + credit_bump * 2.0,
                counterparty_default_probability: 0.065 + credit_bump * 2.0,
            },
        );
        let crs = ql_commodities::evaluate_carter_rausser_schmitz_systematic_hedging_backwardation(
            &ql_commodities::CarterRausserSchmitzCommoditySpec {
                systematic_market_beta: 0.42,
                market_excess_return: 0.064 + credit_bump,
                net_hedging_pressure: 0.34 + credit_bump * 2.0,
                hedging_pressure_price_of_risk: 0.095,
                spot_commodity_price: 520.0,
            },
        );
        let ff = ql_fx::evaluate_frankel_froot_chartist_fundamentalist_fx_dynamics(
            &ql_fx::FrankelFrootChartistFundamentalistSpec {
                fundamental_overvaluation_gap: 0.14 + credit_bump * 2.0,
                recent_trend_momentum: 0.045,
                fundamentalist_reversion_speed: 0.38,
                chartist_extrapolation_psi: 0.62,
                chartist_market_weight: 0.58 + credit_bump * 2.0,
            },
        );
        let bl = ql_exotics::evaluate_bernard_li_locally_capped_cliquet_convexity(
            &ql_exotics::BernardLiLocallyCappedCliquetSpec {
                periodic_local_cap: 0.065,
                asset_volatility: vol,
                risk_free_rate: rate,
                reset_period_years: 0.50,
                number_of_resets: 6.0,
            },
        );
        let ck = ql_portfolio::evaluate_cvitanic_karatzas_convex_duality_constrained_portfolio(
            &ql_portfolio::CvitanicKaratzasConstrainedPortfolioSpec {
                risky_excess_return: 0.078 + credit_bump,
                risky_volatility: 0.19 + credit_bump,
                risk_aversion_gamma: 2.20,
                upper_weight_constraint_cap: 0.65,
            },
        );
        let chak = ql_portfolio::evaluate_chakravarty_medium_size_stealth_trading_price_impact(
            &ql_portfolio::ChakravartyStealthTradingSpec {
                order_size_k_shares: 3.2,
                institutional_flow_share: 0.68 + credit_bump * 2.0,
                information_asymmetry_volatility: 0.26 + credit_bump * 2.0,
                retail_noise_liquidity_depth: 1.45,
            },
        );
        let ht = ql_dml::evaluate_huang_tauchen_relative_jump_contribution_z_statistic(
            &ql_dml::HuangTauchenJumpContributionSpec {
                realized_variance: 0.00028 + credit_bump * 0.002,
                bipower_variation: 0.00021,
                tripower_quarticity: 0.000000065,
                intraday_sampling_count: 78.0,
            },
        );
        let sty =
            ql_models::evaluate_storesletten_telmer_yaron_countercyclical_idiosyncratic_olg_sdf(
                &ql_models::StoreslettenTelmerYaronOlgConfig {
                    aggregate_consumption_volatility: 0.022,
                    expansion_idiosyncratic_volatility: 0.12,
                    recession_idiosyncratic_volatility: 0.21 + credit_bump * 2.0,
                    income_shock_persistence_rho: 0.94,
                    risk_aversion_gamma: 7.5,
                },
            );
        fur.equilibrium_overnight_rate_bps * 0.04
            + ll.total_credit_migration_cpr * 15.0
            + tz.corrected_senior_tranche_spread_bps * 0.05
            + dur.inferred_spot_vol_of_vol * 12.0
            + sc.skoglund_chen_wwr_cva * 2.50
            + crs.equilibrium_futures_price * 0.02
            + ff.bubble_reversal_hazard_index * 5.00
            + bl.multi_period_cliquet_value * 0.25
            + ck.constraint_welfare_loss_bps * 0.06
            + chak.permanent_stealth_impact_bps * 0.20
            + ht.log_scale_z_tp_statistic * 2.00
            + sty.sty_equilibrium_equity_premium_bps * 0.02
    }
    pub fn furfine_interbank_overnight_credit_tiering_lacour_little_borrower_credit_migration_prepayment_tarashev_zhu_correlation_misspecification_cdo_tranche_durrleman_spot_dynamics_local_implied_vol_surface_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::furfine_interbank_overnight_credit_tiering_lacour_little_borrower_credit_migration_prepayment_tarashev_zhu_correlation_misspecification_cdo_tranche_durrleman_spot_dynamics_local_implied_vol_surface_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn ang_piazzesi_wei_yield_curve_gdp_growth_forecast_sarkar_hong_callable_corporate_bond_effective_duration_jorion_zhang_intra_industry_cds_credit_contagion_jacquier_roome_forward_start_implied_vol_asymptotics_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.042) + credit_bump;
        let vol = m.eq_vol.max(0.18) * (1.0 + credit_bump * 2.0);
        let apw = ql_curves::evaluate_ang_piazzesi_wei_yield_curve_gdp_growth_forecast(
            &ql_curves::AngPiazzesiWeiGdpYieldSpec {
                short_rate_level: rate,
                yield_curve_term_spread: 0.0115 - credit_bump * 0.5,
                lagged_gdp_growth: 0.024,
                macro_risk_price_lambda: 0.32 + credit_bump * 2.0,
                forecast_horizon_quarters: 4.0,
            },
        );
        let sh = ql_fixed_income::evaluate_sarkar_hong_callable_corporate_bond_effective_duration(
            &ql_fixed_income::SarkarHongCallableDurationSpec {
                risk_free_rate: rate,
                firm_coverage_ratio: (1.55 - credit_bump * 5.0).max(1.10),
                interest_rate_volatility: 0.016 + credit_bump * 0.2,
                asset_value_volatility: vol,
                straight_bond_duration: 8.2,
            },
        );
        let jz = ql_credit::evaluate_jorion_zhang_intra_industry_cds_credit_contagion(
            &ql_credit::JorionZhangCreditContagionSpec {
                event_firm_cds_jump_bps: 240.0 + credit_bump * 1000.0,
                industry_correlation: 0.58 + credit_bump,
                industry_herfindahl_concentration: 0.28,
                peer_leverage_ratio: 0.46 + credit_bump,
            },
        );
        let jr = ql_vol::evaluate_jacquier_roome_forward_start_implied_vol_asymptotics(
            &ql_vol::JacquierRoomeForwardSmileSpec {
                forward_start_date_years: 1.0,
                forward_tenor_years: 0.25,
                long_run_variance_theta: 0.044 + credit_bump * 0.5,
                vol_of_variance_xi: 0.42 + credit_bump * 2.0,
                spot_vol_correlation_rho: -0.68,
                forward_log_moneyness: -0.08,
            },
        );
        let red = ql_xva::evaluate_redon_stochastic_hazard_exposure_wrong_way_cva(
            &ql_xva::RedonStochasticHazardWwrSpec {
                unconditional_epe: 18.0 + credit_bump * 30.0,
                hazard_intensity_volatility: 0.55 + credit_bump * 2.0,
                exposure_relative_volatility: 0.42,
                exposure_hazard_correlation: 0.48 + credit_bump,
                baseline_hazard_rate: 0.025 + credit_bump,
            },
        );
        let el = ql_commodities::evaluate_emery_liu_cointegrated_spark_spread_mean_reversion(
            &ql_commodities::EmeryLiuCointegratedSparkSpec {
                electricity_futures_price: 58.0 + credit_bump * 40.0,
                natural_gas_futures_price: 4.80,
                cointegrating_heat_rate: 8.5,
                error_correction_speed: 2.40,
                spark_spread_volatility: 16.0 + credit_bump * 20.0,
            },
        );
        let sv = ql_fx::evaluate_sarno_valente_time_varying_fundamentals_fx_selection(
            &ql_fx::SarnoValenteEvolvingFxSpec {
                monetary_ppp_signal: 0.032,
                taylor_rule_rate_signal: 0.018 + credit_bump,
                net_foreign_asset_signal: -0.012,
                regime_instability_intensity: 0.65 + credit_bump * 2.0,
            },
        );
        let jp = ql_exotics::evaluate_jeannin_pistorius_wiener_hopf_levy_barrier_greeks(
            &ql_exotics::JeanninPistoriusLevyBarrierSpec {
                spot_price: 100.0,
                lower_knockout_barrier: 86.0,
                diffusion_volatility: vol,
                downward_jump_decay_eta: 6.5,
                jump_arrival_intensity: 1.20 + credit_bump * 5.0,
            },
        );
        let gj = ql_portfolio::evaluate_gordy_juneja_nested_simulation_portfolio_risk_allocation(
            &ql_portfolio::GordyJunejaNestedRiskSpec {
                total_compute_budget_k: 500.0,
                inner_repricing_noise_std: 1.85 + credit_bump * 5.0,
                quantile_loss_density: 0.042,
                tail_density_steepness: 0.68,
            },
        );
        let mc = ql_portfolio::evaluate_madhavan_cheng_upstairs_downstairs_block_liquidity(
            &ql_portfolio::MadhavanChengBlockExecutionSpec {
                normalized_block_size: 0.14 + credit_bump,
                liquidity_reputation_credibility: 0.72,
                downstairs_adverse_selection_slope: 180.0 + credit_bump * 200.0,
                upstairs_search_commission_bps: 9.5,
            },
        );
        let mm = ql_dml::evaluate_mcaleer_medeiros_multiple_regime_smooth_transition_har(
            &ql_dml::McAleerMedeirosHarstSpec {
                daily_realized_vol: vol,
                weekly_realized_vol: 0.165,
                monthly_realized_vol: 0.155,
                return_transition_z: -1.45 - credit_bump * 10.0,
                smooth_transition_slope: 2.20,
            },
        );
        let mz = ql_models::evaluate_mankiw_zeldes_stockholder_consumption_segmentation_sdf(
            &ql_models::MankiwZeldesStockholderConfig {
                aggregate_consumption_volatility: 0.018,
                stockholder_volatility_multiplier: 1.85 + credit_bump * 5.0,
                stockholder_return_correlation: 0.68,
                equity_market_volatility: vol,
                stockholder_risk_aversion: 9.5,
            },
        );
        apw.forecasted_real_gdp_growth * 50.0
            + sh.effective_callable_bond_duration * 0.60
            + jz.net_peer_cds_spread_reaction_bps * 0.12
            + jr.forward_start_implied_volatility * 20.0
            + red.redon_wrong_way_cva * 1.40
            + el.cointegrated_spark_call_value * 0.30
            + sv.clark_west_predictive_score * 4.00
            + jp.levy_down_and_out_call_price * 0.25
            + gj.optimal_nested_rmse * 15.0
            + mc.upstairs_routing_probability * 6.00
            + mm.harst_realized_vol_forecast * 20.0
            + mz.mankiw_zeldes_equity_premium_bps * 0.03
    }
    pub fn ang_piazzesi_wei_yield_curve_gdp_growth_forecast_sarkar_hong_callable_corporate_bond_effective_duration_jorion_zhang_intra_industry_cds_credit_contagion_jacquier_roome_forward_start_implied_vol_asymptotics_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::ang_piazzesi_wei_yield_curve_gdp_growth_forecast_sarkar_hong_callable_corporate_bond_effective_duration_jorion_zhang_intra_industry_cds_credit_contagion_jacquier_roome_forward_start_implied_vol_asymptotics_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
}
