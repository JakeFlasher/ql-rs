impl DeskWorkstation {
    pub fn clouse_dow_discount_window_stigma_fixed_cost_fed_funds_mcconnell_singh_rational_prepayment_cmo_tranche_valuation_gibson_synthetic_cdo_tranche_correlation_leverage_britten_jones_neuberger_option_implied_stochastic_vol_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let vol = m.eq_vol.max(0.18) * (1.0 + credit_bump * 2.0);
        let cd = ql_curves::evaluate_clouse_dow_discount_window_stigma_fixed_cost_fed_funds(
            &ql_curves::ClouseDowDiscountWindowStigmaSpec {
                discount_window_rate_bps: 450.0,
                discount_window_stigma_bps: 65.0 + credit_bump * 400.0,
                reserve_deficiency_ratio: 0.28 + credit_bump * 3.0,
                reserve_shock_volatility: 0.12 + credit_bump,
                overdraft_penalty_rate_bps: 850.0,
            },
        );
        let ms =
            ql_fixed_income::evaluate_mcconnell_singh_rational_prepayment_cmo_tranche_valuation(
                &ql_fixed_income::McConnellSinghRationalCmoSpec {
                    mortgage_pool_coupon_rate: 0.068,
                    prevailing_mortgage_rate: 0.055 + credit_bump * 0.5,
                    interest_rate_volatility: 0.014 + credit_bump * 0.2,
                    background_turnover_cpr: 0.06,
                    companion_support_share: 0.22,
                },
            );
        let gib = ql_credit::evaluate_gibson_synthetic_cdo_tranche_correlation_leverage(
            &ql_credit::GibsonSyntheticCdoLeverageSpec {
                portfolio_default_probability: 0.035 + credit_bump,
                loss_given_default: 0.60,
                pairwise_asset_correlation: 0.25 + credit_bump * 2.0,
                equity_detachment_point: 0.03,
                mezzanine_detachment_point: 0.07,
            },
        );
        let bjn = ql_vol::evaluate_britten_jones_neuberger_option_implied_stochastic_vol(
            &ql_vol::BrittenJonesNeubergerImpliedVolSpec {
                near_maturity_implied_variance: 0.022,
                far_maturity_implied_variance: 0.052 + credit_bump * 0.4,
                forward_horizon_years: 0.75,
                vol_of_variance: 0.35 + credit_bump * 2.0,
                log_moneyness: -0.15,
            },
        );
        let dl = ql_xva::evaluate_duffie_liu_floating_fixed_credit_spread_swap_wedge(
            &ql_xva::DuffieLiuFloatingFixedSpreadSpec {
                fixed_rate_credit_spread_bps: 150.0 + credit_bump * 1000.0,
                rate_hazard_correlation: -0.40,
                short_rate_volatility: 0.015,
                hazard_rate_volatility: 0.018 + credit_bump * 0.2,
                maturity_years: 5.0,
            },
        );
        let roll = ql_commodities::evaluate_roll_orange_juice_weather_surprise_futures_efficiency(
            &ql_commodities::RollOrangeJuiceWeatherFuturesSpec {
                cold_temperature_surprise_deg: 2.4 + credit_bump * 10.0,
                warm_temperature_surprise_deg: 1.5,
                freeze_damage_sensitivity: 1.2,
                total_daily_futures_variance: 0.00045,
                price_limit_damping: 0.35,
            },
        );
        let mr = ql_fx::evaluate_meese_rogoff_out_of_sample_structural_fx_disconnect(
            &ql_fx::MeeseRogoffStructuralFxDisconnectSpec {
                random_walk_volatility: 0.11 + credit_bump,
                structural_parameter_count: 6.0,
                rolling_estimation_window_months: 48.0,
                money_demand_instability_variance: 0.0028 + credit_bump * 0.05,
                forecast_horizon_months: 6.0,
            },
        );
        let pa = ql_exotics::evaluate_persson_aase_guaranteed_minimum_return_life_cliquet(
            &ql_exotics::PerssonAaseGuaranteedLifeCliquetSpec {
                guaranteed_minimum_rate: 0.035,
                portfolio_volatility: vol,
                interest_rate_volatility: 0.015 + credit_bump * 0.2,
                market_short_rate: 0.040,
                mortality_hazard_rate: 0.008,
                policy_horizon_years: 10.0,
            },
        );
        let ko = ql_portfolio::evaluate_kim_omberg_dynamic_nonmyopic_mean_reverting_allocation(
            &ql_portfolio::KimOmbergNonmyopicAllocationSpec {
                current_sharpe_ratio: 0.35,
                long_run_sharpe_ratio: 0.32,
                sharpe_mean_reversion_speed: 0.28,
                sharpe_volatility: 0.14 + credit_bump,
                asset_return_volatility: vol,
                relative_risk_aversion: 4.0,
            },
        );
        let hasb = ql_portfolio::evaluate_hasbrouck_var_trade_innovation_information_share(
            &ql_portfolio::HasbrouckVarTradeInformationSpec {
                contemporaneous_trade_impact_bps: 2.2 + credit_bump * 20.0,
                lagged_var_impulse_multiplier: 0.65,
                trade_innovation_variance: 1.4,
                public_quote_innovation_variance_bps2: 8.5,
                inventory_reversal_damping: 0.25,
            },
        );
        let pat = ql_dml::evaluate_patton_volatility_forecast_robust_qlike_mse_loss(
            &ql_dml::PattonVolatilityForecastRobustLossSpec {
                true_conditional_variance: vol * vol,
                candidate_variance_forecast: 0.028,
                proxy_multiplicative_noise_variance: 0.14 + credit_bump,
                patton_family_parameter_b: -1.2,
                tail_outlier_weight: 0.45,
            },
        );
        let aj = ql_models::evaluate_alvarez_jermann_endogenous_solvency_constraint_sdf(
            &ql_models::AlvarezJermannEndogenousSolvencySdfSpec {
                aggregate_consumption_volatility: 0.018,
                recession_income_dispersion: 0.045 + credit_bump * 0.5,
                relative_risk_aversion: 3.5,
                solvency_punishment_tightness: 0.65,
                subjective_discount_rate: 0.025,
            },
        );
        cd.equilibrium_fed_funds_rate_bps * 0.01
            + ms.companion_convexity_surcharge_bps * 0.02
            + gib.mezzanine_tranche_expected_loss * 10.0
            + bjn.bjn_stochastic_forward_implied_vol * 15.0
            + dl.floating_rate_credit_spread_bps * 0.02
            + roll.unexplained_variance_puzzle_share * 5.00
            + mr.theil_u_rmse_ratio * 8.00
            + pa.total_guaranteed_cliquet_value_pct * 0.10
            + ko.total_nonmyopic_weight * 6.00
            + hasb.hasbrouck_trade_information_share_r2 * 8.00
            + pat.patton_bregman_composite_loss * 4.00
            + aj.constrained_equity_premium_pct * 0.60
    }
    pub fn clouse_dow_discount_window_stigma_fixed_cost_fed_funds_mcconnell_singh_rational_prepayment_cmo_tranche_valuation_gibson_synthetic_cdo_tranche_correlation_leverage_britten_jones_neuberger_option_implied_stochastic_vol_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::clouse_dow_discount_window_stigma_fixed_cost_fed_funds_mcconnell_singh_rational_prepayment_cmo_tranche_valuation_gibson_synthetic_cdo_tranche_correlation_leverage_britten_jones_neuberger_option_implied_stochastic_vol_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn backus_zin_reverse_engineering_arma_yield_curve_crabbe_callable_corporate_bond_interest_rate_uncertainty_rutkowski_armstrong_credit_default_swaption_fep_cui_kirkby_nguyen_general_stochastic_vol_discrete_varswap_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let vol = m.eq_vol.max(0.18) * (1.0 + credit_bump * 2.0);
        let bz = ql_curves::evaluate_backus_zin_reverse_engineering_arma_yield_curve(
            &ql_curves::BackusZinArmaYieldCurveSpec {
                unconditional_kernel_drift: 0.065 + credit_bump * 0.2,
                kernel_ar_persistence_phi: 0.82,
                kernel_ma_loading_theta: 0.25,
                kernel_innovation_volatility: 0.085 + credit_bump * 0.5,
                maturity_years: 5.0,
            },
        );
        let crabbe =
            ql_fixed_income::evaluate_crabbe_callable_corporate_bond_interest_rate_uncertainty(
                &ql_fixed_income::CrabbeCallableCorporateBondUncertaintySpec {
                    straight_bond_par_yield: 0.068 + credit_bump * 0.5,
                    interest_rate_volatility: 0.016 + credit_bump * 0.2,
                    call_protection_years: 3.0,
                    agency_hedging_friction_bps: 24.0 + credit_bump * 100.0,
                    bond_maturity_years: 10.0,
                },
            );
        let ra = ql_credit::evaluate_rutkowski_armstrong_credit_default_swaption_fep(
            &ql_credit::RutkowskiArmstrongCdsSwaptionFepSpec {
                forward_cds_spread_bps: 140.0 + credit_bump * 1000.0,
                strike_spread_bps: 145.0,
                spread_volatility: 0.42 + credit_bump * 2.0,
                option_expiry_years: 0.75,
                forward_risky_annuity: 4.1,
                loss_given_default: 0.60,
            },
        );
        let ckn = ql_vol::evaluate_cui_kirkby_nguyen_general_stochastic_vol_discrete_varswap(
            &ql_vol::CuiKirkbyNguyenDiscreteVarswapSpec {
                initial_variance: vol * vol,
                long_run_variance: 0.036,
                mean_reversion_speed: 2.2,
                vol_of_variance: 0.40 + credit_bump * 2.0,
                monitoring_periods_n: 52.0,
                maturity_years: 1.0,
            },
        );
        let jt = ql_xva::evaluate_jarrow_turnbull_defaultable_swap_cross_currency_credit(
            &ql_xva::JarrowTurnbullDefaultableCrossCurrencySwapSpec {
                counterparty_hazard_rate: 0.022 + credit_bump,
                interest_rate_volatility: 0.012,
                fx_exchange_rate_volatility: 0.11 + credit_bump,
                fx_hazard_wrong_way_correlation: 0.35,
                maturity_years: 5.0,
            },
        );
        let dh = ql_commodities::evaluate_dempster_hong_spread_option_fast_fourier_transform(
            &ql_commodities::DempsterHongSpreadOptionFftSpec {
                forward_price_leg1: 105.0,
                forward_price_leg2: 95.0,
                spread_strike: 8.0,
                volatility_leg1: 0.28 + credit_bump,
                volatility_leg2: 0.22,
                leg_correlation: 0.65,
            },
        );
        let sven = ql_fx::evaluate_svensson_target_zone_realignment_expected_depreciation_drift(
            &ql_fx::SvenssonTargetZoneRealignmentDriftSpec {
                interest_rate_differential: 0.045 + credit_bump * 0.5,
                band_deviation_from_parity: 0.012,
                within_band_mean_reversion: 1.6,
                band_half_width: 0.0225,
                forecast_horizon_years: 0.5,
            },
        );
        let hui = ql_exotics::evaluate_hui_time_dependent_black_scholes_barrier_option(
            &ql_exotics::HuiTimeDependentBarrierOptionSpec {
                spot: 100.0,
                strike: 100.0,
                initial_barrier: 84.0,
                integrated_variance: vol * vol,
                hui_drift_to_variance_ratio: 0.65,
                integrated_short_rate: 0.04,
            },
        );
        let fisch = ql_portfolio::evaluate_fischer_one_sided_moment_coherent_risk_allocation(
            &ql_portfolio::FischerOneSidedMomentRiskAllocationSpec {
                subportfolio_expected_loss: 0.25 + credit_bump * 2.0,
                subportfolio_loss_volatility: 1.4 + credit_bump * 5.0,
                aggregate_loss_volatility: 3.8 + credit_bump * 10.0,
                subportfolio_aggregate_correlation: 0.55,
                semideviation_weight_a: 0.85,
                moment_exponent_p: 2.0,
            },
        );
        let bhk =
            ql_portfolio::evaluate_breen_hodrick_korajczyk_equity_turnover_net_order_flow_impact(
                &ql_portfolio::BreenHodrickKorajczykTurnoverImpactSpec {
                    net_share_turnover_pct: 0.25,
                    log_market_capitalization: 8.5,
                    institutional_ownership_fraction: 0.68,
                    recent_return_volatility: vol,
                    quoted_spread_bps: 6.0 + credit_bump * 50.0,
                },
            );
        let asm = ql_dml::evaluate_ait_sahalia_mykland_effects_of_random_discrete_sampling(
            &ql_dml::AitSahaliaMyklandRandomDiscreteSamplingSpec {
                diffusion_variance: vol * vol,
                mean_sampling_interval: 0.02,
                sampling_interval_variance: 0.0006,
                drift_mean_reversion_speed: 1.8,
                sample_size_n: 500.0,
            },
        );
        let sund =
            ql_models::evaluate_sundaresan_intertemporal_habit_formation_consumption_smoothness_sdf(
                &ql_models::SundaresanIntertemporalHabitSmoothnessSdfSpec {
                    wealth_return_volatility: vol,
                    habit_to_consumption_ratio: 0.58 + credit_bump,
                    utility_curvature_gamma: 2.2,
                    habit_memory_decay_speed: 0.35,
                    subjective_discount_rate: 0.03,
                },
            );
        bz.arma_zero_coupon_yield * 40.0
            + crabbe.callable_yield_surcharge_bps * 0.04
            + ra.total_fep_payer_swaption_bps * 0.05
            + ckn.discrete_volatility_strike * 12.0
            + jt.cross_currency_swap_cva_bps * 0.15
            + dh.dempster_hong_fft_spread_price * 0.25
            + sven.expected_realignment_devaluation_rate * 20.0
            + hui.down_and_out_call_price * 0.20
            + fisch.euler_allocated_subportfolio_capital * 1.50
            + bhk.expected_price_impact_bps * 0.10
            + asm.total_estimator_variance * 2000.0
            + sund.habit_equity_premium_pct * 0.20
    }
    pub fn backus_zin_reverse_engineering_arma_yield_curve_crabbe_callable_corporate_bond_interest_rate_uncertainty_rutkowski_armstrong_credit_default_swaption_fep_cui_kirkby_nguyen_general_stochastic_vol_discrete_varswap_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::backus_zin_reverse_engineering_arma_yield_curve_crabbe_callable_corporate_bond_interest_rate_uncertainty_rutkowski_armstrong_credit_default_swaption_fep_cui_kirkby_nguyen_general_stochastic_vol_discrete_varswap_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn ho_saunders_dealer_interest_rate_margin_interbank_spread_mikkelson_convertible_debt_forced_conversion_signaling_frey_mcneil_dependent_defaults_latent_variable_cdo_rubinstein_implied_binomial_tree_edgeworth_smile_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let vol = m.eq_vol.max(0.18) * (1.0 + credit_bump * 2.0);
        let hs = ql_curves::evaluate_ho_saunders_dealer_interest_rate_margin_interbank_spread(
            &ql_curves::HoSaundersDealerInterestMarginSpec {
                arrival_inelasticity_markup_bps: 18.0 + credit_bump * 100.0,
                bank_risk_aversion: 2.5,
                refinancing_rate_volatility: 0.015 + credit_bump * 0.2,
                transaction_block_size: 1.4,
                inventory_imbalance: 0.25,
            },
        );
        let mikk = ql_fixed_income::evaluate_mikkelson_convertible_debt_forced_conversion_signaling(
            &ql_fixed_income::MikkelsonConvertibleForcedConversionSpec {
                conversion_value_pct_par: 124.0 - credit_bump * 200.0,
                call_price_pct_par: 104.0,
                corporate_tax_rate: 0.28,
                lost_interest_shield_pct_equity: 3.2,
                adverse_signaling_intensity: 1.15 + credit_bump * 10.0,
            },
        );
        let fm = ql_credit::evaluate_frey_mcneil_dependent_defaults_latent_variable_cdo(
            &ql_credit::FreyMcNeilDependentDefaultsCdoSpec {
                marginal_default_probability: 0.03 + credit_bump,
                latent_factor_correlation: 0.24 + credit_bump * 2.0,
                inverse_tail_degrees_of_freedom: 0.20,
                senior_attachment_point: 0.12,
                loss_given_default: 0.60,
            },
        );
        let rub = ql_vol::evaluate_rubinstein_implied_binomial_tree_edgeworth_smile(
            &ql_vol::RubinsteinImpliedBinomialTreeSmileSpec {
                prior_atm_volatility: vol,
                risk_neutral_skewness: -0.65 - credit_bump * 5.0,
                risk_neutral_excess_kurtosis: 1.4,
                log_moneyness: -0.15,
                maturity_years: 0.75,
            },
        );
        let tit = ql_xva::evaluate_titman_asymmetric_information_defaultable_swap_choice(
            &ql_xva::TitmanAsymmetricInfoSwapChoiceSpec {
                pooling_long_term_credit_spread_bps: 165.0 + credit_bump * 1200.0,
                good_borrower_short_spread_bps: 75.0 + credit_bump * 400.0,
                floating_rate_distress_cost_bps: 55.0,
                interest_rate_volatility: 0.016,
                swap_default_probability: 0.04 + credit_bump,
            },
        );
        let dus = ql_commodities::evaluate_dusak_commodity_futures_systematic_capm_risk_premium(
            &ql_commodities::DusakCommodityFuturesCapmSpec {
                commodity_standalone_volatility: 0.26 + credit_bump,
                market_portfolio_volatility: vol,
                commodity_market_correlation: 0.08,
                market_excess_return: 0.06,
                residual_hedging_imbalance: 0.12,
            },
        );
        let dorn = ql_fx::evaluate_dornbusch_sticky_price_exchange_rate_overshooting(
            &ql_fx::DornbuschExchangeRateOvershootingSpec {
                permanent_monetary_expansion: 0.05 + credit_bump * 0.5,
                money_demand_interest_semi_elasticity: 1.8,
                goods_price_adjustment_speed: 0.45,
                real_exchange_rate_demand_sensitivity: 0.60,
                elapsed_horizon_years: 0.5,
            },
        );
        let bs = ql_exotics::evaluate_boyle_schwartz_equity_linked_life_insurance_guarantee_cliquet(
            &ql_exotics::BoyleSchwartzEquityLinkedGuaranteeSpec {
                initial_account_value: 100.0,
                guaranteed_floor_amount: 105.0,
                equity_fund_volatility: vol,
                risk_free_rate: 0.04,
                mortality_hazard_rate: 0.009,
                contract_maturity_years: 8.0,
            },
        );
        let bsl = ql_portfolio::evaluate_brennan_schwartz_lagnado_strategic_asset_allocation(
            &ql_portfolio::BrennanSchwartzLagnadoStrategicAllocationSpec {
                equity_risk_premium: 0.065,
                equity_volatility: vol,
                dividend_yield_mean_reversion: 0.25,
                short_rate_mean_reversion: 0.35,
                relative_risk_aversion: 3.5,
                horizon_years: 10.0,
            },
        );
        let eo =
            ql_portfolio::evaluate_easley_ohara_trade_size_adverse_selection_separating_equilibrium(
                &ql_portfolio::EasleyOHaraTradeSizeAdverseSelectionSpec {
                    information_event_probability: 0.35 + credit_bump * 2.0,
                    informed_trader_fraction: 0.28,
                    uninformed_large_trade_fraction: 0.22,
                    fundamental_value_range_bps: 120.0 + credit_bump * 500.0,
                    block_to_small_size_ratio: 5.0,
                },
            );
        let bns = ql_dml::evaluate_barndorff_nielsen_shephard_realized_volatility_error_clt(
            &ql_dml::BarndorffNielsenShephardRvErrorCltSpec {
                realized_variance: vol * vol,
                realized_fourth_power_sum: 0.000045,
                intraday_intervals_m: 78.0,
                prior_integrated_variance_uncertainty: 0.00018,
                prior_integrated_variance_mean: 0.026,
            },
        );
        let mank = ql_models::evaluate_mankiw_idiosyncratic_shock_concentration_equity_premium_sdf(
            &ql_models::MankiwShockConcentrationEquityPremiumSdfSpec {
                aggregate_consumption_volatility: 0.02,
                aggregate_recession_drop: 0.035 + credit_bump * 0.5,
                affected_population_fraction: 0.12,
                relative_risk_aversion: 3.0,
                recession_equity_sensitivity: 2.5,
            },
        );
        hs.total_pure_dealer_margin_bps * 0.15
            + mikk.post_call_convertible_value_pct * 0.04
            + fm.senior_tranche_spread_bps * 0.05
            + rub.implied_tree_volatility * 15.0
            + tit.swap_financing_net_savings_bps * 0.04
            + dus.total_expected_futures_return_pct * 1.20
            + dorn.horizon_exchange_rate_response * 25.0
            + bs.annual_guarantee_rider_bps * 0.05
            + bsl.strategic_equity_weight * 4.00
            + eo.large_block_bid_ask_spread_bps * 0.06
            + bns.filtered_integrated_variance * 50.0
            + mank.concentrated_shock_equity_premium_pct * 0.50
    }
    pub fn ho_saunders_dealer_interest_rate_margin_interbank_spread_mikkelson_convertible_debt_forced_conversion_signaling_frey_mcneil_dependent_defaults_latent_variable_cdo_rubinstein_implied_binomial_tree_edgeworth_smile_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::ho_saunders_dealer_interest_rate_margin_interbank_spread_mikkelson_convertible_debt_forced_conversion_signaling_frey_mcneil_dependent_defaults_latent_variable_cdo_rubinstein_implied_binomial_tree_edgeworth_smile_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn klingler_syrstad_sofr_repo_spike_longstaff_mithal_neis_cds_bond_basis_pan_singleton_sovereign_cds_medvedev_scaillet_short_maturity_smile_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let ks_sofr = ql_curves::evaluate_klingler_syrstad_sofr_repo_balance_sheet_spike(
            &ql_curves::KlinglerSyrstadSofrRepoSpecialnessSpikeSpec {
                ois_policy_rate_r_ois: r + 0.015,
                treasury_collateral_specialness_s_spec: 0.0018,
                dealer_treasury_inventory_congestion_q: 0.65 + credit_bump * 5.0,
                quarter_end_balance_sheet_spike_a_qe: 0.0085 + credit_bump * 0.5,
                reporting_date_weight_omega_qe: 0.08,
                bank_credit_sensitive_spread_s_cr: 0.0032 + credit_bump,
                repo_rate_volatility_sigma_repo: 0.012,
                tenor_years_tau: 0.25,
            },
        );
        let lmn_basis = ql_fixed_income::evaluate_longstaff_mithal_neis_cds_bond_liquidity_basis(
            &ql_fixed_income::LongstaffMithalNeisCdsBondLiquidityBasisSpec {
                corporate_bond_yield_y_corp: r + 0.025 + credit_bump * 1.5,
                treasury_benchmark_yield_y_tsy: r,
                cds_default_spread_s_cds: 0.0115 + credit_bump,
                corporate_coupon_rate_c: 0.055,
                state_tax_differential_tau: 0.065,
                bond_bid_ask_spread_s_ba: 0.0048 + credit_bump * 0.5,
                issue_turnover_liquidity_factor_l: 1.25,
                modified_duration_d: 6.0,
            },
        );
        let ps_sov = ql_credit::evaluate_pan_singleton_sovereign_cds_distress_risk_premium(
            &ql_credit::PanSingletonSovereignCdsDistressRiskSpec {
                physical_hazard_rate_lambda0_p: 0.018 + credit_bump,
                physical_mean_reversion_kappa_p: 0.55,
                log_intensity_volatility_sigma: 0.42 + credit_bump * 2.0,
                distress_risk_price_eta: 0.45,
                risk_neutral_loss_given_default_lgd: 0.75,
                short_cds_tenor_t1: 1.0,
                long_cds_tenor_t2: 5.0,
                risk_free_rate_r: r,
            },
        );
        let ms_smile = ql_vol::evaluate_medvedev_scaillet_short_maturity_smile_expansion(
            &ql_vol::MedvedevScailletShortMaturitySmileExpansionSpec {
                spot_volatility_sigma0: vol,
                vol_of_vol_nu: 0.55 + credit_bump * 2.0,
                spot_vol_correlation_rho: -0.68,
                volatility_drift_mu_v: 0.015,
                normalized_moneyness_theta: -1.20,
                maturity_years_tau: 0.25,
                risk_free_rate_r: r,
                dividend_yield_q: 0.015,
            },
        );
        let dz_ccp = ql_xva::evaluate_duffie_zhu_central_clearing_netting_efficiency(
            &ql_xva::DuffieZhuCentralClearingNettingEfficiencySpec {
                clearing_member_count_n: 12.0,
                asset_class_count_k: 4.0,
                cleared_class_share_alpha: 0.85,
                bilateral_exposure_volatility_sigma: 25.0 + credit_bump * 100.0,
                cross_asset_correlation_rho: 0.20,
                default_fund_mutualization_weight_phi: 0.35,
            },
        );
        let ghr_inv = ql_commodities::evaluate_gorton_hayashi_rouwenhorst_commodity_inventory_basis(
            &ql_commodities::GortonHayashiRouwenhorstInventoryBasisSpec {
                normalized_inventory_level_i: 0.72 - inflation * 2.0,
                convenience_yield_scarcity_alpha: 0.085,
                stockout_convexity_exponent_beta: 1.65,
                interest_plus_storage_cost_rc: r + 0.04,
                prior_futures_momentum_signal_m: 0.14,
                inventory_risk_premium_loading_lambda: 0.80,
                spot_volatility_sigma_s: 0.26 + credit_bump,
            },
        );
        let drs_vrp = ql_fx::evaluate_della_corte_ramadorai_sarno_fx_volatility_premium(
            &ql_fx::DellaCorteRamadoraiSarnoFxVolatilityPremiumSpec {
                realized_fx_volatility_rv: 0.118 + credit_bump,
                model_free_implied_fx_vol_iv: 0.092 + credit_bump * 0.5,
                butterfly_25d_smile_convexity_bf: 0.0038,
                forward_discount_carry_idiff: 0.025,
                vrp_spot_predictability_beta: 0.65,
                volatility_insurance_hedging_gamma: 0.40,
                horizon_years_tau: 0.50,
            },
        );
        let pel_db = ql_exotics::evaluate_pelsser_laplace_double_barrier_knockout_option(
            &ql_exotics::PelsserLaplaceDoubleBarrierKnockoutSpec {
                spot_price_s0: spot,
                lower_barrier_l: spot * 0.82,
                upper_barrier_u: spot * 1.22,
                knockout_rebate_r_reb: 15.0,
                risk_free_rate_r: r,
                dividend_yield_q: 0.015,
                volatility_sigma: vol,
                maturity_years_t: 0.75,
            },
        );
        let mm_vmp = ql_portfolio::evaluate_moreira_muir_volatility_managed_portfolio_alpha(
            &ql_portfolio::MoreiraMuirVolatilityManagedPortfolioSpec {
                unconditional_factor_expected_return_mu: 0.075,
                unconditional_factor_variance_bar_var: 0.032,
                lagged_realized_variance_rv_prev: 0.022 + credit_bump * 0.5,
                volatility_scaling_constant_c: 0.030,
                return_variance_predictability_slope_phi: -0.05,
                turnover_transaction_cost_kappa: 0.0020,
                variance_persistence_rho: 0.72,
            },
        );
        let bcs_fba = ql_portfolio::evaluate_budish_cramton_shim_frequent_batch_auction_sniping(
            &ql_portfolio::BudishCramtonShimFrequentBatchAuctionSpec {
                fundamental_jump_intensity_lambda_j: 1.8 + credit_bump * 10.0,
                investor_arrival_intensity_lambda_i: 8.5,
                mean_jump_size_sigma_j: 0.045,
                competing_hft_count_n: 6.0,
                speed_technology_cost_c_speed: 0.012,
                reaction_latency_delta: 0.001,
                batch_auction_interval_tau: 0.100,
            },
        );
        let amz_tsrv = ql_dml::evaluate_ait_sahalia_mykland_zhang_two_scales_rv(
            &ql_dml::AitSahaliaMyklandZhangTwoScalesRvSpec {
                full_grid_realized_variance_rv_all: 0.00052 + credit_bump * 0.005,
                subsampled_average_rv_avg: 0.00021 + credit_bump * 0.002,
                total_intraday_ticks_n: 4800.0,
                subsampling_grids_k: 30.0,
                integrated_quarticity_iq: 1.5e-7,
            },
        );
        let gk_qe = ql_models::evaluate_gertler_karadi_intermediary_credit_policy(
            &ql_models::GertlerKaradiUnconventionalMonetaryPolicySpec {
                risk_free_deposit_rate_r: r,
                moral_hazard_divertible_fraction_lambda: 0.38,
                franchise_net_worth_multiplier_nu: 1.55 - credit_bump * 5.0,
                excess_return_shadow_value_mu: 0.042,
                central_bank_intermediation_share_psi: 0.18 + credit_bump * 2.0,
                central_bank_efficiency_cost_tau: 0.0015,
                capital_quality_shock_xi: 0.25 + credit_bump * 5.0,
            },
        );

        ks_sofr.credit_vs_sofr_term_basis_bps * 0.1
            + lmn_basis.adjusted_cds_bond_basis_bps * 0.1
            + ps_sov.long_tenor_sovereign_cds_bps * 0.05
            + ms_smile.asymptotic_implied_volatility * 10.0
            + dz_ccp.unified_multilateral_ccp_epe * 0.1
            + ghr_inv.expected_commodity_futures_excess_return * 10.0
            + drs_vrp.vrp_strategy_expected_excess_return * 100.0
            + pel_db.pelsser_double_barrier_total_value * 0.1
            + mm_vmp.volatility_managed_spanning_alpha * 10.0
            + bcs_fba.sniping_latency_tax_elimination_gain * 100.0
            + amz_tsrv.annualized_tsrv_volatility * 10.0
            + gk_qe.equilibrium_credit_spread_bps * 0.05
    }
    pub fn klingler_syrstad_sofr_repo_spike_longstaff_mithal_neis_cds_bond_basis_pan_singleton_sovereign_cds_medvedev_scaillet_short_maturity_smile_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::klingler_syrstad_sofr_repo_spike_longstaff_mithal_neis_cds_bond_basis_pan_singleton_sovereign_cds_medvedev_scaillet_short_maturity_smile_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn rebonato_cms_leland_toft_ascot_pool_roll_rie_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.01;
        let f = m.eq_spot.max(1.0);
        let vols = m.eq_vol.max(0.1);
        let c = ql_curves::evaluate_brigo_mercurio_rebonato_swaption_and_cms(
            &ql_curves::BrigoMercurioRebonatoCmsSpec {
                fixing_tenors: vec![1.0, 2.0],
                accrual_taus: vec![1.0, 1.0],
                forward_rates: vec![r, r + 0.005],
                discount_factors: vec![(-r).exp(), (-2.0 * r).exp()],
                forward_vols: vec![vols, vols],
                corr_decay_beta: 0.1,
                option_expiry: 1.0,
                swaption_strike: r,
            },
        );
        let cr = ql_credit::evaluate_duffie_singleton_leland_toft_capital_structure(
            &ql_credit::DuffieSingletonLelandToftSpec {
                unlevered_asset_value: f,
                annual_coupon_c: 0.04 * f,
                debt_principal_p: 0.5 * f,
                rollover_maturity_t: 5.0,
                corporate_tax_rate: 0.25,
                bankruptcy_cost_alpha: 0.2,
                asset_payout_rate: 0.02,
                risk_free_rate: r.max(0.001),
                asset_volatility: vols,
            },
        );
        let ca = ql_fixed_income::evaluate_calamos_despiegeleer_ascot_and_gamma_scalp(
            &ql_fixed_income::CalamosDeSpiegeleerAscotGammaSpec {
                spot_price: f,
                reference_spot: f,
                bond_par: 100.0,
                coupon_rate: 0.04,
                conversion_ratio: 1.0,
                implied_vol: vols,
                realized_vol: vols * 1.1,
                risk_free_rate: r.max(0.001),
                dividend_yield: 0.01,
                base_hazard_rate: 0.02,
                equity_credit_power_p: 1.2,
                recovery_rate: 0.4,
                maturity_years: 3.0,
                holding_period_years: 1.0,
            },
        );
        let sp = ql_fixed_income::evaluate_tuckman_specified_pool_payup_and_dollar_roll(
            &ql_fixed_income::TuckmanSpecifiedPoolDollarRollSpec {
                net_coupon_rate: 0.03,
                discount_yield: r.max(0.001),
                effective_maturity_years: 5.0,
                ctd_tba_cpr: 0.08,
                llb_pool_cpr_multiplier: 0.7,
                tba_front_month_price: 100.0,
                tba_back_month_price: 99.8,
                gc_repo_rate: r,
            },
        );
        let og = ql_portfolio::evaluate_ohara_glosten_milgrom_sequential_spread(
            &ql_portfolio::OharaGlostenMilgromSequentialSpec {
                low_value_vl: f * 0.9,
                high_value_vh: f * 1.1,
                initial_prior_p0: 0.5,
                informed_trader_fraction_mu: 0.3,
                informed_signal_accuracy_theta: 0.8,
                dealer_inventory_gamma: 0.01,
                signed_order_flow: vec![0.2, -0.1, 0.3],
            },
        );
        let rie = ql_portfolio::evaluate_potters_bouchaud_stieltjes_rie_shrinkage(
            &ql_portfolio::PottersBouchaudStieltjesRieSpec {
                sample_eigenvalues: vec![0.5 + credit_bump, 1.0 + r * 0.01, 2.0 + vols * 0.01],
                aspect_ratio_q: (0.5 + credit_bump).min(0.9),
                stieltjes_bandwidth_eta: 0.1,
            },
        );
        let eg = ql_portfolio::evaluate_tsay_egarch_and_hamilton_markov_switching(
            &ql_portfolio::TsayEgarchHamiltonRegimeSpec {
                returns: vec![0.01 + r * 0.01, -0.02 + credit_bump, 0.015 + vols * 0.001],
                initial_variance: (0.04 + vols * 0.001).max(0.001),
                egarch_omega: -0.1,
                egarch_alpha: 0.1,
                egarch_leverage_gamma: -0.1,
                egarch_beta: 0.9,
                calm_mean: 0.0,
                calm_vol: 0.1,
                crisis_mean: 0.0,
                crisis_vol: 0.3,
                stay_calm_p00: 0.95,
                stay_crisis_p11: 0.9,
            },
        );
        let iv = ql_dml::evaluate_wooldridge_greene_2sls_iv_and_did(
            &ql_dml::WooldridgeGreene2slsDidSpec {
                endogenous_x: vec![1.0 + credit_bump, 2.0 + r * 0.01, 3.0 + vols * 0.01],
                instrument_z: vec![1.0, 2.1, 2.9],
                outcome_y: vec![1.2, 2.1, 3.2],
                treated_pre_mean: 1.0,
                treated_post_mean: 1.2,
                control_pre_mean: 1.0,
                control_post_mean: 1.1,
            },
        );
        let mc = ql_portfolio::evaluate_mcneil_frey_copula_tail_and_euler_allocation(
            &ql_portfolio::McneilFreyCopulaEulerAllocationSpec {
                clayton_theta: 2.0,
                gumbel_theta: 1.5,
                student_t_df_nu: 5.0,
                student_t_corr_rho: 0.3,
                desk_weights: [0.25 + credit_bump * 0.1, 0.25, 0.25, 0.25],
                desk_expected_losses: [0.01; 4],
                loss_covariance_4x4: [
                    [0.04, 0.01, 0.0, 0.0],
                    [0.01, 0.05, 0.01, 0.0],
                    [0.0, 0.01, 0.06, 0.01],
                    [0.0, 0.0, 0.01, 0.03],
                ],
                es_tail_multiplier: 2.0,
            },
        );
        let om = ql_portfolio::evaluate_bacon_omega_sortino_and_burke_drawdown(
            &ql_portfolio::BaconOmegaSortinoBurkeDrawdownSpec {
                period_returns: vec![0.01 + r * 0.01, -0.005 + credit_bump, 0.02 + vols * 0.001],
                mar_threshold: 0.0,
                risk_free_rate: 0.002,
            },
        );
        let rd = ql_models::evaluate_damodaran_rd_capitalization_and_patent_real_option(
            &ql_models::DamodaranRdCapitalizationRealOptionSpec {
                reported_ebit: 10.0,
                reported_invested_capital: 100.0,
                effective_tax_rate: 0.25,
                current_rd_expense: 5.0,
                historical_rd_expenses: vec![4.0, 3.0, 2.0],
                patent_project_pv: 20.0,
                patent_development_cost: 10.0,
                patent_life_years: 5.0,
                project_volatility: 0.3,
                risk_free_rate: r.max(0.001),
                abandonment_salvage_value: 2.0,
            },
        );
        let ad = ql_models::evaluate_mascolell_cochrane_arrow_debreu_sdf(
            &ql_models::MasColellCochraneArrowDebreuSdfSpec {
                state_probabilities: [0.3, 0.4, 0.3],
                consumption_growth_ratios: [0.98, 1.02 + credit_bump, 1.05 + r * 0.01],
                equity_payoff_states: [0.8, 1.1, 1.4],
                subjective_discount_beta: 0.99,
                crra_risk_aversion_gamma: 2.0,
            },
        );
        c.forward_swap_rate
            + cr.structural_credit_spread_bps * 1e-4
            + ca.expected_gamma_scalp_pnl
            + sp.specified_pool_payup_points * 1e-2
            + og.inventory_skewed_reservation_mid * 1e-4
            + rie.rie_condition_number * 1e-2
            + eg.terminal_filtered_crisis_probability
            + iv.two_stage_ls_iv_beta * 1e-2
            + mc.total_portfolio_es
            + om.keating_shadwick_omega_ratio * 1e-2
            + rd.total_strategic_expanded_npv * 1e-2
            + ad.equilibrium_equity_price * 1e-2
    }
    pub fn rebonato_cms_leland_toft_ascot_pool_roll_rie_live_metric(&self) -> f64 {
        let bump = if self.scenario == ScenarioKind::CreditWideningPlus100Bp {
            0.01
        } else if self.scenario == ScenarioKind::StagflationPlus150Bp {
            0.005
        } else {
            0.0
        };
        Self::rebonato_cms_leland_toft_ascot_pool_roll_rie_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
}
