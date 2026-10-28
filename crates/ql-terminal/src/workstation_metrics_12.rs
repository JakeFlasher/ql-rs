impl DeskWorkstation {
    pub fn bansal_shaliastovich_bond_uncertainty_kang_pflueger_corporate_inflation_oehmke_zawadowski_cds_anatomy_garleanu_pedersen_poteshman_demand_option_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
        let bs = ql_curves::evaluate_bansal_shaliastovich_bond_inflation_uncertainty_premia(
            &ql_curves::BansalShaliastovichBondUncertaintyConfig {
                real_growth_uncertainty_vol: 0.013 + credit_bump * 0.2,
                inflation_uncertainty_vol: 0.017 + rate * 0.05,
                inflation_real_growth_loading: 0.42,
                relative_risk_aversion: 8.0,
                elasticity_of_intertemporal_substitution: 1.45,
            },
        );
        let kp = ql_fixed_income::evaluate_kang_pflueger_corporate_bond_inflation_risk(
            &ql_fixed_income::KangPfluegerCorporateInflationRiskConfig {
                baseline_real_credit_spread_bps: 92.0 + credit_bump * 800.0,
                inflation_volatility: 0.023,
                stock_inflation_correlation: -0.30,
                firm_leverage_ratio: 0.42,
                real_asset_volatility: vol,
            },
        );
        let oz = ql_credit::evaluate_oehmke_zawadowski_cds_market_standardization_basis(
            &ql_credit::OehmkeZawadowskiCdsAnatomyConfig {
                underlying_bond_issue_count: 13.0,
                default_belief_disagreement_bps: 42.0 + credit_bump * 500.0,
                baseline_bond_illiquidity_bps: 30.0,
                standardized_cds_transaction_cost_bps: 8.0,
                arbitrageur_funding_cost_bps: 26.0,
            },
        );
        let gpp = ql_vol::evaluate_garleanu_pedersen_poteshman_demand_based_option_skew(
            &ql_vol::GarleanuPedersenPoteshmanDemandOptionConfig {
                fundamental_underlying_volatility: vol,
                end_user_net_put_demand: 1.38 + credit_bump * 10.0,
                dealer_inventory_risk_aversion: 0.52,
                unhedgeable_gamma_jump_variance: 0.030,
                maturity_years: 0.25,
            },
        );
        let bc = ql_xva::evaluate_brigo_chourdakis_cds_spread_vol_wwr_cva(
            &ql_xva::BrigoChourdakisCdsVolWwrCvaConfig {
                reference_initial_hazard_rate: 0.021 + credit_bump * 0.5,
                counterparty_initial_hazard_rate: 0.015,
                reference_spread_volatility: 0.33,
                survival_copula_correlation: 0.40,
                counterparty_loss_given_default: 0.58,
            },
        );
        let gn = ql_commodities::evaluate_gospodinov_ng_convenience_yield_inflation_predictor(
            &ql_commodities::GospodinovNgConvenienceYieldInflationConfig {
                convenience_yield_pc1_level: 0.030 + credit_bump * 0.5,
                convenience_yield_pc2_slope: 0.014,
                lagged_headline_inflation: 0.023,
                macro_output_gap: 0.007,
                convenience_yield_inflation_loading: 0.26,
            },
        );
        let lsv = ql_fx::evaluate_lustig_stathopoulos_verdelhan_term_structure_fx_carry(
            &ql_fx::LustigStathopoulosVerdelhanTermCarryConfig {
                short_horizon_fx_carry_premium: 0.046 + rate * 0.1,
                funding_currency_bond_term_premium: 0.023,
                investment_currency_bond_term_premium: -0.011,
                country_factor_mean_reversion: 0.26,
                permanent_sdf_component_share: 0.75,
            },
        );
        let gy = ql_exotics::evaluate_geman_yor_double_barrier_probabilistic_laplace(
            &ql_exotics::GemanYorDoubleBarrierLaplaceConfig {
                spot_price: m.eq_spot.max(90.0),
                lower_knockout_barrier: (m.eq_spot * 0.80).max(70.0),
                upper_knockout_barrier: (m.eq_spot * 1.25).max(115.0),
                strike_price: (m.eq_spot * 0.98).max(88.0),
                volatility: vol,
                risk_free_rate: rate.max(0.01),
                maturity_years: 0.5,
            },
        );
        let stamb = ql_portfolio::evaluate_stambaugh_predictive_regression_bayesian_allocation(
            &ql_portfolio::StambaughPredictiveRegressionAllocationConfig {
                ols_predictive_slope: 0.036 + credit_bump * 0.2,
                predictor_persistence_rho: 0.92,
                return_predictor_innovation_cov: -0.0017,
                predictor_innovation_variance: 0.00085,
                sample_size_observations: 230.0,
                relative_risk_aversion: 3.8,
            },
        );
        let nps = ql_portfolio::evaluate_natarajan_pachamanova_sim_asymmetric_robust_var(
            &ql_portfolio::NatarajanPachamanovaSimAsymmetricVarConfig {
                expected_portfolio_return: 0.011,
                backward_downside_deviation: 0.066 + credit_bump * 0.5,
                forward_upside_deviation: 0.043,
                tail_probability_epsilon: 0.05,
                downside_correlation_concentration: 0.52,
            },
        );
        let afx = ql_dml::evaluate_ait_sahalia_fan_xiu_hayashi_yoshida_qmle_covariance(
            &ql_dml::AitSahaliaFanXiuSynchronizedQmleCovConfig {
                polarized_plus_portfolio_qmle_iv: 0.00070 + credit_bump * 0.005,
                polarized_minus_portfolio_qmle_iv: 0.00023,
                asset_one_qmle_variance: 0.00024,
                asset_two_qmle_variance: 0.00022,
                asynchronous_interarrival_seconds: 4.2,
                microstructure_noise_variance: 0.000016,
            },
        );
        let ep_org = ql_models::evaluate_eisfeldt_papanikolaou_organization_capital_sdf(
            &ql_models::EisfeldtPapanikolaouOrgCapitalSdfConfig {
                organization_to_physical_capital_ratio: 0.70,
                key_talent_outside_option_sensitivity: 0.62 + credit_bump * 2.0,
                frontier_technology_shock_volatility: 0.135,
                frontier_shock_risk_price: 0.36,
                aggregate_productivity_risk_price: 0.052,
            },
        );
        (bs.ten_year_nominal_bond_risk_premium + bs.inflation_uncertainty_premium_share)
            + kp.equilibrium_nominal_credit_spread_bps * 0.01
            + oz.total_net_cds_to_debt_pct * 0.1
            + gpp.equilibrium_atm_implied_volatility
            + bc.wrong_way_stochastic_vol_cva_bps * 0.01
            + gn.augmented_one_year_inflation_forecast * 10.0
            + lsv.short_minus_long_carry_slope * 10.0
            + gy.double_barrier_knockout_call_price * 0.1
            + stamb.bayesian_posterior_equity_weight
            + nps.asymmetric_robust_var
            + afx.qmle_synchronized_correlation
            + (ep_org.high_org_capital_expected_return + ep_org.omk_organization_capital_spread)
    }
    pub fn bansal_shaliastovich_bond_uncertainty_kang_pflueger_corporate_inflation_oehmke_zawadowski_cds_anatomy_garleanu_pedersen_poteshman_demand_option_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::bansal_shaliastovich_bond_uncertainty_kang_pflueger_corporate_inflation_oehmke_zawadowski_cds_anatomy_garleanu_pedersen_poteshman_demand_option_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn boenkost_schmidt_xccy_basis_ammann_kind_wilde_convertible_andersen_sidenius_basu_recursive_cdo_bekaert_hoerova_vix_variance_premium_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
        let bs_xccy = ql_curves::evaluate_boenkost_schmidt_cross_currency_basis_discounting(
            &ql_curves::BoenkostSchmidtCrossCurrencyBasisConfig {
                domestic_ois_rate: rate + 0.012,
                foreign_ois_rate: rate * 0.85,
                domestic_ibor_ois_spread: 0.0017 + credit_bump * 0.25,
                foreign_ibor_ois_spread: 0.0025 + credit_bump * 0.30,
                cross_currency_basis_spread: -0.0030 - credit_bump * 0.40,
                fx_rate_covariance_adjustment: 0.0006,
            },
        );
        let akw = ql_fixed_income::evaluate_ammann_kind_wilde_convertible_decomposition(
            &ql_fixed_income::AmmannKindWildeConvertibleConfig {
                conversion_parity_pct: m.eq_spot.max(85.0) * 0.96,
                risk_free_rate: rate.max(0.01),
                credit_spread: 0.021 + credit_bump * 1.5,
                equity_volatility: vol,
                call_trigger_pct: 130.0,
                observed_market_price_pct: 102.0,
            },
        );
        let asb = ql_credit::evaluate_andersen_sidenius_basu_recursive_cdo(
            &ql_credit::AndersenSideniusBasuCdoConfig {
                portfolio_hazard_rate: 0.015 + credit_bump * 0.4,
                systemic_factor_loading: 0.46,
                baseline_lgd: 0.58,
                downturn_lgd_sensitivity: 0.42,
                mezzanine_detachment: 0.07,
            },
        );
        let bh = ql_vol::evaluate_bekaert_hoerova_vix_variance_premium_decomposition(
            &ql_vol::BekaertHoerovaVixDecompositionConfig {
                vix_squared: (vol * vol).max(0.025) + 0.01,
                continuous_realized_variance: 0.021,
                jump_variation_component: 0.005 + credit_bump * 0.1,
                downside_leverage_semivariance: 0.013,
                vrp_return_loading: 1.80,
            },
        );
        let ppb = ql_xva::evaluate_pallavicini_perini_brigo_nonlinear_funding_collateral_xva(
            &ql_xva::PallaviciniPeriniBrigoFundingConfig {
                collateralization_fraction: 0.62,
                csa_remuneration_spread: 0.0012,
                treasury_borrowing_spread: 0.0082 + credit_bump * 0.5,
                counterparty_credit_spread: 0.0135 + credit_bump * 0.8,
                rehypothecation_fraction: 0.78,
            },
        );
        let go = ql_commodities::evaluate_geman_ohana_scarcity_inventory_volatility(
            &ql_commodities::GemanOhanaScarcityVolatilityConfig {
                normalized_inventory: 0.78,
                scarcity_threshold_inventory: 0.95,
                baseline_spot_volatility: 0.23 + credit_bump * 0.5,
                scarcity_volatility_amplification: 0.52,
                forward_mean_reversion_speed: 0.40,
            },
        );
        let el = ql_fx::evaluate_evans_lyons_fx_order_flow_microstructure(
            &ql_fx::EvansLyonsOrderFlowConfig {
                net_interdealer_order_flow: 1.35 + credit_bump * 5.0,
                public_interest_differential_change: 0.0012,
                portfolio_shift_impact_coeff: 0.0040,
                public_risk_absorption_capacity: 0.84,
                interdealer_hot_potato_shading: 0.0011,
            },
        );
        let ceg = ql_exotics::evaluate_carr_ellis_gupta_static_barrier_hedge(
            &ql_exotics::CarrEllisGuptaStaticHedgeConfig {
                spot: m.eq_spot.max(92.0),
                strike: (m.eq_spot * 1.02).max(94.0),
                lower_barrier: (m.eq_spot * 0.85).max(78.0),
                volatility: vol,
                risk_free_rate: rate.max(0.01),
                smile_skew_parameter: -0.18,
            },
        );
        let afp = ql_portfolio::evaluate_asness_frazzini_pedersen_quality_minus_junk(
            &ql_portfolio::AsnessFrazziniPedersenQmjConfig {
                profitability_z_score: 1.10,
                growth_z_score: 0.92,
                safety_z_score: 1.20 + credit_bump * 3.0,
                required_return_discount_rate: 0.062 + rate * 0.2,
                quality_mispricing_attenuation: 0.40,
            },
        );
        let cks = ql_portfolio::evaluate_cont_kukanov_stoikov_limit_order_book_impact(
            &ql_portfolio::ContKukanovStoikovOrderFlowImbalanceConfig {
                bid_net_order_flow: 410.0,
                ask_net_order_flow: 135.0,
                average_queue_depth: 245.0,
                impact_proportionality_coeff: 0.70 + credit_bump * 2.0,
                depth_scaling_exponent: 0.95,
            },
        );
        let tt = ql_dml::evaluate_todorov_tauchen_activity_signature_jump_diffusion(
            &ql_dml::TodorovTauchenActivitySignatureConfig {
                diffusive_volatility: 0.17 + credit_bump,
                jump_activity_scale: 0.042,
                true_blumenthal_getoor_index: 1.42,
                two_scale_mesh_ratio: 2.0,
                evaluation_power_p: 1.45,
            },
        );
        let lpy = ql_models::evaluate_lin_palazzo_yang_old_capital_mortality_sdf(
            &ql_models::LinPalazzoYangOldCapitalAgeSdfConfig {
                firm_capital_age_years: 11.0,
                frontier_tech_volatility: 0.15 + credit_bump,
                adoption_fixed_cost: 0.26,
                old_capital_operating_cost: 0.17,
                embodied_tech_risk_price: 0.40,
            },
        );
        bs_xccy.single_vs_dual_curve_npv_wedge_bps * 0.02
            + akw.theoretical_convertible_price_pct * 0.05
            + asb.mezzanine_tranche_spread_bps * 0.01
            + bh.expected_equity_excess_return_bps * 0.01
            + ppb.total_nonlinear_xva_bps * 0.02
            + go.scarcity_spot_volatility
            + el.total_exchange_rate_change_bps * 0.02
            + ceg.static_replication_doc_price * 0.1
            + afp.qmj_annualized_alpha_bps * 0.01
            + cks.predicted_mid_price_change_ticks
            + tt.activity_signature_at_p
            + (lpy.firm_expected_excess_return + lpy.old_minus_young_capital_spread_bps * 0.001)
    }
    pub fn boenkost_schmidt_xccy_basis_ammann_kind_wilde_convertible_andersen_sidenius_basu_recursive_cdo_bekaert_hoerova_vix_variance_premium_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::boenkost_schmidt_xccy_basis_ammann_kind_wilde_convertible_andersen_sidenius_basu_recursive_cdo_bekaert_hoerova_vix_variance_premium_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn fontaine_garcia_bond_liquidity_kitsul_wright_inflation_density_hull_predescu_white_cds_rating_basis_cont_da_fonseca_implied_surface_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
        let fg = ql_curves::evaluate_fontaine_garcia_bond_liquidity_funding_factor(
            &ql_curves::FontaineGarciaBondLiquidityConfig {
                funding_liquidity_factor: 1.30 + credit_bump * 8.0,
                bond_age_years: 2.0,
                repo_specialness_bps: 23.0 + credit_bump * 250.0,
                intermediary_funding_shadow_cost: 0.52,
                age_liquidity_decay_rate: 0.82,
            },
        );
        let kw = ql_fixed_income::evaluate_kitsul_wright_inflation_caps_floors_density(
            &ql_fixed_income::KitsulWrightInflationOptionDensityConfig {
                mean_inflation_expectation: 0.019 + rate * 0.05,
                atm_inflation_volatility: 0.014 + credit_bump * 0.1,
                deflation_wing_skew: 0.34,
                tail_kurtosis_parameter: 0.27,
                deflation_state_price_aversion: 0.62,
            },
        );
        let hpw = ql_credit::evaluate_hull_predescu_white_cds_bond_rating_basis(
            &ql_credit::HullPredescuWhiteCdsRatingBasisConfig {
                corporate_bond_yield_bps: 535.0 + credit_bump * 1000.0,
                benchmark_swap_rate_bps: 378.0,
                swap_treasury_offset_bps: 34.0,
                negative_watch_signal_intensity: 1.20 + credit_bump * 5.0,
                ctd_delivery_option_bps: 10.5,
            },
        );
        let cdf = ql_vol::evaluate_cont_da_fonseca_implied_surface_karhunen_loeve(
            &ql_vol::ContDaFonsecaImpliedSurfaceFactorConfig {
                baseline_atm_volatility: vol,
                level_eigenmode_shock: 0.05 + credit_bump,
                skew_eigenmode_shock: 0.04,
                convexity_eigenmode_shock: 0.03,
                eigenmode_mean_reversion: 2.3,
            },
        );
        let ft = ql_xva::evaluate_fujii_takahashi_asymmetric_collateral_cva(
            &ql_xva::FujiiTakahashiAsymmetricCollateralXvaConfig {
                counterparty_posting_ratio: 0.44,
                institution_posting_ratio: 0.82,
                foreign_collateral_basis_spread: 0.0026,
                counterparty_hazard_rate: 0.021 + credit_bump * 0.5,
                institution_hazard_rate: 0.012,
            },
        );
        let bgr = ql_commodities::evaluate_bakshi_gao_rossi_commodity_cross_section_factors(
            &ql_commodities::BakshiGaoRossiCommodityThreeFactorConfig {
                average_commodity_factor_return: 0.046,
                carry_slope_factor_return: 0.080 + credit_bump * 0.5,
                momentum_factor_return: 0.092,
                contract_carry_beta: 0.86,
                global_volatility_risk_shock: 0.15,
            },
        );
        let cdp = ql_fx::evaluate_clarida_davis_pedersen_fx_carry_vol_regime(
            &ql_fx::ClaridaDavisPedersenCarryRegimeConfig {
                interest_rate_differential: 0.044 + rate * 0.1,
                fx_volatility_level: 0.092 + credit_bump * 0.5,
                regime_threshold_volatility: 0.135,
                low_vol_fama_beta: -0.62,
                high_vol_unwind_beta: 1.52,
            },
        );
        let ap = ql_exotics::evaluate_avellaneda_paras_lagrangian_uncertain_volatility(
            &ql_exotics::AvellanedaParasUncertainVolatilityConfig {
                spot: m.eq_spot.max(92.0),
                min_volatility: (vol * 0.75).max(0.10),
                max_volatility: (vol * 1.35).max(0.22),
                lower_call_strike: (m.eq_spot * 0.95).max(88.0),
                upper_call_strike: (m.eq_spot * 1.05).max(98.0),
            },
        );
        let sy = ql_portfolio::evaluate_stambaugh_yuan_cluster_mispricing_allocation(
            &ql_portfolio::StambaughYuanMispricingFactorConfig {
                management_cluster_score: 1.12,
                performance_cluster_score: 1.22,
                investor_sentiment_index: 0.60,
                short_leg_arbitrage_friction: 0.40 + credit_bump * 2.0,
                risk_aversion: 3.4,
            },
        );
        let hjm = ql_portfolio::evaluate_hendershott_jones_menkveld_algo_liquidity_spread(
            &ql_portfolio::HendershottJonesMenkveldAlgoLiquidityConfig {
                algorithmic_message_intensity: 2.1,
                baseline_effective_spread_bps: 9.4 + credit_bump * 50.0,
                baseline_adverse_selection_bps: 5.6,
                algo_quote_defense_efficiency: 0.72,
                inventory_holding_cost_bps: 1.85,
            },
        );
        let jt = ql_dml::evaluate_jacod_todorov_bivariate_cojump_test(
            &ql_dml::JacodTodorovCojumpTestConfig {
                fine_scale_cross_power_variation: 0.00046 + credit_bump * 0.002,
                coarse_scale_cross_power_variation: 0.00054 + credit_bump * 0.0025,
                continuous_diffusive_cross_quarticity: 0.000085,
                sampling_scale_ratio_k: 2.0,
                systemic_cojump_intensity: 0.70,
            },
        );
        let ckns = ql_models::evaluate_croce_kung_nguyen_schmid_fiscal_uncertainty_sdf(
            &ql_models::CroceKungNguyenSchmidFiscalSdfConfig {
                public_debt_to_gdp: 0.86 + credit_bump * 2.0,
                distortionary_tax_rate: 0.31,
                fiscal_smoothing_persistence: 0.82,
                fiscal_policy_shock_volatility: 0.023,
                early_resolution_preference_wedge: 8.2,
            },
        );
        fg.off_the_run_yield_spread_bps * 0.05
            + kw.risk_neutral_deflation_prob
            + hpw.equilibrium_cds_spread_bps * 0.01
            + cdf.perturbed_otm_put_volatility
            + ft.total_asymmetric_xva_bps * 0.02
            + bgr.expected_commodity_excess_return_bps * 0.005
            + cdp.expected_carry_excess_return_bps * 0.01
            + ap.bsb_super_replication_ask_price * 0.2
            + sy.optimal_mispricing_portfolio_weight
            + hjm.effective_half_spread_bps * 0.1
            + jt.cojump_covariation_share
            + (ckns.fiscal_augmented_equity_premium_bps * 0.01
                + ckns.long_run_fiscal_risk_amplification)
    }
    pub fn fontaine_garcia_bond_liquidity_kitsul_wright_inflation_density_hull_predescu_white_cds_rating_basis_cont_da_fonseca_implied_surface_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::fontaine_garcia_bond_liquidity_kitsul_wright_inflation_density_hull_predescu_white_cds_rating_basis_cont_da_fonseca_implied_surface_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn hu_pan_wang_treasury_noise_he_milbradt_endogenous_bond_liquidity_cousin_laurent_local_intensity_cdo_gatheral_jaisson_rosenbaum_rough_vol_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
        let hpw = ql_curves::evaluate_hu_pan_wang_treasury_noise_illiquidity_factor(
            &ql_curves::HuPanWangYieldCurveNoiseConfig {
                rmse_fitting_deviation_bps: 3.2 + credit_bump * 45.0,
                intermediary_leverage_tightness: 1.35 + credit_bump * 6.0,
                seasoned_issue_age_dispersion: 2.4,
                repo_haircut_shock_bps: 18.0 + credit_bump * 120.0,
                noise_beta_sensitivity: 0.85,
            },
        );
        let hm = ql_fixed_income::evaluate_he_milbradt_endogenous_default_liquidity_spiral(
            &ql_fixed_income::HeMilbradtEndogenousBondLiquidityConfig {
                cash_flow_volatility: vol,
                dealer_bargaining_bid_ask_bps: 65.0 + credit_bump * 800.0,
                liquidity_shock_arrival_intensity: 0.45 + credit_bump * 2.0,
                rollover_refinancing_rate: 0.35,
                distance_to_default_ratio: 0.42,
            },
        );
        let cl = ql_credit::evaluate_cousin_laurent_local_intensity_cdo_tranche(
            &ql_credit::CousinLaurentLocalIntensityCdoConfig {
                base_portfolio_hazard_rate: 0.022 + credit_bump * 0.5,
                contagion_convexity_slope: 0.38 + credit_bump * 1.5,
                attachment_point: 0.03,
                detachment_point: 0.07,
                recovery_rate: 0.40,
            },
        );
        let gjr = ql_vol::evaluate_gatheral_jaisson_rosenbaum_rough_volatility_scaling(
            &ql_vol::GatheralJaissonRosenbaumRoughVolConfig {
                hurst_exponent: 0.12,
                vol_of_vol_nu: 0.32 + credit_bump * 1.2,
                spot_instantaneous_vol: vol,
                spot_vol_correlation_rho: -0.72,
                time_to_maturity: 0.25,
            },
        );
        let ekpq = ql_xva::evaluate_el_karoui_peng_quenez_asymmetric_rate_bsde_xva(
            &ql_xva::ElKarouiPengQuenezNonlinearBsdeFundingConfig {
                uncollateralized_borrowing_rate: rate + 0.018,
                lending_placement_rate: rate + 0.002,
                net_cash_account_balance: -0.65 - credit_bump * 2.0,
                hedging_portfolio_volatility_z: vol,
                ambiguity_aversion_kappa: 0.28,
            },
        );
        let gn = ql_commodities::evaluate_geman_nguyen_scarcity_forward_curve_dynamics(
            &ql_commodities::GemanNguyenInventoryForwardCurveConfig {
                spot_price: 12.4 + credit_bump * 10.0,
                reconstructed_world_inventory: 0.16,
                scarcity_elasticity_gamma: 0.42,
                seasonal_harvest_amplitude: 0.065,
                maturity_years: 0.75,
            },
        );
        let bp = ql_fx::evaluate_bakshi_panayotov_dynamic_fx_carry_predictability(
            &ql_fx::BakshiPanayotovCarryPredictabilityConfig {
                average_forward_discount_bps: 285.0 + credit_bump * 500.0,
                commodity_index_growth: 0.042,
                global_fx_volatility_change: -0.015 + credit_bump * 0.5,
                global_equity_liquidity_beta: 0.68,
                crash_protection_strike_otm: 0.05,
            },
        );
        let vecer = ql_exotics::evaluate_vecer_tradable_account_asian_option(
            &ql_exotics::VecerUnifiedAsianPdeConfig {
                spot_price: m.eq_spot.max(92.0),
                fixed_strike: (m.eq_spot * 0.98).max(90.0),
                volatility: vol,
                risk_free_rate: rate.max(0.01),
                maturity_years: 1.0,
            },
        );
        let cdt = ql_portfolio::evaluate_clarke_de_silva_thorley_analytic_min_variance(
            &ql_portfolio::ClarkeDeSilvaThorleyMinVarianceConfig {
                market_factor_volatility: vol,
                asset_market_beta: 0.72,
                cross_sectional_beta_threshold: 0.95,
                idiosyncratic_volatility: 0.21,
                average_idiosyncratic_variance: 0.045,
            },
        );
        let bhr = ql_portfolio::evaluate_brogaard_hendershott_riordan_hft_price_discovery(
            &ql_portfolio::BrogaardHendershottRiordanHftDiscoveryConfig {
                hft_aggressive_order_imbalance: 1.45 + credit_bump * 8.0,
                hft_passive_limit_imbalance: -0.85,
                permanent_information_beta_bps: 3.8,
                transitory_pricing_error_bps: 4.5,
                adverse_selection_passive_cost_bps: 2.1,
            },
        );
        let cpv = ql_dml::evaluate_christensen_podolskij_vetter_hy_preaveraged_cov(
            &ql_dml::ChristensenPodolskijVetterModulatedPreaverageConfig {
                raw_preaveraged_hayashi_yoshida_cov: 0.00042 + credit_bump * 0.002,
                microstructure_noise_cross_cov: 0.000035,
                preaveraging_bandwidth_theta: 0.85,
                refresh_time_sample_fraction: 0.64,
                asset_volatilities_product: 0.00068,
            },
        );
        let ksw = ql_models::evaluate_kuehn_simutin_wang_labor_search_tightness_sdf(
            &ql_models::KuehnSimutinWangLaborSearchCapmConfig {
                vacancy_to_unemployment_tightness: 0.78 + credit_bump * 3.0,
                matching_efficiency_shock: 0.035,
                firm_hiring_replacement_intensity: 0.62,
                market_factor_beta: 1.05,
                vacancy_posting_cost_ratio: 0.18,
            },
        );
        hpw.noise_risk_premium_bps * 0.02
            + hm.total_corporate_yield_spread_bps * 0.01
            + cl.tranche_par_spread_bps * 0.005
            + gjr.rough_forward_variance_level
            + ekpq.nonlinear_bsde_total_xva_bps * 0.005
            + gn.equilibrium_futures_price * 0.1
            + bp.dynamic_hedged_carry_sharpe
            + vecer.vecer_pde_asian_call_price * 0.2
            + cdt.optimal_min_variance_weight
            + bhr.net_hft_trading_revenue_bps * 0.1
            + cpv.epps_corrected_correlation
            + ksw.expected_equity_excess_return_bps * 0.01
    }
    pub fn hu_pan_wang_treasury_noise_he_milbradt_endogenous_bond_liquidity_cousin_laurent_local_intensity_cdo_gatheral_jaisson_rosenbaum_rough_vol_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::hu_pan_wang_treasury_noise_he_milbradt_endogenous_bond_liquidity_cousin_laurent_local_intensity_cdo_gatheral_jaisson_rosenbaum_rough_vol_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn hordahl_tristani_vestin_macro_yield_schwartz_torous_proportional_hazards_mbs_duffie_pedersen_singleton_sovereign_spread_dumas_fleming_whaley_implied_vol_function_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
        let htv = ql_curves::evaluate_hordahl_tristani_vestin_macro_term_structure(
            &ql_curves::HordahlTristaniVestinMacroTermStructureConfig {
                central_bank_inflation_target: 0.022 + credit_bump * 0.5,
                realized_inflation_gap: 0.008 + credit_bump,
                output_gap: 0.006,
                policy_inertia_rho: 0.72,
                bond_maturity_years: 5.0,
            },
        );
        let st = ql_fixed_income::evaluate_schwartz_torous_proportional_hazards_mbs(
            &ql_fixed_income::SchwartzTorousProportionalHazardsMbsConfig {
                pool_age_years: 3.5,
                refinancing_incentive_spread: 0.012 - credit_bump * 0.5,
                burnout_log_balance_ratio: -0.15,
                log_logistic_shape_p: 2.2,
                log_logistic_scale_gamma: 0.28,
            },
        );
        let dps = ql_credit::evaluate_duffie_pedersen_singleton_sovereign_restructuring_spread(
            &ql_credit::DuffiePedersenSingletonSovereignSpreadConfig {
                restructuring_hazard_rate: 0.065 + credit_bump * 1.5,
                fractional_loss_given_restructuring: 0.55,
                sovereign_illiquidity_bps: 85.0 + credit_bump * 500.0,
                fiscal_reserve_coverage_ratio: 1.25,
                maturity_years: 5.0,
            },
        );
        let dfw = ql_vol::evaluate_dumas_fleming_whaley_implied_vol_function(
            &ql_vol::DumasFlemingWhaleyDeterministicVolFunctionConfig {
                baseline_atm_vol_a0: vol,
                log_moneyness: -0.10,
                moneyness_skew_a1: -0.24 - credit_bump * 2.0,
                moneyness_curvature_a2: 0.45,
                time_to_expiration: 0.50,
            },
        );
        let caf = ql_xva::evaluate_cesari_aquilina_filipovic_american_monte_carlo_cva(
            &ql_xva::CesariAquilinaFilipovicAmericanCvaConfig {
                current_mark_to_market: 0.35 + rate * 2.0,
                netting_set_exposure_volatility: vol,
                csa_margin_threshold: 0.50,
                counterparty_hazard_rate: 0.024 + credit_bump * 0.8,
                break_clause_exercise_intensity: 0.40,
            },
        );
        let sor = ql_commodities::evaluate_sorensen_seasonal_agricultural_futures_curve(
            &ql_commodities::SorensenSeasonalAgriculturalFuturesConfig {
                long_run_log_price_level: 2.55 + credit_bump * 2.0,
                short_term_stationary_deviation: 0.14,
                mean_reversion_speed_kappa: 1.35,
                harvest_cosine_amplitude: 0.085,
                delivery_maturity_years: 0.40,
            },
        );
        let dcrs = ql_fx::evaluate_della_corte_riddiough_sarno_global_imbalance_fx(
            &ql_fx::DellaCorteRiddioughSarnoGlobalImbalanceConfig {
                net_foreign_debt_to_gdp: 0.42 + credit_bump * 2.0,
                foreign_currency_liability_share: 0.68,
                intermediary_risk_aversion_gamma: 1.35 + credit_bump * 5.0,
                interest_rate_differential_bps: 240.0,
                global_funding_illiquidity_shock: 0.30 + credit_bump * 4.0,
            },
        );
        let bl = ql_exotics::evaluate_boyle_lau_binomial_barrier_layer_alignment(
            &ql_exotics::BoyleLauLatticeBarrierAlignmentConfig {
                spot_price: m.eq_spot.max(92.0),
                barrier_level: (m.eq_spot * 0.88).max(80.0),
                volatility: vol,
                maturity_years: 0.75,
                target_barrier_layer_index: 4.0,
            },
        );
        let pas = ql_portfolio::evaluate_pastor_dogmatic_prior_model_mispricing_allocation(
            &ql_portfolio::PastorAssetPricingPriorAllocationConfig {
                sample_alpha_estimate: 0.035 + credit_bump * 0.5,
                prior_mispricing_std_sigma_alpha: 0.015,
                sample_alpha_std_error: 0.018,
                benchmark_beta: 1.12,
                benchmark_expected_excess_return: 0.065,
            },
        );
        let gs = ql_portfolio::evaluate_goh_sim_tractable_distributionally_robust_risk(
            &ql_portfolio::GohSimDistributionallyRobustRiskConfig {
                expected_portfolio_loss: 0.045 + credit_bump * 1.2,
                positive_deviation_bound: 0.14 + credit_bump,
                negative_deviation_bound: 0.09,
                support_upper_bound: 0.85,
                ambiguity_aversion_theta: 0.65,
            },
        );
        let asm = ql_dml::evaluate_ait_sahalia_mancini_tsrv_quadratic_variation_forecast(
            &ql_dml::AitSahaliaManciniTsrvForecastConfig {
                subsampled_slow_scale_rv: 0.00024 + credit_bump * 0.002,
                fast_all_tick_rv: 0.00068 + credit_bump * 0.005,
                subgrid_scale_ratio: 0.08,
                multi_horizon_tsrv_persistence: 0.00018,
                forecast_horizon_days: 5.0,
            },
        );
        let gky = ql_models::evaluate_gomes_kogan_yogo_durable_output_cyclicality_sdf(
            &ql_models::GomesKoganYogoDurableGoodsOutputSdfConfig {
                durable_expenditure_to_stock_ratio: 0.18 - credit_bump * 1.5,
                nondurable_consumption_growth: 0.018 - credit_bump,
                durable_depreciation_rate: 0.15,
                durable_nondurable_substitution_elasticity: 0.85,
                sector_output_durability_beta: 0.90,
            },
        );
        htv.nominal_zero_yield * 10.0
            + st.mbs_passthrough_price * 0.02
            + dps.sovereign_bond_yield_spread_bps * 0.005
            + dfw.implied_local_volatility
            + caf.break_clause_mitigated_cva_bps * 0.002
            + sor.seasonal_futures_price * 0.1
            + dcrs.total_expected_currency_excess_return_bps * 0.005
            + bl.aligned_barrier_option_price * 0.2
            + pas.optimal_active_weight
            + gs.tractable_ldr_robust_risk
            + asm.forecast_efficiency_gain_ratio
            + gky.sector_expected_excess_return_bps * 0.005
    }
    pub fn hordahl_tristani_vestin_macro_yield_schwartz_torous_proportional_hazards_mbs_duffie_pedersen_singleton_sovereign_spread_dumas_fleming_whaley_implied_vol_function_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::hordahl_tristani_vestin_macro_yield_schwartz_torous_proportional_hazards_mbs_duffie_pedersen_singleton_sovereign_spread_dumas_fleming_whaley_implied_vol_function_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
}
