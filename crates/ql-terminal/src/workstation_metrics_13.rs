impl DeskWorkstation {
    pub fn filipovic_trolle_interbank_risk_korkeamaki_moore_convertible_call_kalemanova_schmid_werner_nig_cdo_egloff_leippold_wu_varswap_term_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
        let ft = ql_curves::evaluate_filipovic_trolle_interbank_basis_decomposition(
            &ql_curves::FilipovicTrolleInterbankRiskConfig {
                panel_bank_default_intensity: 0.0045 + credit_bump * 0.25,
                interbank_liquidity_factor: 0.0038 + credit_bump * 0.20,
                panel_renewal_attenuation_rate: 0.45,
                loss_given_interbank_default: 0.60,
                tenor_horizon_years: 0.50,
            },
        );
        let km = ql_fixed_income::evaluate_korkeamaki_moore_convertible_call_investment_timing(
            &ql_fixed_income::KorkeamakiMooreConvertibleCallDesignConfig {
                conversion_parity_value: m.eq_spot.max(90.0),
                call_trigger_price: 115.0,
                hard_call_protection_years: 1.5,
                capital_investment_arrival_rate: 0.45,
                equity_volatility: vol,
            },
        );
        let ksw = ql_credit::evaluate_kalemanova_schmid_werner_nig_copula_cdo_tranche(
            &ql_credit::KalemanovaSchmidWernerNigCdoConfig {
                nig_tail_heaviness_alpha: 1.65,
                nig_skewness_beta: -0.45 - credit_bump * 4.0,
                factor_correlation_rho: 0.32,
                portfolio_default_probability: 0.045 + credit_bump * 0.8,
                tranche_detachment_point: 0.07,
            },
        );
        let elw = ql_vol::evaluate_egloff_leippold_wu_two_factor_variance_swap_allocation(
            &ql_vol::EgloffLeippoldWuVarianceSwapTermConfig {
                instantaneous_variance_v: vol * vol,
                central_tendency_variance_m: 0.036 + credit_bump * 0.5,
                fast_reversion_kappa_v: 4.5,
                slow_reversion_kappa_m: 0.65,
                swap_maturity_years: 0.50,
            },
        );
        let cher = ql_xva::evaluate_cherubini_contingent_cds_copula_cva_replication(
            &ql_xva::CherubiniContingentCdsCopulaCvaConfig {
                underlying_swaption_value: 0.045 + rate * 0.2,
                counterparty_survival_prob: (0.88 - credit_bump * 2.0).max(0.50),
                credit_exposure_copula_dependence: 0.42 + credit_bump * 3.0,
                counterparty_lgd: 0.60,
                ccds_seller_basis_bps: 12.0,
            },
        );
        let ff = ql_commodities::evaluate_fama_french_commodity_basis_storage_split(
            &ql_commodities::FamaFrenchCommodityStorageBasisConfig {
                log_futures_spot_basis: -0.032 - credit_bump,
                interest_rate_carry: rate,
                physical_warehousing_cost: 0.024,
                spot_forecast_slope_beta: 0.58,
                inventory_scarcity_index: 1.30 + credit_bump * 5.0,
            },
        );
        let crs = ql_fx::evaluate_colacito_riddiough_sarno_output_gap_currency_factor(
            &ql_fx::ColacitoRiddioughSarnoBusinessCycleFxConfig {
                relative_output_gap_differential: 0.024 + credit_bump,
                nominal_carry_differential_bps: 180.0 + credit_bump * 400.0,
                sdf_cyclicality_sensitivity: 1.15,
                real_exchange_rate_misalignment: -0.04,
                cross_country_gap_dispersion: 0.018,
            },
        );
        let hs = ql_exotics::evaluate_howison_steinberg_matched_asymptotic_discrete_barrier(
            &ql_exotics::HowisonSteinbergMatchedAsymptoticBarrierConfig {
                spot_price: m.eq_spot.max(92.0),
                down_barrier_level: (m.eq_spot * 0.86).max(78.0),
                barrier_local_volatility: vol,
                monitoring_interval_dt: 0.02,
                risk_free_rate: rate.max(0.01),
            },
        );
        let hxz = ql_portfolio::evaluate_hou_xue_zhang_q_factor_expected_return(
            &ql_portfolio::HouXueZhangInvestmentQFactorConfig {
                market_beta: 1.02 + credit_bump * 2.0,
                size_me_beta: 0.25,
                investment_to_assets_rate: 0.08,
                return_on_equity_roe: 0.16,
                adjustment_cost_slope: 2.4,
            },
        );
        let fkk = ql_portfolio::evaluate_foucault_kadan_kandel_dynamic_lob_resiliency(
            &ql_portfolio::FoucaultKadanKandelDynamicLobResiliencyConfig {
                order_arrival_rate_lambda: 4.5,
                patient_trader_proportion: 0.62,
                waiting_cost_rate_bps: 0.85 + credit_bump * 10.0,
                minimum_tick_size_bps: 1.5,
                current_spread_in_ticks: 3.0,
            },
        );
        let cr = ql_dml::evaluate_corsi_reno_persistent_leverage_har_cj_forecast(
            &ql_dml::CorsiRenoPersistentLeverageHarConfig {
                daily_continuous_variation: 0.00016 + credit_bump * 0.002,
                multi_horizon_continuous_variation: 0.00014,
                negative_return_shock: -0.018 - credit_bump * 0.5,
                realized_jump_variation: 0.000045,
                leverage_persistence_gamma: 0.85,
            },
        );
        let blv = ql_models::evaluate_belo_lin_vitorino_brand_capital_intangible_sdf(
            &ql_models::BeloLinVitorinoBrandCapitalSdfConfig {
                advertising_to_brand_capital_rate: 0.22,
                brand_to_physical_capital_ratio: 0.38 + credit_bump * 2.0,
                brand_depreciation_rate: 0.20,
                brand_adjustment_convexity: 2.5,
                aggregate_productivity_beta: 1.05,
            },
        );
        ft.total_interbank_basis_bps * 0.02
            + km.net_convertible_bond_value * 0.02
            + ksw.equity_tranche_expected_loss
            + elw.fair_variance_swap_rate * 5.0
            + cher.copula_ccds_fair_premium_bps * 0.01
            + ff.marginal_convenience_yield_bps * 0.005
            + crs.total_cyclical_currency_return_bps * 0.005
            + hs.discrete_barrier_call_price * 0.1
            + hxz.q_factor_expected_excess_return_bps * 0.005
            + fkk.stationary_inside_spread_bps * 0.1
            + cr.annualized_forecasted_volatility
            + blv.total_expected_equity_return_bps * 0.005
    }
    pub fn filipovic_trolle_interbank_risk_korkeamaki_moore_convertible_call_kalemanova_schmid_werner_nig_cdo_egloff_leippold_wu_varswap_term_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::filipovic_trolle_interbank_risk_korkeamaki_moore_convertible_call_kalemanova_schmid_werner_nig_cdo_egloff_leippold_wu_varswap_term_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn diebold_rudebusch_aruoba_macro_yield_kau_keenan_muller_epperson_mortgage_augustin_sovereign_cds_slope_foresi_wu_crashophobia_smirk_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
        let dra = ql_curves::evaluate_diebold_rudebusch_aruoba_macro_yield_curve_factor(
            &ql_curves::DieboldRudebuschAruobaMacroYieldSpec {
                latent_level_factor_l: rate.max(0.02),
                latent_slope_factor_s: -0.015 - credit_bump,
                latent_curvature_factor_c: 0.008,
                macro_capacity_utilization_gap: 0.018 + credit_bump * 2.0,
                maturity_years: 5.0,
            },
        );
        let kkme = ql_fixed_income::evaluate_kau_keenan_muller_epperson_two_state_mortgage(
            &ql_fixed_income::KauKeenanMullerEppersonMortgageSpec {
                straight_mortgage_present_value: 103.5 - credit_bump * 80.0,
                current_loan_to_value_ratio: 0.82 + credit_bump * 3.0,
                refinancing_rate_incentive: 0.012 - credit_bump,
                house_price_volatility: 0.14 + credit_bump * 2.0,
                interest_rate_volatility: 0.011 + credit_bump * 0.5,
            },
        );
        let aug = ql_credit::evaluate_augustin_sovereign_cds_global_local_slope(
            &ql_credit::AugustinSovereignCdsTermSlopeSpec {
                global_financial_variance: 0.032 + credit_bump * 1.5,
                domestic_fiscal_distress_intensity: 0.018 + credit_bump * 2.0,
                domestic_reversion_speed_kappa: 0.55,
                global_risk_premium_loading: 0.42,
                sovereign_loss_given_default: 0.55,
            },
        );
        let fw = ql_vol::evaluate_foresi_wu_global_crashophobia_vol_smirk(
            &ql_vol::ForesiWuCrashophobiaSmirkSpec {
                atm_volatility_level: vol,
                standardized_moneyness_d: -1.25,
                global_crash_jump_intensity: 0.65 + credit_bump * 8.0,
                mean_downward_jump_size: -0.085,
                option_maturity_years: 0.50,
            },
        );
        let rs = ql_xva::evaluate_rosen_saunders_copula_wrong_way_cva(
            &ql_xva::RosenSaundersWrongWayCvaSpec {
                baseline_unconditional_epe: 0.042 + credit_bump,
                counterparty_default_probability: (0.065 + credit_bump * 2.0).min(0.85),
                credit_market_factor_correlation: (0.48 + credit_bump * 4.0).min(0.90),
                exposure_factor_volatility: 0.35 + credit_bump * 2.0,
                counterparty_lgd: 0.60,
            },
        );
        let clt = ql_commodities::evaluate_casassus_liu_tang_production_network_commodity_spread(
            &ql_commodities::CasassusLiuTangCommoditySpreadSpec {
                relative_scarcity_log_spread: 0.085 + credit_bump * 2.0,
                production_linkage_intensity: 0.68,
                network_cointegration_speed: 1.35,
                convenience_yield_differential: 0.032 + credit_bump,
                spread_volatility: 0.22,
            },
        );
        let mrw = ql_fx::evaluate_mancini_ranaldo_wrampelmeyer_fx_illiquidity_carry(
            &ql_fx::ManciniRanaldoWrampelmeyerFxLiquiditySpec {
                interest_rate_carry_bps: 310.0 + credit_bump * 500.0,
                systematic_fx_illiquidity_bps: 8.5 + credit_bump * 200.0,
                currency_illiquidity_beta_spread: 1.45,
                effective_bid_ask_cost_bps: 4.2,
                liquidity_risk_price_gamma: 2.2,
            },
        );
        let kn = ql_exotics::evaluate_kruse_noegel_forward_start_heston_cliquet(
            &ql_exotics::KruseNoegelForwardStartCliquetSpec {
                initial_variance_v0: vol * vol,
                long_run_variance_theta: 0.040 + credit_bump * 0.5,
                variance_reversion_kappa: 2.2,
                vol_of_var_sigma: 0.45,
                forward_reset_date_t1: 1.25,
            },
        );
        let bddm = ql_portfolio::evaluate_brodie_daubechies_de_mol_sparse_markowitz_allocation(
            &ql_portfolio::BrodieDaubechiesDeMolSparseMarkowitzSpec {
                unconstrained_markowitz_weight: 1.45,
                unconstrained_short_leg_weight: -0.38,
                l1_sparsity_penalty_tau: 0.16 + credit_bump * 2.0,
                asset_correlation_rho: 0.35 + credit_bump * 3.0,
                portfolio_volatility: 0.15,
            },
        );
        let zkr = ql_portfolio::evaluate_zymler_kuhn_rustem_semidefinite_worst_case_var(
            &ql_portfolio::ZymlerKuhnRustemWorstCaseVarSpec {
                expected_linear_loss: -0.008 + credit_bump * 0.2,
                linear_delta_volatility: 0.024 + credit_bump * 0.5,
                gamma_concavity_loss_trace: 0.0045,
                gamma_frobenius_dispersion: 0.009,
                tail_probability_epsilon: 0.05,
            },
        );
        let bcl = ql_dml::evaluate_boudt_croux_laurent_outlyingness_weighted_cov(
            &ql_dml::BoudtCrouxLaurentOwCovSpec {
                core_diffusive_realized_cov: 0.00018 + credit_bump * 0.002,
                outlier_cojump_cross_product: 0.00009,
                mahalanobis_outlyingness_d: 7.8 + credit_bump * 20.0,
                chi_square_threshold_c: 5.991,
                gaussian_consistency_factor: 1.094,
            },
        );
        let gs = ql_models::evaluate_garlappi_song_capital_utilization_monopoly_sdf(
            &ql_models::GarlappiSongCapitalUtilizationSdfConfig {
                monopoly_markup_ratio: 1.25,
                utilization_elasticity_xi: 0.65,
                ist_shock_volatility: 0.085 + credit_bump * 0.8,
                firm_investment_beta: 1.15,
                household_risk_aversion_gamma: 4.5,
            },
        );
        dra.dra_macro_implied_yield_bps * 0.005
            + kkme.two_state_mortgage_value * 0.02
            + aug.sovereign_cds_10y_1y_slope_bps * 0.005
            + fw.implied_volatility
            + rs.copula_wrong_way_cva_bps * 0.02
            + clt.expected_futures_spread_return_bps * 0.001
            + mrw.net_liquidity_adjusted_carry_bps * 0.005
            + kn.forward_start_cliquet_price * 2.0
            + bddm.regularized_gross_leverage_l1
            + zkr.total_semidefinite_worst_case_var * 2.0
            + bcl.outlyingness_weighted_covariance * 500.0
            + gs.utilization_adjusted_equity_premium_bps * 0.005
    }
    pub fn diebold_rudebusch_aruoba_macro_yield_kau_keenan_muller_epperson_mortgage_augustin_sovereign_cds_slope_foresi_wu_crashophobia_smirk_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::diebold_rudebusch_aruoba_macro_yield_kau_keenan_muller_epperson_mortgage_augustin_sovereign_cds_slope_foresi_wu_crashophobia_smirk_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn schrimpf_sushko_rfr_credit_spread_acharya_carpenter_hostile_call_bond_burtschell_gregory_laurent_random_recovery_cdo_filipovic_gourier_mancini_quadratic_varswap_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
        let ss = ql_curves::evaluate_schrimpf_sushko_rfr_term_credit_sensitive_spread(
            &ql_curves::SchrimpfSushkoRfrCreditBasisSpec {
                overnight_rfr_rate: rate.max(0.01),
                bank_wholesale_funding_spread_bps: 28.0 + credit_bump * 800.0,
                treasury_collateral_scarcity_bps: 9.5 + credit_bump * 300.0,
                expected_policy_rate_slope_bps: 35.0,
                benchmark_tenor_years: 0.25,
            },
        );
        let ac = ql_fixed_income::evaluate_acharya_carpenter_hostile_call_default_bond(
            &ql_fixed_income::AcharyaCarpenterCallableDefaultBondSpec {
                straight_default_free_bond_value: 102.0 - credit_bump * 60.0,
                call_strike_price: 104.0,
                firm_solvency_ratio: (1.45 - credit_bump * 8.0).max(0.75),
                interest_rate_volatility: 0.012 + credit_bump * 0.4,
                firm_asset_volatility: vol,
            },
        );
        let bgl = ql_credit::evaluate_burtschell_gregory_laurent_random_recovery_cdo(
            &ql_credit::BurtschellGregoryLaurentRandomRecoveryCdoSpec {
                portfolio_default_probability: 0.052 + credit_bump * 1.5,
                baseline_loss_given_default: 0.60,
                factor_default_correlation_rho: 0.34 + credit_bump * 2.0,
                recovery_mark_down_sensitivity: 0.42 + credit_bump * 4.0,
                senior_tranche_attachment: 0.12,
            },
        );
        let fgm = ql_vol::evaluate_filipovic_gourier_mancini_quadratic_variance_swap(
            &ql_vol::FilipovicGourierManciniQuadraticVarSwapSpec {
                latent_ou_state_x: 0.35 + credit_bump * 4.0,
                quadratic_intercept_c0: 0.015,
                quadratic_curvature_c2: 0.18,
                risk_neutral_reversion_kappa: 2.4,
                state_diffusion_sigma: 0.65 + credit_bump * 3.0,
            },
        );
        let ks = ql_xva::evaluate_kenyon_stamm_double_collateral_funding_xva(
            &ql_xva::KenyonStammDoubleCollateralXvaSpec {
                uncollateralized_epe: 0.055 + credit_bump,
                csa_collateral_coverage_fraction: 0.65,
                counterparty_credit_spread_bps: 145.0 + credit_bump * 1200.0,
                treasury_funding_spread_bps: 65.0 + credit_bump * 500.0,
                collateral_ctd_spread_bps: 14.0,
            },
        );
        let ckn = ql_commodities::evaluate_chiarella_kang_nikitopoulos_hump_oil_futures_vol(
            &ql_commodities::ChiarellaKangNikitopoulosHumpVolSpec {
                short_spot_volatility_sigma0: 0.32 + credit_bump * 2.0,
                hump_amplitude_sigma1: 0.28 + credit_bump * 1.5,
                long_run_volatility_floor: 0.18,
                reversion_decay_kappa: 1.25,
                futures_maturity_years: 0.65,
            },
        );
        let rs_fx = ql_fx::evaluate_ranaldo_soderlind_safe_haven_currency_hedging(
            &ql_fx::RanaldoSoderlindSafeHavenFxSpec {
                global_equity_drawdown_shock: 0.045 + credit_bump * 2.0,
                fx_volatility_surge_shock: 0.038 + credit_bump * 1.5,
                safe_haven_crisis_beta: 1.35,
                safe_haven_funding_carry_bps: -185.0,
                tail_hedge_valuation_multiplier: 2.6,
            },
        );
        let sepp = ql_exotics::evaluate_sepp_double_exponential_jump_barrier(
            &ql_exotics::SeppDoubleExponentialJumpBarrierSpec {
                log_corridor_width: 0.36,
                diffusive_volatility: vol,
                jump_arrival_intensity: 0.85 + credit_bump * 8.0,
                exponential_jump_decay_eta: 8.5,
                option_maturity_years: 0.50,
            },
        );
        let nm = ql_portfolio::evaluate_novy_marx_gross_profitability_value_hedge(
            &ql_portfolio::NovyMarxGrossProfitabilitySpec {
                gross_profits_to_assets: 0.34,
                book_to_market_ratio: 0.72 + credit_bump * 2.0,
                profitability_value_correlation: -0.36,
                standalone_factor_volatility: 0.11 + credit_bump * 0.5,
                asset_turnover_efficiency: 1.18,
            },
        );
        let rosu = ql_portfolio::evaluate_rosu_dynamic_waiting_cost_limit_order_book(
            &ql_portfolio::RosuDynamicLimitOrderBookSpec {
                limit_trader_arrival_rate: 6.2,
                market_order_arrival_rate: 2.8 + credit_bump * 15.0,
                waiting_cost_rate_bps: 0.42 + credit_bump * 4.0,
                book_liquidity_depth_n: 5.0,
                fundamental_volatility_intensity: 1.25,
            },
        );
        let mr = ql_dml::evaluate_mancini_reno_threshold_jump_drift(
            &ql_dml::ManciniRenoThresholdJumpDriftSpec {
                state_rate_level_x: rate.max(0.05),
                stationary_mean_level: 0.042,
                raw_quadratic_variation: 0.00028 + credit_bump * 0.003,
                extreme_increment_squared: 0.00011,
                jump_truncation_threshold: 0.000075,
            },
        );
        let kpss = ql_models::evaluate_kogan_papanikolaou_seru_stoffman_patent_innovation_sdf(
            &ql_models::KoganPapanikolaouSeruStoffmanPatentSdfConfig {
                own_patent_innovation_intensity: 0.14,
                rival_patent_creative_destruction: 0.19 + credit_bump * 2.0,
                creative_destruction_erosion_theta: 0.58,
                aggregate_innovation_volatility: 0.12 + credit_bump,
                displacement_sdf_risk_price: 2.8,
            },
        );
        ss.wholesale_term_benchmark_rate_bps * 0.005
            + ac.callable_defaultable_bond_price * 0.02
            + bgl.senior_tranche_expected_loss_bps * 0.01
            + fgm.fair_quadratic_variance_swap_rate * 5.0
            + ks.net_double_collateral_xva_bps * 0.05
            + ckn.integrated_black_option_volatility
            + rs_fx.net_safe_haven_excess_return_bps * 0.005
            + sepp.double_barrier_knockout_price * 0.2
            + nm.combined_quality_value_sharpe_ratio
            + rosu.equilibrium_bid_ask_spread_bps * 0.2
            + mr.nonlinear_mean_reversion_drift_bps * 0.01
            + kpss.patent_innovation_equity_premium_bps * 0.002
    }
    pub fn schrimpf_sushko_rfr_credit_spread_acharya_carpenter_hostile_call_bond_burtschell_gregory_laurent_random_recovery_cdo_filipovic_gourier_mancini_quadratic_varswap_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::schrimpf_sushko_rfr_credit_spread_acharya_carpenter_hostile_call_bond_burtschell_gregory_laurent_random_recovery_cdo_filipovic_gourier_mancini_quadratic_varswap_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn joslin_le_singleton_macro_canonical_yield_downing_stanton_wallace_two_factor_mbs_junge_trolle_cds_liquidity_beta_carr_wu_near_term_implied_vol_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
        let jls = ql_curves::evaluate_joslin_le_singleton_macro_canonical_yield(
            &ql_curves::JoslinLeSingletonMacroYieldSpec {
                canonical_level_factor_p1: rate.max(0.015),
                canonical_slope_factor_p2: 0.014 + credit_bump * 0.5,
                macro_real_growth_gro: (0.025 - credit_bump * 1.2).max(0.002),
                macro_core_inflation_inf: 0.028 + credit_bump * 0.8,
                risk_neutral_decay_kappa_q: 0.48,
            },
        );
        let dsw = ql_fixed_income::evaluate_downing_stanton_wallace_two_factor_mbs_oas(
            &ql_fixed_income::DowningStantonWallaceMbsOasSpec {
                single_factor_interest_rate_oas_bps: 95.0 + credit_bump * 900.0,
                borrower_loan_to_value_ratio: 0.84 + credit_bump * 4.0,
                house_price_volatility: 0.13 + credit_bump * 2.0,
                refinancing_rate_spread: 0.011,
                rate_house_price_correlation: -0.22,
            },
        );
        let jt = ql_credit::evaluate_junge_trolle_cds_market_liquidity_beta(
            &ql_credit::JungeTrolleCdsLiquidityBetaSpec {
                pure_default_spread_bps: 125.0 + credit_bump * 1200.0,
                contract_bid_ask_cost_bps: 9.5 + credit_bump * 200.0,
                market_cds_illiquidity_bps: 14.0 + credit_bump * 350.0,
                illiquidity_return_beta: 1.32,
                illiquidity_commonality_beta: 0.48,
            },
        );
        let cw = ql_vol::evaluate_carr_wu_near_term_implied_vol_proportional_dynamics(
            &ql_vol::CarrWuNearTermImpliedVolSpec {
                atm_implied_volatility: vol,
                log_strike_moneyness_k: -0.10,
                proportional_vol_of_vol_omega: 1.15 + credit_bump * 8.0,
                spot_vol_correlation_rho: -0.68,
                proportional_vol_drift_mu: -0.08,
            },
        );
        let blps = ql_xva::evaluate_brigo_liu_pallavicini_sloth_nonlinear_funding_bsde(
            &ql_xva::BrigoLiuPallaviciniSlothFundingBsdeSpec {
                positive_exposure_profile: 0.062 + credit_bump,
                negative_exposure_profile: 0.038,
                treasury_borrowing_spread_bps: 85.0 + credit_bump * 800.0,
                borrowing_lending_asymmetry_bps: 45.0 + credit_bump * 400.0,
                uncollateralized_exposure_fraction: 0.42,
            },
        );
        let cc = ql_commodities::evaluate_carmona_coulon_structural_merit_order_electricity_stack(
            &ql_commodities::CarmonaCoulonStructuralElectricitySpec {
                demand_to_capacity_ratio: 0.78 + credit_bump * 2.5,
                natural_gas_fuel_price: 4.20 + credit_bump * 30.0,
                carbon_allowance_price: 68.0,
                marginal_heat_rate: 7.2,
                merit_order_convexity_steepness: 2.8,
            },
        );
        let msss = ql_fx::evaluate_menkhoff_sarno_schmeling_schrimpf_fx_momentum_limits(
            &ql_fx::MenkhoffSarnoSchmelingSchrimpfFxMomentumSpec {
                formation_period_excess_return: 0.085 + credit_bump * 1.5,
                idiosyncratic_fx_volatility: 0.11 + credit_bump * 1.2,
                effective_transaction_cost_bps: 18.0 + credit_bump * 150.0,
                country_convertibility_risk: 1.35 + credit_bump * 5.0,
                monthly_turnover_fraction: 0.32,
            },
        );
        let berg = ql_exotics::evaluate_bergomi_forward_skew_cliquet_convexity(
            &ql_exotics::BergomiForwardSkewCliquetSpec {
                initial_forward_variance: vol * vol,
                vol_of_forward_variance_omega: 1.35 + credit_bump * 6.0,
                short_factor_reversion_k1: 4.2,
                spot_variance_correlation_rho: -0.72,
                local_cliquet_cap_strike: 0.065,
            },
        );
        let fm = ql_portfolio::evaluate_frahm_memmel_dominating_shrinkage_min_variance(
            &ql_portfolio::FrahmMemmelDominatingMinVarSpec {
                sample_gmv_variance: 0.018 + credit_bump * 0.4,
                naive_reference_variance: 0.026 + credit_bump * 0.6,
                asset_count_n: 30.0,
                sample_length_t: 120.0,
                sample_gmv_active_weight: 0.085,
            },
        );
        let epr = ql_portfolio::evaluate_embrechts_puccetti_ruschendorf_rearrangement_var_bound(
            &ql_portfolio::EmbrechtsPuccettiRuschendorfVarBoundSpec {
                marginal_standalone_var: 0.032 + credit_bump * 0.5,
                marginal_expected_shortfall: 0.048 + credit_bump * 0.8,
                portfolio_dimension_d: 12.0,
                tail_pareto_shape_xi: 0.35 + credit_bump * 2.0,
                tail_probability_complement: 0.01,
            },
        );
        let hko = ql_dml::evaluate_hautsch_kyj_oomen_regularized_realized_cov(
            &ql_dml::HautschKyjOomenRegularizedCovSpec {
                raw_smallest_eigenvalue: 0.000035,
                factor_target_eigenvalue: 0.00014 + credit_bump * 0.002,
                dimension_to_refresh_sample_ratio: 0.45 + credit_bump * 3.0,
                asynchronous_epps_attenuation: 0.24,
                dominant_market_eigenvalue: 0.0032 + credit_bump * 0.04,
            },
        );
        let ks = ql_models::evaluate_kung_schmid_endogenous_rd_long_run_risk_sdf(
            &ql_models::KungSchmidEndogenousRdLrrSdfConfig {
                rd_investment_to_output_ratio: 0.036,
                rd_innovation_elasticity_eta: 0.82,
                patent_obsolescence_rate: 0.14 + credit_bump * 1.5,
                epstein_zin_risk_aversion: 8.5 + credit_bump * 20.0,
                early_resolution_preference_wedge: 7.8,
            },
        );
        jls.total_macro_canonical_yield_bps * 0.005
            + dsw.true_two_factor_mbs_oas_bps * 0.02
            + jt.total_liquidity_adjusted_cds_spread_bps * 0.01
            + cw.near_term_implied_volatility * 5.0
            + blps.total_nonlinear_bsde_xva_bps * 0.05
            + cc.structural_electricity_price * 0.02
            + msss.net_fx_momentum_return_bps * 0.003
            + berg.fair_cliquet_coupon_price * 0.2
            + fm.dominating_shrunk_weight * 5.0
            + epr.worst_case_rearrangement_var_upper * 2.0
            + hko.regularized_portfolio_volatility * 20.0
            + ks.endogenous_rd_equity_risk_premium_bps * 0.002
    }
    pub fn joslin_le_singleton_macro_canonical_yield_downing_stanton_wallace_two_factor_mbs_junge_trolle_cds_liquidity_beta_carr_wu_near_term_implied_vol_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::joslin_le_singleton_macro_canonical_yield_downing_stanton_wallace_two_factor_mbs_junge_trolle_cds_liquidity_beta_carr_wu_near_term_implied_vol_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn corradin_maddaloni_special_repo_scarcity_brennan_kraus_volatility_signaling_convertible_cousin_jeanblanc_laurent_markovian_contagion_cdo_kallsen_muhle_karbe_voss_affine_variance_option_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
        let cm = ql_curves::evaluate_corradin_maddaloni_special_repo_scarcity_basis(
            &ql_curves::CorradinMaddaloniSpecialRepoSpec {
                general_collateral_repo_rate_bps: rate.max(0.01) * 10_000.0,
                central_bank_qe_holding_share: 0.34 + credit_bump * 3.0,
                dealer_short_covering_intensity: 0.28 + credit_bump * 4.0,
                fail_to_deliver_penalty_bps: 250.0,
                securities_lending_fee_cap_bps: 85.0,
            },
        );
        let bk = ql_fixed_income::evaluate_brennan_kraus_volatility_signaling_convertible(
            &ql_fixed_income::BrennanKrausSignalingConvertibleSpec {
                true_firm_asset_volatility: vol,
                market_prior_volatility: 0.24,
                straight_debt_face_value: 82.0,
                conversion_dilution_fraction: 0.26 + credit_bump * 2.0,
                risk_free_discount_factor: (-rate * 3.0).exp(),
            },
        );
        let cjl = ql_credit::evaluate_cousin_jeanblanc_laurent_markovian_contagion_cdo(
            &ql_credit::CousinJeanblancLaurentMarkovianCdoSpec {
                baseline_default_intensity: 0.018 + credit_bump * 0.8,
                contagion_amplification_beta: 0.36 + credit_bump * 3.0,
                realized_default_fraction: 0.045 + credit_bump * 1.2,
                tranche_attachment_point: 0.07,
                index_cds_spread_sensitivity: 0.28,
            },
        );
        let kmkv = ql_vol::evaluate_kallsen_muhle_karbe_voss_affine_variance_option(
            &ql_vol::KallsenMuhleKarbeVossVarianceOptionSpec {
                initial_instantaneous_variance: vol * vol,
                long_run_mean_variance: 0.048 + credit_bump * 0.5,
                vol_of_variance_eta: 0.44 + credit_bump * 2.0,
                jump_quartic_cumulant_k4: 0.0035 + credit_bump * 0.05,
                variance_option_strike: 0.044,
            },
        );
        let mp = ql_xva::evaluate_morini_prampolini_risky_funding_dva_liquidity(
            &ql_xva::MoriniPrampoliniRiskyFundingSpec {
                positive_asset_exposure: 0.058 + credit_bump,
                negative_liability_exposure: 0.046,
                bank_default_intensity_bps: 95.0 + credit_bump * 900.0,
                bank_funding_liquidity_basis_bps: 38.0 + credit_bump * 450.0,
                bank_recovery_rate: 0.40,
            },
        );
        let bc = ql_commodities::evaluate_bessembinder_chan_macro_hedging_futures_premium(
            &ql_commodities::BessembinderChanFuturesPremiumSpec {
                treasury_bill_yield: rate.max(0.01),
                junk_bond_default_spread: 0.018 + credit_bump * 0.8,
                aggregate_dividend_yield: 0.026 + credit_bump * 0.3,
                commercial_net_short_hedging: 0.24 + credit_bump * 2.0,
                macro_default_spread_beta: 1.35,
            },
        );
        let im = ql_fx::evaluate_itskhoki_mukhin_financial_shock_fx_disconnect(
            &ql_fx::ItskhokiMukhinFxDisconnectSpec {
                noise_trader_currency_demand_shock: 0.045 + credit_bump * 1.5,
                intermediary_risk_bearing_friction: 0.28 + credit_bump * 2.0,
                trade_openness_gamma: 0.12,
                financial_shock_persistence_rho: 0.88,
                interest_rate_differential: 0.015,
            },
        );
        let gm = ql_exotics::evaluate_gobet_menozzi_stopped_diffusion_boundary_shift(
            &ql_exotics::GobetMenozziBoundaryShiftSpec {
                continuous_barrier_option_price: 7.45 + credit_bump * 25.0,
                boundary_normal_volatility: vol,
                monitoring_time_step_dt: 0.004,
                boundary_normal_gradient: 1.65,
                boundary_local_drift_curvature: 0.08,
            },
        );
        let dhs = ql_portfolio::evaluate_daniel_hirshleifer_sun_behavioral_pead_fin_factors(
            &ql_portfolio::DanielHirshleiferSunBehavioralSpec {
                market_beta: 1.02,
                pead_inattention_beta: 0.45 + credit_bump * 3.0,
                fin_overconfidence_beta: 0.58 + credit_bump * 4.0,
                earnings_surprise_premia: 0.062,
                financing_mispricing_premia: 0.078,
            },
        );
        let gpr = ql_portfolio::evaluate_goettler_parlour_rajan_dynamic_limit_order_market(
            &ql_portfolio::GoettlerParlourRajanDynamicLobSpec {
                trader_private_valuation_gain_bps: 16.0,
                fundamental_innovation_volatility_bps: 8.5 + credit_bump * 120.0,
                quoted_spread_width_bps: 11.0 + credit_bump * 80.0,
                best_quote_queue_depth: 4.2,
                arrival_discount_factor: 0.92,
            },
        );
        let flm = ql_dml::evaluate_fan_liao_mincheva_poet_threshold_factor_cov(
            &ql_dml::FanLiaoMinchevaPoetCovSpec {
                spiked_factor_eigenvalue: 0.42 + credit_bump * 2.5,
                idiosyncratic_diagonal_variance: 0.028 + credit_bump * 0.4,
                off_diagonal_residual_cov: 0.0085,
                poet_convergence_rate_omega: 0.095,
                adaptive_threshold_constant: 0.55,
            },
        );
        let lvn = ql_models::evaluate_lustig_van_nieuwerburgh_housing_collateral_sdf(
            &ql_models::LustigVanNieuwerburghHousingSdfConfig {
                housing_collateral_ratio_my: (0.34 - credit_bump * 4.0).max(0.12),
                aggregate_consumption_volatility: 0.018 + credit_bump * 0.3,
                idiosyncratic_income_dispersion: 0.14 + credit_bump * 1.2,
                household_risk_aversion: 7.5,
                housing_expenditure_share: 0.22,
            },
        );
        cm.implied_special_repo_rate_bps * 0.005
            + bk.separating_convertible_bond_price * 0.02
            + cjl.fair_contagion_tranche_spread_bps * 0.01
            + kmkv.variance_call_option_price * 0.5
            + mp.net_risky_funding_adjustment_bps * 0.05
            + bc.forecasted_futures_excess_return_bps * 0.003
            + im.equilibrium_real_exchange_rate_shift * 2.0
            + gm.discrete_stopped_diffusion_price * 0.2
            + dhs.total_dhs_expected_excess_return_bps * 0.002
            + gpr.limit_vs_market_order_surplus_bps * 0.1
            + flm.relative_covariance_loss_bound * 5.0
            + lvn.conditional_equity_risk_premium_bps * 0.002
    }
    pub fn corradin_maddaloni_special_repo_scarcity_brennan_kraus_volatility_signaling_convertible_cousin_jeanblanc_laurent_markovian_contagion_cdo_kallsen_muhle_karbe_voss_affine_variance_option_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::corradin_maddaloni_special_repo_scarcity_brennan_kraus_volatility_signaling_convertible_cousin_jeanblanc_laurent_markovian_contagion_cdo_kallsen_muhle_karbe_voss_affine_variance_option_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
}
