impl DeskWorkstation {
    pub fn campbell_sunderam_viceira_nominal_bond_hedge_leland_agency_cost_risk_management_debt_buhler_trapp_bond_cds_liquidity_basis_sepp_svjj_realized_variance_option_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
        let csv = ql_curves::evaluate_campbell_sunderam_viceira_nominal_bond_hedge(
            &ql_curves::CampbellSunderamViceiraBondRiskSpec {
                inflation_real_covariance_psi: -0.38 + credit_bump * 8.0,
                permanent_inflation_vol_bps: 65.0 + credit_bump * 500.0,
                real_sdf_volatility: 0.42,
                bond_maturity_years: 10.0,
                real_rate_persistence: 0.88,
            },
        );
        let lel = ql_fixed_income::evaluate_leland_agency_cost_risk_management_debt(
            &ql_fixed_income::LelandAgencyRiskManagementSpec {
                low_risk_asset_volatility: 0.20 + credit_bump * 1.5,
                high_risk_asset_volatility: 0.32 + credit_bump * 2.5,
                corporate_tax_rate: 0.28,
                bankruptcy_cost_fraction: 0.25,
                risk_management_efficiency: 0.65,
            },
        );
        let bt = ql_credit::evaluate_buhler_trapp_bond_cds_liquidity_basis(
            &ql_credit::BuhlerTrappBondCdsLiquidityBasisSpec {
                fundamental_default_intensity_bps: 145.0 + credit_bump * 1200.0,
                bond_illiquidity_spread_bps: 58.0 + credit_bump * 800.0,
                cds_illiquidity_premium_bps: 19.0 + credit_bump * 200.0,
                ctd_recovery_dispersion: 0.14,
                counterparty_default_correlation: 0.28,
            },
        );
        let sepp = ql_vol::evaluate_sepp_svjj_realized_variance_option(
            &ql_vol::SeppSvjjRealizedVarianceOptionSpec {
                diffusive_expected_variance: vol * vol,
                simultaneous_jump_intensity: 1.25 + credit_bump * 15.0,
                mean_squared_return_jump: 0.0085,
                mean_variance_jump_size: 0.016,
                variance_option_strike: 0.052,
            },
        );
        let gg = ql_xva::evaluate_gregory_german_close_out_convention_xva(
            &ql_xva::GregoryGermanCloseOutXvaSpec {
                expected_positive_exposure: 14.5 + credit_bump * 100.0,
                expected_negative_exposure: 11.2,
                counterparty_default_prob: 0.065 + credit_bump * 1.5,
                institution_default_prob: 0.048 + credit_bump,
                replacement_closeout_weight: 0.72,
            },
        );
        let cf = ql_commodities::evaluate_cartea_figueroa_mean_reverting_jump_electricity(
            &ql_commodities::CarteaFigueroaElectricityJumpSpec {
                deseasonalized_spot_price: 54.0 + credit_bump * 200.0,
                seasonal_forward_anchor: 58.0,
                mean_reversion_speed: 14.5,
                diffusive_volatility: 0.65 + credit_bump * 2.0,
                jump_compensator_intensity: 0.42 + credit_bump * 3.0,
            },
        );
        let gr = ql_fx::evaluate_gourinchas_rey_external_valuation_fx(
            &ql_fx::GourinchasReyExternalAdjustmentSpec {
                cyclical_external_imbalance_nxa: -0.045 - credit_bump,
                gross_external_asset_weight: 2.85,
                fx_valuation_pass_through: 0.62,
                trade_channel_adjustment_speed: 0.24,
                exorbitant_privilege_return_wedge: 0.028 + rate * 0.1,
            },
        );
        let sh = ql_exotics::evaluate_shepp_maximum_location_joint_density_claim(
            &ql_exotics::SheppMaximumLocationBarrierSpec {
                maximum_level_m: 0.22,
                attainment_time_years: 0.42,
                log_price_drift: rate - 0.5 * vol * vol,
                volatility_sigma: vol,
                horizon_years: 1.0,
            },
        );
        let asz = ql_portfolio::evaluate_acerbi_szekely_expected_shortfall_backtest(
            &ql_portfolio::AcerbiSzekelyEsBacktestSpec {
                predicted_es_loss_pct: 3.45,
                realized_exceedance_mean_loss_pct: 3.92 + credit_bump * 25.0,
                realized_exceedance_rate: 0.029 + credit_bump * 0.5,
                nominal_tail_alpha: 0.025,
                sample_days: 250.0,
            },
        );
        let bhs = ql_portfolio::evaluate_biais_hillion_spatt_diagonal_order_flow(
            &ql_portfolio::BiaisHillionSpattOrderFlowSpec {
                relative_bid_ask_spread: 2.2 + credit_bump * 20.0,
                relative_inside_depth: 0.75,
                diagonal_self_excitation: 0.44,
                prior_aggressive_trade_intensity: 0.80,
                baseline_arrival_rate: 3.5,
            },
        );
        let ver = ql_dml::evaluate_veraart_jump_quadratic_variation_inference(
            &ql_dml::VeraartJumpQuadraticVariationSpec {
                realized_variance_rv: 0.00042 + credit_bump * 0.005,
                realized_bipower_variation_bv: 0.00028,
                integrated_quarticity_iq: 0.00000018,
                jump_spot_variance_product_vj: 0.00000012,
                intraday_observations: 390.0,
            },
        );
        let rz = ql_models::evaluate_routledge_zin_generalized_disappointment_sdf(
            &ql_models::RoutledgeZinGeneralizedDisappointmentSdfConfig {
                baseline_curvature_risk_aversion: 2.5,
                disappointment_penalty_theta: 1.85 + credit_bump * 15.0,
                disappointment_threshold_delta: 0.965,
                consumption_growth_volatility: 0.022 + credit_bump * 0.2,
                recession_transition_probability: 0.18 + credit_bump * 2.0,
            },
        );
        csv.total_nominal_term_premium_bps * 0.02
            + lel.equilibrium_agency_spread_bps * 0.02
            + bt.cds_minus_bond_basis_bps * 0.02
            + sepp.variance_call_value_pts * 0.5
            + gg.replacement_closeout_bcva * 0.5
            + cf.electricity_forward_price * 0.02
            + gr.expected_currency_depreciation_pct * 0.4
            + sh.shepp_russian_location_claim_value * 0.05
            + asz.studentized_z2_t_score * 0.3
            + bhs.liquidity_replenishment_hazard * 0.1
            + ver.veraart_jump_t_statistic * 0.05
            + rz.gda_equity_risk_premium_bps * 0.005
    }
    pub fn campbell_sunderam_viceira_nominal_bond_hedge_leland_agency_cost_risk_management_debt_buhler_trapp_bond_cds_liquidity_basis_sepp_svjj_realized_variance_option_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::campbell_sunderam_viceira_nominal_bond_hedge_leland_agency_cost_risk_management_debt_buhler_trapp_bond_cds_liquidity_basis_sepp_svjj_realized_variance_option_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn gyntelberg_wooldridge_trimmed_interbank_fixing_lewis_convertible_forcing_call_dilution_okane_livesey_base_correlation_tranche_benaim_friz_regular_variation_smile_wing_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
        let gw = ql_curves::evaluate_gyntelberg_wooldridge_trimmed_interbank_fixing(
            &ql_curves::GyntelbergWooldridgeFixingBiasSpec {
                true_unsecured_funding_spread_bps: 112.0 + credit_bump * 1400.0,
                contributor_quote_dispersion_bps: 28.0 + credit_bump * 350.0,
                stigma_underreporting_intensity: 0.36 + credit_bump * 5.0,
                tail_trimming_fraction: 0.25,
                fx_swap_implied_spread_bps: 134.0 + credit_bump * 1600.0,
            },
        );
        let lew = ql_fixed_income::evaluate_lewis_convertible_forcing_call_dilution(
            &ql_fixed_income::LewisConvertibleForcingCallSpec {
                firm_value_per_par: 118.0 - credit_bump * 150.0,
                contractual_call_price: 104.0,
                conversion_dilution_share: 0.22,
                call_notice_volatility_buffer: 0.085 + credit_bump * 0.8,
                tax_shield_advantage_rate: 0.18,
            },
        );
        let okl = ql_credit::evaluate_okane_livesey_base_correlation_tranche(
            &ql_credit::OKaneLiveseyBaseCorrelationSpec {
                portfolio_expected_loss: 0.042 + credit_bump * 0.8,
                attachment_point_ka: 0.03,
                detachment_point_kd: 0.07,
                base_correlation_attachment: 0.21,
                base_correlation_detachment: 0.34,
            },
        );
        let bf = ql_vol::evaluate_benaim_friz_regular_variation_smile_wing(
            &ql_vol::BenaimFrizRegularVariationSmileSpec {
                extreme_log_moneyness_k: 0.52,
                tail_regular_variation_index_p: 3.6 - credit_bump * 10.0,
                regular_variation_prefactor_alpha: -0.50,
                maturity_years: 0.75,
                baseline_atm_total_variance: vol * vol * 0.75,
            },
        );
        let ft = ql_xva::evaluate_fujii_takahashi_multi_currency_collateral_choice(
            &ql_xva::FujiiTakahashiCollateralChoiceSpec {
                expected_collateral_balance: 42.0 + credit_bump * 200.0,
                foreign_csa_basis_spread_bps: 24.0 + credit_bump * 300.0,
                csa_basis_volatility_bps: 32.0 + credit_bump * 250.0,
                mtm_basis_correlation: 0.38,
                horizon_years: 5.0,
            },
        );
        let cn = ql_commodities::evaluate_cortazar_naranjo_multifactor_oil_futures(
            &ql_commodities::CortazarNaranjoGaussianOilSpec {
                long_term_log_price_xi1: 4.22 + credit_bump * 2.0,
                short_term_scarcity_factor_xi2: 0.085,
                medium_term_curvature_factor_xi3: -0.035,
                short_factor_reversion_kappa2: 1.85,
                long_factor_volatility_sigma1: 0.21 + credit_bump * 1.5,
            },
        );
        let ssw = ql_fx::evaluate_sarno_schneider_wagner_affine_fx_risk_premium(
            &ql_fx::SarnoSchneiderWagnerFxPremiumSpec {
                domestic_kernel_variance_state: 0.045,
                foreign_kernel_variance_state: 0.068 + credit_bump * 0.8,
                global_risk_loading_asymmetry: 0.26,
                interest_rate_differential: 0.024 + rate * 0.1,
                global_macro_uncertainty: 1.15 + credit_bump * 8.0,
            },
        );
        let bkt = ql_exotics::evaluate_boyle_kolkiewicz_tan_segregated_fund_reset(
            &ql_exotics::BoyleKolkiewiczTanResetOptionSpec {
                fund_account_value: 118.0,
                current_guarantee_floor: 100.0,
                fund_volatility: vol,
                remaining_maturity_years: 6.0,
                annual_management_fee: 0.022,
            },
        );
        let ks = ql_portfolio::evaluate_kandel_stambaugh_bayesian_predictive_allocation(
            &ql_portfolio::KandelStambaughPredictiveAllocationSpec {
                predictive_regression_r_squared: 0.024,
                standardized_predictor_deviation: 1.35 + credit_bump * 10.0,
                unconditional_equity_premium: 0.064,
                no_predictability_prior_weight: 0.35,
                relative_risk_aversion: 4.0,
            },
        );
        let sep = ql_portfolio::evaluate_seppi_strategic_specialist_limit_order_book(
            &ql_portfolio::SeppiStrategicSpecialistLobSpec {
                minimum_tick_size: 0.05,
                market_order_size_lots: 8.5 + credit_bump * 50.0,
                public_book_cost_slope: 0.018,
                specialist_inventory_cost: 0.012 + credit_bump * 0.2,
                limit_order_submission_cost: 0.008,
            },
        );
        let blt = ql_dml::evaluate_bollerslev_law_tauchen_diversification_cojump(
            &ql_dml::BollerslevLawTauchenCojumpSpec {
                index_realized_variance: 0.00024 + credit_bump * 0.004,
                index_bipower_variation: 0.00017,
                average_constituent_rv: 0.00068,
                average_constituent_bv: 0.00059,
                constituent_count: 40.0,
            },
        );
        let pst = ql_models::evaluate_piazzesi_schneider_tuzel_housing_composition_sdf(
            &ql_models::PiazzesiSchneiderTuzelHousingSdfConfig {
                non_housing_expenditure_share: 0.78 - credit_bump * 2.0,
                intratemporal_substitution_elasticity: 1.25,
                risk_aversion_gamma: 12.0,
                consumption_growth_volatility: 0.016 + credit_bump * 0.2,
                expenditure_share_volatility: 0.024 + credit_bump * 0.3,
            },
        );
        gw.published_trimmed_fixing_bps * 0.02
            + lew.equilibrium_convertible_value * 0.02
            + okl.mezzanine_tranche_spread_bps * 0.005
            + bf.benaim_friz_wing_implied_vol * 2.0
            + ft.ctd_collateral_option_pv * 0.8
            + cn.oil_futures_price * 0.02
            + ssw.expected_currency_excess_return_pct * 0.3
            + bkt.endogenous_reset_option_value * 0.1
            + ks.optimal_bayesian_equity_weight * 0.8
            + sep.specialist_undercut_threshold_lots * 0.1
            + blt.blt_cojump_z_statistic * 0.2
            + pst.equilibrium_equity_risk_premium_bps * 0.005
    }
    pub fn gyntelberg_wooldridge_trimmed_interbank_fixing_lewis_convertible_forcing_call_dilution_okane_livesey_base_correlation_tranche_benaim_friz_regular_variation_smile_wing_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::gyntelberg_wooldridge_trimmed_interbank_fixing_lewis_convertible_forcing_call_dilution_okane_livesey_base_correlation_tranche_benaim_friz_regular_variation_smile_wing_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn kozicki_tinsley_shifting_endpoint_term_structure_badoer_james_long_term_corporate_gap_filling_packer_zhu_cds_restructuring_clause_premium_kaeck_alexander_non_affine_variance_swap_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
        let kt = ql_curves::evaluate_kozicki_tinsley_shifting_endpoint_term_structure(
            &ql_curves::KozickiTinsleyShiftingEndpointSpec {
                perceived_inflation_endpoint: 0.026 + credit_bump * 0.4,
                cyclical_short_rate_gap: rate - 0.038,
                cyclical_mean_reversion_speed: 0.34,
                endpoint_learning_gain: 0.18 + credit_bump * 2.0,
                recent_inflation_surprise: 0.011 + credit_bump * 0.5,
            },
        );
        let bj = ql_fixed_income::evaluate_badoer_james_long_term_corporate_gap_filling(
            &ql_fixed_income::BadoerJamesGapFillingBondSpec {
                long_term_treasury_supply_share: 0.16,
                institutional_duration_demand: 0.68 + credit_bump * 4.0,
                baseline_30y_credit_spread_bps: 145.0 + credit_bump * 1800.0,
                issuer_asset_duration_years: 24.0,
                make_whole_call_spread_bps: 25.0 + credit_bump * 200.0,
            },
        );
        let pz = ql_credit::evaluate_packer_zhu_cds_restructuring_clause_premium(
            &ql_credit::PackerZhuCdsRestructuringSpec {
                xr_baseline_cds_spread_bps: 125.0 + credit_bump * 1500.0,
                restructuring_to_default_hazard_ratio: 0.42 + credit_bump * 3.0,
                deliverable_bond_price_dispersion: 11.5 + credit_bump * 80.0,
                deliverable_maturity_cap_years: 5.0,
                hard_default_recovery_rate: 0.40,
            },
        );
        let ka = ql_vol::evaluate_kaeck_alexander_non_affine_variance_swap(
            &ql_vol::KaeckAlexanderNonAffineVarSwapSpec {
                initial_variance: vol * vol,
                long_run_variance: 0.048 + credit_bump * 0.5,
                mean_reversion_speed: 2.10,
                vol_of_var_scale: 0.65 + credit_bump * 4.0,
                variance_cev_elasticity: 0.88,
            },
        );
        let el = ql_xva::evaluate_elouerkhaoui_credit_trigger_csa_xva(
            &ql_xva::ElouerkhaouiCreditTriggerCsaSpec {
                uncollateralized_epe_bps: 340.0 + credit_bump * 2500.0,
                pre_downgrade_threshold_ratio: 0.65,
                downgrade_trigger_hazard: 0.14 + credit_bump * 3.0,
                counterparty_default_hazard: 0.028 + credit_bump * 1.2,
                unsecured_funding_spread: 0.0135 + credit_bump * 0.4,
            },
        );
        let pp = ql_commodities::evaluate_paschke_prokopczuk_carma_commodity_spread(
            &ql_commodities::PaschkeProkopczukCarmaSpreadSpec {
                front_futures_price: 76.0 + credit_bump * 300.0,
                fast_autoregressive_root: 1.85,
                slow_autoregressive_root: 0.42,
                moving_average_hump_param: 2.35,
                carma_innovation_volatility: 0.31 + credit_bump * 2.0,
            },
        );
        let msv = ql_fx::evaluate_mueller_stathopoulos_vedolin_fx_correlation_risk(
            &ql_fx::MuellerStathopoulosVedolinFxCorrSpec {
                pair1_implied_vol: 0.098 + credit_bump * 0.8,
                pair2_implied_vol: 0.112 + credit_bump * 0.9,
                cross_pair_implied_vol: 0.104 + credit_bump * 0.5,
                physical_realized_correlation: 0.36,
                global_sdf_crash_price: 0.45 + credit_bump * 4.0,
            },
        );
        let bci = ql_exotics::evaluate_baldi_caramellino_iovino_sharp_bridge_barrier(
            &ql_exotics::BaldiCaramellinoIovinoBarrierSpec {
                initial_log_barrier_distance: 0.14,
                terminal_log_barrier_distance: 0.11,
                barrier_curvature_sag: 0.035,
                diffusion_volatility: vol,
                bridge_horizon_years: 0.25,
            },
        );
        let bb = ql_portfolio::evaluate_bellini_bignozzi_elicitable_expectile_risk(
            &ql_portfolio::BelliniBignozziExpectileRiskSpec {
                portfolio_loss_mean_pct: 0.45 + credit_bump * 10.0,
                portfolio_loss_vol_pct: 2.15 + credit_bump * 30.0,
                loss_tail_skewness: 0.62,
                expectile_confidence_level: 0.96,
                candidate_risk_forecast_pct: 4.10,
            },
        );
        let brw = ql_portfolio::evaluate_buti_rindi_werner_dark_pool_lob_competition(
            &ql_portfolio::ButiRindiWernerDarkPoolSpec {
                lit_book_inside_depth: 1.65 - credit_bump * 10.0,
                baseline_lit_half_spread_bps: 4.2 + credit_bump * 40.0,
                fundamental_volatility_bps: 12.5 + credit_bump * 150.0,
                institutional_patient_share: 0.44,
                dark_pool_accessibility: 0.58,
            },
        );
        let bhmr = ql_dml::evaluate_bibinger_hautsch_malec_reiss_spectral_lmm_covariance(
            &ql_dml::BibingerHautschMalecReissLmmSpec {
                low_frequency_spectral_cov: 92.0 + credit_bump * 800.0,
                high_frequency_spectral_cov: 118.0 + credit_bump * 1100.0,
                microstructure_noise_ratio: 0.24 + credit_bump * 2.0,
                asynchronous_refresh_gap: 0.19,
                spectral_block_count: 64.0,
            },
        );
        let lm = ql_models::evaluate_lochstoer_muir_slow_moving_volatility_expectations_sdf(
            &ql_models::LochstoerMuirVolatilityExpectationsSdfConfig {
                objective_conditional_variance: 0.036 + credit_bump * 0.6,
                lagged_subjective_variance: 0.025,
                sticky_updating_gain: 0.42,
                extrapolative_persistence_wedge: 0.14,
                effective_risk_aversion: 3.8 + credit_bump * 15.0,
            },
        );
        kt.distant_10y_forward_rate_bps * 0.01
            + bj.net_30y_corporate_issuance_spread_bps * 0.02
            + pz.restructuring_inclusive_cds_spread_bps * 0.02
            + ka.fair_volswap_vol_pct * 0.2
            + el.net_credit_trigger_xva_bps * 0.02
            + pp.atm_calendar_spread_call_value * 0.2
            + msv.fx_dispersion_strategy_return_pct * 0.2
            + bci.sharp_curved_exit_probability * 1.5
            + bb.coherent_expectile_risk_pct * 0.2
            + brw.equilibrium_lit_half_spread_bps * 0.3
            + bhmr.spectral_lmm_covariance * 0.02
            + lm.medium_horizon_expected_return_pct * 0.2
    }
    pub fn kozicki_tinsley_shifting_endpoint_term_structure_badoer_james_long_term_corporate_gap_filling_packer_zhu_cds_restructuring_clause_premium_kaeck_alexander_non_affine_variance_swap_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::kozicki_tinsley_shifting_endpoint_term_structure_badoer_james_long_term_corporate_gap_filling_packer_zhu_cds_restructuring_clause_premium_kaeck_alexander_non_affine_variance_swap_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn gefang_koop_potter_libor_ois_decomposition_fuster_lo_willen_intermediary_mortgage_spread_schonbucher_schubert_copula_intensity_jump_forde_jacquier_lee_small_time_heston_smile_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
        let gkp = ql_curves::evaluate_gefang_koop_potter_libor_ois_decomposition(
            &ql_curves::GefangKoopPotterLiborOisSpec {
                bank_cds_spread_bps: 135.0 + credit_bump * 1600.0,
                repo_gc_liquidity_spread_bps: 48.0 + credit_bump * 600.0,
                liquidity_hoarding_factor: 1.25 + credit_bump * 8.0,
                tenor_years: 0.50,
                credit_liquidity_interaction: 0.34,
            },
        );
        let flw = ql_fixed_income::evaluate_fuster_lo_willen_intermediary_mortgage_spread(
            &ql_fixed_income::FusterLoWillenMortgageSpreadSpec {
                secondary_mbs_yield_bps: 485.0 + rate * 1000.0,
                application_pipeline_utilization: 1.35 + credit_bump * 10.0,
                contractual_servicing_fee_bps: 25.0,
                expected_msr_duration_years: 5.4,
                originator_capacity_elasticity: 0.44 + credit_bump * 3.0,
            },
        );
        let ss = ql_credit::evaluate_schonbucher_schubert_copula_intensity_jump(
            &ql_credit::SchonbucherSchubertCopulaJumpSpec {
                obligor_baseline_hazard: 0.022 + credit_bump * 0.8,
                defaulted_entity_survival_u: 0.88,
                surviving_obligor_survival_u: 0.91,
                clayton_tail_dependence_theta: 0.65 + credit_bump * 4.0,
                loss_given_default: 0.60,
            },
        );
        let fjl = ql_vol::evaluate_forde_jacquier_lee_small_time_heston_smile(
            &ql_vol::FordeJacquierLeeSmallTimeSmileSpec {
                spot_variance_v0: vol * vol,
                long_run_variance_theta: 0.048,
                mean_reversion_kappa: 2.20,
                vol_of_var_sigma: 0.55 + credit_bump * 3.0,
                spot_vol_correlation_rho: -0.68,
            },
        );
        let br = ql_xva::evaluate_bielecki_rutkowski_hedger_funding_collateral_bsde(
            &ql_xva::BieleckiRutkowskiHedgerFundingSpec {
                clean_derivative_mtm: 100.0 + credit_bump * 500.0,
                collateralization_fraction: 0.72,
                treasury_borrowing_lending_spread_bps: 85.0 + credit_bump * 1200.0,
                collateral_remuneration_basis_bps: -18.0,
                hedge_repo_basis_bps: 14.0 + credit_bump * 200.0,
            },
        );
        let sx = ql_commodities::evaluate_sockin_xiong_informational_friction_commodity_futures(
            &ql_commodities::SockinXiongCommodityInfoSpec {
                global_demand_signal: 0.085 + credit_bump * 0.5,
                speculator_flow_shock: 0.042 + credit_bump * 0.4,
                private_signal_precision: 14.0,
                futures_signal_precision: 9.5,
                producer_demand_complementarity: 0.54,
            },
        );
        let chs = ql_fx::evaluate_coffey_hrung_sarkar_capital_constraint_cip(
            &ql_fx::CoffeyHrungSarkarCipBasisSpec {
                dealer_shadow_capital_cost_bps: 68.0 + credit_bump * 900.0,
                counterparty_cds_differential_bps: 42.0 + credit_bump * 500.0,
                foreign_dollar_funding_gap: 2.4 + credit_bump * 15.0,
                central_bank_swap_allotment: 1.1,
                arbitrageur_balance_sheet_elasticity: 0.48,
            },
        );
        let hardy = ql_exotics::evaluate_hardy_regime_switching_gmmb_ratchet(
            &ql_exotics::HardyRegimeSwitchingGmmbSpec {
                bull_regime_volatility: 0.14,
                crisis_regime_volatility: 0.38 + credit_bump * 2.0,
                bull_to_crisis_transition_prob: 0.08 + credit_bump * 0.5,
                crisis_to_bull_transition_prob: 0.34,
                maturity_years: 10.0,
            },
        );
        let prs = ql_portfolio::evaluate_pukthuanthong_roll_subrahmanyam_cca_factor_protocol(
            &ql_portfolio::PukthuanthongRollSubrahmanyamCcaSpec {
                squared_canonical_correlation: 0.38,
                canonical_variate_fmb_t_stat: 3.15 + credit_bump * 10.0,
                principal_component_count: 10.0,
                sample_observations: 240.0,
                weak_factor_noise_ratio: 0.22 + credit_bump * 1.5,
            },
        );
        let ohara = ql_portfolio::evaluate_ohara_high_frequency_quote_to_trade_toxicity(
            &ql_portfolio::OHaraHighFrequencyToxicitySpec {
                quote_to_trade_ratio: 24.0 + credit_bump * 200.0,
                sub_millisecond_cancel_fraction: 0.78,
                volume_clock_imbalance: 0.34 + credit_bump * 2.0,
                cross_venue_latency_dispersion_us: 45.0,
                displayed_top_depth_lots: 12.0,
            },
        );
        let bll = ql_dml::evaluate_boswijk_laeven_lalu_self_exciting_jump_test(
            &ql_dml::BoswijkLaevenLaluSelfExcitingJumpSpec {
                baseline_jump_intensity: 6.5 + credit_bump * 40.0,
                self_excitation_alpha: 4.8 + credit_bump * 25.0,
                intensity_decay_beta: 11.2,
                realized_jump_autocovariation: 18.4 + credit_bump * 100.0,
                diffusive_continuation_variance: 5.2,
            },
        );
        let cg = ql_models::evaluate_constantinides_ghosh_household_skewness_lrr_sdf(
            &ql_models::ConstantinidesGhoshHouseholdSkewnessSdfConfig {
                aggregate_consumption_volatility: 0.018 + credit_bump * 0.1,
                household_dispersion_volatility: 0.14 + credit_bump * 0.8,
                negative_household_skewness_intensity: 0.65 + credit_bump * 4.0,
                relative_risk_aversion: 8.5,
                long_run_growth_persistence: 0.94,
            },
        );
        gkp.total_libor_ois_spread_bps * 0.02
            + flw.primary_secondary_spread_bps * 0.02
            + ss.cds_spread_jump_bps * 0.02
            + fjl.otm_3m_implied_vol * 2.0
            + br.hedger_replicated_price * 0.02
            + sx.speculator_inventory_contamination_bps * 0.02
            + chs.equilibrium_cip_deviation_bps * 0.02
            + hardy.regime_switching_gmmb_put_value * 0.1
            + prs.shrunk_canonical_sharpe_ratio * 0.5
            + ohara.institutional_sweep_slippage_bps * 0.2
            + bll.self_excitation_t_statistic * 0.2
            + cg.total_equity_risk_premium_bps * 0.005
    }
    pub fn gefang_koop_potter_libor_ois_decomposition_fuster_lo_willen_intermediary_mortgage_spread_schonbucher_schubert_copula_intensity_jump_forde_jacquier_lee_small_time_heston_smile_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::gefang_koop_potter_libor_ois_decomposition_fuster_lo_willen_intermediary_mortgage_spread_schonbucher_schubert_copula_intensity_jump_forde_jacquier_lee_small_time_heston_smile_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn orphanides_wei_evolving_macro_term_structure_mauer_lewellen_tax_timing_callable_bond_hilscher_pollet_wilson_equity_to_cds_lead_lag_kozhan_neuberger_schneider_skew_risk_premium_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
        let ow = ql_curves::evaluate_orphanides_wei_evolving_macro_term_structure(
            &ql_curves::OrphanidesWeiMacroLearningSpec {
                perceived_growth_trend: 0.021 + rate * 0.1,
                perceived_inflation_persistence: 0.82 + credit_bump * 2.0,
                survey_forecast_dispersion: 0.0065 + credit_bump * 0.1,
                constant_gain_parameter: 0.06,
                current_macro_shock: 0.008 + credit_bump * 0.2,
            },
        );
        let ml = ql_fixed_income::evaluate_mauer_lewellen_tax_timing_callable_bond(
            &ql_fixed_income::MauerLewellenTaxTimingBondSpec {
                straight_bond_price: 98.5 - credit_bump * 150.0,
                contractual_call_price: 103.0,
                bond_price_volatility: 8.4 + credit_bump * 60.0,
                corporate_tax_rate: 0.25,
                refunding_transaction_cost: 1.15,
            },
        );
        let hpw = ql_credit::evaluate_hilscher_pollet_wilson_equity_to_cds_lead_lag(
            &ql_credit::HilscherPolletWilsonLeadLagSpec {
                equity_return_shock: -0.045 - credit_bump * 1.5,
                structural_cds_equity_elasticity: -4.2,
                cds_bid_ask_cost_bps: 14.5 + credit_bump * 200.0,
                equity_bid_ask_cost_bps: 2.1,
                credit_event_news_intensity: 1.35 + credit_bump * 10.0,
            },
        );
        let kns = ql_vol::evaluate_kozhan_neuberger_schneider_skew_risk_premium(
            &ql_vol::KozhanNeubergerSchneiderSkewSpec {
                implied_log_variance_swap_q: vol * vol * 1.15,
                implied_entropy_variance_swap_q: vol * vol,
                realized_log_variance_p: 0.032,
                realized_return_skewness_p: -0.85 - credit_bump * 8.0,
                leverage_correlation_rho: -0.72,
            },
        );
        let kg =
            ql_xva::evaluate_kenyon_green_simm_mva_replication(&ql_xva::KenyonGreenSimmMvaSpec {
                expected_initial_margin_bps: 280.0 + credit_bump * 2000.0,
                hedger_funding_spread_bps: 95.0 + credit_bump * 1200.0,
                im_custodian_haircut_bps: 15.0,
                joint_survival_probability: 0.84,
                effective_duration_years: 4.2,
            });
        let bsb = ql_commodities::evaluate_benth_saltyte_benth_temperature_energy_spread(
            &ql_commodities::BenthSaltyteBenthWeatherSpreadSpec {
                expected_degree_day_index: 620.0 + credit_bump * 800.0,
                temperature_reversion_speed: 0.24,
                seasonal_temperature_vol: 2.6 + credit_bump * 15.0,
                energy_forward_price: 4.15,
                temperature_energy_correlation: 0.56,
            },
        );
        let ffgrv = ql_fx::evaluate_farhi_fraiberger_gabaix_ranciere_verdelhan_fx_crash(
            &ql_fx::FarhiFraibergerGabaixFxCrashSpec {
                interest_rate_carry_differential: 0.042 + credit_bump * 0.5,
                risk_reversal_25d_skew: -0.028 - credit_bump * 0.4,
                atm_gaussian_volatility: 0.105,
                global_disaster_probability: 0.035 + credit_bump * 0.3,
                disaster_depreciation_exposure: 0.22,
            },
        );
        let buch = ql_exotics::evaluate_buchen_image_operator_barrier_option(
            &ql_exotics::BuchenImageOperatorBarrierSpec {
                spot_price: 105.0,
                lower_barrier: 88.0,
                strike_price: 100.0,
                risk_free_rate: 0.038 + credit_bump * 0.5,
                volatility: 0.24 + credit_bump * 1.5,
            },
        );
        let wang = ql_portfolio::evaluate_wang_proportional_hazard_distortion_risk(
            &ql_portfolio::WangDistortionRiskSpec {
                loss_mean_pct: 0.85 + credit_bump * 10.0,
                loss_volatility_pct: 2.40 + credit_bump * 20.0,
                wang_distortion_lambda: 0.45,
                proportional_hazard_gamma: 1.38,
                tail_heaviness_xi: 0.16,
            },
        );
        let large = ql_portfolio::evaluate_large_hawkes_order_book_resiliency(
            &ql_portfolio::LargeHawkesLobResiliencySpec {
                baseline_replenishment_rate: 1.45,
                depletion_replenishment_excitation: 3.20,
                replenishment_decay_rate: 5.80,
                aggressive_order_self_excitation: 1.35 + credit_bump * 12.0,
                depletion_spread_widening_bps: 6.4 + credit_bump * 80.0,
            },
        );
        let asx = ql_dml::evaluate_ait_sahalia_xiu_hausman_noise_test(
            &ql_dml::AitSahaliaXiuHausmanNoiseSpec {
                simple_realized_variance: 168.0 + credit_bump * 1500.0,
                qmle_integrated_variance: 114.0,
                integrated_quarticity: 15_400.0,
                noise_fourth_moment: 24.0,
                sample_size_n: 2_340.0,
            },
        );
        let lw = ql_models::evaluate_lettau_wachter_cash_flow_duration_sdf(
            &ql_models::LettauWachterDurationSdfConfig {
                value_strip_duration_years: 6.5,
                growth_strip_duration_years: 22.0,
                dividend_growth_volatility: 0.115 + credit_bump * 0.8,
                risk_price_persistence: 0.87,
                discount_rate_cashflow_correlation: -0.58,
            },
        );
        ow.learning_implied_10y_yield_bps * 0.01
            + ml.total_debt_management_option_value * 0.2
            + hpw.delayed_lead_lag_cds_change_bps * 0.2
            + kns.skew_risk_premium_pct * 0.2
            + kg.replicated_simm_mva_bps * 0.2
            + bsb.cross_weather_energy_option_value * 0.2
            + ffgrv.disaster_crash_risk_premium_pct * 0.2
            + buch.down_and_out_call_value * 0.2
            + wang.distortion_safety_loading_pct * 0.3
            + large.resiliency_half_life_ms * 0.01
            + asx.hausman_noise_z_statistic * 0.2
            + lw.value_minus_growth_duration_spread_pct * 0.3
    }
    pub fn orphanides_wei_evolving_macro_term_structure_mauer_lewellen_tax_timing_callable_bond_hilscher_pollet_wilson_equity_to_cds_lead_lag_kozhan_neuberger_schneider_skew_risk_premium_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::orphanides_wei_evolving_macro_term_structure_mauer_lewellen_tax_timing_callable_bond_hilscher_pollet_wilson_equity_to_cds_lead_lag_kozhan_neuberger_schneider_skew_risk_premium_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
}
