impl DeskWorkstation {
    pub fn andersen_piterbarg_cms_spread_fabozzi_z_bond_cmo_duffie_garleanu_affine_cdo_carr_lee_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let ap_cms = ql_curves::evaluate_andersen_piterbarg_lsrm_cms_spread_option(
            &ql_curves::AndersenPiterbargCmsSpreadSpec {
                cms1_forward_swap_rate_s1: r + 0.010,
                cms1_tenor_years_tau1: 10.0,
                cms1_normal_volatility_sigma1: 0.0085 + credit_bump * 0.1,
                cms2_forward_swap_rate_s2: r + 0.002,
                cms2_tenor_years_tau2: 2.0,
                cms2_normal_volatility_sigma2: 0.0095,
                swap_rate_correlation_rho12: 0.78,
                leg1_gearing_w1: 1.0,
                leg2_gearing_w2: 1.0,
                spread_strike_k: 0.005,
                mean_reversion_kappa: 0.08,
                ois_discount_rate_r: r,
                fixing_horizon_years_t0: 3.0,
            },
        );
        let fab_z = ql_fixed_income::evaluate_fabozzi_cmo_accrual_z_bond_sequential_lockout_tranche(
            &ql_fixed_income::FabozziCmoAccrualZBondSpec {
                senior_tranche_initial_balance_ba: 75.0,
                z_bond_initial_balance_bz: 25.0,
                tranche_coupon_rate_c: 0.055,
                conditional_prepayment_rate_cpr: 0.16 - credit_bump,
                scheduled_amortization_rate: 0.12,
                base_discount_yield_y: r,
                z_bond_oas_spread: 0.012 + credit_bump,
            },
        );
        let dg_cdo = ql_credit::evaluate_duffie_garleanu_affine_jump_intensity_cdo_tranche(
            &ql_credit::DuffieGarleanuAffineJumpCdoSpec {
                initial_common_intensity_lambda_c0: 0.015 + credit_bump,
                common_reversion_speed_kappa_c: 0.45,
                common_long_run_theta_c: 0.018,
                common_feller_volatility_sigma_c: 0.09,
                common_jump_arrival_rate_mu_j: 0.25 + credit_bump * 2.0,
                common_mean_jump_size_eta_j: 0.03,
                idiosyncratic_intensity_lambda_id: 0.012 + credit_bump,
                loss_given_default_lgd: 0.60,
                attachment_point_ka: 0.03,
                detachment_point_kd: 0.07,
                risk_free_rate_r: r,
                maturity_years_t: 5.0,
            },
        );
        let cl_vol = ql_vol::evaluate_carr_lee_robust_volatility_swap_convexity_correction(
            &ql_vol::CarrLeeVolatilitySwapSpec {
                initial_variance_v0: vol * vol,
                long_run_variance_theta: 0.040,
                mean_reversion_speed_kappa: 1.80,
                vol_of_vol_xi: 0.45 + credit_bump,
                realized_variance_skewness_gamma: 0.65,
                maturity_years_t: 1.0,
            },
        );
        let gr_kva = ql_xva::evaluate_green_basel_leverage_ratio_rwa_hurdle_kva(
            &ql_xva::GreenBaselLeverageRatioKvaSpec {
                initial_sa_ccr_ead0: 18.0 + credit_bump * 50.0,
                gross_trade_notional: 500.0,
                sa_ccr_addon_factor_psi: 0.04,
                counterparty_risk_weight_w: 0.50,
                cet1_capital_ratio_k: 0.105,
                leverage_ratio_requirement_gamma: 0.035,
                cva_capital_loading_beta: 0.08,
                capital_hurdle_rate_h: 0.11 + credit_bump,
                capital_funding_offset_phi: 0.35,
                counterparty_hazard_rate_lambda: 0.015 + credit_bump,
                ois_discount_rate_r: r,
                maturity_years_t: 5.0,
            },
        );
        let cs_oil = ql_commodities::evaluate_cortazar_schwartz_three_factor_oil_futures_curve(
            &ql_commodities::CortazarSchwartzThreeFactorSpec {
                spot_price_s0: 78.0 + inflation * 50.0,
                initial_convenience_yield_delta0: 0.08,
                initial_long_term_drift_v0: 0.035,
                risk_neutral_convenience_mean_alpha2: 0.05,
                risk_neutral_long_run_drift_vbar: 0.03,
                convenience_reversion_speed_kappa2: 1.40,
                drift_reversion_speed_kappa3: 0.35,
                spot_volatility_sigma1: 0.32 + credit_bump,
                convenience_volatility_sigma2: 0.24,
                drift_volatility_sigma3: 0.08,
                spot_convenience_correlation_rho12: 0.72,
                maturity_years_tau: 2.5,
            },
        );
        let fst_xccs = ql_fx::evaluate_fujii_shimada_takahashi_collateralized_xccs_curve_discount(
            &ql_fx::FujiiShimadaTakahashiXccsSpec {
                spot_fx_s0: 1.08,
                domestic_ois_rate_rd: r,
                foreign_ois_rate_rf: 0.030,
                xccy_collateral_basis_spread_b: -0.0025 - credit_bump * 0.5,
                foreign_swap_coupon_cf: 0.032,
                foreign_rate_volatility_sigma_f: 0.009,
                fx_volatility_sigma_fx: 0.11 + credit_bump,
                foreign_fx_correlation_rho: 0.35,
                maturity_years_t: 4.0,
            },
        );
        let ph_tsw = ql_exotics::evaluate_pechtl_haug_discrete_time_switch_accumulator_option(
            &ql_exotics::PechtlHaugTimeSwitchSpec {
                spot_price_s0: spot,
                strike_price_k: 100.0,
                accrual_rate_a: 25.0,
                accumulated_occupation_time_t_acc: 0.25,
                risk_free_rate_r: r,
                dividend_yield_q: 0.015,
                volatility_sigma: vol,
                smile_skew_slope_nu: -0.08 - credit_bump,
                maturity_years_t: 1.5,
            },
        );
        let bcf_mvar =
            ql_portfolio::evaluate_boudt_cornish_fisher_modified_var_risk_budget_allocation(
                &ql_portfolio::BoudtCornishFisherMvarSpec {
                    initial_weight_w1: 0.60,
                    target_risk_budget_b1: 0.50,
                    volatility_sigma1: vol,
                    volatility_sigma2: 0.14,
                    return_correlation_rho: 0.35,
                    loss_skewness_loading_s1: 0.45 + credit_bump * 2.0,
                    loss_skewness_loading_s2: 0.15,
                    excess_kurtosis_loading_k1: 1.80,
                    excess_kurtosis_loading_k2: 0.60,
                    normal_tail_quantile_z: 2.3263,
                },
            );
        let ru_quad = ql_portfolio::evaluate_rockafellar_uryasev_mixed_cvar_risk_quadrangle(
            &ql_portfolio::RockafellarUryasevMixedCvarSpec {
                mean_loss_mu: 0.012 + credit_bump,
                loss_volatility_sigma: 0.045 + credit_bump,
                moderate_confidence_alpha1: 0.95,
                extreme_confidence_alpha2: 0.99,
                moderate_spectral_weight_lambda1: 0.60,
                tail_kurtosis_amplification_kappa: 1.50,
            },
        );
        let hgg_is = ql_dml::evaluate_hasbrouck_gonzalo_granger_price_discovery_information_share(
            &ql_dml::HasbrouckGonzaloGrangerSpec {
                venue1_error_correction_speed_alpha1: 0.08 + credit_bump,
                venue2_error_correction_speed_alpha2: 0.24,
                venue1_innovation_volatility_sigma1: 0.015,
                venue2_innovation_volatility_sigma2: 0.018,
                cross_venue_innovation_correlation_rho: 0.55,
            },
        );
        let hk_sdf = ql_models::evaluate_he_krishnamurthy_intermediary_capital_constraint_sdf(
            &ql_models::HeKrishnamurthyIntermediarySdfSpec {
                intermediary_wealth_share_wi: (0.14 - credit_bump).max(0.05),
                capital_constraint_threshold_w_star: 0.28,
                equity_intermediation_pledgeability_m: 0.35,
                specialist_risk_aversion_gamma: 2.20,
                fundamental_growth_rate_ga: 0.020,
                asset_return_volatility_sigma_a: vol,
                subjective_discount_rate_rho: 0.025,
            },
        );

        ap_cms.cms_spread_call_present_value * 100.0
            + fab_z.z_bond_present_value * 0.1
            + dg_cdo.tranche_expected_loss_pv * 10.0
            + cl_vol.volatility_swap_fair_strike_k_vol * 10.0
            + gr_kva.total_dual_constraint_kva
            + cs_oil.three_factor_futures_price * 0.1
            + fst_xccs.collateralized_xccs_present_value * 10.0
            + ph_tsw.time_switch_option_present_value
            + bcf_mvar.tail_risk_parity_weight_w1 * 10.0
            + ru_quad.quadrangle_mixed_cvar_risk * 10.0
            + hgg_is.hasbrouck_midpoint_information_share * 10.0
            + hk_sdf.conditional_intermediary_equity_premium * 100.0
    }
    pub fn andersen_piterbarg_cms_spread_fabozzi_z_bond_cmo_duffie_garleanu_affine_cdo_carr_lee_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::andersen_piterbarg_cms_spread_fabozzi_z_bond_cmo_duffie_garleanu_affine_cdo_carr_lee_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn piterbarg_ctd_collateral_tuckman_make_whole_bond_brigo_morini_cmcds_hagan_shifted_sabr_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let pit_ctd = ql_curves::evaluate_piterbarg_multi_currency_ctd_collateral_choice_discount(
            &ql_curves::PiterbargMultiCurrencyCtdCollateralSpec {
                domestic_ois_rate_rd: r,
                domestic_collateral_spread_s1: 0.0010,
                foreign_synthetic_collateral_spread_s2: 0.0025 + credit_bump * 0.5,
                collateral_spread_diff_volatility_sigma_x: 0.0035 + credit_bump * 0.1,
                spread_reversion_speed_kappa_x: 0.45,
                maturity_years_t: 5.0,
            },
        );
        let tuck_mw = ql_fixed_income::evaluate_tuckman_corporate_make_whole_and_par_call_bond(
            &ql_fixed_income::TuckmanMakeWholeCallableBondSpec {
                par_value_f: 100.0,
                coupon_rate_c: 0.056,
                treasury_benchmark_yield_y: r,
                issuer_credit_spread_s_corp: 0.014 + credit_bump,
                make_whole_treasury_spread_s_mw: 0.0030,
                credit_spread_volatility_sigma_s: 0.0065 + credit_bump * 0.1,
                treasury_yield_volatility_sigma_y: 0.0085,
                make_whole_horizon_t_mw: 2.0,
                par_call_window_start_t_par: 4.5,
                maturity_years_t_mat: 5.0,
            },
        );
        let bm_cmcds = ql_credit::evaluate_brigo_morini_constant_maturity_cds_convexity(
            &ql_credit::BrigoMoriniCmcdsSpec {
                notional_n: 1_000.0,
                forward_reference_cds_spread_s0: 0.015 + credit_bump,
                reference_cds_tenor_tau_cm: 5.0,
                cds_spread_volatility_sigma_s: 0.45,
                survival_hazard_rate_lambda: 0.025 + credit_bump,
                loss_given_default_lgd: 0.60,
                cmcds_cap_strike_k: 0.025,
                risk_free_rate_r: r,
                contract_maturity_years_t: 4.0,
            },
        );
        let hag_sabr = ql_vol::evaluate_hagan_shifted_sabr_negative_rate_implied_volatility(
            &ql_vol::HaganShiftedSabrSpec {
                forward_rate_f: -0.004 + credit_bump * 0.5,
                strike_rate_k: -0.008,
                displacement_shift_s: 0.030,
                sabr_alpha: 0.045,
                sabr_beta: 0.50,
                sabr_vol_of_vol_nu: 0.40 + credit_bump,
                sabr_correlation_rho: -0.35,
                discount_rate_r: r,
                expiry_years_t: 2.0,
            },
        );
        let gk_tva = ql_xva::evaluate_green_kenyon_tax_valuation_adjustment_tva(
            &ql_xva::GreenKenyonTvaSpec {
                initial_epe0: 25.0 + credit_bump * 50.0,
                initial_ene0: 14.0,
                counterparty_hazard_rate_lambda_c: 0.022 + credit_bump,
                bank_hazard_rate_lambda_b: 0.012,
                loss_given_default_lgd: 0.60,
                unsecured_funding_spread_sf: 0.0095 + credit_bump,
                corporate_tax_rate_tau: 0.25,
                funding_interest_deductibility_phi: 0.85,
                dva_tax_realizability_psi: 0.40,
                ois_discount_rate_r: r,
                maturity_years_t: 5.0,
            },
        );
        let ew_inter =
            ql_commodities::evaluate_eydeland_wolyniec_interconnector_transmission_spread_option(
                &ql_commodities::EydelandWolyniecInterconnectorSpec {
                    sink_pool_forward_f_sink: 88.0 + inflation * 50.0,
                    source_pool_forward_f_source: 68.0,
                    transmission_line_loss_fraction: 0.045,
                    wheeling_tariff_strike_k: 6.0,
                    sink_volatility_sigma1: 0.42 + credit_bump,
                    source_volatility_sigma2: 0.36,
                    cross_pool_correlation_rho: 0.74,
                    forced_outage_hazard_lambda: 0.80,
                    repair_rate_mu: 8.50,
                    risk_free_rate_r: r,
                    maturity_years_t: 1.0,
                },
            );
        let wc_str = ql_fx::evaluate_wystup_clark_fx_smile_strangle_market_convention(
            &ql_fx::WystupClarkFxSmileStrangleSpec {
                spot_fx_s0: 1.10,
                domestic_rate_rd: r,
                foreign_rate_rf: 0.030,
                atm_volatility_sigma_atm: 0.095 + credit_bump,
                risk_reversal_25d_rr: -0.015,
                butterfly_25d_bf: 0.0035,
                expiry_years_t: 1.0,
            },
        );
        let ki_bar = ql_exotics::evaluate_kunitomo_ikeda_curved_exponential_barrier_option(
            &ql_exotics::KunitomoIkedaCurvedBarrierSpec {
                spot_price_s0: spot,
                strike_price_k: 100.0,
                initial_down_barrier_h0: 88.0,
                barrier_curvature_rate_delta_h: 0.02,
                risk_free_rate_r: r,
                dividend_yield_q: 0.015,
                volatility_sigma: vol,
                maturity_years_t: 1.0,
            },
        );
        let clmx_var =
            ql_portfolio::evaluate_campbell_lettau_malkiel_xu_hierarchical_variance_decomposition(
                &ql_portfolio::CampbellLettauMalkielXuSpec {
                    market_volatility_sigma_m: vol,
                    industry_residual_volatility_sigma_ind: 0.12 + credit_bump,
                    firm_idiosyncratic_volatility_sigma_firm: 0.32,
                    industry_herfindahl_index_h_ind: 0.08,
                    portfolio_stock_count_n: 30.0,
                },
            );
        let kyle_eq = ql_portfolio::evaluate_kyle_multi_period_insider_market_depth_equilibrium(
            &ql_portfolio::KyleMultiPeriodEquilibriumSpec {
                prior_fundamental_variance_sigma0: 4.0 + credit_bump * 10.0,
                noise_trader_volatility_sigma_u: 12.0,
                insider_valuation_wedge_v_minus_p0: 2.5,
                auction_step_dt: 0.5,
            },
        );
        let hl_rv = ql_dml::evaluate_hansen_lunde_overnight_intraday_realized_variance_combination(
            &ql_dml::HansenLundeOvernightRvSpec {
                realized_overnight_sq_return_rv1: 0.00012 + credit_bump * 0.001,
                realized_intraday_variance_rv2: 0.00038,
                unconditional_overnight_mean_mu1: 0.00010,
                unconditional_intraday_mean_mu2: 0.00035,
                unconditional_full_day_iv_mu0: 0.00042,
                overnight_estimator_variance_eta1_sq: 2.5e-8,
                intraday_estimator_variance_eta2_sq: 1.8e-8,
                estimator_covariance_eta12: 0.4e-8,
            },
        );
        let dd_gp = ql_models::evaluate_diamond_dybvig_goldstein_pauzner_bank_run_global_game(
            &ql_models::DiamondDybvigGoldsteinPauznerBankRunSpec {
                short_term_deposit_payout_r1: 1.06,
                long_term_asset_return_r_bar: 1.55,
                liquid_reserve_ratio_l: (0.22 - credit_bump).max(0.05),
                fire_sale_recovery_fraction_psi: 0.65,
                impatient_depositor_fraction_lambda: 0.30,
                fundamental_prior_mean_mu_theta: 0.85 - credit_bump,
                fundamental_volatility_sigma_theta: 0.18,
            },
        );

        pit_ctd.ctd_collateral_discount_factor * 10.0
            + tuck_mw.callable_corporate_bond_price * 0.1
            + bm_cmcds.capped_cmcds_floating_leg_pv * 0.1
            + hag_sabr.shifted_bachelier_call_price * 100.0
            + gk_tva.post_tax_net_xva_with_tva
            + ew_inter.expected_interconnector_congestion_rent_pv
            + wc_str.smile_adjusted_strangle_present_value * 10.0
            + ki_bar.kunitomo_ikeda_down_and_out_call_price * 0.1
            + clmx_var.finite_n_portfolio_volatility * 10.0
            + kyle_eq.expected_insider_information_profit
            + hl_rv.hansen_lunde_combined_realized_volatility * 100.0
            + dd_gp.expected_depositor_welfare_value * 10.0
    }
    pub fn piterbarg_ctd_collateral_tuckman_make_whole_bond_brigo_morini_cmcds_hagan_shifted_sabr_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::piterbarg_ctd_collateral_tuckman_make_whole_bond_brigo_morini_cmcds_hagan_shifted_sabr_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn mercurio_fva_multi_curve_swap_ingersoll_contingent_call_cb_hull_white_implied_copula_cdo_gatheral_jacquier_svi_jw_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let merc_fva = ql_curves::evaluate_mercurio_post_crisis_fva_adjusted_multi_curve_swap_rate(
            &ql_curves::MercurioFvaMultiCurveSwapSpec {
                ois_short_rate_r0: r,
                ois_curve_slope_theta: 0.004,
                initial_multiplicative_ibor_basis_b0: 0.0025 + credit_bump * 0.5,
                basis_term_decay_kappa_b: 0.25,
                funding_borrowing_spread_s_f: 0.0065 + credit_bump,
                swap_rate_volatility_sigma_s: 0.0085,
                swap_maturity_years_t: 4.0,
            },
        );
        let ing_cb =
            ql_fixed_income::evaluate_ingersoll_contingent_call_forced_conversion_convertible_bond(
                &ql_fixed_income::IngersollConvertibleBondSpec {
                    stock_price_s0: spot,
                    conversion_ratio_cr: 1.0,
                    straight_bond_coupon_c: 0.04,
                    call_trigger_price_k_call: 125.0,
                    call_protection_years_t_call: 2.0,
                    maturity_years_t: 5.0,
                    credit_adjusted_discount_rate_r_c: r + 0.02 + credit_bump,
                    equity_volatility_sigma: vol,
                },
            );
        let hw_cdo = ql_credit::evaluate_hull_white_implied_copula_bespoke_cdo_tranche_calibration(
            &ql_credit::HullWhiteImpliedCopulaCdoSpec {
                base_hazard_rate_lambda0: 0.015 + credit_bump,
                recession_hazard_multiplier_m_rec: 3.2,
                systemic_crash_hazard_lambda_crash: 0.14 + credit_bump * 2.0,
                crash_state_probability_p_crash: 0.06,
                loss_given_default_lgd: 0.60,
                tranche_attachment_k1: 0.03,
                tranche_detachment_k2: 0.07,
                risk_free_rate_r: r,
            },
        );
        let gj_svi = ql_vol::evaluate_gatheral_jacquier_svi_raw_to_jump_wing_reparameterization(
            &ql_vol::GatheralJacquierSviJumpWingSpec {
                raw_svi_a: 0.012 + credit_bump * 0.5,
                raw_svi_b: 0.14,
                raw_svi_rho: -0.42,
                raw_svi_m: 0.05,
                raw_svi_sigma: 0.18 + credit_bump,
                evaluation_log_moneyness_k: -0.10,
                expiry_years_t: 0.75,
            },
        );
        let bk_xva = ql_xva::evaluate_burgard_kjaer_semi_replication_funding_strategy_xva(
            &ql_xva::BurgardKjaerSemiReplicationFundingStrategyXvaSpec {
                risk_free_derivative_value_v0: 100.0 + credit_bump * 100.0,
                negative_exposure_ene0: 45.0,
                counterparty_hazard_rate_lambda_c: 0.022 + credit_bump,
                bank_hazard_rate_lambda_b: 0.015,
                loss_given_default_lgd: 0.60,
                own_bond_recovery_r_b: 0.40,
                semi_replication_hedge_weight_alpha: 0.65,
                ois_discount_rate_r: r,
            },
        );
        let benth_hdd =
            ql_commodities::evaluate_benth_cartea_saltyte_benth_seasonal_temperature_hdd_cdd_swap(
                &ql_commodities::BenthSeasonalTemperatureHddCddSpec {
                    initial_temperature_t0: 12.5 - inflation * 10.0,
                    seasonal_mean_level_a0: 15.0,
                    seasonal_amplitude_b1: 11.0,
                    mean_reversion_speed_kappa: 6.5,
                    temperature_volatility_sigma: 8.0 + credit_bump * 20.0,
                    degree_day_threshold_k_base: 18.0,
                    market_price_of_weather_risk_theta: -0.18,
                    discount_rate_r: r,
                },
            );
        let bp_fx = ql_fx::evaluate_baba_packer_nagano_fx_swap_implied_dollar_funding_basis(
            &ql_fx::BabaPackerFxSwapDollarBasisSpec {
                spot_fx_s0: 1.085,
                outright_forward_fx_f: 1.096,
                usd_ois_rate_r_usd: r + 0.015,
                foreign_ois_rate_r_for: r,
                dealer_balance_sheet_leverage_cost_lambda_bs: 0.0022 + credit_bump * 0.5,
                foreign_dollar_funding_demand_pressure_d_usd: 0.0035,
                swap_tenor_years_t: 0.50,
            },
        );
        let cv_lb =
            ql_exotics::evaluate_conze_viswanathan_floating_and_fixed_lookback_extremum_option(
                &ql_exotics::ConzeViswanathanLookbackSpec {
                    spot_price_s0: spot,
                    observed_running_minimum_s_min: 88.0,
                    risk_free_rate_r: r,
                    dividend_yield_q: 0.015,
                    volatility_sigma: vol,
                    discrete_monitoring_steps_m: 52.0,
                    maturity_years_t: 1.0,
                },
            );
        let hl_bl = ql_portfolio::evaluate_litterman_he_institutional_equilibrium_posterior_black_litterman_tilt(
            &ql_portfolio::HeLittermanBlackLittermanTiltSpec {
                risk_aversion_delta: 2.5,
                market_cap_weight_asset1_w1: 0.60,
                asset1_volatility_sigma1: vol,
                asset2_volatility_sigma2: 0.22 + credit_bump,
                asset_correlation_rho: 0.35,
                prior_uncertainty_scalar_tau: 0.05,
                relative_view_outperformance_q: 0.035,
                view_error_volatility_sigma_omega: 0.04,
            },
        );
        let ghs_is = ql_portfolio::evaluate_glasserman_heidelberger_shahabuddin_importance_sampling_credit_var(
            &ql_portfolio::GlassermanImportanceSamplingVaRSpec {
                portfolio_linear_delta_exposure_a: 1.80 + credit_bump * 10.0,
                portfolio_quadratic_gamma_exposure_b: 0.22,
                idiosyncratic_noise_volatility_sigma_e: 0.65,
                tail_loss_threshold_x: 5.20,
                constant_loss_drift_c0: 0.15,
                confidence_level_alpha: 0.99,
                effective_sample_paths_n: 1000.0,
            },
        );
        let egj_vecm =
            ql_dml::evaluate_engle_granger_johansen_cointegration_error_correction_pairs_spread(
                &ql_dml::EngleGrangerJohansenCointegrationSpec {
                    current_log_price_y: 4.65 + credit_bump,
                    current_log_price_x: 4.52,
                    cointegration_hedge_ratio_beta: 1.04,
                    equilibrium_intercept_mu: -0.08,
                    error_correction_speed_alpha: 0.28,
                    innovation_volatility_sigma_eps: 0.032,
                    canonical_correlation_r_sq: 0.24,
                },
            );
        let gab_dis =
            ql_models::evaluate_gabaix_rare_disasters_time_varying_resilience_equity_premium(
                &ql_models::GabaixRareDisastersResilienceSpec {
                    subjective_discount_rate_rho: 0.032,
                    relative_risk_aversion_gamma: 4.0,
                    normal_consumption_growth_g_c: 0.020,
                    normal_consumption_volatility_sigma_c: 0.018,
                    disaster_probability_p: 0.017 + credit_bump,
                    consumption_recovery_fraction_b_c: 0.72,
                    dividend_recovery_fraction_b_d: 0.18,
                    resilience_mean_reversion_phi_h: 0.18,
                },
            );

        merc_fva.fva_adjusted_uncollateralized_swap_rate * 100.0
            + ing_cb.convertible_bond_fair_value * 0.1
            + hw_cdo.bespoke_tranche_par_spread * 100.0
            + gj_svi.svi_implied_volatility_sigma_k * 10.0
            + bk_xva.total_burgard_kjaer_xva_charge * 0.1
            + benth_hdd.discounted_hdd_swap_present_value * 0.01
            + bp_fx.balance_sheet_adjusted_dollar_funding_pv * 100.0
            + cv_lb.discrete_floating_lookback_call_price * 0.1
            + hl_bl.posterior_expected_return_asset1 * 100.0
            + ghs_is.saddlepoint_adjusted_quadratic_var
            + egj_vecm.cointegration_confidence_weighted_sharpe
            + gab_dis.gabaix_equilibrium_price_dividend_ratio
    }
    pub fn mercurio_fva_multi_curve_swap_ingersoll_contingent_call_cb_hull_white_implied_copula_cdo_gatheral_jacquier_svi_jw_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::mercurio_fva_multi_curve_swap_ingersoll_contingent_call_cb_hull_white_implied_copula_cdo_gatheral_jacquier_svi_jw_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn ametrano_bianchetti_tenor_basis_fabozzi_hayre_io_po_strip_hull_brigo_wwr_cds_bossens_vanna_volga_barrier_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let ab_tb = ql_curves::evaluate_ametrano_bianchetti_dual_curve_tenor_basis_swap_bootstrap(
            &ql_curves::AmetranoBianchettiTenorBasisSpec {
                ois_discount_rate_r_ois: r,
                ois_slope_theta_ois: 0.004,
                ibor_3m_spread_over_ois_s3: 0.0018 + credit_bump * 0.5,
                tenor_basis_3m_vs_6m_spread_b36: 0.0014 + credit_bump * 0.5,
                tenor_basis_term_steepening_gamma: 0.0005,
                compounding_convexity_vol_sigma3: 0.0075,
                swap_maturity_years_t: 2.0,
            },
        );
        let fh_iopo =
            ql_fixed_income::evaluate_fabozzi_hayre_io_po_stripped_mbs_prepayment_convexity(
                &ql_fixed_income::FabozziHayreIoPoStripSpec {
                    pool_principal_balance: 100.0,
                    weighted_average_coupon_wac: 0.065,
                    net_passthrough_coupon_c_net: 0.060,
                    current_mortgage_market_rate_r_mkt: r + 0.015,
                    baseline_cpr_min: 0.06,
                    peak_refi_cpr_max: 0.42,
                    refi_s_curve_steepness_beta: 35.0,
                    option_adjusted_spread_oas: 0.008 + credit_bump,
                },
            );
        let hb_wwr = ql_credit::evaluate_hull_white_brigo_cds_counterparty_wrong_way_spread(
            &ql_credit::HullBrigoWwrCdsSpec {
                reference_entity_hazard_lambda_ref: 0.024 + credit_bump,
                protection_seller_hazard_lambda_cp: 0.016 + credit_bump * 0.5,
                default_correlation_rho_wwr: 0.45,
                reference_recovery_rate_r_ref: 0.40,
                counterparty_recovery_rate_r_cp: 0.35,
                cds_spread_volatility_sigma_s: 0.42,
                risk_free_rate_r: r,
                maturity_years_t: 5.0,
            },
        );
        let brs_vv = ql_vol::evaluate_bossens_rayee_skovmand_vanna_volga_barrier_survival_overhedge(
            &ql_vol::BossensVannaVolgaBarrierSpec {
                spot_fx_s0: 1.10,
                strike_k: 1.12,
                down_and_out_barrier_h: 1.02,
                atm_volatility_sigma_atm: 0.10 + credit_bump,
                risk_reversal_25d_rr: -0.018,
                butterfly_25d_bf: 0.0045,
                domestic_foreign_rate_diff_mu: r - 0.02,
                maturity_years_t: 1.0,
            },
        );
        let greg_mva = ql_xva::evaluate_gregory_isda_simm_dynamic_initial_margin_mva(
            &ql_xva::GregoryIsdaSimmMvaSpec {
                trade_notional_dv01_w0: 120.0 + credit_bump * 100.0,
                simm_calibrated_volatility_sigma_im: 0.011,
                margin_period_of_risk_days_mpor: 10.0,
                im_funding_spread_s_im: 0.0085 + credit_bump,
                counterparty_hazard_rate_lambda_c: 0.018 + credit_bump,
                bank_hazard_rate_lambda_b: 0.012,
                ois_discount_rate_r: r,
                maturity_years_t: 5.0,
            },
        );
        let cd_cds =
            ql_commodities::evaluate_carmona_durrleman_clean_dark_spread_carbon_power_option(
                &ql_commodities::CarmonaCleanDarkSpreadSpec {
                    electricity_forward_f_power: 95.0 + inflation * 50.0,
                    coal_forward_f_coal: 110.0,
                    carbon_allowance_forward_f_eua: 68.0,
                    coal_heat_rate_h_coal: 0.38,
                    carbon_emission_intensity_e_co2: 0.92,
                    fixed_om_strike_k: 4.50,
                    power_volatility_sigma_p: 0.38 + credit_bump,
                    fuel_carbon_basket_volatility_sigma_fc: 0.30,
                    power_fuel_correlation_rho: 0.72,
                },
            );
        let rh_qto = ql_fx::evaluate_reiner_haug_foreign_equity_domestic_strike_and_quanto_call(
            &ql_fx::ReinerHaugQuantoEquityCallSpec {
                foreign_equity_spot_s0: spot,
                fx_spot_e0: 1.10,
                foreign_strike_k_for: 102.0,
                domestic_rate_rd: r,
                foreign_rate_rf: 0.025,
                equity_dividend_yield_q: 0.015,
                equity_volatility_sigma_s: vol,
                fx_volatility_sigma_e: 0.12 + credit_bump,
                equity_fx_correlation_rho: -0.35,
            },
        );
        let hr_soft = ql_exotics::evaluate_hart_ross_haug_soft_proportional_band_barrier_option(
            &ql_exotics::HartRossSoftBarrierSpec {
                spot_price_s0: spot,
                strike_price_k: 100.0,
                lower_soft_barrier_l: 80.0,
                upper_soft_barrier_u: 90.0,
                risk_free_rate_r: r,
                dividend_yield_q: 0.015,
                volatility_sigma: vol,
                maturity_years_t: 1.0,
            },
        );
        let ps_alp = ql_portfolio::evaluate_pastor_stambaugh_bayesian_mispricing_alpha_shrinkage(
            &ql_portfolio::PastorStambaughAlphaShrinkageSpec {
                ols_sample_alpha_hat: 0.042,
                prior_mispricing_uncertainty_sigma_alpha: 0.020,
                residual_idiosyncratic_volatility_sigma_eps: vol,
                sample_history_years_t_obs: 5.0,
                benchmark_factor_sharpe_ratio_sr_f: 0.45,
                asset_factor_beta: 1.10,
                benchmark_expected_excess_return_mu_f: 0.065 - credit_bump,
            },
        );
        let ow_lob =
            ql_portfolio::evaluate_obizhaeva_wang_transient_resilience_impulse_block_execution(
                &ql_portfolio::ObizhaevaWangImpulseExecutionSpec {
                    order_size_shares_x0: 100.0,
                    permanent_price_impact_lambda: 0.0015 + credit_bump * 0.02,
                    transient_lob_impact_kappa: 0.0045,
                    lob_resilience_speed_rho: 2.20,
                    execution_horizon_t: 1.0,
                    asset_volatility_sigma: vol,
                    inventory_risk_aversion_gamma: 0.02,
                },
            );
        let dmw_hln = ql_dml::evaluate_diebold_mariano_west_hln_forecast_comparison_test(
            &ql_dml::DieboldMarianoWestForecastSpec {
                mean_loss_differential_d_bar: 0.028 + credit_bump,
                lag0_loss_diff_variance_gamma0: 0.045,
                lag1_loss_diff_autocovariance_gamma1: 0.014,
                forecast_horizon_steps_h: 3.0,
                out_of_sample_observations_p: 120.0,
                in_sample_estimation_observations_r: 240.0,
                parameter_estimation_variance_v_theta: 0.008,
            },
        );
        let ps_nom = ql_models::evaluate_piazzesi_schneider_stagflation_nominal_bond_term_premium(
            &ql_models::PiazzesiSchneiderNominalBondSpec {
                real_short_rate_r_real: r * 0.5,
                expected_inflation_pi0: inflation,
                relative_risk_aversion_gamma: 8.5,
                real_growth_persistence_phi_x: 0.92,
                inflation_persistence_phi_pi: 0.94,
                real_growth_volatility_sigma_x: 0.006,
                inflation_volatility_sigma_pi: 0.008 + credit_bump * 0.2,
                growth_inflation_correlation_rho_x_pi: -0.55,
            },
        );

        ab_tb.bootstrapped_6m_ibor_par_swap_rate * 100.0
            + fh_iopo.io_strip_present_value * 0.5
            + hb_wwr.wrong_way_adjusted_cds_par_spread * 100.0
            + brs_vv.vanna_volga_barrier_call_price * 100.0
            + greg_mva.lifetime_simm_mva_charge * 10.0
            + cd_cds.clean_dark_spread_call_option_value * 0.5
            + rh_qto.fixed_fx_quanto_call_present_value * 0.5
            + hr_soft.soft_down_and_out_call_price * 0.5
            + ps_alp.posterior_predictive_information_ratio * 10.0
            + ow_lob.risk_adjusted_total_execution_cost * 0.1
            + dmw_hln.hln_adjusted_dmw_t_statistic
            + ps_nom.equilibrium_long_nominal_bond_yield * 100.0
    }
    pub fn ametrano_bianchetti_tenor_basis_fabozzi_hayre_io_po_strip_hull_brigo_wwr_cds_bossens_vanna_volga_barrier_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::ametrano_bianchetti_tenor_basis_fabozzi_hayre_io_po_strip_hull_brigo_wwr_cds_bossens_vanna_volga_barrier_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn smith_wilson_ufr_kalotay_williams_fabozzi_callable_schonbucher_clayton_cdo_buehler_variance_curve_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let sw_ufr = ql_curves::evaluate_smith_wilson_eiopa_ultimate_forward_rate_extrapolation(
            &ql_curves::SmithWilsonUfrExtrapolationSpec {
                intermediate_pillar_years_u1: 10.0,
                last_liquid_point_years_u2: 20.0,
                extrapolated_maturity_years_t_ext: 50.0,
                intermediate_zero_rate_r1: r * 0.9,
                last_liquid_point_zero_rate_r2: r,
                ultimate_forward_rate_omega: 0.036 + inflation * 0.1,
                convergence_speed_alpha: 0.12,
            },
        );
        let kwf_cb =
            ql_fixed_income::evaluate_kalotay_williams_fabozzi_callable_bond_refunding_efficiency(
                &ql_fixed_income::KalotayWilliamsFabozziCallableSpec {
                    initial_short_rate_r0: r,
                    short_rate_drift_mu: 0.002,
                    lognormal_short_rate_volatility_sigma: 0.22,
                    option_adjusted_spread_oas: 0.010 + credit_bump,
                    coupon_rate_c: 0.058,
                    call_strike_price_k: 100.2,
                    refunding_transaction_cost: 0.35,
                    step_years_dt: 1.0,
                },
            );
        let sc_cdo = ql_credit::evaluate_schonbucher_archimedean_clayton_copula_cdo_tranche_loss(
            &ql_credit::SchonbucherClaytonCopulaCdoSpec {
                pool_hazard_rate_lambda: 0.022 + credit_bump,
                recovery_rate_r: 0.40,
                clayton_dependence_theta: 0.65,
                attachment_point_ka: 0.03,
                detachment_point_kb: 0.07,
                risk_free_rate_r: r,
                maturity_years_t: 5.0,
            },
        );
        let bue_vc = ql_vol::evaluate_buehler_consistent_double_exponential_variance_curve(
            &ql_vol::BuehlerVarianceCurveSpec {
                short_variance_xi0: vol * vol,
                long_variance_xi_inf: 0.048 + credit_bump,
                hump_variance_amplitude_xi_hump: 0.015,
                fast_mean_reversion_kappa1: 2.4,
                slow_mean_reversion_kappa2: 0.55,
                fast_factor_vol_of_vol_omega1: 1.35,
                slow_factor_vol_of_vol_omega2: 0.45,
                factor_correlation_rho12: 0.35,
                maturity_years_t: 1.5,
            },
        );
        let pr_cva = ql_xva::evaluate_pykhtin_rosen_euler_marginal_cva_netting_allocation(
            &ql_xva::PykhtinRosenMarginalCvaSpec {
                subportfolio_1_expected_mtm_mu1: 12.0,
                subportfolio_2_expected_mtm_mu2: -4.5,
                subportfolio_1_volatility_sigma1: 28.0,
                subportfolio_2_volatility_sigma2: 22.0,
                mtm_correlation_rho12: -0.35,
                counterparty_hazard_lambda_c: 0.024 + credit_bump,
                counterparty_recovery_rate_rc: 0.40,
                risk_free_rate_r: r,
            },
        );
        let hr_fut =
            ql_commodities::evaluate_hilliard_reis_stochastic_convenience_yield_jump_futures_option(
                &ql_commodities::HilliardReisJumpFuturesSpec {
                    futures_price_f0: 78.0 + inflation * 20.0,
                    strike_price_k: 80.0,
                    spot_volatility_sigma_s: 0.32 + credit_bump,
                    convenience_yield_volatility_sigma_delta: 0.24,
                    convenience_yield_mean_reversion_kappa: 1.60,
                    spot_convenience_correlation_rho: 0.65,
                    jump_intensity_lambda_j: 0.85,
                    jump_volatility_v_j: 0.18,
                    risk_free_rate_r: r,
                },
            );
        let gm_fx =
            ql_fx::evaluate_gabaix_maggiori_imperfect_financial_markets_fx_carry_risk_premium(
                &ql_fx::GabaixMaggioriFxCarrySpec {
                    home_gross_interest_rate_r: 1.0 + r,
                    foreign_gross_interest_rate_r_star: 1.015,
                    financier_friction_gamma: 0.85 + credit_bump * 5.0,
                    fx_volatility_sigma: 0.14,
                    capital_flow_demand_f0: 0.22,
                    trade_flow_elasticity_iota0: 1.00,
                    period_1_trade_elasticity_iota1: 1.05,
                },
            );
        let cv_shout = ql_exotics::evaluate_cheuk_vorst_haug_strike_reset_shout_call_option(
            &ql_exotics::CheukVorstShoutResetSpec {
                spot_s0: spot,
                initial_strike_k0: 102.0,
                reset_monitoring_time_t1: 0.45,
                maturity_years_t: 1.0,
                risk_free_rate_r: r,
                dividend_yield_q: 0.015,
                volatility_sigma: vol,
            },
        );
        let gz_kelly =
            ql_portfolio::evaluate_maclean_thorp_ziemba_grossman_zhou_fractional_kelly_drawdown(
                &ql_portfolio::GrossmanZhouDrawdownKellySpec {
                    expected_return_mu: 0.115,
                    risk_free_rate_r: r,
                    asset_volatility_sigma: vol,
                    max_drawdown_floor_delta: 0.25,
                    cushion_risk_aversion_gamma: 2.0,
                    current_drawdown_from_peak: 0.06 + credit_bump,
                },
            );
        let gls_raroc = ql_portfolio::evaluate_gourieroux_laurent_scaillet_tasche_cornish_fisher_euler_var_raroc(
            &ql_portfolio::GlsTascheCornishFisherRarocSpec {
                portfolio_expected_excess_return_mu_p: 0.082,
                portfolio_volatility_sigma_p: 0.145 + credit_bump,
                portfolio_skewness_s_p: -0.65,
                portfolio_excess_kurtosis_k_p: 2.40,
                normal_tail_quantile_z_alpha: 2.326_347_874,
                subportfolio_expected_excess_return_mu_i: 0.105,
                subportfolio_volatility_sigma_i: vol,
                subportfolio_portfolio_correlation_rho: 0.72,
            },
        );
        let ap_wald =
            ql_dml::evaluate_andrews_ploberger_hansen_sup_exp_ave_wald_structural_break_test(
                &ql_dml::AndrewsPlobergerStructuralBreakSpec {
                    sample_size_t_obs: 120.0,
                    pre_break_slope_beta1: 0.45,
                    post_break_slope_beta2: 0.72 + credit_bump * 2.0,
                    break_profile_dispersion_delta: 0.14,
                    residual_variance_sigma2: 0.55,
                    regressor_second_moment_q_xx: 1.15,
                    trimming_fraction_pi0: 0.15,
                },
            );
        let jq_fin = ql_models::evaluate_jermann_quadrini_financial_shocks_enforcement_constraint_credit_cycle(
            &ql_models::JermannQuadriniFinancialShockSpec {
                capital_stock_k: 10.0,
                working_capital_output_y: 2.4,
                financial_enforcement_xi: 0.42 - credit_bump,
                risk_free_rate_r: r,
                corporate_tax_shield_tau: 0.28,
                household_discount_factor_beta: 0.960,
                equity_payout_cost_phi: 0.18,
                equity_payout_gap_d: -0.15,
            },
        );

        sw_ufr.extrapolated_zero_yield * 100.0
            + kwf_cb.refunding_efficiency_ratio * 10.0
            + sc_cdo.fair_tranche_par_spread * 100.0
            + bue_vc.fair_variance_swap_volatility_strike * 10.0
            + pr_cva.total_netting_set_cva
            + hr_fut.jump_diffusion_futures_call_price * 0.5
            + gm_fx.expected_fx_carry_excess_return * 100.0
            + cv_shout.strike_reset_call_value * 0.5
            + gz_kelly.expected_geometric_growth_rate * 100.0
            + gls_raroc.subportfolio_euler_raroc * 10.0
            + ap_wald.exponential_wald_statistic_exp_w
            + jq_fin.endogenous_financial_labor_wedge * 100.0
    }
    pub fn smith_wilson_ufr_kalotay_williams_fabozzi_callable_schonbucher_clayton_cdo_buehler_variance_curve_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::smith_wilson_ufr_kalotay_williams_fabozzi_callable_schonbucher_clayton_cdo_buehler_variance_curve_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
}
