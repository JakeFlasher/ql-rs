impl DeskWorkstation {
    pub fn kim_wright_shadow_brennan_schwartz_cb_duffie_singleton_rmv_fukasawa_gamma_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let kw_shadow = ql_curves::evaluate_kim_wright_shadow_rate_survey_term_premium(
            &ql_curves::KimWrightShadowRateTermPremiumSpec {
                current_shadow_short_rate_s0: r - 0.015,
                effective_lower_bound_r_min: 0.00125,
                mean_reversion_speed_kappa: 0.22,
                risk_neutral_long_run_mean_theta_q: r + 0.014,
                physical_long_run_mean_theta_p: r + 0.002,
                shadow_rate_volatility_sigma_s: 0.014 + credit_bump * 0.2,
                survey_long_run_short_rate_r_surv: 0.028,
                survey_kalman_shrinkage_weight_w: 0.35,
                horizon_years_tau: 10.0,
            },
        );
        let bs_cb = ql_fixed_income::evaluate_brennan_schwartz_callable_puttable_convertible_game(
            &ql_fixed_income::BrennanSchwartzCallablePuttableCbSpec {
                stock_price_s0: spot,
                conversion_ratio_n_c: 1.0,
                par_notional_n: 100.0,
                coupon_rate_c: 0.025,
                risk_free_rate_r: r,
                credit_spread_s_c: 0.022 + credit_bump,
                dividend_yield_q: 0.012,
                equity_volatility_sigma_s: vol + 0.10,
                investor_put_price_k_put: 96.0,
                issuer_call_trigger_price_k_call: 130.0,
                maturity_years_t: 5.0,
            },
        );
        let ds_rmv = ql_credit::evaluate_duffie_singleton_rmv_rfv_credit_triangle_basis(
            &ql_credit::DuffieSingletonRmvRfvBasisSpec {
                risk_free_rate_r: r,
                hazard_rate_lambda: 0.03 + credit_bump,
                recovery_rate_rec: 0.40,
                bond_coupon_rate_c: 0.055,
                deliverable_recovery_dispersion_sigma_r: 0.08 + credit_bump,
                maturity_years_t: 5.0,
            },
        );
        let fn_gamma = ql_vol::evaluate_fukasawa_neuberger_gamma_skewness_swap_strip(
            &ql_vol::FukasawaNeubergerGammaSkewnessSwapSpec {
                forward_price_f0: spot,
                atm_volatility_sigma0: vol,
                log_moneyness_skew_slope_alpha: -0.18 - credit_bump,
                log_moneyness_curvature_beta: 0.25,
                realized_spot_weighted_variance: 0.042,
                maturity_years_t: 0.50,
                variance_notional_n_var: 100.0,
            },
        );
        let bk_xva = ql_xva::evaluate_burgard_kjaer_semi_replication_fva_cva_dva(
            &ql_xva::BurgardKjaerSemiReplicationXvaSpec {
                expected_positive_exposure_epe: 25.0 + credit_bump * 50.0,
                expected_negative_exposure_ene: 14.0,
                counterparty_hazard_rate_lambda_c: 0.022 + credit_bump,
                counterparty_lgd_c: 0.60,
                bank_hazard_rate_lambda_b: 0.012,
                bank_lgd_b: 0.60,
                bank_funding_shortfall_fraction_gamma_f: 0.65,
                ois_discount_rate_r: r,
                maturity_years_t: 5.0,
            },
        );
        let cd_spark = ql_commodities::evaluate_carmona_durrleman_spark_spread_lower_bound(
            &ql_commodities::CarmonaDurrlemanSparkSpreadSpec {
                electricity_forward_f_e: 62.0 + inflation * 100.0,
                natural_gas_forward_f_g: 7.20,
                heat_rate_mmbtu_per_mwh_h: 7.50,
                variable_om_strike_k_om: 6.50,
                electricity_volatility_sigma_e: 0.48 + credit_bump,
                gas_volatility_sigma_g: 0.42,
                power_gas_correlation_rho: 0.65,
                risk_free_rate_r: r,
                maturity_years_t: 0.75,
            },
        );
        let fx_tarf = ql_fx::evaluate_wystup_lipton_fx_tarf_target_redemption_cap(
            &ql_fx::WystupLiptonFxTarfSpec {
                spot_fx_s0: 1.09 - credit_bump * 0.5,
                tarf_strike_k: 1.06,
                target_redemption_cap_t_cap: 0.25,
                downside_gearing_leverage_l: 2.0,
                total_fixing_dates_m: 12.0,
                domestic_rate_rd: r,
                foreign_rate_rf: 0.030,
                fx_volatility_sigma: 0.10 + credit_bump,
                maturity_years_t: 1.0,
            },
        );
        let bgk_lb = ql_exotics::evaluate_broadie_glasserman_kou_discrete_lookback_option(
            &ql_exotics::BroadieGlassermanKouDiscreteLookbackSpec {
                spot_price_s0: spot,
                observed_running_minimum_m0: spot * 0.92,
                risk_free_rate_r: r,
                dividend_yield_q: 0.015,
                volatility_sigma: vol,
                discrete_monitoring_dates_n: 52.0,
                maturity_years_t: 1.0,
            },
        );
        let nm_ff5 = ql_portfolio::evaluate_novy_marx_fama_french_five_factor_spanning_alpha(
            &ql_portfolio::NovyMarxFamaFrenchSpanningSpec {
                gross_profitability_premium_rmw: 0.042 + credit_bump * 0.2,
                value_premium_hml: 0.038,
                investment_premium_cma: 0.032,
                hml_on_rmw_loading_phi_rmw: 0.22,
                hml_on_cma_loading_phi_cma: 0.55,
                hml_spanning_residual_vol_sigma_e: 0.068,
                rmw_factor_vol_sigma_rmw: 0.085,
                hml_factor_vol_sigma_hml: 0.105,
                rmw_hml_correlation_rho: -0.42,
            },
        );
        let acerbi_srm = ql_portfolio::evaluate_acerbi_tasche_exponential_spectral_risk_measure(
            &ql_portfolio::AcerbiTascheExponentialSpectralRiskSpec {
                portfolio_expected_return_mu: 0.08 - credit_bump,
                portfolio_volatility_sigma: vol,
                return_skewness_gamma1: -0.55,
                return_excess_kurtosis_gamma2: 2.40,
                cara_spectral_risk_aversion_k: 25.0,
                reference_es_confidence_alpha: 0.975,
            },
        );
        let corsi_har = ql_dml::evaluate_corsi_har_realized_volatility_multi_horizon_forecast(
            &ql_dml::CorsiHarRealizedVolatilitySpec {
                har_intercept_c: 0.000_012,
                daily_rv_weight_beta_d: 0.36,
                weekly_rv_weight_beta_w: 0.34,
                monthly_rv_weight_beta_m: 0.25,
                current_daily_rv: 0.000_42 + credit_bump * 0.005,
                current_weekly_rv: 0.000_31,
                current_monthly_rv: 0.000_26,
                realized_quarticity_rq: 0.000_000_45,
                forecast_horizon_days_h: 22.0,
            },
        );
        let bll_nn = ql_models::evaluate_blanchard_lhuillier_lorenzoni_news_noise_kalman_filter(
            &ql_models::BlanchardLhuillierLorenzoniNewsNoiseSpec {
                fundamental_productivity_vol_sigma_a: 0.015,
                exogenous_news_noise_vol_sigma_e: 0.020 + credit_bump * 0.2,
                shannon_channel_capacity_bits_kappa: 1.50,
                observed_macro_news_signal_s: 0.025 + inflation * 0.2,
                consumption_demand_elasticity_gamma_c: 0.85,
                phillips_curve_slope_kappa_pc: 0.18,
            },
        );

        kw_shadow.survey_anchored_forward_term_premium * 100.0
            + kw_shadow.zlb_call_option_wedge_bps * 0.1
            + bs_cb.game_convertible_fair_value * 0.1
            + ds_rmv.rfv_risky_coupon_bond_price
            + ds_rmv.mod_r_restructuring_cds_basis_bps * 0.1
            + fn_gamma.gamma_swap_mark_to_market_npv
            + bk_xva.semi_replication_total_xva_charge
            + cd_spark.carmona_durrleman_spark_call_value
            + fx_tarf.client_tarf_net_present_value * 10.0
            + bgk_lb.bgk_discrete_lookback_call_value * 0.1
            + nm_ff5.combined_value_profitability_sharpe
            + acerbi_srm.exponential_spectral_risk_measure * 10.0
            + corsi_har.cumulative_average_h_day_rv * 1000.0
            + bll_nn.phillips_curve_inflation_impulse * 100.0
    }
    pub fn kim_wright_shadow_brennan_schwartz_cb_duffie_singleton_rmv_fukasawa_gamma_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::kim_wright_shadow_brennan_schwartz_cb_duffie_singleton_rmv_fukasawa_gamma_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn jps_unspanned_macro_kalotay_refunding_hull_white_ntd_derman_sticky_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let jps_macro =
            ql_curves::evaluate_joslin_priebsch_singleton_unspanned_macro_term_structure(
                &ql_curves::JoslinPriebschSingletonUnspannedMacroSpec {
                    yield_curve_level_l: r + 0.012,
                    yield_curve_slope_s: -0.014,
                    yield_curve_curvature_c: 0.008,
                    real_output_growth_g: 0.024 - credit_bump,
                    core_inflation_gap_pi: inflation,
                    macro_on_yields_projection_beta: 0.25,
                    spanned_slope_risk_price_lambda_p: 0.18,
                    unspanned_macro_risk_price_lambda_m: -0.22,
                    q_measure_decay_kappa_q: 0.45,
                    bond_maturity_years_n: 10.0,
                },
            );
        let kf_ref = ql_fixed_income::evaluate_kalotay_fabozzi_callable_bond_refunding_efficiency(
            &ql_fixed_income::KalotayFabozziRefundingEfficiencySpec {
                notional_par_n: 100.0,
                existing_coupon_rate_c_old: 0.055,
                refunding_market_yield_y_ref: r + 0.008,
                call_strike_price_k_call: 101.0,
                refunding_issuance_cost_c_iss: 0.65,
                yield_volatility_sigma_y: 0.22 + credit_bump,
                deferral_option_horizon_t_c: 1.50,
                remaining_maturity_years_t: 10.0,
            },
        );
        let hw_ntd = ql_credit::evaluate_hull_white_nth_to_default_basket_cds_spread(
            &ql_credit::HullWhiteNthToDefaultBasketSpec {
                basket_size_m: 5.0,
                individual_hazard_rate_lambda: 0.02 + credit_bump,
                recovery_rate_rec: 0.40,
                gaussian_copula_correlation_rho: 0.30 + credit_bump,
                risk_free_rate_r: r,
                maturity_years_t: 5.0,
            },
        );
        let derman_reg = ql_vol::evaluate_derman_sticky_smile_regime_delta_adjustment(
            &ql_vol::DermanStickySmileRegimeSpec {
                forward_price_f: spot,
                strike_price_k: 95.0,
                atm_volatility_sigma0: vol,
                log_moneyness_skew_slope_b1: -0.15 - credit_bump,
                log_moneyness_curvature_b2: 0.20,
                risk_free_rate_r: r,
                maturity_years_t: 0.50,
            },
        );
        let hw_wwr = ql_xva::evaluate_hull_white_exponential_hazard_wrong_way_risk_cva(
            &ql_xva::HullWhiteExponentialWwrCvaSpec {
                portfolio_expected_mtm_mu_v: 8.0,
                portfolio_exposure_vol_sigma_v: 12.0 + credit_bump * 50.0,
                baseline_cds_hazard_rate_lambda0: 0.025 + credit_bump,
                wwr_exponential_sensitivity_b: 0.035,
                counterparty_lgd: 0.60,
                ois_discount_rate_r: r,
                maturity_years_t: 4.0,
            },
        );
        let gs_sam = ql_commodities::evaluate_gibson_schwartz_two_factor_futures_samuelson_vol(
            &ql_commodities::GibsonSchwartzSamuelsonFuturesSpec {
                spot_price_s0: 78.0 + inflation * 100.0,
                initial_convenience_yield_delta0: 0.14,
                convenience_yield_mean_reversion_kappa: 1.35,
                risk_neutral_long_run_convenience_alpha: 0.08,
                spot_volatility_sigma_s: 0.36 + credit_bump,
                convenience_yield_volatility_sigma_d: 0.28,
                spot_convenience_correlation_rho: 0.80,
                risk_free_rate_r: r,
                maturity_years_tau: 1.50,
            },
        );
        let quanto_fx = ql_fx::evaluate_reiner_wystup_quanto_fx_correlation_convexity(
            &ql_fx::ReinerWystupQuantoFxSpec {
                foreign_asset_spot_s0: spot,
                strike_price_k: 102.0,
                fixed_quanto_exchange_rate_q_fx: 1.0,
                domestic_rate_rd: r + 0.005,
                foreign_rate_rf: 0.025,
                foreign_dividend_yield_q: 0.015,
                asset_volatility_sigma_s: vol,
                fx_volatility_sigma_x: 0.11 + credit_bump,
                asset_fx_correlation_rho_sx: 0.45,
                maturity_years_t: 1.0,
            },
        );
        let tw_asian = ql_exotics::evaluate_turnbull_wakeman_edgeworth_arithmetic_asian_option(
            &ql_exotics::TurnbullWakemanArithmeticAsianSpec {
                spot_price_s0: spot,
                strike_price_k: 100.0,
                risk_free_rate_r: r,
                dividend_yield_q: 0.015,
                volatility_sigma: vol,
                maturity_years_t: 1.0,
            },
        );
        let amp_vme = ql_portfolio::evaluate_asness_moskowitz_pedersen_value_momentum_everywhere(
            &ql_portfolio::AsnessMoskowitzPedersenVmeSpec {
                value_expected_excess_return_mu_v: 0.045 - credit_bump,
                momentum_expected_excess_return_mu_m: 0.062,
                value_volatility_sigma_v: 0.10 + credit_bump,
                momentum_volatility_sigma_m: 0.12,
                value_momentum_correlation_rho_vm: -0.52,
                tsmom_lookback_autocovariance_gamma: 0.18,
            },
        );
        let gp_aim = ql_portfolio::evaluate_garleanu_pedersen_dynamic_aim_portfolio_execution(
            &ql_portfolio::GarleanuPedersenAimPortfolioSpec {
                current_position_x_prev: 0.40,
                expected_alpha_return_f: 0.035 - credit_bump,
                alpha_mean_reversion_speed_phi: 0.25,
                return_variance_sigma2: 0.04,
                risk_aversion_gamma: 2.0,
                proportional_tcost_lambda: 1.50 + credit_bump * 10.0,
                discount_rate_rho_d: r,
            },
        );
        let bn_icp2 = ql_dml::evaluate_bai_ng_approximate_factor_icp2_diffusion_index(
            &ql_dml::BaiNgApproximateFactorIcp2Spec {
                cross_section_dimension_n: 120.0,
                time_series_dimension_t: 240.0,
                candidate_factor_count_k: 4.0,
                total_panel_variance_sigma_x2: 1.0 + credit_bump * 5.0,
                explained_variance_fraction_r2_k: 0.58,
                diffusion_forecast_beta_f: 0.35,
                factor_shock_signal_s_f: 1.40,
            },
        );
        let bgg_acc = ql_models::evaluate_bernanke_gertler_gilchrist_financial_accelerator(
            &ql_models::BernankeGertlerGilchristAcceleratorSpec {
                capital_asset_value_qk: 200.0,
                entrepreneur_net_worth_n: 80.0 - credit_bump * 500.0,
                csv_auditing_cost_fraction_mu: 0.12,
                efp_leverage_elasticity_nu: 0.08,
                risk_free_real_rate_r: r - inflation,
                unexpected_asset_price_shock_dq: 0.03,
            },
        );

        jps_macro.total_expected_bond_excess_return * 100.0
            + kf_ref.kalotay_refunding_efficiency_ratio * 10.0
            + hw_ntd.first_to_default_fair_spread_bps * 0.01
            + derman_reg.sticky_moneyness_delta * 10.0
            + hw_wwr.wrong_way_risk_adjusted_cva
            + gs_sam.gibson_schwartz_futures_price * 0.1
            + quanto_fx.quanto_call_domestic_value * 0.1
            + tw_asian.turnbull_wakeman_arithmetic_call_value * 0.1
            + amp_vme.combined_vme_sharpe_ratio
            + gp_aim.optimal_next_period_holding_x * 10.0
            + bn_icp2.bai_ng_pc_p2_criterion
            + bgg_acc.required_expected_return_on_capital * 100.0
    }
    pub fn jps_unspanned_macro_kalotay_refunding_hull_white_ntd_derman_sticky_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::jps_unspanned_macro_kalotay_refunding_hull_white_ntd_derman_sticky_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn lyashenko_fmm_caplet_tuckman_cpi_seasonality_brigo_alfonsi_cir_fouque_sv_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let lm_cap = ql_curves::evaluate_lyashenko_mercurio_fmm_in_arrears_caplet_convexity(
            &ql_curves::LyashenkoMercurioFmmInArrearsCapletSpec {
                notional_n: 1_000.0,
                forward_rfr_rate_f0: r + 0.012,
                caplet_strike_k: 0.040,
                fixing_start_years_t0: 0.50,
                accrual_fraction_tau: 0.25,
                forward_vol_sigma_f: 0.24 + credit_bump,
                ois_discount_rate_r: r,
            },
        );
        let cpi_seas = ql_fixed_income::evaluate_tuckman_cpi_inflation_swap_seasonality_carry(
            &ql_fixed_income::TuckmanCpiInflationSwapSeasonalitySpec {
                notional_n: 100.0,
                nominal_treasury_yield_y_nom: r + 0.013,
                tips_real_yield_r_real: 0.019,
                inflation_risk_premium_irp: 0.0025 + credit_bump * 0.2,
                tips_liquidity_discount_liq: 0.0015,
                monthly_seasonal_cpi_factor_s_m: 0.0020 + inflation * 0.05,
                swap_maturity_years_t: 5.0,
            },
        );
        let ba_cir = ql_credit::evaluate_brigo_alfonsi_shifted_cir_stochastic_intensity_cds(
            &ql_credit::BrigoAlfonsiShiftedCirStochasticIntensitySpec {
                initial_intensity_y0: 0.022 + credit_bump,
                mean_reversion_speed_kappa: 0.45,
                long_run_intensity_theta: 0.028 + credit_bump,
                intensity_volatility_sigma: 0.14,
                deterministic_shift_psi: 0.004,
                rates_credit_correlation_rho: -0.35,
                short_rate_volatility_sigma_r: 0.012,
                risk_free_rate_r: r,
                recovery_rate_rec: 0.40,
                maturity_years_t: 5.0,
            },
        );
        let fpss_sv = ql_vol::evaluate_fouque_papanicolaou_sircar_multiscale_sv_smile(
            &ql_vol::FouquePapanicolaouSircarMultiscaleSvSpec {
                spot_price_s0: spot,
                strike_price_k: 95.0,
                risk_free_rate_r: r,
                effective_volatility_sigma_bar: vol,
                fast_skew_parameter_v3_eps: -0.0012 - credit_bump * 0.05,
                fast_convexity_parameter_v2_eps: 0.0018,
                slow_skew_parameter_v1_delta: -0.0015,
                slow_level_parameter_v0_delta: 0.0010,
                maturity_years_t: 0.75,
            },
        );
        let ga_ftd = ql_xva::evaluate_gregory_albanese_bilateral_cva_dva_first_to_default_survival(
            &ql_xva::GregoryAlbaneseBilateralFtdCvaDvaSpec {
                expected_positive_exposure_epe: 15.0,
                expected_negative_exposure_ene: 10.0,
                counterparty_hazard_rate_lambda_c: 0.030 + credit_bump,
                own_bank_hazard_rate_lambda_b: 0.018 + credit_bump * 0.5,
                counterparty_lgd_c: 0.60,
                own_bank_lgd_b: 0.60,
                ois_discount_rate_r: r,
                maturity_years_t: 5.0,
            },
        );
        let ew_vpp = ql_commodities::evaluate_eydeland_wolyniec_virtual_power_plant_heat_rate_strip(
            &ql_commodities::EydelandWolyniecVppHeatRateStripSpec {
                power_forward_price_f_p: 68.0 + inflation * 50.0,
                gas_forward_price_f_g: 7.50,
                plant_heat_rate_h: 7.80,
                variable_om_cost_v_om: 3.50,
                startup_cost_per_mwh_c_start: 2.20,
                power_volatility_sigma_p: 0.48 + credit_bump,
                gas_volatility_sigma_g: 0.36,
                power_gas_correlation_rho: 0.72,
                risk_free_rate_r: r,
                maturity_years_t: 0.75,
            },
        );
        let fx_corr = ql_fx::evaluate_wystup_fx_corridor_accrual_range_note(
            &ql_fx::WystupFxCorridorAccrualRangeNoteSpec {
                notional_coupon_max: 100.0,
                spot_fx_s0: 1.10,
                lower_corridor_barrier_l: 1.04,
                upper_corridor_barrier_u: 1.18,
                domestic_rate_rd: r + 0.005,
                foreign_rate_rf: 0.030,
                atm_volatility_sigma: 0.095 + credit_bump,
                log_moneyness_skew_slope_xi: -0.12,
                maturity_years_t: 1.0,
            },
        );
        let rr_do = ql_exotics::evaluate_rubinstein_reiner_down_and_out_call_with_rebate(
            &ql_exotics::RubinsteinReinerDownAndOutCallRebateSpec {
                spot_price_s0: spot,
                strike_price_k: 100.0,
                lower_barrier_h: 90.0,
                cash_rebate_at_hit_r_rebate: 3.0,
                risk_free_rate_r: r,
                dividend_yield_q: 0.02,
                volatility_sigma: vol,
                maturity_years_t: 1.0,
            },
        );
        let lns_gls = ql_portfolio::evaluate_lewellen_nagel_shanken_gls_cross_sectional_r2(
            &ql_portfolio::LewellenNagelShankenGlsCrossSectionalSpec {
                factor_tangency_sharpe_sq_theta_f2: 0.085,
                residual_alpha_quadratic_form_q_alpha: 0.140 + credit_bump,
                cross_sectional_ols_r2: 0.78,
                factor_risk_premium_lambda: 0.0065,
                factor_variance_sigma_f2: 0.0022,
                sample_length_t: 240.0,
                test_asset_count_n: 25.0,
                factor_count_k: 3.0,
            },
        );
        let bc_exp = ql_portfolio::evaluate_bellini_cont_expectile_evar_influence_sensitivity(
            &ql_portfolio::BelliniContExpectileRiskMeasureSpec {
                loss_mean_mu: 0.50 + credit_bump * 10.0,
                loss_volatility_sigma: 2.20,
                tail_asymmetry_tau: 0.975,
                contamination_loss_shock_z: 8.50,
                contamination_weight_eps: 0.02,
            },
        );
        let bns_rq = ql_dml::evaluate_barndorff_nielsen_shephard_realized_quarticity_iv_ci(
            &ql_dml::BarndorffNielsenShephardRealizedQuarticitySpec {
                realized_variance_rv: 0.032 + credit_bump,
                realized_quarticity_rq: 0.0014,
                intraday_sampling_frequency_m: 78.0,
                first_order_autocovariance_gamma1: -0.0008,
                normal_critical_z_alpha: 1.96,
            },
        );
        let km_cyc = ql_models::evaluate_kiyotaki_moore_collateral_credit_cycle_multiplier(
            &ql_models::KiyotakiMooreCollateralCycleSpec {
                land_asset_price_q: 100.0 - credit_bump * 100.0,
                expected_next_land_price_q_next: 101.0,
                gross_interest_rate_r_gross: 1.0 + r,
                farmer_productivity_a: 6.0,
                existing_land_holding_k_prev: 10.0,
                inherited_debt_b_prev: 880.0,
                intertemporal_price_elasticity_eta: 0.02,
            },
        );

        lm_cap.backward_looking_in_arrears_caplet_npv
            + cpi_seas.zciis_seasonal_mark_to_market_npv
            + ba_cir.correlated_ssrd_cds_fair_spread_bps * 0.01
            + fpss_sv.multiscale_sv_call_option_price * 0.1
            + ga_ftd.net_bilateral_bcva
            + ew_vpp.vpp_startup_adjusted_tolling_value * 0.1
            + fx_corr.smile_adjusted_range_note_pv * 0.1
            + rr_do.total_down_and_out_call_with_rebate * 0.1
            + lns_gls.gls_cross_sectional_r2 * 10.0
            + bc_exp.contaminated_robust_expectile
            + bns_rq.log_transformed_iv_upper_bound * 100.0
            + km_cyc.dynamic_credit_cycle_amplification_multiplier
    }
    pub fn lyashenko_fmm_caplet_tuckman_cpi_seasonality_brigo_alfonsi_cir_fouque_sv_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::lyashenko_fmm_caplet_tuckman_cpi_seasonality_brigo_alfonsi_cir_fouque_sv_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn jsz_canonical_gdtsm_tsiveriotis_fernandes_cb_laurent_gregory_cdo_broadie_jain_varswap_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let jsz_gdtsm = ql_curves::evaluate_joslin_singleton_zhu_canonical_gdtsm_term_premium(
            &ql_curves::JoslinSingletonZhuGdtsmSpec {
                risk_neutral_long_run_mean_r_inf_q: r + 0.015,
                physical_long_run_mean_r_inf_p: 0.032 + inflation * 0.1,
                risk_neutral_decay_speeds_kappa_q: [0.06, 0.45, 1.20],
                physical_decay_speeds_kappa_p: [0.18, 0.65, 1.45],
                canonical_factor_states_x: [0.015 + credit_bump, 0.008, 0.012],
                factor_volatilities_sigma: [0.0065, 0.0080, 0.0095],
                bond_maturity_years_tau: 10.0,
            },
        );
        let tf_cb = ql_fixed_income::evaluate_tsiveriotis_fernandes_convertible_bond_credit_split(
            &ql_fixed_income::TsiveriotisFernandesConvertibleSpec {
                spot_price_s0: spot,
                conversion_ratio_gamma: 1.0,
                par_value: 100.0,
                coupon_rate_c: 0.035,
                risk_free_rate_r: r,
                credit_spread_sc: 0.025 + credit_bump,
                dividend_yield_q: 0.015,
                equity_volatility_sigma: vol,
                call_price_k: 112.0,
                maturity_years_t: 2.0,
            },
        );
        let lg_cdo = ql_credit::evaluate_laurent_gregory_fft_recursion_synthetic_cdo_tranche(
            &ql_credit::LaurentGregoryRecursiveCdoSpec {
                attachment_point_ka: 0.03,
                detachment_point_kd: 0.07,
                recovery_rate_rec: 0.40,
                tier_hazard_rates_lambda: [
                    0.008 + credit_bump,
                    0.020 + credit_bump,
                    0.045 + credit_bump,
                ],
                tier_factor_correlations_rho: [0.25, 0.35, 0.45],
                risk_free_rate_r: r,
                maturity_years_t: 5.0,
            },
        );
        let bj_vs = ql_vol::evaluate_broadie_jain_discrete_sampling_jump_variance_swap(
            &ql_vol::BroadieJainVarianceSwapSpec {
                diffusive_volatility_sigma: vol,
                jump_intensity_lambda_j: 0.60 + credit_bump * 5.0,
                mean_log_jump_mu_j: -0.08,
                std_log_jump_delta_j: 0.12,
                risk_free_rate_r: r,
                dividend_yield_q: 0.015,
                discrete_sampling_periods_n: 52.0,
                maturity_years_t: 1.0,
            },
        );
        let ac_kva = ql_xva::evaluate_albanese_crepey_sa_ccr_kadd_capital_xva(
            &ql_xva::AlbaneseCrepeySaCcrKvaSpec {
                trade_notional: 1_000.0,
                current_mtm_value_v0: 8.0 + credit_bump * 50.0,
                collateral_balance_c0: 12.0,
                counterparty_risk_weight_w: 0.50,
                capital_hurdle_rate_h: 0.10,
                ois_discount_rate_r: r,
                joint_hazard_rate_lambda: 0.025 + credit_bump,
                maturity_years_t: 5.0,
            },
        );
        let rss_stor =
            ql_commodities::evaluate_routledge_seppi_spatt_equilibrium_storage_forward_curve(
                &ql_commodities::RoutledgeSeppiSpattStorageSpec {
                    spot_price_s0: 78.0 + inflation * 50.0,
                    physical_inventory_buffer_i0: 0.12,
                    net_demand_shock_x0: 0.18 + credit_bump,
                    demand_mean_reversion_kappa_x: 1.40,
                    demand_shock_volatility_sigma_x: 0.26,
                    storage_cost_rate_cs: 0.035,
                    risk_free_rate_r: r,
                    forward_maturity_years_tau: 0.75,
                },
            );
        let dtv_cip = ql_fx::evaluate_du_tepper_verdelhan_cip_treasury_basis_arb(
            &ql_fx::DuTepperVerdelhanCipBasisSpec {
                spot_fx_s0: 1.0800,
                outright_forward_fx_f0: 1.1015,
                domestic_usd_ois_rate_rd: r + 0.01,
                foreign_ois_rate_rf: 0.0310,
                domestic_ust_yield: r + 0.0085,
                foreign_gov_yield: 0.0325,
                dealer_slr_balance_sheet_cost: 0.0018 + credit_bump * 0.2,
                dealer_funding_spread_delta_s: 0.0012,
                maturity_years_tau: 1.0,
            },
        );
        let wc_cliq = ql_exotics::evaluate_wilmott_carr_globally_floored_locally_capped_cliquet(
            &ql_exotics::WilmottCarrCliquetSpec {
                notional_n: 100.0,
                local_return_floor_f_loc: 0.00,
                local_return_cap_c_loc: 0.08,
                global_cumulative_floor_f_glob: 0.10,
                risk_free_rate_r: r,
                dividend_yield_q: 0.015,
                forward_atm_volatility_sigma: vol,
                forward_skew_slope_eta: -0.25 - credit_bump,
                maturity_years_t: 2.0,
            },
        );
        let bsv_ppp = ql_portfolio::evaluate_brandt_santa_clara_valkanov_crra_characteristic_tilt(
            &ql_portfolio::BrandtSantaClaraValkanovCharacteristicTiltSpec {
                benchmark_expected_return_mu_b: 0.068 - credit_bump,
                benchmark_volatility_sigma_b: vol,
                value_characteristic_premium_mu_v: 0.042,
                momentum_characteristic_premium_mu_m: 0.058,
                value_characteristic_vol_sigma_v: 0.115 + credit_bump,
                momentum_characteristic_vol_sigma_m: 0.145,
                characteristic_correlation_rho_vm: -0.35,
                relative_risk_aversion_gamma: 5.0,
            },
        );
        let aj_evar = ql_portfolio::evaluate_ahmadi_javid_follmer_schied_entropic_var_evar(
            &ql_portfolio::AhmadiJavidEntropicVarSpec {
                mean_diffusive_loss_mu: 0.25 + credit_bump * 5.0,
                diffusive_loss_volatility_sigma: 1.50,
                jump_loss_intensity_lambda: 0.15 + credit_bump,
                mean_jump_loss_mu_j: 2.20,
                jump_loss_volatility_delta_j: 0.85,
                tail_significance_alpha: 0.025,
            },
        );
        let ek_bekk = ql_dml::evaluate_engle_kroner_bekk_bivariate_garch_covariance(
            &ql_dml::EngleKronerBekkGarchSpec {
                cholesky_intercept_c: [0.04 + credit_bump, 0.015, 0.035],
                arch_spillover_matrix_a: [0.28, 0.08, 0.06, 0.25],
                garch_persistence_diag_b: [0.92, 0.90],
                lagged_innovations_eps: [-0.025, -0.018],
                lagged_covariance_h: [0.032, 0.018, 0.028],
            },
        );
        let gab_dis = ql_models::evaluate_gabaix_variable_rare_disaster_resilience_equity_puzzle(
            &ql_models::GabaixVariableRareDisasterSpec {
                risk_aversion_gamma: 4.0,
                time_preference_rho: 0.035,
                normal_consumption_growth_gc: 0.020,
                consumption_volatility_sigma_c: 0.018,
                current_disaster_probability_pt: 0.022 + credit_bump * 0.5,
                baseline_disaster_probability_p_star: 0.017,
                consumption_disaster_recovery_bc: 0.72,
                dividend_disaster_recovery_fd: 0.55,
                resilience_mean_reversion_phi_h: 0.18,
            },
        );

        jsz_gdtsm.canonical_yield_term_premium * 100.0
            + tf_cb.convertible_bond_value * 0.1
            + lg_cdo.fair_tranche_running_spread_bps * 0.01
            + bj_vs.convexity_adjusted_vol_swap_strike * 10.0
            + ac_kva.lifetime_sa_ccr_kva
            + rss_stor.equilibrium_forward_price * 0.1
            + dtv_cip.net_actionable_cip_arbitrage_alpha_bps * 0.1
            + wc_cliq.total_cliquet_present_value * 0.1
            + bsv_ppp.crra_certainty_equivalent_return * 100.0
            + aj_evar.jump_diffusion_entropic_var
            + ek_bekk.conditional_correlation_rho12 * 10.0
            + gab_dis.equilibrium_price_dividend_ratio
    }
    pub fn jsz_canonical_gdtsm_tsiveriotis_fernandes_cb_laurent_gregory_cdo_broadie_jain_varswap_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::jsz_canonical_gdtsm_tsiveriotis_fernandes_cb_laurent_gregory_cdo_broadie_jain_varswap_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn bianchetti_two_curve_quanto_bdt_callable_bond_schonbucher_cds_swaption_bates_svj_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let bian_q = ql_curves::evaluate_bianchetti_two_curve_forward_measure_quanto_convexity(
            &ql_curves::BianchettiTwoCurveForwardQuantoSpec {
                notional_n: 1_000.0,
                projection_forward_rate_f0: r + 0.012,
                tenor_basis_spread_s0: 0.0035 + credit_bump * 0.5,
                caplet_strike_k: 0.042,
                fixing_expiry_years_t1: 2.0,
                accrual_fraction_tau: 0.50,
                forward_rate_vol_sigma_f: 0.25 + credit_bump,
                basis_spread_vol_sigma_s: 0.35,
                forward_basis_correlation_rho: 0.65,
                ois_discount_rate_r: r,
            },
        );
        let bdt_cb = ql_fixed_income::evaluate_black_derman_toy_lognormal_short_rate_callable_bond(
            &ql_fixed_income::BlackDermanToyCallableBondSpec {
                par_value: 100.0,
                coupon_rate_c: 0.055,
                initial_short_rate_r0: r,
                term_slope_s: 0.002,
                short_rate_log_vol_sigma: 0.22 + credit_bump,
                option_adjusted_spread_oas: 0.006 + credit_bump,
                call_price_k: 101.0,
                maturity_years_t: 4.0,
            },
        );
        let sj_swp = ql_credit::evaluate_schonbucher_jamshidian_survival_measure_payer_cds_swaption(
            &ql_credit::SchonbucherJamshidianCdsSwaptionSpec {
                notional_n: 1_000.0,
                short_term_hazard_rate_lambda0: 0.018 + credit_bump,
                forward_hazard_rate_lambda_fwd: 0.022 + credit_bump,
                strike_spread_k: 0.012,
                spread_volatility_sigma_s: 0.45,
                recovery_rate_rec: 0.40,
                risk_free_rate_r: r,
                option_expiry_years_ta: 1.0,
                cds_maturity_years_tb: 6.0,
            },
        );
        let bates_svj = ql_vol::evaluate_bates_svj_stochastic_vol_jump_characteristic_smile(
            &ql_vol::BatesSvjSmileSpec {
                spot_price_s0: spot,
                strike_price_k: 93.0,
                risk_free_rate_r: r,
                initial_variance_v0: vol * vol,
                long_run_variance_theta: 0.045,
                mean_reversion_kappa: 1.80,
                vol_of_vol_xi: 0.38,
                spot_vol_correlation_rho: -0.65,
                jump_intensity_lambda_j: 0.35 + credit_bump * 5.0,
                mean_log_jump_mu_j: -0.07,
                std_log_jump_delta_j: 0.11,
                maturity_years_t: 0.75,
            },
        );
        let bp_ccp = ql_xva::evaluate_brigo_pallavicini_ccp_default_fund_cva_mva(
            &ql_xva::BrigoPallaviciniCcpXvaSpec {
                portfolio_mtm_volatility_sigma_v: 45.0,
                margin_period_of_risk_years: 10.0 / 252.0,
                im_confidence_alpha: 0.99,
                im_funding_spread_s_im: 0.0085 + credit_bump * 0.5,
                clearing_member_hazard_lambda_cm: 0.015 + credit_bump,
                default_fund_scaling_theta_df: 0.18,
                default_fund_mutualization_spread_s_df: 0.025,
                ois_discount_rate_r: r,
                maturity_years_t: 5.0,
            },
        );
        let dmt_crk =
            ql_commodities::evaluate_dempster_medova_tang_cointegrated_crack_spread_option(
                &ql_commodities::DempsterMedovaTangCrackSpreadSpec {
                    refined_product_forward_f1: 96.0 + inflation * 50.0,
                    crude_feedstock_forward_f2: 78.0,
                    refining_strike_k: 14.0,
                    product_volatility_sigma1: 0.34 + credit_bump,
                    crude_volatility_sigma2: 0.30,
                    product_crude_correlation_rho: 0.82,
                    cointegration_reversion_speed_kappa: 1.50,
                    risk_free_rate_r: r,
                    maturity_years_t: 1.5,
                },
            );
        let pit_prdc =
            ql_fx::evaluate_piterbarg_fx_power_reverse_dual_currency_prdc_bermudan_redemption(
                &ql_fx::PiterbargPrdcBermudanSpec {
                    notional_n: 1_000.0,
                    spot_fx_s0: 105.0,
                    foreign_coupon_gearing_gf: 0.10,
                    domestic_funding_deduction_gd: 0.06,
                    domestic_rate_rd: r * 0.5,
                    foreign_rate_rf: 0.045,
                    fx_volatility_sigma_fx: 0.14 + credit_bump,
                    domestic_rate_vol_sigma_d: 0.012,
                    domestic_fx_correlation_rho: 0.45,
                    target_redemption_cap_c_target: 0.12,
                    maturity_years_t: 4.0,
                },
            );
        let bgk_bar =
            ql_exotics::evaluate_broadie_glasserman_kou_discrete_barrier_continuity_correction(
                &ql_exotics::BroadieGlassermanKouDiscreteBarrierSpec {
                    spot_price_s0: spot,
                    strike_price_k: 100.0,
                    contractual_down_barrier_h: 91.0,
                    discrete_monitoring_dates_m: 52.0,
                    risk_free_rate_r: r,
                    dividend_yield_q: 0.02,
                    volatility_sigma: vol,
                    maturity_years_t: 1.0,
                },
            );
        let ck_apt = ql_portfolio::evaluate_connor_korajczyk_asymptotic_pca_apt_pricing_error(
            &ql_portfolio::ConnorKorajczykAptSpec {
                asset_expected_excess_return_mu: 0.088,
                asset_pca_factor_betas: [1.15, 0.45],
                pca_factor_risk_premia_lambda: [0.055 - credit_bump, 0.032],
                pca_factor_variances: [0.025, 0.014],
                idiosyncratic_residual_variance_sigma_e2: 0.036,
                cross_sectional_asset_count_n: 250.0,
                time_series_sample_length_t: 180.0,
            },
        );
        let afs_exec =
            ql_portfolio::evaluate_alfonsi_fruth_schied_bucket_transient_impact_execution(
                &ql_portfolio::AlfonsiFruthSchiedExecutionSpec {
                    parent_order_size_x0: 100.0,
                    discrete_intervals_n: 10.0,
                    lob_resilience_speed_rho: 2.50,
                    transient_impact_coeff_eta: 0.04 + credit_bump,
                    permanent_impact_coeff_gamma: 0.01,
                    asset_volatility_sigma: vol,
                    inventory_risk_aversion_lambda: 0.05,
                    horizon_t: 1.0,
                },
            );
        let ham_ms = ql_dml::evaluate_hamilton_markov_switching_regime_filter_step(
            &ql_dml::HamiltonMarkovSwitchingSpec {
                observed_realization_yt: -0.018 - credit_bump,
                expansion_mean_mu1: 0.008,
                recession_mean_mu2: -0.022,
                expansion_volatility_sigma1: 0.012,
                recession_volatility_sigma2: 0.028,
                stay_expansion_prob_p11: 0.95,
                stay_recession_prob_p22: 0.85,
                prior_expansion_prob_xi1: 0.80,
            },
        );
        let by_lrr = ql_models::evaluate_bansal_yaron_long_run_risk_stochastic_vol_equity_premium(
            &ql_models::BansalYaronLongRunRiskSpec {
                risk_aversion_gamma: 7.5,
                eis_psi: 1.5,
                growth_persistence_rho_x: 0.975,
                growth_shock_scale_phi_e: 0.044,
                volatility_persistence_nu: 0.985,
                vol_of_vol_sigma_w: 0.00025,
                current_consumption_vol_sigma_t: 0.027 + credit_bump * 0.5,
                dividend_leverage_phi_d: 3.0,
                campbell_shiller_kappa1: 0.99,
            },
        );

        bian_q.bianchetti_quanto_adjusted_caplet_pv
            + bdt_cb.bdt_callable_bond_price * 0.1
            + sj_swp.full_non_knockout_swaption_pv * 0.1
            + bates_svj.bates_svj_call_option_price * 0.1
            + bp_ccp.total_ccp_clearing_xva
            + dmt_crk.cointegrated_crack_spread_option_price * 0.1
            + pit_prdc.tarn_capped_prdc_present_value * 0.1
            + bgk_bar.bgk_discrete_down_and_out_call_price * 0.1
            + ck_apt.connor_korajczyk_wald_statistic
            + afs_exec.optimal_afs_execution_cost * 0.1
            + ham_ms.next_step_conditional_forecast * 100.0
            + by_lrr.conditional_equity_risk_premium * 100.0
    }
    pub fn bianchetti_two_curve_quanto_bdt_callable_bond_schonbucher_cds_swaption_bates_svj_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::bianchetti_two_curve_quanto_bdt_callable_bond_schonbucher_cds_swaption_bates_svj_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
}
