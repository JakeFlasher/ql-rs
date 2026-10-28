impl DeskWorkstation {
    pub fn brigo_diff_swap_callable_muni_bkm_skew_break_cva_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let dswap = ql_curves::evaluate_brigo_differential_swap_quanto_fra(
            &ql_curves::BrigoDifferentialSwapQuantoFraSpec {
                domestic_ois_rate_rd: r,
                domestic_forward_rate_ld: r + 0.003,
                foreign_forward_rate_lf: 0.032 + credit_bump * 0.5,
                foreign_rate_vol_sigma_lf: vol,
                fx_spot_vol_sigma_fx: 0.12,
                rate_fx_correlation_rho: -0.45,
                reset_time_years_t1: 2.0,
                accrual_fraction_tau: 0.50,
            },
        );
        let muni = ql_fixed_income::evaluate_fabozzi_callable_muni_ytw_refunding(
            &ql_fixed_income::FabozziCallableMuniYtwRefundingSpec {
                tax_exempt_coupon_rate_c: 0.050,
                muni_mmd_benchmark_yield_ym: r * 0.78 + credit_bump * 0.5,
                treasury_yield_y_ust: r + 0.008,
                statutory_marginal_tax_rate_tau: 0.37,
                call_protection_years_tc: 5.0,
                final_maturity_years_t: 10.0,
                call_price_par: 100.0,
                muni_yield_volatility_sigma: 0.18 + credit_bump,
            },
        );
        let step_cb = ql_credit::evaluate_bielecki_rating_step_up_coupon_bond(
            &ql_credit::BieleckiRatingStepUpCouponBondSpec {
                base_coupon_rate_c0: 0.045,
                downgrade_step_up_spread_dc: 0.0125,
                ig_to_hy_downgrade_intensity_lambda_down: 0.08 + credit_bump * 2.0,
                hy_to_ig_upgrade_intensity_lambda_up: 0.03,
                ig_default_hazard_rate_lambda_d_ig: 0.005 + credit_bump * 0.5,
                hy_default_hazard_rate_lambda_d_hy: 0.035 + credit_bump,
                recovery_rate_r: 0.40,
                ois_discount_rate_r: r,
                maturity_years_t: 5.0,
            },
        );
        let bkm = ql_vol::evaluate_bakshi_kapadia_madan_moment_strip(
            &ql_vol::BakshiKapadiaMadanMomentStripSpec {
                spot_price_s0: spot,
                atm_implied_vol_sigma0: vol,
                smile_skew_slope_beta: -0.25 - credit_bump * 2.0,
                smile_curvature_gamma: 0.40,
                risk_free_rate_r: r,
                dividend_yield_q: 0.015,
                maturity_years_t: 0.25,
            },
        );
        let brk_cva = ql_xva::evaluate_gregory_break_clause_extinguishable_cva(
            &ql_xva::GregoryBreakClauseExtinguishableCvaSpec {
                unmitigated_swap_epe_profile: [18.0, 32.0, 45.0],
                break_clause_date_years_tb: 2.0,
                final_maturity_years_t: 5.0,
                counterparty_hazard_rate_lambda: 0.025 + credit_bump,
                break_execution_probability_p_exec: 0.85,
                break_settlement_slippage_fraction: 0.08,
                recovery_rate_r: 0.40,
                ois_discount_rate_r: r,
            },
        );
        let pwr = ql_commodities::evaluate_bessembinder_lemmon_power_forward_premium(
            &ql_commodities::BessembinderLemmonPowerForwardPremiumSpec {
                baseline_marginal_fuel_cost_c0: 28.0 + inflation * 50.0,
                expected_load_to_capacity_ratio_u: 0.84,
                load_shock_volatility_sigma_u: 0.12 + credit_bump,
                supply_stack_convexity_exponent_gamma: 4.5,
                peaking_merit_slope_alpha: 65.0,
                producer_variance_aversion_a_var: 0.015,
                retailer_spike_skew_preference_b_skew: 0.0045,
            },
        );
        let fader =
            ql_fx::evaluate_wystup_fx_fader_range_accrual(&ql_fx::WystupFxFaderRangeAccrualSpec {
                spot_fx_s0: 1.085 - credit_bump * 0.5,
                strike_fx_k: 1.080,
                accrual_corridor_lower_l: 1.040,
                accrual_corridor_upper_u: 1.130,
                domestic_rate_rd: r + 0.005,
                foreign_rate_rf: 0.030,
                volatility_sigma: 0.095 + credit_bump,
                maturity_years_t: 1.0,
            });
        let ext_opt = ql_exotics::evaluate_longstaff_extendible_option(
            &ql_exotics::LongstaffExtendibleOptionSpec {
                spot_price_s0: spot,
                initial_strike_k1: 102.0,
                extended_strike_k2: 105.0,
                initial_maturity_t1: 0.50,
                extended_maturity_t2: 1.25,
                holder_extension_fee_a: 1.50,
                risk_free_rate_r: r,
                dividend_yield_q: 0.015,
                volatility_sigma: vol,
            },
        );
        let kz = ql_portfolio::evaluate_kan_zhou_three_fund_combine(
            &ql_portfolio::KanZhouThreeFundCombineSpec {
                sample_sharpe_squared_theta2: 0.28 + credit_bump,
                gmv_sharpe_squared_theta_g2: 0.12,
                equal_weight_sharpe_squared_theta_ew2: 0.16,
                number_of_assets_n: 25.0,
                sample_observations_t: 120.0,
                risk_aversion_gamma: 3.0,
            },
        );
        let rbsa = ql_portfolio::evaluate_sharpe_return_based_style_analysis(
            &ql_portfolio::SharpeReturnBasedStyleAnalysisSpec {
                fund_mean_return_mu_p: 0.105 - credit_bump,
                fund_return_variance_var_p: 0.032,
                style_benchmark_means: [0.095, 0.075, 0.045],
                style_benchmark_variances: [0.040, 0.028, 0.010],
                fund_style_covariances: [0.024, 0.011, -0.002],
            },
        );
        let dm_hln = ql_dml::evaluate_diebold_mariano_hln_forecast_test(
            &ql_dml::DieboldMarianoHlnForecastTestSpec {
                model1_mse_loss_l1: 0.025 + credit_bump * 0.2,
                model2_mse_loss_l2: 0.036,
                forecast_error_correlation_rho12: 0.45,
                loss_differential_autocov_lag1: 0.0004,
                forecast_horizon_steps_h: 3.0,
                evaluation_sample_size_t: 80.0,
            },
        );
        let lw_rstar = ql_models::evaluate_laubach_williams_natural_rate_r_star(
            &ql_models::LaubachWilliamsNaturalRateRStarSpec {
                prior_trend_growth_g0: 0.018,
                prior_other_factor_z0: -0.004 - credit_bump * 0.2,
                nominal_policy_rate_i: r + 0.015,
                expected_inflation_pi_e: inflation,
                realized_core_inflation_pi: inflation + 0.004,
                is_curve_surprise_dy: 0.006,
                is_rate_sensitivity_a_r: 0.09,
                phillips_slope_b_y: 0.15,
                signal_to_noise_ratio_lambda_z: 0.042,
            },
        );

        dswap.domestic_discounted_diff_swaplet_pv * 0.1
            + muni.callable_muni_market_price * 0.01
            + step_cb.step_up_covenanted_bond_value * 0.01
            + bkm.cboe_skew_index_level * 0.01
            + brk_cva.break_clause_mitigated_cva
            + pwr.equilibrium_power_forward_price * 0.01
            + fader.fade_in_call_value * 10.0
            + ext_opt.writer_extendible_call_value * 0.1
            + kz.three_fund_expected_out_of_sample_utility * 10.0
            + rbsa.active_information_ratio
            + dm_hln.hln_corrected_dm_statistic * 0.1
            + lw_rstar.taylor_rule_implied_nominal_rate * 10.0
    }
    pub fn brigo_diff_swap_callable_muni_bkm_skew_break_cva_live_metric(&self) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::brigo_diff_swap_callable_muni_bkm_skew_break_cva_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn andersen_sofr_fut_hayre_mbs_pedersen_cdx_dupire_lv_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let sofr_fut = ql_curves::evaluate_andersen_sofr_futures_fra_convexity(
            &ql_curves::AndersenSofrFuturesFraConvexitySpec {
                unadjusted_fra_forward_rate_f0: r + 0.005,
                short_rate_volatility_sigma_r: 0.0115 + credit_bump * 0.2,
                hull_white_mean_reversion_kappa: 0.06,
                accrual_start_years_t1: 3.0,
                accrual_fraction_tau: 0.25,
                contract_notional_mm: 10.0,
            },
        );
        let mbs_prep = ql_fixed_income::evaluate_hayre_richard_roll_mbs_prepayment(
            &ql_fixed_income::HayreRichardRollMbsPrepaymentSpec {
                pool_wac_coupon_rate: 0.062,
                prevailing_mortgage_rate_r_mtg: r + 0.015,
                loan_age_months_wala: 24.0,
                cumulative_burnout_exposure: 0.35,
                burnout_sensitivity_beta: 0.60,
                s_curve_steepness_gamma: 65.0,
                seasonal_turnover_multiplier: 1.08,
            },
        );
        let cdx_opt = ql_credit::evaluate_pedersen_okane_index_option_fep_smile(
            &ql_credit::PedersenOkaneIndexOptionFepSmileSpec {
                spot_index_spread_s0: 0.0085 + credit_bump,
                strike_spread_k: 0.0090,
                standard_running_coupon_c: 0.0100,
                spread_volatility_sigma: 0.45 + credit_bump * 2.0,
                option_expiry_years_te: 0.50,
                index_maturity_years_tm: 5.50,
                recovery_rate_r: 0.40,
                ois_discount_rate_r: r,
            },
        );
        let dup_lv = ql_vol::evaluate_gatheral_total_variance_dupire_local_vol(
            &ql_vol::GatheralTotalVarianceDupireLocalVolSpec {
                log_forward_moneyness_y: -0.08,
                atm_implied_vol_sigma0: vol,
                log_moneyness_skew_s: -0.24 - credit_bump,
                log_moneyness_convexity_c: 0.35,
                term_structure_slope_theta_t: 0.015,
                maturity_years_t: 0.50,
            },
        );
        let simm_mva = ql_xva::evaluate_gregory_kenyon_simm_mva_funding(
            &ql_xva::GregoryKenyonSimmMvaFundingSpec {
                initial_simm_margin_im0: 42.0,
                ccp_cleared_margin_ratio: 0.62,
                bank_funding_spread_s_f: 0.0095 + credit_bump * 0.5,
                custodian_remuneration_spread_s_c: 0.0015,
                bank_hazard_rate_lambda_b: 0.012,
                counterparty_hazard_rate_lambda_c: 0.018 + credit_bump,
                ois_discount_rate_r: r,
                maturity_years_t: 5.0,
            },
        );
        let rss_stor = ql_commodities::evaluate_routledge_seppi_spatt_stockout_backwardation(
            &ql_commodities::RoutledgeSeppiSpattStockoutBackwardationSpec {
                spot_commodity_price_s0: 78.0 + inflation * 100.0,
                discretionary_inventory_i: 0.24,
                critical_stockout_threshold_i_star: 0.20,
                base_abundant_volatility_sigma0: 0.22 + credit_bump,
                stockout_volatility_spike_eta: 0.85,
                interest_plus_storage_cost_rate_c: r + 0.025,
                convenience_scarcity_slope_alpha: 0.16,
                maturity_years_t: 0.50,
            },
        );
        let cip = ql_fx::evaluate_baba_packer_cip_cross_currency_basis_wedge(
            &ql_fx::BabaPackerCipCrossCurrencyBasisWedgeSpec {
                spot_fx_s0: 1.0800,
                market_outright_forward_fx_f: 1.1015 - credit_bump * 0.5,
                domestic_usd_ois_rate_rd: r + 0.01,
                foreign_ois_rate_rf: 0.0310,
                gsib_leverage_ratio_capital_charge_bps: 14.0,
                fx_swap_bid_ask_and_funding_haircut_bps: 4.5,
                maturity_years_t: 1.0,
            },
        );
        let pcs_bar = ql_exotics::evaluate_carr_chou_put_call_symmetry_barrier_replication(
            &ql_exotics::CarrChouPutCallSymmetryBarrierReplicationSpec {
                spot_price_s0: spot,
                strike_price_k: 102.0,
                down_and_out_barrier_h: 90.0,
                risk_free_rate_r: r,
                dividend_yield_q: 0.04,
                volatility_sigma: vol,
                maturity_years_t: 0.75,
            },
        );
        let ps_shrink = ql_portfolio::evaluate_pastor_stambaugh_factor_prior_shrinkage(
            &ql_portfolio::PastorStambaughFactorPriorShrinkageSpec {
                sample_ols_alpha_hat: 0.035 - credit_bump * 0.5,
                sample_factor_beta_hat: 1.12,
                residual_return_variance_sigma_eps2: 0.018 + credit_bump,
                prior_mispricing_std_sigma_alpha: 0.020,
                benchmark_excess_mean_mu_m: 0.065,
                benchmark_return_variance_sigma_m2: 0.025,
                sample_length_periods_t: 60.0,
                risk_aversion_gamma: 3.0,
            },
        );
        let tb_app = ql_portfolio::evaluate_treynor_black_appraisal_portfolio(
            &ql_portfolio::TreynorBlackAppraisalPortfolioSpec {
                security_alphas: [0.024, 0.018, 0.012],
                security_market_betas: [1.15, 0.92, 1.05],
                security_residual_variances: [0.035 + credit_bump, 0.025, 0.020],
                market_excess_return_mu_m: 0.065,
                market_return_variance_sigma_m2: 0.0256,
            },
        );
        let eg_ecm = ql_dml::evaluate_engle_granger_cointegration_ecm_half_life(
            &ql_dml::EngleGrangerCointegrationEcmHalfLifeSpec {
                variance_asset_x: 0.042,
                covariance_xy: 0.038,
                spread_lag1_autocorrelation_phi: 0.86 + credit_bump,
                spread_innovation_sigma_e: 0.015,
                current_disequilibrium_spread_z: 0.025,
                sample_observations_t: 250.0,
                time_step_years_dt: 1.0 / 252.0,
            },
        );
        let ez_sdf = ql_models::evaluate_epstein_zin_weil_recursive_utility_sdf(
            &ql_models::EpsteinZinWeilRecursiveUtilitySdfSpec {
                subjective_discount_beta: 0.988,
                relative_risk_aversion_gamma: 7.5 + credit_bump * 10.0,
                intertemporal_elasticity_psi: 1.5,
                expected_consumption_growth_gc: 0.018 - inflation * 0.1,
                consumption_growth_volatility_sigma_c: 0.022,
                wealth_portfolio_return_volatility_sigma_w: 0.145,
                consumption_wealth_correlation_rho_cw: 0.65,
            },
        );

        sofr_fut.hull_white_futures_fra_convexity_bps
            + mbs_prep.annualized_cpr * 10.0
            + cdx_opt.payer_index_swaption_pv_bps * 0.1
            + dup_lv.dupire_local_volatility * 10.0
            + simm_mva.bilateral_simm_mva_charge
            + rss_stor.equilibrium_forward_price * 0.1
            + cip.covered_interest_parity_basis_bps * 0.1
            + pcs_bar.static_replicated_down_and_out_call * 0.1
            + ps_shrink.optimal_active_satellite_weight * 10.0
            + tb_app.combined_tangency_sharpe_ratio
            + eg_ecm.engle_granger_adf_t_statistic.abs() * 0.1
            + ez_sdf.hansen_jagannathan_max_sharpe_bound * 10.0
    }
    pub fn andersen_sofr_fut_hayre_mbs_pedersen_cdx_dupire_lv_live_metric(&self) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::andersen_sofr_fut_hayre_mbs_pedersen_cdx_dupire_lv_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn litterman_scheinkman_pca_fly_tf_split_cb_double_t_cdo_lee_wings_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let pca_fly = ql_curves::evaluate_litterman_scheinkman_butterfly_pca_carry_rolldown(
            &ql_curves::LittermanScheinkmanButterflyPcaSpec {
                short_wing_duration_d1: 1.92,
                belly_duration_d2: 4.55,
                long_wing_duration_d3: 8.40,
                short_wing_slope_loading_s1: -0.65,
                belly_slope_loading_s2: -0.10,
                long_wing_slope_loading_s3: 0.48,
                short_wing_convexity_c1: 4.2,
                belly_convexity_c2: 23.5,
                long_wing_convexity_c3: 82.0,
                parallel_yield_shift_bps: 50.0 + credit_bump * 500.0,
            },
        );
        let tf_cb = ql_fixed_income::evaluate_tsiveriotis_fernandes_split_discount_convertible(
            &ql_fixed_income::TsiveriotisFernandesSplitConvertibleSpec {
                stock_price_s0: spot,
                conversion_ratio_cr: 1.0,
                par_redemption_value: 100.0,
                annual_coupon_rate_c: 0.035,
                risk_free_rate_r: r,
                credit_spread_sc: 0.025 + credit_bump,
                dividend_yield_q: 0.012,
                equity_volatility_sigma: vol,
                maturity_years_t: 3.0,
            },
        );
        let dt_cdo = ql_credit::evaluate_hull_white_double_t_cdo_tail_copula(
            &ql_credit::HullWhiteDoubleTCdoTailCopulaSpec {
                portfolio_default_probability_q: 0.045 + credit_bump,
                recovery_rate_r: 0.40,
                factor_correlation_rho: 0.30,
                student_t_degrees_of_freedom_nu: 4.0,
                equity_detachment_k1: 0.03,
                senior_attachment_k2: 0.15,
                maturity_years_t: 5.0,
            },
        );
        let lee_wing = ql_vol::evaluate_roger_lee_wing_moment_slope_bound(
            &ql_vol::RogerLeeWingMomentSlopeBoundSpec {
                critical_upper_moment_p_tilde: 3.5,
                critical_lower_moment_q_tilde: 1.8,
                atm_total_variance_w0: vol * vol * 0.5,
                extreme_log_moneyness_k: -0.45 - credit_bump,
                maturity_years_t: 0.50,
            },
        );
        let cds_cont = ql_xva::evaluate_brigo_capponi_cds_contagion_gap_cva(
            &ql_xva::BrigoCapponiCdsContagionGapCvaSpec {
                reference_hazard_rate_lambda_ref: 0.025 + credit_bump,
                protection_seller_hazard_rate_lambda_c: 0.020 + credit_bump * 0.5,
                contractual_running_spread_s_cds: 0.010,
                contagion_spread_jump_gamma: 0.85,
                simultaneous_default_prob_p_sim: 0.06,
                reference_recovery_rate_r_ref: 0.40,
                counterparty_recovery_rate_r_c: 0.40,
                ois_discount_rate_r: r,
                maturity_years_t: 5.0,
            },
        );
        let sch_fut = ql_commodities::evaluate_schwartz_one_factor_mean_reverting_log_futures(
            &ql_commodities::SchwartzOneFactorLogFuturesSpec {
                spot_commodity_price_s0: 76.0 + inflation * 100.0,
                risk_neutral_long_run_log_price_mu_star: 4.25,
                mean_reversion_speed_kappa: 0.85,
                spot_log_volatility_sigma: 0.34 + credit_bump,
                option_expiry_years_te: 0.50,
                futures_maturity_years_tf: 1.00,
                option_strike_price_k: 74.0,
                risk_free_rate_r: r,
            },
        );
        let dcd = ql_fx::evaluate_wystup_dual_currency_deposit_yield_enhancement(
            &ql_fx::WystupDualCurrencyDepositYieldSpec {
                spot_fx_s0: 1.0850 - credit_bump * 0.5,
                conversion_strike_fx_k: 1.0700,
                domestic_deposit_rate_rd: r + 0.005,
                foreign_deposit_rate_rf: 0.030,
                fx_volatility_sigma: 0.105 + credit_bump,
                deposit_tenor_years_t: 0.25,
                bank_structuring_margin_pct: 0.15,
            },
        );
        let pass_opt = ql_exotics::evaluate_hyer_lipton_pugachevsky_passport_option(
            &ql_exotics::HyerLiptonPugachevskyPassportOptionSpec {
                spot_price_s0: spot,
                initial_trading_account_w0: 2.0,
                max_position_limit_q_max: 1.0,
                risk_free_rate_r: r,
                cost_of_carry_b: 0.02,
                volatility_sigma: vol,
                maturity_years_t: 1.0,
            },
        );
        let grs = ql_portfolio::evaluate_gibbons_ross_shanken_multivariate_factor_ftest(
            &ql_portfolio::GibbonsRossShankenFactorFTestSpec {
                alpha_quadratic_form_sr_alpha2: 0.145 + credit_bump,
                benchmark_factor_sharpe_ratio_sr_f: 0.42,
                sample_observations_t: 180.0,
                test_assets_count_n: 25.0,
                factor_count_k: 3.0,
            },
        );
        let sqrt_imp = ql_portfolio::evaluate_bouchaud_gatheral_square_root_metaorder_impact(
            &ql_portfolio::BouchaudGatheralSquareRootImpactSpec {
                metaorder_shares_q: 250_000.0,
                average_daily_volume_adv: 5_000_000.0,
                daily_return_volatility_sigma_d: 0.018 + credit_bump * 0.2,
                y_prefactor_constant: 0.65,
                impact_concavity_exponent_delta: 0.50,
                propagator_decay_exponent_beta: 0.55,
                post_trade_elapsed_ratio_tau_over_t: 1.0,
            },
        );
        let bns_har = ql_dml::evaluate_barndorff_nielsen_shephard_bipower_jump_har_cj(
            &ql_dml::BarndorffNielsenShephardHarCjSpec {
                daily_realized_variance_rv: 0.00042 + credit_bump * 1e-3,
                daily_bipower_variation_bv: 0.00028,
                daily_tripower_quarticity_tq: 1.15e-7,
                weekly_continuous_bv_w: 0.00024,
                monthly_continuous_bv_m: 0.00020,
                intraday_sampling_frequency_m: 78.0,
            },
        );
        let ll_cay = ql_models::evaluate_lettau_ludvigson_cay_consumption_wealth_forecast(
            &ql_models::LettauLudvigsonCayForecastSpec {
                log_consumption_c: 9.865,
                log_asset_wealth_a: 11.20 - credit_bump,
                log_labor_income_y: 9.25,
                asset_wealth_cointegrating_share_omega: 0.31,
                unconditional_equity_premium_gamma0: 0.062,
                cay_predictive_slope_beta_cay: 2.15,
                conditional_market_volatility_sigma_m: 0.16 + credit_bump,
            },
        );

        pca_fly.convexity_pnl_advantage_bps
            + tf_cb.tsiveriotis_fernandes_convertible_value * 0.1
            + dt_cdo.senior_tranche_tail_spread_bps * 0.1
            + lee_wing.asymptotic_wing_implied_volatility * 10.0
            + cds_cont.total_contagion_adjusted_cds_cva * 10.0
            + sch_fut.futures_call_option_price * 0.1
            + dcd.enhanced_dcd_coupon_rate * 10.0
            + pass_opt.carry_adjusted_passport_value * 0.1
            + grs.grs_f_statistic
            + sqrt_imp.post_trade_decayed_impact_bps * 0.1
            + bns_har.har_cj_annualized_volatility_forecast * 10.0
            + ll_cay.conditional_market_sharpe_ratio * 10.0
    }
    pub fn litterman_scheinkman_pca_fly_tf_split_cb_double_t_cdo_lee_wings_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::litterman_scheinkman_pca_fly_tf_split_cb_double_t_cdo_lee_wings_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn piterbarg_collateral_opt_tuckman_rolldown_merton_kmv_bartlett_sabr_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let pit_opt = ql_curves::evaluate_piterbarg_collateral_choice_option_funding_wedge(
            &ql_curves::PiterbargCollateralOptionFundingWedgeSpec {
                spot_price_s0: spot,
                strike_price_k: 100.0,
                csa_collateral_rate_r_c: r,
                equity_repo_financing_rate_r_r: r + 0.004,
                unsecured_funding_spread_s_f: 0.015 + credit_bump,
                dividend_yield_q: 0.015,
                equity_volatility_sigma_s: vol,
                funding_spread_volatility_sigma_f: 0.008,
                equity_funding_correlation_rho_sf: -0.35,
                maturity_years_t: 2.0,
            },
        );
        let tuck_roll = ql_fixed_income::evaluate_tuckman_par_spot_forward_rolldown_horizon_return(
            &ql_fixed_income::TuckmanRolldownHorizonReturnSpec {
                initial_maturity_years_t: 7.0,
                holding_horizon_years_dt: 1.0,
                current_bond_yield_y_t: r + 0.012,
                rolled_maturity_yield_y_t_minus_dt: r + 0.009,
                short_financing_rate_r_dt: r + 0.004,
                annual_coupon_rate_c: 0.045,
                modified_duration_at_horizon_d_mod: 5.20,
                convexity_at_horizon_conv: 32.5,
                expected_parallel_shift_bps: 15.0 + credit_bump * 200.0,
            },
        );
        let kmv_dd = ql_credit::evaluate_merton_kmv_distance_to_default_credit_equity_hedge(
            &ql_credit::MertonKmvDistanceToDefaultHedgeSpec {
                asset_value_v_a: 165.0 - credit_bump * 500.0,
                short_term_debt_std: 45.0,
                long_term_debt_ltd: 90.0,
                physical_asset_drift_mu_a: 0.075,
                risk_free_rate_r: r,
                asset_volatility_sigma_a: vol,
                horizon_years_t: 3.0,
            },
        );
        let bart_sabr = ql_vol::evaluate_hagan_bartlett_normal_sabr_minimum_variance_greeks(
            &ql_vol::HaganBartlettNormalSabrGreeksSpec {
                forward_rate_f: r + 0.008,
                strike_rate_k: 0.042,
                sabr_alpha: 0.045 + credit_bump,
                sabr_beta: 0.50,
                sabr_rho: -0.35,
                sabr_nu: 0.40,
                option_expiry_t: 2.0,
                ois_discount_factor_df: (-2.0 * r).exp(),
            },
        );
        let mpor_spk = ql_xva::evaluate_pykhtin_brownian_bridge_mpor_cashflow_spike_epe(
            &ql_xva::PykhtinMporCashflowSpikeEpeSpec {
                annualized_portfolio_mtm_volatility_sigma: 28.0 + credit_bump * 100.0,
                margin_period_of_risk_years_tau_mpor: 10.0 / 252.0,
                csa_threshold_plus_mta: 2.5,
                independent_amount_held_ia: 1.0,
                contractual_cashflow_paid_in_mpor: 6.0,
                post_payment_lookback_weight_theta: 0.60,
                counterparty_hazard_rate_lambda: 0.022 + credit_bump,
                counterparty_recovery_rate_r: 0.40,
                ois_discount_rate_r: r,
                maturity_years_t: 5.0,
            },
        );
        let ftr_opt =
            ql_commodities::evaluate_deng_johnson_locational_transmission_congestion_option(
                &ql_commodities::DengJohnsonTransmissionCongestionOptionSpec {
                    sink_hub_forward_price_fb: 68.0 + inflation * 100.0,
                    source_hub_forward_price_fa: 54.0,
                    transmission_loss_factor_eta: 0.96,
                    wheeling_tariff_strike_k_trans: 4.5,
                    sink_hub_volatility_sigma_b: 0.48 + credit_bump,
                    source_hub_volatility_sigma_a: 0.42,
                    hub_price_correlation_rho_ab: 0.78,
                    risk_free_rate_r: r,
                    expiry_years_t: 0.50,
                },
            );
        let fx_dig = ql_fx::evaluate_wystup_fx_digital_call_spread_skew_overhedge(
            &ql_fx::WystupFxDigitalSkewOverhedgeSpec {
                spot_fx_s0: 1.0850 - credit_bump * 0.5,
                digital_strike_k: 1.1000,
                domestic_rate_rd: r + 0.005,
                foreign_rate_rf: 0.030,
                atm_or_strike_vol_sigma_k: 0.095 + credit_bump,
                smile_slope_dsigma_dk: -0.18,
                call_spread_half_width_dk: 0.0050,
                expiry_years_t: 0.50,
            },
        );
        let cv_lb = ql_exotics::evaluate_conze_viswanathan_fixed_strike_lookback_excursion(
            &ql_exotics::ConzeViswanathanFixedStrikeLookbackSpec {
                spot_price_s0: spot,
                fixed_strike_k: 105.0,
                risk_free_rate_r: r + 0.02,
                dividend_yield_q: 0.015,
                volatility_sigma: vol,
                maturity_years_t: 1.0,
            },
        );
        let hot_es = ql_portfolio::evaluate_tasche_litterman_hot_spots_best_hedge_es_decomposition(
            &ql_portfolio::TascheLittermanHotSpotsBestHedgeSpec {
                focal_position_weight_w1: 0.45,
                core_portfolio_weight_w2: 0.55,
                focal_asset_volatility_sigma1: vol + credit_bump,
                core_portfolio_volatility_sigma2: 0.16,
                asset_core_correlation_rho12: 0.50,
                focal_expected_return_mu1: 0.08,
                core_expected_return_mu2: 0.06,
                gaussian_es_tail_multiplier_m_alpha: 2.338,
            },
        );
        let bab = ql_portfolio::evaluate_frazzini_pedersen_betting_against_beta_zero_beta_capm(
            &ql_portfolio::FrazziniPedersenBettingAgainstBetaSpec {
                low_beta_portfolio_beta_l: 0.65,
                high_beta_portfolio_beta_h: 1.45,
                low_beta_expected_return_r_l: 0.088,
                high_beta_expected_return_r_h: 0.118,
                risk_free_rate_r_f: r,
                shadow_funding_constraint_spread_psi: 0.022 + credit_bump,
                bab_factor_volatility_sigma_bab: 0.105,
            },
        );
        let pt_dir = ql_dml::evaluate_pesaran_timmermann_directional_timing_hit_ratio_test(
            &ql_dml::PesaranTimmermannDirectionalTimingSpec {
                true_positive_up_fraction_p11: 0.34 - credit_bump,
                true_negative_down_fraction_p00: 0.25,
                false_positive_up_fraction_p01: 0.20,
                sample_observations_t: 250.0,
                mean_absolute_return_move_bps: 85.0 + credit_bump * 500.0,
            },
        );
        let lmp = ql_models::evaluate_lucas_mehra_prescott_endowment_tree_equity_premium(
            &ql_models::LucasMehraPrescottEndowmentTreeSpec {
                mean_consumption_growth_mu_c: 0.018 - inflation * 0.1,
                consumption_growth_vol_sigma_c: 0.036 + credit_bump,
                dividend_consumption_leverage_lambda: 3.0,
                crra_risk_aversion_gamma: 2.5 + credit_bump * 10.0,
                subjective_discount_factor_beta: 0.99,
                historical_observed_equity_premium: 0.0618,
            },
        );

        pit_opt.total_piterbarg_funding_adjusted_call_price * 0.1
            + tuck_roll.horizon_expected_excess_return_pct
            + (kmv_dd.structural_credit_spread_bps * 0.01 + kmv_dd.physical_distance_to_default_dd)
            + bart_sabr.bartlett_minimum_variance_delta * 10.0
            + mpor_spk.total_mpor_collateralized_cva
            + ftr_opt.ftr_option_value_per_mwh * 0.1
            + fx_dig.skew_adjusted_digital_call_price * 10.0
            + cv_lb.fixed_strike_lookback_call_value * 0.1
            + hot_es.total_portfolio_expected_shortfall * 10.0
            + (bab.bab_factor_sharpe_ratio + bab.theoretical_funding_constrained_bab_alpha)
            + pt_dir.pesaran_timmermann_z_statistic
            + lmp.lucas_tree_price_dividend_ratio * 0.1
    }
    pub fn piterbarg_collateral_opt_tuckman_rolldown_merton_kmv_bartlett_sabr_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::piterbarg_collateral_opt_tuckman_rolldown_merton_kmv_bartlett_sabr_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn gsw_svensson_curve_fabozzi_mbs_esf_vasicek_gordy_irb_carr_wu_vol_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let gsw = ql_curves::evaluate_gurkaynak_sack_wright_svensson_treasury_forward_curve(
            &ql_curves::GswSvenssonTreasuryCurveSpec {
                svensson_beta0: r + 0.012,
                svensson_beta1: -0.012,
                svensson_beta2: 0.018 + credit_bump,
                svensson_beta3: -0.010,
                svensson_tau1: 1.80,
                svensson_tau2: 6.50,
                maturity_years_t: 10.0,
                on_the_run_par_yield_y_otr: r + 0.008,
            },
        );
        let mbs_esf = ql_fixed_income::evaluate_fabozzi_hayre_mbs_excess_servicing_gfee_strip(
            &ql_fixed_income::FabozziHayreMbsExcessServicingGfeeSpec {
                pool_balance_b0: 100.0,
                gross_wac_rate_w: 0.0640,
                net_passthrough_coupon_c: 0.0550,
                agency_guaranty_fee_g: 0.0045 + credit_bump * 0.1,
                minimum_servicing_fee_s_min: 0.0025,
                prepayment_speed_cpr: 0.12 - credit_bump * 2.0,
                scheduled_principal_amortization_a: 0.018,
                discount_rate_r: r + 0.01,
                pool_horizon_years_t: 10.0,
            },
        );
        let irb_ga = ql_credit::evaluate_vasicek_gordy_asrf_irb_capital_granularity_adjustment(
            &ql_credit::VasicekGordyAsrfIrbGranularitySpec {
                unconditional_pd: 0.015 + credit_bump,
                downturn_lgd: 0.45,
                asset_correlation_rho: 0.18,
                confidence_level_alpha: 0.999,
                effective_maturity_years_m: 3.0,
                herfindahl_concentration_index_h: 0.025,
            },
        );
        let cw_vol = ql_vol::evaluate_carr_wu_proportional_volatility_smile_drift(
            &ql_vol::CarrWuProportionalVolSmileDriftSpec {
                forward_price_f: spot,
                strike_price_k: 95.0,
                atm_volatility_sigma0: vol,
                implied_vol_of_vol_omega: 0.65 + credit_bump * 5.0,
                spot_vol_correlation_rho: -0.70,
                implied_vol_drift_mu: -0.04,
                time_to_expiry_tau: 0.50,
            },
        );
        let greg_cva = ql_xva::evaluate_gregory_incremental_marginal_netting_set_cva(
            &ql_xva::GregoryIncrementalMarginalNettingCvaSpec {
                existing_portfolio_mtm_m1: 12.0,
                new_trade_mtm_m2: -4.0,
                existing_portfolio_vol_sigma1: 18.0 + credit_bump * 50.0,
                new_trade_vol_sigma2: 10.0,
                exposure_correlation_rho12: -0.35,
                counterparty_hazard_rate_lambda: 0.024 + credit_bump,
                counterparty_recovery_rate_r: 0.40,
                ois_discount_rate_r: r,
                maturity_years_t: 4.0,
            },
        );
        let wb_stor = ql_commodities::evaluate_working_brennan_storage_convenience_yield_curve(
            &ql_commodities::WorkingBrennanStorageConvenienceYieldSpec {
                spot_price_s0: 75.0 + inflation * 100.0,
                inventory_to_consumption_ratio_i: 0.11,
                minimum_pipeline_inventory_i_min: 0.08,
                convenience_yield_convexity_alpha: 0.018,
                stockout_steepness_exponent_gamma: 0.85,
                physical_storage_cost_rate_u: 0.045,
                risk_free_rate_r: r,
                futures_maturity_years_t: 1.0,
            },
        );
        let fx_fe = ql_fx::evaluate_wystup_fx_forward_extra_participating_collar(
            &ql_fx::WystupFxForwardExtraCollarSpec {
                spot_fx_s0: 1.0850 - credit_bump * 0.5,
                worst_case_strike_k: 1.0950,
                downside_trigger_barrier_b: 1.0350,
                domestic_rate_rd: r + 0.005,
                foreign_rate_rf: 0.030,
                strike_vol_sigma_k: 0.095 + credit_bump,
                put_wing_skew_slope_xi: -0.14,
                expiry_years_t: 0.50,
            },
        );
        let ex_on_ex = ql_exotics::evaluate_rubinstein_margrabe_exchange_on_exchange_option(
            &ql_exotics::RubinsteinMargrabeExchangeOnExchangeSpec {
                spot_asset1_s1: spot * 1.05,
                spot_asset2_s2: 100.0,
                compound_strike_fraction_q: 0.04,
                dividend_yield_q1: 0.015,
                dividend_yield_q2: 0.025,
                volatility_sigma1: vol + 0.02,
                volatility_sigma2: vol,
                asset_correlation_rho: 0.55,
                underlying_expiry_years_t2: 1.50,
            },
        );
        let hlz_fdr = ql_portfolio::evaluate_harvey_liu_zhu_factor_tstat_fdr_haircut(
            &ql_portfolio::HarveyLiuZhuFactorFdrHaircutSpec {
                observed_factor_t_stat: 3.25 - credit_bump * 10.0,
                sample_months_t: 240.0,
                total_tested_factors_m: 316.0,
                target_fdr_alpha: 0.05,
                prior_true_factor_prob_p0: 0.15,
                prior_true_sharpe_std_sigma0: 0.35,
            },
        );
        let hs_kyle = ql_portfolio::evaluate_holden_subrahmanyam_multi_insider_kyle_equilibrium(
            &ql_portfolio::HoldenSubrahmanyamMultiInsiderKyleSpec {
                number_of_insiders_n: 4.0,
                fundamental_value_vol_sigma_v: 2.50 + credit_bump * 10.0,
                noise_trader_volume_vol_sigma_u: 120.0,
                private_valuation_surprise_dv: 1.80,
                prior_reference_price_p0: spot,
            },
        );
        let garch_ts = ql_dml::evaluate_bollerslev_tsay_garch_term_structure_kurtosis(
            &ql_dml::BollerslevTsayGarchTermStructureSpec {
                garch_intercept_omega: 0.000_004,
                arch_shock_alpha: 0.085,
                garch_persistence_beta: 0.895,
                current_daily_variance_h1: 0.000_32 + credit_bump * 0.005,
                innovation_kurtosis_kappa_z: 3.50,
                forecast_horizon_days_k: 21.0,
            },
        );
        let cs_cape = ql_models::evaluate_campbell_shiller_cape_excess_yield_forecast(
            &ql_models::CampbellShillerCapeExcessYieldSpec {
                real_equity_index_price_p: 4800.0 - credit_bump * 5000.0,
                ten_year_real_average_earnings_e10: 160.0,
                historical_mean_log_cape: 3.05,
                annual_valuation_reversion_speed_phi: 0.065,
                expected_real_earnings_growth_g: 0.018,
                dividend_payout_ratio_d: 0.45,
                ten_year_real_bond_yield_y10: r - inflation,
            },
        );

        gsw.off_the_run_liquidity_spread_bps * 0.1
            + mbs_esf.excess_servicing_strip_pv
            + irb_ga.total_granularity_adjusted_capital * 10.0
            + cw_vol.carr_wu_arbitrage_free_implied_vol * 10.0
            + greg_cva.incremental_trade_cva
            + wb_stor.equilibrium_futures_price * 0.1
            + fx_fe.forward_extra_client_npv * 10.0
            + ex_on_ex.exchange_on_exchange_call_value * 0.1
            + hlz_fdr.posterior_haircutted_sharpe_ratio
            + (hs_kyle.expected_clearing_price + hs_kyle.aggregate_insider_expected_profit * 0.01)
                * 0.1
            + garch_ts.annualized_term_structure_volatility * 10.0
            + cs_cape.implied_ten_year_equity_risk_premium * 100.0
    }
    pub fn gsw_svensson_curve_fabozzi_mbs_esf_vasicek_gordy_irb_carr_wu_vol_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::gsw_svensson_curve_fabozzi_mbs_esf_vasicek_gordy_irb_carr_wu_vol_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
}
