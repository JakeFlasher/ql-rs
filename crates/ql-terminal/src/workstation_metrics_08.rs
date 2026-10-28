impl DeskWorkstation {
    pub fn cieslak_povala_trend_inflation_cycle_gabaix_krishnamurthy_vigneron_mbs_oas_errais_giesecke_goldberg_hawkes_credit_martin_bondarenko_svix_lower_bound_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let cp_cycle = ql_curves::evaluate_cieslak_povala_trend_inflation_bond_cycle(
            &ql_curves::CieslakPovalaTrendInflationCycleSpec {
                short_rate_y1: r,
                intermediate_yield_y5: r + 0.004,
                long_yield_y10: r + 0.008,
                discounted_cpi_trend_tau: inflation,
                short_rate_inflation_loading_b1: 1.05,
                long_yield_inflation_loading_b10: 0.92,
                real_rate_cycle_return_loading_gamma_c: 0.28,
                short_rate_cycle_return_loading_gamma_1: 0.14,
            },
        );
        let gkv_mbs = ql_fixed_income::evaluate_gabaix_krishnamurthy_vigneron_mbs_intermediary_oas(
            &ql_fixed_income::GabaixKrishnamurthyVigneronMbsOasSpec {
                mortgage_coupon_wac: 0.055,
                current_refi_rate_r: r + 0.015,
                prepayment_s_curve_slope_beta: 25.0,
                rate_volatility_sigma_r: 0.012 + credit_bump * 0.2,
                aggregate_mbs_outstanding_share_w: 0.65,
                intermediary_risk_aversion_gamma: 18.0 + credit_bump * 50.0,
                pass_through_duration_d0: 5.4,
                liquidity_hedging_cost_lambda: 3.5,
            },
        );
        let egg_hawkes = ql_credit::evaluate_errais_giesecke_goldberg_hawkes_contagion_credit_loss(
            &ql_credit::ErraisGieseckeGoldbergHawkesCreditSpec {
                initial_default_intensity_lambda0: 0.035 + credit_bump,
                long_run_baseline_intensity_mu: 0.025 + credit_bump * 0.5,
                mean_reversion_speed_kappa: 1.40,
                self_exciting_contagion_impact_delta: 0.95,
                expected_loss_per_default_ell: 0.60,
                horizon_years_t: 5.0,
                tranche_detachment_fraction_d: 0.12,
            },
        );
        let mb_svix = ql_vol::evaluate_martin_bondarenko_simple_variance_svix_lower_bound(
            &ql_vol::MartinBondarenkoSimpleVarianceSvixSpec {
                forward_price_f0: spot * 45.0,
                risk_free_rate_r: r,
                atm_volatility_sigma: vol,
                downside_skew_slope_psi: -0.18 - credit_bump * 2.0,
                crash_jump_intensity_lambda: 0.45 + credit_bump * 5.0,
                crash_log_jump_mean_mu_j: -0.14,
                relative_risk_aversion_gamma: 2.5,
                horizon_years_t: 0.25,
            },
        );
        let cbc_bsde = ql_xva::evaluate_crepey_bichuch_capponi_nonlinear_xva_bsde(
            &ql_xva::CrepeyBichuchCapponiNonlinearXvaBsdeSpec {
                clean_derivative_mtm_v0: 12.5,
                collateralization_fraction_alpha: 0.35,
                unsecured_borrowing_spread_s_b: 0.0145 + credit_bump,
                unsecured_lending_spread_s_l: 0.0040,
                counterparty_default_spread_s_c: 0.0120 + credit_bump,
                hedger_default_spread_s_h: 0.0065,
                exposure_volatility_sigma_v: 8.5,
                maturity_years_t: 5.0,
            },
        );
        let ts_usv =
            ql_commodities::evaluate_trolle_schwartz_unspanned_stochastic_volatility_commodity(
                &ql_commodities::TrolleSchwartzUnspannedStochasticVolatilitySpec {
                    futures_price_f0: 76.0 + inflation * 50.0,
                    forward_cost_of_carry_y0: -0.035,
                    carry_decay_kappa_y: 1.25,
                    initial_stochastic_variance_v0: 0.095 + credit_bump * 2.0,
                    long_run_variance_theta_v: 0.080,
                    variance_mean_reversion_kappa_v: 1.80,
                    vol_of_vol_sigma_v: 0.42,
                    option_expiry_years_t: 0.50,
                },
            );
        let iss_cip = ql_fx::evaluate_ivashina_scharfstein_stein_dollar_funding_cip_basis(
            &ql_fx::IvashinaScharfsteinSteinDollarFundingCipSpec {
                direct_usd_commercial_paper_rate_r_usd: r + 0.015,
                foreign_domestic_deposit_rate_r_for: r - 0.005,
                wholesale_usd_deposit_outflow_shock_delta: 0.25 + credit_bump * 4.0,
                dollar_loan_book_rigidity_theta: 0.55,
                fx_swap_dealer_balance_sheet_cost_eta: 0.018,
                spot_fx_s0: 1.08,
                credit_worthiness_haircut_alpha: 0.012,
                tenor_years_t: 0.50,
            },
        );
        let ww_cliq = ql_exotics::evaluate_wilmott_windcliff_cliquet_forward_skew_valuation(
            &ql_exotics::WilmottWindcliffCliquetForwardSkewSpec {
                notional_amount: 100.0,
                local_floor_f_loc: 0.0,
                local_cap_c_loc: 0.08,
                global_floor_f_glob: 0.16,
                risk_free_rate_r: r,
                atm_reset_volatility_sigma: vol,
                upper_cap_skew_slope_beta: -0.35 - credit_bump * 2.0,
                reset_periods_m: 5.0,
            },
        );
        let lw_nl = ql_portfolio::evaluate_ledoit_wolf_analytical_nonlinear_eigenvalue_shrinkage(
            &ql_portfolio::LedoitWolfNonlinearEigenvalueShrinkageSpec {
                sample_eigenvalue_lambda: 0.42 + credit_bump * 2.0,
                concentration_ratio_c: 0.35,
                bulk_spectral_mean_bar_lambda: 1.00,
                local_spectral_density_f: 0.68,
                hilbert_transform_stieltjes_h: 0.45,
                tail_regularization_weight_xi: 0.08,
            },
        );
        let ab_covar = ql_portfolio::evaluate_adrian_brunnermeier_systemic_delta_covar(
            &ql_portfolio::AdrianBrunnermeierSystemicCoVarSpec {
                institution_mean_loss_mu_i: 0.004,
                institution_volatility_sigma_i: 0.032 + credit_bump,
                system_mean_loss_mu_s: 0.003,
                system_volatility_sigma_s: 0.024 + credit_bump,
                normal_correlation_rho: 0.58,
                distress_quantile_slope_delta_beta: 0.22,
                leverage_maturity_mismatch_m: 1.45 + credit_bump * 10.0,
                tail_quantile_z_q: 2.3263,
            },
        );
        let btz_vrp = ql_dml::evaluate_bollerslev_tauchen_zhou_variance_risk_premium_predictability(
            &ql_dml::BollerslevTauchenZhouVarianceRiskPremiumSpec {
                model_free_implied_variance_iv: vol * vol + credit_bump * 0.5,
                high_frequency_realized_variance_rv: 0.024,
                variance_persistence_rho_v: 0.62,
                vol_of_vol_persistence_rho_q: 0.82,
                vol_of_vol_shock_variance_varphi: 0.18,
                consumption_volatility_sensitivity_a_q: 2.40,
                recursive_risk_aversion_gamma: 6.5,
                forecast_horizon_quarters_h: 2.0,
            },
        );
        let cv_beta = ql_models::evaluate_campbell_vuolteenaho_bad_beta_good_beta_icapm(
            &ql_models::CampbellVuolteenahoBadGoodBetaIcapmSpec {
                cash_flow_news_covariance_cov_cf: 0.0115 + credit_bump * 0.2,
                discount_rate_news_covariance_cov_dr: 0.0145,
                market_return_variance_var_m: vol * vol,
                investor_relative_risk_aversion_gamma: 7.5,
                log_linearization_discount_rho: 0.95,
                return_forecasting_var_persistence_phi: 0.88,
                idiosyncratic_alpha_adjustment_xi: 0.015,
            },
        );

        cp_cycle.expected_10y_bond_excess_return * 100.0
            + gkv_mbs.equilibrium_mbs_total_oas_bps * 0.1
            + egg_hawkes.contagion_adjusted_tranche_risk_charge * 10.0
            + mb_svix.martin_generalized_equity_premium_bound * 10.0
            + cbc_bsde.nonlinear_bsde_total_xva
            + ts_usv.usv_atm_futures_option_value
            + iss_cip.segmented_fx_forward_rate * 10.0
            + ww_cliq.cliquet_forward_skew_fair_value * 0.1
            + lw_nl.nonlinear_shrunk_eigenvalue * 10.0
            + ab_covar.system_covar_in_distress * 100.0
            + btz_vrp.predicted_annualized_excess_return * 10.0
            + cv_beta.icapm_two_beta_required_risk_premium * 100.0
    }
    pub fn cieslak_povala_trend_inflation_cycle_gabaix_krishnamurthy_vigneron_mbs_oas_errais_giesecke_goldberg_hawkes_credit_martin_bondarenko_svix_lower_bound_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::cieslak_povala_trend_inflation_cycle_gabaix_krishnamurthy_vigneron_mbs_oas_errais_giesecke_goldberg_hawkes_credit_martin_bondarenko_svix_lower_bound_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn bianchetti_mercurio_multi_curve_fra_quanto_acharya_amihud_bharath_liquidity_stress_brigo_alfonsi_correlated_cir_cds_fukasawa_asymptotic_skew_varswap_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let bm_fra = ql_curves::evaluate_bianchetti_mercurio_multi_curve_fra_quanto_convexity(
            &ql_curves::BianchettiMercurioMultiCurveFraQuantoSpec {
                ois_forward_rate_f_d: r,
                ibor_funding_spread_s0: 0.0045 + credit_bump,
                fixed_fra_rate_k: 0.040,
                ois_forward_volatility_sigma_d: 0.22,
                spread_volatility_sigma_s: 0.35 + credit_bump * 2.0,
                ois_spread_correlation_rho: -0.25,
                fixing_time_years_t1: 1.5,
                accrual_fraction_tau: 0.50,
            },
        );
        let aab_liq = ql_fixed_income::evaluate_acharya_amihud_bharath_liquidity_stress_bond_spread(
            &ql_fixed_income::AcharyaAmihudBharathLiquidityStressBondSpec {
                structural_default_spread_s_def: 0.018 + credit_bump,
                bond_illiquidity_level_illiq: 0.012 + credit_bump * 0.5,
                normal_regime_liquidity_beta_1: 0.25,
                stress_regime_liquidity_beta_2: 0.85,
                stress_regime_probability_pi_s: 0.30 + credit_bump * 5.0,
                market_illiquidity_risk_price_lambda_l: 0.015,
                flight_to_quality_treasury_wedge_psi: 0.004,
                modified_duration_d: 6.2,
            },
        );
        let ba_cds = ql_credit::evaluate_brigo_alfonsi_correlated_cir_stochastic_intensity_cds(
            &ql_credit::BrigoAlfonsiCorrelatedCirCdsSpec {
                initial_short_rate_r0: r,
                initial_default_intensity_lambda0: 0.022 + credit_bump,
                intensity_mean_reversion_kappa: 0.65,
                intensity_long_run_theta: 0.028 + credit_bump * 0.5,
                intensity_volatility_sigma_lambda: 0.18,
                rate_volatility_sigma_r: 0.08,
                rate_intensity_correlation_rho: -0.35,
                loss_given_default_lgd: 0.60,
            },
        );
        let fuk_skew = ql_vol::evaluate_fukasawa_asymptotic_moneyness_skew_varswap(
            &ql_vol::FukasawaAsymptoticImpliedSkewVarswapSpec {
                atm_implied_volatility_sigma0: vol,
                standardized_moneyness_skew_a1: -0.035 - credit_bump,
                standardized_moneyness_curvature_a2: 0.018,
                third_order_wing_asymmetry_a3: -0.006,
                risk_free_rate_r: r,
                maturity_years_t: 0.50,
                target_standardized_moneyness_z: -1.25,
            },
        );
        let ads_fva = ql_xva::evaluate_andersen_duffie_song_debt_overhang_fva(
            &ql_xva::AndersenDuffieSongShareholderFvaOverhangSpec {
                uncollateralized_funding_need_phi: 100.0,
                dealer_credit_spread_s_d: 0.0125 + credit_bump,
                upfront_marginal_debt_issuance_share_q: 0.80,
                existing_creditor_recovery_dilution_alpha: 0.25,
                asset_swap_covariance_beta_v: 0.08,
                risk_free_rate_r: r,
                marginal_capital_return_hurdle_eta: 0.018,
                maturity_years_t: 5.0,
            },
        );
        let pir_sprd = ql_commodities::evaluate_pirrong_structural_inventory_skew_spread_option(
            &ql_commodities::PirrongStructuralInventorySkewSpreadSpec {
                prompt_futures_f1: 82.0 + inflation * 50.0,
                deferred_futures_f2: 79.5,
                spread_strike_k: 2.0,
                normalized_inventory_scarcity_z_inv: 1.15 + credit_bump * 5.0,
                baseline_prompt_vol_sigma1: 0.28,
                deferred_vol_sigma2: 0.22,
                baseline_correlation_rho0: 0.92,
                scarcity_decorrelation_sensitivity_psi: 0.18,
            },
        );
        let lc_dnt = ql_fx::evaluate_lipton_castagna_fx_double_no_touch_vanna_volga(
            &ql_fx::LiptonCastagnaFxDoubleNoTouchVannaVolgaSpec {
                spot_fx_s0: 1.092,
                lower_barrier_l: 1.030,
                upper_barrier_u: 1.150,
                domestic_rate_rd: r + 0.010,
                foreign_rate_rf: r - 0.005,
                atm_volatility_sigma: 0.088 + credit_bump,
                risk_reversal_25d_rr: -0.012,
                butterfly_25d_bf: 0.0045 + credit_bump * 0.2,
            },
        );
        let lin_step = ql_exotics::evaluate_linetsky_occupation_time_step_barrier_option(
            &ql_exotics::LinetskyStepBarrierOccupationSpec {
                spot_price_s0: spot,
                strike_price_k: spot,
                lower_step_barrier_h: spot * 0.88,
                risk_free_rate_r: r,
                volatility_sigma: vol,
                occupation_killing_rate_rho: 8.0 + credit_bump * 20.0,
                maturity_years_t: 1.0,
            },
        );
        let ky_dem = ql_portfolio::evaluate_koijen_yogo_characteristic_demand_system_elasticity(
            &ql_portfolio::KoijenYogoDemandSystemAssetPricingSpec {
                log_market_to_book_me_be: 0.65,
                beta_loading_beta_m: 1.05,
                profitability_characteristic_prof: 0.32 - credit_bump,
                institutional_price_elasticity_coeff_beta0: -0.45,
                characteristic_tilt_strength_beta_x: 1.20,
                outside_asset_portfolio_weight_w0: 0.22,
                active_institutional_aum_share_theta: 0.68,
                inelastic_passive_flow_shock_f: 0.025 - credit_bump,
            },
        );
        let ko_inv = ql_portfolio::evaluate_kyle_obizhaeva_microstructure_invariance_execution(
            &ql_portfolio::KyleObizhaevaMicrostructureInvarianceSpec {
                order_size_shares_q: 25_000.0,
                daily_trading_volume_v: 1_200_000.0,
                stock_price_p: spot,
                daily_return_volatility_sigma: 0.018 + credit_bump * 0.5,
                invariance_dollar_bet_var_i_star: 25_000.0,
                linear_impact_calibration_c_lambda: 0.32,
                bid_ask_spread_calibration_c_s: 0.08,
            },
        );
        let gkx_r2 = ql_dml::evaluate_gu_kelly_xiu_nonlinear_characteristic_oos_r2(
            &ql_dml::GuKellyXiuPredictiveOosR2InteractionSpec {
                momentum_signal_z_mom: 0.75,
                value_signal_z_val: 0.55,
                macro_equity_premium_spread_x_m: 0.028 + credit_bump,
                linear_feature_weight_w1: 0.42,
                nonlinear_interaction_weight_w12: 0.35,
                l2_ridge_penalization_lambda: 0.15,
                realized_excess_return_r_next: 0.019,
                cross_sectional_return_dispersion_s2: 0.0085,
            },
        );
        let dss_dep = ql_models::evaluate_drechsler_savov_schnabl_deposit_channel_liquidity_premium(
            &ql_models::DrechslerSavovSchnablDepositChannelSpec {
                fed_funds_policy_rate_f: r + 0.015,
                bank_branch_herfindahl_hhi: 0.24,
                household_cash_substitution_elasticity_eps: 0.55,
                bank_liquidity_management_cost_c: 0.0045,
                wholesale_funding_sensitivity_delta: 0.35,
                loan_illiquidity_spread_alpha: 1.80,
                aggregate_liquidity_demand_kappa: 1.25,
                policy_rate_hike_shock_df: 0.010 + credit_bump,
            },
        );

        bm_fra.multi_curve_payer_fra_pv * 1000.0
            + aab_liq.stress_adjusted_corporate_bond_spread * 100.0
            + ba_cds.correlated_ssrd_par_cds_spread_bps * 0.01
            + fuk_skew.fukasawa_variance_swap_fair_strike * 100.0
            + ads_fva.shareholder_indifference_fva
            + pir_sprd.pirrong_calendar_spread_call_value
            + lc_dnt.vanna_volga_dnt_fair_value * 10.0
            + lin_step.step_barrier_down_and_out_call
            + ky_dem.equilibrium_log_price_impact * 100.0
            + ko_inv.invariance_total_dollar_execution_cost * 1e-3
            + gkx_r2.out_of_sample_predictive_r2 * 10.0
            + dss_dep.equilibrium_liquidity_premium_wedge * 100.0
    }
    pub fn bianchetti_mercurio_multi_curve_fra_quanto_acharya_amihud_bharath_liquidity_stress_brigo_alfonsi_correlated_cir_cds_fukasawa_asymptotic_skew_varswap_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::bianchetti_mercurio_multi_curve_fra_quanto_acharya_amihud_bharath_liquidity_stress_brigo_alfonsi_correlated_cir_cds_fukasawa_asymptotic_skew_varswap_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn hanson_stein_greenwood_vayanos_duration_supply_fleckenstein_longstaff_lustig_tips_puzzle_collin_dufresne_goldstein_yang_super_senior_cdo_todorov_option_spot_volatility_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let hs_dur = ql_curves::evaluate_hanson_stein_greenwood_vayanos_duration_term_premium(
            &ql_curves::HansonSteinGreenwoodVayanosDurationSupplySpec {
                short_real_rate_r1: r * 0.5,
                expected_future_short_rate_er2: r * 0.55,
                net_duration_supply_s: 4.5,
                mbs_convexity_supply_shock_m: 0.85 + credit_bump * 10.0,
                arbitrageur_risk_aversion_gamma: 22.0,
                short_rate_volatility_sigma_r: 0.014 + credit_bump * 0.2,
                yield_oriented_investor_share_alpha: 0.45,
                reaching_for_yield_sensitivity_theta: 18.0,
            },
        );
        let fll_tips = ql_fixed_income::evaluate_fleckenstein_longstaff_lustig_tips_treasury_puzzle(
            &ql_fixed_income::FleckensteinLongstaffLustigTipsTreasuryPuzzleSpec {
                nominal_treasury_yield_y_nom: r + 0.010,
                tips_real_yield_y_tips: r * 0.65 + credit_bump,
                zero_coupon_inflation_swap_rate_s_cpi: inflation,
                tips_deflation_floor_strike_k_floor: 0.0,
                cpi_inflation_volatility_sigma_pi: 0.015 + credit_bump * 0.5,
                repo_specialness_differential_delta_repo: 0.0012,
                dealer_balance_sheet_leverage_cost_eta: 0.35,
                maturity_years_t: 5.0,
            },
        );
        let cdgy_cdo = ql_credit::evaluate_collin_dufresne_goldstein_yang_super_senior_cdo(
            &ql_credit::CollinDufresneGoldsteinYangSuperSeniorCdoSpec {
                idiosyncratic_hazard_rate_lambda_i: 0.015 + credit_bump,
                catastrophic_macro_jump_intensity_lambda_m: 0.018 + credit_bump,
                macro_crisis_conditional_default_prob_p_m: 0.36 + credit_bump * 2.0,
                loss_given_default_lgd: 0.60,
                super_senior_attachment_a: 0.15,
                super_senior_detachment_d: 0.30,
                risk_free_rate_r: r,
                maturity_years_t: 5.0,
            },
        );
        let tod_vol = ql_vol::evaluate_todorov_characteristic_option_spot_volatility(
            &ql_vol::TodorovOptionImpliedSpotVolatilityJumpSpec {
                short_tenor_years_tau: 0.020,
                characteristic_wavenumber_u: 2.5,
                empirical_log_characteristic_modulus_l_u: 0.125 + vol * 0.1 + credit_bump,
                high_frequency_wavenumber_ratio_k: 1.6,
                jump_activity_blumenthal_getoor_beta: 1.25,
                tail_jump_intensity_scale_c_j: 0.035 + credit_bump,
                risk_free_rate_r: r,
            },
        );
        let acc_kva = ql_xva::evaluate_albanese_caenazzo_crepey_bilateral_kva_mva(
            &ql_xva::AlbaneseCaenazzoCrepeyBilateralKvaMvaSpec {
                regulatory_capital_ead: 120.0 + credit_bump * 200.0,
                counterparty_risk_weight_rw: 0.08 + credit_bump,
                cva_capital_charge_k_cva: 3.5,
                shareholder_hurdle_rate_h: 0.105,
                initial_margin_posted_im0: 45.0,
                im_funding_spread_s_im: 0.0085 + credit_bump,
                capital_decay_rate_lambda_k: 0.18,
                horizon_years_t: 7.0,
            },
        );
        let alr_hp =
            ql_commodities::evaluate_acharya_lochstoer_ramadorai_commodity_hedging_pressure(
                &ql_commodities::AcharyaLochstoerRamadoraiHedgingPressureSpec {
                    expected_future_spot_e_s1: 80.0 + inflation * 50.0,
                    spot_price_volatility_sigma_s: 14.0,
                    producer_default_prob_zm_score: 0.45 + credit_bump * 5.0,
                    producer_inventory_endowment_q_p: 2.5,
                    producer_distress_aversion_gamma_p: 1.8,
                    speculator_capital_risk_aversion_gamma_s: 0.65,
                    speculator_wealth_constraint_tightness_w: 0.55 + credit_bump * 4.0,
                    risk_free_rate_r: r,
                },
            );
        let bnp_fx = ql_fx::evaluate_brunnermeier_nagel_pedersen_fx_carry_crash_skew(
            &ql_fx::BrunnermeierNagelPedersenFxCarryCrashSpec {
                interest_rate_differential_idiff: 0.045,
                speculator_carry_position_size_x: 1.40,
                funding_liquidity_ted_spread_s_ted: 0.018 + credit_bump,
                margin_spiral_amplification_phi: 4.5,
                baseline_fx_volatility_sigma_fx: 0.115 + credit_bump,
                crash_arrival_sensitivity_kappa: 2.2,
                risk_reversal_put_skew_cost_c_rr: 0.35,
                horizon_years_t: 0.50,
            },
        );
        let by_asian = ql_exotics::evaluate_broadie_yamamoto_fast_gauss_discrete_asian_option(
            &ql_exotics::BroadieYamamotoFastGaussDiscreteAsianSpec {
                spot_price_s0: spot,
                strike_price_k: spot,
                risk_free_rate_r: r,
                dividend_yield_q: 0.015,
                volatility_sigma: vol,
                discrete_fixings_m: 12.0,
                maturity_years_t: 1.0,
            },
        );
        let kps_ipca = ql_portfolio::evaluate_kelly_pruitt_su_instrumented_pca_dynamic_beta(
            &ql_portfolio::KellyPruittSuInstrumentedPcaDynamicBetaSpec {
                characteristic_value_z1: 0.65,
                characteristic_momentum_z2: 0.80 - credit_bump,
                characteristic_investment_z3: 0.40,
                gamma_beta_loading_1: 0.55,
                gamma_beta_loading_2: 0.72,
                gamma_alpha_anomaly_intercept: 0.015,
                latent_factor_realized_return_f: 0.068 - credit_bump,
                cross_sectional_idiosyncratic_var_sigma2: 0.042,
            },
        );
        let be_srisk = ql_portfolio::evaluate_brownlees_engle_srisk_capital_shortfall(
            &ql_portfolio::BrownleesEngleSystemicSriskCapitalShortfallSpec {
                book_value_of_debt_d: 950.0,
                market_value_of_equity_w: spot * 0.85,
                prudential_capital_ratio_k: 0.08,
                dynamic_conditional_beta_rho: 1.35 + credit_bump * 5.0,
                systemic_crisis_market_decline_c: 0.40 + credit_bump * 2.0,
                idiosyncratic_tail_amplification_theta: 0.18,
                funding_run_haircut_psi: 0.05,
            },
        );
        let abdl_rv = ql_dml::evaluate_andersen_bollerslev_diebold_labys_fractional_rv(
            &ql_dml::AndersenBollerslevDieboldLabysArfimaRvSpec {
                current_realized_variance_rv0: 0.00022 + credit_bump * 0.002,
                lag1_realized_variance_rv1: 0.00018,
                long_run_mean_log_rv_mu: -8.85,
                fractional_differencing_d: 0.40,
                short_run_ar1_phi: 0.18,
                log_rv_innovation_std_sigma_u: 0.32,
                forecast_horizon_days_h: 5.0,
            },
        );
        let fg_uip = ql_models::evaluate_farhi_gabaix_rare_disaster_exchange_rate_uip(
            &ql_models::FarhiGabaixRareDisasterExchangeRatePuzzleSpec {
                global_disaster_probability_p: 0.036 + credit_bump,
                world_disaster_recovery_b_star: 2.40,
                home_country_resilience_h: 0.15 - credit_bump,
                foreign_country_resilience_h_star: 0.45,
                resilience_mean_reversion_phi_h: 0.18,
                domestic_productivity_growth_g: 0.018,
                real_discount_rate_r_bar: r,
            },
        );

        hs_dur.equilibrium_long_real_yield * 100.0
            + fll_tips.tips_treasury_arbitrage_wedge_per_100
            + cdgy_cdo.super_senior_tranche_par_spread_bps * 0.01
            + tod_vol.jump_robust_spot_volatility * 10.0
            + acc_kva.total_bilateral_kva_plus_mva
            + alr_hp.equilibrium_futures_price * 0.1
            + bnp_fx.crash_adjusted_expected_carry_return * 100.0
            + by_asian.fast_gauss_discrete_asian_call
            + kps_ipca.ipca_precision_weighted_expected_return * 100.0
            + be_srisk.conditional_capital_shortfall_srisk * 0.1
            + abdl_rv.annualized_arfima_volatility_forecast * 10.0
            + fg_uip.expected_disaster_fx_carry_excess_return * 100.0
    }
    pub fn hanson_stein_greenwood_vayanos_duration_supply_fleckenstein_longstaff_lustig_tips_puzzle_collin_dufresne_goldstein_yang_super_senior_cdo_todorov_option_spot_volatility_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::hanson_stein_greenwood_vayanos_duration_supply_fleckenstein_longstaff_lustig_tips_puzzle_collin_dufresne_goldstein_yang_super_senior_cdo_todorov_option_spot_volatility_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn bauer_rudebusch_qe_signaling_boyarchenko_fuster_lucca_mbs_oas_azizpour_giesecke_schwenkler_default_clustering_bollerslev_todorov_jump_fear_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let br = ql_curves::evaluate_bauer_rudebusch_qe_signaling_term_premium(
            &ql_curves::BauerRudebuschQeSignalingTermPremiumSpec {
                shadow_short_rate_s0: r,
                effective_lower_bound_r_elb: 0.0,
                shadow_rate_volatility_sigma_s: 0.02 + inflation,
                lsap_purchase_shock_q: 0.35 + credit_bump,
                signaling_path_sensitivity_beta_sig: 0.45,
                portfolio_balance_sensitivity_beta_pb: 0.012,
                baseline_term_premium_tp0: 0.02,
                maturity_years_tau: 10.0,
            },
        );
        let bfl = ql_fixed_income::evaluate_boyarchenko_fuster_lucca_mortgage_spread_oas(
            &ql_fixed_income::BoyarchenkoFusterLuccaMortgageSpreadOasSpec {
                coupon_moneyness_m: 0.02 + credit_bump,
                interest_rate_volatility_sigma_r: 0.0115 + inflation,
                prepayment_incentive_slope_gamma: 12.5,
                prepayment_risk_smile_factor_xi: 0.42,
                dealer_balance_sheet_cost_s_cap: 0.0055 + credit_bump,
                originator_pipeline_markup_s_orig: 0.0065,
                effective_mbs_duration_d: 5.0,
            },
        );
        let ags = ql_credit::evaluate_azizpour_giesecke_schwenkler_default_clustering(
            &ql_credit::AzizpourGieseckeSchwenklerDefaultClusteringSpec {
                baseline_macro_intensity_lambda0: 0.015 + credit_bump,
                latent_frailty_intensity_y: 0.012 + inflation,
                contagion_self_excitation_delta: 0.035 + credit_bump,
                contagion_decay_speed_kappa: 1.25,
                recent_default_cluster_shock_n: 3.0,
                loss_given_default_lgd: 0.60,
                senior_tranche_attachment_k: 0.60,
                horizon_years_t: 5.0,
            },
        );
        let bt = ql_vol::evaluate_bollerslev_todorov_jump_tail_fear_premium(
            &ql_vol::BollerslevTodorovJumpTailFearPremiumSpec {
                physical_left_tail_scale_phi_minus_p: 0.0085,
                risk_neutral_left_tail_scale_phi_minus_q: 0.014 + credit_bump,
                physical_right_tail_scale_phi_plus_p: 0.006,
                risk_neutral_right_tail_scale_phi_plus_q: 0.008,
                left_tail_decay_exponent_alpha_minus: 2.6,
                right_tail_decay_exponent_alpha_plus: 3.1,
                tail_jump_cutoff_k0: 0.045,
                diffusive_variance_risk_premium_vrp_c: 0.0065,
            },
        );
        let gg = ql_xva::evaluate_ghamami_glasserman_clearing_incentive_mva(
            &ql_xva::GhamamiGlassermanClearingIncentiveMvaSpec {
                bilateral_netting_set_volatility_sigma_b: 140.0,
                ccp_multilateral_volatility_sigma_c: 95.0,
                bilateral_mpor_days_m_b: 10.0,
                ccp_mpor_days_m_c: 5.0,
                im_funding_spread_s_im: 0.0085,
                ccp_default_fund_cost_rate_c_df: 0.004,
                bilateral_capital_surcharge_c_kva: 0.0095 + credit_bump,
            },
        );
        let comm = ql_commodities::evaluate_szymanowska_de_roon_nijman_commodity_premia(
            &ql_commodities::SzymanowskaDeRoonNijmanCommodityPremiaSpec {
                nearby_log_basis_y1: -0.042 - inflation,
                curve_curvature_spreading_basis_y2: 0.015,
                spot_premium_basis_loading_beta_s: 1.35,
                term_premium_curvature_loading_beta_t1: 0.75,
                high_minus_low_basis_factor_f_carry: 0.068,
                contract_maturity_periods_n: 4.0,
            },
        );
        let fx = ql_fx::evaluate_menkhoff_sarno_schmeling_schrimpf_fx_carry_vol(
            &ql_fx::MenkhoffSarnoSchmelingSchrimpfFxCarryVolSpec {
                current_global_fx_volatility_sigma_t: 0.095 + credit_bump,
                expected_global_fx_volatility_sigma_hat: 0.082,
                carry_portfolio_rank_z: 0.85,
                volatility_beta_asymmetry_gamma: 1.40,
                global_vol_risk_price_lambda_v: -0.052,
                global_fx_bid_ask_shock_dba: 0.004,
                dollar_factor_expected_return_mu_dol: 0.015,
            },
        );
        let asian = ql_exotics::evaluate_milevsky_posner_reciprocal_gamma_asian_option(
            &ql_exotics::MilevskyPosnerReciprocalGammaAsianSpec {
                spot_price_s0: m.eq_spot,
                strike_price_k: m.eq_spot,
                risk_free_rate_r: r,
                dividend_yield_q: 0.015,
                volatility_sigma: m.eq_vol.max(0.15),
                maturity_years_t: 1.0,
            },
        );
        let sdf = ql_portfolio::evaluate_kozak_nagel_santosh_sdf_eigen_shrinkage(
            &ql_portfolio::KozakNagelSantoshSdfEigenShrinkageSpec {
                pc1_eigenvalue_d1: 0.085,
                pc2_eigenvalue_d2: 0.008,
                pc1_mean_return_mu1: 0.092,
                pc2_mean_return_mu2: 0.035,
                ridge_l2_penalty_gamma2: 0.025,
                lasso_l1_penalty_gamma1: 0.008,
            },
        );
        let ses = ql_portfolio::evaluate_acharya_pedersen_philippon_richardson_ses(
            &ql_portfolio::AcharyaPedersenPhilipponRichardsonSesSpec {
                initial_equity_capital_w0: 90.0,
                quasi_market_leverage_ratio_l0: 14.5,
                required_capital_ratio_z: 0.08,
                normal_tail_mes_5pct: 0.038,
                systemic_crisis_tail_multiplier_k: 12.5,
                systemic_crisis_probability_pi: 0.035,
                systemic_externality_weight_tau: 0.45,
            },
        );
        let rk = ql_dml::evaluate_barndorff_nielsen_hansen_lunde_shephard_realized_kernel(
            &ql_dml::BarndorffNielsenHansenLundeShephardRealizedKernelSpec {
                lag0_realized_variance_gamma0: 0.00048,
                lag1_realized_autocovariance_gamma1: -0.00014,
                lag2_realized_autocovariance_gamma2: -0.00002,
                parzen_kernel_bandwidth_h: 18.0,
                intraday_sample_size_n: 4680.0,
                integrated_quarticity_iq: 1.4e-7,
            },
        );
        let bp = ql_models::evaluate_brunnermeier_pedersen_margin_spiral_liquidity(
            &ql_models::BrunnermeierPedersenMarginSpiralLiquiditySpec {
                customer_order_imbalance_z0: 1.50,
                speculator_liquid_wealth_w: 4.20,
                baseline_margin_requirement_m0: 0.12,
                margin_illiquidity_sensitivity_psi: 0.35,
                funding_shadow_cost_phi: 0.85,
                fundamental_volatility_sigma_v: 0.18,
            },
        );
        br.qe_signaling_channel_change_bps * 0.05
            + br.qe_portfolio_balance_change_bps * 0.05
            + bfl.primary_secondary_mortgage_spread_bps * 0.05
            + ags.senior_tranche_clustered_loss_bps * 0.01
            + bt.total_variance_risk_premium * 100.0
            + gg.central_clearing_cost_saving * 5.0
            + comm.total_deferred_futures_risk_premium * 10.0
            + fx.conditional_realized_fx_excess_return * 10.0
            + asian.milevsky_posner_asian_call * 0.2
            + sdf.regularized_sdf_sharpe_ratio * 2.0
            + ses.pigouvian_systemic_risk_tax
            + rk.annualized_realized_kernel_volatility * 10.0
            + bp.equilibrium_market_illiquidity_lambda * 10.0
    }
    pub fn bauer_rudebusch_qe_signaling_boyarchenko_fuster_lucca_mbs_oas_azizpour_giesecke_schwenkler_default_clustering_bollerslev_todorov_jump_fear_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::bauer_rudebusch_qe_signaling_boyarchenko_fuster_lucca_mbs_oas_azizpour_giesecke_schwenkler_default_clustering_bollerslev_todorov_jump_fear_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn gurkaynak_sack_swanson_fomc_path_bao_pan_wang_bond_illiquidity_collin_dufresne_goldstein_martin_credit_determinants_andersen_fusari_todorov_left_tail_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let gss_fomc = ql_curves::evaluate_gurkaynak_sack_swanson_fomc_target_path_factors(
            &ql_curves::GurkaynakSackSwansonFomcTargetPathSpec {
                pre_fomc_treasury_yield_y0: r + 0.0115,
                fed_funds_target_surprise_dmp1: 0.0005 + credit_bump * 0.2,
                year_ahead_futures_surprise_ded4: 0.0022 + credit_bump * 0.5,
                target_to_path_projection_alpha: 0.72,
                target_factor_decay_kappa_t: 0.65,
                path_factor_hump_decay_kappa_p: 0.35,
                maturity_years_tau: 5.0,
            },
        );
        let bpw_bond =
            ql_fixed_income::evaluate_bao_pan_wang_corporate_bond_autocovariance_illiquidity(
                &ql_fixed_income::BaoPanWangBondAutocovarianceIlliquiditySpec {
                    lag1_log_price_autocovariance_cov1: -0.00011 - credit_bump * 0.005,
                    quoted_bid_ask_spread_s_ba: 0.0045 + credit_bump * 0.5,
                    market_vix_stress_sigma_vix: vol + credit_bump * 2.0,
                    bond_age_years_a: 3.5,
                    structural_default_spread_s_def: 0.0095 + credit_bump,
                    illiquidity_yield_loading_beta_gamma: 38.0,
                },
            );
        let cdgm_cred =
            ql_credit::evaluate_collin_dufresne_goldstein_martin_credit_spread_determinants(
                &ql_credit::CollinDufresneGoldsteinMartinCreditDeterminantsSpec {
                    firm_leverage_change_dl: 0.015 + credit_bump,
                    treasury_rate_change_dr: -0.0020,
                    yield_curve_slope_change_dslope: -0.0010,
                    vix_volatility_change_dvix: 0.018 + credit_bump * 2.0,
                    equity_jump_skew_change_djump: 0.012,
                    latent_common_credit_factor_f_cdgm: 0.0038 + credit_bump,
                    latent_factor_loading_beta_cdgm: 1.25,
                },
            );
        let aft_tail = ql_vol::evaluate_andersen_fusari_todorov_left_tail_jump_factor_surface(
            &ql_vol::AndersenFusariTodorovLeftTailFactorSpec {
                diffusive_spot_variance_v: vol * vol * 0.7,
                left_tail_jump_factor_u: 1.35 + credit_bump * 20.0,
                mean_left_jump_size_mu_j: -0.065,
                risk_neutral_tail_reversion_kappa_u: 1.80,
                tail_risk_premium_wedge_theta_u: 0.62,
                standardized_otm_put_moneyness_m: -1.50,
                maturity_years_tau: 0.25,
            },
        );
        let cc_ccp = ql_xva::evaluate_capponi_cheng_clearinghouse_margin_skin_in_game(
            &ql_xva::CapponiChengClearinghouseMarginSpec {
                member_position_volatility_sigma: 85.0 + credit_bump * 500.0,
                tail_loss_decay_alpha: 1.40,
                member_default_probability_pi: 0.025 + credit_bump,
                collateral_funding_cost_lambda_c: 0.0080 + credit_bump * 0.5,
                default_waterfall_penalty_gamma_d: 1.65,
                ccp_skin_in_the_game_share_s: 0.25,
            },
        );
        let krt_comm =
            ql_commodities::evaluate_kang_rouwenhorst_tang_hedger_speculator_commodity_premia(
                &ql_commodities::KangRouwenhorstTangTwoPremiumsSpec {
                    long_horizon_commercial_hedging_pressure_hp: 0.28 + inflation,
                    short_horizon_speculator_flow_dq: 0.045 + credit_bump,
                    hedging_pressure_risk_premium_beta_hp: 0.18,
                    liquidity_provision_reversal_beta_liq: 0.42,
                    commodity_futures_basis_b: -0.035 - inflation,
                    commodity_volatility_sigma: 0.24 + credit_bump,
                },
            );
        let lrv_dc = ql_fx::evaluate_lustig_roussanov_verdelhan_countercyclical_dollar_carry(
            &ql_fx::LustigRoussanovVerdelhanDollarCarrySpec {
                us_short_rate_r_usd: r,
                basket_foreign_short_rate_r_star: r + 0.018 + credit_bump,
                us_sdf_volatility_sigma_us: 0.42 + credit_bump * 5.0,
                foreign_sdf_volatility_sigma_star: 0.34,
                us_recession_macro_slowdown_z: 0.65 + credit_bump * 10.0,
                afd_predictability_slope_beta: 1.85,
            },
        );
        let gy_asian = ql_exotics::evaluate_geman_yor_bessel_laplace_asian_option(
            &ql_exotics::GemanYorBesselLaplaceAsianSpec {
                spot_price_s0: spot,
                strike_price_k: spot * 0.98,
                risk_free_rate_r: r + 0.02,
                dividend_yield_q: 0.015,
                volatility_sigma: vol,
                maturity_years_t: 1.0,
            },
        );
        let tz_comb = ql_portfolio::evaluate_tu_zhou_markowitz_talmud_combination(
            &ql_portfolio::TuZhouMarkowitzTalmudCombinationSpec {
                asset_count_n: 25.0,
                sample_size_t: 120.0,
                risk_aversion_gamma: 3.0 + credit_bump * 20.0,
                true_tangency_squared_sharpe_theta2: 0.28,
                naive_equal_weight_squared_sharpe_theta_ew2: 0.11,
                cross_sectional_mean_dispersion_d2: 0.045,
            },
        );
        let bfm_fast = ql_portfolio::evaluate_biais_foucault_moinas_equilibrium_fast_trading(
            &ql_portfolio::BiaisFoucaultMoinasFastTradingSpec {
                fast_search_gains_from_trade_g: 0.42,
                adverse_selection_rent_a: 0.28 + credit_bump * 5.0,
                fast_trading_technology_cost_c: 0.38,
                institutional_type_dispersion_sigma: 0.25,
                illiquidity_deadweight_multiplier_lambda: 0.35 + credit_bump * 2.0,
            },
        );
        let cop_uhf = ql_dml::evaluate_christensen_oomen_podolskij_uhf_preaveraged_jump_test(
            &ql_dml::ChristensenOomenPodolskijUhfJumpSpec {
                coarse_5min_realized_variance_rv5m: 0.000240 + credit_bump * 0.002,
                coarse_5min_bipower_variation_bv5m: 0.000212 + credit_bump * 0.001,
                uhf_preaveraged_quadratic_variation_pqv: 0.000232 + credit_bump * 0.001,
                uhf_preaveraged_bipower_variation_pbv: 0.000224 + credit_bump * 0.001,
                microstructure_noise_adjustment_omega2: 0.0000012,
                preaveraging_horizon_theta: 1.0,
            },
        );
        let gab_gran = ql_models::evaluate_gabaix_granular_residual_macro_volatility(
            &ql_models::GabaixGranularOriginsMacroVolatilitySpec {
                economy_firm_count_n: 1_000_000.0,
                firm_idiosyncratic_volatility_sigma_f: 0.12 + credit_bump,
                pareto_size_tail_exponent_zeta: 1.08,
                domar_input_output_multiplier_mu: 2.10,
                realized_granular_residual_gamma: 0.0085 + credit_bump,
            },
        );

        gss_fomc.post_fomc_treasury_yield * 10.0
            + bpw_bond.total_corporate_bond_spread_bps * 0.01
            + cdgm_cred.total_credit_spread_change_bps * 0.05
            + aft_tail.aft_otm_put_implied_volatility * 10.0
            + cc_ccp.total_clearing_social_cost * 0.5
            + krt_comm.two_premiums_sharpe_ratio * 5.0
            + lrv_dc.conditional_dollar_carry_expected_return * 10.0
            + gy_asian.geman_yor_asian_call_price * 0.2
            + tz_comb.combined_expected_out_of_sample_utility * 20.0
            + bfm_fast.fast_trading_overinvestment_wedge * 10.0
            + cop_uhf.spurious_coarse_jump_illusion_wedge * 10.0
            + gab_gran.granular_aggregate_gdp_volatility * 20.0
    }
    pub fn gurkaynak_sack_swanson_fomc_path_bao_pan_wang_bond_illiquidity_collin_dufresne_goldstein_martin_credit_determinants_andersen_fusari_todorov_left_tail_live_metric(
        &self,
    ) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::gurkaynak_sack_swanson_fomc_path_bao_pan_wang_bond_illiquidity_collin_dufresne_goldstein_martin_credit_determinants_andersen_fusari_todorov_left_tail_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
}
