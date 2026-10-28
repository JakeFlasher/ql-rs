impl DeskWorkstation {
    pub fn brigo_xccy_mtm_spec_pool_marshall_olkin_vix_vvix_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let xccy = ql_curves::evaluate_brigo_xccy_mtm_collateralized_basis_curve(
            &ql_curves::BrigoXccyMtmBasisCurveSpec {
                spot_fx_s0: 1.08,
                domestic_csa_rate_rd: r + 0.01,
                foreign_local_ois_rate_rf: r,
                fx_forward_quote_f0t: 1.11,
                mtm_xccy_par_basis_spread_bm: -0.0025 - credit_bump * 0.2,
                fx_vol_sigma_s: 0.09,
                foreign_rate_vol_sigma_rf: 0.008,
                fx_rate_corr_rho: -0.35,
                maturity_years_t: 2.0,
            },
        );
        let iopo = ql_fixed_income::evaluate_fabozzi_specified_pool_io_po_payup(
            &ql_fixed_income::FabozziSpecifiedPoolIoPoSpec {
                par_notional: 100.0,
                wac_coupon: 0.065,
                pass_through_coupon: 0.060,
                current_mortgage_rate: r + 0.015,
                discount_yield: r + 0.01,
                base_turnover_cpr: 0.06,
                max_refi_cpr: 0.42,
                s_curve_steepness_kappa: 120.0,
                spec_pool_burnout_dampener: 0.45,
            },
        );
        let mo = ql_credit::evaluate_lando_marshall_olkin_fatal_shock_basket(
            &ql_credit::LandoMarshallOlkinContagionSpec {
                idiosyncratic_intensity_lambda1: 0.018 + credit_bump,
                idiosyncratic_intensity_lambda2: 0.024 + credit_bump,
                fatal_common_shock_lambda12: 0.012 + credit_bump * 0.5,
                recovery_rate: 0.40,
                risk_free_rate: r,
                maturity_years_t: 5.0,
            },
        );
        let vix = ql_vol::evaluate_gatheral_bergomi_vix_futures_and_vvix_smile(
            &ql_vol::GatheralBergomiVixVvixSpec {
                forward_variance_swap_var: vol * vol,
                vvix_vol_of_vol_omega: 0.85,
                vix_option_strike_k: vol * 0.95,
                risk_free_rate: r,
                expiry_years_t: 0.25,
            },
        );
        let wwr = ql_xva::evaluate_gregory_hull_white_wrong_way_risk_cva(
            &ql_xva::GregoryHullWhiteWwrCvaSpec {
                baseline_exposure_mu: 12.0,
                exposure_volatility_sigma_x: 18.0,
                baseline_hazard_rate_lambda0: 0.025 + credit_bump,
                log_intensity_vol_sigma_lambda: 0.65,
                exposure_credit_corr_rho: 0.55,
                recovery_rate: 0.40,
                risk_free_rate: r,
                maturity_years_t: 3.0,
            },
        );
        let gs = ql_commodities::evaluate_geman_gibson_schwartz_commodity_futures(
            &ql_commodities::GemanGibsonSchwartzSpec {
                spot_price_s0: spot * 0.8,
                convenience_yield_delta0: 0.14 + inflation,
                long_run_convenience_alpha: 0.08,
                mean_reversion_kappa: 1.4,
                spot_volatility_sigma1: vol + 0.1,
                convenience_volatility_sigma2: 0.26,
                spot_convenience_corr_rho: 0.65,
                risk_free_rate: r,
                maturity_years_tau: 1.5,
            },
        );
        let fva = ql_fx::evaluate_clark_fx_forward_volatility_agreement(
            &ql_fx::ClarkFxForwardVolAgreementSpec {
                spot_fx: 1.08,
                domestic_rate_rd: r + 0.01,
                foreign_rate_rf: r,
                front_expiry_t1: 0.5,
                back_expiry_t2: 1.5,
                atm_vol_t1: 0.085,
                atm_vol_t2: 0.098 + credit_bump,
                smile_convexity_adj_bps: -18.0,
            },
        );
        let ch = ql_exotics::evaluate_rubinstein_simple_chooser_option(
            &ql_exotics::RubinsteinChooserOptionSpec {
                spot_price: spot,
                strike_price: 100.0,
                risk_free_rate: r,
                dividend_yield: 0.02,
                volatility: vol,
                choice_date_tc: 0.4,
                final_maturity_t: 1.0,
            },
        );
        let flam = ql_portfolio::evaluate_grinold_kahn_flam_with_transfer_coefficient(
            &ql_portfolio::GrinoldKahnFlamTransferSpec {
                information_coefficient_ic: 0.06,
                nominal_breadth_n: 200.0,
                cross_sectional_signal_corr_rho: 0.12 + credit_bump,
                active_weights_std_adj: [0.45, 0.30, -0.20],
                unconstrained_optimal_weights_std: [0.55, 0.25, -0.35],
                active_risk_aversion_lambda: 2.5,
            },
        );
        let es = ql_portfolio::evaluate_meucci_expected_shortfall_euler_decomposition(
            &ql_portfolio::MeucciExpectedShortfallEulerSpec {
                weights: [0.45, 0.35, 0.20],
                expected_returns: [0.06, 0.05, 0.035],
                asset_volatilities: [vol, vol * 0.85, 0.10],
                pairwise_corr_rho: 0.35 + credit_bump,
                confidence_alpha: 0.975,
                normal_quantile_z_alpha: 1.959963984540054,
                portfolio_skewness_gamma1: -0.45,
                portfolio_excess_kurtosis_gamma2: 1.5,
            },
        );
        let js = ql_dml::evaluate_hastie_james_stein_empirical_bayes_sure(
            &ql_dml::HastieJamesSteinSureSpec {
                sample_means_y: [0.08 + inflation, 0.03, -0.02 - credit_bump, 0.11],
                grand_prior_target_mu0: 0.04,
                noise_variance_sigma2: 0.0025,
                singular_values_squared: [4.2, 2.5, 1.1, 0.4],
                ridge_penalty_lambda: 0.8,
            },
        );
        let cc = ql_models::evaluate_campbell_cochrane_external_habit_sdf(
            &ql_models::CampbellCochraneExternalHabitSpec {
                utility_curvature_gamma: 2.0,
                consumption_growth_mean_gc: 0.0189,
                consumption_growth_vol_sigmac: 0.015,
                log_surplus_persistence_phis: 0.87,
                subjective_discount_rate_rho_time: 0.0116,
                current_log_surplus_deviation_ds: -0.10 - credit_bump * 2.0,
            },
        );

        xccy.fx_implied_foreign_csa_df_pf
            + iopo.specified_pool_payup_32nds * 0.01
            + mo.second_to_default_par_spread_bps * 0.001
            + vix.black76_vix_call_price
            + wwr.wwr_adjusted_cva * 0.1
            + gs.gibson_schwartz_futures_price * 0.01
            + fva.forward_start_atm_straddle_pct
            + ch.rubinstein_chooser_price * 0.01
            + flam.expected_value_added_va
            + es.cornish_fisher_tail_es
            + js.stein_unbiased_risk_estimate_sure * 10.0
            + cc.conditional_equity_risk_premium
    }
    pub fn brigo_xccy_mtm_spec_pool_marshall_olkin_vix_vvix_live_metric(&self) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::brigo_xccy_mtm_spec_pool_marshall_olkin_vix_vvix_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn brigo_ois_fallback_collared_frn_cds_fep_spark_prdc_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let ois = ql_curves::evaluate_brigo_ois_compounded_in_arrears_and_fallback(
            &ql_curves::BrigoOisInArrearsFallbackSpec {
                ois_df_start_p0t1: (-r).exp(),
                ois_df_end_p0t2: (-r * 1.5).exp(),
                accrual_year_fraction_delta: 0.5,
                short_rate_vol_sigma_r: 0.012 + credit_bump * 0.2,
                mean_reversion_a: 0.15,
                isda_historical_fallback_spread: 0.0026161,
                realized_accrued_rfr_rate: r + 0.005,
                elapsed_accrual_fraction_w: 0.4,
            },
        );
        let frn = ql_fixed_income::evaluate_fabozzi_collared_frn_discount_margin(
            &ql_fixed_income::FabozziCollaredFrnDiscountMarginSpec {
                par_face: 100.0,
                index_rate_r: r,
                quoted_margin_qm: 0.012,
                discount_margin_dm: 0.015 + credit_bump,
                cap_strike: 0.065,
                floor_strike: 0.035,
                rate_normal_vol_sigma: 0.011,
                time_to_next_reset_tau1: 0.25,
            },
        );
        let cdsw = ql_credit::evaluate_schonbucher_cds_swaption_and_fep(
            &ql_credit::SchonbucherCdsSwaptionFepSpec {
                hazard_rate_lambda: 0.022 + credit_bump,
                recovery_rate: 0.40,
                risk_free_rate: r,
                option_expiry_te: 1.0,
                swap_tenor_tm: 5.0,
                strike_spread_k: 0.013,
                spread_lognormal_vol_sigma: 0.45,
            },
        );
        let berg = ql_vol::evaluate_bergomi_two_factor_skew_term_structure(
            &ql_vol::BergomiTwoFactorSkewTermStructureSpec {
                flat_forward_variance_xi0: vol * vol,
                vol_of_vol_omega: 1.8,
                mixing_weight_theta: 0.35,
                fast_mean_reversion_k1: 6.5,
                slow_mean_reversion_k2: 0.35,
                factor_corr_rho12: 0.25,
                spot_fast_corr_rho_s1: -0.75,
                spot_slow_corr_rho_s2: -0.45,
                maturity_years_t: 3.0,
            },
        );
        let saccr = ql_xva::evaluate_gregory_sa_ccr_regulatory_ead(
            &ql_xva::GregorySaCcrRegulatoryEadSpec {
                trade_notional_d: 1000.0,
                current_mtm_value_v: -8.0 + credit_bump * 100.0,
                posted_collateral_c: 4.0,
                swap_start_years_s: 1.0,
                swap_end_years_e: 6.0,
                forward_rate_p: r + 0.005,
                option_strike_k: 0.035,
                supervisory_option_vol: 0.50,
                supervisory_factor_sf: 0.005,
            },
        );
        let spk = ql_commodities::evaluate_eydeland_clean_spark_spread_option(
            &ql_commodities::EydelandCleanSparkSpreadOptionSpec {
                forward_power_price_fp: spot * 0.68,
                forward_gas_price_fg: 7.2 + inflation * 10.0,
                plant_heat_rate_h: 7.5,
                fixed_vom_and_carbon_k: 8.5,
                power_volatility_sigma_p: vol + 0.2,
                gas_volatility_sigma_g: 0.36,
                power_gas_corr_rho: 0.72,
                risk_free_rate: r,
                expiry_years_t: 0.5,
            },
        );
        let prdc = ql_fx::evaluate_wystup_prdc_three_factor_coupon(
            &ql_fx::WystupPrdcThreeFactorCouponSpec {
                initial_spot_fx_s0: 105.0,
                current_spot_fx_st: 108.0 - credit_bump * 50.0,
                foreign_coupon_rate_cf: 0.055,
                domestic_strike_coupon_cd: 0.035,
                domestic_rate_rd: 0.010,
                foreign_rate_rf: r + 0.01,
                spot_fx_vol_sigma_s: 0.11,
                dom_rate_vol_sigma_rd: 0.007,
                for_rate_vol_sigma_rf: 0.012,
                corr_fx_dom_rho_sd: 0.25,
                corr_fx_for_rho_sf: -0.40,
                maturity_years_t: 5.0,
            },
        );
        let comp = ql_exotics::evaluate_geske_compound_call_and_put_on_call(
            &ql_exotics::GeskeCompoundOptionSpec {
                spot_price_s0: spot,
                compound_strike_k1: 6.5,
                underlying_strike_k2: 102.0,
                risk_free_rate: r,
                dividend_yield: 0.015,
                volatility: vol,
                compound_expiry_t1: 0.5,
                underlying_expiry_t2: 1.5,
            },
        );
        let mpir = ql_portfolio::evaluate_qian_multi_period_alpha_decay_ir(
            &ql_portfolio::QianMultiPeriodAlphaDecayIrSpec {
                initial_ic0: 0.075,
                alpha_decay_rate_kappa: 2.0 + credit_bump * 10.0,
                breadth_br: 180.0,
                proportional_tcost_rate_ctc: 0.08,
                active_risk_budget_sigma_a: 0.04,
            },
        );
        let enb = ql_portfolio::evaluate_roncalli_meucci_diversification_and_enb(
            &ql_portfolio::RoncalliMeucciDiversificationEnbSpec {
                weights: [0.30, 0.35, 0.35],
                asset_volatilities: [vol, vol * 0.8, 0.12],
                corr_01: 0.25 + credit_bump,
                corr_02: 0.10,
                corr_12: 0.30,
            },
        );
        let vecm = ql_dml::evaluate_tsay_johansen_vecm_cointegration(
            &ql_dml::TsayJohansenVecmCointegrationSpec {
                cointegrating_hedge_ratio_beta: 1.15,
                error_correction_speed_alpha1: -0.18 - credit_bump,
                error_correction_speed_alpha2: 0.08,
                current_spread_deviation_zt: 1.4,
                spread_innovation_vol_sigma_eps: 0.25,
                canonical_eigenvalues_lambda: [0.16, 0.03],
                sample_size_t: 250.0,
            },
        );
        let lrr = ql_models::evaluate_bansal_yaron_long_run_risks_sdf(
            &ql_models::BansalYaronLongRunRisksSpec {
                relative_risk_aversion_gamma: 7.5 + credit_bump * 20.0,
                elasticity_intertemporal_sub_psi: 1.5,
                campbell_shiller_kappa1: 0.997,
                growth_persistence_rho_x: 0.979,
                volatility_persistence_nu_sigma: 0.987,
                growth_shock_scale_phi_e: 0.044,
                baseline_consumption_vol_sigma: 0.027 + inflation * 0.1,
                vol_of_vol_sigma_w: 0.00023,
            },
        );

        ois.seasoned_period_blended_rfr_rate
            + frn.collared_frn_price * 0.01
            + cdsw.non_knockout_payer_swaption_bps * 0.001
            + berg.atmf_implied_vol_skew_slope.abs()
            + saccr.sa_ccr_exposure_at_default_ead * 0.01
            + spk.bjerksund_stensland_spark_call * 0.01
            + prdc.prdc_coupon_present_value
            + comp.call_on_call_price * 0.01
            + mpir.net_active_value_added
            + enb.shannon_entropy_effective_bets_enb * 0.1
            + vecm.mean_reversion_half_life_periods * 0.1
            + lrr.total_consumption_claim_risk_premium
    }
    pub fn brigo_ois_fallback_collared_frn_cds_fep_spark_prdc_live_metric(&self) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::brigo_ois_fallback_collared_frn_cds_fep_spark_prdc_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn andersen_cms_special_repo_cds_upfront_ssr_kva_crack_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let cms = ql_curves::evaluate_andersen_piterbarg_cms_replication_convexity(
            &ql_curves::AndersenPiterbargCmsReplicationSpec {
                forward_swap_rate_s0: r + 0.005,
                swap_tenor_years_n: 10.0,
                payment_frequency_m: 2.0,
                fixing_expiry_te: 5.0,
                normal_swaption_vol_sigma_n: 0.0085 + credit_bump * 0.1,
                ois_spread_delta_r: 0.0015,
                mean_reversion_speed_a: 0.04,
            },
        );
        let repo = ql_fixed_income::evaluate_tuckman_special_repo_fail_penalty_ctd(
            &ql_fixed_income::TuckmanSpecialRepoFailPenaltyCtdSpec {
                general_collateral_rate_gc: r + 0.01,
                tmpg_fail_penalty_rate_p: 0.030,
                issue_short_demand_ratio_d: 1.4 + credit_bump * 20.0,
                lendable_supply_elasticity_k: 0.55,
                bond_clean_price: 98.5,
                accrued_interest_at_spot: 0.85,
                coupon_rate_annual: 0.040,
                futures_invoice_price_at_delivery: 99.65,
                holding_period_year_frac_tau: 0.25,
            },
        );
        let cds_uf = ql_credit::evaluate_okane_isda_standard_cds_upfront_triangle(
            &ql_credit::OKaneIsdaStandardCdsUpfrontSpec {
                notional_amount: 1000.0,
                market_par_spread_s: 0.0185 + credit_bump,
                standard_running_coupon_c: 0.0100,
                recovery_rate_r: 0.40,
                ois_zero_rate_r: r,
                maturity_years_t: 5.0,
                accrued_fraction_alpha: 0.35,
            },
        );
        let ssr = ql_vol::evaluate_gatheral_ssr_tanaka_stop_loss_hedging(
            &ql_vol::GatheralSsrTanakaStopLossSpec {
                spot_price_s0: spot,
                strike_price_k: 100.0,
                risk_free_rate_r: r,
                atm_implied_vol_sigma0: vol,
                atm_skew_slope_dsigma_dk: -0.18,
                spot_vol_regression_beta: -0.24 - credit_bump * 2.0,
                maturity_years_t: 0.5,
                rebalancing_steps_n: 252.0,
            },
        );
        let kva = ql_xva::evaluate_gregory_saccr_kva_regulatory_capital(
            &ql_xva::GregorySaccrKvaRegulatoryCapitalSpec {
                initial_sa_ccr_ead0: 150.0 + credit_bump * 500.0,
                counterparty_risk_weight_rw: 0.75,
                pillar_1_capital_ratio_k: 0.105,
                cva_capital_add_on_multiplier: 0.35,
                shareholder_hurdle_rate_hk: 0.11,
                risk_free_discount_rate_r: r,
                exposure_amortization_decay_mu: 0.18,
                portfolio_maturity_years_t: 5.0,
            },
        );
        let crk = ql_commodities::evaluate_eydeland_crack_spread_three_asset_kirk(
            &ql_commodities::EydelandThreeAssetCrackSpreadSpec {
                crude_forward_barrel_fc: spot * 0.76,
                gasoline_forward_barrel_fg: spot * 0.94 + inflation * 20.0,
                distillate_forward_barrel_fh: spot * 0.98,
                fixed_refining_strike_k: 6.5,
                crude_vol_sigma_c: vol + 0.1,
                gasoline_vol_sigma_g: 0.38,
                distillate_vol_sigma_h: 0.36,
                corr_gas_dist_rho_gh: 0.82,
                corr_product_crude_rho_pc: 0.86,
                risk_free_rate_r: r,
                expiry_years_t: 0.5,
            },
        );
        let prdc_cap =
            ql_fx::evaluate_wystup_fx_prdc_coupon_convexity(&ql_fx::WystupFxPrdcCallableCapSpec {
                spot_fx_s0: 108.0 - credit_bump * 40.0,
                initial_fx_s_init: 105.0,
                foreign_coupon_cf: 0.055,
                domestic_deduction_cd: 0.035,
                cap_rate_k_cap: 0.030,
                domestic_rate_rd: 0.012,
                foreign_rate_rf: r + 0.01,
                fx_vol_sigma_s: 0.115,
                dom_rate_vol_sigma_d: 0.008,
                fx_dom_corr_rho_sd: 0.35,
                coupon_horizon_t: 7.0,
            });
        let eso = ql_exotics::evaluate_haug_eso_vesting_barrier_dilution(
            &ql_exotics::HaugEsoVestingBarrierDilutionSpec {
                spot_price_s0: spot,
                strike_price_k: 100.0,
                risk_free_rate_r: r,
                dividend_yield_q: 0.015,
                volatility_sigma: vol,
                contractual_maturity_t: 10.0,
                vesting_period_tv: 3.0,
                forfeiture_hazard_lambda_f: 0.06 + credit_bump,
                suboptimal_exercise_multiple_m: 1.8,
                grant_to_shares_ratio_gamma: 0.05,
            },
        );
        let erc = ql_portfolio::evaluate_qian_risk_parity_spinu_log_barrier(
            &ql_portfolio::QianSpinuRiskParityLogBarrierSpec {
                asset_volatilities: [vol, vol * 0.7, 0.08 + credit_bump],
                risk_budgets_b: [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
                corr_01: 0.25,
                corr_02: -0.10,
                corr_12: 0.15,
            },
        );
        let cvar = ql_portfolio::evaluate_rockafellar_uryasev_cvar_minimization(
            &ql_portfolio::RockafellarUryasevCvarAuxiliarySpec {
                portfolio_weights: [0.6, 0.4],
                scenario_losses_asset0: [-0.02, 0.01, 0.04 + credit_bump, 0.09 + credit_bump],
                scenario_losses_asset1: [-0.01, 0.005, 0.02, 0.05],
                confidence_alpha: 0.75,
                smoothing_epsilon: 0.002,
            },
        );
        let pls =
            ql_dml::evaluate_htf_pls_vs_pcr_krylov_shrinkage(&ql_dml::HtfPlsKrylovShrinkageSpec {
                pc_eigenvalues_d2: [4.5 + credit_bump * 10.0, 1.8, 0.4],
                ols_pc_projections_u: [0.8, 1.4, 1.1],
                ridge_penalty_lambda: 0.6,
                noise_variance_sigma2: 0.05,
            });
        let fomc = ql_models::evaluate_piazzesi_swanson_fomc_futures_hike_tree(
            &ql_models::PiazzesiSwansonFomcFuturesHikeSpec {
                current_target_fed_funds_r0: r,
                futures_implied_month_avg_rate_f0: r + 0.0012 + inflation * 0.02,
                meeting_day_of_month_d: 15.0,
                total_days_in_month_n: 30.0,
                standard_hike_step_delta: 0.0025,
                piazzesi_swanson_term_premium_bps: 4.5 + credit_bump * 100.0,
                next_meeting_futures_rate_f1: r + 0.0038,
            },
        );

        cms.convexity_adjusted_cms_rate
            + repo.net_basis_after_specialness * 0.1
            + cds_uf.cash_settlement_upfront_amount * 0.01
            + ssr.minimum_variance_smile_delta
            + kva.lifetime_capital_valuation_adjustment_kva * 0.1
            + crk.crack_spread_call_price_per_bbl * 0.01
            + prdc_cap.capped_prdc_coupon_pv
            + eso.diluted_per_option_grant_cost * 0.01
            + erc.portfolio_volatility
            + cvar.minimized_auxiliary_cvar
            + pls.pls1_fitted_norm_sq * 0.05
            + fomc.physical_hike_probability_p
    }
    pub fn andersen_cms_special_repo_cds_upfront_ssr_kva_crack_live_metric(&self) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::andersen_cms_special_repo_cds_upfront_ssr_kva_crack_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn darbyshire_step_ois_cb_soft_call_cdx_skew_malz_fly_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let ois_turn = ql_curves::evaluate_darbyshire_central_bank_step_ois_and_turn(
            &ql_curves::DarbyshireCentralBankStepOisTurnSpec {
                current_overnight_ois_r0: r,
                meeting_1_time_years_t1: 0.15,
                meeting_1_expected_step_bps: 22.0 + credit_bump * 200.0,
                meeting_2_time_years_t2: 0.35,
                meeting_2_expected_step_bps: 18.0,
                turn_of_year_spike_bps: 35.0,
                turn_effective_day_weight_tau: 3.0 / 360.0,
                horizon_years_t: 0.50,
            },
        );
        let cb_mw = ql_fixed_income::evaluate_despiegeleer_cb_soft_call_make_whole(
            &ql_fixed_income::DeSpiegeleerCbSoftCallMakeWholeSpec {
                spot_price_s0: spot,
                par_value: 100.0,
                conversion_ratio_cr: 1.0,
                soft_call_trigger_multiple: 1.30,
                make_whole_max_bonus_shares: 0.18,
                coupon_rate_c: 0.025,
                risky_bond_yield_y: r + 0.015 + credit_bump,
                risk_free_rate_r: r,
                dividend_and_borrow_cost_q: 0.018,
                equity_volatility_sigma: vol,
                maturity_years_t: 4.0,
            },
        );
        let cdx = ql_credit::evaluate_okane_cds_index_intrinsic_skew_basis(
            &ql_credit::OKaneCdsIndexIntrinsicSkewSpec {
                constituent_spreads_s: [
                    0.0060 + credit_bump * 0.5,
                    0.0120 + credit_bump,
                    0.0300 + credit_bump * 1.5,
                ],
                market_quoted_index_spread: 0.0155 + credit_bump,
                standard_index_coupon_c: 0.0100,
                recovery_rate_r: 0.40,
                ois_discount_rate_r: r,
                maturity_years_t: 5.0,
            },
        );
        let vswp = ql_vol::evaluate_gatheral_varswap_log_strip_tail_truncation(
            &ql_vol::GatheralVarSwapTruncationJumpSpec {
                forward_price_f0: spot,
                diffusive_vol_sigma: vol,
                lower_cutoff_moneyness_kl_over_f: 0.65,
                upper_cutoff_moneyness_ku_over_f: 1.40,
                jump_intensity_lambda_j: 0.35 + credit_bump * 5.0,
                mean_jump_log_size_mu_j: -0.12,
                jump_log_vol_sigma_j: 0.08,
                maturity_years_t: 0.5,
            },
        );
        let fva_ov = ql_xva::evaluate_gregory_albanese_fva_fca_fba_overlap(
            &ql_xva::GregoryAlbaneseFvaOverlapSpec {
                expected_positive_exposure_epe: 42.0,
                expected_negative_exposure_ene: 28.0,
                bank_cds_hazard_rate_lambda_b: 0.015 + credit_bump,
                bank_recovery_rate_rb: 0.40,
                bond_cds_liquidity_basis_s_liq: 0.0045,
                treasury_deposit_spread_s_dep: 0.0035,
                counterparty_survival_weight: 0.94,
                risk_free_rate_r: r,
                maturity_years_t: 5.0,
            },
        );
        let wkg = ql_commodities::evaluate_geman_working_curve_inventory_convenience_yield(
            &ql_commodities::GemanWorkingInventoryConvenienceSpec {
                spot_commodity_price_s0: spot * 0.82 + inflation * 20.0,
                normalized_inventory_i_over_icrit: 0.55,
                stockout_convenience_yield_y0: 0.32,
                abundance_convenience_floor_yinf: 0.01,
                working_curve_steepness_kappa: 1.8,
                physical_storage_cost_rate_c: 0.04,
                risk_free_rate_r: r,
                baseline_spot_vol_sigma0: vol,
                scarcity_vol_amplification_eta: 0.65,
                futures_maturity_t: 1.0,
            },
        );
        let fxfly = ql_fx::evaluate_wystup_malz_fx_broker_fly_smile_inversion(
            &ql_fx::WystupMalzFxSmileInversionSpec {
                spot_fx_s0: 1.085 - credit_bump * 0.5,
                domestic_rate_rd: r + 0.005,
                foreign_rate_rf: 0.030,
                atm_dns_vol_sigma_atm: 0.085 + credit_bump,
                risk_reversal_25d_rr: -0.012,
                butterfly_25d_bf: 0.0035,
                expiry_years_t: 0.5,
            },
        );
        let lkb = ql_exotics::evaluate_goldman_sosin_gatto_lookback_reflection(
            &ql_exotics::GoldmanSosinGattoLookbackSpec {
                spot_price_s0: spot,
                realized_minimum_smin: spot * 0.92,
                realized_maximum_smax: spot * 1.06,
                fixed_strike_k: 100.0,
                risk_free_rate_r: r,
                dividend_yield_q: 0.015,
                volatility_sigma: vol,
                maturity_years_t: 1.0,
            },
        );
        let lw = ql_portfolio::evaluate_ledoit_wolf_constant_correlation_shrinkage(
            &ql_portfolio::LedoitWolfConstantCorrelationSpec {
                sample_volatilities: [vol, vol * 0.8, 0.14 + credit_bump],
                sample_correlations: [0.65, 0.15, 0.40],
                asymptotic_pi_hat: 0.045,
                asymptotic_rho_hat: 0.012,
                sample_observations_t: 60.0,
            },
        );
        let ac = ql_portfolio::evaluate_almgren_chriss_cara_optimal_execution(
            &ql_portfolio::AlmgrenChrissCaraExecutionSpec {
                initial_shares_x0: 100.0,
                liquidation_horizon_t: 1.0,
                asset_price_volatility_sigma: vol,
                temporary_impact_eta: 0.02 + credit_bump,
                permanent_impact_gamma: 0.005,
                cara_risk_aversion_lambda: 0.5,
            },
        );
        let estar = ql_dml::evaluate_tsay_star_threshold_autoregression_band(
            &ql_dml::TsayEstarThresholdAutoregressionSpec {
                current_mispricing_z: 1.85 + credit_bump * 10.0,
                transaction_cost_threshold_c: 0.90,
                transition_smoothness_gamma: 0.85,
                inner_band_reversion_speed_kappa_in: 0.04,
                outer_arbitrage_reversion_speed_kappa_out: 0.38,
                innovation_volatility_sigma_eps: 0.22,
            },
        );
        let acm = ql_models::evaluate_acm_cochrane_piazzesi_affine_term_premium(
            &ql_models::AcmCochranePiazzesiTermPremiumSpec {
                forward_rates_1y_to_5y: [
                    r,
                    r + 0.003,
                    r + 0.007 + inflation * 0.05,
                    r + 0.005,
                    r + 0.004,
                ],
                tent_weights_gamma: [-1.2, 0.4, 2.1, 0.5, -1.5],
                long_run_neutral_short_rate_r_star: 0.035,
                physical_var_mean_reversion_phi: 0.22,
                market_price_of_level_risk_lambda0: 0.35,
                market_price_of_slope_risk_lambda1: 0.80,
                horizon_years_n: 10.0,
            },
        );

        ois_turn.all_in_discount_factor_p0t
            + cb_mw.convertible_bond_fair_value * 0.01
            + cdx.rpv01_weighted_intrinsic_spread * 10.0
            + vswp.total_fair_variance_swap_strike
            + fva_ov.non_overlapping_net_fva_plus_dva * 0.1
            + wkg.storage_equilibrium_futures_price * 0.01
            + fxfly.inverted_25d_call_strike_k25c
            + lkb.floating_strike_lookback_call * 0.01
            + lw.equal_weight_shrunk_variance * 10.0
            + ac.cara_certainty_equivalent_cost * 0.01
            + estar.local_regime_half_life_periods * 0.1
            + acm.fitted_10y_nominal_yield * 10.0
    }
    pub fn darbyshire_step_ois_cb_soft_call_cdx_skew_malz_fly_live_metric(&self) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::darbyshire_step_ois_cb_soft_call_cdx_skew_malz_fly_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn henrard_tenor_basis_msr_recapture_cdo_base_corr_kiko_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let tb = ql_curves::evaluate_henrard_tenor_basis_multiplicative_spread(
            &ql_curves::HenrardTenorBasisMultiplicativeSpreadSpec {
                ois_discount_rate_r: r,
                forward_3m_period1_f1: r + 0.003,
                forward_3m_period2_f2: r + 0.005,
                quoted_forward_6m_f6: r + 0.0065 + credit_bump * 0.4,
                vol_3m_period1_sigma1: vol * 0.85,
                vol_3m_period2_sigma2: vol * 0.90,
                subperiod_correlation_rho12: 0.85,
                start_time_years_t0: 1.0,
            },
        );
        let msr = ql_fixed_income::evaluate_fabozzi_agency_msr_valuation(
            &ql_fixed_income::FabozziAgencyMsrValuationSpec {
                gross_servicing_fee_rate: 0.0025,
                ancillary_float_income_rate: 0.0004,
                annual_servicing_cost_rate: 0.0006,
                wac_mortgage_coupon: 0.060,
                current_primary_mortgage_rate: r + 0.015,
                base_turnover_cpr: 0.06,
                max_refi_cpr: 0.42,
                refi_scurve_steepness_kappa: 120.0,
                lender_recapture_fraction_alpha: 0.28,
                ois_discount_plus_oas_rate: r + 0.035 + credit_bump,
            },
        );
        let cdo = ql_credit::evaluate_okane_cdo_base_correlation_tranche(
            &ql_credit::OKaneCdoBaseCorrelationTrancheSpec {
                portfolio_hazard_rate_lambda: 0.018 + credit_bump * 1.2,
                recovery_rate_r: 0.40,
                attachment_point_k1: 0.03,
                detachment_point_k2: 0.07,
                base_correlation_k1_rho1: 0.24,
                base_correlation_k2_rho2: 0.36,
                ois_discount_rate_r: r,
                maturity_years_t: 5.0,
            },
        );
        let fwd_sm = ql_vol::evaluate_gatheral_forward_start_cliquet_smile(
            &ql_vol::GatheralForwardStartCliquetSmileSpec {
                spot_price_s0: spot,
                reset_strike_moneyness_alpha: 1.02,
                reset_time_years_t1: 0.50,
                maturity_time_years_t2: 1.50,
                forward_initial_variance_v0: vol * vol,
                mean_reversion_speed_kappa: 1.8,
                vol_of_vol_eta: 0.55 + credit_bump * 5.0,
                spot_vol_correlation_rho: -0.65,
                risk_free_rate_r: r,
                dividend_yield_q: 0.015,
            },
        );
        let csa_mta = ql_xva::evaluate_gregory_pykhtin_csa_threshold_mta_cva(
            &ql_xva::GregoryPykhtinCsaThresholdMtaCvaSpec {
                uncollateralized_exposure_vol_sigma_v: 35.0 + credit_bump * 100.0,
                current_mtm_value_v0: 12.0,
                csa_threshold_h: 15.0,
                minimum_transfer_amount_mta: 2.5,
                independent_amount_ia: 4.0,
                margin_period_of_risk_days: 10.0,
                counterparty_hazard_rate_lambda: 0.022 + credit_bump,
                recovery_rate_r: 0.40,
                ois_discount_rate_r: r,
                horizon_years_t: 3.0,
            },
        );
        let swing = ql_commodities::evaluate_eydeland_gas_swing_take_or_pay(
            &ql_commodities::EydelandGasSwingTakeOrPaySpec {
                forward_gas_prices_f: [
                    3.20 + inflation * 5.0,
                    3.85 + inflation * 6.0,
                    3.45 + credit_bump * 8.0,
                ],
                contract_strike_price_k: 3.30,
                min_period_volume_qmin: 0.50,
                max_period_volume_qmax: 1.50,
                min_cumulative_acq_qmin_tot: 2.20,
                max_cumulative_acq_qmax_tot: 3.80,
                shortfall_makeup_penalty_per_unit: 0.85,
                spot_gas_volatility_sigma: 0.45,
                risk_free_rate_r: r,
            },
        );
        let kiko =
            ql_fx::evaluate_wystup_fx_window_kiko_barrier(&ql_fx::WystupFxWindowKikoBarrierSpec {
                spot_fx_s0: 1.085 - credit_bump * 0.5,
                strike_fx_k: 1.080,
                lower_knock_in_barrier_l: 1.020,
                upper_knock_out_barrier_u: 1.155,
                window_start_years_t1: 0.15,
                window_end_years_t2: 0.75,
                maturity_years_t: 1.00,
                domestic_rate_rd: r + 0.005,
                foreign_rate_rf: 0.030,
                volatility_sigma: 0.095 + credit_bump,
                upper_ko_rebate_r: 0.0080,
            });
        let stulz = ql_exotics::evaluate_stulz_two_asset_rainbow_option(
            &ql_exotics::StulzTwoAssetRainbowOptionSpec {
                spot_asset_1_s1: spot,
                spot_asset_2_s2: spot * 1.05,
                strike_price_k: 98.0,
                vol_asset_1_sigma1: vol,
                vol_asset_2_sigma2: vol * 1.15,
                correlation_rho: 0.45,
                dividend_yield_1_q1: 0.015,
                dividend_yield_2_q2: 0.020,
                risk_free_rate_r: r,
                maturity_years_t: 1.0,
            },
        );
        let jm = ql_portfolio::evaluate_jagannathan_ma_no_short_sale_shrinkage(
            &ql_portfolio::JagannathanMaCovarianceShrinkageSpec {
                asset_volatilities: [vol * 1.2, vol * 0.9, 0.14 + credit_bump],
                correlation_12: 0.85,
                correlation_13: 0.25,
                correlation_23: 0.30,
                weight_upper_cap_u: 0.65,
            },
        );
        let ow = ql_portfolio::evaluate_obizhaeva_wang_transient_lob_execution(
            &ql_portfolio::ObizhaevaWangTransientLobExecutionSpec {
                total_order_size_x0: 100.0,
                execution_horizon_t: 1.0,
                lob_depth_density_q0: 25.0,
                permanent_impact_gamma: 0.008,
                lob_resilience_speed_rho: 3.2 - credit_bump * 10.0,
                asset_volatility_sigma: vol,
                risk_aversion_lambda: 0.15,
            },
        );
        let hac = ql_dml::evaluate_newey_west_andrews_hac_variance(
            &ql_dml::NeweyWestAndrewsHacVarianceSpec {
                sample_variance_gamma0: 0.040 + credit_bump,
                autocovariance_lag1_gamma1: 0.022,
                autocovariance_lag2_gamma2: 0.012,
                autocovariance_lag3_gamma3: 0.006,
                sample_size_n: 250.0,
                ols_point_estimate_beta: 0.035,
            },
        );
        let gab = ql_models::evaluate_gabaix_rare_disaster_resilience(
            &ql_models::GabaixRareDisasterResilienceSpec {
                disaster_probability_p: 0.018 + credit_bump * 0.5,
                consumption_recovery_in_disaster_b: 0.72,
                dividend_recovery_in_disaster_f: 0.55,
                crra_risk_aversion_gamma: 4.0,
                time_preference_rate_rho: 0.025,
                normal_growth_rate_g: 0.020,
                resilience_deviation_h_hat: -0.008 - credit_bump,
                resilience_mean_reversion_phi_h: 0.20,
            },
        );

        tb.ois_discounted_basis_swaplet_pv * 0.1
            + msr.recapture_adjusted_msr_fair_value_pct
            + cdo.mezzanine_fair_running_spread_bps * 0.01
            + fwd_sm.stochastic_vol_forward_start_call * 0.1
            + csa_mta.collateralized_cva
            + swing.total_swing_contract_value
            + kiko.window_kiko_call_value * 10.0
            + stulz.call_on_max_value * 0.1
            + jm.constrained_gmv_portfolio_volatility * 10.0
            + ow.risk_adjusted_total_cost * 0.01
            + hac.hac_robust_t_statistic
            + gab.linearity_generating_price_dividend_ratio * 0.1
    }
    pub fn henrard_tenor_basis_msr_recapture_cdo_base_corr_kiko_live_metric(&self) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::henrard_tenor_basis_msr_recapture_cdo_base_corr_kiko_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
}
