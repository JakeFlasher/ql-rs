//! Multi-curve, repo/interbank basis, callable/MBS fixed-income, and CDS/CDO credit telemetry.

use super::helpers::*;
use crate::{DeskWorkstation, MarketSnapshot};

impl DeskWorkstation {
    pub fn tuckman_repo_bk_fva_decs_io_po_kyle_pin_gjr_lppl_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
        let vol = m.eq_vol.max(0.10);
        let repo = ql_curves::evaluate_tuckman_repo_specialness_and_oftr_basis(
            &ql_curves::TuckmanRepoSpecialnessBasisSpec {
                otr_dirty_price: spot,
                otr_yield: r,
                oftr_yield: r + 0.0015,
                modified_duration: 7.5,
                gc_repo_rate: r + 0.01,
                special_repo_rate: r - 0.005,
                specialness_horizon_years: 0.25,
                repo_haircut_fraction: 0.02,
                equity_funding_rate: r + 0.02,
            },
        );
        let bk = ql_credit::evaluate_crepey_burgard_kjaer_bilateral_xva_and_fva(
            &ql_credit::CrepeyBurgardKjaerBilateralFvaSpec {
                time_grid: vec![0.5, 1.0, 2.0],
                epe_profile: vec![10.0, 12.0, 8.0],
                ene_profile: vec![6.0, 7.0, 5.0],
                cpty_hazard_rate: 0.02 + credit_bump,
                bank_hazard_rate: 0.015 + inflation * 0.1,
                cpty_recovery_rate: 0.4,
                bank_recovery_rate: 0.4,
                risk_free_rate: r,
                liquidity_funding_spread: 0.008,
                burgard_kjaer_alpha: 0.5,
            },
        );
        let decs = ql_fixed_income::evaluate_despiegeleer_mandatory_convertible_decs_and_percs(
            &ql_fixed_income::DeSpiegeleerMandatoryConvertibleDecsSpec {
                spot_price: spot,
                par_amount: 100.0,
                lower_strike_kl: 90.0,
                upper_strike_ku: 120.0,
                decs_coupon_rate: 0.06,
                risk_free_rate: r,
                dividend_yield: 0.02,
                credit_spread: 0.015 + credit_bump,
                lower_strike_vol: vol + 0.03,
                upper_strike_vol: vol,
                maturity_years: 3.0,
            },
        );
        let mbs = ql_fixed_income::evaluate_davidson_levin_four_factor_prepayment_io_po(
            &ql_fixed_income::DavidsonLevinFourFactorIoPoSpec {
                initial_balance: 100.0,
                gross_wac_rate: 0.06,
                net_passthrough_coupon: 0.055,
                current_mortgage_rate: r + 0.02,
                base_turnover_cpr: 0.06,
                max_refi_cpr: 0.35,
                burnout_sensitivity_beta: 0.5,
                seasonality_amplitude: 0.1,
                oas_discount_rate: r + 0.01,
                num_periods: 12,
            },
        );
        let kyle = ql_portfolio::evaluate_foucault_kyle_lambda_and_ekop_pin(
            &ql_portfolio::FoucaultKyleEkopPinSpec {
                prior_price_p0: spot,
                insider_valuation_v: spot * 1.05,
                fundamental_std_sigma_v: 2.0 + vol,
                noise_order_std_sigma_u: 10.0,
                event_prob_alpha: 0.3,
                bad_news_prob_delta: 0.4,
                informed_arrival_mu: 40.0,
                uninformed_buy_eps_b: 50.0,
                uninformed_sell_eps_s: 50.0,
                observed_buys_b: 75.0 + r * 10.0,
                observed_sells_s: 48.0,
            },
        );
        let gp = ql_portfolio::evaluate_garleanu_pedersen_dynamic_aim_portfolio(
            &ql_portfolio::GarleanuPedersenDynamicAimSpec {
                current_weights: [0.2, 0.1],
                fast_alpha_signal: [0.04 + r * 0.1, 0.02],
                slow_alpha_signal: [0.03, 0.025],
                fast_decay_phi: 0.5,
                slow_decay_phi: 0.1,
                covariance_2x2: [[0.04, 0.01], [0.01, 0.05]],
                risk_aversion_gamma: 2.0,
                transaction_cost_lambda: 0.5,
                discount_rate_rho: 0.05,
            },
        );
        let gjr = ql_portfolio::evaluate_tsay_gjr_and_dcc_garch_dynamic_correlation(
            &ql_portfolio::TsayGjrDccGarchSpec {
                bivariate_returns: vec![
                    [-0.02, -0.015],
                    [0.012 + r * 0.05, -0.01],
                    [-0.018, -0.022],
                ],
                omega: [0.00002, 0.00003],
                alpha: [0.05, 0.06],
                gjr_gamma: [0.08, 0.07],
                beta: [0.85, 0.84],
                unconditional_corr: 0.5,
                dcc_a: 0.05,
                dcc_b: 0.90,
            },
        );
        let lppl = ql_portfolio::evaluate_sornette_jls_lppl_crash_hazard(
            &ql_portfolio::SornetteJlsLpplCrashHazardSpec {
                current_time_t: 1.0,
                critical_time_tc: 1.5,
                horizon_dt: 0.1,
                peak_log_price_a: 5.0 + r * 0.1,
                power_law_slope_b: -0.4,
                log_periodic_amp_c: 0.03,
                critical_exponent_m: 0.5,
                log_periodic_omega: 6.5,
                phase_phi: 1.0,
                crash_loss_kappa: 0.2,
            },
        );
        let spec = ql_portfolio::evaluate_follmer_schied_entropic_and_spectral_risk(
            &ql_portfolio::FollmerSchiedEntropicSpectralRiskSpec {
                ordered_losses: vec![0.5, 1.2, 2.5, 4.0 + r],
                entropic_theta: 0.5,
                spectral_power_gamma: 2.5,
            },
        );
        let brin = ql_portfolio::evaluate_bacon_brinson_fachler_and_carino_linking(
            &ql_portfolio::BaconBrinsonFachlerCarinoSpec {
                portfolio_sector_weights: vec![0.6, 0.4],
                benchmark_sector_weights: vec![0.5, 0.5],
                portfolio_sector_returns: vec![0.08 + r * 0.1, 0.03],
                benchmark_sector_returns: vec![0.06, 0.02],
                multi_period_port_returns: vec![0.04 + r * 0.1, 0.03, -0.01],
                multi_period_bench_returns: vec![0.03, 0.02, -0.015],
            },
        );
        let prel = ql_portfolio::evaluate_wakker_prelec_rdu_and_choquet_ambiguity(
            &ql_portfolio::WakkerPrelecChoquetProspectSpec {
                sorted_outcomes: [-10.0, -2.0, 8.0, 20.0 + r * 10.0],
                state_probabilities: [0.1, 0.3, 0.4, 0.2],
                reference_point: 0.0,
                prelec_curvature_alpha: 0.65,
                prelec_elevation_beta: 1.0,
                tk_value_exponent: 0.88,
                loss_aversion_lambda: 2.25,
                ambiguity_aversion_delta: 0.15,
            },
        );
        let sig = ql_dml::evaluate_bayer_path_signature_chen_and_levy_area(
            &ql_dml::BayerPathSignatureChenLevyAreaSpec {
                time_grid: vec![0.0, 0.5, 1.0],
                spot_path: vec![spot, spot * 1.04, spot * (1.02 + r * 0.1)],
                linear_functional_weights: [0.1, 0.2, 0.3, 0.4, -0.2, 0.1],
            },
        );
        repo.structural_liquidity_yield_spread_bps * 0.01
            + bk.total_burgard_kjaer_xva_charge
            + decs.decs_mandatory_fair_value * 0.01
            + mbs.passthrough_present_value * 0.01
            + kyle.ekop_pin_probability
            + gp.expected_net_utility_gain
            + gjr.terminal_equal_weight_portfolio_vol
            + lppl.lppl_fitted_price * 0.01
            + spec.entropic_convex_risk_measure * 0.1
            + brin.carino_smoothed_active_return
            + prel.prospect_certainty_equivalent * 0.1
            + sig.signature_linear_payoff * 0.01
    }

    pub fn tuckman_repo_bk_fva_decs_io_po_kyle_pin_gjr_lppl_live_metric(&self) -> f64 {
        self.eval_live_metric(
            Self::tuckman_repo_bk_fva_decs_io_po_kyle_pin_gjr_lppl_live_metric_from_market,
        )
    }

    pub fn andersen_sofr_fut_hayre_mbs_pedersen_cdx_dupire_lv_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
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
        self.eval_live_metric(
            Self::andersen_sofr_fut_hayre_mbs_pedersen_cdx_dupire_lv_live_metric_from_market,
        )
    }

    pub fn gsw_svensson_curve_fabozzi_mbs_esf_vasicek_gordy_irb_carr_wu_vol_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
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
        self.eval_live_metric(Self::gsw_svensson_curve_fabozzi_mbs_esf_vasicek_gordy_irb_carr_wu_vol_live_metric_from_market)
    }

    pub fn filipovic_trolle_interbank_risk_korkeamaki_moore_convertible_call_kalemanova_schmid_werner_nig_cdo_egloff_leippold_wu_varswap_term_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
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
        self.eval_live_metric(Self::filipovic_trolle_interbank_risk_korkeamaki_moore_convertible_call_kalemanova_schmid_werner_nig_cdo_egloff_leippold_wu_varswap_term_live_metric_from_market)
    }

    pub fn eisenschmidt_tapking_interbank_liquidity_basis_king_mauer_callable_bond_refunding_efficiency_duffie_eckner_horel_saita_frailty_correlated_default_cont_kokholm_spot_variance_levy_varswap_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
        let et = ql_curves::evaluate_eisenschmidt_tapking_interbank_liquidity_basis(
            &ql_curves::EisenschmidtTapkingInterbankBasisSpec {
                borrower_default_probability: 0.008 + credit_bump * 0.5,
                lender_liquidity_shock_prob: 0.24 + credit_bump * 3.0,
                lender_refinancing_surcharge_bps: 145.0 + credit_bump * 1500.0,
                central_bank_collateral_haircut: 0.18 + credit_bump * 2.0,
                money_market_tenor_years: 0.25,
            },
        );
        let km = ql_fixed_income::evaluate_king_mauer_callable_bond_refunding_efficiency(
            &ql_fixed_income::KingMauerCallableRefundingSpec {
                straight_bond_market_value: 108.5 - credit_bump * 80.0,
                effective_call_price: 103.2,
                refunding_transaction_cost: 1.45 + credit_bump * 10.0,
                yield_volatility_sigma: 0.18 + credit_bump,
                credit_upgrade_refunding_incentive: 0.35,
            },
        );
        let dehs = ql_credit::evaluate_duffie_eckner_horel_saita_frailty_correlated_default(
            &ql_credit::DuffieEcknerHorelSaitaFrailtySpec {
                observable_covariate_hazard: 0.014 + credit_bump * 0.6,
                posterior_frailty_factor_mean: 0.35 + credit_bump * 4.0,
                posterior_frailty_variance: 0.22 + credit_bump * 2.0,
                frailty_loading_gamma: 0.68,
                portfolio_tail_loss_threshold: 0.10,
            },
        );
        let ck = ql_vol::evaluate_cont_kokholm_spot_variance_levy_varswap(
            &ql_vol::ContKokholmLevyVarSwapSpec {
                initial_forward_variance_swap: vol * vol,
                diffusive_vol_of_variance: 0.62 + credit_bump * 4.0,
                variance_jump_intensity: 1.25 + credit_bump * 8.0,
                mean_variance_jump_size: 0.28,
                co_jump_leverage_correlation: -0.74,
            },
        );
        let dqs = ql_xva::evaluate_dumitrescu_quenez_sulem_defaultable_game_bsde_xva(
            &ql_xva::DumitrescuQuenezSulemGameBsdeSpec {
                continuation_derivative_value: 102.4,
                holder_lower_exercise_obstacle: 98.5,
                issuer_upper_cancellation_obstacle: 106.2,
                bilateral_default_intensity_bps: 155.0 + credit_bump * 1500.0,
                imperfect_funding_spread_bps: 48.0 + credit_bump * 500.0,
            },
        );
        let ls = ql_commodities::evaluate_lucia_schwartz_seasonal_nordic_power_futures(
            &ql_commodities::LuciaSchwartzNordicPowerFuturesSpec {
                deterministic_seasonal_level: 42.0,
                short_term_deviation_x: 8.5 + credit_bump * 60.0,
                long_term_equilibrium_epsilon: 34.0 + credit_bump * 40.0,
                short_term_reversion_kappa: 3.2,
                market_price_of_short_risk_lambda: -0.35,
            },
        );
        let dis = ql_fx::evaluate_du_im_schreger_us_treasury_cip_convenience(
            &ql_fx::DuImSchregerTreasuryPremiumSpec {
                foreign_sovereign_yield_bps: 245.0 + credit_bump * 1200.0,
                us_treasury_yield_bps: rate.max(0.01) * 10_000.0,
                fx_swap_implied_rate_diff_bps: -175.0 - credit_bump * 600.0,
                sovereign_cds_differential_bps: 18.0 + credit_bump * 200.0,
                cip_intermediary_friction_bps: 24.0 + credit_bump * 300.0,
            },
        );
        let rs = ql_exotics::evaluate_roberts_shortland_time_dependent_hazard_barrier(
            &ql_exotics::RobertsShortlandHazardBarrierSpec {
                log_distance_to_barrier_b: 0.18,
                integrated_variance_vt: 0.045 + credit_bump * 0.4,
                operational_boundary_slope: -0.32,
                operational_boundary_curvature: 0.14,
                vanilla_european_option_value: 9.20,
            },
        );
        let crs = ql_portfolio::evaluate_chordia_roll_subrahmanyam_liquidity_commonality(
            &ql_portfolio::ChordiaRollSubrahmanyamCommonalitySpec {
                market_spread_change_bps: 6.5 + credit_bump * 80.0,
                industry_spread_change_bps: 4.8 + credit_bump * 50.0,
                market_liquidity_beta: 0.84,
                industry_liquidity_beta: 0.52,
                market_downturn_inventory_shock: 0.022 + credit_bump * 0.5,
            },
        );
        let hs = ql_portfolio::evaluate_handa_schwartz_limit_order_compensating_spread(
            &ql_portfolio::HandaSchwartzLimitOrderSpec {
                limit_order_distance_bps: 14.0,
                transitory_liquidity_vol_bps: 22.0 + credit_bump * 150.0,
                permanent_information_vol_bps: 12.0 + credit_bump * 200.0,
                non_execution_chase_cost_bps: 9.5 + credit_bump * 80.0,
                monitoring_horizon: 1.0,
            },
        );
        let pz = ql_dml::evaluate_podolskij_ziggel_truncated_power_jump_test(
            &ql_dml::PodolskijZiggelTruncatedJumpSpec {
                raw_power_variation_v2: 0.00038 + credit_bump * 0.004,
                truncated_continuous_variation_t2: 0.00024,
                truncated_quarticity_t4: 0.000085,
                wild_bootstrap_eta_variance: 0.36,
                sampling_frequency_n: 390.0,
            },
        );
        let gjs = ql_models::evaluate_gomes_jermann_schmid_sticky_nominal_debt_leverage_sdf(
            &ql_models::GomesJermannSchmidStickyLeverageSdfConfig {
                nominal_debt_to_output_ratio: 0.46 + credit_bump * 2.0,
                unanticipated_deflation_shock: 0.018 + credit_bump * 0.3,
                debt_maturity_stickiness: 0.82,
                default_overhang_sensitivity: 0.38,
                sdf_real_kernel_volatility: 0.44 + credit_bump * 2.0,
            },
        );
        et.total_unsecured_ibor_ois_basis_bps * 0.01
            + km.callable_bond_equilibrium_price * 0.02
            + dehs.frailty_senior_tail_loss_bps * 0.01
            + ck.fair_vix_futures_rate * 5.0
            + dqs.equilibrium_game_option_value * 0.02
            + ls.power_futures_price * 0.02
            + dis.net_sovereign_specialness_bps * 0.02
            + rs.time_dependent_knockout_price * 0.1
            + crs.total_forecasted_spread_shift_bps * 0.05
            + hs.net_limit_order_expected_return_bps * 0.05
            + pz.standardized_pz_jump_statistic * 0.1
            + gjs.sticky_leverage_equity_premium_bps * 0.002
    }

    pub fn eisenschmidt_tapking_interbank_liquidity_basis_king_mauer_callable_bond_refunding_efficiency_duffie_eckner_horel_saita_frailty_correlated_default_cont_kokholm_spot_variance_levy_varswap_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::eisenschmidt_tapking_interbank_liquidity_basis_king_mauer_callable_bond_refunding_efficiency_duffie_eckner_horel_saita_frailty_correlated_default_cont_kokholm_spot_variance_levy_varswap_live_metric_from_market)
    }

    pub fn gefang_koop_potter_libor_ois_decomposition_fuster_lo_willen_intermediary_mortgage_spread_schonbucher_schubert_copula_intensity_jump_forde_jacquier_lee_small_time_heston_smile_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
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
        self.eval_live_metric(Self::gefang_koop_potter_libor_ois_decomposition_fuster_lo_willen_intermediary_mortgage_spread_schonbucher_schubert_copula_intensity_jump_forde_jacquier_lee_small_time_heston_smile_live_metric_from_market)
    }

    pub fn filipovic_trolle_interbank_risk_term_structure_stanton_rational_prepayment_heterogeneous_mbs_shelton_semi_analytic_cdo_saddlepoint_gulisashvili_asymptotic_wing_tail_smile_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
        let ft = ql_curves::evaluate_filipovic_trolle_interbank_risk_term_structure(
            &ql_curves::FilipovicTrolleInterbankSpec {
                initial_default_intensity: 0.0025 + credit_bump * 0.4,
                initial_liquidity_spread: 0.0040 + credit_bump * 0.6,
                default_mean_reversion: 0.45,
                liquidity_mean_reversion: 1.30,
                long_run_default_intensity: 0.0030,
                long_run_liquidity_spread: 0.0025,
                tenor_years: 0.50,
            },
        );
        let stn = ql_fixed_income::evaluate_stanton_rational_prepayment_heterogeneous_mbs(
            &ql_fixed_income::StantonRationalPrepaymentMbsSpec {
                mortgage_coupon_rate: 0.068,
                current_refinancing_rate: (0.051 + credit_bump * 0.5).max(0.01),
                mean_transaction_cost: 0.045 + credit_bump * 0.3,
                transaction_cost_dispersion: 0.015,
                decision_attention_hazard: 0.65,
                remaining_maturity_years: 8.0,
            },
        );
        let shl = ql_credit::evaluate_shelton_semi_analytic_cdo_saddlepoint(
            &ql_credit::SheltonSaddlepointCdoSpec {
                expected_portfolio_loss: 0.030 + credit_bump * 1.2,
                portfolio_loss_volatility: 0.032 + credit_bump * 0.5,
                portfolio_loss_skewness: 1.15,
                attachment_point: 0.06,
                detachment_point: 0.10,
                maturity_years: 5.0,
            },
        );
        let gul = ql_vol::evaluate_gulisashvili_asymptotic_wing_tail_smile(
            &ql_vol::GulisashviliWingTailSmileSpec {
                extreme_log_moneyness: 0.55,
                tail_critical_moment_p: 6.50 - credit_bump * 20.0,
                tail_log_exponent_alpha: -1.80,
                tail_scale_constant: vol * vol,
                maturity_years: 0.50,
            },
        );
        let bcpp = ql_xva::evaluate_brigo_capponi_pallavicini_papatheodorou_collateral_cva(
            &ql_xva::BcppCollateralRehypothecationCvaSpec {
                uncollateralized_epe: 0.085 + credit_bump * 0.20,
                collateralization_fraction: 0.80,
                rehypothecation_fraction: 0.60,
                overcollateralization_ratio: 0.45,
                counterparty_hazard_rate: 0.035 + credit_bump * 1.5,
                maturity_years: 4.0,
            },
        );
        let tel = ql_commodities::evaluate_telser_futures_trading_storage_equilibrium(
            &ql_commodities::TelserStorageFuturesEquilibriumSpec {
                spot_price: 78.0 + credit_bump * 100.0,
                commercial_inventory: 0.60 - credit_bump * 2.0,
                convenience_scale_alpha: 0.085,
                storage_cost_slope: 0.045,
                speculator_risk_aversion: 0.55 + credit_bump * 2.0,
                spot_volatility: 0.26,
                maturity_years: 0.75,
            },
        );
        let mms = ql_fx::evaluate_mcbrady_mortal_schill_opportunistic_foreign_bond_issuance_cip(
            &ql_fx::McBradyMortalSchillCipIssuanceSpec {
                domestic_credit_spread: 0.0165 + credit_bump * 0.8,
                foreign_credit_spread: 0.0120,
                xccy_basis_swap_spread: -0.0020 - credit_bump * 0.4,
                nominal_rate_differential: 0.0150,
                swap_execution_cost: 0.0008,
            },
        );
        let wil = ql_exotics::evaluate_wilmott_cliquet_gamma_sensitivity_pricing(
            &ql_exotics::WilmottCliquetGammaSpec {
                notional: 100.0,
                local_period_cap: 0.08,
                forward_atm_volatility: vol,
                forward_skew_slope: -0.45 - credit_bump * 2.0,
                risk_free_rate: rate.max(0.01),
                reset_period_years: 0.50,
            },
        );
        let bl = ql_portfolio::evaluate_balduzzi_lynch_transaction_cost_predictability_allocation(
            &ql_portfolio::BalduzziLynchTransactionAllocationSpec {
                baseline_excess_return: 0.06,
                predictor_return_slope: 0.025,
                current_predictor_z: 0.80 + credit_bump * 5.0,
                return_volatility: 0.16 + credit_bump * 1.0,
                proportional_transaction_cost: 0.005,
                risk_aversion_gamma: 4.0,
            },
        );
        let fkk = ql_portfolio::evaluate_foucault_kadan_kandel_make_take_liquidity_cycles(
            &ql_portfolio::FoucaultKadanKandelMakeTakeSpec {
                tick_half_spread: 0.0050 + credit_bump * 0.05,
                maker_rebate: 0.0025,
                taker_fee: 0.0030,
                taker_valuation_gain: 0.0150,
                maker_monitoring_cost: 0.0012,
            },
        );
        let rss = ql_dml::evaluate_reiss_asymptotic_equivalence_spectral_volatility(
            &ql_dml::ReissSpectralVolatilitySpec {
                spectral_first_mode_sq: 0.032 + credit_bump * 0.8,
                spectral_second_mode_sq: 0.038 + credit_bump * 0.8,
                noise_variance: 0.0001,
                local_block_count: 100.0,
                sample_size: 10000.0,
            },
        );
        let jq = ql_models::evaluate_jermann_quadrini_financial_shocks_enforcement_sdf(
            &ql_models::JermannQuadriniFinancialShocksConfig {
                enforcement_capacity_xi: 0.42 - credit_bump * 2.0,
                equity_payout_adjustment_cost: 1.85,
                tfp_shock_volatility: 0.018,
                financial_shock_volatility: 0.045 + credit_bump * 0.5,
                risk_aversion_gamma: 8.5,
            },
        );
        ft.total_interbank_spread_bps * 0.15
            + stn.equilibrium_mbs_price * 0.10
            + shl.saddlepoint_tranche_spread_bps * 0.03
            + gul.asymptotic_wing_implied_volatility * 12.0
            + bcpp.total_rehypothecated_cva_bps * 1.50
            + tel.equilibrium_futures_price * 0.12
            + mms.foreign_issuance_probability * 8.0
            + wil.total_cliquet_value * 0.40
            + bl.transaction_adjusted_weight * 10.0
            + fkk.equilibrium_trading_rate * 2.50
            + rss.spectral_integrated_variance * 40.0
            + jq.financial_shock_equity_premium_bps * 0.08
    }

    pub fn filipovic_trolle_interbank_risk_term_structure_stanton_rational_prepayment_heterogeneous_mbs_shelton_semi_analytic_cdo_saddlepoint_gulisashvili_asymptotic_wing_tail_smile_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::filipovic_trolle_interbank_risk_term_structure_stanton_rational_prepayment_heterogeneous_mbs_shelton_semi_analytic_cdo_saddlepoint_gulisashvili_asymptotic_wing_tail_smile_live_metric_from_market)
    }

    pub fn angelini_nobili_picillo_interbank_borrower_lender_spread_mayers_sequential_financing_convertible_call_hull_predescu_white_structural_passage_cdo_tranche_fukasawa_normalizing_transformation_smile_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
        let anp = ql_curves::evaluate_angelini_nobili_picillo_interbank_borrower_lender_spread(
            &ql_curves::AngeliniNobiliPicilloInterbankSpec {
                aggregate_risk_aversion: 0.28 + credit_bump * 4.0,
                borrower_credit_weakness: 0.06 + credit_bump * 1.2,
                lender_liquidity_hoarding: 0.05 + credit_bump * 1.0,
                loan_tenor_years: 0.25,
                relationship_lending_discount: 0.15,
            },
        );
        let may = ql_fixed_income::evaluate_mayers_sequential_financing_convertible_call(
            &ql_fixed_income::MayersSequentialConvertibleSpec {
                first_stage_asset_value: 112.0 - credit_bump * 150.0,
                follow_on_investment_capex: 40.0,
                conversion_threshold: 100.0,
                asset_volatility: 0.28 + credit_bump * 1.2,
                agency_overinvestment_cost: 0.08,
                new_issue_cost_rate: 0.05,
            },
        );
        let hpw = ql_credit::evaluate_hull_predescu_white_structural_passage_cdo_tranche(
            &ql_credit::HullPredescuWhiteStructuralCdoSpec {
                unconditional_default_prob: 0.055 + credit_bump * 1.5,
                baseline_asset_correlation: 0.20 + credit_bump * 1.0,
                systemic_stress_corr_increment: 0.18,
                systemic_factor_realization: -0.60 - credit_bump * 5.0,
                attachment_point: 0.03,
                loss_given_default: 0.60,
            },
        );
        let fuk = ql_vol::evaluate_fukasawa_normalizing_transformation_smile(
            &ql_vol::FukasawaNormalizingSmileSpec {
                log_moneyness: -0.15,
                atm_implied_volatility: vol,
                atm_smile_skew: -0.25 - credit_bump * 2.0,
                atm_smile_curvature: 0.40,
                maturity_years: 0.50,
            },
        );
        let lou = ql_xva::evaluate_lou_economic_value_of_collateral_xva(
            &ql_xva::LouEconomicCollateralValueSpec {
                expected_collateral_balance: 100.0 + credit_bump * 120.0,
                ois_rate: rate.max(0.01),
                csa_collateral_rate: rate.max(0.01) + 0.002,
                bank_funding_spread: 0.0095 + credit_bump * 0.8,
                collateral_encumbrance_haircut: 0.20,
                maturity_years: 4.0,
            },
        );
        let cb = ql_commodities::evaluate_chambers_bailey_periodic_storage_equilibrium(
            &ql_commodities::ChambersBaileyStorageSpec {
                available_supply_z: 1.35 - credit_bump * 2.0,
                seasonal_stockout_threshold: 1.00,
                stockout_threshold_price: 92.0 + credit_bump * 80.0,
                inverse_demand_elasticity: 0.65,
                physical_storage_cost: 2.20,
            },
        );
        let rss = ql_fx::evaluate_rime_schrimpf_syrstad_segmented_funding_cip_arbitrage(
            &ql_fx::RimeSchrimpfSyrstadCipSpec {
                ois_cip_basis_magnitude: 0.0038 + credit_bump * 0.4,
                marginal_usd_cp_funding_spread: 0.0022 + credit_bump * 0.2,
                foreign_cb_deposit_spread: 0.0005,
                balance_sheet_leverage_charge: 0.0014,
                bank_funding_dispersion: 0.0012,
            },
        );
        let dk = ql_exotics::evaluate_dai_kwok_holder_writer_extendible_option(
            &ql_exotics::DaiKwokExtendibleOptionSpec {
                spot_price: 100.0,
                initial_strike_k1: 102.0,
                extended_strike_k2: 104.0,
                extension_fee: 1.50,
                volatility: vol,
                risk_free_rate: rate.max(0.01),
            },
        );
        let jw = ql_portfolio::evaluate_jagannathan_wang_conditional_human_capital_capm(
            &ql_portfolio::JagannathanWangConditionalCapmSpec {
                unconditional_market_beta: 1.15 + credit_bump * 3.0,
                beta_premium_sensitivity: 12.0,
                labor_income_beta: 0.45,
                unconditional_market_premium: 0.06,
                market_premium_variance: 0.0012 + credit_bump * 0.02,
                labor_income_risk_premium: 0.025,
            },
        );
        let ap = ql_portfolio::evaluate_admati_pfleiderer_intraday_concentrated_trading(
            &ql_portfolio::AdmatiPfleidererIntradaySpec {
                fundamental_innovation_variance: 0.04 + credit_bump * 0.4,
                baseline_noise_variance: 1.50,
                discretionary_clustered_variance: 3.50,
                informed_trader_count: 4.0,
                information_acquisition_cost: 0.008,
            },
        );
        let mz = ql_dml::evaluate_mykland_zhang_block_martingale_volatility_efficiency(
            &ql_dml::MyklandZhangBlockMartingaleSpec {
                unweighted_realized_variance: 0.038 + credit_bump * 0.5,
                realized_quarticity: 0.0022 + credit_bump * 0.05,
                block_observation_size: 15.0,
                sample_size_n: 1950.0,
            },
        );
        let ks = ql_models::evaluate_krusell_smith_wealth_heterogeneity_precautionary_sdf(
            &ql_models::KrusellSmithHeterogeneityConfig {
                aggregate_capital_output_ratio: 3.10,
                constrained_household_share: 0.22 + credit_bump * 2.0,
                idiosyncratic_income_volatility: 0.14 + credit_bump * 1.0,
                aggregate_tfp_volatility: 0.018,
                risk_aversion_gamma: 4.5,
            },
        );
        anp.total_interbank_spread_bps * 0.10
            + may.sequential_financing_synergy_value * 1.20
            + hpw.structural_tranche_spread_bps * 0.04
            + fuk.normalized_variance_swap_rate * 15.0
            + lou.economic_value_of_collateral * 1.50
            + cb.expected_next_period_price * 0.12
            + rss.active_arbitrageur_bank_share * 10.0
            + dk.holder_extendible_call_value * 0.60
            + jw.total_conditional_capm_return_bps * 0.02
            + ap.discretionary_liquidity_cost * 12.0
            + mz.efficiency_weighted_iv * 50.0
            + ks.heterogeneous_wealth_equity_premium_bps * 0.08
    }

    pub fn angelini_nobili_picillo_interbank_borrower_lender_spread_mayers_sequential_financing_convertible_call_hull_predescu_white_structural_passage_cdo_tranche_fukasawa_normalizing_transformation_smile_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::angelini_nobili_picillo_interbank_borrower_lender_spread_mayers_sequential_financing_convertible_call_hull_predescu_white_structural_passage_cdo_tranche_fukasawa_normalizing_transformation_smile_live_metric_from_market)
    }

    pub fn bech_klee_fed_funds_bargaining_basis_archer_ling_mcgill_collateral_income_constrained_mbs_herbertsson_matrix_analytic_contagion_cdo_tranche_tehranchi_long_maturity_asymptotic_smile_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.045);
        let vol = credit_scaled_vol(m, credit_bump, 0.14);
        let bk = ql_curves::evaluate_bech_klee_fed_funds_bargaining_basis(
            &ql_curves::BechKleeFedFundsBargainingSpec {
                ioer_rate: rate.max(0.01),
                discount_window_rate: rate.max(0.01) + 0.0075 + credit_bump * 0.5,
                bank_bargaining_power: 0.62 + credit_bump * 2.0,
                reserve_scarcity_probability: 0.25 + credit_bump * 3.0,
                gse_lending_market_share: 0.58,
            },
        );
        let alm = ql_fixed_income::evaluate_archer_ling_mcgill_collateral_income_constrained_mbs(
            &ql_fixed_income::ArcherLingMcGillConstrainedMbsSpec {
                refinancing_rate_incentive: 0.014 - credit_bump * 0.4,
                current_ltv_ratio: 0.82 + credit_bump * 2.0,
                payment_to_income_ratio: 0.29 + credit_bump * 1.0,
                baseline_mobility_turnover: 0.065,
                remaining_maturity_years: 12.0,
            },
        );
        let herb = ql_credit::evaluate_herbertsson_matrix_analytic_contagion_cdo_tranche(
            &ql_credit::HerbertssonMatrixContagionCdoSpec {
                baseline_hazard_rate: 0.012 + credit_bump * 0.5,
                contagion_jump_intensity: 0.0085 + credit_bump * 0.3,
                tranche_attachment: 0.06,
                tranche_width: 0.04,
                loss_given_default: 0.60,
                maturity_years: 5.0,
            },
        );
        let tehr = ql_vol::evaluate_tehranchi_long_maturity_asymptotic_smile(
            &ql_vol::TehranchiLongMaturitySmileSpec {
                asymptotic_infinite_variance: 0.042 + credit_bump * 0.4,
                log_moneyness_k: -0.20,
                cumulant_skewness_rate: -0.015 - credit_bump * 0.2,
                finite_maturity_offset_c1: 0.028,
                maturity_years: 5.0,
            },
        );
        let lz = ql_xva::evaluate_lomibao_zhu_conditional_valuation_bridge_cva(
            &ql_xva::LomibaoZhuConditionalBridgeCvaSpec {
                terminal_node_exposure: 12.5 + credit_bump * 40.0,
                initial_node_exposure: 8.0,
                bridge_exposure_volatility: 0.26 + credit_bump * 1.5,
                counterparty_hazard_rate: 0.022 + credit_bump * 0.6,
                loss_given_default: 0.60,
                bridge_horizon_years: 2.0,
            },
        );
        let cl = ql_commodities::evaluate_considine_larson_inventory_uncertainty_convenience_yield(
            &ql_commodities::ConsidineLarsonInventoryUncertaintySpec {
                spot_oil_price: 78.0 + credit_bump * 100.0,
                normalized_inventory_ratio: 0.88,
                oil_price_volatility: 0.34 + credit_bump * 1.2,
                marginal_storage_cost_rate: 0.065,
                maturity_years: 0.50,
            },
        );
        let ars = ql_fx::evaluate_akram_rime_sarno_high_frequency_cip_arbitrage(
            &ql_fx::AkramRimeSarnoHighFrequencyCipSpec {
                midpoint_cip_deviation_bps: 6.80 + credit_bump * 50.0,
                round_trip_bid_ask_cost_bps: 2.40,
                quote_update_frequency_hz: 4.50,
                arbitrageur_arrival_intensity: 1.80,
                intraday_fx_volatility: 0.095 + credit_bump * 0.5,
            },
        );
        let bbv = ql_exotics::evaluate_bernard_boyle_vanduffel_cost_efficient_payoff(
            &ql_exotics::BernardBoyleVanduffelCostEfficientSpec {
                spot_price: 100.0,
                physical_drift_mu: 0.085,
                risk_free_rate: rate.max(0.01),
                volatility: vol,
                path_payoff_terminal_correlation: 0.84,
                horizon_years: 1.0,
            },
        );
        let ccv = ql_portfolio::evaluate_campbell_chan_viceira_multivariate_strategic_allocation(
            &ql_portfolio::CampbellChanViceiraStrategicSpec {
                expected_excess_return: 0.068,
                return_volatility: 0.165 + credit_bump * 0.8,
                relative_risk_aversion: 5.0,
                discount_rate_mean_reversion_cov: 0.42 + credit_bump * 1.5,
                predictor_persistence_phi: 0.92,
            },
        );
        let glos = ql_portfolio::evaluate_glosten_open_limit_order_book_upper_tail_spread(
            &ql_portfolio::GlostenOpenLimitOrderBookSpec {
                fundamental_value_volatility: 0.08 + credit_bump * 0.5,
                adverse_selection_intensity: 0.36 + credit_bump * 1.5,
                order_size_decay_lambda: 0.55,
                executed_order_quantity: 2.20,
            },
        );
        let car = ql_dml::evaluate_corsi_audrino_reno_har_realized_volatility_cascade(
            &ql_dml::CorsiAudrinoRenoHarCascadeSpec {
                daily_realized_vol: 0.19 + credit_bump * 1.2,
                weekly_realized_vol: 0.175 + credit_bump * 0.8,
                monthly_realized_vol: 0.162,
                negative_return_leverage_shock: 0.018 + credit_bump * 0.4,
                cascade_persistence_sum: 0.94,
            },
        );
        let yogo = ql_models::evaluate_yogo_nonseparable_durable_consumption_sdf(
            &ql_models::YogoNonseparableDurableConfig {
                nondurable_consumption_cov: 0.0022,
                durable_consumption_cov: 0.0038 + credit_bump * 0.04,
                wealth_portfolio_cov: 0.028 + credit_bump * 0.2,
                risk_aversion_gamma: 18.0,
                durable_nondurable_complementarity: 0.78,
            },
        );
        bk.ioer_effr_corridor_wedge_bps * 0.40
            + alm.constrained_mbs_pool_price * 0.10
            + herb.matrix_analytic_tranche_spread_bps * 0.04
            + tehr.long_maturity_implied_volatility * 25.0
            + lz.conditional_bridge_cva * 2.50
            + cl.equilibrium_futures_price * 0.12
            + ars.expected_realized_arbitrage_bps * 1.20
            + bbv.cost_efficiency_savings * 2.00
            + ccv.total_strategic_equity_weight * 8.00
            + glos.average_discriminatory_execution_markup * 15.0
            + car.monthly_cascade_vol_forecast * 20.0
            + yogo.total_durable_sdf_excess_return * 40.0
    }

    pub fn bech_klee_fed_funds_bargaining_basis_archer_ling_mcgill_collateral_income_constrained_mbs_herbertsson_matrix_analytic_contagion_cdo_tranche_tehranchi_long_maturity_asymptotic_smile_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::bech_klee_fed_funds_bargaining_basis_archer_ling_mcgill_collateral_income_constrained_mbs_herbertsson_matrix_analytic_contagion_cdo_tranche_tehranchi_long_maturity_asymptotic_smile_live_metric_from_market)
    }

    pub fn hamilton_daily_reserve_maintenance_fed_funds_mattey_wallace_housing_price_dispersion_mbs_burnout_longstaff_rajan_three_factor_portfolio_credit_cdo_backus_foresi_wu_gram_charlier_yield_option_smile_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.045);
        let vol = credit_scaled_vol(m, credit_bump, 0.14);
        let ham = ql_curves::evaluate_hamilton_daily_reserve_maintenance_fed_funds(
            &ql_curves::HamiltonDailyReserveFedFundsSpec {
                baseline_fed_funds_rate: rate.max(0.01),
                discount_window_penalty_spread: 0.0075 + credit_bump * 0.4,
                reserve_deficiency_z_score: 0.32 + credit_bump * 3.0,
                line_of_defense_friction: 0.0012,
                remaining_maintenance_days: 2.0,
            },
        );
        let mw = ql_fixed_income::evaluate_mattey_wallace_housing_price_dispersion_mbs_burnout(
            &ql_fixed_income::MatteyWallaceHousingMbsSpec {
                refinancing_coupon_spread: 0.015 - credit_bump * 0.4,
                cumulative_house_price_growth: 0.08 - credit_bump * 1.5,
                regional_price_dispersion: 0.18 + credit_bump * 1.0,
                cumulative_pool_burnout: 0.35,
                effective_duration_years: 6.5,
            },
        );
        let lr = ql_credit::evaluate_longstaff_rajan_three_factor_portfolio_credit_cdo(
            &ql_credit::LongstaffRajanThreeFactorCdoSpec {
                idiosyncratic_jump_intensity: 0.85 + credit_bump * 4.0,
                sector_cluster_jump_intensity: 0.16 + credit_bump * 2.0,
                catastrophic_macro_jump_intensity: 0.018 + credit_bump * 0.5,
                tranche_attachment: 0.07,
                tranche_detachment: 0.10,
                maturity_years: 5.0,
            },
        );
        let bfw = ql_vol::evaluate_backus_foresi_wu_gram_charlier_yield_option_smile(
            &ql_vol::BackusForesiWuGramCharlierSpec {
                horizon_volatility_std: 0.15 + credit_bump * 0.8,
                standardized_skewness_gamma1: -0.65 - credit_bump * 4.0,
                excess_kurtosis_gamma2: 1.80 + credit_bump * 10.0,
                standardized_moneyness_d: 0.75,
                maturity_years: 0.50,
            },
        );
        let bc = ql_xva::evaluate_bielecki_crepey_markovian_bsde_bilateral_xva(
            &ql_xva::BieleckiCrepeyMarkovianBsdeXvaSpec {
                clean_exposure_value: 18.0 + credit_bump * 50.0,
                csa_collateralization_ratio: 0.65,
                asymmetric_funding_spread: 0.0085 + credit_bump * 0.5,
                counterparty_default_intensity: 0.022 + credit_bump * 0.8,
                unhedged_jump_residual_variance: 0.032,
                maturity_years: 4.0,
            },
        );
        let pin = ql_commodities::evaluate_pindyck_cash_and_storage_market_equilibrium(
            &ql_commodities::PindyckCashAndStorageSpec {
                net_demand_flow_shock: 0.42 + credit_bump * 2.0,
                commercial_inventory_stock: 0.78,
                spot_price_volatility: 0.32 + credit_bump * 1.5,
                unit_carrying_cost: 4.50,
                marginal_extraction_cost: 72.0,
            },
        );
        let cchv = ql_fx::evaluate_chaboud_chiquoine_hjalmarsson_vega_algorithmic_fx_arbitrage(
            &ql_fx::ChaboudChiquoineHjalmarssonVegaSpec {
                algorithmic_trading_share: 0.64,
                baseline_triangular_discrepancy_bps: 2.80 + credit_bump * 20.0,
                human_order_flow_impact_bps: 1.45 + credit_bump * 10.0,
                algorithmic_flow_correlation: 0.38,
                quote_refresh_seconds: 5.0,
            },
        );
        let ss = ql_exotics::evaluate_schoutens_symens_levy_napoleon_reverse_cliquet(
            &ql_exotics::SchoutensSymensNapoleonCliquetSpec {
                napoleon_fixed_coupon: 0.10,
                diffusive_subperiod_volatility: vol,
                downward_jump_intensity: 0.45 + credit_bump * 3.0,
                mean_downward_jump_size: 0.065 + credit_bump * 0.5,
                subperiod_resets_m: 12.0,
                risk_free_rate: rate.max(0.01),
            },
        );
        let ab = ql_portfolio::evaluate_ang_bekaert_international_regime_switching_allocation(
            &ql_portfolio::AngBekaertInternationalRegimeSpec {
                normal_regime_excess_return: 0.075,
                normal_regime_correlation: 0.42,
                bear_regime_correlation: 0.82,
                bear_regime_probability: 0.25 + credit_bump * 3.0,
                relative_risk_aversion: 5.0,
            },
        );
        let fou = ql_portfolio::evaluate_foucault_order_placement_pick_off_risk_spread(
            &ql_portfolio::FoucaultOrderPlacementPickOffSpec {
                fundamental_innovation_volatility: 0.18 + credit_bump * 1.2,
                private_valuation_dispersion: 0.65,
                order_expiration_probability: 0.28,
                pick_off_jump_probability: 0.32 + credit_bump * 1.5,
            },
        );
        let abd = ql_dml::evaluate_andersen_bollerslev_dobrev_sequential_jump_variation(
            &ql_dml::AndersenBollerslevDobrevJumpSpec {
                realized_quadratic_variation: 0.036 + credit_bump * 0.2,
                staggered_bipower_variation: 0.027,
                realized_tripower_quarticity: 0.00095,
                intraday_sampling_m: 78.0,
            },
        );
        let kps =
            ql_models::evaluate_kogan_papanikolaou_stoffman_technological_innovation_inequality_sdf(
                &ql_models::KoganPapanikolaouStoffmanTechConfig {
                    frontier_innovation_arrival_rate: 0.18,
                    incumbent_displacement_share: 0.26 + credit_bump * 1.5,
                    firm_growth_option_share: 0.62,
                    stockholder_risk_aversion: 6.5,
                    aggregate_output_volatility: 0.032 + credit_bump * 0.2,
                },
            );
        ham.equilibrium_daily_fed_funds_bps * 0.02
            + mw.pass_through_pool_price * 0.10
            + lr.three_factor_tranche_spread_bps * 0.04
            + bfw.gram_charlier_implied_volatility * 20.0
            + bc.total_markovian_bsde_xva * 1.50
            + pin.one_year_equilibrium_futures_price * 0.12
            + cchv.algorithmic_fx_efficiency_score * 3.00
            + ss.napoleon_coupon_present_value * 1.20
            + ab.ignoring_regime_shift_cost_bps * 0.15
            + fou.expected_market_trading_cost * 25.0
            + abd.sequential_jump_test_z_stat * 2.50
            + kps.firm_equilibrium_risk_premium_bps * 0.03
    }

    pub fn hamilton_daily_reserve_maintenance_fed_funds_mattey_wallace_housing_price_dispersion_mbs_burnout_longstaff_rajan_three_factor_portfolio_credit_cdo_backus_foresi_wu_gram_charlier_yield_option_smile_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::hamilton_daily_reserve_maintenance_fed_funds_mattey_wallace_housing_price_dispersion_mbs_burnout_longstaff_rajan_three_factor_portfolio_credit_cdo_backus_foresi_wu_gram_charlier_yield_option_smile_live_metric_from_market)
    }

    pub fn afonso_lagos_otc_fed_funds_search_bargaining_ambrose_buttimer_embedded_mortgage_default_prepayment_krekel_distressed_stochastic_recovery_cdo_tranche_romano_touzi_correlated_stochastic_vol_smile_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.045);
        let vol = credit_scaled_vol(m, credit_bump, 0.14);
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
        self.eval_live_metric(Self::afonso_lagos_otc_fed_funds_search_bargaining_ambrose_buttimer_embedded_mortgage_default_prepayment_krekel_distressed_stochastic_recovery_cdo_tranche_romano_touzi_correlated_stochastic_vol_smile_live_metric_from_market)
    }

    pub fn furfine_interbank_overnight_credit_tiering_lacour_little_borrower_credit_migration_prepayment_tarashev_zhu_correlation_misspecification_cdo_tranche_durrleman_spot_dynamics_local_implied_vol_surface_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.045);
        let vol = credit_scaled_vol(m, credit_bump, 0.18);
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
        self.eval_live_metric(Self::furfine_interbank_overnight_credit_tiering_lacour_little_borrower_credit_migration_prepayment_tarashev_zhu_correlation_misspecification_cdo_tranche_durrleman_spot_dynamics_local_implied_vol_surface_live_metric_from_market)
    }

    pub fn poole_whitesell_corridor_reserve_demand_green_shoven_interest_rate_lock_in_mortgage_duration_chapovsky_rennie_tavares_stochastic_intensity_cdo_ren_madan_qian_calibrated_local_stochastic_vol_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.0425) + credit_bump;
        let vol = credit_scaled_vol(m, credit_bump, 0.18);
        let pw = ql_curves::evaluate_poole_whitesell_corridor_reserve_demand(
            &ql_curves::PooleWhitesellCorridorReserveSpec {
                deposit_facility_rate_bps: rate * 10_000.0,
                lending_facility_rate_bps: rate * 10_000.0 + 50.0,
                aggregate_reserve_buffer: 18.0 - credit_bump * 100.0,
                payment_shock_volatility: 25.0 + credit_bump * 50.0,
                interbank_friction_wedge_bps: 6.0 + credit_bump * 20.0,
            },
        );
        let gs = ql_fixed_income::evaluate_green_shoven_interest_rate_lock_in_mortgage_duration(
            &ql_fixed_income::GreenShovenMortgageLockInSpec {
                contract_coupon_rate: 0.035,
                current_market_mortgage_rate: rate + 0.025,
                baseline_mobility_cpr: 0.11,
                lock_in_sensitivity_beta: 28.0,
                remaining_amortization_years: 22.0,
            },
        );
        let crt = ql_credit::evaluate_chapovsky_rennie_tavares_stochastic_intensity_cdo(
            &ql_credit::ChapovskyRennieTavaresCdoSpec {
                baseline_systemic_hazard_rate: 0.018 + credit_bump,
                systemic_intensity_volatility: 0.032 + credit_bump * 0.5,
                systemic_jump_arrival_rate: 0.08 + credit_bump,
                tranche_attachment_point: 0.03,
                tranche_detachment_point: 0.07,
            },
        );
        let rmq = ql_vol::evaluate_ren_madan_qian_calibrated_local_stochastic_vol(
            &ql_vol::RenMadanQianLocalStochVolSpec {
                dupire_local_volatility: vol,
                stochastic_volatility_state: 0.20,
                vol_of_vol_xi: 0.45 + credit_bump * 2.0,
                spot_vol_correlation: -0.65,
                log_moneyness_k: -0.10,
            },
        );
        let sb = ql_xva::evaluate_sorensen_bollier_swap_default_replacement_cva(
            &ql_xva::SorensenBollierSwapDefaultSpec {
                forward_par_swap_rate: rate,
                contract_swap_coupon: 0.040,
                swap_rate_volatility: 0.22 + credit_bump * 2.0,
                counterparty_hazard_rate: 0.016 + credit_bump,
                own_institution_hazard_rate: 0.009,
            },
        );
        let hhh = ql_commodities::evaluate_heinkel_howe_hughes_commodity_convenience_yield(
            &ql_commodities::HeinkelHoweHughesConvenienceSpec {
                spot_commodity_price: 78.0 + credit_bump * 50.0,
                marginal_production_cost: 74.0,
                demand_price_volatility: 0.30 + credit_bump * 2.0,
                inventory_to_consumption_ratio: 0.16,
                financing_and_storage_rate: rate + 0.02,
            },
        );
        let jr = ql_fx::evaluate_jeanne_rose_noise_trader_exchange_rate_regime(
            &ql_fx::JeanneRoseNoiseTraderFxSpec {
                fundamental_macro_volatility: 0.055,
                noise_sentiment_volatility: 0.085 + credit_bump * 2.0,
                noise_trader_entry_cost: 0.012,
                arbitrageur_risk_aversion: 3.2 + credit_bump * 10.0,
                interest_rate_differential: 0.022,
            },
        );
        let bh = ql_exotics::evaluate_ballotta_haberman_floating_ratchet_annuity_cliquet(
            &ql_exotics::BallottaHabermanAnnuityCliquetSpec {
                guaranteed_conversion_rate: 0.090,
                annual_cliquet_floor_rate: 0.025,
                reference_portfolio_volatility: vol,
                bond_yield_volatility: 0.014 + credit_bump * 0.2,
                prevailing_annuity_yield: rate,
            },
        );
        let hl = ql_portfolio::evaluate_heaton_lucas_background_income_risk_portfolio_choice(
            &ql_portfolio::HeatonLucasBackgroundRiskConfig {
                equity_excess_return: 0.065,
                equity_volatility: vol,
                background_income_volatility: 0.24 + credit_bump * 2.0,
                income_equity_correlation: 0.35 + credit_bump,
                background_income_wealth_share: 0.45,
            },
        );
        let sep = ql_portfolio::evaluate_seppi_upstairs_block_market_equilibrium_price_impact(
            &ql_portfolio::SeppiUpstairsBlockEquilibriumConfig {
                block_order_size_lots: 12.0 + credit_bump * 20.0,
                fundamental_volatility_bps: 85.0 + credit_bump * 200.0,
                upstairs_reputation_penalty_bps: 28.0,
                dealer_inventory_cost_bps_per_lot: 1.8,
                downstairs_kyle_lambda_bps_per_lot: 4.2 + credit_bump * 10.0,
            },
        );
        let gm = ql_dml::evaluate_gobbi_mancini_semimartingale_jump_truncation_covariation(
            &ql_dml::GobbiManciniJumpCovariationConfig {
                total_realized_quadratic_covariation: 0.028 + credit_bump * 0.5,
                asset_one_diffusive_volatility: vol,
                asset_two_diffusive_volatility: 0.22,
                diffusive_brownian_correlation: 0.52,
                truncation_threshold_multiplier: 3.5,
            },
        );
        let cm = ql_models::evaluate_campbell_mankiw_rule_of_thumb_consumption_sdf(
            &ql_models::CampbellMankiwRuleOfThumbConfig {
                rule_of_thumb_income_share_lambda: 0.48 + credit_bump * 2.0,
                expected_income_growth: 0.022,
                optimizer_intertemporal_elasticity: 0.45,
                disposable_income_volatility: 0.026 + credit_bump * 0.5,
                optimizer_risk_aversion_gamma: 6.5,
            },
        );
        pw.equilibrium_overnight_rate_bps * 0.05
            + gs.seasoned_pool_fair_value_pct * 0.15
            + crt.fair_tranche_spread_bps * 0.04
            + rmq.calibrated_lsv_implied_volatility * 25.0
            + sb.bilateral_net_swap_cva_bps * 0.35
            + hhh.equilibrium_one_year_futures_price * 0.18
            + jr.noise_trader_uip_risk_premium_bps * 0.06
            + bh.total_gao_liability_reserve_pct * 0.08
            + hl.optimal_heaton_lucas_equity_weight * 12.0
            + sep.total_upstairs_block_discount_bps * 0.40
            + gm.co_jump_covariation_share * 15.0
            + cm.campbell_mankiw_equity_premium_bps * 0.03
    }

    pub fn poole_whitesell_corridor_reserve_demand_green_shoven_interest_rate_lock_in_mortgage_duration_chapovsky_rennie_tavares_stochastic_intensity_cdo_ren_madan_qian_calibrated_local_stochastic_vol_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::poole_whitesell_corridor_reserve_demand_green_shoven_interest_rate_lock_in_mortgage_duration_chapovsky_rennie_tavares_stochastic_intensity_cdo_ren_madan_qian_calibrated_local_stochastic_vol_live_metric_from_market)
    }

    pub fn ashcraft_mcandrews_skeie_precautionary_reserves_interbank_hendershott_van_order_contingent_claims_mortgage_refinancing_pykhtin_multi_factor_gaussian_copula_granularity_cdo_fouque_lorig_sircar_second_order_multiscale_vol_smile_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let vol = credit_scaled_vol(m, credit_bump, 0.18);
        let ams = ql_curves::evaluate_ashcraft_mcandrews_skeie_precautionary_reserves_interbank(
            &ql_curves::AshcraftMcAndrewsSkeiePrecautionaryReservesSpec {
                payment_shock_volatility_bn: 8.5 + credit_bump * 100.0,
                interbank_credit_reluctance: 0.48 + credit_bump * 8.0,
                discount_window_stigma_bps: 85.0 + credit_bump * 500.0,
                aggregate_excess_reserves_bn: 24.0,
                morning_hoarding_weight: 0.62,
            },
        );
        let hvo =
            ql_fixed_income::evaluate_hendershott_van_order_contingent_claims_mortgage_refinancing(
                &ql_fixed_income::HendershottVanOrderMortgageSpec {
                    contract_coupon_rate: 0.065,
                    current_market_mortgage_rate: 0.052 + credit_bump,
                    interest_rate_volatility: 0.014 + credit_bump * 0.2,
                    refinancing_transaction_cost_pct: 0.022,
                    exogenous_turnover_hazard: 0.06,
                },
            );
        let pyk = ql_credit::evaluate_pykhtin_multi_factor_gaussian_copula_granularity_cdo(
            &ql_credit::PykhtinMultiFactorCdoSpec {
                portfolio_default_probability: 0.025 + credit_bump,
                intra_sector_correlation: 0.24 + credit_bump * 2.0,
                inter_sector_correlation: 0.55 + credit_bump * 2.0,
                effective_sector_count: 6.0,
                effective_obligor_count: 160.0,
            },
        );
        let fls = ql_vol::evaluate_fouque_lorig_sircar_second_order_multiscale_vol_smile(
            &ql_vol::FouqueLorigSircarMultiscaleSmileSpec {
                effective_homogenized_vol: vol,
                log_moneyness: -0.12,
                time_to_maturity: 0.75,
                fast_factor_skew_v3: -0.028 - credit_bump,
                slow_factor_skew_v1: -0.018,
                second_order_curvature_c2: 0.016 + credit_bump * 0.5,
            },
        );
        let ls = ql_xva::evaluate_lipton_sepp_structural_correlated_jump_cds_cva(
            &ql_xva::LiptonSeppStructuralJumpCdsCvaSpec {
                reference_distance_to_default: 2.10 - credit_bump * 10.0,
                counterparty_distance_to_default: 2.35 - credit_bump * 10.0,
                diffusive_asset_correlation: 0.42 + credit_bump * 2.0,
                simultaneous_downward_jump_intensity: 0.045 + credit_bump,
                reference_cds_lgd_notional: 25.0,
            },
        );
        let wrk = ql_commodities::evaluate_working_supply_of_storage_negative_cost_carry_curve(
            &ql_commodities::WorkingSupplyOfStorageSpec {
                spot_commodity_price: 76.0 + credit_bump * 200.0,
                commercial_inventory_ratio: 0.14,
                full_physical_carry_rate: 0.085 + credit_bump,
                working_scarcity_curvature: 0.28,
                calendar_spread_horizon_years: 0.50,
            },
        );
        let dum = ql_fx::evaluate_dumas_spatially_separated_shipping_cost_real_fx(
            &ql_fx::DumasSpatiallySeparatedRealFxSpec {
                log_capital_stock_imbalance: 0.065 + credit_bump * 2.0,
                iceberg_shipping_cost_rate: 0.12,
                relative_risk_aversion: 2.20,
                productivity_shock_volatility: 0.085 + credit_bump,
                capital_productivity_drift: 0.075,
            },
        );
        let bkr = ql_exotics::evaluate_bauer_kling_russ_universal_variable_annuity_gmb_ratchet(
            &ql_exotics::BauerKlingRussUniversalGmbSpec {
                subaccount_fund_volatility: vol,
                guaranteed_minimum_rollup_rate: 0.030,
                annual_ratchet_step_up_weight: 0.65,
                rider_fee_rate: 0.015,
                dynamic_surrender_rationality: 0.45 + credit_bump * 5.0,
            },
        );
        let wac = ql_portfolio::evaluate_wachter_exact_complete_market_mean_reverting_allocation(
            &ql_portfolio::WachterMeanRevertingAllocationSpec {
                current_sharpe_ratio_state: 0.36 + credit_bump * 2.0,
                long_run_sharpe_ratio: 0.34,
                sharpe_mean_reversion_speed: 0.25,
                return_volatility: vol,
                risk_aversion_gamma: 4.5,
                remaining_horizon_years: 10.0,
            },
        );
        let km = ql_portfolio::evaluate_keim_madhavan_upstairs_block_information_leakage_impact(
            &ql_portfolio::KeimMadhavanUpstairsBlockLeakageSpec {
                block_fraction_shares_outstanding: 0.035,
                upstairs_search_days: 2.5 + credit_bump * 20.0,
                information_leakage_intensity: 0.45,
                stock_return_volatility: vol,
                dealer_inventory_risk_aversion: 1.35 + credit_bump * 10.0,
            },
        );
        let tod = ql_dml::evaluate_todorov_multipower_characteristic_jump_stochastic_vol(
            &ql_dml::TodorovCharacteristicJumpStochVolSpec {
                realized_quadratic_variation: 0.048 + credit_bump * 0.5,
                realized_bipower_variation: 0.034,
                realized_tripower_quarticity: 0.0018 + credit_bump * 0.02,
                characteristic_transform_frequency: 2.50,
                diffusive_variance_autocorrelation: 0.76,
            },
        );
        let con = ql_models::evaluate_constantinides_internal_habit_persistence_equity_puzzle_sdf(
            &ql_models::ConstantinidesInternalHabitSdfSpec {
                utility_curvature_gamma: 2.20,
                habit_to_consumption_ratio: 0.72 + credit_bump * 2.0,
                habit_decay_rate_a: 0.45,
                habit_formation_parameter_b: 0.32,
                consumption_growth_volatility: 0.018 + credit_bump * 0.2,
            },
        );
        ams.intraday_fed_funds_volatility_bps * 0.15
            + hvo.callable_mortgage_price_pct * 0.08
            + pyk.total_multi_factor_credit_var * 20.0
            + fls.total_second_order_implied_vol * 18.0
            + ls.total_structural_jump_cds_cva * 2.50
            + wrk.equilibrium_futures_price * 0.12
            + dum.conditional_real_fx_volatility * 15.0
            + bkr.fair_equilibrium_rider_fee_bps * 0.04
            + wac.total_optimal_equity_weight * 8.00
            + km.total_initiation_to_trade_cost_bps * 0.20
            + tod.gmm_characteristic_efficiency_score * 6.00
            + con.internal_habit_equity_risk_premium * 40.0
    }

    pub fn ashcraft_mcandrews_skeie_precautionary_reserves_interbank_hendershott_van_order_contingent_claims_mortgage_refinancing_pykhtin_multi_factor_gaussian_copula_granularity_cdo_fouque_lorig_sircar_second_order_multiscale_vol_smile_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::ashcraft_mcandrews_skeie_precautionary_reserves_interbank_hendershott_van_order_contingent_claims_mortgage_refinancing_pykhtin_multi_factor_gaussian_copula_granularity_cdo_fouque_lorig_sircar_second_order_multiscale_vol_smile_live_metric_from_market)
    }

    pub fn clouse_dow_discount_window_stigma_fixed_cost_fed_funds_mcconnell_singh_rational_prepayment_cmo_tranche_valuation_gibson_synthetic_cdo_tranche_correlation_leverage_britten_jones_neuberger_option_implied_stochastic_vol_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let vol = credit_scaled_vol(m, credit_bump, 0.18);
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
        self.eval_live_metric(Self::clouse_dow_discount_window_stigma_fixed_cost_fed_funds_mcconnell_singh_rational_prepayment_cmo_tranche_valuation_gibson_synthetic_cdo_tranche_correlation_leverage_britten_jones_neuberger_option_implied_stochastic_vol_live_metric_from_market)
    }

    pub fn ho_saunders_dealer_interest_rate_margin_interbank_spread_mikkelson_convertible_debt_forced_conversion_signaling_frey_mcneil_dependent_defaults_latent_variable_cdo_rubinstein_implied_binomial_tree_edgeworth_smile_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let vol = credit_scaled_vol(m, credit_bump, 0.18);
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
        self.eval_live_metric(Self::ho_saunders_dealer_interest_rate_margin_interbank_spread_mikkelson_convertible_debt_forced_conversion_signaling_frey_mcneil_dependent_defaults_latent_variable_cdo_rubinstein_implied_binomial_tree_edgeworth_smile_live_metric_from_market)
    }

    pub fn klingler_syrstad_sofr_repo_spike_longstaff_mithal_neis_cds_bond_basis_pan_singleton_sovereign_cds_medvedev_scaillet_short_maturity_smile_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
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
        self.eval_live_metric(Self::klingler_syrstad_sofr_repo_spike_longstaff_mithal_neis_cds_bond_basis_pan_singleton_sovereign_cds_medvedev_scaillet_short_maturity_smile_live_metric_from_market)
    }
}
