//! Inflation/TIPS, cross-currency/quanto FX smile, and energy/commodity workstation telemetry.

use super::helpers::*;
use crate::prelude::*;
use crate::{DeskWorkstation, MarketSnapshot};

impl DeskWorkstation {
    pub fn brigo_nss_krd_tips_floor_rmv_triangle_sticky_lv_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
        let vol = m.eq_vol.max(0.05);
        let dx0 = (spot / 100.0 - 1.0) * 0.005 + credit_bump * 0.1;
        let dx1 = (r - 0.03) * 0.005 + credit_bump * 0.1;
        let dx2 = (vol - 0.20) * 0.005 - credit_bump * 0.1;
        let dx3 = credit_bump * 0.01 + inflation * 0.001;

        let nss = ql_curves::evaluate_brigo_tuckman_nss_and_key_rate_durations(
            &ql_curves::BrigoTuckmanNssKeyRateDurationSpec {
                beta0_level: 0.045 + dx0,
                beta1_slope: -0.015 + dx1,
                beta2_hump1: 0.018 + dx2,
                beta3_hump2: -0.008 + dx3,
                tau1_decay: 1.8,
                tau2_decay: 5.5,
                eval_maturity: 4.0,
                cashflow_weights_2y_5y_10y: [0.25, 0.35, 0.40],
            },
        );
        let tips = ql_fixed_income::evaluate_tuckman_fabozzi_tips_deflation_floor_and_bei(
            &ql_fixed_income::TuckmanFabozziTipsDeflationFloorSpec {
                base_cpi_index: 295.0,
                current_cpi_index: 300.0 + (spot - 100.0) * 0.1,
                nominal_treasury_yield: 0.042 + dx1,
                real_tips_yield: 0.019 + dx2,
                real_coupon_rate: 0.0175,
                cpi_volatility: 0.025 + dx3,
                inflation_risk_premium: 0.003,
                tips_liquidity_premium: 0.0015,
                maturity_years: 5.0,
            },
        );
        let rec = ql_credit::evaluate_schonbucher_lando_rmv_rt_rfv_recovery_triangle(
            &ql_credit::SchonbucherLandoRecoveryConventionSpec {
                par_amount: 100.0,
                risk_free_rate: 0.04 + dx0,
                hazard_rate_lambda: 0.035 + dx1,
                recovery_rate: 0.40 + dx2,
                coupon_rate: 0.05 + dx3,
                maturity_years: 5.0,
            },
        );
        let slv = ql_vol::evaluate_gatheral_bergomi_sticky_vs_local_vol_delta(
            &ql_vol::GatheralBergomiStickyLocalVolDeltaSpec {
                spot_price: spot,
                strike_price: 100.0,
                risk_free_rate: r,
                dividend_yield: 0.01,
                forward_start_t1: 0.5,
                maturity_t2: 1.5,
                atm_vol: vol,
                log_moneyness_skew_s0: -0.15,
                sv_mean_reversion_kappa: 1.2,
            },
        );
        let mva = ql_xva::evaluate_gregory_bilateral_simm_vs_ccp_mva(
            &ql_xva::GregoryBilateralSimmVsCcpMvaSpec {
                portfolio_annual_volatility: 15.0 + dx0 * 10.0,
                bilateral_mpor_years: 10.0 / 250.0,
                ccp_mpor_years: 5.0 / 250.0,
                exposure_decay_kappa: 0.12 + dx1,
                im_funding_spread: 0.0085 + dx2,
                cpty_hazard_rate: 0.015 + dx3,
                cpty_lgd: 0.60,
                risk_free_rate: r,
                ccp_default_fund_contribution: 0.35,
                capital_hurdle_rate: 0.10,
                maturity_years: 5.0,
            },
        );
        let ss = ql_commodities::evaluate_schwartz_smith_two_factor_and_kalman_update(
            &ql_commodities::SchwartzSmithTwoFactorKalmanSpec {
                prior_short_term_chi0: 0.08 + dx0,
                prior_equilibrium_xi0: 4.20 + dx1,
                mean_reversion_kappa: 1.4 + dx2,
                equilibrium_drift_mu: 0.01,
                short_term_vol_sigma_chi: 0.28 + dx3,
                equilibrium_vol_sigma_xi: 0.14,
                factor_correlation_rho: 0.30,
                maturity_years: 1.0,
                prior_var_p11: 0.04,
                prior_var_p22: 0.02,
                observed_log_futures: 4.32,
                measurement_noise_var_r: 0.005,
            },
        );
        let dnt = ql_fx::evaluate_wystup_clark_fx_double_no_touch_vanna_volga(
            &ql_fx::WystupClarkFxDoubleNoTouchSpec {
                spot_fx: 1.08 + dx0,
                lower_barrier_l: 1.02,
                upper_barrier_u: 1.15,
                domestic_rate: r,
                foreign_rate: 0.025 + dx2,
                atm_vol: 0.085 + dx3,
                risk_reversal_25d: -0.012,
                butterfly_25d: 0.0035,
                overhedge_survival_weight: 0.65,
                maturity_years: 0.5,
            },
        );
        let tmr = ql_exotics::evaluate_bouzoubaa_timer_option_variance_clock(
            &ql_exotics::BouzoubaaTimerOptionVarianceClockSpec {
                spot_price: spot,
                strike_price: 100.0,
                risk_free_rate: r,
                target_budget_vol: 0.16 + dx3,
                nominal_horizon_years: 1.0,
                market_implied_vol: vol,
                expected_realized_vol: 0.20,
                vol_of_vol_xi: 0.30,
            },
        );
        let bl = ql_portfolio::evaluate_meucci_black_litterman_woodbury_equivalence(
            &ql_portfolio::MeucciBlackLittermanWoodburySpec {
                covariance_3x3: [
                    [0.040 + dx0, 0.010, 0.004],
                    [0.010, 0.025 + dx1, 0.005],
                    [0.004, 0.005, 0.010 + dx2],
                ],
                market_cap_weights: [0.50, 0.30, 0.20],
                risk_aversion_delta: 2.5,
                tau_scalar: 0.05,
                view_pick_vector: [1.0, -1.0, 0.0],
                view_target_q: 0.045 + dx3,
                view_uncertainty_omega: 0.0015,
            },
        );
        let ac = ql_portfolio::evaluate_gueant_almgren_chriss_hyperbolic_liquidation(
            &ql_portfolio::GueantAlmgrenChrissHyperbolicSpec {
                initial_inventory_x0: 100.0 + dx0 * 10.0,
                horizon_years_t: 0.25,
                temporary_impact_eta: 0.002 + dx1 * 0.1,
                permanent_impact_gamma: 0.0005,
                asset_volatility_sigma: vol,
                risk_aversion_lambda: 0.15 + dx3,
            },
        );
        let enet = ql_dml::evaluate_hastie_zou_elastic_net_and_grouping(
            &ql_dml::HastieZouElasticNetGroupingSpec {
                collinear_rho01: 0.92,
                feature_target_corrs: [0.68 + dx0, 0.65 + dx1, 0.42 + dx2],
                lasso_penalty_lambda1: 0.08,
                ridge_penalty_lambda2: 0.25 + dx3,
            },
        );
        let nk = ql_models::evaluate_ljungqvist_new_keynesian_three_equation_ree(
            &ql_models::LjungqvistNewKeynesianReeSpec {
                risk_aversion_sigma: 1.5 + dx0,
                discount_factor_beta: 0.99,
                calvo_phillips_kappa: 0.15 + dx1,
                taylor_inflation_phi_pi: 1.50 + dx2,
                taylor_output_phi_y: 0.125 + dx3,
                natural_rate_persistence_rho: 0.80,
                natural_rate_shock_rn: 0.015 + credit_bump,
            },
        );
        nss.total_fisher_weil_duration
            + tips.floored_tips_fair_value * 0.01
            + rec.rfv_coupon_bond_fair_value * 0.01
            + slv.dupire_local_vol_delta
            + mva.central_clearing_xva_savings
            + ss.posterior_fitted_log_futures
            + dnt.smile_adjusted_dnt_pv
            + tmr.timer_call_fair_value * 0.1
            + bl.posterior_view_expected_return
            + ac.optimal_mean_variance_objective
            + enet.elastic_net_objective_value
            + nk.equilibrium_policy_rate
    }

    pub fn brigo_nss_krd_tips_floor_rmv_triangle_sticky_lv_live_metric(&self) -> f64 {
        self.eval_live_metric(
            Self::brigo_nss_krd_tips_floor_rmv_triangle_sticky_lv_live_metric_from_market,
        )
    }

    pub fn brigo_xccy_mtm_spec_pool_marshall_olkin_vix_vvix_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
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
        self.eval_live_metric(
            Self::brigo_xccy_mtm_spec_pool_marshall_olkin_vix_vvix_live_metric_from_market,
        )
    }

    pub fn brigo_ois_fallback_collared_frn_cds_fep_spark_prdc_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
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
        self.eval_live_metric(
            Self::brigo_ois_fallback_collared_frn_cds_fep_spark_prdc_live_metric_from_market,
        )
    }

    pub fn henrard_tenor_basis_msr_recapture_cdo_base_corr_kiko_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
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
        self.eval_live_metric(
            Self::henrard_tenor_basis_msr_recapture_cdo_base_corr_kiko_live_metric_from_market,
        )
    }

    pub fn lyashenko_fmm_caplet_tuckman_cpi_seasonality_brigo_alfonsi_cir_fouque_sv_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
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
        self.eval_live_metric(Self::lyashenko_fmm_caplet_tuckman_cpi_seasonality_brigo_alfonsi_cir_fouque_sv_live_metric_from_market)
    }

    pub fn bianchetti_two_curve_quanto_bdt_callable_bond_schonbucher_cds_swaption_bates_svj_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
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
        self.eval_live_metric(Self::bianchetti_two_curve_quanto_bdt_callable_bond_schonbucher_cds_swaption_bates_svj_live_metric_from_market)
    }

    pub fn ametrano_bianchetti_tenor_basis_fabozzi_hayre_io_po_strip_hull_brigo_wwr_cds_bossens_vanna_volga_barrier_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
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
        self.eval_live_metric(Self::ametrano_bianchetti_tenor_basis_fabozzi_hayre_io_po_strip_hull_brigo_wwr_cds_bossens_vanna_volga_barrier_live_metric_from_market)
    }

    pub fn mercurio_russo_ibor_ois_basis_jarrow_yildirim_yoy_inflation_duffie_lando_hybrid_cds_bayer_friz_gatheral_rough_skew_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
        let vol = m.eq_vol.max(0.15);

        let mr_basis = ql_curves::evaluate_mercurio_russo_ibor_ois_credit_liquidity_basis(
            &ql_curves::MercurioRussoIborOisCreditLiquiditySpec {
                ois_rate_r: r,
                interbank_credit_hazard_lambda: 0.0045 + credit_bump * 0.5,
                interbank_loss_given_default: 0.60,
                term_liquidity_spread_l: 0.0018 + credit_bump * 0.2,
                credit_liquidity_covariance_gamma: 0.0008,
                accrual_tenor_tau: 0.50,
            },
        );
        let jy_yoy =
            ql_fixed_income::evaluate_jarrow_yildirim_yoy_inflation_swap_convexity_adjustment(
                &ql_fixed_income::JarrowYildirimYoyInflationConvexitySpec {
                    nominal_forward_rate_f_n: r + 0.006,
                    real_forward_rate_f_r: r - inflation,
                    nominal_rate_volatility_sigma_n: 0.0085,
                    real_rate_volatility_sigma_r: 0.0065,
                    cpi_index_volatility_sigma_i: 0.012 + credit_bump,
                    nominal_real_correlation_rho_nr: 0.55,
                    real_cpi_correlation_rho_ri: -0.25,
                    period_start_years_t_prev: 4.0,
                },
            );
        let dl_cds = ql_credit::evaluate_duffie_lando_das_sundaram_imperfect_information_cds_spread(
            &ql_credit::DuffieLandoDasSundaramHybridCdsSpec {
                reported_log_distance_to_default: 0.55 - credit_bump * 4.0,
                asset_volatility_sigma_v: 0.25,
                accounting_noise_std_a: 0.18,
                surprise_jump_hazard_lambda0: 0.032 + credit_bump,
                jump_leverage_sensitivity_eta: 1.40,
                recovery_rate_r: 0.40,
                maturity_years_t: 1.0,
            },
        );
        let bfg_skew = ql_vol::evaluate_bayer_friz_gatheral_rough_bergomi_power_law_skew(
            &ql_vol::BayerFrizGatheralRoughSkewSpec {
                initial_forward_variance_xi0: vol * vol,
                hurst_exponent_h: 0.12,
                vol_of_vol_eta: 1.85 + credit_bump * 5.0,
                spot_vol_correlation_rho: -0.75,
                log_moneyness_k: -0.08,
                maturity_years_t: 0.25,
            },
        );
        let aps_mpor = ql_xva::evaluate_andersen_pykhtin_sokol_mpor_dispute_spike_cva(
            &ql_xva::AndersenPykhtinSokolMporDisputeSpec {
                portfolio_mtm_volatility_sigma: 42.0,
                base_mpor_years_delta: 0.040,
                unpaid_cashflow_spike_c: 3.20,
                variation_margin_receipt_fraction_alpha: 0.25,
                initial_margin_cushion_i0: 4.50,
                counterparty_hazard_lambda: 0.024 + credit_bump,
                counterparty_lgd: 0.60,
                ois_discount_rate_r: r,
            },
        );
        let bs_crack =
            ql_commodities::evaluate_bjerksund_stensland_three_asset_321_refinery_crack_option(
                &ql_commodities::BjerksundStenslandRefineryCrack321Spec {
                    crude_futures_price_f_c: 76.0 + inflation * 50.0,
                    gasoline_futures_price_f_g: 94.0 + inflation * 60.0,
                    distillate_futures_price_f_h: 98.0 + inflation * 65.0,
                    refining_strike_k: 16.0,
                    refined_basket_volatility_sigma_p: 0.29 + credit_bump,
                    crude_volatility_sigma_c: 0.27,
                    basket_crude_correlation_rho: 0.86,
                    risk_free_rate_r: r,
                },
            );
        let cc_pcs = ql_fx::evaluate_carr_chou_put_call_symmetry_static_barrier_replication(
            &ql_fx::CarrChouSymmetryBarrierReplicationSpec {
                spot_fx_s0: 1.12,
                strike_k: 1.10,
                down_barrier_h: 1.02,
                domestic_rate_rd: r,
                foreign_rate_rf: 0.028,
                call_strike_volatility_sigma_k: 0.115 + credit_bump,
                reflected_put_volatility_sigma_star: 0.132 + credit_bump,
                maturity_years_t: 1.0,
            },
        );
        let cjy_par = ql_exotics::evaluate_chesney_jeanblanc_yor_parisian_excursion_barrier_call(
            &ql_exotics::ChesneyJeanblancYorParisianBarrierSpec {
                spot_price_s0: spot,
                strike_k: spot * 0.95,
                down_barrier_h: spot * 0.87,
                excursion_window_years_d: 0.06,
                risk_free_rate_r: r,
                dividend_yield_q: 0.015,
                volatility_sigma: vol,
                maturity_years_t: 1.0,
            },
        );
        let dmb_norm =
            ql_portfolio::evaluate_demiguel_brodie_norm_constrained_minimum_variance_shrinkage(
                &ql_portfolio::DeMiguelBrodieNormConstrainedPortfolioSpec {
                    asset_1_variance_v1: vol * vol,
                    asset_2_variance_v2: 0.028,
                    asset_correlation_rho12: 0.25,
                    ridge_norm_penalty_lambda2: 0.018 + credit_bump,
                    gross_exposure_penalty_lambda1: 0.008,
                    asset_1_expected_return_mu1: 0.075,
                    asset_2_expected_return_mu2: 0.052,
                },
            );
        let glft_mm = ql_portfolio::evaluate_gueant_lehalle_tapia_inventory_market_making_quotes(
            &ql_portfolio::GueantLehalleTapiaMarketMakingSpec {
                current_inventory_q: 3.0,
                mid_price_volatility_sigma: 0.45 + credit_bump * 5.0,
                risk_aversion_gamma: 0.12,
                order_intensity_decay_kappa: 1.60,
                baseline_arrival_intensity_a: 18.0,
                remaining_horizon_tau: 0.50,
            },
        );
        let hw_spa = ql_dml::evaluate_hansen_white_superior_predictive_ability_test(
            &ql_dml::HansenWhiteSuperiorPredictiveAbilitySpec {
                model_1_mean_loss_reduction_d1: 0.045 + credit_bump,
                model_2_mean_loss_reduction_d2: -0.024,
                model_1_hac_variance_w1: 0.065,
                model_2_hac_variance_w2: 0.080,
                cross_model_correlation_rho12: 0.35,
                out_of_sample_observations_n: 150.0,
            },
        );
        let bs_par = ql_models::evaluate_brunnermeier_sannikov_intermediary_volatility_paradox(
            &ql_models::BrunnermeierSannikovVolatilityParadoxSpec {
                intermediary_wealth_share_eta: 0.24 - credit_bump * 2.0,
                fundamental_capital_volatility_sigma: 0.025 + credit_bump * 0.5,
                expert_productivity_wedge_delta_a: 0.055,
                fire_sale_illiquidity_sensitivity_phi: 2.20,
                household_discount_rate_rho: 0.050,
                intermediary_leverage_ratio: 3.20,
            },
        );

        mr_basis.total_ibor_ois_additive_basis * 1000.0
            + jy_yoy.discounted_yoy_swaplet_value
            + dl_cds.fair_short_maturity_cds_spread * 100.0
            + bfg_skew.rough_bergomi_implied_volatility * 10.0
            + aps_mpor.aps_mpor_adjusted_cva
            + bs_crack.refinery_321_crack_call_value
            + cc_pcs.static_replicated_down_and_out_call * 100.0
            + cjy_par.parisian_down_and_out_call_value * 0.5
            + dmb_norm.regularized_portfolio_sharpe_ratio * 10.0
            + glft_mm.expected_instantaneous_spread_capture
            + hw_spa.hansen_spa_adjusted_p_value * 100.0
            + bs_par.volatility_paradox_amplification_ratio
    }

    pub fn mercurio_russo_ibor_ois_basis_jarrow_yildirim_yoy_inflation_duffie_lando_hybrid_cds_bayer_friz_gatheral_rough_skew_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::mercurio_russo_ibor_ois_basis_jarrow_yildirim_yoy_inflation_duffie_lando_hybrid_cds_bayer_friz_gatheral_rough_skew_live_metric_from_market)
    }

    pub fn cieslak_povala_trend_inflation_cycle_gabaix_krishnamurthy_vigneron_mbs_oas_errais_giesecke_goldberg_hawkes_credit_martin_bondarenko_svix_lower_bound_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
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
        self.eval_live_metric(Self::cieslak_povala_trend_inflation_cycle_gabaix_krishnamurthy_vigneron_mbs_oas_errais_giesecke_goldberg_hawkes_credit_martin_bondarenko_svix_lower_bound_live_metric_from_market)
    }

    pub fn bianchetti_mercurio_multi_curve_fra_quanto_acharya_amihud_bharath_liquidity_stress_brigo_alfonsi_correlated_cir_cds_fukasawa_asymptotic_skew_varswap_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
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
        self.eval_live_metric(Self::bianchetti_mercurio_multi_curve_fra_quanto_acharya_amihud_bharath_liquidity_stress_brigo_alfonsi_correlated_cir_cds_fukasawa_asymptotic_skew_varswap_live_metric_from_market)
    }

    pub fn hanson_stein_greenwood_vayanos_duration_supply_fleckenstein_longstaff_lustig_tips_puzzle_collin_dufresne_goldstein_yang_super_senior_cdo_todorov_option_spot_volatility_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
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
        self.eval_live_metric(Self::hanson_stein_greenwood_vayanos_duration_supply_fleckenstein_longstaff_lustig_tips_puzzle_collin_dufresne_goldstein_yang_super_senior_cdo_todorov_option_spot_volatility_live_metric_from_market)
    }

    pub fn wright_inflation_uncertainty_damico_fan_kitsul_tips_liquidity_culp_nozawa_veronesi_pseudo_firm_bollerslev_todorov_xu_tail_predictability_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
        let vol = m.eq_vol.max(0.15);

        let w_tp = ql_curves::evaluate_wright_inflation_uncertainty_term_premium(
            &ql_curves::WrightInflationUncertaintyTermPremiumSpec {
                survey_inflation_forecast_dispersion_sigma_pi: 0.0045
                    + inflation * 0.1
                    + credit_bump * 0.2,
                survey_growth_forecast_dispersion_sigma_g: 0.0060 + credit_bump * 0.2,
                inflation_targeting_credibility_theta_it: 0.65,
                inflation_growth_uncertainty_correlation_rho: 0.35,
                inflation_uncertainty_slope_beta_pi: 0.85,
                real_growth_uncertainty_slope_beta_g: 0.32,
                maturity_decay_kappa_pi: 0.18,
                maturity_years_tau: 10.0,
            },
        );
        let dfk_tips = ql_fixed_income::evaluate_damico_fan_kitsul_tips_liquidity_inflation_wedge(
            &ql_fixed_income::DamicoFanKitsulTipsLiquidityPremiumSpec {
                nominal_treasury_yield_y_nom: r + 0.0125,
                tips_real_yield_y_tips: r - inflation + 0.0110,
                tips_repo_bid_ask_wedge_s_repo: 0.0022 + credit_bump * 0.5,
                flight_to_safety_stress_v_fts: vol + credit_bump * 2.0,
                inflation_volatility_sigma_pi: 0.0065,
                inflation_risk_premium_loading_beta: 0.55,
                liquidity_decay_kappa_l: 0.25,
                maturity_years_tau: 10.0,
            },
        );
        let cnv_cred = ql_credit::evaluate_culp_nozawa_veronesi_pseudo_firm_credit_spread(
            &ql_credit::CulpNozawaVeronesiPseudoFirmCreditSpec {
                asset_spot_value_a0: spot,
                pseudo_debt_face_value_k: spot * 0.65,
                risk_free_rate_r: r + 0.01,
                left_tail_put_implied_vol_sigma: vol + 0.10 + credit_bump * 2.0,
                maturity_years_t: 2.0,
                observed_corporate_spread_bps: 165.0 + credit_bump * 5_000.0,
            },
        );
        let btx_tail = ql_vol::evaluate_bollerslev_todorov_xu_tail_variance_predictability(
            &ql_vol::BollerslevTodorovXuTailPredictabilitySpec {
                risk_neutral_continuous_variance_cv_q: vol * vol * 0.55,
                physical_continuous_variance_cv_p: vol * vol * 0.44,
                risk_neutral_left_jump_variation_jv_q: 0.0145 + credit_bump * 0.5,
                physical_left_jump_variation_jv_p: 0.0035,
                diffusive_vrp_predictive_slope_beta_d: 1.80,
                left_tail_vrp_predictive_slope_beta_t: 6.40,
                forecast_horizon_years_h: 0.50,
            },
        );
        let pl_csa = ql_xva::evaluate_piterbarg_lou_multicurrency_csa_ctd_collateral(
            &ql_xva::PiterbargLouMulticurrencyCsaCtdSpec {
                collateralized_exposure_e0: 120.0 + credit_bump * 500.0,
                domestic_collateral_spread_s1: 0.0015 + credit_bump * 0.2,
                foreign_swapped_collateral_spread_s2: 0.0028 + credit_bump * 0.4,
                collateral_spread_diff_vol_sigma: 0.0020,
                switch_horizon_years_t: 3.0,
                operational_switching_friction_c: 0.0004,
            },
        );
        let bp_fin = ql_commodities::evaluate_basak_pavlova_commodity_index_financialization(
            &ql_commodities::BasakPavlovaCommodityFinancializationSpec {
                fundamental_futures_price_f0: 75.0 + inflation * 100.0,
                institutional_wealth_share_lambda: 0.38 + credit_bump * 2.0,
                benchmark_importance_theta: 1.65,
                index_commodity_weight_alpha: 0.30,
                fundamental_supply_volatility_sigma_f: 0.24,
                equity_market_volatility_sigma_eq: vol,
            },
        );
        let mtsv_fx = ql_fx::evaluate_mueller_tahbaz_salehi_vedolin_fomc_fx_uncertainty(
            &ql_fx::MuellerTahbazSalehiVedolinFomcFxSpec {
                monetary_policy_uncertainty_sigma_mpu: 0.85 + credit_bump * 10.0,
                foreign_minus_us_rate_differential_di: 0.024 + credit_bump,
                baseline_fomc_drift_alpha: 0.0008,
                mpu_return_loading_beta_mpu: 0.0022,
                carry_mpu_interaction_slope_beta_c: 0.065,
                dealer_intermediary_risk_aversion_gamma: 1.35,
            },
        );
        let kw_bar = ql_exotics::evaluate_kou_wang_double_exponential_jump_first_passage_barrier(
            &ql_exotics::KouWangJumpFirstPassageBarrierSpec {
                spot_price_s0: spot,
                upper_barrier_h: spot * 1.20,
                risk_free_rate_r: r + 0.02,
                diffusive_volatility_sigma: vol,
                jump_intensity_lambda: 1.50 + credit_bump * 10.0,
                upward_jump_probability_p: 0.45,
                upward_jump_decay_eta1: 10.0,
                downward_jump_decay_eta2: 8.0,
            },
        );
        let alz_max = ql_portfolio::evaluate_ao_li_zheng_maxser_sparse_portfolio(
            &ql_portfolio::AoLiZhengMaxserSparsePortfolioSpec {
                asset_count_n: 50.0,
                sample_size_t: 240.0,
                sample_squared_sharpe_theta_s2: 0.65 + credit_bump * 5.0,
                target_volatility_sigma_target: 0.12 + credit_bump,
                lasso_sparsity_tuning_ratio_zeta: 0.45,
            },
        );
        let menk_hft = ql_portfolio::evaluate_menkveld_multi_venue_hft_market_making(
            &ql_portfolio::MenkveldMultiVenueHftMarketMakingSpec {
                quoted_half_spread_bps: 1.85 + credit_bump * 20.0,
                passive_venue_volume_v: 25_000.0,
                adverse_selection_fill_fraction_alpha: 0.36 + credit_bump * 2.0,
                entrant_venue_maker_rebate_bps: 0.28,
                rms_inventory_position_i: 42.0,
                inventory_mean_reversion_speed_kappa: 8.5,
                intraday_volatility_sigma: 0.018 + credit_bump * 0.2,
            },
        );
        let ps_semi = ql_dml::evaluate_patton_sheppard_good_bad_realized_semivariance(
            &ql_dml::PattonSheppardRealizedSemivarianceSpec {
                upside_realized_semivariance_rs_plus: 0.000085 + credit_bump * 0.001,
                downside_realized_semivariance_rs_minus: 0.000165 + credit_bump * 0.003,
                weekly_realized_variance_rv_w: 0.000210 + credit_bump * 0.002,
                monthly_realized_variance_rv_m: 0.000190 + credit_bump * 0.001,
                upside_semivariance_loading_beta_plus: 0.12,
                downside_semivariance_loading_beta_minus: 0.58,
            },
        );
        let bksy_lrr = ql_models::evaluate_bansal_kiku_shaliastovich_yaron_macro_volatility_lrr(
            &ql_models::BansalKikuShaliastovichYaronVolatilityLrrSpec {
                relative_risk_aversion_gamma: 7.5 + credit_bump * 20.0,
                intertemporal_elasticity_psi: 1.5,
                growth_news_persistence_rho_x: 0.975,
                volatility_persistence_nu_sigma: 0.985,
                spot_macro_variance_sigma2: 0.000064 + credit_bump * 0.001,
                volatility_of_variance_sigma_w: 0.00025,
                dividend_leverage_phi_d: 3.2,
            },
        );

        w_tp.total_nominal_term_premium_bps * 0.02
            + dfk_tips.true_expected_inflation_bps * 0.01
            + cnv_cred.illiquidity_and_bankruptcy_friction_wedge_bps * 0.02
            + btx_tail.predicted_market_excess_return * 10.0
            + pl_csa.multicurrency_ctd_colva * 0.5
            + bp_fin.financialized_futures_price * 0.05
            + mtsv_fx.total_fomc_announcement_fx_premium_bps * 0.05
            + kw_bar.first_passage_laplace_transform * 5.0
            + alz_max.expected_out_of_sample_sharpe_ratio * 5.0
            + menk_hft.net_hft_market_making_profit * 0.2
            + ps_semi.shar_realized_variance_forecast * 2_000.0
            + bksy_lrr.total_bksy_equity_risk_premium * 10.0
    }

    pub fn wright_inflation_uncertainty_damico_fan_kitsul_tips_liquidity_culp_nozawa_veronesi_pseudo_firm_bollerslev_todorov_xu_tail_predictability_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::wright_inflation_uncertainty_damico_fan_kitsul_tips_liquidity_culp_nozawa_veronesi_pseudo_firm_bollerslev_todorov_xu_tail_predictability_live_metric_from_market)
    }

    pub fn ludvigson_ng_macro_pca_bond_gurkaynak_sack_wright_tips_breakeven_eom_helwege_huang_structural_spread_bakshi_cao_chen_svj_rate_smile_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let vol = m.eq_vol.max(0.15);

        let ln_bond = ql_curves::evaluate_ludvigson_ng_macro_pca_bond_risk_premium(
            &ql_curves::LudvigsonNgMacroPcaBondPremiumSpec {
                real_activity_factor_f1: -0.85 - credit_bump * 10.0,
                inflation_factor_f_pi: 0.65 + inflation * 5.0,
                stock_market_factor_f8: 0.40 - credit_bump * 5.0,
                cochrane_piazzesi_tent_factor_cp: 1.15 + credit_bump * 8.0,
                macro_factor_loading_beta_ln: 0.78,
                bond_maturity_years_n: 5.0,
            },
        );
        let gsw_tips =
            ql_fixed_income::evaluate_gurkaynak_sack_wright_tips_breakeven_inflation_decomposition(
                &ql_fixed_income::GurkaynakSackWrightTipsBreakevenSpec {
                    nominal_svensson_yield: r + 0.012,
                    tips_real_svensson_yield: r - inflation + 0.008,
                    tips_bid_ask_illiquidity_wedge_bps: 28.0 + credit_bump * 500.0,
                    nominal_on_the_run_repo_specialness_bps: 18.0 + credit_bump * 300.0,
                    inflation_volatility_sigma_pi: 0.014,
                    horizon_years_n: 10.0,
                },
            );
        let ehh_cred = ql_credit::evaluate_eom_helwege_huang_structural_spread_dispersion(
            &ql_credit::EomHelwegeHuangStructuralSpreadSpec {
                market_quasi_leverage_l: 0.32 + credit_bump * 3.0,
                stationary_target_leverage_lbar: 0.48 + credit_bump * 2.0,
                leverage_mean_reversion_kappa: 0.25,
                asset_volatility_sigma_v: vol + 0.02,
                rate_asset_correlation_rho: -0.25,
                write_down_loss_given_default_w: 0.56,
            },
        );
        let bcc_vol = ql_vol::evaluate_bakshi_cao_chen_svj_stochastic_rate_smile(
            &ql_vol::BakshiCaoChenSvjStochasticRateSpec {
                spot_variance_v0: vol * vol * 0.65,
                vol_of_vol_sigma_v: 0.38 + credit_bump * 2.0,
                spot_vol_correlation_rho: -0.64,
                jump_intensity_lambda_j: 0.65 + credit_bump * 5.0,
                jump_mean_mu_j: -0.09,
                short_rate_volatility_sigma_r: 0.018 + credit_bump,
                log_moneyness_k: -0.12,
            },
        );
        let css_xva = ql_xva::evaluate_crepey_sabbagh_song_capital_funding_kva_fva_overlap(
            &ql_xva::CrepeySabbaghSongCapitalFundingXvaSpec {
                uncollateralized_funding_need_m: 120.0 + credit_bump * 500.0,
                economic_capital_at_risk_ec: 45.0 + credit_bump * 200.0,
                capital_fungibility_fraction_phi: 0.75,
                unsecured_funding_spread_lambda_f: 0.0145 + credit_bump,
                shareholder_hurdle_rate_h: 0.105,
                maturity_years_t: 5.0,
            },
        );
        let gr_comm = ql_commodities::evaluate_gorton_rouwenhorst_commodity_rebalancing_diversification_return(
            &ql_commodities::GortonRouwenhorstCommodityDiversificationSpec {
                constituent_count_k: 28.0,
                average_commodity_volatility_sigma: 0.29 + credit_bump,
                average_pairwise_correlation_rho: 0.16,
                average_constituent_roll_yield: 0.018 + inflation * 0.5,
                inflation_hedge_beta: 2.35,
                unexpected_inflation_shock_pi: 0.012 + credit_bump * 0.5,
            },
        );
        let bekr_fx = ql_fx::evaluate_burnside_eichenbaum_rebelo_hedged_carry_peso_sdf(
            &ql_fx::BurnsideEichenbaumRebeloPesoCarrySpec {
                interest_rate_differential_carry: 0.048 + credit_bump,
                peso_disaster_probability_p: 0.035 + credit_bump,
                disaster_currency_depreciation_d: 0.28,
                otm_put_option_premium_cost: 0.0085 + credit_bump * 0.2,
                otm_put_moneyness_floor_loss: 0.08,
                normal_fx_volatility_sigma: 0.085,
            },
        );
        let bci_bar =
            ql_exotics::evaluate_baldi_caramellino_iabichino_sharp_large_deviations_barrier(
                &ql_exotics::BaldiCaramellinoIabichinoLargeDeviationsBarrierSpec {
                    initial_distance_to_barrier_d0: 0.14,
                    terminal_distance_to_barrier_d1: 0.11,
                    local_diffusion_volatility_sigma: vol,
                    step_horizon_dt: 0.25,
                    barrier_curvature_slope_kappa: 0.35 + credit_bump * 2.0,
                    unconditional_call_payoff_value: 11.40,
                },
            );
        let jor_bs = ql_portfolio::evaluate_jorion_bayes_stein_grand_mean_shrinkage_portfolio(
            &ql_portfolio::JorionBayesSteinPortfolioSpec {
                asset_count_n: 18.0,
                sample_length_t: 120.0,
                focal_asset_sample_mean_yi: 0.115 - credit_bump,
                min_variance_grand_mean_y0: 0.062,
                mahalanobis_mean_dispersion_q: 0.24 + credit_bump * 2.0,
            },
        );
        let adk_risk =
            ql_portfolio::evaluate_artzner_delbaen_kusuoka_coherent_spectral_scenario_envelope(
                &ql_portfolio::ArtznerDelbaenKusuokaCoherentRiskSpec {
                    moderate_tail_es_alpha1: 18.5 + credit_bump * 50.0,
                    extreme_stress_tail_es_alpha2: 31.0 + credit_bump * 100.0,
                    stress_kusuoka_weight_w: 0.42,
                    scenario_envelope_ambiguity_radius: 0.14 + credit_bump,
                    diversification_correlation_rho: 0.36,
                },
            );
        let cpr_har = ql_dml::evaluate_corsi_pirino_reno_threshold_bipower_har_jump_forecast(
            &ql_dml::CorsiPirinoRenoThresholdBipowerHarSpec {
                daily_threshold_bipower_tc_d: 0.000165 + credit_bump * 0.001,
                weekly_threshold_bipower_tc_w: 0.000148,
                monthly_threshold_bipower_tc_m: 0.000135,
                threshold_jump_variation_tj: 0.000058 + credit_bump * 0.001,
                daily_continuous_persistence_beta_d: 0.38,
                threshold_jump_forecast_slope_beta_j: 0.19,
            },
        );
        let gkz_sdf = ql_models::evaluate_gomes_kogan_zhang_production_equilibrium_size_bm_sdf(
            &ql_models::GomesKoganZhangProductionCrossSectionSpec {
                book_to_market_ratio_bm: 1.38 + credit_bump * 5.0,
                log_market_equity_size: 5.40,
                assets_in_place_beta_slope_psi_bm: 0.34,
                growth_option_size_slope_psi_size: 0.12,
                aggregate_productivity_risk_price_lambda_m: 0.064 + credit_bump,
                cyclical_beta_premium_covariance_cov: 0.0085,
            },
        );

        ln_bond.expected_excess_bond_return_bps * 0.02
            + gsw_tips.liquidity_adjusted_expected_inflation_bps * 0.02
            + ehh_cred.cdg_stationary_leverage_spread_bps * 0.02
            + bcc_vol.total_bcc_svsij_implied_volatility * 10.0
            + css_xva.total_crepey_sabbagh_song_fva_kva * 0.1
            + gr_comm.total_expected_geometric_index_return_bps * 0.01
            + bekr_fx.peso_adjusted_carry_sharpe_ratio * 5.0
            + bci_bar.large_deviations_knockout_option_value * 0.2
            + jor_bs.bayes_stein_shrunk_expected_return_bps * 0.01
            + adk_risk.total_coherent_kusuoka_risk_capital * 0.1
            + cpr_har.annualized_har_tc_tj_volatility * 10.0
            + gkz_sdf.unconditional_expected_stock_excess_return_bps * 0.01
    }

    pub fn ludvigson_ng_macro_pca_bond_gurkaynak_sack_wright_tips_breakeven_eom_helwege_huang_structural_spread_bakshi_cao_chen_svj_rate_smile_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::ludvigson_ng_macro_pca_bond_gurkaynak_sack_wright_tips_breakeven_eom_helwege_huang_structural_spread_bakshi_cao_chen_svj_rate_smile_live_metric_from_market)
    }

    pub fn abrahams_adrian_crump_moench_yu_real_nominal_yield_stein_backdoor_equity_convertible_mortensen_correlated_affine_cdo_feunou_jahan_parvar_okou_downside_vrp_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
        let aacmy =
            ql_curves::evaluate_abrahams_adrian_crump_moench_yu_real_nominal_yield_decomposition(
                &ql_curves::AbrahamsAdrianCrumpMoenchYuRealNominalConfig {
                    ten_year_nominal_yield: 0.041 + rate * 0.1,
                    ten_year_observed_tips_yield: 0.018,
                    tips_illiquidity_factor: 0.0042 + credit_bump * 0.2,
                    long_run_inflation_anchor: 0.021,
                    cyclical_inflation_gap: 0.0035,
                    inflation_risk_premium_loading: 0.0032,
                },
            );
        let stein = ql_fixed_income::evaluate_stein_backdoor_equity_convertible_call_policy(
            &ql_fixed_income::SteinBackdoorEquityConvertibleConfig {
                face_value: 100.0,
                conversion_ratio: 1.04,
                initial_stock_price: m.eq_spot.max(50.0),
                seo_adverse_selection_discount: 12.0 + credit_bump * 50.0,
                financial_distress_cost: 17.5,
                downgrade_state_probability: 0.24 + credit_bump * 2.0,
            },
        );
        let mort = ql_credit::evaluate_mortensen_correlated_affine_intensity_cdo(
            &ql_credit::MortensenCorrelatedAffineIntensityCdoConfig {
                systemic_intensity_level: 0.011 + credit_bump * 0.5,
                idiosyncratic_intensity_level: 0.0095,
                systemic_factor_loading: 0.82,
                systemic_jump_arrival_rate: 0.24,
                systemic_jump_mean_size: 0.019,
                loss_given_default: 0.58,
            },
        );
        let fjpo = ql_vol::evaluate_feunou_jahan_parvar_okou_downside_variance_risk_premium(
            &ql_vol::FeunouJahanParvarOkouDownsideVrpConfig {
                risk_neutral_downside_variance: 0.025 + vol * 0.02,
                risk_neutral_upside_variance: 0.011,
                physical_expected_downside_semivariance: 0.013,
                physical_expected_upside_semivariance: 0.0115,
                downside_vrp_return_loading: 2.75,
            },
        );
        let agl = ql_xva::evaluate_arora_gandhi_longstaff_dealer_counterparty_cds_xva(
            &ql_xva::AroraGandhiLongstaffDealerCdsXvaConfig {
                reference_risk_free_cds_spread_bps: 160.0 + credit_bump * 1000.0,
                dealer_credit_spread_bps: 175.0 + credit_bump * 1500.0,
                csa_collateralization_fraction: 0.85,
                dealer_reference_wwr_correlation: 0.28,
                margin_period_of_risk_years: 0.04,
            },
        );
        let rdy = ql_commodities::evaluate_ready_oil_demand_supply_futures_decomposition(
            &ql_commodities::ReadyOilDemandSupplyFuturesConfig {
                total_oil_futures_innovation: 0.042 + credit_bump * 0.5,
                oil_producer_equity_return: 0.036,
                vix_discount_rate_innovation: -0.014,
                demand_producer_loading: 0.80,
                vix_uncertainty_loading: -0.44,
            },
        );
        let hm = ql_fx::evaluate_hassan_mano_multi_currency_forward_carry_decomposition(
            &ql_fx::HassanManoMultiCurrencyForwardCarryConfig {
                static_forward_premium_variance: 0.0017 + rate * 0.002,
                dynamic_dollar_forward_variance: 0.00048,
                dynamic_cross_currency_variance: 0.00038,
                static_carry_return_elasticity: 0.70,
                dynamic_forward_anomaly_elasticity: 1.45,
                dynamic_dollar_return_elasticity: 1.80,
            },
        );
        let wfv = ql_exotics::evaluate_windcliff_forsyth_vetzal_jump_diffusion_cliquet(
            &ql_exotics::WindcliffForsythVetzalJumpCliquetConfig {
                notional_principal: 100.0,
                local_cap_rate: 0.078,
                local_floor_rate: -0.038,
                global_floor_rate: 0.058,
                diffusive_volatility: vol,
                jump_arrival_intensity: 0.42 + credit_bump * 2.0,
                downward_jump_mean: 0.088,
            },
        );
        let dmnu =
            ql_portfolio::evaluate_demiguel_martin_utrera_nogales_uppal_characteristic_netting(
                &ql_portfolio::DeMiguelMartinUtreraNogalesUppalNettingConfig {
                    active_characteristic_count: 11.0,
                    trade_turnover_correlation: -0.04,
                    standalone_characteristic_turnover: 0.62 + credit_bump * 2.0,
                    proportional_transaction_cost: 0.0042,
                    gross_characteristic_premium: 0.082,
                    relative_risk_aversion: 3.4,
                },
            );
        let fhr = ql_portfolio::evaluate_foucault_hombert_rosu_news_speed_execution(
            &ql_portfolio::FoucaultHombertRosuNewsSpeedConfig {
                news_innovation_variance: 0.015 + credit_bump * 0.2,
                fundamental_residual_variance: 0.027,
                noise_trading_variance: 0.044,
                fundamental_decay_rate: 0.28,
                latency_advantage_factor: 0.82,
            },
        );
        let abm = ql_dml::evaluate_andersen_bollerslev_meddahi_rv_forecast_error_correction(
            &ql_dml::AndersenBollerslevMeddahiRvForecastConfig {
                raw_mincer_zarnowitz_r_squared: 0.36 + credit_bump * 0.5,
                realized_variance_sample_variance: 0.00040,
                mean_integrated_quarticity: 0.0045,
                sampling_interval_delta: 0.0120,
                mincer_zarnowitz_slope: 0.93,
            },
        );
        let acl = ql_models::evaluate_ai_croce_li_intangible_capital_growth_option_sdf(
            &ql_models::AiCroceLiIntangibleCapitalSdfConfig {
                tangible_assets_in_place_share: 0.60,
                long_run_productivity_volatility: 0.034 + credit_bump * 0.2,
                long_run_risk_market_price: 0.40,
                tangible_adjustment_convexity: 3.5,
                intangible_growth_option_hedge_elasticity: 0.52,
                short_run_productivity_risk_price: 0.082,
            },
        );
        (aacmy.liquidity_corrected_ten_year_breakeven + aacmy.ten_year_expected_inflation)
            + stein.callable_convertible_fair_value * 0.01
            + mort.mezzanine_tranche_spread_bps * 0.01
            + fjpo.downside_variance_risk_premium * 10.0
            + agl.transacted_cds_spread_bps * 0.01
            + rdy.predicted_stock_market_response * 10.0
            + hm.decomposed_portfolio_returns[3]
            + wfv.jump_diffusion_cliquet_price * 0.1
            + dmnu.netted_certainty_equivalent_utility * 10.0
            + fhr.fast_equilibrium_kyle_lambda
            + abm.corrected_latent_iv_r_squared
            + (acl.value_firm_expected_excess_return + acl.value_minus_growth_risk_premium)
    }

    pub fn abrahams_adrian_crump_moench_yu_real_nominal_yield_stein_backdoor_equity_convertible_mortensen_correlated_affine_cdo_feunou_jahan_parvar_okou_downside_vrp_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::abrahams_adrian_crump_moench_yu_real_nominal_yield_stein_backdoor_equity_convertible_mortensen_correlated_affine_cdo_feunou_jahan_parvar_okou_downside_vrp_live_metric_from_market)
    }

    pub fn bansal_shaliastovich_bond_uncertainty_kang_pflueger_corporate_inflation_oehmke_zawadowski_cds_anatomy_garleanu_pedersen_poteshman_demand_option_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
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
        self.eval_live_metric(Self::bansal_shaliastovich_bond_uncertainty_kang_pflueger_corporate_inflation_oehmke_zawadowski_cds_anatomy_garleanu_pedersen_poteshman_demand_option_live_metric_from_market)
    }

    pub fn boenkost_schmidt_xccy_basis_ammann_kind_wilde_convertible_andersen_sidenius_basu_recursive_cdo_bekaert_hoerova_vix_variance_premium_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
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
        self.eval_live_metric(Self::boenkost_schmidt_xccy_basis_ammann_kind_wilde_convertible_andersen_sidenius_basu_recursive_cdo_bekaert_hoerova_vix_variance_premium_live_metric_from_market)
    }

    pub fn fontaine_garcia_bond_liquidity_kitsul_wright_inflation_density_hull_predescu_white_cds_rating_basis_cont_da_fonseca_implied_surface_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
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
        self.eval_live_metric(Self::fontaine_garcia_bond_liquidity_kitsul_wright_inflation_density_hull_predescu_white_cds_rating_basis_cont_da_fonseca_implied_surface_live_metric_from_market)
    }

    pub fn chernov_mueller_hidden_survey_inflation_yield_boudoukh_whitelaw_richardson_stanton_mbs_pricing_blanco_brennan_marsh_cds_price_discovery_deuschel_friz_jacquier_violante_tail_smile_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
        let cm = ql_curves::evaluate_chernov_mueller_hidden_survey_inflation_yield(
            &ql_curves::ChernovMuellerSurveyInflationYieldSpec {
                real_short_rate_factor: (rate - 0.015).max(0.005),
                yield_spanned_inflation_factor: 0.024 + credit_bump * 0.6,
                hidden_survey_inflation_factor: 0.008 + credit_bump * 0.4,
                survey_factor_risk_price_lambda: 0.42 + credit_bump * 2.0,
                survey_inflation_persistence_rho: 0.88,
            },
        );
        let bwrs = ql_fixed_income::evaluate_boudoukh_whitelaw_richardson_stanton_mbs_pricing(
            &ql_fixed_income::BoudoukhWhitelawRichardsonStantonMbsSpec {
                coupon_minus_long_rate_spread: 0.012 - credit_bump,
                yield_curve_slope_factor: 0.014,
                historical_burnout_state: 0.35,
                interest_rate_level_vol: 0.011 + credit_bump * 0.3,
                option_free_mortgage_pv: 104.8 - credit_bump * 60.0,
            },
        );
        let bbm = ql_credit::evaluate_blanco_brennan_marsh_cds_price_discovery(
            &ql_credit::BlancoBrennanMarshCdsDiscoverySpec {
                cds_par_spread_bps: 135.0 + credit_bump * 1200.0,
                corporate_bond_swap_spread_bps: 118.0 + credit_bump * 900.0,
                bond_error_correction_lambda: 0.24,
                cds_error_correction_lambda: 0.05,
                bond_short_sale_repo_cost_bps: 12.0 + credit_bump * 150.0,
            },
        );
        let dfjv = ql_vol::evaluate_deuschel_friz_jacquier_violante_tail_smile(
            &ql_vol::DeuschelFrizJacquierViolanteTailSmileSpec {
                extreme_log_moneyness_k: 0.35,
                leading_rate_function_ik: (0.42 - credit_bump * 4.0).max(0.15),
                van_vleck_prefactor_ak: 1.18,
                laplace_curvature_correction_c2: 0.08,
                option_maturity_years: 0.50,
            },
        );
        let ac = ql_xva::evaluate_armenti_crepey_ccp_default_fund_mva_kva(
            &ql_xva::ArmentiCrepeyCcpDefaultFundSpec {
                member_initial_margin: 42.0 + credit_bump * 300.0,
                tail_expected_shortfall_beyond_im: 18.5 + credit_bump * 200.0,
                initial_margin_funding_spread_bps: 68.0 + credit_bump * 500.0,
                default_fund_capital_hurdle_rate: 0.105,
                mutualized_default_fund_share: 0.14,
            },
        );
        let acnt = ql_commodities::evaluate_aid_campi_nguyen_touzi_structural_electricity(
            &ql_commodities::AidCampiNguyenTouziElectricitySpec {
                residual_electricity_demand_gw: 62.0 + credit_bump * 150.0,
                available_generation_capacity_gw: 74.0,
                marginal_fuel_generation_cost: 48.0 + credit_bump * 200.0,
                peaker_fuel_cost_surcharge: 55.0,
                capacity_scarcity_curvature: 1.35,
            },
        );
        let bvw = ql_fx::evaluate_bacchetta_van_wincoop_infrequent_fx_portfolio(
            &ql_fx::BacchettaVanWincoopInfrequentFxSpec {
                interest_rate_differential_bps: 180.0 + credit_bump * 800.0,
                active_rebalancing_investor_share: 0.22,
                rate_differential_persistence_rho: 0.84,
                fx_risk_aversion_variance_product: 0.36 + credit_bump * 2.0,
                passive_portfolio_drift_factor: 0.48,
            },
        );
        let cs = ql_exotics::evaluate_cariboni_schoutens_levy_napoleon_cliquet(
            &ql_exotics::CariboniSchoutensLevyNapoleonSpec {
                guaranteed_napoleon_base_coupon: 0.085,
                diffusive_volatility_sigma: vol,
                downward_jump_intensity: 1.40 + credit_bump * 10.0,
                mean_downward_jump_severity: 0.045,
                subperiod_observation_frequency: 12.0,
            },
        );
        let mp = ql_portfolio::evaluate_mackinlay_pastor_missing_factor_portfolio(
            &ql_portfolio::MacKinlayPastorMissingFactorSpec {
                benchmark_factor_excess_return: 0.068,
                asset_mispricing_alpha: 0.022 + credit_bump * 0.4,
                missing_factor_squared_sharpe: 0.14,
                residual_idiosyncratic_variance: 0.036,
                sample_history_years: 15.0,
            },
        );
        let chi = ql_portfolio::evaluate_cuoco_he_issaenko_dynamic_var_limit(
            &ql_portfolio::CuocoHeIssaenkoDynamicVarSpec {
                unconstrained_merton_weight: 0.68,
                dynamic_var_wealth_limit: 0.085,
                risky_asset_volatility: vol,
                var_evaluation_horizon: 0.04,
                wealth_cushion_ratio: 0.28,
            },
        );
        let btl = ql_dml::evaluate_bollerslev_todorov_li_systemic_jump_tail_beta(
            &ql_dml::BollerslevTodorovLiJumpTailSpec {
                market_left_tail_decay_alpha: 4.2,
                co_jump_exceedance_intensity: 3.6 + credit_bump * 40.0,
                idiosyncratic_jump_intensity: 2.1,
                jump_truncation_threshold_kn: 0.015,
                tail_scale_ratio_kappa: 1.24,
            },
        );
        let fl = ql_models::evaluate_favilukis_lin_sticky_wage_operating_leverage_sdf(
            &ql_models::FavilukisLinStickyWageSdfConfig {
                wage_stickiness_fraction: 0.72 + credit_bump * 2.0,
                labor_cost_to_output_share: 0.64,
                capital_labor_complementarity: 1.45,
                aggregate_tfp_volatility: 0.032 + credit_bump * 0.4,
                sdf_market_price_of_risk: 0.48,
            },
        );
        cm.nominal_ten_year_yield_bps * 0.005
            + bwrs.equilibrium_mbs_passthrough_price * 0.02
            + bbm.fundamental_credit_parity_spread_bps * 0.01
            + dfjv.refined_wing_implied_volatility * 5.0
            + ac.total_ccp_clearing_xva * 0.1
            + acnt.structural_electricity_spot_price * 0.02
            + bvw.expected_currency_excess_return_bps * 0.005
            + cs.napoleon_cliquet_price_per_100 * 0.2
            + mp.optimal_active_portfolio_weight * 2.0
            + chi.optimal_dynamically_constrained_weight * 2.0
            + btl.systemic_jump_tail_premium_bps * 0.005
            + fl.sticky_wage_equity_premium_bps * 0.002
    }

    pub fn chernov_mueller_hidden_survey_inflation_yield_boudoukh_whitelaw_richardson_stanton_mbs_pricing_blanco_brennan_marsh_cds_price_discovery_deuschel_friz_jacquier_violante_tail_smile_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::chernov_mueller_hidden_survey_inflation_yield_boudoukh_whitelaw_richardson_stanton_mbs_pricing_blanco_brennan_marsh_cds_price_discovery_deuschel_friz_jacquier_violante_tail_smile_live_metric_from_market)
    }

    pub fn campbell_sunderam_viceira_nominal_bond_hedge_leland_agency_cost_risk_management_debt_buhler_trapp_bond_cds_liquidity_basis_sepp_svjj_realized_variance_option_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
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
        self.eval_live_metric(Self::campbell_sunderam_viceira_nominal_bond_hedge_leland_agency_cost_risk_management_debt_buhler_trapp_bond_cds_liquidity_basis_sepp_svjj_realized_variance_option_live_metric_from_market)
    }

    pub fn buraschi_jiltsov_monetary_habit_inflation_risk_premium_kish_livingston_callable_debt_determinants_value_forte_pena_stock_implied_cds_price_discovery_carr_pelts_convexity_free_implied_volatility_surface_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.045);
        let vol = credit_scaled_vol(m, credit_bump, 0.14);
        let bj = ql_curves::evaluate_buraschi_jiltsov_monetary_habit_inflation_risk_premium(
            &ql_curves::BuraschiJiltsovMonetaryHabitSpec {
                real_short_rate: 0.022 + credit_bump * 0.5,
                expected_inflation_rate: 0.028 + credit_bump * 0.8,
                habit_surplus_consumption_ratio: (0.085 - credit_bump * 1.2).max(0.02),
                monetary_growth_volatility: 0.034 + credit_bump * 0.5,
                maturity_years: 10.0,
            },
        );
        let kl = ql_fixed_income::evaluate_kish_livingston_callable_debt_determinants_value(
            &ql_fixed_income::KishLivingstonCallableBondSpec {
                benchmark_treasury_yield: rate.max(0.01),
                interest_rate_volatility: 0.015 + credit_bump * 0.4,
                call_deferment_years: 5.0,
                maturity_years: 15.0,
                corporate_credit_spread: 0.0135 + credit_bump,
            },
        );
        let fp = ql_credit::evaluate_forte_pena_stock_implied_cds_price_discovery(
            &ql_credit::FortePenaStockCdsDiscoverySpec {
                stock_implied_credit_spread_bps: 148.0 + credit_bump * 1500.0,
                observed_cds_spread_bps: 132.0 + credit_bump * 1000.0,
                cash_bond_credit_spread_bps: 156.0 + credit_bump * 1200.0,
                cds_error_correction_speed: 0.34,
                bond_error_correction_speed: 0.52,
            },
        );
        let cp = ql_vol::evaluate_carr_pelts_convexity_free_implied_volatility_surface(
            &ql_vol::CarrPeltsConvexityFreeVolSpec {
                atm_total_variance_clock: 0.045 + credit_bump * 0.5,
                standardized_moneyness_z: -0.85,
                left_tail_asymmetry_alpha: 0.28 + credit_bump * 1.2,
                wing_convexity_nu: 0.42,
                maturity_years: 1.0,
            },
        );
        let ruiz = ql_xva::evaluate_ruiz_xva_desk_dynamic_wrong_way_multiplier(
            &ql_xva::RuizXvaDeskWrongWaySpec {
                independent_baseline_epe: 14.5 + credit_bump * 40.0,
                exposure_profile_volatility: 8.2,
                counterparty_hazard_rate: 0.024 + credit_bump * 0.8,
                credit_hazard_log_volatility: 0.55,
                market_credit_correlation: 0.48 + credit_bump * 2.0,
                maturity_years: 5.0,
            },
        );
        let pj = ql_commodities::evaluate_pirrong_jermakyan_power_load_weather_forward_skew(
            &ql_commodities::PirrongJermakyanPowerLoadSpec {
                normalized_system_load: 0.84 + credit_bump * 1.2,
                marginal_fuel_gas_price: 4.20 + credit_bump * 10.0,
                load_weather_volatility: 0.095,
                market_price_of_load_risk: 0.38,
                heat_rate_convexity_exponent: 6.5,
            },
        );
        let md = ql_fx::evaluate_muller_dacorogna_harch_multi_horizon_fx_volatility(
            &ql_fx::MullerDacorognaHarchFxSpec {
                intraday_dealer_return_sq: 0.012 + credit_bump * 0.2,
                medium_horizon_return_sq: 0.014,
                coarse_macro_return_sq: 0.018 + credit_bump * 0.4,
                coarse_to_fine_transmission: 0.46,
                baseline_fx_variance: 0.0025,
            },
        );
        let rz = ql_exotics::evaluate_rogers_zane_time_changed_curved_barrier_option(
            &ql_exotics::RogersZaneTimeChangedBarrierSpec {
                spot_price: 100.0,
                strike_price: 98.0,
                initial_lower_barrier: 84.0,
                barrier_curvature_slope: 0.06,
                integrated_variance_clock: vol * vol,
                risk_free_rate: rate.max(0.01),
            },
        );
        let tas = ql_portfolio::evaluate_tasche_euler_expected_shortfall_capital_allocation(
            &ql_portfolio::TascheEulerCapitalAllocationSpec {
                subportfolio_weight: 0.25,
                subportfolio_volatility: 0.22 + credit_bump * 1.5,
                rest_of_portfolio_volatility: 0.15,
                portfolio_tail_correlation: 0.58 + credit_bump * 2.0,
                subportfolio_expected_return: 0.038,
            },
        );
        let ps = ql_portfolio::evaluate_parlour_seppi_intermarket_liquidity_competition(
            &ql_portfolio::ParlourSeppiLiquidityCompetitionSpec {
                specialist_cost_advantage: 0.18,
                electronic_lob_depth: (1.45 - credit_bump * 5.0).max(0.2),
                routing_friction_cost: 0.08 + credit_bump * 0.5,
                large_order_arrival_share: 0.36,
            },
        );
        let bnv = ql_dml::evaluate_barndorff_nielsen_veraart_stochastic_vol_of_vol(
            &ql_dml::BarndorffNielsenVeraartVolOfVolSpec {
                local_spot_variance: 0.038 + credit_bump * 0.2,
                realized_variance_of_variance: 0.0042 + credit_bump * 0.05,
                local_window_block_size: 24.0,
                vol_of_vol_leverage_correlation: 0.52,
            },
        );
        let bky = ql_models::evaluate_bansal_kiku_yaron_cash_flow_volatility_lrr_sdf(
            &ql_models::BansalKikuYaronLrrConfig {
                expected_growth_persistence_rho: 0.975,
                stochastic_volatility_persistence_nu: 0.988,
                risk_aversion_gamma: 7.5 + credit_bump * 20.0,
                intertemporal_substitution_psi: 1.5,
                dividend_leverage_phi: 3.2,
            },
        );
        bj.nominal_habit_bond_yield * 35.0
            + kl.callable_corporate_yield * 30.0
            + fp.vecm_adjusted_cds_spread_bps * 0.04
            + cp.carr_pelts_implied_volatility * 20.0
            + ruiz.total_wrong_way_cva * 1.50
            + pj.equilibrium_power_forward_price * 0.10
            + md.harch_annualized_volatility * 25.0
            + rz.rogers_zane_curved_barrier_value * 0.40
            + tas.subportfolio_euler_rorac * 15.0
            + ps.intermarket_liquidity_index * 4.00
            + bnv.stochastic_vol_of_vol_tail_index * 2.50
            + bky.total_lrr_equity_premium_bps * 0.02
    }

    pub fn buraschi_jiltsov_monetary_habit_inflation_risk_premium_kish_livingston_callable_debt_determinants_value_forte_pena_stock_implied_cds_price_discovery_carr_pelts_convexity_free_implied_volatility_surface_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::buraschi_jiltsov_monetary_habit_inflation_risk_premium_kish_livingston_callable_debt_determinants_value_forte_pena_stock_implied_cds_price_discovery_carr_pelts_convexity_free_implied_volatility_surface_live_metric_from_market)
    }

    pub fn bartolini_bertola_prati_day_to_day_monetary_policy_fed_funds_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing_mortensen_intensity_gamma_structural_cdo_tranche_castagna_mercurio_consistent_vanna_volga_fx_smile_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate_bps =
            m.ois_quotes.first().copied().unwrap_or(0.045) * 10_000.0 + credit_bump * 10_000.0;
        let vol = credit_scaled_vol(m, credit_bump, 0.18);
        let bbp = ql_curves::evaluate_bartolini_bertola_prati_day_to_day_monetary_policy_fed_funds(
            &ql_curves::BartoliniBertolaPratiFedFundsSpec {
                target_fed_funds_rate_bps: rate_bps,
                daily_liquidity_shock_vol_bps: 18.0 + credit_bump * 400.0,
                central_bank_intervention_weight: 0.72,
                days_to_settlement: 2.0,
                interbank_transaction_cost_bps: 3.5 + credit_bump * 80.0,
            },
        );
        let cft = ql_fixed_income::evaluate_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing(
            &ql_fixed_income::CaplinFreemanTracyCollateralMbsSpec {
                unconstrained_refinancing_cpr: 0.28,
                regional_house_price_change: -0.08 - credit_bump * 4.0,
                initial_pool_ltv: 0.84,
                regional_equity_dispersion: 0.14 + credit_bump,
                underwriting_ltv_cap: 0.90,
            },
        );
        let mort = ql_credit::evaluate_mortensen_intensity_gamma_structural_cdo_tranche(
            &ql_credit::MortensenIntensityGammaCdoSpec {
                obligor_mean_hazard_rate: 0.019 + credit_bump,
                systemic_intensity_loading: 0.42 + credit_bump * 2.0,
                gamma_process_shape_nu: 1.85,
                tranche_attachment_point: 0.06,
                tranche_detachment_point: 0.12,
            },
        );
        let cm = ql_vol::evaluate_castagna_mercurio_consistent_vanna_volga_fx_smile(
            &ql_vol::CastagnaMercurioVannaVolgaSpec {
                log_moneyness: 0.065,
                atm_implied_volatility: 0.115 + credit_bump * 2.0,
                risk_reversal_25d: -0.018 - credit_bump,
                butterfly_25d: 0.0085 + credit_bump * 0.5,
                pillar_log_moneyness_width: 0.082,
            },
        );
        let pic = ql_xva::evaluate_picoult_calibrated_loan_equivalent_exposure_cva(
            &ql_xva::PicoultLoanEquivalentCvaSpec {
                expected_positive_exposure: 16.5 + credit_bump * 50.0,
                peak_potential_future_exposure: 42.0 + credit_bump * 100.0,
                loan_equivalent_alpha_multiplier: 1.40,
                counterparty_cds_spread_bps: 145.0 + credit_bump * 2_500.0,
                effective_risky_duration: 4.2,
            },
        );
        let ww = ql_commodities::evaluate_wright_williams_welfare_effects_commodity_storage(
            &ql_commodities::WrightWilliamsStorageEquilibriumSpec {
                available_commodity_supply: 108.0 + credit_bump * 50.0,
                normal_consumption_benchmark: 100.0,
                inverse_demand_elasticity: 0.45,
                harvest_supply_volatility: 0.16 + credit_bump,
                storage_carry_cost_rate: 0.08 + credit_bump,
            },
        );
        let tps = ql_fx::evaluate_taylor_peel_sarno_nonlinear_mean_reversion_real_exchange_rate(
            &ql_fx::TaylorPeelSarnoEstarFxSpec {
                real_exchange_rate_misalignment: 0.16 + credit_bump * 2.0,
                estar_transition_gamma: 14.5,
                arbitrage_band_width: 0.04,
                outer_regime_reversion_speed: 0.45,
                real_exchange_rate_volatility: 0.085 + credit_bump,
            },
        );
        let bmop =
            ql_exotics::evaluate_bacinello_millossovich_olivieri_pitacco_surrender_ratchet_cliquet(
                &ql_exotics::BacinelloMillossovichVariableAnnuitySpec {
                    guaranteed_ratchet_rollup_rate: 0.025,
                    reference_fund_volatility: vol,
                    contractual_management_fee_rate: 0.014,
                    early_surrender_penalty: 0.035,
                    mortality_hazard_intensity: 0.012,
                },
            );
        let bcdg = ql_portfolio::evaluate_benzoni_collin_dufresne_goldstein_cointegrated_labor_income_portfolio(
            &ql_portfolio::BenzoniCollinDufresneGoldsteinLaborConfig {
                remaining_career_horizon_years: 28.0,
                labor_dividend_cointegration_kappa: 0.16 + credit_bump * 2.0,
                equity_risk_premium: 0.060 + credit_bump,
                equity_volatility: vol,
                relative_risk_aversion_gamma: 5.0,
            },
        );
        let cs = ql_portfolio::evaluate_chordia_subrahmanyam_order_imbalance_autocorrelation_return(
            &ql_portfolio::ChordiaSubrahmanyamOrderImbalanceConfig {
                current_order_imbalance: 1.40 + credit_bump * 10.0,
                lagged_order_imbalance: 1.15,
                order_imbalance_autocorrelation: 0.36,
                market_maker_inventory_cost_bps: 28.0 + credit_bump * 100.0,
            },
        );
        let ver = ql_dml::evaluate_veraart_realized_multipower_variation_stochastic_volatility(
            &ql_dml::VeraartJumpPartInferenceConfig {
                total_realized_variance: 0.046 + credit_bump * 0.5,
                multipower_continuous_variation: 0.032,
                diffusive_integrated_quarticity: 0.0014,
                jump_modulated_quarticity: 0.0019 + credit_bump * 0.05,
                intraday_observation_count: 78.0,
            },
        );
        let brz = ql_models::evaluate_backus_routledge_zin_exotic_preferences_ambiguity_sdf(
            &ql_models::BackusRoutledgeZinExoticPreferencesConfig {
                risk_aversion_alpha: 4.0,
                ambiguity_aversion_theta: 16.0 + credit_bump * 40.0,
                known_consumption_shock_vol: 0.020,
                ambiguous_state_volatility: 0.015 + credit_bump * 0.5,
                inverse_eis_rho: 0.75,
            },
        );
        bbp.expected_settlement_rate_bps * 0.04
            + cft.collateral_constrained_cpr * 25.0
            + mort.mortensen_tranche_spread_bps * 0.03
            + cm.consistent_vanna_volga_vol * 30.0
            + pic.total_cva_and_capital_charge * 3.00
            + ww.expected_next_period_futures_price * 0.15
            + tps.expected_real_fx_correction_bps * 0.02
            + bmop.total_variable_annuity_value_pct * 0.18
            + bcdg.optimal_financial_equity_weight * 15.0
            + cs.net_conditional_return_bps * 0.30
            + ver.studentized_jump_part_statistic * 2.50
            + brz.total_exotic_preference_equity_premium_bps * 0.02
    }

    pub fn bartolini_bertola_prati_day_to_day_monetary_policy_fed_funds_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing_mortensen_intensity_gamma_structural_cdo_tranche_castagna_mercurio_consistent_vanna_volga_fx_smile_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::bartolini_bertola_prati_day_to_day_monetary_policy_fed_funds_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing_mortensen_intensity_gamma_structural_cdo_tranche_castagna_mercurio_consistent_vanna_volga_fx_smile_live_metric_from_market)
    }

    pub fn mf_rates_wildcard_ctd_pivot_tarf_bergomi_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let r = m.ois_quotes[0] + credit_bump;
        let spot = m.eq_spot;
        let vol = m.eq_vol.max(1e-4);
        let inf = first_inflation_or(m, 0.023);
        let times = vec![0.25, 0.5, 0.75, 1.0];
        let mf = evaluate_hunt_kennedy_markov_functional_range_accrual(
            &HuntKennedyMarkovFunctionalSpec {
                fixing_times: times.clone(),
                initial_forwards: vec![r; 4],
                market_caplet_vols: vec![vol; 4],
                smile_curvature_eta: 0.1 * inf,
                mean_reversion: 0.03,
                range_lower: -0.01,
                range_upper: 0.03,
                accrual_coupon_rate: 0.02 + inf,
                call_strike_spread: 0.005,
            },
        );
        let wc = evaluate_tuckman_burghardt_treasury_wildcard_and_ctd_switch(
            &TuckmanBurghardtTreasuryWildcardBasisSpec {
                futures_settlement_price: 100.0,
                delivery_horizon_years: 0.25,
                general_collateral_repo_rate: r,
                repo_specialness_spread: 0.002,
                bond1_clean_price: 99.0,
                bond1_conversion_factor: 0.85,
                bond1_modified_duration: 6.0,
                bond1_yield_beta: 1.0,
                bond2_clean_price: 101.0,
                bond2_conversion_factor: 0.9,
                bond2_modified_duration: 7.0,
                bond2_yield_beta: 1.1,
                afternoon_wildcard_vol_annual: vol,
                eom_delivery_window_days: 5,
            },
        );
        let tarf = evaluate_wystup_pivot_tarf_and_corridor_strip(&WystupPivotTarfCorridorSpec {
            spot,
            strike_low: 0.95 * spot,
            strike_pivot: spot,
            strike_high: 1.05 * spot,
            downside_gearing: 1.2,
            upside_gearing: 1.0,
            target_redemption_cap: 0.05,
            domestic_rate: r,
            foreign_rate: 0.01,
            volatility: vol,
            fixing_times: times.clone(),
        });
        let berg = evaluate_bergomi_forward_start_smile_and_napoleon_convexity(
            &BergomiForwardStartNapoleonVolSpec {
                initial_forward_variance: vol * vol,
                vol_of_vol_omega: 0.3,
                kappa_short_k1: 3.0,
                kappa_long_k2: 0.5,
                long_factor_weight_theta: 0.5,
                factor_corr_rho12: 0.3,
                spot_vol_corr_rho_s1: -0.5,
                spot_vol_corr_rho_s2: -0.3,
                forward_start_t1: 0.5,
                forward_end_t2: 1.0,
                forward_moneyness_k: 1.0,
                napoleon_base_coupon: 0.01,
                napoleon_global_floor: 0.0,
                napoleon_subperiods_m: 4,
            },
        );
        let sch = evaluate_schonbucher_defaultable_range_accrual_and_spread_cap(
            &SchonbucherDefaultableRangeAccrualCapSpec {
                notional: 100.0,
                payment_times: times.clone(),
                risk_free_rate: r,
                initial_hazard_rates: vec![0.02 + credit_bump; 4],
                base_recovery_rate: 0.4,
                spread_volatilities: vec![vol; 4],
                spread_cap_strike: 0.03,
                accrual_spread_lower: 0.0,
                accrual_spread_upper: 0.05,
                range_accrual_coupon_rate: 0.02,
                recovery_spread_correlation: -0.2,
            },
        );
        let cva = evaluate_green_frtb_cva_hedge_relief_and_kva(&GreenFrtbCvaHedgeCapitalSpec {
            counterparty_sacr_eads: vec![100.0 * (1.0 + credit_bump), 80.0 * (1.0 + vol)],
            counterparty_effective_maturities: vec![3.0 + inf, 5.0 + vol],
            counterparty_risk_weights: vec![0.02 + credit_bump, 0.03 + inf.abs()],
            single_name_hedge_notionals: vec![20.0 * (1.0 + spot.abs() * 1e-3)],
            single_name_hedge_maturities: vec![3.0],
            hedge_reference_correlations_rhc: vec![0.8],
            index_hedge_notional: 10.0 * (1.0 + r.abs()),
            index_hedge_maturity: 5.0,
            index_risk_weight: 0.02,
            sa_cva_spread_deltas: vec![1.0, 2.0],
            sa_cva_vega_sensitivities: vec![0.5],
            hurdle_rate_gamma_k: 0.1,
            hedge_margin_funding_spread: 0.01 + vol,
            discount_rate: r.max(1e-4),
        });
        let lb = evaluate_heynen_kat_partial_fractional_lookback_and_extreme_spread(
            &HeynenKatPartialFractionalLookbackSpec {
                spot,
                running_min: 0.9 * spot,
                running_max: 1.1 * spot,
                fractional_multiplier_lambda: 1.2,
                monitoring_end_t1: 0.5,
                maturity_t2: 1.0,
                fixed_strike: spot,
                rate: r,
                dividend_yield: 0.0,
                volatility: vol,
            },
        );
        let vta = evaluate_eydeland_wolyniec_ramp_outage_virtual_tolling(
            &EydelandWolyniecRampOutageVtaSpec {
                power_forwards: vec![60.0, 62.0],
                gas_forwards: vec![30.0, 31.0],
                spinning_reserve_prices: vec![3.0, 3.0],
                dispatch_times: times[..2].to_vec(),
                capacity_mw: 100.0,
                block_hours: 1.0,
                full_load_heat_rate: 2.0,
                part_load_heat_rate: 2.2,
                min_stable_load_fraction: 0.5,
                vom_cost_per_mwh: 1.0,
                startup_cost: 2.0,
                fast_ramp_penalty_cost: 1.0,
                outage_failure_rate_lambda: 0.05,
                outage_repair_rate_mu: 0.95,
                spread_volatility: vol,
                risk_free_rate: r,
            },
        );
        let fl =
            evaluate_grinold_kahn_clarke_fundamental_law(&GrinoldKahnClarkeFundamentalLawSpec {
                standardized_scores_z: vec![1.0 + inf, -0.5 + credit_bump, 0.7 + spot * 1e-3],
                residual_volatilities: vec![
                    vol,
                    (vol + r.abs()).max(1e-4),
                    (vol + inf.abs()).max(1e-4),
                ],
                benchmark_weights: vec![0.3, 0.4, 0.3],
                information_coefficient_ic: 0.1,
                rebalances_per_year: 12,
                signal_autocorrelation_rho: 0.0,
                target_tracking_error: 0.05,
                max_active_weight_bound: 0.1,
            });
        let acd = evaluate_engle_russell_acd_trade_duration_and_hazard(
            &EngleRussellAcdTradeDurationSpec {
                inter_trade_durations: vec![1.0 + vol, 1.2 + r.abs(), 0.9 + spot.abs() * 1e-3],
                omega: 0.2 + r.abs(),
                alpha: 0.2 + inf.abs(),
                beta: 0.5 + credit_bump.abs(),
                weibull_shape_gamma: 1.0 + vol,
                initial_expected_duration: 1.0,
                elapsed_time_since_last_trade: 0.5 + inf.abs(),
                base_price_impact_bps: 2.0 + spot.abs() * 1e-3,
                duration_impact_elasticity: 0.5,
            },
        );
        let hlz = evaluate_harvey_liu_zhu_multiple_testing_and_mintrl(
            &HarveyLiuZhuMultipleTestingSharpeSpec {
                focal_sharpe_ratio: 0.8 + inf + credit_bump,
                benchmark_sharpe_sr0: 0.0,
                sample_length_t: 252,
                return_skewness: -0.5,
                return_kurtosis_pearson: 4.0,
                num_independent_trials_m: 20,
                cross_sectional_sharpe_std: 0.3,
                confidence_z_alpha: 1.96 + vol,
                candidate_t_stats: vec![1.5 + spot * 1e-3, 2.0 + vol],
            },
        );
        let ml = evaluate_giles_capriotti_multilevel_mc_aad(&GilesCapriottiMultilevelMcAadSpec {
            spot,
            strike: spot,
            rate: r,
            volatility: vol,
            local_vol_skew: -0.2,
            maturity: 1.0,
            base_steps_m0: 8,
            target_rmse_epsilon: 0.01,
        });
        mf.non_callable_range_accrual_npv.val()
            + wc.theoretical_net_basis_ctd.val() * 1e-2
            + tarf.pivot_tarf_client_npv.val()
            + berg.bergomi_stoch_vol_napoleon_coupon.val()
            + sch.defaultable_range_accrual_note_npv.val() * 1e-2
            + cva.ba_cva_total_capital_charge.val() * 1e-2
            + lb.heynen_kat_partial_window_call.val()
            + vta.reliability_derated_vta_npv.val() * 1e-2
            + fl.constrained_information_ratio.val()
            + acd.duration_adjusted_price_impact_bps.val() * 1e-2
            + hlz.deflated_sharpe_ratio_dsr.val()
            + ml.mlmc_telescoping_price.val()
            + inf
    }

    pub fn mf_rates_wildcard_ctd_pivot_tarf_bergomi_live_metric(&self) -> f64 {
        self.eval_live_metric(
            Self::mf_rates_wildcard_ctd_pivot_tarf_bergomi_live_metric_from_market,
        )
    }
}
