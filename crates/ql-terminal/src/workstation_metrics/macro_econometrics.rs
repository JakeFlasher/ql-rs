//! Monetary-policy, survey-expectations, and affine/econometric term-structure telemetry.

use super::helpers::*;
use crate::prelude::*;
use crate::{DeskWorkstation, MarketSnapshot};

impl DeskWorkstation {
    pub fn kalman_rts_vecm_hj_sdf_ifrs9_cpt_hasbrouck_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let r = m.ois_quotes[0];
        let spot = m.eq_spot;
        let vol = m.eq_vol.max(1e-4);
        let inf = first_inflation_or(m, 0.023);
        let kal = ql_curves::evaluate_tsay_kalman_rts_state_space_curve(
            &ql_curves::TsayKalmanRtsStateSpaceCurveSpec {
                transition_f: [[0.9, 0.1], [0.0, 0.95]],
                state_drift_c: [0.0, 0.0],
                process_noise_q: [[0.01, 0.0], [0.0, 0.01]],
                measurement_h: [[1.0, 0.0], [0.0, 1.0]],
                measurement_noise_r: [0.02, 0.02],
                initial_state_mean: [r, spot],
                initial_state_cov: [[1.0, 0.0], [0.0, 1.0]],
                observations: vec![[spot, r], [spot * 1.001, r + 0.001]],
            },
        );
        let vecm = ql_portfolio::solve_johansen_tsay_vecm_cointegration_basket(
            &ql_portfolio::JohansenTsayVecmCointegrationSpec {
                price_series: (0..8)
                    .map(|i| {
                        [
                            100.0 + i as f64,
                            100.0 + i as f64 + 0.5 * (1.0 - (0.9_f64).powi(i)),
                        ]
                    })
                    .collect(),
            },
        );
        let hj = ql_portfolio::evaluate_cochrane_hansen_jagannathan_sdf_and_campbell_shiller(
            &ql_portfolio::CochraneHansenJagannathanSdfSpec {
                mean_excess_returns: [0.03, 0.04],
                excess_return_cov: [[0.04, 0.01], [0.01, 0.09]],
                risk_free_rate: r,
                candidate_sdf_pricing_errors: [0.001, 0.002],
                steady_state_log_dp_ratio: inf.ln(),
                var1_companion_matrix: [[0.9, 0.1], [0.0, 0.8]],
                state_innovation_cov: [[0.02, 0.005], [0.005, 0.03]],
            },
        );
        let ifrs = ql_credit::compute_ifrs9_cecl_multistage_expected_credit_loss(
            &ql_credit::Ifrs9CeclMultiStageEclSpec {
                annual_ttc_pds: [
                    0.02 + credit_bump * 0.2,
                    0.04 + credit_bump * 0.2,
                    0.08 + credit_bump * 0.2,
                ],
                annual_eads: [100.0, 98.0, 95.0],
                base_lgd: 0.45,
                lgd_macro_sensitivity: 0.05,
                vasicek_asset_correlation: 0.2,
                effective_interest_rate: r,
                scenario_weights: [0.3, 0.5, 0.2],
                scenario_macro_shocks_z: [-1.0, 0.0, 1.0],
                origination_lifetime_pd: 0.04,
                sicr_pd_multiplier_threshold: 1.5,
            },
        );
        let cpt = ql_portfolio::evaluate_wakker_tversky_kahneman_cumulative_prospect_utility(
            &ql_portfolio::WakkerTverskyKahnemanCptSpec {
                scenario_returns: [-0.10, -0.02, 0.03, 0.12],
                scenario_probabilities: [0.1, 0.2, 0.4, 0.3],
                reference_return: 0.0,
                alpha_gain: 0.88,
                beta_loss: 0.88,
                loss_aversion_lambda: 2.25,
                prelec_gamma_gain: 0.7,
                prelec_gamma_loss: 0.8,
                prelec_delta: 1.0,
            },
        );
        let has = ql_portfolio::evaluate_hasbrouck_information_share_and_dssw_limits_to_arb(
            &ql_portfolio::HasbrouckDsswPriceDiscoverySpec {
                alpha_venue1: 0.3,
                alpha_venue2: 0.2,
                sigma_venue1: vol,
                sigma_venue2: vol * 1.1,
                venue_innovation_corr: 0.2,
                fundamental_dividend: 2.0,
                risk_free_rate: r,
                noise_trader_share_mu: 0.2,
                noise_trader_sentiment_mean: 0.01,
                noise_trader_sentiment_var: 0.02,
                arbitrageur_risk_aversion_gamma: 2.0,
            },
        );
        let fv = ql_rates::price_fong_vasicek_stochastic_vol_bond(
            &ql_rates::FongVasicekStochVolShortRateSpec {
                initial_short_rate_r0: r,
                initial_variance_v0: vol * vol,
                rate_mean_reversion_alpha: 0.5,
                long_run_rate_r_bar: r,
                vol_mean_reversion_gamma: 1.0,
                long_run_variance_v_bar: vol * vol,
                vol_of_vol_xi: 0.2,
                correlation_rho: -0.3,
                maturity_tau: 2.0,
            },
        );
        let lando = ql_credit::evaluate_lando_cox_affine_default_and_liquidity_decomposition(
            &ql_credit::LandoCoxAffineDefaultSpec {
                risk_free_rate: r,
                base_default_hazard: 0.01 + credit_bump,
                initial_credit_intensity_y0: 0.02,
                credit_kappa: 0.5,
                credit_theta: 0.02,
                credit_sigma: 0.1,
                initial_liquidity_intensity_z0: 0.01,
                liquidity_kappa: 0.6,
                liquidity_theta: 0.01,
                liquidity_sigma: 0.08,
                recovery_rate: 0.4,
                maturity: 5.0,
            },
        );
        let times: Vec<f64> = (0..8).map(|i| i as f64 + 1.0).collect();
        let logs: Vec<f64> = times
            .iter()
            .map(|&t| 4.0 - 0.2 * (10.0 - t).powf(0.5) + 0.01 * (8.0 * (10.0 - t).ln()).cos())
            .collect();
        let lppl = ql_portfolio::calibrate_sornette_lppl_bubble_and_crash_hazard(
            &ql_portfolio::SornetteLpplBubbleCrashSpec {
                observation_times: times,
                log_prices: logs,
                critical_time_tc: 10.0,
                power_law_exponent_m: 0.5,
                log_periodic_omega: 8.0,
                expected_crash_drop_kappa: 0.2,
                ridge_penalty: 1e-8,
            },
        );
        let cb = ql_fixed_income::analyze_thorp_kassouf_calamos_convertible_arbitrage(
            &ql_fixed_income::ThorpKassoufCalamosConvertibleArbSpec {
                stock_price: spot,
                conversion_ratio: 0.8,
                convertible_market_price: 95.0,
                face_value: 100.0,
                annual_coupon_rate: 0.03,
                stock_dividend_yield: 0.01,
                risk_free_rate: r,
                credit_spread: 0.03 + credit_bump,
                short_stock_rebate_rate: 0.01,
                implied_volatility: vol,
                realized_volatility: vol * 1.1,
                maturity: 3.0,
            },
        );
        let causal = ql_portfolio::evaluate_lopez_de_prado_causal_backdoor_vs_collider_bias(
            &ql_portfolio::LopezDePradoCausalFactorSpec {
                true_causal_beta_xy: 0.5,
                confounder_to_factor_axz: 0.8,
                confounder_to_return_byz: 0.6,
                factor_to_collider_ccx: 0.4,
                return_to_collider_ccy: 0.5,
                confounder_var: 1.0,
                factor_idiosyncratic_var: 0.5,
                return_idiosyncratic_var: 0.7,
                collider_idiosyncratic_var: 0.4,
            },
        );
        let mal = ql_dml::evaluate_fournie_lasry_lions_malliavin_bel_greeks(
            &ql_dml::FournieLasryLionsMalliavinBelSpec {
                spot,
                strike: spot,
                rate: r,
                div_yield: 0.0,
                vol,
                expiry: 1.0,
                localization_bandwidth: 0.5,
            },
        );
        kal.innovation_log_likelihood.val()
            + vecm.johansen_trace_stat_r0.val() * 1e-3
            + hj.discount_rate_news_variance_share.val()
            + ifrs.blended_ifrs9_ecl_provision.val() * 1e-2
            + cpt.cumulative_prospect_utility.val()
            + has.efficient_price_innovation_var.val()
            + fv.zero_coupon_bond_price.val()
            + lando.risky_corporate_bond_price.val()
            + lppl.terminal_crash_hazard_rate.val()
            + cb.theoretical_convertible_value.val() * 1e-2
            + causal.kitchen_sink_collider_conditioned_beta.val()
            + mal.call_malliavin_delta.val()
            + inf * 10.0
            + credit_bump
    }

    pub fn kalman_rts_vecm_hj_sdf_ifrs9_cpt_hasbrouck_live_metric(&self) -> f64 {
        self.eval_live_metric(
            Self::kalman_rts_vecm_hj_sdf_ifrs9_cpt_hasbrouck_live_metric_from_market,
        )
    }

    pub fn cochrane_ftpl_g2_twist_essvi_offshore_cb_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let r = m.ois_quotes[0] + credit_bump;
        let spot = m.eq_spot;
        let vol = m.eq_vol.max(1e-4);
        let inf = first_inflation_or(m, 0.023);
        let ftpl = ql_inflation::evaluate_cochrane_ftpl_and_maturity_inflation_smoothing(
            &ql_inflation::CochraneFiscalTheoryPriceLevelSpec {
                debt_maturities_years: vec![1.0, 5.0, 10.0],
                nominal_debt_face_values: vec![30.0, 30.0, 40.0],
                nominal_zero_yields: vec![r, r + 0.002, r + 0.004],
                real_zero_yields: vec![r - inf; 3],
                primary_real_surpluses: vec![5.0, 5.2, 5.4],
                terminal_surplus_growth_rate: 0.02,
                fiscal_surplus_shock_fraction: -0.05,
                expected_future_inflation_rise: inf,
                inflation_risk_beta: 0.4,
                inflation_volatility: vol,
                tips_liquidity_spread: 0.002,
            },
        );
        let g2 = ql_rates::price_brigo_mercurio_g2_twist_and_swaption(
            &ql_rates::BrigoMercurioG2TwistSwaptionSpec {
                a: 0.1,
                sigma: vol,
                b: 0.3,
                eta: vol * 0.8,
                rho: -0.4,
                flat_zero_rate: r,
                option_expiry: 1.0,
                swap_payment_times: vec![1.0, 2.0, 3.0, 4.0, 5.0],
                fixed_strike: r,
                notional: 1.0,
            },
        );
        let ess = ql_vol::evaluate_mingone_global_arbitrage_free_essvi(
            &ql_vol::MingoneGlobalArbitrageFreeEssviSpec {
                expiries: vec![1.0, 2.0],
                raw_theta_increments: vec![vol, vol],
                raw_rho_params: vec![-0.2, -0.1],
                raw_psi_fractions: vec![0.2, 0.3],
                test_log_moneyness_grid: vec![-1.0, 0.0, 1.0],
            },
        );
        let cb = ql_fx::price_cross_currency_convertible_and_warrant_bond(
            &ql_fx::CrossCurrencyConvertibleWarrantSpec {
                domestic_stock_spot: spot,
                domestic_conversion_strike: spot,
                spot_fx_for_per_dom: 1.1,
                fixed_contractual_fx_for_per_dom: 1.1,
                foreign_bond_par: 100.0,
                foreign_coupon_rate: 0.03,
                r_domestic: r,
                r_foreign: r - 0.005,
                stock_dividend_yield: 0.01,
                credit_spread: credit_bump + 0.02,
                stock_vol: vol,
                fx_vol: vol * 0.7,
                corr_stock_fx: 0.2,
                maturity: 5.0,
            },
        );
        let bank = ql_fixed_income::analyze_acharya_feds_bank_run_and_optimal_coco(
            &ql_fixed_income::AcharyaFedsBankRunAndCocoSpec {
                initial_securities_assets: 100.0,
                asset_effective_duration: 5.0,
                insured_deposits: 40.0,
                uninsured_deposits: 45.0,
                deposit_rate_beta: 0.5,
                deposit_operating_cost_rate: 0.005,
                at1_coco_principal: 5.0,
                initial_short_rate: r,
                parallel_rate_shock: inf,
                run_sensitivity_steepness: 30.0,
                fire_sale_liquidation_haircut: 0.1,
                coco_write_down_efficiency: 0.9,
            },
        );
        let xva = ql_xva::compute_albanese_crepey_mpor_and_balance_sheet_xva(
            &ql_xva::AlbaneseCrepeyMporBalanceSheetSpec {
                exposure_times: vec![1.0, 2.0],
                clean_mtm_profile: vec![1.0, 2.0],
                portfolio_vol_profile: vec![vol, vol],
                scheduled_cashflows_in_mpor: vec![0.01, 0.02],
                mpor_years: 0.05,
                csa_threshold: 0.1,
                risk_free_rate: r,
                cpty_hazard_rate: 0.02,
                cpty_lgd: 0.6,
                bank_hazard_rate: 0.01,
                bank_lgd: 0.6,
                economic_capital_profile: vec![0.05, 0.05],
                hurdle_rate: 0.1,
                initial_margin_profile: vec![0.1, 0.1],
                im_funding_spread: 0.01,
            },
        );
        let dh = ql_models::evaluate_double_heston_cumulants_and_kernel_slv(
            &ql_models::DoubleHestonKernelSlvSpec {
                spot,
                strike: spot,
                maturity: 1.0,
                risk_free_rate: r,
                dividend_yield: 0.0,
                v1_0: vol * vol * 0.6,
                kappa1: 2.0,
                theta1: vol * vol * 0.6,
                sigma1: 0.3,
                rho1: -0.6,
                v2_0: vol * vol * 0.4,
                kappa2: 0.5,
                theta2: vol * vol * 0.4,
                sigma2: 0.2,
                rho2: -0.3,
                target_dupire_local_vol: vol,
            },
        );
        let asian = ql_exotics::price_curran_rogers_shi_arithmetic_asian(
            &ql_exotics::CurranRogersShiArithmeticAsianSpec {
                spot,
                strike: spot,
                risk_free_rate: r,
                dividend_yield: 0.0,
                vol,
                fixing_times: vec![0.25, 0.5, 0.75, 1.0],
            },
        );
        let storage = ql_commodities::evaluate_warin_baeuerle_storage_rolling_hedge(
            &ql_commodities::WarinBaeuerleStorageRollingHedgeSpec {
                forward_curve: vec![spot, spot * 1.01, spot * 1.02],
                decision_times: vec![0.5, 1.0, 1.5],
                max_capacity: 10.0,
                initial_inventory: 2.0,
                max_injection_step: 1.0,
                max_withdrawal_step: 1.0,
                injection_loss_fraction: 0.02,
                spot_ou_volatility: vol,
                spot_ou_mean_reversion: 1.0,
                discount_rate: r,
            },
        );
        let micro = ql_portfolio::analyze_harris_roll_corwin_schultz_microstructure(
            &ql_portfolio::HarrisRollCorwinSchultzMicrostructureSpec {
                trade_prices: vec![spot, spot * 1.001, spot * 0.999, spot * 1.002],
                daily_highs: vec![spot * 1.01, spot * 1.02, spot * 1.015],
                daily_lows: vec![spot * 0.99, spot * 0.98, spot * 0.985],
                daily_dollar_volumes: vec![1e6, 1.1e6, 0.9e6],
                decision_price: spot,
                arrival_price: spot,
                child_fill_quantities: vec![10.0, 5.0],
                child_fill_prices: vec![spot * 1.001, spot * 1.002],
                total_order_quantity: 20.0,
                post_trade_benchmark_price: spot * 1.003,
                explicit_commissions: 0.1,
            },
        );
        let kelly = ql_portfolio::solve_busseti_boyd_risk_constrained_kelly(
            &ql_portfolio::BussetiBoydRiskConstrainedKellySpec {
                excess_return_means: vec![0.05 + spot * 1e-4 + inf * 0.1, 0.03 + r * 0.1],
                covariance: vec![
                    vec![vol * vol, vol * vol * 0.25],
                    vec![vol * vol * 0.25, (vol * vol * 0.75).max(1e-6)],
                ],
                risk_free_rate: r,
                drawdown_floor_alpha: 0.8,
                max_drawdown_prob_beta: 0.5,
                specialist_immediate_capital: 100.0,
                slow_moving_external_capital: 100.0,
                capital_arrival_rate: 0.1,
                dislocation_horizon_years: 1.0,
                forced_liquidation_notional: 10.0,
            },
        );
        let qp = ql_dml::solve_agrawal_boyd_differentiable_qp_layer(
            &ql_dml::AgrawalBoydDifferentiableQpSpec {
                q_matrix: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
                q_linear: vec![-spot * 0.001, -vol],
                a_eq: vec![vec![1.0, 1.0]],
                b_eq: vec![1.0],
                g_ineq: vec![vec![-1.0, 0.0]],
                h_ineq: vec![0.0],
                barrier_tau: 1e-4,
            },
        );
        ftpl.equilibrium_price_level_p0.val()
            + g2.payer_swaption_pv.val()
            + ess.calibrated_thetas.iter().map(|x| x.val()).sum::<f64>()
            + cb.embedded_cross_currency_cb_price.val() * 1e-2
            + bank.economic_equity_post_coco_conversion.val() * 1e-2
            + xva.sticky_mpor_cva.val()
            + dh.double_heston_atm_vol.val()
            + asian.geometric_asian_call_price.val()
            + storage.stochastic_total_storage_value.val() * 1e-2
            + micro.perold_total_implementation_shortfall.val() * 1e-2
            + kelly.constrained_portfolio_volatility.val()
            + qp.optimal_objective_value.val()
            + inf
    }

    pub fn cochrane_ftpl_g2_twist_essvi_offshore_cb_live_metric(&self) -> f64 {
        self.eval_live_metric(
            Self::cochrane_ftpl_g2_twist_essvi_offshore_cb_live_metric_from_market,
        )
    }

    pub fn jps_unspanned_macro_kalotay_refunding_hull_white_ntd_derman_sticky_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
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
        self.eval_live_metric(Self::jps_unspanned_macro_kalotay_refunding_hull_white_ntd_derman_sticky_live_metric_from_market)
    }

    pub fn bauer_rudebusch_qe_signaling_boyarchenko_fuster_lucca_mbs_oas_azizpour_giesecke_schwenkler_default_clustering_bollerslev_todorov_jump_fear_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = first_inflation_or(m, 0.02);
        let r = bumped_ois_or(m, credit_bump, 0.03);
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
        self.eval_live_metric(Self::bauer_rudebusch_qe_signaling_boyarchenko_fuster_lucca_mbs_oas_azizpour_giesecke_schwenkler_default_clustering_bollerslev_todorov_jump_fear_live_metric_from_market)
    }

    pub fn gurkaynak_sack_swanson_fomc_path_bao_pan_wang_bond_illiquidity_collin_dufresne_goldstein_martin_credit_determinants_andersen_fusari_todorov_left_tail_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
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
        self.eval_live_metric(Self::gurkaynak_sack_swanson_fomc_path_bao_pan_wang_bond_illiquidity_collin_dufresne_goldstein_martin_credit_determinants_andersen_fusari_todorov_left_tail_live_metric_from_market)
    }

    pub fn nakamura_steinsson_fomc_info_dick_nielsen_feldhutter_lando_illiquidity_berndt_duffie_credit_premia_christoffersen_heston_jacobs_variance_kernel_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
        let vol = m.eq_vol.max(0.15);

        let ns_info = ql_curves::evaluate_nakamura_steinsson_fomc_information_effect(
            &ql_curves::NakamuraSteinssonFomcInformationEffectSpec {
                policy_news_composite_shock_ds: 0.0018 + credit_bump * 0.2,
                fed_information_share_omega: 0.62,
                natural_rate_information_loading_psi: 0.85,
                information_decay_kappa_info: 0.22,
                monetary_gap_decay_kappa_mp: 0.55,
                information_inflation_loading_gamma_inf: 0.45 + inflation,
                monetary_disinflation_loading_gamma_mp: 0.30,
                maturity_years_tau: 3.0,
            },
        );
        let dfl_illiq = ql_fixed_income::evaluate_dick_nielsen_feldhutter_lando_bond_illiquidity(
            &ql_fixed_income::DickNielsenFeldhutterLandoBondIlliquiditySpec {
                amihud_price_impact_bp_per_mn: 6.2 + credit_bump * 50.0,
                imputed_roundtrip_cost_bps: 31.0 + credit_bump * 200.0,
                amihud_volatility_bp_per_mn: 4.8 + credit_bump * 30.0,
                irc_volatility_bps: 18.5,
                turnover_rate_zeta: 0.18,
                credit_rating_speculative_multiplier_m: 1.45 + credit_bump * 5.0,
                crisis_regime_slope_beta_dfl: 42.0,
            },
        );
        let bd_drp = ql_credit::evaluate_berndt_duffie_credit_risk_premium_ratio(
            &ql_credit::BerndtDuffieCreditRiskPremiumSpec {
                moodys_kmv_physical_edf_intensity: 0.0085 + credit_bump * 0.5,
                physical_loss_given_default_lgd: 0.58,
                risk_neutral_lgd_markup_xi: 1.12,
                macro_cycle_distress_z: 0.40 + credit_bump * 10.0,
                default_event_jump_risk_aversion_gamma: 7.5,
                cds_maturity_years_t: 5.0,
            },
        );
        let chj_kern = ql_vol::evaluate_christoffersen_heston_jacobs_variance_dependent_kernel(
            &ql_vol::ChristoffersenHestonJacobsVarianceKernelSpec {
                equity_risk_aversion_gamma: 2.2,
                variance_preference_xi: 14.0 + credit_bump * 50.0,
                spot_variance_v0: vol * vol * 0.8,
                variance_of_variance_sigma_v: 0.38,
                return_variance_correlation_rho: -0.72,
                physical_mean_reversion_kappa_p: 3.50,
                standardized_log_return_z: 2.40,
            },
        );
        let bfp_xva = ql_xva::evaluate_brigo_francischello_pallavicini_closeout_xva(
            &ql_xva::BrigoFrancischelloPallaviciniCloseoutXvaSpec {
                risk_free_mark_to_market_v0: 100.0,
                counterparty_hazard_rate_lambda_c: 0.032 + credit_bump,
                institution_hazard_rate_lambda_b: 0.018 + credit_bump * 0.5,
                counterparty_lgd_c: 0.60,
                institution_lgd_b: 0.60,
                uncollateralized_funding_spread_sf: 0.012 + credit_bump,
                maturity_years_t: 5.0,
            },
        );
        let bp_bm = ql_commodities::evaluate_boons_prado_commodity_basis_momentum(
            &ql_commodities::BoonsPradoCommodityBasisMomentumSpec {
                first_nearby_12m_return_r1: 0.145 + inflation,
                second_nearby_12m_return_r2: 0.082,
                current_front_log_basis_b1: -0.025 - credit_bump,
                current_second_log_basis_b2: 0.012,
                speculator_spreading_imbalance_q_sp: 0.65 + credit_bump * 5.0,
                clearing_intermediary_risk_aversion_gamma: 1.80,
            },
        );
        let ccgr_fx = ql_fx::evaluate_colacito_croce_gavazzoni_ready_recursive_fx_factors(
            &ql_fx::ColacitoCroceGavazzoniReadyRecursiveFxSpec {
                relative_risk_aversion_gamma: 6.5 + credit_bump * 20.0,
                intertemporal_elasticity_psi: 1.5,
                home_lrr_exposure_beta_h: 1.25,
                foreign_lrr_exposure_beta_f: 0.72,
                global_lrr_volatility_sigma_x: 0.0042 + credit_bump * 0.05,
                short_run_output_volatility_sigma_c: 0.015,
                lrr_persistence_rho_x: 0.94,
            },
        );
        let fm_asian = ql_exotics::evaluate_fusai_meucci_erlang_canadized_asian_option(
            &ql_exotics::FusaiMeucciErlangCanadizedAsianSpec {
                spot_price_s0: spot,
                strike_price_k: spot * 0.98,
                risk_free_rate_r: r + 0.015,
                volatility_sigma: vol,
                maturity_years_t: 1.0,
                monitoring_dates_n: 12.0,
                erlang_stages_m: 8.0,
            },
        );
        let fnw_char =
            ql_portfolio::evaluate_freyberger_neuhierl_weber_nonparametric_characteristics(
                &ql_portfolio::FreybergerNeuhierlWeberNonparametricSpec {
                    characteristic_quantile_c: 0.88,
                    linear_characteristic_slope_b1: 0.085 + credit_bump,
                    extreme_tail_spline_curvature_b2: 0.195 + credit_bump * 2.0,
                    knot_threshold_tau_k: 0.70,
                    group_lasso_penalty_lambda_g: 0.012,
                    adaptive_weight_exponent_nu: 1.50,
                },
            );
        let kj_tail = ql_portfolio::evaluate_kelly_jiang_cross_sectional_tail_risk_factor(
            &ql_portfolio::KellyJiangTailRiskFactorSpec {
                mean_log_exceedance_ratio_hill: 0.42 + credit_bump * 5.0,
                tail_threshold_magnitude_u: 0.048,
                exceedance_count_k: 180.0,
                asset_tail_beta_loading_beta_tail: 1.35,
                tail_factor_market_price_of_risk_gamma_kj: 0.14 + credit_bump,
                tail_persistence_rho_lambda: 0.88,
            },
        );
        let jlmpv_rv = ql_dml::evaluate_jacod_li_mykland_podolskij_vetter_preaveraging_rv(
            &ql_dml::JacodLiMyklandPodolskijVetterPreaveragingSpec {
                observation_count_n: 23_400.0,
                preaveraging_window_theta: 0.80,
                sum_squared_preaveraged_returns_sbar: 0.00245 + credit_bump * 0.01,
                microstructure_noise_variance_omega2: 0.0000015 + credit_bump * 0.00002,
                integrated_quarticity_iq: 0.00000012,
            },
        );
        let aem_sdf = ql_models::evaluate_adrian_etula_muir_broker_dealer_leverage_sdf(
            &ql_models::AdrianEtulaMuirBrokerDealerLeverageSpec {
                broker_dealer_leverage_ratio_l0: 22.0 + credit_bump * 50.0,
                seasonally_adjusted_leverage_growth_dl: 0.045 - credit_bump,
                leverage_factor_price_of_risk_lambda_lev: 0.068 + credit_bump,
                leverage_shock_variance_sigma_l2: 0.012,
                asset_leverage_beta_loading_beta_i: 1.25,
                shadow_var_constraint_tightness_phi: 0.18,
            },
        );

        ns_info.nominal_forward_rate_response_bps * 0.05
            + dfl_illiq.liquidity_yield_spread_component_bps * 0.01
            + bd_drp.credit_risk_premium_wedge_bps * 0.01
            + chj_kern.state_price_density_kernel_ratio * 0.5
            + bfp_xva.closeout_convention_xva_wedge * 0.2
            + bp_bm.expected_front_month_excess_return * 10.0
            + ccgr_fx.equilibrium_fx_carry_risk_premium * 10.0
            + fm_asian.erlang_canadized_asian_call_price * 0.2
            + fnw_char.nonparametric_characteristic_expected_return * 15.0
            + kj_tail.required_tail_risk_premium * 10.0
            + jlmpv_rv.preaveraging_standard_error * 1_000.0
            + aem_sdf.cross_sectional_expected_excess_return * 10.0
    }

    pub fn nakamura_steinsson_fomc_info_dick_nielsen_feldhutter_lando_illiquidity_berndt_duffie_credit_premia_christoffersen_heston_jacobs_variance_kernel_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::nakamura_steinsson_fomc_info_dick_nielsen_feldhutter_lando_illiquidity_berndt_duffie_credit_premia_christoffersen_heston_jacobs_variance_kernel_live_metric_from_market)
    }

    pub fn bikbov_chernov_macro_yield_krishnamurthy_vissing_jorgensen_treasury_convenience_bhamra_kuehn_strebulaev_credit_equity_pan_implicit_jump_fear_vrp_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
        let vol = m.eq_vol.max(0.15);

        let bc_yield = ql_curves::evaluate_bikbov_chernov_macro_yield_curve_projection(
            &ql_curves::BikbovChernovMacroYieldCurveSpec {
                real_activity_factor_g: -0.008 - credit_bump,
                inflation_factor_pi: inflation + 0.006,
                latent_financial_factor_fl: 0.012 + credit_bump * 0.8,
                real_activity_decay_kappa_g: 0.55,
                inflation_decay_kappa_pi: 0.18,
                latent_decay_kappa_l: 0.35,
                unconditional_short_rate_r0: r,
                maturity_years_tau: 10.0,
            },
        );
        let kvj_tsy =
            ql_fixed_income::evaluate_krishnamurthy_vissing_jorgensen_treasury_convenience_yield(
                &ql_fixed_income::KrishnamurthyVissingJorgensenTreasuryConvenienceSpec {
                    treasury_debt_to_gdp_ratio_d: 0.65 + credit_bump * 2.0,
                    convenience_asymptote_bps_b: 165.0 + credit_bump * 500.0,
                    debt_supply_saturation_slope_eta: 1.45,
                    liquidity_share_of_convenience_omega: 0.62,
                    volatility_demand_shifter_v: vol + credit_bump * 2.0,
                    cyclical_default_spread_bps: 115.0 + credit_bump * 3_000.0,
                },
            );
        let bks_cred = ql_credit::evaluate_bhamra_kuehn_strebulaev_macro_default_boundary_spread(
            &ql_credit::BhamraKuehnStrebulaevCreditEquitySpec {
                cash_flow_coverage_ratio_x: 2.35 - credit_bump * 10.0,
                cash_flow_volatility_sigma_x: vol + 0.04,
                risk_free_rate_r: r + 0.01,
                risk_neutral_recession_weight_q: 0.32 + credit_bump * 5.0,
                relative_risk_aversion_gamma: 7.5,
                bankruptcy_deadweight_loss_alpha: 0.45,
            },
        );
        let pan_vrp = ql_vol::evaluate_pan_implicit_jump_fear_volatility_risk_premia(
            &ql_vol::PanImplicitJumpFearVrpSpec {
                spot_diffusive_variance_v: vol * vol * 0.55,
                jump_intensity_variance_slope_lambda1: 16.5 + credit_bump * 100.0,
                physical_mean_jump_size_mu_p: -0.025,
                risk_neutral_mean_jump_size_mu_q: -0.145 - credit_bump * 2.0,
                jump_size_volatility_sigma_j: 0.065,
                diffusive_variance_risk_price_eta_v: 0.28,
            },
        );
        let bc_cva = ql_xva::evaluate_bo_capponi_portfolio_contagion_bilateral_cva(
            &ql_xva::BoCapponiContagionBilateralCvaSpec {
                portfolio_notional_exposure_n: 250.0 + credit_bump * 1_000.0,
                counterparty_baseline_hazard_lambda_c: 0.018 + credit_bump,
                institution_baseline_hazard_lambda_i: 0.009,
                reference_to_counterparty_contagion_alpha: 0.45 + credit_bump * 5.0,
                portfolio_reference_hazard_lambda_ref: 0.024 + credit_bump,
                horizon_years_t: 5.0,
            },
        );
        let sing_flow = ql_commodities::evaluate_singleton_commodity_investor_flow_boom_bust(
            &ql_commodities::SingletonCommodityInvestorFlowSpec {
                thirteen_week_index_flow_growth_di: 0.14 + inflation,
                dealer_margin_repo_growth_dr: 0.09 - credit_bump * 2.0,
                money_manager_spread_position_smm: 0.18 + credit_bump,
                physical_inventory_tightness_z: 0.08,
                baseline_convenience_slope_b0: 0.035,
                informational_dispersion_multiplier_psi: 1.35 + credit_bump * 5.0,
            },
        );
        let verd_fx = ql_fx::evaluate_verdelhan_external_habit_fx_forward_premium(
            &ql_fx::VerdelhanHabitExchangeRateSpec {
                domestic_surplus_consumption_ratio_sd: 0.048 - credit_bump * 0.5,
                foreign_surplus_consumption_ratio_sf: 0.068,
                steady_state_surplus_ratio_sbar: 0.058,
                utility_curvature_gamma: 2.20 + credit_bump * 10.0,
                consumption_volatility_sigma_c: 0.015,
                international_trade_cost_wedge_tau: 0.25,
            },
        );
        let dl_cev = ql_exotics::evaluate_davydov_linetsky_cev_eigenfunction_barrier_option(
            &ql_exotics::DavydovLinetskyCevBarrierSpec {
                spot_price_s0: spot,
                strike_price_k: spot * 0.98,
                upper_knockout_barrier_u: spot * 1.28,
                risk_free_rate_r: r + 0.015,
                local_volatility_at_spot_sigma0: vol,
                cev_elasticity_beta: -0.65 - credit_bump * 5.0,
                maturity_years_t: 1.0,
            },
        );
        let dgu_naive = ql_portfolio::evaluate_demiguel_garlappi_uppal_naive_vs_sample_sharpe_loss(
            &ql_portfolio::DeMiguelGarlappiUppalNaiveDiversificationSpec {
                asset_count_n: 25.0,
                sample_window_t: 120.0,
                true_tangency_squared_sharpe_theta_star2: 0.22 + credit_bump * 2.0,
                naive_equal_weight_squared_sharpe_theta_ew2: 0.14 + credit_bump * 3.0,
                investor_risk_aversion_gamma: 3.0,
            },
        );
        let em_caviar = ql_portfolio::evaluate_engle_manganelli_asymmetric_slope_caviar_quantile(
            &ql_portfolio::EngleManganelliAsymmetricCaviarSpec {
                lagged_var_quantile_q_prev: 0.024 + credit_bump,
                lagged_portfolio_return_r_prev: -0.018 - credit_bump * 2.0,
                caviar_intercept_beta0: 0.0012,
                autoregressive_persistence_beta1: 0.86,
                positive_return_slope_beta2: 0.08,
                negative_return_slope_beta3: 0.34 + credit_bump * 2.0,
            },
        );
        let bn_mpv = ql_dml::evaluate_barndorff_nielsen_multipower_variation_clt(
            &ql_dml::BarndorffNielsenMultipowerVariationCltSpec {
                raw_tripower_quarticity_sum: 0.000000048,
                raw_quadpower_quarticity_sum: 0.000000037,
                realized_bipower_variation_bv: 0.000185 + credit_bump * 0.001,
                total_realized_variance_rv: 0.000245 + credit_bump * 0.003,
                intraday_sample_count_n: 78.0,
            },
        );
        let kp_ist = ql_models::evaluate_kogan_papanikolaou_investment_specific_technology_sdf(
            &ql_models::KoganPapanikolaouIstShockSdfSpec {
                disembodied_tfp_price_of_risk_gamma_z: 3.20 + credit_bump * 10.0,
                ist_negative_price_of_risk_gamma_x: 2.60 + credit_bump * 15.0,
                tfp_shock_volatility_sigma_z: 0.14,
                ist_shock_volatility_sigma_x: 0.16 + credit_bump,
                growth_firm_pvgo_share_fg: 0.68,
                value_firm_pvgo_share_fv: 0.18,
            },
        );

        bc_yield.total_nominal_yield_bps * 0.01
            + kvj_tsy.predicted_baa_treasury_spread_bps * 0.02
            + bks_cred.unified_bks_credit_spread_bps * 0.02
            + pan_vrp.total_pan_variance_risk_premium * 20.0
            + bc_cva.net_bo_capponi_bilateral_cva * 0.5
            + sing_flow.flow_predicted_futures_excess_return * 10.0
            + verd_fx.expected_habit_fx_excess_return_bps * 0.02
            + dl_cev.davydov_linetsky_cev_up_and_out_call_price * 0.2
            + dgu_naive.naive_over_sample_ce_advantage * 10.0
            + em_caviar.implied_caviar_expected_shortfall * 20.0
            + bn_mpv.multipower_clt_jump_z_statistic * 0.5
            + kp_ist.unconditional_capm_value_alpha * 10.0
    }

    pub fn bikbov_chernov_macro_yield_krishnamurthy_vissing_jorgensen_treasury_convenience_bhamra_kuehn_strebulaev_credit_equity_pan_implicit_jump_fear_vrp_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::bikbov_chernov_macro_yield_krishnamurthy_vissing_jorgensen_treasury_convenience_bhamra_kuehn_strebulaev_credit_equity_pan_implicit_jump_fear_vrp_live_metric_from_market)
    }

    pub fn ang_piazzesi_macro_var_he_kelly_manela_intermediary_bond_hackbarth_miao_morellec_regime_credit_bates_two_factor_crash_skew_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
        let vol = m.eq_vol.max(0.15);

        let ap_var = ql_curves::evaluate_ang_piazzesi_macro_var_term_structure(
            &ql_curves::AngPiazzesiMacroVarTermStructureSpec {
                inflation_factor_pi: inflation,
                real_activity_factor_yg: 0.009 - credit_bump,
                latent_level_slope_factor_l: 0.014 + credit_bump * 0.8,
                physical_macro_persistence_phi_p: 0.84,
                market_price_of_risk_slope_lambda1: -0.45 - credit_bump * 5.0,
                unconditional_short_rate_delta0: r,
                maturity_quarters_n: 20.0,
            },
        );
        let hkm_bond = ql_fixed_income::evaluate_he_kelly_manela_intermediary_capital_bond_spread(
            &ql_fixed_income::HeKellyManelaIntermediaryBondSpreadSpec {
                primary_dealer_capital_ratio_eta: (0.062 - credit_bump).max(0.02),
                baseline_dealer_risk_aversion_gamma0: 2.15 + credit_bump * 10.0,
                intermediary_capital_shock_vol_sigma_eta: 0.068 + credit_bump,
                bond_intermediary_capital_beta: 0.48,
                bond_market_wealth_beta: 0.22,
                expected_default_loss_bps: 55.0 + credit_bump * 2_000.0,
            },
        );
        let hmm_cred = ql_credit::evaluate_hackbarth_miao_morellec_regime_capital_structure_spread(
            &ql_credit::HackbarthMiaoMorellecRegimeCreditSpec {
                idiosyncratic_cashflow_coverage_x: 2.15 - credit_bump * 8.0,
                expansion_cashflow_multiplier_alpha_h: 1.22,
                recession_cashflow_multiplier_alpha_l: 0.78 - credit_bump * 2.0,
                expansion_to_recession_hazard_lambda_hl: 0.24 + credit_bump * 5.0,
                recession_to_expansion_hazard_lambda_lh: 0.65,
                idiosyncratic_volatility_sigma_x: vol + 0.03,
            },
        );
        let bates_2f = ql_vol::evaluate_bates_two_factor_crash_fear_skew_varswap(
            &ql_vol::BatesTwoFactorCrashFearSkewSpec {
                fast_variance_factor_v1: vol * vol * 0.35,
                persistent_variance_factor_v2: vol * vol * 0.45,
                diffusive_leverage_skew_slope_psi: -0.26 - credit_bump * 2.0,
                crash_jump_intensity_slope_lambda_v: 14.0 + credit_bump * 80.0,
                crash_jump_mean_mu_j: -0.11,
                crash_jump_std_delta_j: 0.075,
            },
        );
        let cm_xva = ql_xva::evaluate_cont_minca_cds_network_clearing_spiral_xva(
            &ql_xva::ContMincaCdsNetworkClearingXvaSpec {
                gross_network_cds_notional_g: 1_200.0 + credit_bump * 5_000.0,
                multilateral_compression_ratio_nu: 0.65,
                reference_credit_shock_fraction_delta: 0.14 + credit_bump * 2.0,
                dealer_liquid_collateral_buffer_b: 32.0,
                network_receivables_spectral_radius_rho: 0.42 + credit_bump * 3.0,
                fire_sale_deadweight_loss_alpha: 0.35,
            },
        );
        let hpw_cln = ql_commodities::evaluate_henderson_pearson_wang_commodity_linked_note_hedging(
            &ql_commodities::HendersonPearsonWangClnHedgingSpec {
                cln_issuance_notional_musd: 65.0 + credit_bump * 500.0,
                embedded_note_futures_delta: 0.92,
                futures_open_interest_depth_musd: 1_850.0,
                arbitrageur_risk_aversion_gamma: 4.5 + credit_bump * 20.0,
                daily_commodity_volatility_sigma_c: 0.019 + credit_bump * 0.2,
                post_pricing_reversal_fraction_theta: 0.32,
            },
        );
        let magg_fx = ql_fx::evaluate_maggiori_financial_fragility_reserve_currency_discount(
            &ql_fx::MaggioriFinancialFragilityReserveCurrencySpec {
                reserve_intermediary_friction_theta_us: 0.18,
                foreign_intermediary_friction_theta_f: 0.52 + credit_bump * 2.0,
                global_endowment_volatility_sigma_g: 0.14 + credit_bump,
                global_financial_fragility_state_z: 0.45 + credit_bump * 8.0,
                world_banker_external_leverage_w: 2.35,
                non_tradable_consumption_share_alpha: 0.68,
            },
        );
        let kp_lb = ql_exotics::evaluate_kou_petrella_euler_laplace_lookback_extrema(
            &ql_exotics::KouPetrellaEulerLaplaceLookbackSpec {
                spot_price_s0: spot,
                realized_running_maximum_m0: spot * 1.08,
                risk_free_rate_r: r + 0.01,
                diffusive_volatility_sigma: vol,
                jump_variance_contribution_nu_j: 0.012 + credit_bump * 0.2,
                discrete_monitoring_count_m: 52.0,
                maturity_years_t: 1.0,
            },
        );
        let bj_tan = ql_portfolio::evaluate_britten_jones_ols_tangency_weight_t_statistic(
            &ql_portfolio::BrittenJonesTangencyRegressionSpec {
                sample_observations_t: 180.0,
                risky_asset_count_n: 12.0,
                uncentered_regression_ssr: 152.0 - credit_bump * 200.0,
                focal_asset_ols_coefficient_bi: 1.85 + credit_bump * 10.0,
                inverse_gram_diagonal_qii: 0.72,
            },
        );
        let bb_kyle = ql_portfolio::evaluate_back_baruch_glosten_milgrom_kyle_equivalence(
            &ql_portfolio::BackBaruchGlostenMilgromKyleSpec {
                posterior_high_value_belief_p: 0.42 + credit_bump * 2.0,
                noise_trader_arrival_intensity_beta: 18.0,
                discrete_order_lot_size_dq: 0.25,
                remaining_horizon_tau: 0.75,
                fundamental_value_spread_dv: 4.50 + credit_bump * 25.0,
            },
        );
        let ads_medrv = ql_dml::evaluate_andersen_dobrev_schaumburg_medrv_minrv(
            &ql_dml::AndersenDobrevSchaumburgMedRvSpec {
                unscaled_median_squared_return_sum: 0.000125 + credit_bump * 0.001,
                unscaled_minimum_squared_return_sum: 0.000066 + credit_bump * 0.0005,
                unscaled_median_quarticity_sum: 0.000000052,
                total_realized_variance_rv: 0.000248 + credit_bump * 0.003,
                intraday_return_count_n: 78.0,
            },
        );
        let barro_sdf = ql_models::evaluate_barro_rietz_rare_macro_disaster_partial_default_sdf(
            &ql_models::BarroRietzRareDisasterSdfSpec {
                disaster_probability_p: 0.017 + credit_bump * 0.5,
                disaster_contraction_fraction_b: 0.29 + credit_bump,
                sovereign_partial_default_loss_qd: 0.06,
                relative_risk_aversion_gamma: 4.0,
                normal_consumption_volatility_sigma_c: 0.02,
                corporate_leverage_ratio_l: 0.50 + credit_bump * 5.0,
            },
        );

        ap_var.model_implied_nominal_yield_bps * 0.01
            + hkm_bond.total_predicted_corporate_bond_spread_bps * 0.02
            + hmm_cred.hackbarth_miao_morellec_credit_spread_bps * 0.02
            + bates_2f.total_risk_neutral_return_skewness * 2.0
            + cm_xva.systemic_network_xva_charge * 0.1
            + hpw_cln.net_permanent_hedging_price_impact_bps * 0.1
            + magg_fx.total_maggiori_currency_risk_premium_bps * 0.02
            + kp_lb.kou_petrella_discrete_lookback_put_price * 0.2
            + bj_tan.individual_tangency_weight_t_statistic
            + bb_kyle.glosten_milgrom_instantaneous_bid_ask_spread * 5.0
            + ads_medrv.nearest_neighbor_jump_test_z_statistic * 0.5
            + barro_sdf.levered_barro_equity_risk_premium * 20.0
    }

    pub fn ang_piazzesi_macro_var_he_kelly_manela_intermediary_bond_hackbarth_miao_morellec_regime_credit_bates_two_factor_crash_skew_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::ang_piazzesi_macro_var_he_kelly_manela_intermediary_bond_hackbarth_miao_morellec_regime_credit_bates_two_factor_crash_skew_live_metric_from_market)
    }

    pub fn froot_survey_expectations_hypothesis_deng_quigley_van_order_mbs_hazard_ericsson_jacobs_oviedo_cds_determinants_bondarenko_price_weighted_variance_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
        let froot = ql_curves::evaluate_froot_survey_expectations_hypothesis_decomposition(
            &ql_curves::FrootSurveyExpectationsHypothesisSpec {
                yield_spread_bps: 120.0 + rate * 400.0,
                survey_expected_change_bps: 40.0 + credit_bump * 200.0,
                risk_premium_slope_bias: 0.82 + vol * 0.1,
                expectation_error_slope_bias: 0.45,
                maturity_years: 9.5,
            },
        );
        let dqvo = ql_fixed_income::evaluate_deng_quigley_van_order_competing_risks_mbs_hazard(
            &ql_fixed_income::DengQuigleyVanOrderCompetingRisksMbsSpec {
                baseline_prepayment_hazard: 0.060,
                baseline_default_hazard: 0.011 + credit_bump,
                call_option_moneyness: 0.12,
                negative_equity_probability: 0.16 + credit_bump * 2.0,
                borrower_heterogeneity_dispersion: 0.32 + vol * 0.1,
                pool_age_years: 3.2,
            },
        );
        let ejo = ql_credit::evaluate_ericsson_jacobs_oviedo_cds_leverage_vol_rate_sensitivity(
            &ql_credit::EricssonJacobsOviedoCdsDeterminantsSpec {
                firm_leverage_ratio: 0.40 + credit_bump * 2.0,
                equity_volatility: vol,
                risk_free_yield: rate,
                leverage_sensitivity_bps: 230.0,
                volatility_sensitivity_bps: 300.0,
                rate_sensitivity_bps: 175.0,
            },
        );
        let bond = ql_vol::evaluate_bondarenko_price_weighted_corridor_variance_contract(
            &ql_vol::BondarenkoPriceWeightedVarianceSpec {
                log_contract_implied_variance: 0.042 + vol * 0.02,
                corridor_weight: 0.70,
                price_weight_elasticity: -0.80,
                spot_vol_correlation: -0.65,
                physical_corridor_realized_variance: 0.022,
            },
        );
        let aots = ql_xva::evaluate_acemoglu_ozdaglar_tahbaz_salehi_network_phase_transition_xva(
            &ql_xva::AcemogluOzdaglarTahbazSalehiNetworkXvaSpec {
                aggregate_shock_magnitude: 26.0 + credit_bump * 100.0,
                phase_transition_buffer_threshold: 23.0,
                network_completeness_density: 0.75,
                liquidation_cost_severity: 0.32,
                baseline_cva_bps: 34.0 + credit_bump * 300.0,
            },
        );
        let hy = ql_commodities::evaluate_hong_yogo_commodity_open_interest_predictability(
            &ql_commodities::HongYogoCommodityOpenInterestSpec {
                open_interest_dollar_growth: 0.12 + rate,
                aggregate_commodity_basis: 0.028,
                industrial_production_growth: 0.022,
                yield_curve_slope: 0.012,
                open_interest_predictive_beta_bps: 600.0,
            },
        );
        let rrw = ql_fx::evaluate_ready_roussanov_ward_commodity_importer_exporter_fx(
            &ql_fx::ReadyRoussanovWardCommodityFxSpec {
                commodity_export_specialization: 0.68,
                shipping_capacity_utilization: 0.64,
                risk_aversion_gamma: 4.2 + vol,
                global_productivity_vol: 0.022,
                commodity_supply_vol: 0.030 + vol * 0.01,
            },
        );
        let fas = ql_exotics::evaluate_fusai_abrahams_sgarra_wiener_hopf_discrete_barrier(
            &ql_exotics::FusaiAbrahamsSgarraWienerHopfBarrierSpec {
                spot: m.eq_spot.max(2.0),
                strike: (m.eq_spot * 0.96).max(1.0),
                down_barrier: (m.eq_spot * 0.86).max(0.5),
                risk_free_rate: rate,
                volatility: vol,
                maturity: 0.95,
                monitoring_dates_count: 50.0,
            },
        );
        let mmr = ql_portfolio::evaluate_maccheroni_marinacci_ruffino_alpha_ambiguity_portfolio(
            &ql_portfolio::MaccheroniMarinacciRuffinoAmbiguityPortfolioSpec {
                expected_excess_return: 0.068,
                return_variance: 0.034 + vol * 0.01,
                prior_mean_ambiguity_variance: 0.012 + credit_bump,
                risk_aversion_lambda: 2.6,
                ambiguity_aversion_lambda: 6.0,
            },
        );
        let cm = ql_portfolio::evaluate_cherny_madan_minmaxvar_acceptability_index(
            &ql_portfolio::ChernyMadanAcceptabilityIndexSpec {
                expected_excess_pnl: 13.5,
                pnl_volatility: 21.0 + vol * 5.0,
                downside_skewness: -0.60,
                excess_kurtosis: 2.2,
                minmaxvar_stress_gamma: 0.45 + credit_bump,
            },
        );
        let zma = ql_dml::evaluate_zhang_mykland_ait_sahalia_two_scales_realized_variance(
            &ql_dml::ZhangMyklandAitSahaliaTwoScalesRvSpec {
                subsampled_average_rv: 0.00020 + vol * 1e-4,
                all_tick_fast_rv: 0.00052 + vol * 2e-4,
                total_tick_count: 5200.0,
                subsampling_grid_count: 58.0,
                integrated_quarticity: 2.6e-8,
            },
        );
        let kl = ql_models::evaluate_kaltenbrunner_lochstoer_production_consumption_smoothing_lrr(
            &ql_models::KaltenbrunnerLochstoerProductionLrrSpec {
                risk_aversion_gamma: 9.5 + vol,
                eis_psi: 1.4,
                productivity_shock_vol: 0.026,
                capital_adjustment_cost: 8.0,
                capital_persistence_phi: 0.93,
            },
        );
        froot.survey_ex_ante_term_premium_bps * 0.01
            + dqvo.total_termination_hazard
            + ejo.model_cds_spread_bps * 0.01
            + bond.corridor_variance_risk_premium
            + aots.systemic_phase_transition_xva_bps * 0.01
            + hy.expected_commodity_return_bps * 0.01
            + rrw.commodity_currency_carry_premium_bps * 0.01
            + fas.discrete_wiener_hopf_call_price * 0.01
            + mmr.optimal_ambiguity_weight
            + cm.conic_acceptability_floor * 0.01
            + zma.annualized_tsrv_volatility
            + kl.unlevered_equity_premium_bps * 0.01
    }

    pub fn froot_survey_expectations_hypothesis_deng_quigley_van_order_mbs_hazard_ericsson_jacobs_oviedo_cds_determinants_bondarenko_price_weighted_variance_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::froot_survey_expectations_hypothesis_deng_quigley_van_order_mbs_hazard_ericsson_jacobs_oviedo_cds_determinants_bondarenko_price_weighted_variance_live_metric_from_market)
    }

    pub fn balduzzi_das_foresi_sundaram_central_tendency_campbell_cocco_mortgage_choice_cremers_driessen_maenhout_option_credit_ait_sahalia_karaman_mancini_varswap_term_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
        let bdfs = ql_curves::evaluate_balduzzi_das_foresi_sundaram_central_tendency_yield(
            &ql_curves::BalduzziDasForesiSundaramCentralTendencySpec {
                short_rate: rate,
                central_tendency_theta: 0.046 + credit_bump,
                short_rate_variance: 0.00016 + vol * 1e-4,
                short_rate_mean_reversion: 1.30,
                central_tendency_mean_reversion: 0.22,
                maturity_years: 6.5,
            },
        );
        let cc = ql_fixed_income::evaluate_campbell_cocco_frm_arm_mortgage_welfare_spread(
            &ql_fixed_income::CampbellCoccoMortgageChoiceSpec {
                inflation_volatility: 0.022 + credit_bump,
                real_rate_volatility: 0.016 + vol * 0.01,
                loan_to_income_ratio: 3.2,
                household_risk_aversion: 3.3,
                labor_income_volatility: 0.080,
                refinancing_cost_fraction: 0.014,
            },
        );
        let cdmw = ql_credit::evaluate_cremers_driessen_maenhout_option_skew_credit_spread(
            &ql_credit::CremersDriessenMaenhoutOptionCreditSpec {
                atm_implied_volatility: vol,
                otm_put_volatility_skew: 0.070 + credit_bump * 2.0,
                market_implied_volatility: 0.18 + vol * 0.2,
                market_put_skew: 0.050,
                firm_leverage: 0.42 + credit_bump,
                jump_risk_premium_multiplier: 2.2,
            },
        );
        let akm = ql_vol::evaluate_ait_sahalia_karaman_mancini_varswap_term_structure(
            &ql_vol::AitSahaliaKaramanManciniVarSwapTermSpec {
                fast_variance_factor: 0.034 + vol * 0.02,
                slow_variance_factor: 0.042,
                risk_neutral_jump_variance: 0.013 + credit_bump,
                fast_mean_reversion_q: 4.6,
                slow_mean_reversion_q: 0.52,
                maturity_years: 0.45,
            },
        );
        let egj = ql_xva::evaluate_elliott_golub_jackson_cross_holdings_cascade_xva(
            &ql_xva::ElliottGolubJacksonCrossHoldingsXvaSpec {
                integration_depth_c: 0.55,
                diversification_breadth_d: 4.2,
                failure_cost_fraction: 0.26,
                asset_shock_to_threshold_ratio: 1.10 + credit_bump * 10.0,
                standalone_cva_bps: 36.0 + credit_bump * 300.0,
            },
        );
        let bcss =
            ql_commodities::evaluate_bessembinder_coughenour_seguin_smoller_futures_mean_reversion(
                &ql_commodities::BessembinderFuturesMeanReversionSpec {
                    spot_price: 76.0,
                    long_run_marginal_cost: 67.0,
                    mean_reversion_speed: 0.58,
                    spot_volatility: 0.30 + vol * 0.1,
                    maturity_years: 1.4,
                },
            );
        let jurek = ql_fx::evaluate_jurek_crash_neutral_delta_hedged_fx_carry(
            &ql_fx::JurekCrashNeutralFxCarrySpec {
                interest_rate_differential_bps: 400.0 + rate * 200.0,
                expected_depreciation_bps: 80.0,
                risk_reversal_25d_vol: 0.030 + credit_bump,
                otm_put_crash_cost_bps: 90.0 + credit_bump * 400.0,
                put_option_abs_delta: 0.09,
            },
        );
        let gs = ql_exotics::evaluate_gerber_shiu_discounted_penalty_perpetual_lookback(
            &ql_exotics::GerberShiuDiscountedPenaltyLookbackSpec {
                initial_log_surplus: 0.20,
                discount_force_delta: rate.max(0.01),
                drift_mu: 0.028,
                volatility_sigma: vol,
                downward_jump_decay_eta: 4.3,
                deficit_penalty_weight: 0.60,
            },
        );
        let cr = ql_portfolio::evaluate_chamberlain_rothschild_approximate_factor_eigenvalue_bound(
            &ql_portfolio::ChamberlainRothschildApproximateFactorSpec {
                cross_sectional_assets_n: 240.0,
                factor_loading_second_moment: 0.030 + vol * 0.01,
                idiosyncratic_variance_mean: 0.042,
                idiosyncratic_spillover_intensity: 0.16 + credit_bump * 2.0,
                factor_risk_price_norm: 0.40,
            },
        );
        let ss = ql_portfolio::evaluate_schied_schoneborn_cara_illiquid_liquidation(
            &ql_portfolio::SchiedSchonebornCaraLiquidationSpec {
                initial_inventory: 115.0,
                cara_risk_aversion: 0.016,
                asset_volatility: 1.40 + vol,
                temporary_impact_eta: 0.080 + credit_bump,
                permanent_impact_gamma: 0.011,
                horizon_time: 0.95,
            },
        );
        let pv = ql_dml::evaluate_podolskij_vetter_modulated_bipower_variation(
            &ql_dml::PodolskijVetterModulatedBipowerSpec {
                raw_preaveraged_bipower: 0.00022 + vol * 1e-4,
                microstructure_noise_variance: 4.2e-8,
                sample_size_n: 6200.0,
                block_tuning_theta: 0.62,
                integrated_quarticity: 3.0e-8,
            },
        );
        let croce = ql_models::evaluate_croce_long_run_productivity_rd_q_theory_sdf(
            &ql_models::CroceLongRunProductivityQTheorySpec {
                risk_aversion_gamma: 9.5 + vol,
                eis_psi: 1.7,
                long_run_productivity_vol: 0.0080,
                short_run_productivity_vol: 0.020,
                capital_adjustment_curvature: 7.0,
            },
        );
        bdfs.model_zero_yield_bps * 0.01
            + cc.arm_over_frm_welfare_spread_bps * 0.01
            + cdmw.total_option_implied_spread_bps * 0.01
            + akm.term_variance_risk_premium
            + egj.total_cross_holdings_xva_bps * 0.01
            + bcss.model_futures_price * 0.01
            + jurek.crash_neutral_carry_return_bps * 0.01
            + gs.gerber_shiu_penalty_value
            + cr.dominant_pervasive_eigenvalue * 0.01
            + ss.certainty_equivalent_shortfall * 0.001
            + pv.annualized_mbv_volatility
            + croce.production_equity_premium_bps * 0.01
    }

    pub fn balduzzi_das_foresi_sundaram_central_tendency_campbell_cocco_mortgage_choice_cremers_driessen_maenhout_option_credit_ait_sahalia_karaman_mancini_varswap_term_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::balduzzi_das_foresi_sundaram_central_tendency_campbell_cocco_mortgage_choice_cremers_driessen_maenhout_option_credit_ait_sahalia_karaman_mancini_varswap_term_live_metric_from_market)
    }

    pub fn bekaert_cho_moreno_new_keynesian_yield_stanton_heterogeneous_mbs_burnout_friewald_jankowitsch_subrahmanyam_bond_illiquidity_santa_clara_yan_jump_intensity_rp_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
        let bcm = ql_curves::evaluate_bekaert_cho_moreno_new_keynesian_inflation_target_yield(
            &ql_curves::BekaertChoMorenoNewKeynesianYieldSpec {
                shifting_inflation_target: 0.022 + credit_bump,
                inflation_gap: 0.006,
                output_gap: 0.009,
                policy_rate_smoothing_rho: 0.75,
                target_persistence_phi: 0.980,
                maturity_years: 9.0,
            },
        );
        let stanton = ql_fixed_income::evaluate_stanton_heterogeneous_transaction_cost_mbs_burnout(
            &ql_fixed_income::StantonHeterogeneousMbsBurnoutSpec {
                refinancing_rate_incentive: 0.013 + rate * 0.1,
                mean_transaction_cost: 0.030,
                transaction_cost_dispersion: 0.016 + vol * 0.01,
                decision_arrival_intensity: 0.64,
                cumulative_burnout_exposure: 0.80,
                exogenous_turnover_hazard: 0.050,
            },
        );
        let fjs = ql_credit::evaluate_friewald_jankowitsch_subrahmanyam_crisis_bond_illiquidity(
            &ql_credit::FriewaldJankowitschSubrahmanyamIlliquiditySpec {
                cds_spread_bps: 155.0 + credit_bump * 2000.0,
                roll_effective_spread_bps: 58.0,
                imputed_roundtrip_cost_bps: 44.0,
                amihud_price_impact: 0.35,
                crisis_regime_multiplier: 1.65 + credit_bump * 10.0,
                speculative_grade_intensity: 0.42,
            },
        );
        let scy = ql_vol::evaluate_santa_clara_yan_option_implied_jump_intensity_rp(
            &ql_vol::SantaClaraYanJumpIntensityRpSpec {
                diffusive_variance: 0.025 + vol * 0.02,
                jump_arrival_intensity: 0.80 + credit_bump * 5.0,
                mean_log_jump_size: -0.090,
                jump_size_volatility: 0.060,
                risk_aversion_gamma: 3.6,
            },
        );
        let dsv = ql_xva::evaluate_duffie_scheicher_vuillemey_ccp_collateral_demand(
            &ql_xva::DuffieScheicherVuillemeyCollateralDemandSpec {
                gross_bilateral_exposure_vol: 140.0 + vol * 20.0,
                dealer_network_count: 13.0,
                central_clearing_share: 0.65,
                cross_asset_netting_correlation: 0.32,
                collateral_funding_spread_bps: 40.0 + credit_bump * 200.0,
            },
        );
        let pindyck = ql_commodities::evaluate_pindyck_inventory_convenience_yield_equilibrium(
            &ql_commodities::PindyckInventoryConvenienceYieldSpec {
                normalized_inventory_level: 0.78,
                spot_price_volatility: 0.32 + vol * 0.1,
                carrying_cost_rate: 0.064 + rate * 0.2,
                net_demand_shock: 0.080,
                inventory_convexity_exponent: 2.1,
            },
        );
        let engel = ql_fx::evaluate_engel_interest_rate_fx_level_risk_premium_reversal(
            &ql_fx::EngelFxLevelRiskPremiumReversalSpec {
                real_rate_differential_bps: 170.0 + rate * 200.0,
                short_run_liquidity_shock: 0.42 + credit_bump * 2.0,
                rate_differential_persistence: 0.84,
                reversal_decay_speed: 0.30,
                horizon_years: 3.8,
            },
        );
        let peskir = ql_exotics::evaluate_peskir_maximum_process_free_boundary_lookback(
            &ql_exotics::PeskirMaximumProcessLookbackSpec {
                spot_price: m.eq_spot.max(10.0),
                running_maximum: (m.eq_spot * 1.12).max(12.0),
                risk_free_rate: rate.max(0.01),
                dividend_yield: 0.022,
                volatility: vol,
            },
        );
        let ps = ql_portfolio::evaluate_pastor_stambaugh_model_mispricing_bayesian_allocation(
            &ql_portfolio::PastorStambaughModelMispricingSpec {
                sample_ols_alpha: 0.035,
                residual_volatility: 0.140 + vol * 0.05,
                prior_mispricing_uncertainty: 0.020 + credit_bump,
                sample_years: 24.0,
                benchmark_squared_sharpe: 0.26,
                risk_aversion_gamma: 3.0,
            },
        );
        let fk = ql_portfolio::evaluate_follmer_knispel_coherent_entropic_ambiguity_risk(
            &ql_portfolio::FollmerKnispelCoherentEntropicRiskSpec {
                baseline_expected_gain: 8.0,
                baseline_volatility: 15.5 + vol * 5.0,
                entropic_theta: 0.13,
                drift_ambiguity_radius: 2.2 + credit_bump * 10.0,
                variance_ambiguity_spread: 0.32,
            },
        );
        let asx = ql_dml::evaluate_ait_sahalia_xiu_high_frequency_pca_factor_variation(
            &ql_dml::AitSahaliaXiuHighFrequencyPcaSpec {
                total_realized_dominant_eigenvalue: 0.046 + vol * 0.02,
                truncated_continuous_eigenvalue: 0.032,
                asset_dimension_p: 96.0,
                intraday_sample_size_n: 380.0,
                idiosyncratic_continuous_trace: 0.017,
            },
        );
        let gpy = ql_models::evaluate_garleanu_panageas_yu_embodied_technology_displacement_sdf(
            &ql_models::GarleanuPanageasYuDisplacementSdfSpec {
                frontier_innovation_intensity: 0.17,
                displacement_erosion_rate: 0.13 + credit_bump,
                cohort_turnover_rate: 0.042,
                risk_aversion_gamma: 6.2 + vol,
                growth_option_firm_share: 0.60,
            },
        );
        bcm.model_zero_yield_bps * 0.01
            + stanton.conditional_prepayment_rate
            + fjs.total_corporate_yield_spread_bps * 0.01
            + scy.total_ex_ante_equity_premium_bps * 0.01
            + dsv.clearing_adjusted_mva_bps * 0.01
            + pindyck.equilibrium_backwardation_bps * 0.01
            + engel.real_fx_level_excess_strength_bps * 0.01
            + peskir.maximum_process_option_value * 0.01
            + ps.dogmatic_belief_ce_loss_bps * 0.01
            + fk.ambiguity_adjusted_entropic_risk * 0.01
            + asx.continuous_factor_explained_share
            + gpy.displacement_value_spread_bps * 0.01
    }

    pub fn bekaert_cho_moreno_new_keynesian_yield_stanton_heterogeneous_mbs_burnout_friewald_jankowitsch_subrahmanyam_bond_illiquidity_santa_clara_yan_jump_intensity_rp_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::bekaert_cho_moreno_new_keynesian_yield_stanton_heterogeneous_mbs_burnout_friewald_jankowitsch_subrahmanyam_bond_illiquidity_santa_clara_yan_jump_intensity_rp_live_metric_from_market)
    }

    pub fn bauer_hamilton_robust_bond_premia_lou_yan_zhang_treasury_auction_concession_giesecke_incomplete_info_cdo_todorov_jump_variance_risk_premium_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
        let bh = ql_curves::evaluate_bauer_hamilton_robust_spanning_bond_risk_premia(
            &ql_curves::BauerHamiltonRobustSpanningBondRiskPremiaConfig {
                yield_pc1_level: 0.040 + rate * 0.1,
                yield_pc2_slope: 0.016 + credit_bump * 0.5,
                yield_pc3_curvature: -0.003,
                macro_predictor_z: 0.60 + credit_bump * 2.0,
                pc1_persistence_rho: 0.95,
                sample_months: 240.0,
            },
        );
        let lyz = ql_fixed_income::evaluate_lou_yan_zhang_treasury_auction_supply_concession(
            &ql_fixed_income::LouYanZhangTreasuryAuctionSupplyConcessionConfig {
                auction_supply_shock_ratio: 1.30 + credit_bump * 4.0,
                dealer_risk_aversion: 3.1,
                capital_mobility_speed: 1.35,
                treasury_yield_volatility: 0.0082 + vol * 0.002,
                modified_duration_years: 8.2,
            },
        );
        let g_cdo = ql_credit::evaluate_giesecke_incomplete_information_correlated_default_cdo(
            &ql_credit::GieseckeIncompleteInformationCorrelatedDefaultCdoConfig {
                asset_volatility: 0.23 + vol * 0.05,
                random_barrier_rate_lambda: 1.75 + credit_bump * 10.0,
                observed_running_min_drawdown: -0.17,
                barrier_frailty_clayton_theta: 0.62,
                horizon_years: 1.0,
            },
        );
        let tod = ql_vol::evaluate_todorov_jump_driven_variance_risk_premium(
            &ql_vol::TodorovJumpDrivenVarianceRiskPremiumConfig {
                continuous_spot_variance: 0.021 + vol * 0.02,
                jump_intensity_state: 2.3 + credit_bump * 15.0,
                physical_mean_squared_jump: 0.0042,
                jump_fear_pricing_tilt: 0.82,
                jump_intensity_mean_reversion: 3.1,
                continuous_vrp_wedge: 0.26,
            },
        );
        let js = ql_xva::evaluate_johannes_sundaresan_costly_collateral_swap_basis(
            &ql_xva::JohannesSundaresanCostlyCollateralSwapBasisConfig {
                treasury_risk_free_rate: rate,
                collateral_opportunity_cost_spread: 0.0031 + credit_bump * 0.5,
                uncollateralized_bilateral_default_spread: 0.0017,
                swap_rate_volatility: 0.0092,
                collateral_swap_correlation: 0.40,
            },
        );
        let hir = ql_commodities::evaluate_hirshleifer_residual_risk_commodity_futures_equilibrium(
            &ql_commodities::HirshleiferResidualRiskCommodityFuturesEquilibriumConfig {
                expected_spot_price: 80.0,
                systematic_market_risk_premium: 0.024,
                net_producer_hedging_imbalance: 1.55 + credit_bump * 5.0,
                residual_idiosyncratic_variance: 0.062 + vol * 0.02,
                speculator_participation_cost: 0.017,
                speculator_risk_aversion: 2.1,
            },
        );
        let eng = ql_fx::evaluate_engel_short_long_run_real_exchange_rate_puzzle(
            &ql_fx::EngelShortLongRunRealExchangeRatePuzzleConfig {
                real_interest_rate_differential: 0.024 + rate * 0.1,
                interest_differential_persistence: 0.83,
                short_run_liquidity_risk_sensitivity: 0.70 + credit_bump * 5.0,
                risk_premium_reversal_decay: 0.36,
                real_rate_shock_variance: 0.0011,
            },
        );
        let bd_max = ql_exotics::evaluate_broadie_detemple_multi_asset_american_max_option(
            &ql_exotics::BroadieDetempleMultiAssetAmericanMaxOptionConfig {
                spot_asset_1: m.eq_spot.max(10.0),
                spot_asset_2: (m.eq_spot * 0.96).max(9.5),
                strike_price: (m.eq_spot * 0.98).max(9.8),
                risk_free_rate: rate.max(0.01),
                dividend_yield: 0.038,
                asset_volatility: vol,
                asset_correlation: 0.28,
                maturity_years: 1.0,
            },
        );
        let dmrs = ql_portfolio::evaluate_daniel_mota_rottke_santos_characteristic_hedged_factors(
            &ql_portfolio::DanielMotaRottkeSantosCharacteristicHedgedFactorsConfig {
                raw_characteristic_factor_return: 0.046,
                raw_characteristic_factor_variance: 0.014 + vol * 0.01,
                unpriced_hedge_portfolio_variance: 0.0082,
                factor_hedge_covariance: 0.0064,
                hedge_portfolio_expected_return: 0.0018,
            },
        );
        let bp_pred = ql_portfolio::evaluate_brunnermeier_pedersen_predatory_trading_execution(
            &ql_portfolio::BrunnermeierPedersenPredatoryTradingExecutionConfig {
                distressed_liquidation_size: 11.5 + credit_bump * 50.0,
                permanent_impact_lambda: 0.043,
                temporary_friction_eta: 0.011,
                arbitrageur_holding_cost: 0.14,
                number_of_predators: 2.0,
            },
        );
        let blt = ql_dml::evaluate_bollerslev_li_todorov_continuous_discontinuous_beta(
            &ql_dml::BollerslevLiTodorovContinuousDiscontinuousBetaConfig {
                truncated_continuous_covariation: 0.0175,
                truncated_continuous_market_variation: 0.0195,
                intraday_jump_covariation: 0.0105 + credit_bump * 0.1,
                intraday_market_jump_variation: 0.0072,
                continuous_beta_risk_price: 0.034,
                discontinuous_jump_beta_risk_price: 0.080,
            },
        );
        let gkp = ql_models::evaluate_garleanu_kogan_panageas_displacement_risk_sdf(
            &ql_models::GarleanuKoganPanageasDisplacementRiskSdfConfig {
                relative_risk_aversion: 4.3,
                cohort_arrival_rate_nu: 0.043,
                embodied_innovation_volatility: 0.155 + vol * 0.02,
                neutral_productivity_volatility: 0.034,
                growth_option_share: 0.53,
            },
        );
        bh.ten_year_robust_bias_corrected_return
            + lyz.auction_cycle_round_trip_return_bps * 0.01
            + g_cdo.short_maturity_incomplete_info_spread_bps * 0.01
            + tod.jump_component_vrp
            + js.ten_year_collateral_swap_spread_bps * 0.01
            + hir.one_year_equilibrium_futures_price * 0.01
            + eng.engel_horizon_sign_reversal_wedge * 0.1
            + bd_max.american_max_call_value * 0.01
            + dmrs.characteristic_hedged_sharpe_ratio * 0.1
            + bp_pred.predatory_distressed_liquidation_cost * 0.01
            + blt.total_two_beta_expected_return
            + gkp.displacement_value_minus_growth_spread
    }

    pub fn bauer_hamilton_robust_bond_premia_lou_yan_zhang_treasury_auction_concession_giesecke_incomplete_info_cdo_todorov_jump_variance_risk_premium_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::bauer_hamilton_robust_bond_premia_lou_yan_zhang_treasury_auction_concession_giesecke_incomplete_info_cdo_todorov_jump_variance_risk_premium_live_metric_from_market)
    }

    pub fn crump_eusepi_moench_survey_term_structure_chernov_dunn_longstaff_macro_prepayment_mbs_benzoni_collin_dufresne_goldstein_helwege_fragile_beliefs_buraschi_jackwerth_option_smile_spanning_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
        let cem = ql_curves::evaluate_crump_eusepi_moench_survey_anchored_term_structure(
            &ql_curves::CrumpEusepiMoenchSurveyAnchoredTermStructureConfig {
                survey_long_run_inflation_endpoint: 0.021 + rate * 0.05,
                survey_long_run_real_rate_endpoint: 0.010,
                cyclical_short_rate_gap: -0.007 + credit_bump * 0.5,
                cyclical_gap_mean_reversion: 0.40,
                survey_inflation_disagreement_vol: 0.013 + vol * 0.01,
            },
        );
        let cdl = ql_fixed_income::evaluate_chernov_dunn_longstaff_macro_prepayment_mbs(
            &ql_fixed_income::ChernovDunnLongstaffMacroPrepaymentMbsConfig {
                mortgage_coupon_rate: 0.058,
                refinancing_mortgage_rate: 0.046 + rate * 0.2,
                macro_housing_turnover_factor: 1.10,
                prepayment_risk_premium_lambda: 0.30 + credit_bump * 2.0,
                maturity_years: 12.0,
            },
        );
        let bcdgh =
            ql_credit::evaluate_benzoni_collin_dufresne_goldstein_helwege_fragile_beliefs_credit(
                &ql_credit::BenzoniCollinDufresneGoldsteinHelwegeFragileBeliefsConfig {
                    prior_bad_regime_probability: 0.11 + credit_bump * 2.0,
                    good_regime_hazard_lambda: 0.0075,
                    bad_regime_hazard_lambda: 0.062,
                    ambiguity_aversion_theta: 8.0,
                    loss_given_default: 0.58,
                },
            );
        let bj = ql_vol::evaluate_buraschi_jackwerth_option_smile_spanning_test(
            &ql_vol::BuraschiJackwerthOptionSmileSpanningTestConfig {
                atm_implied_volatility: 0.17 + vol * 0.1,
                spanned_local_vol_skew_slope: 0.20,
                unspanned_stochastic_vol_factor: 0.42 + credit_bump * 5.0,
                unspanned_smile_risk_price: 0.60,
                maturity_years: 0.25,
            },
        );
        let bhh = ql_xva::evaluate_biais_heider_hoerova_margin_incentive_xva(
            &ql_xva::BiaisHeiderHoerovaMarginIncentiveXvaConfig {
                moral_hazard_private_benefit: 1.7 + credit_bump * 10.0,
                risk_prevention_probability_gain: 0.115,
                default_state_derivative_exposure: 26.0,
                segregated_margin_opportunity_cost: 0.033 + rate * 0.1,
                counterparty_pledgeable_assets: 48.0,
            },
        );
        let kly = ql_commodities::evaluate_kogan_livdan_yaron_investment_constraint_oil_futures(
            &ql_commodities::KoganLivdanYaronInvestmentConstraintOilFuturesConfig {
                log_futures_basis_slope: -0.085 - credit_bump * 2.0,
                neutral_basis_center: 0.0,
                unconstrained_trough_volatility: 0.21,
                constraint_volatility_curvature: 1.40,
                demand_shock_persistence: 0.86,
            },
        );
        let jt = ql_fx::evaluate_jorda_taylor_feer_conditioned_fx_carry(
            &ql_fx::JordaTaylorFeerConditionedFxCarryConfig {
                nominal_interest_carry_spread: 0.040 + rate * 0.1,
                feer_real_overvaluation_gap: 0.13,
                feer_error_correction_speed: 0.36,
                fundamental_equilibrium_drift: 0.004,
                fx_return_volatility: 0.10 + vol * 0.05,
            },
        );
        let gob = ql_exotics::evaluate_gobet_killed_diffusion_barrier_bias_correction(
            &ql_exotics::GobetKilledDiffusionBarrierBiasCorrectionConfig {
                spot_price: m.eq_spot.max(10.0),
                upper_knockout_barrier: (m.eq_spot * 1.15).max(12.0),
                strike_price: (m.eq_spot * 0.98).max(9.5),
                boundary_local_volatility: vol,
                risk_free_rate: rate.max(0.01),
                maturity_years: 0.5,
                euler_time_steps: 50.0,
            },
        );
        let bl_tc =
            ql_portfolio::evaluate_balduzzi_lynch_predictability_transaction_cost_allocation(
                &ql_portfolio::BalduzziLynchPredictabilityTransactionCostAllocationConfig {
                    unconditional_excess_return: 0.058,
                    dividend_yield_predictor_state: 0.70 + credit_bump * 5.0,
                    predictor_return_loading: 0.022,
                    return_volatility: 0.155 + vol * 0.05,
                    proportional_transaction_cost: 0.0045,
                    relative_risk_aversion: 3.8,
                },
            );
        let fh = ql_portfolio::evaluate_foster_hart_operational_no_bankruptcy_riskiness(
            &ql_portfolio::FosterHartOperationalNoBankruptcyRiskinessConfig {
                upside_gain_amount: 136.0,
                upside_probability: 0.58,
                moderate_loss_amount: 43.0 + credit_bump * 100.0,
                moderate_loss_probability: 0.24,
                maximum_loss_amount: 98.0,
            },
        );
        let kl = ql_dml::evaluate_kalnina_linton_endogenous_diurnal_noise_tsrv(
            &ql_dml::KalninaLintonEndogenousDiurnalNoiseTsrvConfig {
                subsampled_slow_grid_rv: 0.00026 + credit_bump * 0.005,
                full_fast_grid_rv: 0.00140,
                endogenous_noise_correlation: -0.21,
                diurnal_noise_variance: 0.000016,
                sample_size_n: 4600.0,
                subgrid_exponent_delta: 0.71,
            },
        );
        let blb = ql_models::evaluate_belo_lin_bazdresch_labor_hiring_investment_sdf(
            &ql_models::BeloLinBazdreschLaborHiringInvestmentSdfConfig {
                net_labor_hiring_rate: 0.075,
                capital_investment_rate: 0.115,
                labor_adjustment_convexity: 2.7,
                capital_adjustment_convexity: 3.3,
                labor_operating_leverage: 0.43 + credit_bump * 2.0,
                productivity_risk_price: 0.092,
            },
        );
        (cem.ten_year_subjective_rate_expectation + cem.ten_year_survey_term_premium)
            + cdl.macro_kernel_mbs_price * 0.01
            + bcdgh.five_year_post_contagion_cds_spread_bps * 0.01
            + bj.gmm_spanning_rejection_j_stat * 0.01
            + bhh.incentive_compatible_margin_threshold * 0.01
            + kly.current_v_shaped_futures_volatility
            + jt.feer_conditioned_sharpe_ratio * 0.1
            + gob.uncorrected_euler_price * 0.1
            + bl_tc.ignoring_predictability_utility_cost_bps * 0.01
            + fh.foster_hart_critical_wealth_riskiness * 0.01
            + kl.kalnina_linton_robust_tsrv * 100.0
            + (blb.expected_equity_return + blb.low_minus_high_hiring_return_spread)
    }

    pub fn crump_eusepi_moench_survey_term_structure_chernov_dunn_longstaff_macro_prepayment_mbs_benzoni_collin_dufresne_goldstein_helwege_fragile_beliefs_buraschi_jackwerth_option_smile_spanning_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::crump_eusepi_moench_survey_term_structure_chernov_dunn_longstaff_macro_prepayment_mbs_benzoni_collin_dufresne_goldstein_helwege_fragile_beliefs_buraschi_jackwerth_option_smile_spanning_live_metric_from_market)
    }

    pub fn hordahl_tristani_vestin_macro_yield_schwartz_torous_proportional_hazards_mbs_duffie_pedersen_singleton_sovereign_spread_dumas_fleming_whaley_implied_vol_function_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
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
        self.eval_live_metric(Self::hordahl_tristani_vestin_macro_yield_schwartz_torous_proportional_hazards_mbs_duffie_pedersen_singleton_sovereign_spread_dumas_fleming_whaley_implied_vol_function_live_metric_from_market)
    }

    pub fn diebold_rudebusch_aruoba_macro_yield_kau_keenan_muller_epperson_mortgage_augustin_sovereign_cds_slope_foresi_wu_crashophobia_smirk_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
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
        self.eval_live_metric(Self::diebold_rudebusch_aruoba_macro_yield_kau_keenan_muller_epperson_mortgage_augustin_sovereign_cds_slope_foresi_wu_crashophobia_smirk_live_metric_from_market)
    }

    pub fn joslin_le_singleton_macro_canonical_yield_downing_stanton_wallace_two_factor_mbs_junge_trolle_cds_liquidity_beta_carr_wu_near_term_implied_vol_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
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
        self.eval_live_metric(Self::joslin_le_singleton_macro_canonical_yield_downing_stanton_wallace_two_factor_mbs_junge_trolle_cds_liquidity_beta_carr_wu_near_term_implied_vol_live_metric_from_market)
    }

    pub fn rudebusch_wu_macro_taylor_yield_curve_duarte_mortgage_convexity_hedging_vol_berndt_douglas_duffie_ferguson_cds_risk_premium_alos_leon_vives_short_time_mallavin_skew_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
        let rw = ql_curves::evaluate_rudebusch_wu_macro_taylor_yield_curve(
            &ql_curves::RudebuschWuMacroTaylorYieldSpec {
                perceived_inflation_target_level: rate.max(0.015),
                inflation_gap_deviation: 0.012 + credit_bump * 0.8,
                macroeconomic_output_gap: 0.008 - credit_bump * 0.5,
                policy_rate_smoothing_rho: 0.76,
                cyclical_risk_price_lambda: 0.34,
            },
        );
        let dua = ql_fixed_income::evaluate_duarte_mortgage_convexity_hedging_volatility(
            &ql_fixed_income::DuarteMortgageConvexityVolSpec {
                fundamental_rate_volatility_bps: 85.0 + credit_bump * 600.0,
                aggregate_mbs_negative_convexity: 1.65 + credit_bump * 5.0,
                active_dealer_hedging_share: 0.44,
                dealer_risk_absorption_friction: 0.52 + credit_bump * 2.0,
                refinancing_cusp_distance: 0.35,
            },
        );
        let bddf = ql_credit::evaluate_berndt_douglas_duffie_ferguson_cds_risk_premium(
            &ql_credit::BerndtDouglasDuffieFergusonCdsSpec {
                physical_edf_intensity_bps: 58.0 + credit_bump * 800.0,
                physical_loss_given_default: 0.56,
                diffusive_intensity_risk_multiplier: 1.65,
                jump_at_default_sdf_factor: 1.48 + credit_bump * 4.0,
                credit_cycle_volatility_factor: 0.24,
            },
        );
        let alv = ql_vol::evaluate_alos_leon_vives_short_time_malliavin_skew(
            &ql_vol::AlosLeonVivesShortTimeSkewSpec {
                spot_instantaneous_volatility: vol,
                malliavin_vol_of_vol_rho_nu: -0.58 - credit_bump * 3.0,
                hurst_regularity_exponent: 0.14,
                levy_jump_skew_contribution: -0.18,
                short_maturity_tau: 0.04,
            },
        );
        let dh = ql_xva::evaluate_duffie_huang_asymmetric_defaultable_swap(
            &ql_xva::DuffieHuangAsymmetricSwapSpec {
                default_free_swap_rate_bps: rate.max(0.01) * 10_000.0,
                party_a_credit_spread_bps: 45.0,
                party_b_credit_spread_bps: 165.0 + credit_bump * 1200.0,
                swap_rate_volatility: 0.22 + credit_bump,
                swap_duration_exposure_factor: 0.14,
            },
        );
        let bkmb = ql_commodities::evaluate_benth_kallsen_meyer_brandis_non_gaussian_ou_electricity(
            &ql_commodities::BenthKallsenMeyerBrandisPowerSpec {
                base_load_ou_level: 46.0 + credit_bump * 200.0,
                spike_subordinator_level: 14.0 + credit_bump * 80.0,
                spike_reversion_speed_lambda2: 18.0,
                spike_jump_intensity: 12.0,
                mean_spike_jump_size: 22.0,
            },
        );
        let mns = ql_fx::evaluate_maggiori_neiman_schreger_currency_capital_allocation(
            &ql_fx::MaggioriNeimanSchregerCurrencyAllocSpec {
                investor_home_currency_bias: 0.78 + credit_bump * 2.0,
                issuer_fx_hedging_cost_bps: 65.0 + credit_bump * 400.0,
                global_dollar_portfolio_share: 0.64,
                firm_international_size_factor: 1.45,
                local_currency_yield_spread_bps: 185.0 + credit_bump * 600.0,
            },
        );
        let dgr = ql_exotics::evaluate_di_graziano_rogers_markov_modulated_cliquet(
            &ql_exotics::DiGrazianoRogersMarkovCliquetSpec {
                calm_regime_volatility: 0.15,
                stressed_regime_volatility: vol + 0.15,
                calm_to_stressed_intensity_q12: 0.65 + credit_bump * 4.0,
                stressed_to_calm_intensity_q21: 1.85,
                periodic_cliquet_cap_strike: 0.07,
            },
        );
        let cz = ql_portfolio::evaluate_chopra_ziemba_mean_variance_estimation_sensitivity(
            &ql_portfolio::ChopraZiembaEstimationSensitivitySpec {
                mean_return_error_sigma: 0.024 + credit_bump * 0.3,
                variance_error_sigma: 0.018,
                covariance_error_sigma: 0.015,
                investor_risk_aversion_gamma: 5.0,
                oracle_portfolio_sharpe_ratio: 0.65,
            },
        );
        let bs_var = ql_portfolio::evaluate_basak_shapiro_var_risk_management_horizon(
            &ql_portfolio::BasakShapiroVarRiskManagementSpec {
                unconstrained_merton_weight: 0.62,
                var_constraint_tightness: 0.35 + credit_bump * 2.0,
                var_exception_probability_alpha: 0.025,
                risky_asset_volatility: vol,
                limited_expected_loss_weight: 0.42,
            },
        );
        let ckp = ql_dml::evaluate_christensen_kinnebrock_podolskij_pre_averaging_cov(
            &ql_dml::ChristensenKinnebrockPodolskijPreAvgSpec {
                raw_pre_averaged_covariation: 0.00034 + credit_bump * 0.005,
                microstructure_noise_variance: 0.000045,
                pre_averaging_bandwidth_theta: 0.65,
                refresh_time_sample_count: 1600.0,
                psd_modulation_floor: 0.000018,
            },
        );
        let gou = ql_models::evaluate_gourio_time_varying_disaster_business_cycle_sdf(
            &ql_models::GourioDisasterBusinessCycleSdfConfig {
                disaster_arrival_probability: 0.018 + credit_bump * 0.4,
                disaster_capital_destruction_fraction: 0.32,
                epstein_zin_risk_aversion: 6.5,
                intertemporal_elasticity_psi: 1.8,
                corporate_leverage_ratio: 0.42 + credit_bump * 2.0,
            },
        );
        rw.equilibrium_ten_year_yield_bps * 0.005
            + dua.equilibrium_amplified_rate_vol_bps * 0.01
            + bddf.equilibrium_par_cds_spread_bps * 0.01
            + alv.short_time_otm_put_implied_vol * 5.0
            + dh.defaultable_par_swap_rate_bps * 0.005
            + bkmb.electricity_swap_forward_price * 0.02
            + mns.currency_denomination_yield_wedge_bps * 0.01
            + dgr.markov_modulated_cliquet_price * 0.2
            + cz.net_certainty_equivalent_return_bps * 0.005
            + bs_var.optimal_regulated_risky_weight * 2.0
            + ckp.annualized_pre_averaged_vol_pct * 0.05
            + gou.countercyclical_equity_premium_bps * 0.001
    }

    pub fn rudebusch_wu_macro_taylor_yield_curve_duarte_mortgage_convexity_hedging_vol_berndt_douglas_duffie_ferguson_cds_risk_premium_alos_leon_vives_short_time_mallavin_skew_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::rudebusch_wu_macro_taylor_yield_curve_duarte_mortgage_convexity_hedging_vol_berndt_douglas_duffie_ferguson_cds_risk_premium_alos_leon_vives_short_time_mallavin_skew_live_metric_from_market)
    }

    pub fn kozicki_tinsley_shifting_endpoint_term_structure_badoer_james_long_term_corporate_gap_filling_packer_zhu_cds_restructuring_clause_premium_kaeck_alexander_non_affine_variance_swap_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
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
        self.eval_live_metric(Self::kozicki_tinsley_shifting_endpoint_term_structure_badoer_james_long_term_corporate_gap_filling_packer_zhu_cds_restructuring_clause_premium_kaeck_alexander_non_affine_variance_swap_live_metric_from_market)
    }

    pub fn orphanides_wei_evolving_macro_term_structure_mauer_lewellen_tax_timing_callable_bond_hilscher_pollet_wilson_equity_to_cds_lead_lag_kozhan_neuberger_schneider_skew_risk_premium_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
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
        self.eval_live_metric(Self::orphanides_wei_evolving_macro_term_structure_mauer_lewellen_tax_timing_callable_bond_hilscher_pollet_wilson_equity_to_cds_lead_lag_kozhan_neuberger_schneider_skew_risk_premium_live_metric_from_market)
    }

    pub fn chun_survey_monetary_policy_term_structure_sarkar_callable_bond_refunding_probability_siriwardane_dealer_capital_cds_spread_demeterfi_derman_kamal_zou_varswap_strike_grid_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
        let chun = ql_curves::evaluate_chun_survey_monetary_policy_term_structure(
            &ql_curves::ChunSurveyMonetaryYieldSpec {
                baseline_short_rate: 0.015 + credit_bump * 0.5,
                survey_inflation_forecast: 0.024 + credit_bump * 0.8,
                survey_output_gap_forecast: 0.006,
                survey_fed_funds_forecast: rate.max(0.01),
                taylor_inflation_weight: 1.50,
                taylor_output_gap_weight: 0.50,
                policy_smoothing_inertia: 0.72,
                inflation_mean_reversion: 0.28,
                output_gap_mean_reversion: 0.55,
                policy_mean_reversion: 0.85,
                inflation_risk_price: 1.85 + credit_bump * 10.0,
                inflation_forecast_vol: 0.012,
                maturity: 5.0,
            },
        );
        let sarkar = ql_fixed_income::evaluate_sarkar_callable_bond_refunding_probability(
            &ql_fixed_income::SarkarCallableRefundingSpec {
                spot_short_rate: rate.max(0.01),
                coupon_rate: 0.068,
                call_price: 1.02,
                refunding_cost_rate: 0.012 + credit_bump * 0.2,
                corporate_tax_rate: 0.25,
                rate_drift: -0.015,
                rate_volatility: 0.18 + credit_bump * 1.5,
                bond_maturity: 12.0,
                refunding_horizon: 3.0,
            },
        );
        let siri = ql_credit::evaluate_siriwardane_dealer_capital_cds_spread(
            &ql_credit::SiriwardaneDealerCapitalCdsSpec {
                physical_hazard_rate: 0.018 + credit_bump * 0.8,
                recovery_rate: 0.40,
                net_protection_imbalance_ratio: 0.32 + credit_bump * 3.0,
                dealer_concentration_herfindahl: 0.22,
                dealer_capital_risk_aversion: 1.45,
                seller_capital_contraction_shock: 0.14 + credit_bump * 4.0,
                cds_spread_volatility: 0.42 + credit_bump * 2.0,
                option_strike_spread: 0.014,
                risk_free_rate: rate.max(0.01),
                option_expiry: 0.5,
                cds_tenor: 5.0,
            },
        );
        let ddkz = ql_vol::evaluate_demeterfi_derman_kamal_zou_varswap_strike_grid(
            &ql_vol::DemeterfiDermanVarswapGridSpec {
                forward_price: 100.0,
                atm_volatility: vol,
                linear_skew_slope: 0.45 + credit_bump * 4.0,
                relative_strike_spacing: 0.05,
                lower_cutoff_moneyness: 0.65,
                upper_cutoff_moneyness: 1.40,
                vol_of_vol: 0.55 + credit_bump * 3.0,
                maturity: 0.5,
            },
        );
        let bbm = ql_xva::evaluate_brigo_buescu_morini_closeout_convention_cva(
            &ql_xva::BrigoBuescuMoriniCloseoutSpec {
                risk_free_mtm_value: 0.025,
                exposure_volatility: 0.08 + credit_bump * 0.5,
                counterparty_hazard_rate: 0.028 + credit_bump * 1.2,
                institution_hazard_rate: 0.016 + credit_bump * 0.6,
                counterparty_recovery: 0.40,
                institution_recovery: 0.35,
                risk_free_rate: rate.max(0.01),
                maturity: 5.0,
            },
        );
        let shim = ql_commodities::evaluate_shimko_convenience_yield_spread_option(
            &ql_commodities::ShimkoConvenienceSpreadSpec {
                futures_leg1: 72.0,
                futures_leg2: 78.5 + credit_bump * 40.0,
                spread_strike: 4.0,
                spot_vol1: 0.28,
                spot_vol2: 0.31 + credit_bump * 1.5,
                convenience_vol1: 0.18,
                convenience_vol2: 0.22,
                convenience_mean_reversion: 1.40,
                cross_correlation: 0.82,
                spot_convenience_correlation: 0.45,
                risk_free_rate: rate.max(0.01),
                option_expiry: 0.5,
                remaining_futures_tenor: 0.5,
            },
        );
        let lmw = ql_fx::evaluate_lettau_maggiori_weber_downside_risk_fx_carry(
            &ql_fx::LettauMaggioriWeberDownsideFxSpec {
                interest_rate_differential: 0.052 + credit_bump * 0.5,
                expected_spot_change: -0.008,
                unconditional_market_beta: 0.24,
                conditional_downside_beta: 0.68 + credit_bump * 4.0,
                market_risk_price: 0.045,
                downside_beta_risk_price: 0.072 + credit_bump * 0.8,
                downside_fx_volatility: 0.115 + credit_bump * 0.6,
            },
        );
        let kwy = ql_exotics::evaluate_kwok_wu_yu_external_barrier_option(
            &ql_exotics::KwokWuYuExternalBarrierSpec {
                payoff_spot: 100.0,
                payoff_strike: 100.0,
                barrier_asset_spot: 100.0 - credit_bump * 150.0,
                external_lower_barrier: 82.0,
                payoff_volatility: vol,
                barrier_asset_volatility: 0.25 + credit_bump * 1.5,
                cross_asset_correlation: 0.55,
                risk_free_rate: rate.max(0.01),
                payoff_dividend_yield: 0.015,
                barrier_dividend_yield: 0.01,
                maturity: 1.0,
            },
        );
        let pr = ql_portfolio::evaluate_pflug_romisch_wasserstein_robust_risk(
            &ql_portfolio::PflugRomischWassersteinRiskSpec {
                portfolio_weights: [0.45, 0.35, 0.20],
                asset_expected_returns: [0.08, 0.06, 0.04],
                asset_volatilities: [vol, 0.14 + credit_bump, 0.09],
                equicorrelation: 0.35 + credit_bump * 3.0,
                tail_confidence_alpha: 0.95,
                normal_quantile_z: 1.6448536,
                wasserstein_radius: 0.012 + credit_bump * 0.3,
                dual_norm_regularization: 0.015,
            },
        );
        let hs = ql_portfolio::evaluate_huberman_stanzl_no_price_manipulation_impact(
            &ql_portfolio::HubermanStanzlNoManipulationSpec {
                order_quantity: 10.0,
                permanent_buy_slope: 0.042 + credit_bump * 0.5,
                permanent_sell_slope: 0.040 + credit_bump * 0.4,
                temporary_impact_slope: 0.085 + credit_bump * 0.8,
                volatility: vol,
                risk_aversion: 0.65,
                num_slices: 20.0,
                execution_horizon: 1.0,
            },
        );
        let med = ql_dml::evaluate_meddahi_eigenfunction_realized_volatility_noise(
            &ql_dml::MeddahiEigenfunctionRvSpec {
                mean_variance_a0: 0.04 + credit_bump * 0.4,
                first_eigenfunction_loading_a1: 0.028 + credit_bump * 0.3,
                second_eigenfunction_loading_a2: 0.012,
                eigenfunction_persistence_kappa: 0.14,
                sampling_frequency_m: 78.0,
                horizon_length: 1.0,
            },
        );
        let vbbk = ql_models::evaluate_van_binsbergen_brandt_koijen_short_dividend_strip_sdf(
            &ql_models::VanBinsbergenBrandtKoijenStripSdfConfig {
                index_spot: 1400.0,
                call_option_price: 92.0 - credit_bump * 200.0,
                put_option_price: 78.5 + credit_bump * 300.0,
                option_strike: 1400.0,
                risk_free_rate: rate.max(0.01),
                short_horizon_risk_premium: 0.095 + credit_bump * 1.5,
                long_horizon_risk_premium: 0.055 + credit_bump * 0.5,
                risk_premium_mean_reversion: 0.45,
                expected_dividend_growth: 0.022,
                strip_maturity: 1.5,
            },
        );
        chun.fitted_bond_yield_bps * 0.03
            + sarkar.callable_bond_fair_value_pct * 0.08
            + siri.payer_cds_option_value_bps * 0.12
            + ddkz.convexity_adjusted_vol_swap_pct * 0.35
            + bbm.replacement_closeout_bcva_bps * 0.08
            + shim.spread_call_option_price * 0.50
            + lmw.carry_to_downside_vol_ratio * 2.50
            + kwy.external_down_and_out_call_price * 0.40
            + pr.distributionally_robust_avar * 4.00
            + hs.manipulation_free_execution_cost * 0.80
            + med.optimal_iv_forecast_beta * 3.00
            + vbbk.implied_strip_yield_bps * 0.02
    }

    pub fn chun_survey_monetary_policy_term_structure_sarkar_callable_bond_refunding_probability_siriwardane_dealer_capital_cds_spread_demeterfi_derman_kamal_zou_varswap_strike_grid_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::chun_survey_monetary_policy_term_structure_sarkar_callable_bond_refunding_probability_siriwardane_dealer_capital_cds_spread_demeterfi_derman_kamal_zou_varswap_strike_grid_live_metric_from_market)
    }

    pub fn smith_taylor_policy_rule_term_structure_narayanan_lim_zero_coupon_call_provision_cao_yu_zhong_option_implied_cds_spread_little_pant_discrete_dividend_varswap_pde_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
        let st = ql_curves::evaluate_smith_taylor_policy_rule_term_structure(
            &ql_curves::SmithTaylorPolicyRuleYieldSpec {
                current_inflation: 0.028 + credit_bump * 0.8,
                current_output_gap: 0.008 - credit_bump * 0.4,
                policy_inflation_response: 1.65,
                policy_output_response: 0.55,
                macro_transmission_sensitivity: 0.35,
                baseline_inflation_persistence: 0.82,
                inflation_risk_price: 1.40 + credit_bump * 4.0,
                inflation_shock_vol: 0.014,
                maturity_years: 5.0,
            },
        );
        let nl = ql_fixed_income::evaluate_narayanan_lim_zero_coupon_call_provision(
            &ql_fixed_income::NarayananLimZeroCallableSpec {
                firm_asset_value: 145.0 - credit_bump * 300.0,
                bond_face_value: 100.0,
                call_redemption_price: 82.0,
                asset_volatility: 0.26 + credit_bump * 1.5,
                risk_free_rate: rate.max(0.01),
                rate_volatility: 0.018,
                agency_growth_benefit: 0.08,
                call_horizon_years: 3.0,
                maturity_years: 8.0,
            },
        );
        let cyz = ql_credit::evaluate_cao_yu_zhong_option_implied_cds_spread(
            &ql_credit::CaoYuZhongOptionImpliedCdsSpec {
                option_implied_atm_vol: 0.34 + credit_bump * 2.5,
                historical_realized_vol: 0.26 + credit_bump * 1.0,
                option_implied_put_skew: 0.08 + credit_bump * 1.5,
                firm_leverage_ratio: 0.48 + credit_bump * 2.0,
                loss_given_default: 0.60,
                cds_tenor_years: 5.0,
            },
        );
        let lp = ql_vol::evaluate_little_pant_discrete_dividend_varswap_pde(
            &ql_vol::LittlePantDiscreteDivVarswapSpec {
                spot_price: 100.0 - credit_bump * 200.0,
                diffusive_volatility: vol,
                discrete_cash_dividend: 3.5,
                ex_dividend_time: 0.25,
                risk_free_rate: rate.max(0.01),
                maturity_years: 0.5,
            },
        );
        let pz = ql_xva::evaluate_pykhtin_zhu_mpor_threshold_exposure_cva(
            &ql_xva::PykhtinZhuMporCvaSpec {
                portfolio_volatility: 0.12 + credit_bump * 0.8,
                collateral_threshold: 0.015,
                minimum_transfer_amount: 0.003,
                margin_period_of_risk_years: 0.04,
                counterparty_hazard_rate: 0.025 + credit_bump * 1.5,
                loss_given_default: 0.60,
                maturity_years: 5.0,
            },
        );
        let av = ql_commodities::evaluate_alexander_venkatramanan_compound_exchange_spread(
            &ql_commodities::AlexanderVenkatramananSpreadSpec {
                forward_asset1: 95.0,
                forward_asset2: 84.0,
                spread_strike: 8.0,
                volatility_asset1: 0.29 + credit_bump * 1.5,
                volatility_asset2: 0.25 + credit_bump * 1.2,
                correlation: 0.78,
                risk_free_rate: rate.max(0.01),
                maturity_years: 0.75,
            },
        );
        let cc = ql_fx::evaluate_campa_chang_target_zone_credibility_option(
            &ql_fx::CampaChangTargetZoneSpec {
                forward_exchange_rate: 1.12 + credit_bump * 0.5,
                upper_band_ceiling: 1.15,
                observed_outside_band_call: 0.018 + credit_bump * 0.4,
                outside_band_strike: 1.16,
                conditional_realignment_jump: 0.12 + credit_bump * 0.8,
                domestic_rate: rate.max(0.01),
                maturity_years: 0.5,
            },
        );
        let hkr = ql_exotics::evaluate_he_keirstead_rebholz_double_lookback_barrier(
            &ql_exotics::HeKeirsteadRebholzLookbackSpec {
                spot_price: 100.0,
                current_running_max: 106.0 + credit_bump * 150.0,
                current_running_min: 94.0 - credit_bump * 150.0,
                volatility: vol,
                risk_free_rate: rate.max(0.01),
                dividend_yield: 0.015,
                maturity_years: 1.0,
            },
        );
        let kus = ql_portfolio::evaluate_kusuoka_spectral_law_invariant_coherent_risk(
            &ql_portfolio::KusuokaSpectralRiskSpec {
                portfolio_expected_return: 0.065 - credit_bump * 0.5,
                portfolio_volatility: 0.16 + credit_bump * 1.2,
                portfolio_skewness: -0.45 - credit_bump * 4.0,
                weight_alpha_90: 0.25,
                weight_alpha_975: 0.45,
            },
        );
        let gh = ql_portfolio::evaluate_glosten_harris_asymmetric_spread_decomposition(
            &ql_portfolio::GlostenHarrisSpreadSpec {
                fixed_transitory_cost_c0: 0.035,
                size_transitory_slope_c1: 0.002,
                fixed_adverse_selection_z0: 0.015 + credit_bump * 0.3,
                size_adverse_selection_slope_z1: 0.006 + credit_bump * 0.1,
                trade_volume_lots: 10.0,
            },
        );
        let jpv = ql_dml::evaluate_jacod_podolskij_vetter_noisy_quadratic_variation(
            &ql_dml::JacodPodolskijVetterQvSpec {
                volatility_level: vol,
                noise_std_omega: 0.015 + credit_bump * 0.2,
                preaveraging_window_theta: 0.45,
                sample_size_n: 4000.0,
            },
        );
        let ver = ql_models::evaluate_veronesi_bayesian_regime_learning_sdf(
            &ql_models::VeronesiBayesianLearningSdfConfig {
                high_growth_posterior_prob: 0.78 - credit_bump * 3.0,
                high_state_growth_rate: 0.045,
                low_state_growth_rate: -0.010,
                dividend_signal_volatility: 0.035 + credit_bump * 0.4,
                regime_switching_intensity: 0.20,
                investor_risk_aversion: 4.5 + credit_bump * 15.0,
            },
        );
        st.policy_rule_bond_yield_bps * 0.05
            + nl.callable_zero_bond_value * 0.15
            + cyz.total_option_implied_cds_spread_bps * 0.04
            + lp.fair_volatility_strike_pct * 0.30
            + pz.collateralized_cva_bps * 0.15
            + av.spread_call_price * 0.50
            + cc.realignment_forward_premium_bps * 0.04
            + hkr.double_lookback_range_price * 0.25
            + kus.kusuoka_spectral_risk * 6.00
            + gh.total_effective_spread * 8.00
            + jpv.finite_sample_standard_error * 25.0
            + ver.learning_induced_equity_premium_bps * 0.03
    }

    pub fn smith_taylor_policy_rule_term_structure_narayanan_lim_zero_coupon_call_provision_cao_yu_zhong_option_implied_cds_spread_little_pant_discrete_dividend_varswap_pde_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::smith_taylor_policy_rule_term_structure_narayanan_lim_zero_coupon_call_provision_cao_yu_zhong_option_implied_cds_spread_little_pant_discrete_dividend_varswap_pde_live_metric_from_market)
    }

    pub fn gallmeyer_hollifield_zin_taylor_rule_term_structure_ho_singer_sinking_fund_delivery_option_tang_yan_liquidity_characteristics_cds_spread_neuberger_log_contract_realized_variance_aggregation_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
        let ghz = ql_curves::evaluate_gallmeyer_hollifield_zin_taylor_rule_term_structure(
            &ql_curves::GallmeyerHollifieldZinRuleSpec {
                real_short_rate: 0.018 + credit_bump * 0.5,
                expected_inflation: 0.025 + credit_bump * 0.8,
                interest_rate_smoothing: 0.72,
                inflation_reaction_coeff: 1.55,
                real_rate_risk_price: 0.35,
                inflation_risk_price: 1.25 + credit_bump * 4.0,
                inflation_volatility: 0.014,
                maturity_years: 5.0,
            },
        );
        let hs = ql_fixed_income::evaluate_ho_singer_sinking_fund_delivery_option(
            &ql_fixed_income::HoSingerSinkingFundSpec {
                straight_bond_market_price: 96.0 - credit_bump * 200.0,
                sinking_fund_call_price: 100.0,
                sinking_fund_retirement_fraction: 0.45,
                open_market_accumulation_premium: 0.015 + credit_bump * 0.5,
                bond_price_volatility: 0.14 + credit_bump * 1.0,
                risk_free_rate: rate.max(0.01),
                delivery_horizon_years: 3.0,
            },
        );
        let ty = ql_credit::evaluate_tang_yan_liquidity_characteristics_cds_spread(
            &ql_credit::TangYanCdsLiquiditySpec {
                baseline_default_intensity: 0.022 + credit_bump * 1.5,
                loss_given_default: 0.60,
                contract_bid_ask_ratio: 0.045 + credit_bump * 0.8,
                trade_to_quote_ratio: 0.35,
                market_volatility_index: vol,
                maturity_years: 5.0,
            },
        );
        let neu = ql_vol::evaluate_neuberger_log_contract_realized_variance_aggregation(
            &ql_vol::NeubergerLogContractSpec {
                forward_price: 102.0,
                reference_strike: 100.0,
                log_contract_volatility: vol,
                return_skewness: -0.65 - credit_bump * 3.0,
                rehedging_step_years: 0.004,
                maturity_years: 1.0,
            },
        );
        let hw = ql_xva::evaluate_hull_white_wrong_way_hazard_credit_cva(
            &ql_xva::HullWhiteWrongWayCvaSpec {
                baseline_hazard_rate: 0.022 + credit_bump * 1.2,
                expected_portfolio_value: 0.02,
                portfolio_exposure_volatility: 0.08 + credit_bump * 0.6,
                wrong_way_sensitivity_b: 4.5 + credit_bump * 10.0,
                loss_given_default: 0.60,
                maturity_years: 4.0,
            },
        );
        let gp = ql_commodities::evaluate_girma_paulson_soybean_crush_cointegrated_spread(
            &ql_commodities::GirmaPaulsonCrushSpreadSpec {
                meal_futures_price: 380.0 + credit_bump * 300.0,
                oil_futures_price: 52.0,
                soybean_futures_price: 12.40,
                equilibrium_crush_margin: 1.55,
                crush_mean_reversion_speed: 1.8,
                crush_spread_volatility: 0.48 + credit_bump * 2.0,
                crush_option_strike: 1.50,
                maturity_years: 0.5,
            },
        );
        let bx = ql_fx::evaluate_brennan_xia_international_stochastic_discount_factor_fx(
            &ql_fx::BrennanXiaInternationalSdfSpec {
                domestic_sdf_volatility: 0.45 + credit_bump * 2.0,
                foreign_sdf_volatility: 0.38,
                exchange_rate_volatility: 0.11 + credit_bump * 0.8,
                corr_domestic_sdf_fx: -0.35,
                interest_rate_differential: 0.015 + credit_bump * 0.5,
            },
        );
        let bk = ql_exotics::evaluate_buchen_konstandatos_method_of_images_barrier(
            &ql_exotics::BuchenKonstandatosImagesSpec {
                spot_price: 100.0,
                strike_price: 96.0,
                lower_barrier: 80.0,
                upper_barrier: 135.0,
                volatility: vol,
                risk_free_rate: rate.max(0.01),
                maturity_years: 0.75,
            },
        );
        let dbc = ql_portfolio::evaluate_dowd_blake_cairns_exponential_spectral_risk(
            &ql_portfolio::DowdBlakeCairnsSpectralSpec {
                portfolio_expected_return: 0.06 - credit_bump * 0.5,
                portfolio_volatility: 0.16 + credit_bump * 1.2,
                portfolio_excess_kurtosis: 1.8 + credit_bump * 10.0,
                exponential_risk_aversion_k: 12.0,
                horizon_years: 1.0,
            },
        );
        let mrr = ql_portfolio::evaluate_madhavan_richardson_roomans_structural_order_flow_spread(
            &ql_portfolio::MadhavanRichardsonRoomansSpec {
                information_asymmetry_theta: 0.032 + credit_bump * 0.4,
                order_processing_cost_phi: 0.045,
                trade_sign_autocorrelation: 0.36,
                midquote_execution_prob: 0.24,
                public_news_variance: 0.0015 + credit_bump * 0.02,
            },
        );
        let fw = ql_dml::evaluate_fan_wang_wavelet_jump_realized_volatility(
            &ql_dml::FanWangWaveletJumpRvSpec {
                total_multiscale_rv: 0.048 + credit_bump * 0.8,
                wavelet_jump_detail_energy: 0.011 + credit_bump * 0.2,
                microstructure_noise_variance: 0.0002,
                sample_size_n: 4500.0,
            },
        );
        let msv = ql_models::evaluate_menzly_santos_veronesi_cash_flow_share_predictability_sdf(
            &ql_models::MenzlySantosVeronesiSdfConfig {
                asset_cash_flow_share: 0.045 - credit_bump * 0.3,
                long_run_cash_flow_share: 0.055,
                share_mean_reversion_speed: 0.18,
                inverse_surplus_consumption_y: 6.5 + credit_bump * 30.0,
                consumption_growth_volatility: 0.024 + credit_bump * 0.2,
                cash_flow_consumption_beta: 1.4,
            },
        );
        ghz.nominal_zero_yield_bps * 0.04
            + hs.sinking_fund_bond_value * 0.15
            + ty.total_cds_spread_bps * 0.04
            + neu.discrete_hedged_variance_rate * 25.0
            + hw.wrong_way_cva_bps * 0.10
            + gp.crush_spread_call_value * 4.00
            + bx.currency_risk_premium_bps * 0.03
            + bk.double_knockout_call_price * 0.50
            + dbc.total_exponential_spectral_risk * 6.00
            + mrr.private_information_volatility_share * 10.0
            + fw.multiscale_standard_error * 30.0
            + msv.conditional_expected_return_bps * 0.05
    }

    pub fn gallmeyer_hollifield_zin_taylor_rule_term_structure_ho_singer_sinking_fund_delivery_option_tang_yan_liquidity_characteristics_cds_spread_neuberger_log_contract_realized_variance_aggregation_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::gallmeyer_hollifield_zin_taylor_rule_term_structure_ho_singer_sinking_fund_delivery_option_tang_yan_liquidity_characteristics_cds_spread_neuberger_log_contract_realized_variance_aggregation_live_metric_from_market)
    }

    pub fn ireland_macro_no_arbitrage_term_structure_dunn_spatt_callable_refinancing_cost_cap_subrahmanyam_tang_wang_cds_inception_credit_risk_zhu_lian_heston_discrete_variance_swap_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
        let ire = ql_curves::evaluate_ireland_macro_no_arbitrage_term_structure(
            &ql_curves::IrelandMacroTermStructureSpec {
                current_policy_rate: 0.035 + credit_bump * 0.6,
                steady_state_short_rate: 0.042,
                output_gap: -0.015 - credit_bump * 1.2,
                inflation_gap: 0.008 + credit_bump * 0.8,
                policy_mean_reversion: 0.32,
                short_rate_volatility: 0.012,
                output_gap_risk_price_slope: 18.0,
                maturity_years: 7.0,
            },
        );
        let ds = ql_fixed_income::evaluate_dunn_spatt_callable_refinancing_cost_cap(
            &ql_fixed_income::DunnSpattRefinancingCapSpec {
                straight_bond_value: 103.5 - credit_bump * 150.0,
                contractual_call_price: 100.0,
                refinancing_cost_ratio: 0.025 + credit_bump * 0.5,
                bond_volatility: 0.11 + credit_bump * 0.8,
                risk_free_rate: rate.max(0.01),
                call_horizon_years: 3.0,
            },
        );
        let stw = ql_credit::evaluate_subrahmanyam_tang_wang_cds_inception_credit_risk(
            &ql_credit::SubrahmanyamTangWangCdsSpec {
                baseline_default_hazard: 0.018 + credit_bump * 1.5,
                distress_workout_hazard_increment: 0.025 + credit_bump * 1.0,
                baseline_workout_success_prob: 0.65,
                cds_coverage_ratio: 0.45 + credit_bump * 2.0,
                empty_creditor_toughness: 1.35,
                loss_given_default: 0.60,
            },
        );
        let zl = ql_vol::evaluate_zhu_lian_heston_discrete_variance_swap(
            &ql_vol::ZhuLianDiscreteVarswapSpec {
                initial_variance: vol * vol,
                long_run_variance: 0.040 + credit_bump * 0.5,
                mean_reversion_speed: 2.20,
                vol_of_var: 0.45 + credit_bump * 1.5,
                spot_var_correlation: -0.65,
                sampling_step_years: 0.02,
                maturity_years: 1.0,
            },
        );
        let gg = ql_xva::evaluate_ghamami_goldberg_bilateral_collateral_cva(
            &ql_xva::GhamamiGoldbergBilateralCvaSpec {
                counterparty_hazard_rate: 0.026 + credit_bump * 1.5,
                investor_hazard_rate: 0.012,
                mpor_exposure_volatility: 0.065 + credit_bump * 0.6,
                counterparty_wrong_way_corr: 0.55 + credit_bump * 1.5,
                counterparty_hazard_volatility: 0.40,
                maturity_years: 4.0,
            },
        );
        let np = ql_commodities::evaluate_ng_pirrong_fundamentals_metal_spread(
            &ql_commodities::NgPirrongMetalSpreadSpec {
                baseline_metal_volatility: 0.22 + credit_bump * 1.2,
                interest_adjusted_spread: -0.06 - credit_bump * 1.0,
                backwardation_volatility_elasticity: 3.50,
                convenience_mean_reversion: 1.40,
                convenience_shock_dispersion: 0.35,
                maturity_years: 0.50,
            },
        );
        let eng = ql_fx::evaluate_engel_exchange_rate_interest_rate_risk_premium(
            &ql_fx::EngelFxInterestRateRiskPremiumSpec {
                real_interest_differential: 0.020 + credit_bump * 0.5,
                interest_differential_persistence: 0.78,
                home_liquidity_yield: 0.012 + credit_bump * 0.4,
                liquidity_persistence: 0.94,
                short_horizon_carry_loading: 1.40,
            },
        );
        let rs = ql_exotics::evaluate_roberts_shortland_hazard_rate_barrier(
            &ql_exotics::RobertsShortlandHazardRateBarrierSpec {
                spot_price: 100.0,
                strike_price: 98.0,
                initial_lower_barrier: 84.0,
                barrier_exponential_slope: 0.015,
                volatility: vol,
                risk_free_rate: rate.max(0.01),
                maturity_years: 1.0,
            },
        );
        let kph = ql_portfolio::evaluate_kou_peng_heyde_external_risk_measure(
            &ql_portfolio::KouPengHeydeMedianShortfallSpec {
                expected_return: 0.06 - credit_bump * 0.5,
                portfolio_volatility: 0.16 + credit_bump * 1.2,
                heavy_tail_index_xi: 0.25 + credit_bump * 1.0,
                confidence_level_alpha: 0.975,
                horizon_years: 1.0,
            },
        );
        let sad = ql_portfolio::evaluate_sadka_illiquidity_permanent_variable_impact(
            &ql_portfolio::SadkaIlliquidityImpactSpec {
                order_size_thousands: 12.0,
                unexpected_order_flow_share: 0.65 + credit_bump * 1.5,
                permanent_variable_slope: 0.0085 + credit_bump * 0.1,
                transitory_variable_slope: 0.0040,
                fixed_half_spread_cost: 0.025,
                reference_price: 45.0,
            },
        );
        let tt = ql_dml::evaluate_tauchen_todorov_realized_laplace_transform_volatility(
            &ql_dml::TauchenTodorovRealizedLaplaceSpec {
                mean_diffusive_variance: 0.042 + credit_bump * 0.8,
                vol_of_vol_dispersion: 0.35 + credit_bump * 1.0,
                laplace_frequency_u: 8.0,
                sample_size_n: 3600.0,
            },
        );
        let guv = ql_models::evaluate_guvenen_limited_stock_market_participation_sdf(
            &ql_models::GuvenenLimitedParticipationConfig {
                stockholder_consumption_share: 0.32 - credit_bump * 1.0,
                stockholder_eis: 0.50,
                non_stockholder_eis: 0.12,
                stockholder_risk_aversion: 6.0 + credit_bump * 10.0,
                aggregate_output_volatility: 0.022 + credit_bump * 0.2,
            },
        );
        ire.nominal_bond_yield_bps * 0.04
            + ds.callable_debt_value * 0.12
            + stw.post_inception_cds_spread_bps * 0.06
            + zl.discrete_volatility_strike_pct * 0.50
            + gg.net_bilateral_cva_bps * 0.15
            + np.calendar_spread_volatility * 18.0
            + eng.equilibrium_real_exchange_rate_deviation * 10.0
            + rs.hazard_adjusted_down_and_out_call * 0.40
            + kph.heavy_tail_median_shortfall * 12.0
            + sad.total_execution_impact_bps * 0.30
            + tt.asymptotic_rlt_standard_error * 60.0
            + guv.limited_participation_equity_premium_bps * 0.03
    }

    pub fn ireland_macro_no_arbitrage_term_structure_dunn_spatt_callable_refinancing_cost_cap_subrahmanyam_tang_wang_cds_inception_credit_risk_zhu_lian_heston_discrete_variance_swap_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::ireland_macro_no_arbitrage_term_structure_dunn_spatt_callable_refinancing_cost_cap_subrahmanyam_tang_wang_cds_inception_credit_risk_zhu_lian_heston_discrete_variance_swap_live_metric_from_market)
    }

    pub fn bekaert_engstrom_grenadier_moody_investor_term_structure_jordan_jorgensen_kuipers_callable_puttable_bond_zhang_zhou_zhu_equity_volatility_jump_cds_spread_zheng_kwok_generalized_corridor_variance_swap_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
        let beg = ql_curves::evaluate_bekaert_engstrom_grenadier_moody_investor_term_structure(
            &ql_curves::BekaertEngstromGrenadierTermSpec {
                real_consumption_growth: 0.020 - credit_bump * 0.5,
                expected_inflation: 0.024 + credit_bump * 0.8,
                investor_risk_aversion_state: 4.5 + credit_bump * 25.0,
                consumption_volatility: 0.018,
                inflation_volatility: 0.014,
                consumption_inflation_corr: -0.35,
                risk_aversion_mean_reversion: 0.25,
                maturity_years: 10.0,
            },
        );
        let jjk = ql_fixed_income::evaluate_jordan_jorgensen_kuipers_callable_puttable_bond(
            &ql_fixed_income::JordanJorgensenKuipersBondSpec {
                straight_bond_value: 101.0 - credit_bump * 120.0,
                call_strike_price: 103.0,
                put_strike_price: 97.0,
                bond_price_volatility: 0.12 + credit_bump * 0.8,
                risk_free_rate: rate.max(0.01),
                option_horizon_years: 3.0,
            },
        );
        let zzz = ql_credit::evaluate_zhang_zhou_zhu_equity_volatility_jump_cds_spread(
            &ql_credit::ZhangZhouZhuVolatilityJumpCdsSpec {
                firm_leverage_ratio: 0.45 + credit_bump * 2.0,
                diffusive_equity_volatility: vol,
                equity_jump_volatility: 0.14 + credit_bump * 1.2,
                negative_jump_tail_intensity: 0.60,
                loss_given_default: 0.60,
                maturity_years: 5.0,
            },
        );
        let zk = ql_vol::evaluate_zheng_kwok_generalized_corridor_variance_swap(
            &ql_vol::ZhengKwokCorridorVarswapSpec {
                spot_price: 100.0,
                lower_corridor_barrier: 85.0,
                upper_corridor_barrier: 118.0,
                unconditional_variance: vol * vol,
                sampling_interval_years: 0.02,
                maturity_years: 1.0,
            },
        );
        let cs = ql_xva::evaluate_crepey_song_immersion_beyond_wrong_way_xva(
            &ql_xva::CrepeySongImmersionBeyondXvaSpec {
                pre_default_epe: 100.0 + credit_bump * 150.0,
                default_exposure_jump_ratio: 0.35 + credit_bump * 1.5,
                counterparty_hazard_rate: 0.025 + credit_bump * 1.2,
                funding_spread: 0.0085 + credit_bump * 0.5,
                counterparty_lgd: 0.60,
                maturity_years: 4.0,
            },
        );
        let bck = ql_commodities::evaluate_benth_cartea_kiesel_power_forward_risk_premium(
            &ql_commodities::BenthCarteaKieselPowerForwardSpec {
                expected_spot_power_price: 65.0 + credit_bump * 80.0,
                diffusive_spot_volatility: 0.35,
                spike_jump_intensity: 0.40 + credit_bump * 2.0,
                mean_spike_jump_size: 0.55,
                retailer_generator_risk_imbalance: 0.45,
                spike_mean_reversion: 3.50,
                delivery_horizon_years: 0.25,
            },
        );
        let cgz = ql_fx::evaluate_chernov_graveline_zviadadze_fx_crash_jump_intensity(
            &ql_fx::ChernovGravelineZviadadzeFxCrashSpec {
                interest_rate_differential: 0.035 + credit_bump * 0.6,
                diffusive_fx_volatility: 0.10 + credit_bump * 0.5,
                baseline_jump_intensity: 0.12 + credit_bump * 1.0,
                carry_jump_intensity_slope: 4.5,
                mean_crash_jump_size: 0.14,
                jump_risk_aversion: 5.5,
            },
        );
        let bl = ql_exotics::evaluate_boyarchenko_levendorskii_regular_levy_barrier(
            &ql_exotics::BoyarchenkoLevendorskiLevyBarrierSpec {
                spot_price: 100.0,
                lower_barrier: 82.0,
                strike_price: 98.0,
                gaussian_volatility: vol,
                negative_jump_decay_rate: 8.5,
                risk_free_rate: rate.max(0.01),
                maturity_years: 1.0,
            },
        );
        let art = ql_portfolio::evaluate_artzner_delbaen_eber_heath_ku_multiperiod_coherent_risk(
            &ql_portfolio::ArtznerMultiperiodCoherentRiskSpec {
                period_expected_return: 0.03 - credit_bump * 0.5,
                baseline_period_volatility: 0.12 + credit_bump * 0.8,
                stressed_period_volatility: 0.28 + credit_bump * 1.5,
                worst_case_stress_weight: 0.35 + credit_bump * 1.0,
                tail_risk_multiplier: 2.33,
            },
        );
        let par = ql_portfolio::evaluate_parlour_limit_order_queue_crowding_execution(
            &ql_portfolio::ParlourLimitOrderCrowdingSpec {
                tick_half_spread: 0.01 + credit_bump * 0.1,
                own_side_queue_depth: 6.0 + credit_bump * 20.0,
                opposite_side_queue_depth: 8.0,
                market_order_arrival_rate: 4.5,
                trader_urgency_beta: 0.035,
            },
        );
        let xiu = ql_dml::evaluate_xiu_high_frequency_qmle_volatility(
            &ql_dml::XiuHighFrequencyQmleSpec {
                naive_realized_variance: 0.96 + credit_bump * 4.0,
                negative_first_autocovariance: 0.00012,
                sample_size_n: 3600.0,
                noise_kurtosis_multiplier: 1.25,
            },
        );
        let bex = ql_models::evaluate_bekaert_engstrom_xing_uncertainty_risk_aversion_sdf(
            &ql_models::BekaertEngstromXingUncertaintyConfig {
                macro_uncertainty_variance: 0.0004 + credit_bump * 0.01,
                local_risk_aversion_q: 3.8 + credit_bump * 15.0,
                uncertainty_persistence: 0.92,
                risk_aversion_persistence: 0.88,
                dividend_leverage_phi: 3.2,
            },
        );
        beg.nominal_bond_yield_bps * 0.04
            + jjk.callable_puttable_bond_value * 0.10
            + zzz.total_cds_spread_bps * 0.05
            + zk.discrete_corridor_volatility_pct * 0.50
            + cs.total_beyond_immersion_xva * 0.80
            + bck.equilibrium_power_forward_price * 0.15
            + cgz.crash_jump_risk_premium_bps * 0.04
            + bl.rlpe_down_and_out_call_value * 0.45
            + art.bellman_time_consistent_risk * 10.0
            + par.expected_execution_surplus * 25.0
            + xiu.qmle_integrated_variance * 20.0
            + bex.uncertainty_equity_premium_bps * 0.04
    }

    pub fn bekaert_engstrom_grenadier_moody_investor_term_structure_jordan_jorgensen_kuipers_callable_puttable_bond_zhang_zhou_zhu_equity_volatility_jump_cds_spread_zheng_kwok_generalized_corridor_variance_swap_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::bekaert_engstrom_grenadier_moody_investor_term_structure_jordan_jorgensen_kuipers_callable_puttable_bond_zhang_zhou_zhu_equity_volatility_jump_cds_spread_zheng_kwok_generalized_corridor_variance_swap_live_metric_from_market)
    }

    pub fn jardet_monfort_pegoraro_near_cointegrated_term_structure_king_callable_coupon_bond_agency_tax_value_acharya_johnson_informed_bank_cds_lead_lag_broadie_kaya_exact_affine_integrated_variance_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.038) + credit_bump;
        let vol = credit_scaled_vol(m, credit_bump, 0.14);
        let jmp = ql_curves::evaluate_jardet_monfort_pegoraro_near_cointegrated_term_structure(
            &ql_curves::JardetMonfortPegoraroTermStructureSpec {
                short_rate_level: rate.max(0.01),
                long_short_spread: 0.014 + credit_bump * 0.4,
                near_cointegration_weight: 0.68,
                stationary_persistence: 0.86,
                macro_risk_price: 0.24 + credit_bump * 2.0,
                maturity_years: 10.0,
            },
        );
        let king = ql_fixed_income::evaluate_king_callable_coupon_bond_agency_tax_value(
            &ql_fixed_income::KingCallableBondAgencyTaxSpec {
                straight_coupon_bond_price: 104.5 - credit_bump * 80.0,
                effective_call_price: 102.0,
                bond_return_volatility: 0.11 + credit_bump * 1.2,
                tax_advantage_differential: 0.08,
                agency_cost_mitigation_rate: 0.12,
                call_horizon_years: 4.0,
            },
        );
        let aj = ql_credit::evaluate_acharya_johnson_informed_bank_cds_lead_lag(
            &ql_credit::AcharyaJohnsonInformedCdsSpec {
                public_cds_spread_bps: 145.0 + credit_bump * 1500.0,
                relationship_bank_count: 12.0,
                credit_deterioration_intensity: 0.35 + credit_bump * 5.0,
                cds_market_liquidity_depth: 0.80,
                equity_noise_to_signal_ratio: 1.25,
            },
        );
        let bk = ql_vol::evaluate_broadie_kaya_exact_affine_integrated_variance(
            &ql_vol::BroadieKayaAffineVarianceSpec {
                initial_variance: 0.042 + credit_bump * 0.4,
                terminal_variance: 0.050 + credit_bump * 0.6,
                long_run_variance: 0.045,
                mean_reversion_speed: 2.20,
                vol_of_var: 0.38,
                horizon_years: 1.0,
            },
        );
        let greg = ql_xva::evaluate_gregory_two_faced_bilateral_counterparty_cva(
            &ql_xva::GregoryTwoFacedBilateralCvaSpec {
                expected_positive_exposure: 0.075 + credit_bump * 0.8,
                expected_negative_exposure: 0.068,
                counterparty_hazard_rate: 0.024 + credit_bump * 0.5,
                institution_hazard_rate: 0.016,
                default_correlation: 0.28,
                maturity_years: 5.0,
            },
        );
        let cv = ql_commodities::evaluate_cartea_villaplana_demand_capacity_power_forward(
            &ql_commodities::CarteaVillaplanaDemandCapacitySpec {
                expected_demand_load: 1.15 + credit_bump * 2.0,
                available_generation_capacity: 1.35,
                demand_volatility: 0.18 + credit_bump * 0.8,
                capacity_volatility: 0.12,
                capacity_market_price_of_risk: -0.40,
                supply_stack_convexity: 2.40,
            },
        );
        let pasq = ql_fx::evaluate_pasquariello_central_bank_intervention_microstructure_fx(
            &ql_fx::PasquarielloCentralBankFxSpec {
                intervention_order_size: 1.50 + credit_bump * 10.0,
                policy_signal_precision: 0.65,
                competing_informed_dealers: 8.0,
                liquidity_flow_volatility: 2.20,
                dealer_inventory_aversion: 0.18 + credit_bump * 1.5,
            },
        );
        let rich = ql_exotics::evaluate_rich_mathematical_foundations_barrier_rebate_option(
            &ql_exotics::RichBarrierRebateOptionSpec {
                spot_price: 105.0,
                lower_barrier: 88.0,
                strike_price: 100.0,
                knock_out_cash_rebate: 6.50,
                volatility: vol,
                risk_free_rate: rate.max(0.01),
                maturity_years: 1.0,
            },
        );
        let ruz = ql_portfolio::evaluate_rockafellar_uryasev_zabarankin_generalized_deviation_capm(
            &ql_portfolio::RockafellarUryasevZabarankinDeviationSpec {
                asset_volatility: 0.22 + credit_bump * 1.5,
                market_volatility: 0.16,
                market_correlation: 0.65,
                downside_tail_asymmetry: 0.28 + credit_bump * 2.0,
                market_risk_premium: 0.065,
            },
        );
        let bmr = ql_portfolio::evaluate_biais_martimort_rochet_competing_liquidity_supply(
            &ql_portfolio::BiaisMartimortRochetLiquiditySupplySpec {
                competing_liquidity_providers: 5.0,
                adverse_selection_volatility: 0.025 + credit_bump * 0.4,
                dealer_inventory_curvature: 0.40 + credit_bump * 2.0,
                institutional_order_quantity: 1.80,
                hedging_motive_dispersion: 1.20,
            },
        );
        let lw = ql_dml::evaluate_linton_whang_quantilogram_directional_predictability(
            &ql_dml::LintonWhangQuantilogramSpec {
                quantile_alpha: 0.10,
                joint_tail_hit_rate: 0.0185 + credit_bump * 0.1,
                lag_decay_rate: 0.78,
                sample_size_t: 2500.0,
                portmanteau_lag_count: 10.0,
            },
        );
        let cfg_m =
            ql_models::evaluate_carlson_fisher_giammarino_operating_leverage_growth_option_sdf(
                &ql_models::CarlsonFisherGiammarinoLeverageConfig {
                    unlevered_asset_beta: 0.85,
                    operating_fixed_cost_ratio: 0.34 + credit_bump * 2.0,
                    growth_option_value_share: 0.24,
                    growth_option_elasticity: 1.85,
                    aggregate_market_risk_premium: 0.062 + credit_bump * 0.5,
                },
            );
        jmp.fitted_bond_yield * 80.0
            + king.callable_coupon_bond_value * 0.10
            + aj.equilibrium_cds_spread_bps * 0.05
            + bk.conditional_volatility_pct * 0.40
            + greg.net_bilateral_cva_bps * 0.25
            + cv.equilibrium_forward_price * 0.12
            + pasq.total_intervention_fx_move_bps * 0.20
            + rich.total_barrier_rebate_option_value * 0.50
            + ruz.required_deviation_excess_return * 40.0
            + bmr.equilibrium_execution_transfer_cost * 10.0
            + lw.box_pierce_quantilogram_q_stat * 0.06
            + cfg_m.expected_equity_risk_premium * 50.0
    }

    pub fn jardet_monfort_pegoraro_near_cointegrated_term_structure_king_callable_coupon_bond_agency_tax_value_acharya_johnson_informed_bank_cds_lead_lag_broadie_kaya_exact_affine_integrated_variance_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::jardet_monfort_pegoraro_near_cointegrated_term_structure_king_callable_coupon_bond_agency_tax_value_acharya_johnson_informed_bank_cds_lead_lag_broadie_kaya_exact_affine_integrated_variance_live_metric_from_market)
    }

    pub fn bansal_zhou_regime_switching_term_structure_asquith_mullins_convertible_call_cash_flow_advantage_carr_wu_joint_stock_option_cds_valuation_crosby_davis_ratio_generalized_variance_swap_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.036) + credit_bump;
        let vol = credit_scaled_vol(m, credit_bump, 0.14);
        let bz = ql_curves::evaluate_bansal_zhou_regime_switching_term_structure(
            &ql_curves::BansalZhouRegimeTermStructureSpec {
                normal_regime_short_rate: rate.max(0.01),
                stress_regime_short_rate: rate.max(0.01) + 0.022 + credit_bump,
                stress_regime_probability: 0.28 + credit_bump * 2.5,
                regime_shift_risk_price: 0.35 + credit_bump * 1.5,
                factor_mean_reversion: 0.42,
                maturity_years: 7.0,
            },
        );
        let am = ql_fixed_income::evaluate_asquith_mullins_convertible_call_cash_flow_advantage(
            &ql_fixed_income::AsquithMullinsConvertibleCallSpec {
                conversion_value: 122.0 - credit_bump * 80.0,
                effective_call_price: 104.0,
                convertible_coupon_rate: 0.065,
                equity_dividend_yield: 0.028,
                corporate_tax_rate: 0.25,
                notice_period_volatility: vol,
            },
        );
        let cw = ql_credit::evaluate_carr_wu_joint_stock_option_cds_valuation(
            &ql_credit::CarrWuJointOptionCdsSpec {
                diffusive_equity_volatility: vol,
                default_arrival_intensity: 0.024 + credit_bump * 0.8,
                hazard_variance_co_movement: 0.45 + credit_bump * 1.5,
                put_moneyness_ratio: 0.80,
                bond_recovery_rate: 0.40,
                maturity_years: 1.0,
            },
        );
        let cd = ql_vol::evaluate_crosby_davis_ratio_generalized_variance_swap(
            &ql_vol::CrosbyDavisRatioVarswapSpec {
                primary_asset_variance: 0.048 + credit_bump * 0.4,
                numeraire_asset_variance: 0.032 + credit_bump * 0.2,
                cross_asset_correlation: 0.55 - credit_bump * 1.5,
                ratio_power_weight_p: 0.40,
                maturity_years: 1.0,
            },
        );
        let ken = ql_xva::evaluate_kenyon_post_crisis_stochastic_basis_xva(
            &ql_xva::KenyonPostCrisisBasisXvaSpec {
                ois_discount_rate: rate.max(0.01),
                libor_ois_basis_spread: 0.0042 + credit_bump * 0.3,
                basis_spread_volatility: 0.0028 + credit_bump * 0.1,
                basis_hazard_correlation: 0.62 + credit_bump * 1.5,
                counterparty_hazard_rate: 0.025 + credit_bump * 0.6,
                maturity_years: 5.0,
            },
        );
        let kr = ql_commodities::evaluate_knittel_roberts_restructured_electricity_jump_garch(
            &ql_commodities::KnittelRobertsElectricityJumpSpec {
                seasonal_baseline_price: 54.0 + credit_bump * 60.0,
                positive_demand_shock: 0.28 + credit_bump * 1.5,
                inverse_leverage_asymmetry: 0.42,
                peak_hour_jump_intensity: 0.18 + credit_bump * 0.8,
                mean_spike_jump_size: 85.0,
            },
        );
        let crs = ql_fx::evaluate_christiansen_ranaldo_soderlind_regime_fx_carry_beta(
            &ql_fx::ChristiansenRanaldoSoderlindCarrySpec {
                tranquil_equity_beta: 0.15,
                crisis_equity_beta_increment: 0.68 + credit_bump * 2.0,
                fx_volatility_regime_gap: 0.04 + credit_bump * 1.5,
                transition_steepness: 12.0,
                equity_risk_premium: 0.065,
            },
        );
        let abr = ql_exotics::evaluate_andersen_brotherton_ratcliffe_exact_barrier_bridge(
            &ql_exotics::AndersenBrothertonRatcliffeBarrierSpec {
                initial_spot_price: 100.0,
                terminal_step_price: 108.0,
                upper_knockout_barrier: 116.0,
                local_volatility: vol,
                step_horizon_years: 0.25,
                endpoint_option_payoff: 12.0,
            },
        );
        let hk = ql_portfolio::evaluate_huberman_kandel_mean_variance_spanning_test(
            &ql_portfolio::HubermanKandelSpanningSpec {
                regression_alpha_intercept: 0.018 + credit_bump * 0.2,
                beta_sum_deviation_from_unity: 0.14 + credit_bump * 0.5,
                residual_idiosyncratic_variance: 0.016,
                benchmark_squared_sharpe: 0.24,
                sample_size_t: 180.0,
            },
        );
        let hm = ql_portfolio::evaluate_hendershott_menkveld_intermediary_price_pressure(
            &ql_portfolio::HendershottMenkveldPricePressureSpec {
                intermediary_inventory_imbalance: 4.50 + credit_bump * 20.0,
                risk_aversion_fundamental_var: 0.0048 + credit_bump * 0.05,
                inventory_ar1_persistence: 0.72,
                daily_discount_rate: 0.04,
            },
        );
        let tb = ql_dml::evaluate_todorov_bollerslev_disentangled_continuous_jump_beta(
            &ql_dml::TodorovBollerslevJumpBetaSpec {
                truncated_continuous_covariation: 0.024 + credit_bump * 0.1,
                truncated_market_continuous_variance: 0.022,
                quartic_cojump_variation: 0.00042 + credit_bump * 0.004,
                quartic_market_jump_variation: 0.00031,
                jump_to_continuous_premium_ratio: 1.65,
            },
        );
        let pv = ql_models::evaluate_pastor_veronesi_technological_revolution_adoption_sdf(
            &ql_models::PastorVeronesiTechnologicalConfig {
                posterior_productivity_mean: 0.032,
                learning_uncertainty_variance: 0.018 + credit_bump * 0.1,
                economy_adoption_share: 0.42 + credit_bump * 1.2,
                risk_aversion_gamma: 4.0,
                fundamental_volatility: 0.15,
            },
        );
        bz.regime_switching_bond_yield * 100.0
            + am.convertible_bond_equilibrium_value * 0.08
            + cw.joint_par_cds_spread_bps * 0.05
            + cd.generalized_ratio_volatility_pct * 0.30
            + ken.total_stochastic_basis_xva_bps * 0.40
            + kr.restructured_peak_forward_price * 0.10
            + crs.regime_conditional_carry_premium_bps * 0.02
            + abr.exact_bridge_barrier_value * 0.80
            + hk.huberman_kandel_spanning_f_stat * 0.20
            + hm.transitory_price_pressure_bps * 1.50
            + tb.disentangled_two_beta_risk_score * 30.0
            + pv.adoption_equilibrium_risk_premium_bps * 0.01
    }

    pub fn bansal_zhou_regime_switching_term_structure_asquith_mullins_convertible_call_cash_flow_advantage_carr_wu_joint_stock_option_cds_valuation_crosby_davis_ratio_generalized_variance_swap_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::bansal_zhou_regime_switching_term_structure_asquith_mullins_convertible_call_cash_flow_advantage_carr_wu_joint_stock_option_cds_valuation_crosby_davis_ratio_generalized_variance_swap_live_metric_from_market)
    }

    pub fn monfort_pegoraro_switching_varma_term_structure_loncarski_ter_horst_veld_convertible_arbitrage_delta_norden_weber_stock_cds_bond_co_movement_lead_keller_ressel_muhle_karbe_variance_option_asymptotics_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.038) + credit_bump;
        let vol = credit_scaled_vol(m, credit_bump, 0.18);
        let mp = ql_curves::evaluate_monfort_pegoraro_switching_varma_term_structure(
            &ql_curves::MonfortPegoraroSwitchingVarmaSpec {
                current_short_rate: rate,
                lagged_ma_innovation: 0.0085 + credit_bump * 0.5,
                moving_average_theta: 0.42,
                esscher_regime_risk_price: 0.36 + credit_bump * 2.0,
                maturity_years: 5.0,
            },
        );
        let ltv = ql_fixed_income::evaluate_loncarski_ter_horst_veld_convertible_arbitrage_delta(
            &ql_fixed_income::LoncarskiTerHorstVeldConvertibleSpec {
                conversion_moneyness: 1.04,
                equity_volatility: vol,
                issuer_credit_spread: 0.024 + credit_bump,
                stock_borrow_fee_rate: 0.0085 + credit_bump * 0.2,
                maturity_years: 3.5,
            },
        );
        let nw = ql_credit::evaluate_norden_weber_stock_cds_bond_co_movement_lead(
            &ql_credit::NordenWeberCoMovementSpec {
                lagged_stock_return: -0.032 - credit_bump,
                lagged_cds_spread_change_bps: 14.5 + credit_bump * 100.0,
                lagged_cds_bond_basis_bps: 18.0,
                issuer_credit_hazard_level: 0.028 + credit_bump,
            },
        );
        let krmk = ql_vol::evaluate_keller_ressel_muhle_karbe_variance_option_asymptotics(
            &ql_vol::KellerResselMuhleKarbeVarianceOptionSpec {
                expected_integrated_variance: 0.046 + credit_bump * 0.5,
                variance_strike: 0.052,
                vol_of_variance_eta: 0.38 + credit_bump,
                variance_mean_reversion: 1.85,
                maturity_years: 0.50,
            },
        );
        let dpr = ql_xva::evaluate_de_prisco_rosen_stochastic_exposure_bridge_cva(
            &ql_xva::DePriscoRosenExposureBridgeSpec {
                coarse_grid_epe: 15.0 + credit_bump * 20.0,
                intermediate_cashflow_spike: 6.5,
                bridge_exposure_volatility: 9.2,
                settlement_grace_period_years: 0.04,
                counterparty_hazard_rate: 0.022 + credit_bump,
            },
        );
        let sw = ql_commodities::evaluate_swindle_generation_stack_multi_fuel_spread(
            &ql_commodities::SwindleGenerationStackSpreadSpec {
                power_forward_price: 62.0 + credit_bump * 50.0,
                gas_generation_cost_mwh: 46.0,
                coal_carbon_cost_mwh: 49.5,
                stack_switching_volatility: 18.5,
                maturity_years: 0.50,
            },
        );
        let mt = ql_fx::evaluate_melvin_taylor_fx_crisis_liquidity_carry_drawdown(
            &ql_fx::MelvinTaylorFxCrisisSpec {
                carry_rate_differential: 0.045,
                fx_volatility_shock: 0.16 + credit_bump * 2.0,
                funding_liquidity_stress: 0.65 + credit_bump * 5.0,
                carry_crowding_intensity: 0.85,
            },
        );
        let zfv = ql_exotics::evaluate_zvan_forsyth_vetzal_penalty_pde_discrete_barrier(
            &ql_exotics::ZvanForsythVetzalBarrierPdeSpec {
                spot_price: 100.0,
                strike_price: 96.0,
                upper_knockout_barrier: 118.0,
                volatility: vol,
                monitoring_interval_years: 0.04,
                barrier_grid_spacing: 0.50,
            },
        );
        let fs = ql_portfolio::evaluate_ferguson_shockley_debt_proxy_beta_anomaly(
            &ql_portfolio::FergusonShockleyDebtProxySpec {
                firm_asset_beta: 0.92,
                firm_debt_to_equity_ratio: 0.68 + credit_bump * 5.0,
                omitted_market_debt_weight: 0.28,
                omitted_debt_beta_loading: 0.35,
                true_market_risk_premium: 0.065 + credit_bump,
            },
        );
        let har = ql_portfolio::evaluate_harris_minimum_tick_size_discrete_spread_depth(
            &ql_portfolio::HarrisMinimumTickSpreadSpec {
                minimum_tick_size: 0.01,
                latent_continuous_spread: 0.014 + credit_bump * 0.2,
                stock_price_level: 24.0,
                queue_depth_elasticity: 1.35,
            },
        );
        let bd = ql_dml::evaluate_brandt_diebold_no_arbitrage_range_covariance(
            &ql_dml::BrandtDieboldRangeCovarianceSpec {
                asset_1_high_low_range: 0.0115 + credit_bump * 0.1,
                asset_2_high_low_range: 0.0108 + credit_bump * 0.1,
                cross_rate_high_low_range: 0.0074,
                range_discretization_correction: 1.08,
            },
        );
        let hall = ql_models::evaluate_hall_capital_accumulation_intangible_tobin_q_sdf(
            &ql_models::HallCapitalAccumulationIntangibleConfig {
                net_physical_investment_rate: 0.045,
                physical_adjustment_cost_alpha: 8.5,
                intangible_capital_ratio: 0.58,
                intangible_obsolescence_rate: 0.15,
                sdf_pricing_kernel_volatility: 0.35 + credit_bump * 2.0,
            },
        );
        mp.switching_varma_bond_yield * 40.0
            + ltv.expected_arbitrage_excess_return_bps * 0.03
            + nw.predicted_cds_spread_change_bps * 0.35
            + krmk.variance_call_price_pts * 3.50
            + dpr.bridge_adjusted_cva * 1.20
            + sw.total_multi_fuel_dispatch_value * 0.18
            + mt.carry_unwind_drawdown_pct * 0.45
            + zfv.zfv_discrete_barrier_call_value * 0.28
            + fs.spurious_leverage_alpha_bps * 0.08
            + har.tick_regime_liquidity_score * 3.00
            + bd.range_based_covariance * 120.0
            + hall.hall_equilibrium_equity_premium_bps * 0.03
    }

    pub fn monfort_pegoraro_switching_varma_term_structure_loncarski_ter_horst_veld_convertible_arbitrage_delta_norden_weber_stock_cds_bond_co_movement_lead_keller_ressel_muhle_karbe_variance_option_asymptotics_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::monfort_pegoraro_switching_varma_term_structure_loncarski_ter_horst_veld_convertible_arbitrage_delta_norden_weber_stock_cds_bond_co_movement_lead_keller_ressel_muhle_karbe_variance_option_asymptotics_live_metric_from_market)
    }

    pub fn ang_piazzesi_wei_yield_curve_gdp_growth_forecast_sarkar_hong_callable_corporate_bond_effective_duration_jorion_zhang_intra_industry_cds_credit_contagion_jacquier_roome_forward_start_implied_vol_asymptotics_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.042) + credit_bump;
        let vol = credit_scaled_vol(m, credit_bump, 0.18);
        let apw = ql_curves::evaluate_ang_piazzesi_wei_yield_curve_gdp_growth_forecast(
            &ql_curves::AngPiazzesiWeiGdpYieldSpec {
                short_rate_level: rate,
                yield_curve_term_spread: 0.0115 - credit_bump * 0.5,
                lagged_gdp_growth: 0.024,
                macro_risk_price_lambda: 0.32 + credit_bump * 2.0,
                forecast_horizon_quarters: 4.0,
            },
        );
        let sh = ql_fixed_income::evaluate_sarkar_hong_callable_corporate_bond_effective_duration(
            &ql_fixed_income::SarkarHongCallableDurationSpec {
                risk_free_rate: rate,
                firm_coverage_ratio: (1.55 - credit_bump * 5.0).max(1.10),
                interest_rate_volatility: 0.016 + credit_bump * 0.2,
                asset_value_volatility: vol,
                straight_bond_duration: 8.2,
            },
        );
        let jz = ql_credit::evaluate_jorion_zhang_intra_industry_cds_credit_contagion(
            &ql_credit::JorionZhangCreditContagionSpec {
                event_firm_cds_jump_bps: 240.0 + credit_bump * 1000.0,
                industry_correlation: 0.58 + credit_bump,
                industry_herfindahl_concentration: 0.28,
                peer_leverage_ratio: 0.46 + credit_bump,
            },
        );
        let jr = ql_vol::evaluate_jacquier_roome_forward_start_implied_vol_asymptotics(
            &ql_vol::JacquierRoomeForwardSmileSpec {
                forward_start_date_years: 1.0,
                forward_tenor_years: 0.25,
                long_run_variance_theta: 0.044 + credit_bump * 0.5,
                vol_of_variance_xi: 0.42 + credit_bump * 2.0,
                spot_vol_correlation_rho: -0.68,
                forward_log_moneyness: -0.08,
            },
        );
        let red = ql_xva::evaluate_redon_stochastic_hazard_exposure_wrong_way_cva(
            &ql_xva::RedonStochasticHazardWwrSpec {
                unconditional_epe: 18.0 + credit_bump * 30.0,
                hazard_intensity_volatility: 0.55 + credit_bump * 2.0,
                exposure_relative_volatility: 0.42,
                exposure_hazard_correlation: 0.48 + credit_bump,
                baseline_hazard_rate: 0.025 + credit_bump,
            },
        );
        let el = ql_commodities::evaluate_emery_liu_cointegrated_spark_spread_mean_reversion(
            &ql_commodities::EmeryLiuCointegratedSparkSpec {
                electricity_futures_price: 58.0 + credit_bump * 40.0,
                natural_gas_futures_price: 4.80,
                cointegrating_heat_rate: 8.5,
                error_correction_speed: 2.40,
                spark_spread_volatility: 16.0 + credit_bump * 20.0,
            },
        );
        let sv = ql_fx::evaluate_sarno_valente_time_varying_fundamentals_fx_selection(
            &ql_fx::SarnoValenteEvolvingFxSpec {
                monetary_ppp_signal: 0.032,
                taylor_rule_rate_signal: 0.018 + credit_bump,
                net_foreign_asset_signal: -0.012,
                regime_instability_intensity: 0.65 + credit_bump * 2.0,
            },
        );
        let jp = ql_exotics::evaluate_jeannin_pistorius_wiener_hopf_levy_barrier_greeks(
            &ql_exotics::JeanninPistoriusLevyBarrierSpec {
                spot_price: 100.0,
                lower_knockout_barrier: 86.0,
                diffusion_volatility: vol,
                downward_jump_decay_eta: 6.5,
                jump_arrival_intensity: 1.20 + credit_bump * 5.0,
            },
        );
        let gj = ql_portfolio::evaluate_gordy_juneja_nested_simulation_portfolio_risk_allocation(
            &ql_portfolio::GordyJunejaNestedRiskSpec {
                total_compute_budget_k: 500.0,
                inner_repricing_noise_std: 1.85 + credit_bump * 5.0,
                quantile_loss_density: 0.042,
                tail_density_steepness: 0.68,
            },
        );
        let mc = ql_portfolio::evaluate_madhavan_cheng_upstairs_downstairs_block_liquidity(
            &ql_portfolio::MadhavanChengBlockExecutionSpec {
                normalized_block_size: 0.14 + credit_bump,
                liquidity_reputation_credibility: 0.72,
                downstairs_adverse_selection_slope: 180.0 + credit_bump * 200.0,
                upstairs_search_commission_bps: 9.5,
            },
        );
        let mm = ql_dml::evaluate_mcaleer_medeiros_multiple_regime_smooth_transition_har(
            &ql_dml::McAleerMedeirosHarstSpec {
                daily_realized_vol: vol,
                weekly_realized_vol: 0.165,
                monthly_realized_vol: 0.155,
                return_transition_z: -1.45 - credit_bump * 10.0,
                smooth_transition_slope: 2.20,
            },
        );
        let mz = ql_models::evaluate_mankiw_zeldes_stockholder_consumption_segmentation_sdf(
            &ql_models::MankiwZeldesStockholderConfig {
                aggregate_consumption_volatility: 0.018,
                stockholder_volatility_multiplier: 1.85 + credit_bump * 5.0,
                stockholder_return_correlation: 0.68,
                equity_market_volatility: vol,
                stockholder_risk_aversion: 9.5,
            },
        );
        apw.forecasted_real_gdp_growth * 50.0
            + sh.effective_callable_bond_duration * 0.60
            + jz.net_peer_cds_spread_reaction_bps * 0.12
            + jr.forward_start_implied_volatility * 20.0
            + red.redon_wrong_way_cva * 1.40
            + el.cointegrated_spark_call_value * 0.30
            + sv.clark_west_predictive_score * 4.00
            + jp.levy_down_and_out_call_price * 0.25
            + gj.optimal_nested_rmse * 15.0
            + mc.upstairs_routing_probability * 6.00
            + mm.harst_realized_vol_forecast * 20.0
            + mz.mankiw_zeldes_equity_premium_bps * 0.03
    }

    pub fn ang_piazzesi_wei_yield_curve_gdp_growth_forecast_sarkar_hong_callable_corporate_bond_effective_duration_jorion_zhang_intra_industry_cds_credit_contagion_jacquier_roome_forward_start_implied_vol_asymptotics_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::ang_piazzesi_wei_yield_curve_gdp_growth_forecast_sarkar_hong_callable_corporate_bond_effective_duration_jorion_zhang_intra_industry_cds_credit_contagion_jacquier_roome_forward_start_implied_vol_asymptotics_live_metric_from_market)
    }

    pub fn bernanke_reinhart_sack_monetary_policy_alternatives_yield_choi_getmansky_tookes_convertible_arbitrage_liquidity_das_hanouna_sarin_accounting_transparency_cds_spread_howison_rafailidis_rasmussen_volatility_derivatives_pde_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.032) + credit_bump;
        let vol = credit_scaled_vol(m, credit_bump, 0.18);
        let brs = ql_curves::evaluate_bernanke_reinhart_sack_monetary_policy_alternatives_yield(
            &ql_curves::BernankeReinhartSackPolicyYieldSpec {
                zlb_forward_guidance_horizon_years: 2.2,
                unconstrained_natural_rate: rate,
                lsap_duration_extraction_share: 0.24 + credit_bump,
                bond_yield_volatility: 0.011 + credit_bump * 0.2,
                target_bond_maturity_years: 10.0,
            },
        );
        let cgt = ql_fixed_income::evaluate_choi_getmansky_tookes_convertible_arbitrage_liquidity(
            &ql_fixed_income::ChoiGetmanskyTookesConvertibleLiquiditySpec {
                convertible_issue_to_equity_cap: 0.08,
                arbitrageur_participation_share: 0.72,
                initial_conversion_delta: 0.58,
                underlying_stock_volatility: vol + 0.14,
                baseline_stock_illiquidity_bps: 18.0 + credit_bump * 40.0,
            },
        );
        let dhs = ql_credit::evaluate_das_hanouna_sarin_accounting_transparency_cds_spread(
            &ql_credit::DasHanounaSarinHybridCdsSpec {
                market_distance_to_default: 2.8 - credit_bump * 5.0,
                accounting_health_z_score: 1.65,
                accounting_opacity_index: 0.14 + credit_bump,
                firm_leverage_ratio: 0.44 + credit_bump,
                systemic_risk_premium_multiplier: 1.25 + credit_bump * 2.0,
            },
        );
        let hrr = ql_vol::evaluate_howison_rafailidis_rasmussen_volatility_derivatives_pde(
            &ql_vol::HowisonRafailidisRasmussenVolDerivSpec {
                initial_instantaneous_volatility: vol,
                long_run_mean_volatility: 0.23,
                volatility_mean_reversion_speed: 2.2,
                volatility_of_volatility: 0.36 + credit_bump * 2.0,
                discrete_sampling_interval_years: 0.004,
            },
        );
        let lm = ql_xva::evaluate_li_mercurio_jumping_with_default_wrong_way_cva(
            &ql_xva::LiMercurioJumpAtDefaultWwrSpec {
                baseline_pre_default_epe: 14.0 + credit_bump * 25.0,
                jump_at_default_proportion: 0.38 + credit_bump,
                pre_default_hazard_rate: 0.022 + credit_bump,
                diffusive_exposure_credit_correlation: 0.42,
                loss_given_default: 0.60,
            },
        );
        let cf = ql_commodities::evaluate_caldana_fusai_characteristic_function_spread_option(
            &ql_commodities::CaldanaFusaiSpreadOptionSpec {
                forward_price_leg_one: 64.0 + credit_bump * 30.0,
                forward_price_leg_two: 48.0,
                spread_strike_price: 12.0,
                volatility_leg_one: 0.32 + credit_bump,
                volatility_leg_two: 0.28,
                cross_leg_correlation: 0.68,
            },
        );
        let fr = ql_fx::evaluate_froot_ramadorai_institutional_cross_border_fx_flow(
            &ql_fx::FrootRamadoraiInstitutionalFxFlowSpec {
                standardized_institutional_flow: 1.45 + credit_bump * 10.0,
                real_interest_rate_differential_shock: 0.012 + credit_bump,
                flow_price_pressure_lambda_bps: 42.0,
                expected_return_decay_speed: 0.38,
            },
        );
        let gob = ql_exotics::evaluate_gobet_euler_scheme_killed_diffusion_barrier(
            &ql_exotics::GobetKilledDiffusionBarrierSpec {
                spot_price: 100.0,
                upper_knockout_barrier: 116.0,
                strike_price: 98.0,
                barrier_diffusion_volatility: vol,
                euler_time_step_years: 0.02,
            },
        );
        let cpv = ql_portfolio::evaluate_campbell_polk_vuolteenaho_growth_or_glamour_beta(
            &ql_portfolio::CampbellPolkVuolteenahoFundamentalBetaConfig {
                firm_cash_flow_news_beta: 0.42 + credit_bump * 2.0,
                firm_discount_rate_news_beta: 0.78,
                book_to_market_ratio: 0.85,
                icapm_risk_aversion_gamma: 6.5,
                aggregate_market_variance: 0.025 + credit_bump * 0.5,
            },
        );
        let bw = ql_portfolio::evaluate_barclay_warner_stealth_trading_medium_lot_concentration(
            &ql_portfolio::BarclayWarnerStealthTradingConfig {
                private_information_intensity: 1.35 + credit_bump * 5.0,
                small_lot_fixed_ticket_cost_bps: 14.0,
                large_block_detection_penalty_bps: 32.0 + credit_bump * 50.0,
                medium_size_trade_count_share: 0.38,
            },
        );
        let bnsw = ql_dml::evaluate_barndorff_nielsen_shephard_winkel_levy_multipower_variation(
            &ql_dml::BarndorffNielsenShephardWinkelMpvConfig {
                integrated_diffusive_variance: 0.032 + credit_bump * 0.5,
                integrated_quarticity: 0.0014,
                blumenthal_getoor_jump_index: 0.85,
                max_adjacent_power_order: 0.50,
                intraday_sampling_frequency: 78.0,
            },
        );
        let abel = ql_models::evaluate_abel_catching_up_with_the_joneses_habit_sdf(
            &ql_models::AbelCatchingUpWithTheJonesesConfig {
                relative_risk_aversion_alpha: 6.0,
                external_habit_benchmark_gamma: 0.85,
                mean_consumption_growth: 0.018,
                consumption_growth_volatility: 0.024 + credit_bump * 0.5,
                subjective_discount_beta: 0.985,
            },
        );
        brs.total_policy_yield_compression_bps * 0.15
            + cgt.post_issuance_stock_illiquidity_bps * 0.60
            + dhs.hybrid_model_cds_spread_bps * 0.06
            + hrr.fair_volatility_swap_strike * 30.0
            + lm.total_jumping_with_default_cva * 1.50
            + cf.caldana_fusai_lower_bound_call * 0.50
            + fr.long_horizon_post_reversal_return_bps * 0.08
            + gob.naive_euler_barrier_call * 0.45
            + cpv.two_beta_icapm_premium_bps * 0.03
            + bw.medium_lot_disproportionate_impact_ratio * 8.00
            + bnsw.realized_multipower_variation * 60.0
            + abel.abel_habit_equity_premium_bps * 0.03
    }

    pub fn bernanke_reinhart_sack_monetary_policy_alternatives_yield_choi_getmansky_tookes_convertible_arbitrage_liquidity_das_hanouna_sarin_accounting_transparency_cds_spread_howison_rafailidis_rasmussen_volatility_derivatives_pde_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::bernanke_reinhart_sack_monetary_policy_alternatives_yield_choi_getmansky_tookes_convertible_arbitrage_liquidity_das_hanouna_sarin_accounting_transparency_cds_spread_howison_rafailidis_rasmussen_volatility_derivatives_pde_live_metric_from_market)
    }

    pub fn kuttner_monetary_policy_surprises_bill_bond_yield_bliss_ronn_callable_treasury_implied_volatility_spread_nashikkar_subrahmanyam_mahanti_latent_liquidity_cds_basis_swishchuk_markov_modulated_stochastic_vol_variance_swap_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.045);
        let vol = credit_scaled_vol(m, credit_bump, 0.18);
        let kut = ql_curves::evaluate_kuttner_monetary_policy_surprises_bill_bond_yield(
            &ql_curves::KuttnerMonetarySurpriseYieldSpec {
                raw_target_rate_change_bps: 25.0 + credit_bump * 400.0,
                spot_month_futures_change_bps: 8.5 + credit_bump * 200.0,
                month_elapsed_day_fraction: 0.50,
                policy_persistence_factor: 0.82,
                bond_maturity_years: 5.0,
            },
        );
        let br = ql_fixed_income::evaluate_bliss_ronn_callable_treasury_implied_volatility_spread(
            &ql_fixed_income::BlissRonnCallableTreasurySpec {
                forward_tail_par_yield: rate,
                callable_bond_coupon_rate: 0.060,
                time_to_first_call_years: 3.5,
                forward_yield_volatility: 0.16 + credit_bump * 2.0,
                tail_annuity_duration: 4.35,
            },
        );
        let nsm = ql_credit::evaluate_nashikkar_subrahmanyam_mahanti_latent_liquidity_cds_basis(
            &ql_credit::NashikkarSubrahmanyamMahantiCdsBasisSpec {
                latent_bond_liquidity_score: 0.34 - credit_bump * 4.0,
                bond_short_borrowing_cost_bps: 42.0 + credit_bump * 800.0,
                cds_bid_ask_spread_bps: 14.0 + credit_bump * 300.0,
                arbitrageur_funding_spread_bps: 55.0 + credit_bump * 1_000.0,
                reference_cds_spread_bps: 165.0 + credit_bump * 3_000.0,
            },
        );
        let swi = ql_vol::evaluate_swishchuk_markov_modulated_stochastic_vol_variance_swap(
            &ql_vol::SwishchukMarkovModulatedVarswapSpec {
                initial_instantaneous_variance: vol * vol,
                calm_regime_long_run_variance: 0.032,
                stressed_regime_long_run_variance: 0.095 + credit_bump * 2.0,
                calm_to_stressed_transition_rate: 0.85 + credit_bump * 10.0,
                variance_mean_reversion_speed: 2.40,
                vol_of_variance: 0.38,
            },
        );
        let bbps = ql_xva::evaluate_biffis_blake_pitotti_sun_collateralized_longevity_swap_cva(
            &ql_xva::BiffisBlakePitottiSunLongevitySwapCvaSpec {
                uncollateralized_longevity_epe_pct: 4.2 + credit_bump * 30.0,
                csa_collateral_threshold_pct: 1.5,
                longevity_improvement_volatility: 0.14 + credit_bump,
                counterparty_hazard_rate: 0.022 + credit_bump,
                longevity_credit_wwr_correlation: 0.35,
            },
        );
        let alex = ql_commodities::evaluate_alexander_cointegration_tracking_commodity_spread(
            &ql_commodities::AlexanderCointegrationSpreadSpec {
                log_price_commodity_one: 4.35 + credit_bump * 2.0,
                log_price_commodity_two: 4.18,
                long_run_cointegrating_beta: 1.04,
                short_run_correlation_beta: 0.82,
                error_correction_speed_alpha: 0.36 + credit_bump * 2.0,
            },
        );
        let mark = ql_fx::evaluate_mark_exchange_rate_fundamentals_long_horizon_predictability(
            &ql_fx::MarkLongHorizonFxPredictabilitySpec {
                log_monetary_fundamental: 0.14 + credit_bump * 2.0,
                log_spot_exchange_rate: 0.05,
                quarterly_mean_reversion_speed: 0.075,
                forecast_horizon_quarters: 16.0,
                quarterly_exchange_rate_volatility: 0.048 + credit_bump,
            },
        );
        let pel = ql_exotics::evaluate_pelsser_analytical_contour_double_barrier_option(
            &ql_exotics::PelsserContourDoubleBarrierSpec {
                spot_price: 100.0,
                lower_barrier: 82.0,
                upper_barrier: 122.0,
                volatility: vol,
                maturity_years: 1.0,
            },
        );
        let kalk = ql_portfolio::evaluate_kalkbrener_axiomatic_capital_allocation_coherent_risk(
            &ql_portfolio::KalkbrenerAxiomaticAllocationConfig {
                subportfolio_loss_volatility: 18.0 + credit_bump * 100.0,
                total_portfolio_loss_volatility: 95.0 + credit_bump * 400.0,
                tail_loss_correlation: 0.64 + credit_bump * 2.0,
                tail_probability_complement: 0.025,
                tail_kurtosis_multiplier: 1.28,
            },
        );
        let cl = ql_portfolio::evaluate_chan_lakonishok_institutional_trade_package_price_impact(
            &ql_portfolio::ChanLakonishokTradePackageConfig {
                package_to_daily_volume_ratio: 0.35 + credit_bump * 3.0,
                package_duration_days: 4.0,
                manager_urgency_turnover_score: 0.68 + credit_bump * 5.0,
                market_cap_liquidity_depth: 1.25,
            },
        );
        let kris = ql_dml::evaluate_kristensen_nonparametric_filtered_spot_volatility(
            &ql_dml::KristensenFilteredSpotVolatilityConfig {
                local_squared_return_intensity: 0.038 + credit_bump * 0.5,
                spot_variance_curvature: 0.14,
                spot_variance_diffusion_vol: 0.35 + credit_bump * 2.0,
                high_frequency_sample_size: 390.0,
                kernel_roughness_l2_norm: 0.2821,
            },
        );
        let clm = ql_models::evaluate_cecchetti_lam_mark_markov_switching_dividend_sdf(
            &ql_models::CecchettiLamMarkMarkovSwitchingConfig {
                expansion_growth_rate: 0.028,
                contraction_growth_rate: -0.035 - credit_bump * 0.5,
                expansion_persistence_prob: 0.92,
                contraction_persistence_prob: 0.68,
                relative_risk_aversion_gamma: 4.2 + credit_bump * 10.0,
            },
        );
        kut.bond_yield_reaction_bps * 0.45
            + br.embedded_call_option_value * 0.90
            + nsm.net_negative_basis_arbitrage_carry_bps * 0.15
            + swi.fair_volatility_swap_strike * 25.0
            + bbps.total_collateral_and_cva_cost_bps * 0.35
            + alex.optimal_ecm_hedge_ratio * 8.00
            + mark.expected_cumulative_fx_return * 30.0
            + pel.double_knock_out_call_price * 0.60
            + kalk.kalkbrener_allocated_capital * 0.20
            + cl.permanent_package_impact_bps * 0.25
            + kris.filtered_spot_volatility * 20.0
            + clm.markov_regime_equity_premium_bps * 0.05
    }

    pub fn kuttner_monetary_policy_surprises_bill_bond_yield_bliss_ronn_callable_treasury_implied_volatility_spread_nashikkar_subrahmanyam_mahanti_latent_liquidity_cds_basis_swishchuk_markov_modulated_stochastic_vol_variance_swap_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::kuttner_monetary_policy_surprises_bill_bond_yield_bliss_ronn_callable_treasury_implied_volatility_spread_nashikkar_subrahmanyam_mahanti_latent_liquidity_cds_basis_swishchuk_markov_modulated_stochastic_vol_variance_swap_live_metric_from_market)
    }

    pub fn fleming_remolona_macro_announcement_yield_curve_response_green_risk_shifting_convertible_warrant_debt_bai_wu_firm_fundamentals_anchored_cds_spread_elliott_siu_chan_regime_switching_heston_volatility_swap_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let vol = credit_scaled_vol(m, credit_bump, 0.18);
        let fr = ql_curves::evaluate_fleming_remolona_macro_announcement_yield_curve_response(
            &ql_curves::FlemingRemolonaMacroAnnouncementSpec {
                macro_surprise_z: 1.45 + credit_bump * 25.0,
                stage1_public_info_sensitivity_bps: 6.80,
                stage2_order_flow_learning_bps: 3.20 + credit_bump * 40.0,
                maturity_years: 3.0,
                dealer_liquidity_withdrawal_intensity: 0.55 + credit_bump * 5.0,
            },
        );
        let grn = ql_fixed_income::evaluate_green_risk_shifting_convertible_warrant_debt(
            &ql_fixed_income::GreenRiskShiftingConvertibleSpec {
                safe_project_present_value: 120.0 - credit_bump * 400.0,
                debt_face_value: 78.0,
                speculative_project_variance: 0.28 + credit_bump * 4.0,
                conversion_participation_ratio: 0.36,
                deadweight_loss_intensity: 0.42,
            },
        );
        let bw = ql_credit::evaluate_bai_wu_firm_fundamentals_anchored_cds_spread(
            &ql_credit::BaiWuFundamentalsAnchoredCdsSpec {
                merton_distance_to_default: 2.35 - credit_bump * 15.0,
                operating_profitability_roa: 0.065,
                asset_tangibility_ratio: 0.48,
                option_implied_downside_skew: 0.42 + credit_bump * 4.0,
                observed_market_cds_bps: 145.0 + credit_bump * 2500.0,
            },
        );
        let esc = ql_vol::evaluate_elliott_siu_chan_regime_switching_heston_volatility_swap(
            &ql_vol::ElliottSiuChanRegimeHestonVolSwapSpec {
                initial_variance: vol * vol,
                calm_regime_theta: 0.032,
                stressed_regime_theta: 0.095 + credit_bump * 2.0,
                transition_rate_calm_to_stressed: 0.65 + credit_bump * 10.0,
                transition_rate_stressed_to_calm: 1.85,
                mean_reversion_vol_of_vol_scale: 2.20,
            },
        );
        let cm = ql_xva::evaluate_cooper_mello_risky_swap_wealth_transfer_default_spread(
            &ql_xva::CooperMelloRiskySwapWealthTransferSpec {
                risk_free_swap_rate: 0.042,
                risky_bond_credit_spread_bps: 165.0 + credit_bump * 3000.0,
                swap_rate_volatility: 0.22 + credit_bump * 2.0,
                firm_rate_correlation: -0.25,
                bondholder_pari_passu_dilution_share: 0.45,
            },
        );
        let rss = ql_commodities::evaluate_routledge_seppi_spatt_equilibrium_spark_spread_storage(
            &ql_commodities::RoutledgeSeppiSpattSparkStorageSpec {
                spot_natural_gas_price: 3.85 + credit_bump * 20.0,
                normalized_gas_inventory: 0.42,
                thermal_conversion_heat_rate: 7.60,
                electricity_peak_load_shock: 1.35 + credit_bump * 10.0,
                generation_capacity_tightness: 0.58,
            },
        );
        let bh = ql_fx::evaluate_bekaert_hodrick_predictable_fx_forward_excess_return(
            &ql_fx::BekaertHodrickPredictableFxSpec {
                forward_interest_differential: 0.024 + credit_bump * 0.5,
                dividend_yield_differential: 0.015,
                lagged_fx_excess_return: 0.008,
                cross_market_covariance_beta: 0.65 + credit_bump * 3.0,
                var_forecast_horizon_months: 6.0,
            },
        );
        let fg = ql_exotics::evaluate_figlewski_gao_adaptive_mesh_barrier_option(
            &ql_exotics::FiglewskiGaoAdaptiveMeshBarrierSpec {
                spot_price: 100.0,
                down_and_out_barrier: 88.0,
                strike_price: 102.0,
                volatility: vol,
                coarse_lattice_steps: 32.0,
                adaptive_mesh_refinement_level: 2.0,
            },
        );
        let lm = ql_portfolio::evaluate_lehmann_modest_apt_factor_mimicking_portfolio(
            &ql_portfolio::LehmannModestAptMimickingSpec {
                cross_sectional_beta_dispersion: 0.22,
                average_idiosyncratic_variance: 0.045 + credit_bump * 0.5,
                residual_heteroskedasticity_dispersion: 0.65 + credit_bump * 5.0,
                cross_section_asset_count: 250.0,
                true_factor_risk_premium: 0.058 + credit_bump,
            },
        );
        let de = ql_portfolio::evaluate_dufour_engle_waiting_time_duration_price_impact(
            &ql_portfolio::DufourEngleDurationPriceImpactSpec {
                inter_trade_waiting_duration_sec: 4.5,
                baseline_volume_impact_bps: 3.80 + credit_bump * 40.0,
                duration_information_sensitivity: 1.25,
                signed_trade_volume: 2.40,
                quote_revision_var_persistence: 0.36,
            },
        );
        let lh = ql_dml::evaluate_lee_hannig_infinite_activity_levy_small_jump_test(
            &ql_dml::LeeHannigSmallJumpTestSpec {
                standardized_intraday_return: 4.35 + credit_bump * 15.0,
                local_bipower_volatility: 0.19 + credit_bump,
                levy_activity_index_beta: 1.25,
                intraday_observations_count: 390.0,
                gumbel_threshold_multiplier: 2.97,
            },
        );
        let weil = ql_models::evaluate_weil_kreps_porteus_nonexpected_utility_risk_free_puzzle_sdf(
            &ql_models::WeilKrepsPorteusPuzzleSdfSpec {
                relative_risk_aversion_gamma: 12.0 + credit_bump * 40.0,
                intertemporal_substitution_psi: 0.85,
                time_discount_rate_rho: 0.015,
                consumption_growth_mean: 0.020,
                consumption_growth_volatility: 0.018 + credit_bump * 0.2,
            },
        );
        fr.total_announcement_yield_shift_bps * 0.25
            + grn.equilibrium_convertible_bond_value * 0.08
            + bw.fundamental_anchored_cds_bps * 0.05
            + esc.fair_volatility_swap_strike * 20.0
            + cm.equilibrium_swap_default_spread_bps * 0.06
            + rss.equilibrium_electricity_price * 0.12
            + bh.multi_step_cumulative_fx_excess_return * 12.0
            + fg.adaptive_mesh_barrier_price * 0.40
            + lm.gls_estimated_factor_risk_premium * 35.0
            + de.cumulative_permanent_price_impact_bps * 0.30
            + lh.large_jump_exceedance_score * 4.00
            + weil.risk_free_rate_puzzle_relief * 15.0
    }

    pub fn fleming_remolona_macro_announcement_yield_curve_response_green_risk_shifting_convertible_warrant_debt_bai_wu_firm_fundamentals_anchored_cds_spread_elliott_siu_chan_regime_switching_heston_volatility_swap_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::fleming_remolona_macro_announcement_yield_curve_response_green_risk_shifting_convertible_warrant_debt_bai_wu_firm_fundamentals_anchored_cds_spread_elliott_siu_chan_regime_switching_heston_volatility_swap_live_metric_from_market)
    }

    pub fn balduzzi_bertola_foresi_target_change_term_structure_vu_nonconvertible_bond_call_delay_wealth_transfer_qiu_yu_endogenous_dealer_depth_cds_liquidity_bernard_cui_discrete_sampling_variance_swap_asymptotics_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let vol = credit_scaled_vol(m, credit_bump, 0.18);
        let bbf = ql_curves::evaluate_balduzzi_bertola_foresi_target_change_term_structure(
            &ql_curves::BalduzziBertolaForesiTargetTermStructureSpec {
                current_target_rate_bps: 425.0 + credit_bump * 500.0,
                target_change_arrival_hazard: 2.40 + credit_bump * 10.0,
                expected_target_step_bps: 25.0,
                expectations_error_persistence: 0.58 + credit_bump * 4.0,
                maturity_years: 0.50,
            },
        );
        let vu = ql_fixed_income::evaluate_vu_nonconvertible_bond_call_delay_wealth_transfer(
            &ql_fixed_income::VuNonconvertibleBondCallDelaySpec {
                straight_bond_value_pct: 108.5 - credit_bump * 100.0,
                contractual_call_price_pct: 103.5,
                refunding_transaction_cost_pct: 1.85 + credit_bump * 20.0,
                covenant_relief_tax_gain_pct: 1.40,
                interest_rate_volatility: 0.015 + credit_bump * 0.2,
            },
        );
        let qy = ql_credit::evaluate_qiu_yu_endogenous_dealer_depth_cds_liquidity(
            &ql_credit::QiuYuEndogenousCdsLiquiditySpec {
                distinct_quoting_dealers: 6.5 - credit_bump * 50.0,
                informed_hedger_share: 0.28 + credit_bump * 5.0,
                fundamental_credit_spread_bps: 155.0 + credit_bump * 2000.0,
                dealer_entry_cost_bps: 18.0,
                hedging_demand_volatility: 0.35 + credit_bump * 3.0,
            },
        );
        let bc = ql_vol::evaluate_bernard_cui_discrete_sampling_variance_swap_asymptotics(
            &ql_vol::BernardCuiDiscreteVarianceSwapSpec {
                continuous_variance_swap_strike: vol * vol,
                initial_instantaneous_variance: 0.042 + credit_bump * 0.5,
                vol_of_variance_xi: 0.45 + credit_bump * 3.0,
                spot_vol_correlation_rho: -0.70,
                discrete_observation_count: 52.0,
                risk_free_rate: 0.035,
            },
        );
        let hw = ql_xva::evaluate_hull_white_fva_dva_funding_spread_irrelevance_wedge(
            &ql_xva::HullWhiteFvaDvaIrrelevanceWedgeSpec {
                expected_funding_exposure: 24.0 + credit_bump * 100.0,
                dealer_total_funding_spread_bps: 135.0 + credit_bump * 1500.0,
                dealer_default_risk_spread_bps: 90.0 + credit_bump * 1000.0,
                effective_funding_maturity: 4.5,
                dva2_accounting_offset_fraction: 0.35,
            },
        );
        let bg = ql_commodities::evaluate_borovkova_geman_seasonal_forward_curve_commodity_spread(
            &ql_commodities::BorovkovaGemanSeasonalForwardSpreadSpec {
                geometric_average_forward_price: 4.20 + credit_bump * 20.0,
                stochastic_convenience_spread: 0.08 + credit_bump,
                seasonal_amplitude: 0.18,
                delivery_phase_radians: 0.35,
                spread_mean_reversion_rate: 1.45,
            },
        );
        let fr = ql_fx::evaluate_flood_rose_virtual_fundamentals_exchange_rate_regime(
            &ql_fx::FloodRoseVirtualFundamentalsFxSpec {
                traditional_fundamental_volatility: 0.032,
                money_demand_interest_elasticity: 0.50,
                floating_regime_portfolio_shift_vol: 0.115 + credit_bump * 2.0,
                peg_commitment_intensity: 0.20,
                interest_differential_volatility: 0.018 + credit_bump * 0.5,
            },
        );
        let carr = ql_exotics::evaluate_carr_protected_paris_corridor_barrier_extension(
            &ql_exotics::CarrProtectedBarrierExtensionSpec {
                spot_price: 100.0,
                knock_out_barrier: 86.0,
                strike_price: 100.0,
                volatility: vol,
                protection_window_fraction: 0.25 + credit_bump * 2.0,
            },
        );
        let ch = ql_portfolio::evaluate_cherny_weighted_var_concave_distortion_capital_allocation(
            &ql_portfolio::ChernyWeightedVarAllocationSpec {
                subportfolio_loss_volatility: 22.0 + credit_bump * 100.0,
                aggregate_portfolio_volatility: 110.0 + credit_bump * 500.0,
                tail_correlation_with_portfolio: 0.58 + credit_bump * 3.0,
                distortion_concavity_gamma: 0.75,
                base_tail_probability: 0.025,
            },
        );
        let jkl = ql_portfolio::evaluate_jones_kaul_lipson_trade_frequency_versus_size_volatility(
            &ql_portfolio::JonesKaulLipsonTradeFrequencyVolSpec {
                daily_transaction_count_k: 4.2 + credit_bump * 30.0,
                average_trade_size_hundreds: 5.5,
                baseline_return_volatility_bps: 45.0 + credit_bump * 400.0,
                transaction_frequency_sensitivity: 38.0,
                conditional_trade_size_sensitivity: 2.4,
            },
        );
        let zh = ql_dml::evaluate_zhang_multiscale_realized_volatility_efficient_estimator(
            &ql_dml::ZhangMultiscaleRealizedVolSpec {
                all_tick_realized_variance: 0.068 + credit_bump * 0.6,
                coarse_subsampled_realized_variance: 0.036 + credit_bump * 0.3,
                integrated_quarticity: 0.0016,
                total_tick_count: 4800.0,
                multiscale_grid_count: 18.0,
            },
        );
        let lab =
            ql_models::evaluate_labadie_stochastic_inflation_cash_in_advance_equity_premium_sdf(
                &ql_models::LabadieStochasticInflationSdfSpec {
                    relative_risk_aversion_gamma: 4.5,
                    real_consumption_volatility: 0.020 + credit_bump * 0.2,
                    inflation_volatility: 0.018 + credit_bump * 0.2,
                    real_inflation_correlation: -0.45,
                    expected_inflation_rate: 0.025 + credit_bump,
                },
            );
        bbf.equilibrium_maturity_yield_bps * 0.02
            + vu.bondholder_announcement_wealth_transfer_pct * 0.45
            + qy.total_equilibrium_cds_spread_bps * 0.04
            + bc.discrete_variance_swap_vol_points * 0.30
            + hw.shareholder_economic_valuation_wedge * 2.50
            + bg.seasonal_forward_price * 1.20
            + fr.virtual_fundamental_volatility * 15.0
            + carr.protected_barrier_option_price * 0.35
            + ch.cherny_allocated_capital * 0.10
            + jkl.total_daily_volatility_bps * 0.05
            + zh.msrv_asymptotic_standard_error * 50.0
            + lab.equilibrium_nominal_bond_yield * 12.0
    }

    pub fn balduzzi_bertola_foresi_target_change_term_structure_vu_nonconvertible_bond_call_delay_wealth_transfer_qiu_yu_endogenous_dealer_depth_cds_liquidity_bernard_cui_discrete_sampling_variance_swap_asymptotics_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::balduzzi_bertola_foresi_target_change_term_structure_vu_nonconvertible_bond_call_delay_wealth_transfer_qiu_yu_endogenous_dealer_depth_cds_liquidity_bernard_cui_discrete_sampling_variance_swap_asymptotics_live_metric_from_market)
    }

    pub fn poole_rasche_thornton_market_anticipation_monetary_policy_ederington_stock_refunding_call_optimal_delay_yield_campbell_taksler_idiosyncratic_equity_volatility_credit_spread_itkin_carr_generalized_power_levy_variance_swap_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let vol = credit_scaled_vol(m, credit_bump, 0.18);
        let prt = ql_curves::evaluate_poole_rasche_thornton_market_anticipation_monetary_policy(
            &ql_curves::PooleRascheThorntonPolicyAnticipationSpec {
                unanticipated_target_shock_bps: 25.0 + credit_bump * 200.0,
                anticipated_target_change_bps: 50.0,
                policy_shock_variance_bps2: 144.0,
                futures_noise_variance_bps2: 36.0 + credit_bump * 300.0,
                maturity_years: 2.0,
            },
        );
        let es = ql_fixed_income::evaluate_ederington_stock_refunding_call_optimal_delay_yield(
            &ql_fixed_income::EderingtonStockRefundingCallDelaySpec {
                bond_coupon_rate: 0.072,
                prevailing_refunding_yield: 0.052 + credit_bump * 0.5,
                interest_rate_volatility: 0.014 + credit_bump * 0.2,
                notice_and_refunding_friction: 0.022,
                remaining_maturity_years: 8.0,
            },
        );
        let ct = ql_credit::evaluate_campbell_taksler_idiosyncratic_equity_volatility_credit_spread(
            &ql_credit::CampbellTakslerIdiosyncraticVolCreditSpec {
                idiosyncratic_equity_volatility: 0.34 + credit_bump * 3.0,
                market_equity_volatility: vol,
                financial_leverage_ratio: 0.42 + credit_bump * 2.0,
                interest_coverage_ratio: 4.5,
                operating_return_on_assets: 0.085,
            },
        );
        let ic = ql_vol::evaluate_itkin_carr_generalized_power_levy_variance_swap(
            &ql_vol::ItkinCarrGeneralizedPowerVarswapSpec {
                diffusive_variance_rate: vol * vol,
                jump_arrival_intensity: 1.8 + credit_bump * 10.0,
                mean_squared_jump_size: 0.008,
                fourth_jump_moment: 0.00025,
                variation_power_exponent: 0.5,
                maturity_years: 1.0,
            },
        );
        let litz = ql_xva::evaluate_litzenberger_swap_default_insensitivity_asymmetric_reset_cva(
            &ql_xva::LitzenbergerSwapDefaultInsensitivitySpec {
                corporate_bond_credit_spread_bps: 160.0 + credit_bump * 1500.0,
                swap_rate_volatility: 0.22 + credit_bump * 2.0,
                initial_swap_rate: 0.045,
                reset_frequency_per_year: 4.0,
                swap_maturity_years: 5.0,
            },
        );
        let ff = ql_commodities::evaluate_fama_french_business_cycle_metals_inventory_spread(
            &ql_commodities::FamaFrenchBusinessCycleMetalsSpreadSpec {
                relative_inventory_ratio: 0.68 - credit_bump * 2.0,
                baseline_forward_volatility: 0.20 + credit_bump,
                industrial_demand_cycle_shock: 0.45,
                inventory_mean_reversion_speed: 1.4,
                contract_maturity_years: 1.0,
            },
        );
        let krug = ql_fx::evaluate_krugman_target_zone_honeymoon_smooth_pasting_fx_band(
            &ql_fx::KrugmanTargetZoneHoneymoonFxSpec {
                current_fundamental: 0.045 + credit_bump * 0.5,
                upper_fundamental_boundary: 0.08,
                fundamental_volatility: 0.06 + credit_bump * 0.5,
                interest_rate_semi_elasticity: 2.5,
                fundamental_drift: 0.005,
            },
        );
        let llh = ql_exotics::evaluate_lo_lee_hui_time_dependent_moving_barrier_mirror_bound(
            &ql_exotics::LoLeeHuiMovingBarrierMirrorBoundSpec {
                spot: 100.0,
                strike: 100.0,
                initial_lower_barrier: 82.0,
                barrier_growth_rate: 0.02,
                rms_volatility: vol,
                maturity_years: 1.0,
            },
        );
        let jst =
            ql_portfolio::evaluate_jouini_schachermayer_touzi_law_invariant_inf_convolution_risk(
                &ql_portfolio::JouiniSchachermayerTouziInfConvolutionSpec {
                    aggregate_loss_volatility: 1.8 + credit_bump * 10.0,
                    agent1_risk_tolerance: 1.2,
                    agent2_risk_tolerance: 2.4,
                    tail_quantile_alpha: 0.95,
                    expected_aggregate_loss: 0.35 + credit_bump * 2.0,
                },
            );
        let sj =
            ql_portfolio::evaluate_subramanian_jarrow_liquidity_discount_block_execution_horizon(
                &ql_portfolio::SubramanianJarrowLiquidityDiscountSpec {
                    block_shares: 250_000.0,
                    execution_impact_coefficient: 0.045 + credit_bump * 0.5,
                    asset_volatility: vol,
                    trader_risk_aversion: 2.5,
                    mark_to_market_price: 50.0,
                },
            );
        let mz = ql_dml::evaluate_mykland_zhang_anova_diffusion_discretization_volatility(
            &ql_dml::MyklandZhangAnovaDiffusionVolSpec {
                raw_discrete_residual_ss: 0.024 + credit_bump * 0.2,
                covariate_integrated_quarticity: 0.006,
                slope_curvature_variation: 0.18 + credit_bump,
                sample_size_n: 390.0,
                horizon_days: 5.0,
            },
        );
        let hst = ql_models::evaluate_hansen_sargent_tallarini_robust_permanent_income_pricing_sdf(
            &ql_models::HansenSargentTallariniRobustPricingSdfSpec {
                consumption_growth_volatility: 0.018 + credit_bump * 0.2,
                baseline_risk_aversion: 2.0,
                robustness_sensitivity_inverse_theta: 12.0 + credit_bump * 50.0,
                subjective_discount_rate: 0.025,
                detection_sample_years: 50.0,
            },
        );
        prt.predicted_yield_change_bps * 0.20
            + es.callable_bond_price_pct * 0.04
            + ct.total_credit_spread_bps * 0.02
            + ic.fair_power_variation_strike * 10.0
            + litz.reset_attenuated_swap_credit_bps * 1.50
            + ff.interest_adjusted_basis_pct * 0.40
            + krug.target_zone_exchange_rate * 25.0
            + llh.moving_barrier_call_price * 0.25
            + jst.inf_convolution_shared_risk * 1.20
            + sj.liquidity_haircut_pct * 0.50
            + mz.bias_corrected_residual_qv * 50.0
            + hst.robust_market_price_of_risk * 12.0
    }

    pub fn poole_rasche_thornton_market_anticipation_monetary_policy_ederington_stock_refunding_call_optimal_delay_yield_campbell_taksler_idiosyncratic_equity_volatility_credit_spread_itkin_carr_generalized_power_levy_variance_swap_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::poole_rasche_thornton_market_anticipation_monetary_policy_ederington_stock_refunding_call_optimal_delay_yield_campbell_taksler_idiosyncratic_equity_volatility_credit_spread_itkin_carr_generalized_power_levy_variance_swap_live_metric_from_market)
    }

    pub fn backus_zin_reverse_engineering_arma_yield_curve_crabbe_callable_corporate_bond_interest_rate_uncertainty_rutkowski_armstrong_credit_default_swaption_fep_cui_kirkby_nguyen_general_stochastic_vol_discrete_varswap_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let vol = credit_scaled_vol(m, credit_bump, 0.18);
        let bz = ql_curves::evaluate_backus_zin_reverse_engineering_arma_yield_curve(
            &ql_curves::BackusZinArmaYieldCurveSpec {
                unconditional_kernel_drift: 0.065 + credit_bump * 0.2,
                kernel_ar_persistence_phi: 0.82,
                kernel_ma_loading_theta: 0.25,
                kernel_innovation_volatility: 0.085 + credit_bump * 0.5,
                maturity_years: 5.0,
            },
        );
        let crabbe =
            ql_fixed_income::evaluate_crabbe_callable_corporate_bond_interest_rate_uncertainty(
                &ql_fixed_income::CrabbeCallableCorporateBondUncertaintySpec {
                    straight_bond_par_yield: 0.068 + credit_bump * 0.5,
                    interest_rate_volatility: 0.016 + credit_bump * 0.2,
                    call_protection_years: 3.0,
                    agency_hedging_friction_bps: 24.0 + credit_bump * 100.0,
                    bond_maturity_years: 10.0,
                },
            );
        let ra = ql_credit::evaluate_rutkowski_armstrong_credit_default_swaption_fep(
            &ql_credit::RutkowskiArmstrongCdsSwaptionFepSpec {
                forward_cds_spread_bps: 140.0 + credit_bump * 1000.0,
                strike_spread_bps: 145.0,
                spread_volatility: 0.42 + credit_bump * 2.0,
                option_expiry_years: 0.75,
                forward_risky_annuity: 4.1,
                loss_given_default: 0.60,
            },
        );
        let ckn = ql_vol::evaluate_cui_kirkby_nguyen_general_stochastic_vol_discrete_varswap(
            &ql_vol::CuiKirkbyNguyenDiscreteVarswapSpec {
                initial_variance: vol * vol,
                long_run_variance: 0.036,
                mean_reversion_speed: 2.2,
                vol_of_variance: 0.40 + credit_bump * 2.0,
                monitoring_periods_n: 52.0,
                maturity_years: 1.0,
            },
        );
        let jt = ql_xva::evaluate_jarrow_turnbull_defaultable_swap_cross_currency_credit(
            &ql_xva::JarrowTurnbullDefaultableCrossCurrencySwapSpec {
                counterparty_hazard_rate: 0.022 + credit_bump,
                interest_rate_volatility: 0.012,
                fx_exchange_rate_volatility: 0.11 + credit_bump,
                fx_hazard_wrong_way_correlation: 0.35,
                maturity_years: 5.0,
            },
        );
        let dh = ql_commodities::evaluate_dempster_hong_spread_option_fast_fourier_transform(
            &ql_commodities::DempsterHongSpreadOptionFftSpec {
                forward_price_leg1: 105.0,
                forward_price_leg2: 95.0,
                spread_strike: 8.0,
                volatility_leg1: 0.28 + credit_bump,
                volatility_leg2: 0.22,
                leg_correlation: 0.65,
            },
        );
        let sven = ql_fx::evaluate_svensson_target_zone_realignment_expected_depreciation_drift(
            &ql_fx::SvenssonTargetZoneRealignmentDriftSpec {
                interest_rate_differential: 0.045 + credit_bump * 0.5,
                band_deviation_from_parity: 0.012,
                within_band_mean_reversion: 1.6,
                band_half_width: 0.0225,
                forecast_horizon_years: 0.5,
            },
        );
        let hui = ql_exotics::evaluate_hui_time_dependent_black_scholes_barrier_option(
            &ql_exotics::HuiTimeDependentBarrierOptionSpec {
                spot: 100.0,
                strike: 100.0,
                initial_barrier: 84.0,
                integrated_variance: vol * vol,
                hui_drift_to_variance_ratio: 0.65,
                integrated_short_rate: 0.04,
            },
        );
        let fisch = ql_portfolio::evaluate_fischer_one_sided_moment_coherent_risk_allocation(
            &ql_portfolio::FischerOneSidedMomentRiskAllocationSpec {
                subportfolio_expected_loss: 0.25 + credit_bump * 2.0,
                subportfolio_loss_volatility: 1.4 + credit_bump * 5.0,
                aggregate_loss_volatility: 3.8 + credit_bump * 10.0,
                subportfolio_aggregate_correlation: 0.55,
                semideviation_weight_a: 0.85,
                moment_exponent_p: 2.0,
            },
        );
        let bhk =
            ql_portfolio::evaluate_breen_hodrick_korajczyk_equity_turnover_net_order_flow_impact(
                &ql_portfolio::BreenHodrickKorajczykTurnoverImpactSpec {
                    net_share_turnover_pct: 0.25,
                    log_market_capitalization: 8.5,
                    institutional_ownership_fraction: 0.68,
                    recent_return_volatility: vol,
                    quoted_spread_bps: 6.0 + credit_bump * 50.0,
                },
            );
        let asm = ql_dml::evaluate_ait_sahalia_mykland_effects_of_random_discrete_sampling(
            &ql_dml::AitSahaliaMyklandRandomDiscreteSamplingSpec {
                diffusion_variance: vol * vol,
                mean_sampling_interval: 0.02,
                sampling_interval_variance: 0.0006,
                drift_mean_reversion_speed: 1.8,
                sample_size_n: 500.0,
            },
        );
        let sund =
            ql_models::evaluate_sundaresan_intertemporal_habit_formation_consumption_smoothness_sdf(
                &ql_models::SundaresanIntertemporalHabitSmoothnessSdfSpec {
                    wealth_return_volatility: vol,
                    habit_to_consumption_ratio: 0.58 + credit_bump,
                    utility_curvature_gamma: 2.2,
                    habit_memory_decay_speed: 0.35,
                    subjective_discount_rate: 0.03,
                },
            );
        bz.arma_zero_coupon_yield * 40.0
            + crabbe.callable_yield_surcharge_bps * 0.04
            + ra.total_fep_payer_swaption_bps * 0.05
            + ckn.discrete_volatility_strike * 12.0
            + jt.cross_currency_swap_cva_bps * 0.15
            + dh.dempster_hong_fft_spread_price * 0.25
            + sven.expected_realignment_devaluation_rate * 20.0
            + hui.down_and_out_call_price * 0.20
            + fisch.euler_allocated_subportfolio_capital * 1.50
            + bhk.expected_price_impact_bps * 0.10
            + asm.total_estimator_variance * 2000.0
            + sund.habit_equity_premium_pct * 0.20
    }

    pub fn backus_zin_reverse_engineering_arma_yield_curve_crabbe_callable_corporate_bond_interest_rate_uncertainty_rutkowski_armstrong_credit_default_swaption_fep_cui_kirkby_nguyen_general_stochastic_vol_discrete_varswap_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::backus_zin_reverse_engineering_arma_yield_curve_crabbe_callable_corporate_bond_interest_rate_uncertainty_rutkowski_armstrong_credit_default_swaption_fep_cui_kirkby_nguyen_general_stochastic_vol_discrete_varswap_live_metric_from_market)
    }
}
