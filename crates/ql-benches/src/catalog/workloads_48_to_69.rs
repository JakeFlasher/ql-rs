use super::macros_and_helpers::def_dual4_benchmark;
use ql_ad::Real;

pub fn brigo_csa_ctd_fabozzi_callable_oas_lando_jlt_migration_gatheral_corridor_varswap_glasserman_lsm_rogers_dual_cartea_lob_mm_lo_mackinlay_vr_lopez_dsr_purged_cv_roncalli_spinu_erc_ilmanen_vmc_penman_reoi_mccall_bellman_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let s = T::from_f64(0.005);
    let dx0 = x[0] * s;
    let dx1 = x[1] * s;
    let dx2 = x[2] * s;
    let dx3 = x[3] * s;

    let csa = ql_curves::evaluate_brigo_gregory_multicurrency_csa_ctd(
        &ql_curves::BrigoGregoryMultiCurrencyCsaCtdSpec {
            domestic_ois_rate: T::from_f64(0.042) + dx0,
            foreign_ois_rate: T::from_f64(0.028) + dx1,
            xccy_basis_spread: T::from_f64(-0.0025) + dx2,
            csa_spread_volatility: T::from_f64(0.0065) + dx3 * T::from_f64(0.2),
            spot_fx: T::from_f64(1.085),
            maturity_years: T::from_f64(5.0),
            promised_cashflow: T::from_f64(100.0),
        },
    );

    let oas = ql_fixed_income::evaluate_fabozzi_callable_putable_oas_and_convexity(
        &ql_fixed_income::FabozziCallablePutableOasSpec {
            initial_short_rate: T::from_f64(0.035) + dx0,
            rate_drift_per_year: T::from_f64(0.002) + dx1 * T::from_f64(0.1),
            short_rate_vol: T::from_f64(0.18) + dx2,
            oas_spread: T::from_f64(0.006) + dx3 * T::from_f64(0.2),
            coupon_rate: T::from_f64(0.055),
            call_strike_price: T::from_f64(100.5),
            put_strike_price: T::from_f64(99.5),
            maturity_years: T::from_f64(3.0),
            yield_shift_dy: T::from_f64(0.0025),
        },
    );

    let jlt = ql_credit::evaluate_lando_jlt_markov_rating_migration(
        &ql_credit::LandoJltMarkovMigrationSpec {
            ig_to_hy_rate: T::from_f64(0.045) + dx0,
            ig_to_default_rate: T::from_f64(0.002) + dx1 * T::from_f64(0.05),
            hy_to_ig_rate: T::from_f64(0.030),
            hy_to_ccc_rate: T::from_f64(0.080) + dx2,
            hy_to_default_rate: T::from_f64(0.025) + dx3,
            ccc_to_hy_rate: T::from_f64(0.040),
            ccc_to_default_rate: T::from_f64(0.140),
            risk_premium_multiplier_pi: T::from_f64(1.45),
            recovery_rate: T::from_f64(0.40),
            risk_free_rate: T::from_f64(0.035),
            horizon_years: T::from_f64(3.0),
        },
    );

    let vswap = ql_vol::evaluate_gatheral_bergomi_variance_swap_and_corridor(
        &ql_vol::GatheralBergomiVarianceSwapCorridorSpec {
            forward_price: T::from_f64(100.0) + x[0],
            risk_free_rate: T::from_f64(0.03) + dx1,
            maturity_years: T::from_f64(1.0),
            atm_vol: T::from_f64(0.20) + dx2,
            skew_slope_beta: T::from_f64(-0.12) + dx3,
            smile_curvature_gamma: T::from_f64(0.25),
            strike_grid: vec![
                T::from_f64(70.0),
                T::from_f64(80.0),
                T::from_f64(90.0),
                T::from_f64(100.0),
                T::from_f64(110.0),
                T::from_f64(120.0),
                T::from_f64(130.0),
            ],
            corridor_lower_barrier: T::from_f64(85.0),
            corridor_upper_barrier: T::from_f64(115.0),
        },
    );

    let lsm = ql_pde::evaluate_glasserman_lsm_and_rogers_dual_bound(
        &ql_pde::GlassermanLsmDualUpperBoundSpec {
            spot_price: T::from_f64(98.0) + x[0],
            strike_price: T::from_f64(100.0) + x[1] * T::from_f64(0.5),
            risk_free_rate: T::from_f64(0.04) + dx2,
            volatility: T::from_f64(0.22) + dx3,
            maturity_years: T::from_f64(1.0),
            shock_paths_t1: [
                T::from_f64(-1.35),
                T::from_f64(-0.75),
                T::from_f64(-0.25),
                T::from_f64(0.25),
                T::from_f64(0.75),
                T::from_f64(1.35),
            ],
            shock_paths_t2: [
                T::from_f64(-0.95),
                T::from_f64(0.85),
                T::from_f64(-0.45),
                T::from_f64(0.45),
                T::from_f64(-0.85),
                T::from_f64(0.95),
            ],
        },
    );

    let lob = ql_portfolio::evaluate_cartea_jaimungal_lob_market_making(
        &ql_portfolio::CarteaJaimungalLobMarketMakingSpec {
            mid_price: T::from_f64(100.0) + x[0],
            current_inventory_q: T::from_f64(3.0) + x[1] * T::from_f64(0.5),
            running_inventory_penalty_phi: T::from_f64(0.02) + dx2,
            terminal_inventory_penalty_alpha: T::from_f64(0.05) + dx3,
            risk_aversion_gamma: T::from_f64(0.10),
            asset_volatility: T::from_f64(0.20),
            order_arrival_baseline_a: T::from_f64(12.0),
            lob_depth_decay_kappa: T::from_f64(1.5),
            remaining_horizon_tau: T::from_f64(0.5),
        },
    );

    let clm = ql_portfolio::evaluate_campbell_lo_mackinlay_vr_and_campbell_shiller(
        &ql_portfolio::CampbellLoMackinlayVrPresentValueSpec {
            returns: vec![
                T::from_f64(0.012) + dx0,
                T::from_f64(0.015) + dx1,
                T::from_f64(-0.004) + dx2,
                T::from_f64(0.009) + dx3,
                T::from_f64(0.014),
                T::from_f64(-0.003),
                T::from_f64(0.011),
                T::from_f64(0.013),
            ],
            steady_state_dividend_yield: T::from_f64(0.032) + dx0,
            expected_dividend_growth: T::from_f64(0.045) + dx1,
            expected_discount_rate: T::from_f64(0.078) + dx2,
            dividend_growth_ar1_phi: T::from_f64(0.35),
            discount_rate_ar1_phi: T::from_f64(0.85),
        },
    );

    let dsr = ql_dml::evaluate_lopez_de_prado_deflated_sharpe_and_purged_cv(
        &ql_dml::LopezDePradoDsrPurgedCvSpec {
            observed_sharpe_ratio: T::from_f64(1.45) + x[0] * T::from_f64(0.1),
            sample_length_t: T::from_f64(60.0),
            return_skewness: T::from_f64(-0.65) + dx1,
            return_kurtosis: T::from_f64(4.5) + dx2 * T::from_f64(10.0),
            num_independent_trials_k: T::from_f64(25.0),
            trials_sharpe_std: T::from_f64(0.45) + dx3,
            total_cv_samples_n: T::from_f64(1000.0),
            cv_folds_k: T::from_f64(5.0),
            label_overlap_horizon_h: T::from_f64(5.0),
            embargo_fraction_pct: T::from_f64(0.01),
        },
    );

    let erc = ql_portfolio::evaluate_roncalli_spinu_erc_risk_parity(
        &ql_portfolio::RoncalliSpinuErcRiskParitySpec {
            covariance_3x3: [
                [
                    T::from_f64(0.040) + dx0,
                    T::from_f64(0.008) + dx1,
                    T::from_f64(0.002),
                ],
                [
                    T::from_f64(0.008) + dx1,
                    T::from_f64(0.0225) + dx2,
                    T::from_f64(0.003),
                ],
                [
                    T::from_f64(0.002),
                    T::from_f64(0.003),
                    T::from_f64(0.0064) + dx3,
                ],
            ],
            target_risk_budgets: [
                T::from_f64(1.0 / 3.0),
                T::from_f64(1.0 / 3.0),
                T::from_f64(1.0 / 3.0),
            ],
        },
    );

    let ilm = ql_portfolio::evaluate_ilmanen_carry_rolldown_and_vmc_factors(
        &ql_portfolio::IlmanenCarryRolldownVmcFactorSpec {
            current_yield_yt: T::from_f64(0.045) + dx0,
            rolled_horizon_yield: T::from_f64(0.041) + dx1,
            repo_financing_rate: T::from_f64(0.032) + dx2,
            modified_duration: T::from_f64(7.5),
            bond_convexity: T::from_f64(68.0),
            expected_yield_change: T::from_f64(0.001) + dx3,
            yield_volatility: T::from_f64(0.0085),
            value_style_sharpe: T::from_f64(0.45) + dx0,
            momentum_style_sharpe: T::from_f64(0.50) + dx1,
            carry_style_sharpe: T::from_f64(0.48) + dx2,
            value_momentum_corr_rho: T::from_f64(-0.45),
        },
    );

    let pen = ql_models::evaluate_penman_nissim_dupont_and_reoi_valuation(
        &ql_models::PenmanNissimDuPontReoiValuationSpec {
            net_operating_assets_0: T::from_f64(500.0) + x[0],
            net_financial_obligations_0: T::from_f64(180.0) + x[1],
            sales_revenue_1: T::from_f64(650.0) + x[2],
            after_tax_operating_income_1: T::from_f64(72.0) + x[3],
            after_tax_net_financial_expense_1: T::from_f64(9.0),
            required_return_operations_rho: T::from_f64(0.09),
            perpetual_growth_g: T::from_f64(0.03),
        },
    );

    let mc = ql_models::evaluate_ljungqvist_sargent_mccall_bellman_search(
        &ql_models::LjungqvistSargentMccallSearchSpec {
            offer_states: [
                T::from_f64(40.0) + x[0],
                T::from_f64(55.0) + x[1],
                T::from_f64(72.0) + x[2],
                T::from_f64(95.0) + x[3],
            ],
            offer_probabilities: [
                T::from_f64(0.25),
                T::from_f64(0.35),
                T::from_f64(0.25),
                T::from_f64(0.15),
            ],
            waiting_compensation_c: T::from_f64(32.0) + x[0] * T::from_f64(0.5),
            discount_factor_beta: T::from_f64(0.90),
        },
    );

    [
        csa.ctd_csa_discounted_pv,
        oas.callable_bond_fair_value,
        jlt.ig_credit_spread_bps,
        vswap.replicated_volatility_strike,
        lsm.lsm_control_variate_price,
        lob.reservation_mid_price,
        clm.equilibrium_log_dividend_price_ratio,
        dsr.deflated_sharpe_ratio_dsr,
        erc.erc_portfolio_volatility,
        ilm.total_expected_excess_return,
        pen.intrinsic_common_equity_value,
        mc.reservation_threshold_w_bar,
    ]
}

def_dual4_benchmark! { [12] benchmark_brigo_csa_ctd_fabozzi_callable_oas_lando_jlt_migration_gatheral_corridor_varswap_glasserman_lsm_rogers_dual_cartea_lob_mm_lo_mackinlay_vr_lopez_dsr_purged_cv_roncalli_spinu_erc_ilmanen_vmc_penman_reoi_mccall_bellman => "48_brigo_csa_ctd_fabozzi_callable_oas_lando_jlt_migration_gatheral_corridor_varswap_glasserman_lsm_rogers_dual_cartea_lob_mm_lo_mackinlay_vr_lopez_dsr_purged_cv_roncalli_spinu_erc_ilmanen_vmc_penman_reoi_mccall_bellman", "Multi-CSA-CTD / Callable-OAS / JLT-Migration / Corridor-VarSwap / LSM-Rogers-Dual / Cartea-LOB-MM / Lo-MacKinlay-VR / Lopez-DSR-PurgedCV / Roncalli-ERC / Ilmanen-VMC / Penman-ReOI / McCall-Bellman AD", 1e-4, brigo_csa_ctd_fabozzi_callable_oas_lando_jlt_migration_gatheral_corridor_varswap_glasserman_lsm_rogers_dual_cartea_lob_mm_lo_mackinlay_vr_lopez_dsr_purged_cv_roncalli_spinu_erc_ilmanen_vmc_penman_reoi_mccall_bellman_workloads }

pub fn brigo_nss_krd_tuckman_tips_floor_schonbucher_rmv_rt_rfv_gatheral_sticky_lv_gregory_simm_ccp_mva_schwartz_smith_kalman_wystup_fx_dnt_bouzoubaa_timer_meucci_bl_woodbury_gueant_ac_sinh_zou_elastic_net_nk_ree_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let s = T::from_f64(0.005);
    let dx0 = x[0] * s;
    let dx1 = x[1] * s;
    let dx2 = x[2] * s;
    let dx3 = x[3] * s;

    let nss = ql_curves::evaluate_brigo_tuckman_nss_and_key_rate_durations(
        &ql_curves::BrigoTuckmanNssKeyRateDurationSpec {
            beta0_level: T::from_f64(0.045) + dx0,
            beta1_slope: T::from_f64(-0.015) + dx1,
            beta2_hump1: T::from_f64(0.018) + dx2,
            beta3_hump2: T::from_f64(-0.008) + dx3,
            tau1_decay: T::from_f64(1.8),
            tau2_decay: T::from_f64(5.5),
            eval_maturity: T::from_f64(4.0),
            cashflow_weights_2y_5y_10y: [T::from_f64(0.25), T::from_f64(0.35), T::from_f64(0.40)],
        },
    );

    let tips = ql_fixed_income::evaluate_tuckman_fabozzi_tips_deflation_floor_and_bei(
        &ql_fixed_income::TuckmanFabozziTipsDeflationFloorSpec {
            base_cpi_index: T::from_f64(295.0),
            current_cpi_index: T::from_f64(300.0) + x[0],
            nominal_treasury_yield: T::from_f64(0.042) + dx1,
            real_tips_yield: T::from_f64(0.019) + dx2,
            real_coupon_rate: T::from_f64(0.0175),
            cpi_volatility: T::from_f64(0.025) + dx3,
            inflation_risk_premium: T::from_f64(0.003),
            tips_liquidity_premium: T::from_f64(0.0015),
            maturity_years: T::from_f64(5.0),
        },
    );

    let rec = ql_credit::evaluate_schonbucher_lando_rmv_rt_rfv_recovery_triangle(
        &ql_credit::SchonbucherLandoRecoveryConventionSpec {
            par_amount: T::from_f64(100.0),
            risk_free_rate: T::from_f64(0.04) + dx0,
            hazard_rate_lambda: T::from_f64(0.035) + dx1,
            recovery_rate: T::from_f64(0.40) + dx2,
            coupon_rate: T::from_f64(0.05) + dx3,
            maturity_years: T::from_f64(5.0),
        },
    );

    let slv = ql_vol::evaluate_gatheral_bergomi_sticky_vs_local_vol_delta(
        &ql_vol::GatheralBergomiStickyLocalVolDeltaSpec {
            spot_price: T::from_f64(100.0) + x[0],
            strike_price: T::from_f64(100.0) + x[1],
            risk_free_rate: T::from_f64(0.03) + dx2,
            dividend_yield: T::from_f64(0.01),
            forward_start_t1: T::from_f64(0.5),
            maturity_t2: T::from_f64(1.5),
            atm_vol: T::from_f64(0.20) + dx3,
            log_moneyness_skew_s0: T::from_f64(-0.15),
            sv_mean_reversion_kappa: T::from_f64(1.2),
        },
    );

    let mva = ql_xva::evaluate_gregory_bilateral_simm_vs_ccp_mva(
        &ql_xva::GregoryBilateralSimmVsCcpMvaSpec {
            portfolio_annual_volatility: T::from_f64(15.0) + x[0],
            bilateral_mpor_years: T::from_f64(10.0 / 250.0),
            ccp_mpor_years: T::from_f64(5.0 / 250.0),
            exposure_decay_kappa: T::from_f64(0.12) + dx1,
            im_funding_spread: T::from_f64(0.0085) + dx2,
            cpty_hazard_rate: T::from_f64(0.015) + dx3,
            cpty_lgd: T::from_f64(0.60),
            risk_free_rate: T::from_f64(0.035),
            ccp_default_fund_contribution: T::from_f64(0.35),
            capital_hurdle_rate: T::from_f64(0.10),
            maturity_years: T::from_f64(5.0),
        },
    );

    let ss = ql_commodities::evaluate_schwartz_smith_two_factor_and_kalman_update(
        &ql_commodities::SchwartzSmithTwoFactorKalmanSpec {
            prior_short_term_chi0: T::from_f64(0.08) + dx0,
            prior_equilibrium_xi0: T::from_f64(4.20) + dx1,
            mean_reversion_kappa: T::from_f64(1.4) + dx2,
            equilibrium_drift_mu: T::from_f64(0.01),
            short_term_vol_sigma_chi: T::from_f64(0.28) + dx3,
            equilibrium_vol_sigma_xi: T::from_f64(0.14),
            factor_correlation_rho: T::from_f64(0.30),
            maturity_years: T::from_f64(1.0),
            prior_var_p11: T::from_f64(0.04),
            prior_var_p22: T::from_f64(0.02),
            observed_log_futures: T::from_f64(4.32),
            measurement_noise_var_r: T::from_f64(0.005),
        },
    );

    let dnt = ql_fx::evaluate_wystup_clark_fx_double_no_touch_vanna_volga(
        &ql_fx::WystupClarkFxDoubleNoTouchSpec {
            spot_fx: T::from_f64(1.08) + dx0,
            lower_barrier_l: T::from_f64(1.02),
            upper_barrier_u: T::from_f64(1.15),
            domestic_rate: T::from_f64(0.04) + dx1,
            foreign_rate: T::from_f64(0.025) + dx2,
            atm_vol: T::from_f64(0.085) + dx3,
            risk_reversal_25d: T::from_f64(-0.012),
            butterfly_25d: T::from_f64(0.0035),
            overhedge_survival_weight: T::from_f64(0.65),
            maturity_years: T::from_f64(0.5),
        },
    );

    let tmr = ql_exotics::evaluate_bouzoubaa_timer_option_variance_clock(
        &ql_exotics::BouzoubaaTimerOptionVarianceClockSpec {
            spot_price: T::from_f64(100.0) + x[0],
            strike_price: T::from_f64(100.0) + x[1],
            risk_free_rate: T::from_f64(0.02) + dx2,
            target_budget_vol: T::from_f64(0.16) + dx3,
            nominal_horizon_years: T::from_f64(1.0),
            market_implied_vol: T::from_f64(0.22),
            expected_realized_vol: T::from_f64(0.20),
            vol_of_vol_xi: T::from_f64(0.30),
        },
    );

    let bl = ql_portfolio::evaluate_meucci_black_litterman_woodbury_equivalence(
        &ql_portfolio::MeucciBlackLittermanWoodburySpec {
            covariance_3x3: [
                [
                    T::from_f64(0.040) + dx0,
                    T::from_f64(0.010),
                    T::from_f64(0.004),
                ],
                [
                    T::from_f64(0.010),
                    T::from_f64(0.025) + dx1,
                    T::from_f64(0.005),
                ],
                [
                    T::from_f64(0.004),
                    T::from_f64(0.005),
                    T::from_f64(0.010) + dx2,
                ],
            ],
            market_cap_weights: [T::from_f64(0.50), T::from_f64(0.30), T::from_f64(0.20)],
            risk_aversion_delta: T::from_f64(2.5),
            tau_scalar: T::from_f64(0.05),
            view_pick_vector: [T::one(), -T::one(), T::zero()],
            view_target_q: T::from_f64(0.045) + dx3,
            view_uncertainty_omega: T::from_f64(0.0015),
        },
    );

    let ac = ql_portfolio::evaluate_gueant_almgren_chriss_hyperbolic_liquidation(
        &ql_portfolio::GueantAlmgrenChrissHyperbolicSpec {
            initial_inventory_x0: T::from_f64(100.0) + x[0],
            horizon_years_t: T::from_f64(0.25),
            temporary_impact_eta: T::from_f64(0.002) + dx1 * T::from_f64(0.1),
            permanent_impact_gamma: T::from_f64(0.0005),
            asset_volatility_sigma: T::from_f64(0.30) + dx2,
            risk_aversion_lambda: T::from_f64(0.15) + dx3,
        },
    );

    let enet = ql_dml::evaluate_hastie_zou_elastic_net_and_grouping(
        &ql_dml::HastieZouElasticNetGroupingSpec {
            collinear_rho01: T::from_f64(0.92),
            feature_target_corrs: [
                T::from_f64(0.68) + dx0,
                T::from_f64(0.65) + dx1,
                T::from_f64(0.42) + dx2,
            ],
            lasso_penalty_lambda1: T::from_f64(0.08),
            ridge_penalty_lambda2: T::from_f64(0.25) + dx3,
        },
    );

    let nk = ql_models::evaluate_ljungqvist_new_keynesian_three_equation_ree(
        &ql_models::LjungqvistNewKeynesianReeSpec {
            risk_aversion_sigma: T::from_f64(1.5) + dx0,
            discount_factor_beta: T::from_f64(0.99),
            calvo_phillips_kappa: T::from_f64(0.15) + dx1,
            taylor_inflation_phi_pi: T::from_f64(1.50) + dx2,
            taylor_output_phi_y: T::from_f64(0.125) + dx3,
            natural_rate_persistence_rho: T::from_f64(0.80),
            natural_rate_shock_rn: T::from_f64(0.015),
        },
    );

    [
        nss.total_fisher_weil_duration,
        tips.floored_tips_fair_value,
        rec.rfv_coupon_bond_fair_value,
        slv.dupire_local_vol_delta,
        mva.central_clearing_xva_savings,
        ss.posterior_fitted_log_futures,
        dnt.smile_adjusted_dnt_pv,
        tmr.timer_call_fair_value,
        bl.posterior_view_expected_return,
        ac.optimal_mean_variance_objective,
        enet.elastic_net_objective_value,
        nk.equilibrium_policy_rate,
    ]
}

def_dual4_benchmark! { [12] benchmark_brigo_nss_krd_tuckman_tips_floor_schonbucher_rmv_rt_rfv_gatheral_sticky_lv_gregory_simm_ccp_mva_schwartz_smith_kalman_wystup_fx_dnt_bouzoubaa_timer_meucci_bl_woodbury_gueant_ac_sinh_zou_elastic_net_nk_ree => "49_brigo_nss_krd_tuckman_tips_floor_schonbucher_rmv_rt_rfv_gatheral_sticky_lv_gregory_simm_ccp_mva_schwartz_smith_kalman_wystup_fx_dnt_bouzoubaa_timer_meucci_bl_woodbury_gueant_ac_sinh_zou_elastic_net_nk_ree", "NSS-KRD / TIPS-Floor-BEI / RMV-RT-RFV / Sticky-LocalVol / SIMM-CCP-MVA / Schwartz-Smith-KF / FX-DNT-VV / Timer-VarClock / BL-Woodbury / AC-Sinh-Liq / ElasticNet-Group / NK-DSGE-REE AD", 1e-4, brigo_nss_krd_tuckman_tips_floor_schonbucher_rmv_rt_rfv_gatheral_sticky_lv_gregory_simm_ccp_mva_schwartz_smith_kalman_wystup_fx_dnt_bouzoubaa_timer_meucci_bl_woodbury_gueant_ac_sinh_zou_elastic_net_nk_ree_workloads }

pub fn hagan_west_tension_duffie_lando_pac_cmo_fama_macbeth_shanken_gatheral_asvi_bgk_discrete_barrier_bouchaud_cross_impact_karnosky_singer_merton_jump_campbell_viceira_ohlson_lid_griewank_revolve_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let s = T::from_f64(0.005);
    let dx0 = x[0] * s;
    let dx1 = x[1] * s;
    let dx2 = x[2] * s;
    let dx3 = x[3] * s;

    let hwt = ql_curves::evaluate_hagan_west_tension_convex_forward_curve(
        &ql_curves::HaganWestTensionCurveSpec {
            pillar_intervals: [
                T::from_f64(1.0),
                T::from_f64(1.0),
                T::from_f64(2.0),
                T::from_f64(3.0),
            ],
            discrete_forwards: [
                T::from_f64(0.032) + dx0,
                T::from_f64(0.038) + dx1,
                T::from_f64(0.044) + dx2,
                T::from_f64(0.046) + dx3,
            ],
            tension_lambda: T::from_f64(1.5),
            eval_coord_x: T::from_f64(0.35),
        },
    );

    let dl = ql_credit::evaluate_duffie_lando_noisy_accounting_credit_spread(
        &ql_credit::DuffieLandoNoisyCreditSpec {
            reported_log_distance_x_hat: T::from_f64(0.45) + dx0,
            initial_log_distance_x0: T::from_f64(0.55) + dx1,
            asset_volatility_sigma: T::from_f64(0.25) + dx2,
            risk_free_rate: T::from_f64(0.04) + dx3,
            payout_rate_delta: T::from_f64(0.015),
            report_age_t0: T::from_f64(0.5),
            accounting_noise_std_a: T::from_f64(0.18),
            recovery_rate: T::from_f64(0.40),
            horizon_tau: T::from_f64(2.0),
        },
    );

    let pac = ql_fixed_income::evaluate_fabozzi_pac_companion_cmo_waterfall(
        &ql_fixed_income::FabozziPacCompanionCmoSpec {
            initial_pool_balance: T::from_f64(100.0) + x[0],
            wac_coupon: T::from_f64(0.06) + dx1,
            tranche_coupon: T::from_f64(0.055) + dx2,
            psa_lower_band: T::from_f64(100.0),
            psa_upper_band: T::from_f64(250.0),
            realized_psa_speed: T::from_f64(165.0),
            discount_yield: T::from_f64(0.045) + dx3,
        },
    );

    let fm = ql_portfolio::evaluate_campbell_fama_macbeth_and_shanken_eiv(
        &ql_portfolio::CampbellFamaMacbethShankenSpec {
            asset_mean_excess_returns: [
                T::from_f64(0.045) + dx0,
                T::from_f64(0.062) + dx1,
                T::from_f64(0.078) + dx2,
                T::from_f64(0.095) + dx3,
            ],
            estimated_factor_betas: [
                T::from_f64(0.70),
                T::from_f64(0.95),
                T::from_f64(1.20),
                T::from_f64(1.45),
            ],
            idiosyncratic_var_sigma_eps2: T::from_f64(0.015),
            factor_var_sigma_f2: T::from_f64(0.022),
            sample_periods_t: T::from_f64(120.0),
        },
    );

    let svi = ql_vol::evaluate_gatheral_jacquier_arbitrage_free_svi_density(
        &ql_vol::GatheralJacquierSviDensitySpec {
            forward_price: T::from_f64(100.0) + x[0],
            strike_price: T::from_f64(102.0) + x[1],
            expiry_years: T::from_f64(1.0),
            svi_a: T::from_f64(0.015) + dx2,
            svi_b: T::from_f64(0.12) + dx3,
            svi_rho: T::from_f64(-0.35),
            svi_m: T::from_f64(0.02),
            svi_sigma: T::from_f64(0.22),
        },
    );

    let bgk = ql_models::evaluate_broadie_glasserman_kou_discrete_barrier_lookback(
        &ql_models::BroadieGlassermanKouDiscreteBarrierSpec {
            spot_price: T::from_f64(100.0) + x[0],
            strike_price: T::from_f64(100.0) + x[1],
            down_barrier_h: T::from_f64(90.0),
            risk_free_rate: T::from_f64(0.04) + dx2,
            dividend_yield: T::from_f64(0.01),
            volatility: T::from_f64(0.22) + dx3,
            maturity_years: T::from_f64(1.0),
            monitoring_steps_m: T::from_f64(50.0),
        },
    );

    let ci = ql_portfolio::evaluate_bouchaud_cross_impact_eigenmode_execution(
        &ql_portfolio::BouchaudCrossImpactEigenmodeSpec {
            parent_order_q1: T::from_f64(50.0) + x[0],
            parent_order_q2: T::from_f64(30.0) + x[1],
            self_impact_lambda1: T::from_f64(0.04) + dx2,
            self_impact_lambda2: T::from_f64(0.03) + dx3,
            cross_impact_lambda12: T::from_f64(0.015),
            resilience_decay_rho: T::from_f64(0.60),
            risk_aversion_gamma: T::from_f64(0.10),
            asset_volatility: T::from_f64(0.20),
        },
    );

    let ks = ql_portfolio::evaluate_karnosky_singer_multicurrency_attribution(
        &ql_portfolio::KarnoskySingerMultiCurrencySpec {
            port_asset_weights: [T::from_f64(0.45), T::from_f64(0.35), T::from_f64(0.20)],
            bench_asset_weights: [T::from_f64(0.40), T::from_f64(0.35), T::from_f64(0.25)],
            port_fx_weights: [T::from_f64(0.50), T::from_f64(0.30), T::from_f64(0.20)],
            bench_fx_weights: [T::from_f64(0.40), T::from_f64(0.35), T::from_f64(0.25)],
            local_port_returns: [
                T::from_f64(0.065) + dx0,
                T::from_f64(0.048) + dx1,
                T::from_f64(0.032) + dx2,
            ],
            local_bench_returns: [T::from_f64(0.058), T::from_f64(0.045), T::from_f64(0.035)],
            local_eurodeposit_rates: [
                T::from_f64(0.040),
                T::from_f64(0.028),
                T::from_f64(0.012) + dx3,
            ],
            base_cash_rate: T::from_f64(0.040),
            spot_fx_returns: [T::zero(), T::from_f64(0.015), T::from_f64(-0.012)],
        },
    );

    let mjd = ql_levy::evaluate_cont_tankov_merton_jump_diffusion(
        &ql_levy::ContTankovMertonJumpDiffusionSpec {
            spot_price: T::from_f64(100.0) + x[0],
            strike_price: T::from_f64(105.0) + x[1],
            risk_free_rate: T::from_f64(0.035) + dx2,
            dividend_yield: T::from_f64(0.01),
            diffusion_vol_sigma: T::from_f64(0.16) + dx3,
            jump_intensity_lambda: T::from_f64(0.75),
            log_jump_mean_mu: T::from_f64(-0.06),
            log_jump_std_delta: T::from_f64(0.14),
            maturity_years: T::from_f64(1.0),
        },
    );

    let cv = ql_portfolio::evaluate_campbell_viceira_intertemporal_hedging_saa(
        &ql_portfolio::CampbellViceiraIntertemporalSaaSpec {
            current_expected_excess_return_xt: T::from_f64(0.055) + dx0,
            long_run_excess_return_xbar: T::from_f64(0.050) + dx1,
            predictor_persistence_phi: T::from_f64(0.88),
            return_volatility_sigma_r: T::from_f64(0.16) + dx2,
            predictor_volatility_sigma_x: T::from_f64(0.035) + dx3,
            return_predictor_corr_rho: T::from_f64(-0.68),
            relative_risk_aversion_gamma: T::from_f64(4.0),
            wealth_consumption_rho_w: T::from_f64(0.96),
        },
    );

    let ohl = ql_models::evaluate_ohlson_penman_linear_information_dynamics(
        &ql_models::OhlsonPenmanLinearInfoDynamicsSpec {
            current_book_value_bt: T::from_f64(100.0) + x[0],
            current_earnings_xt: T::from_f64(14.5) + x[1],
            current_dividends_dt: T::from_f64(4.5),
            other_information_shock_nu: T::from_f64(1.8) + dx2,
            cost_of_equity_re: T::from_f64(0.09) + dx3,
            abnormal_earnings_persistence_omega: T::from_f64(0.62),
            other_info_persistence_gamma: T::from_f64(0.45),
        },
    );

    let rev = ql_ad::evaluate_griewank_revolve_checkpointed_bsb_pde_adjoint(
        &ql_ad::GriewankRevolveBsbAdjointSpec {
            spot_price: T::from_f64(100.0) + x[0],
            strike_price: T::from_f64(100.0) + x[1],
            risk_free_rate: T::from_f64(0.03) + dx2,
            sigma_min: T::from_f64(0.15),
            sigma_max: T::from_f64(0.25) + dx3,
            bsb_switching_steepness: T::from_f64(2.0),
            maturity_years: T::from_f64(0.5),
        },
    );

    [
        hwt.zero_coupon_bond_price,
        dl.noisy_credit_spread_bps,
        pac.pac_tranche_pv,
        fm.factor_risk_premium_gamma1,
        svi.breeden_litzenberger_pdf,
        bgk.discrete_bgk_down_and_out_call,
        ci.total_cross_impact_execution_cost,
        ks.total_active_base_return,
        mjd.merton_jump_diffusion_call,
        cv.total_strategic_equity_allocation,
        ohl.lid_intrinsic_equity_value,
        rev.primal_bsb_option_value,
    ]
}

def_dual4_benchmark! { [12] benchmark_hagan_west_tension_duffie_lando_pac_cmo_fama_macbeth_shanken_gatheral_asvi_bgk_discrete_barrier_bouchaud_cross_impact_karnosky_singer_merton_jump_campbell_viceira_ohlson_lid_griewank_revolve => "50_hagan_west_tension_duffie_lando_pac_cmo_fama_macbeth_shanken_gatheral_asvi_bgk_discrete_barrier_bouchaud_cross_impact_karnosky_singer_merton_jump_campbell_viceira_ohlson_lid_griewank_revolve", "Hagan-West-Tension / Duffie-Lando / PAC-CMO / Fama-MacBeth-Shanken / Gatheral-aSVI / BGK-Barrier / Cross-Impact / Karnosky-Singer / Merton-Jump / Campbell-Viceira / Ohlson-LID / Revolve-BSB AD", 1e-4, hagan_west_tension_duffie_lando_pac_cmo_fama_macbeth_shanken_gatheral_asvi_bgk_discrete_barrier_bouchaud_cross_impact_karnosky_singer_merton_jump_campbell_viceira_ohlson_lid_griewank_revolve_workloads }

pub fn brigo_xccy_mtm_fabozzi_spec_pool_io_po_lando_marshall_olkin_gatheral_vix_vvix_gregory_wwr_cva_geman_gibson_schwartz_clark_fx_fva_rubinstein_chooser_grinold_flam_tc_meucci_es_euler_james_stein_sure_campbell_cochrane_habit_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let s = T::from_f64(0.005);
    let dx0 = x[0] * s;
    let dx1 = x[1] * s;
    let dx2 = x[2] * s;
    let dx3 = x[3] * s;

    let xccy = ql_curves::evaluate_brigo_xccy_mtm_collateralized_basis_curve(
        &ql_curves::BrigoXccyMtmBasisCurveSpec {
            spot_fx_s0: T::from_f64(1.08) + dx0,
            domestic_csa_rate_rd: T::from_f64(0.048) + dx1,
            foreign_local_ois_rate_rf: T::from_f64(0.032) + dx2,
            fx_forward_quote_f0t: T::from_f64(1.11) + dx3,
            mtm_xccy_par_basis_spread_bm: T::from_f64(-0.0025),
            fx_vol_sigma_s: T::from_f64(0.09),
            foreign_rate_vol_sigma_rf: T::from_f64(0.008),
            fx_rate_corr_rho: T::from_f64(-0.35),
            maturity_years_t: T::from_f64(2.0),
        },
    );

    let iopo = ql_fixed_income::evaluate_fabozzi_specified_pool_io_po_payup(
        &ql_fixed_income::FabozziSpecifiedPoolIoPoSpec {
            par_notional: T::from_f64(100.0) + x[0],
            wac_coupon: T::from_f64(0.065) + dx1,
            pass_through_coupon: T::from_f64(0.060),
            current_mortgage_rate: T::from_f64(0.048) + dx2,
            discount_yield: T::from_f64(0.042) + dx3,
            base_turnover_cpr: T::from_f64(0.06),
            max_refi_cpr: T::from_f64(0.42),
            s_curve_steepness_kappa: T::from_f64(120.0),
            spec_pool_burnout_dampener: T::from_f64(0.45),
        },
    );

    let mo = ql_credit::evaluate_lando_marshall_olkin_fatal_shock_basket(
        &ql_credit::LandoMarshallOlkinContagionSpec {
            idiosyncratic_intensity_lambda1: T::from_f64(0.018) + dx0,
            idiosyncratic_intensity_lambda2: T::from_f64(0.024) + dx1,
            fatal_common_shock_lambda12: T::from_f64(0.012) + dx2,
            recovery_rate: T::from_f64(0.40),
            risk_free_rate: T::from_f64(0.035) + dx3,
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let vix = ql_vol::evaluate_gatheral_bergomi_vix_futures_and_vvix_smile(
        &ql_vol::GatheralBergomiVixVvixSpec {
            forward_variance_swap_var: T::from_f64(0.0484) + dx0,
            vvix_vol_of_vol_omega: T::from_f64(0.85) + dx1,
            vix_option_strike_k: T::from_f64(0.21) + dx2,
            risk_free_rate: T::from_f64(0.04) + dx3,
            expiry_years_t: T::from_f64(0.25),
        },
    );

    let wwr = ql_xva::evaluate_gregory_hull_white_wrong_way_risk_cva(
        &ql_xva::GregoryHullWhiteWwrCvaSpec {
            baseline_exposure_mu: T::from_f64(12.0) + x[0],
            exposure_volatility_sigma_x: T::from_f64(18.0) + x[1],
            baseline_hazard_rate_lambda0: T::from_f64(0.025) + dx2,
            log_intensity_vol_sigma_lambda: T::from_f64(0.65),
            exposure_credit_corr_rho: T::from_f64(0.55) + dx3,
            recovery_rate: T::from_f64(0.40),
            risk_free_rate: T::from_f64(0.035),
            maturity_years_t: T::from_f64(3.0),
        },
    );

    let gs = ql_commodities::evaluate_geman_gibson_schwartz_commodity_futures(
        &ql_commodities::GemanGibsonSchwartzSpec {
            spot_price_s0: T::from_f64(82.0) + x[0],
            convenience_yield_delta0: T::from_f64(0.14) + dx1,
            long_run_convenience_alpha: T::from_f64(0.08) + dx2,
            mean_reversion_kappa: T::from_f64(1.4),
            spot_volatility_sigma1: T::from_f64(0.34) + dx3,
            convenience_volatility_sigma2: T::from_f64(0.26),
            spot_convenience_corr_rho: T::from_f64(0.65),
            risk_free_rate: T::from_f64(0.04),
            maturity_years_tau: T::from_f64(1.5),
        },
    );

    let fva = ql_fx::evaluate_clark_fx_forward_volatility_agreement(
        &ql_fx::ClarkFxForwardVolAgreementSpec {
            spot_fx: T::from_f64(1.08) + dx0,
            domestic_rate_rd: T::from_f64(0.045) + dx1,
            foreign_rate_rf: T::from_f64(0.030),
            front_expiry_t1: T::from_f64(0.5),
            back_expiry_t2: T::from_f64(1.5),
            atm_vol_t1: T::from_f64(0.085) + dx2,
            atm_vol_t2: T::from_f64(0.098) + dx3,
            smile_convexity_adj_bps: T::from_f64(-18.0),
        },
    );

    let ch = ql_exotics::evaluate_rubinstein_simple_chooser_option(
        &ql_exotics::RubinsteinChooserOptionSpec {
            spot_price: T::from_f64(100.0) + x[0],
            strike_price: T::from_f64(100.0) + x[1],
            risk_free_rate: T::from_f64(0.05) + dx2,
            dividend_yield: T::from_f64(0.02),
            volatility: T::from_f64(0.24) + dx3,
            choice_date_tc: T::from_f64(0.4),
            final_maturity_t: T::from_f64(1.0),
        },
    );

    let flam = ql_portfolio::evaluate_grinold_kahn_flam_with_transfer_coefficient(
        &ql_portfolio::GrinoldKahnFlamTransferSpec {
            information_coefficient_ic: T::from_f64(0.06) + dx0,
            nominal_breadth_n: T::from_f64(200.0),
            cross_sectional_signal_corr_rho: T::from_f64(0.12) + dx1,
            active_weights_std_adj: [
                T::from_f64(0.45) + dx2,
                T::from_f64(0.30) + dx3,
                T::from_f64(-0.20),
            ],
            unconstrained_optimal_weights_std: [
                T::from_f64(0.55),
                T::from_f64(0.25),
                T::from_f64(-0.35),
            ],
            active_risk_aversion_lambda: T::from_f64(2.5),
        },
    );

    let es = ql_portfolio::evaluate_meucci_expected_shortfall_euler_decomposition(
        &ql_portfolio::MeucciExpectedShortfallEulerSpec {
            weights: [
                T::from_f64(0.45) + dx0,
                T::from_f64(0.35) + dx1,
                T::from_f64(0.20) - dx0 - dx1,
            ],
            expected_returns: [T::from_f64(0.06), T::from_f64(0.05), T::from_f64(0.035)],
            asset_volatilities: [
                T::from_f64(0.18) + dx2,
                T::from_f64(0.15) + dx3,
                T::from_f64(0.10),
            ],
            pairwise_corr_rho: T::from_f64(0.35),
            confidence_alpha: T::from_f64(0.975),
            normal_quantile_z_alpha: T::from_f64(1.959963984540054),
            portfolio_skewness_gamma1: T::from_f64(-0.45),
            portfolio_excess_kurtosis_gamma2: T::from_f64(1.5),
        },
    );

    let js = ql_dml::evaluate_hastie_james_stein_empirical_bayes_sure(
        &ql_dml::HastieJamesSteinSureSpec {
            sample_means_y: [
                T::from_f64(0.08) + dx0,
                T::from_f64(0.03) + dx1,
                T::from_f64(-0.02) + dx2,
                T::from_f64(0.11) + dx3,
            ],
            grand_prior_target_mu0: T::from_f64(0.04),
            noise_variance_sigma2: T::from_f64(0.0025),
            singular_values_squared: [
                T::from_f64(4.2),
                T::from_f64(2.5),
                T::from_f64(1.1),
                T::from_f64(0.4),
            ],
            ridge_penalty_lambda: T::from_f64(0.8),
        },
    );

    let cc = ql_models::evaluate_campbell_cochrane_external_habit_sdf(
        &ql_models::CampbellCochraneExternalHabitSpec {
            utility_curvature_gamma: T::from_f64(2.0) + dx0,
            consumption_growth_mean_gc: T::from_f64(0.0189) + dx1,
            consumption_growth_vol_sigmac: T::from_f64(0.015) + dx2,
            log_surplus_persistence_phis: T::from_f64(0.87),
            subjective_discount_rate_rho_time: T::from_f64(0.0116),
            current_log_surplus_deviation_ds: T::from_f64(-0.12) + dx3,
        },
    );

    [
        xccy.fx_implied_foreign_csa_df_pf,
        iopo.specified_pool_payup_32nds,
        mo.second_to_default_par_spread_bps,
        vix.black76_vix_call_price,
        wwr.wwr_adjusted_cva,
        gs.gibson_schwartz_futures_price,
        fva.forward_start_atm_straddle_pct,
        ch.rubinstein_chooser_price,
        flam.expected_value_added_va,
        es.cornish_fisher_tail_es,
        js.stein_unbiased_risk_estimate_sure,
        cc.conditional_equity_risk_premium,
    ]
}

def_dual4_benchmark! { [12] benchmark_brigo_xccy_mtm_fabozzi_spec_pool_io_po_lando_marshall_olkin_gatheral_vix_vvix_gregory_wwr_cva_geman_gibson_schwartz_clark_fx_fva_rubinstein_chooser_grinold_flam_tc_meucci_es_euler_james_stein_sure_campbell_cochrane_habit => "51_brigo_xccy_mtm_fabozzi_spec_pool_io_po_lando_marshall_olkin_gatheral_vix_vvix_gregory_wwr_cva_geman_gibson_schwartz_clark_fx_fva_rubinstein_chooser_grinold_flam_tc_meucci_es_euler_james_stein_sure_campbell_cochrane_habit", "XCCY-MtM-Basis / Spec-Pool-IO-PO / Marshall-Olkin / VIX-VVIX-Smile / WWR-CVA / Gibson-Schwartz / FX-FVA / Chooser / FLAM-TC / ES-Euler / James-Stein-SURE / Campbell-Cochrane AD", 1e-4, brigo_xccy_mtm_fabozzi_spec_pool_io_po_lando_marshall_olkin_gatheral_vix_vvix_gregory_wwr_cva_geman_gibson_schwartz_clark_fx_fva_rubinstein_chooser_grinold_flam_tc_meucci_es_euler_james_stein_sure_campbell_cochrane_habit_workloads }

pub fn brigo_ois_fallback_fabozzi_collared_frn_schonbucher_cds_swaption_fep_bergomi_2f_skew_gregory_sa_ccr_ead_eydeland_spark_spread_wystup_prdc_geske_compound_qian_alpha_decay_roncalli_enb_johansen_vecm_bansal_yaron_lrr_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let s = T::from_f64(0.005);
    let dx0 = x[0] * s;
    let dx1 = x[1] * s;
    let dx2 = x[2] * s;
    let dx3 = x[3] * s;

    let ois = ql_curves::evaluate_brigo_ois_compounded_in_arrears_and_fallback(
        &ql_curves::BrigoOisInArrearsFallbackSpec {
            ois_df_start_p0t1: T::from_f64(0.960) + dx0,
            ois_df_end_p0t2: T::from_f64(0.938) + dx1,
            accrual_year_fraction_delta: T::from_f64(0.5),
            short_rate_vol_sigma_r: T::from_f64(0.012) + dx2,
            mean_reversion_a: T::from_f64(0.15),
            isda_historical_fallback_spread: T::from_f64(0.0026161),
            realized_accrued_rfr_rate: T::from_f64(0.049) + dx3,
            elapsed_accrual_fraction_w: T::from_f64(0.4),
        },
    );

    let frn = ql_fixed_income::evaluate_fabozzi_collared_frn_discount_margin(
        &ql_fixed_income::FabozziCollaredFrnDiscountMarginSpec {
            par_face: T::from_f64(100.0) + x[0],
            index_rate_r: T::from_f64(0.042) + dx1,
            quoted_margin_qm: T::from_f64(0.012),
            discount_margin_dm: T::from_f64(0.015) + dx2,
            cap_strike: T::from_f64(0.065),
            floor_strike: T::from_f64(0.035),
            rate_normal_vol_sigma: T::from_f64(0.011) + dx3,
            time_to_next_reset_tau1: T::from_f64(0.25),
        },
    );

    let cdsw = ql_credit::evaluate_schonbucher_cds_swaption_and_fep(
        &ql_credit::SchonbucherCdsSwaptionFepSpec {
            hazard_rate_lambda: T::from_f64(0.022) + dx0,
            recovery_rate: T::from_f64(0.40),
            risk_free_rate: T::from_f64(0.035) + dx1,
            option_expiry_te: T::from_f64(1.0),
            swap_tenor_tm: T::from_f64(5.0),
            strike_spread_k: T::from_f64(0.013) + dx2,
            spread_lognormal_vol_sigma: T::from_f64(0.45) + dx3,
        },
    );

    let berg = ql_vol::evaluate_bergomi_two_factor_skew_term_structure(
        &ql_vol::BergomiTwoFactorSkewTermStructureSpec {
            flat_forward_variance_xi0: T::from_f64(0.04) + dx0,
            vol_of_vol_omega: T::from_f64(1.8) + dx1,
            mixing_weight_theta: T::from_f64(0.35),
            fast_mean_reversion_k1: T::from_f64(6.5),
            slow_mean_reversion_k2: T::from_f64(0.35),
            factor_corr_rho12: T::from_f64(0.25),
            spot_fast_corr_rho_s1: T::from_f64(-0.75) + dx2,
            spot_slow_corr_rho_s2: T::from_f64(-0.45) + dx3,
            maturity_years_t: T::from_f64(3.0),
        },
    );

    let saccr =
        ql_xva::evaluate_gregory_sa_ccr_regulatory_ead(&ql_xva::GregorySaCcrRegulatoryEadSpec {
            trade_notional_d: T::from_f64(1000.0) + x[0],
            current_mtm_value_v: T::from_f64(-8.0) + x[1],
            posted_collateral_c: T::from_f64(4.0),
            swap_start_years_s: T::from_f64(1.0),
            swap_end_years_e: T::from_f64(6.0),
            forward_rate_p: T::from_f64(0.038) + dx2,
            option_strike_k: T::from_f64(0.035),
            supervisory_option_vol: T::from_f64(0.50) + dx3,
            supervisory_factor_sf: T::from_f64(0.005),
        });

    let spk = ql_commodities::evaluate_eydeland_clean_spark_spread_option(
        &ql_commodities::EydelandCleanSparkSpreadOptionSpec {
            forward_power_price_fp: T::from_f64(68.0) + x[0],
            forward_gas_price_fg: T::from_f64(7.2) + dx1,
            plant_heat_rate_h: T::from_f64(7.5),
            fixed_vom_and_carbon_k: T::from_f64(8.5),
            power_volatility_sigma_p: T::from_f64(0.42) + dx2,
            gas_volatility_sigma_g: T::from_f64(0.36) + dx3,
            power_gas_corr_rho: T::from_f64(0.72),
            risk_free_rate: T::from_f64(0.04),
            expiry_years_t: T::from_f64(0.5),
        },
    );

    let prdc =
        ql_fx::evaluate_wystup_prdc_three_factor_coupon(&ql_fx::WystupPrdcThreeFactorCouponSpec {
            initial_spot_fx_s0: T::from_f64(105.0),
            current_spot_fx_st: T::from_f64(108.0) + x[0],
            foreign_coupon_rate_cf: T::from_f64(0.055) + dx1,
            domestic_strike_coupon_cd: T::from_f64(0.035),
            domestic_rate_rd: T::from_f64(0.010) + dx2,
            foreign_rate_rf: T::from_f64(0.045),
            spot_fx_vol_sigma_s: T::from_f64(0.11) + dx3,
            dom_rate_vol_sigma_rd: T::from_f64(0.007),
            for_rate_vol_sigma_rf: T::from_f64(0.012),
            corr_fx_dom_rho_sd: T::from_f64(0.25),
            corr_fx_for_rho_sf: T::from_f64(-0.40),
            maturity_years_t: T::from_f64(5.0),
        });

    let comp = ql_exotics::evaluate_geske_compound_call_and_put_on_call(
        &ql_exotics::GeskeCompoundOptionSpec {
            spot_price_s0: T::from_f64(100.0) + x[0],
            compound_strike_k1: T::from_f64(6.5) + dx1,
            underlying_strike_k2: T::from_f64(102.0) + x[1],
            risk_free_rate: T::from_f64(0.04) + dx2,
            dividend_yield: T::from_f64(0.015),
            volatility: T::from_f64(0.24) + dx3,
            compound_expiry_t1: T::from_f64(0.5),
            underlying_expiry_t2: T::from_f64(1.5),
        },
    );

    let mpir = ql_portfolio::evaluate_qian_multi_period_alpha_decay_ir(
        &ql_portfolio::QianMultiPeriodAlphaDecayIrSpec {
            initial_ic0: T::from_f64(0.075) + dx0,
            alpha_decay_rate_kappa: T::from_f64(2.0) + dx1,
            breadth_br: T::from_f64(180.0),
            proportional_tcost_rate_ctc: T::from_f64(0.08) + dx2,
            active_risk_budget_sigma_a: T::from_f64(0.04) + dx3,
        },
    );

    let enb = ql_portfolio::evaluate_roncalli_meucci_diversification_and_enb(
        &ql_portfolio::RoncalliMeucciDiversificationEnbSpec {
            weights: [T::from_f64(0.30), T::from_f64(0.35), T::from_f64(0.35)],
            asset_volatilities: [
                T::from_f64(0.18) + dx0,
                T::from_f64(0.14) + dx1,
                T::from_f64(0.12) + dx2,
            ],
            corr_01: T::from_f64(0.25) + dx3,
            corr_02: T::from_f64(0.10),
            corr_12: T::from_f64(0.30),
        },
    );

    let vecm = ql_dml::evaluate_tsay_johansen_vecm_cointegration(
        &ql_dml::TsayJohansenVecmCointegrationSpec {
            cointegrating_hedge_ratio_beta: T::from_f64(1.15) + dx0,
            error_correction_speed_alpha1: T::from_f64(-0.18) + dx1,
            error_correction_speed_alpha2: T::from_f64(0.08) + dx2,
            current_spread_deviation_zt: T::from_f64(1.4),
            spread_innovation_vol_sigma_eps: T::from_f64(0.25) + dx3,
            canonical_eigenvalues_lambda: [T::from_f64(0.16), T::from_f64(0.03)],
            sample_size_t: T::from_f64(250.0),
        },
    );

    let lrr = ql_models::evaluate_bansal_yaron_long_run_risks_sdf(
        &ql_models::BansalYaronLongRunRisksSpec {
            relative_risk_aversion_gamma: T::from_f64(7.5) + dx0,
            elasticity_intertemporal_sub_psi: T::from_f64(1.5) + dx1,
            campbell_shiller_kappa1: T::from_f64(0.997),
            growth_persistence_rho_x: T::from_f64(0.979),
            volatility_persistence_nu_sigma: T::from_f64(0.987),
            growth_shock_scale_phi_e: T::from_f64(0.044) + dx2,
            baseline_consumption_vol_sigma: T::from_f64(0.027) + dx3,
            vol_of_vol_sigma_w: T::from_f64(0.00023),
        },
    );

    [
        ois.seasoned_period_blended_rfr_rate,
        frn.collared_frn_price,
        cdsw.non_knockout_payer_swaption_bps,
        berg.atmf_implied_vol_skew_slope,
        saccr.sa_ccr_exposure_at_default_ead,
        spk.bjerksund_stensland_spark_call,
        prdc.prdc_coupon_present_value,
        comp.call_on_call_price,
        mpir.net_active_value_added,
        enb.shannon_entropy_effective_bets_enb,
        vecm.mean_reversion_half_life_periods,
        lrr.total_consumption_claim_risk_premium,
    ]
}

def_dual4_benchmark! { [12] benchmark_brigo_ois_fallback_fabozzi_collared_frn_schonbucher_cds_swaption_fep_bergomi_2f_skew_gregory_sa_ccr_ead_eydeland_spark_spread_wystup_prdc_geske_compound_qian_alpha_decay_roncalli_enb_johansen_vecm_bansal_yaron_lrr => "52_brigo_ois_fallback_fabozzi_collared_frn_schonbucher_cds_swaption_fep_bergomi_2f_skew_gregory_sa_ccr_ead_eydeland_spark_spread_wystup_prdc_geske_compound_qian_alpha_decay_roncalli_enb_johansen_vecm_bansal_yaron_lrr", "OIS-Fallback / Collared-FRN / CDS-Swaption-FEP / Bergomi-2F-Skew / SA-CCR-EAD / Clean-Spark / FX-PRDC / Geske-Compound / Alpha-Decay-IR / Meucci-ENB / Johansen-VECM / Bansal-Yaron-LRR AD", 1e-4, brigo_ois_fallback_fabozzi_collared_frn_schonbucher_cds_swaption_fep_bergomi_2f_skew_gregory_sa_ccr_ead_eydeland_spark_spread_wystup_prdc_geske_compound_qian_alpha_decay_roncalli_enb_johansen_vecm_bansal_yaron_lrr_workloads }

pub fn andersen_cms_replication_tuckman_special_repo_okane_cds_upfront_gatheral_ssr_tanaka_gregory_saccr_kva_eydeland_crack_spread_wystup_prdc_cap_haug_eso_dilution_qian_spinu_erc_rockafellar_cvar_htf_pls_krylov_piazzesi_fomc_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let s = T::from_f64(0.005);
    let dx0 = x[0] * s;
    let dx1 = x[1] * s;
    let dx2 = x[2] * s;
    let dx3 = x[3] * s;

    let cms = ql_curves::evaluate_andersen_piterbarg_cms_replication_convexity(
        &ql_curves::AndersenPiterbargCmsReplicationSpec {
            forward_swap_rate_s0: T::from_f64(0.038) + dx0,
            swap_tenor_years_n: T::from_f64(10.0),
            payment_frequency_m: T::from_f64(2.0),
            fixing_expiry_te: T::from_f64(5.0),
            normal_swaption_vol_sigma_n: T::from_f64(0.0085) + dx1,
            ois_spread_delta_r: T::from_f64(0.0015) + dx2,
            mean_reversion_speed_a: T::from_f64(0.04) + dx3,
        },
    );

    let repo = ql_fixed_income::evaluate_tuckman_special_repo_fail_penalty_ctd(
        &ql_fixed_income::TuckmanSpecialRepoFailPenaltyCtdSpec {
            general_collateral_rate_gc: T::from_f64(0.048) + dx0,
            tmpg_fail_penalty_rate_p: T::from_f64(0.030),
            issue_short_demand_ratio_d: T::from_f64(1.4) + dx1,
            lendable_supply_elasticity_k: T::from_f64(0.55) + dx2,
            bond_clean_price: T::from_f64(98.5) + x[0],
            accrued_interest_at_spot: T::from_f64(0.85),
            coupon_rate_annual: T::from_f64(0.040) + dx3,
            futures_invoice_price_at_delivery: T::from_f64(99.65),
            holding_period_year_frac_tau: T::from_f64(0.25),
        },
    );

    let cds_uf = ql_credit::evaluate_okane_isda_standard_cds_upfront_triangle(
        &ql_credit::OKaneIsdaStandardCdsUpfrontSpec {
            notional_amount: T::from_f64(1000.0) + x[0],
            market_par_spread_s: T::from_f64(0.0185) + dx1,
            standard_running_coupon_c: T::from_f64(0.0100),
            recovery_rate_r: T::from_f64(0.40) + dx2,
            ois_zero_rate_r: T::from_f64(0.038) + dx3,
            maturity_years_t: T::from_f64(5.0),
            accrued_fraction_alpha: T::from_f64(0.35),
        },
    );

    let ssr = ql_vol::evaluate_gatheral_ssr_tanaka_stop_loss_hedging(
        &ql_vol::GatheralSsrTanakaStopLossSpec {
            spot_price_s0: T::from_f64(100.0) + x[0],
            strike_price_k: T::from_f64(100.0),
            risk_free_rate_r: T::from_f64(0.04) + dx1,
            atm_implied_vol_sigma0: T::from_f64(0.22) + dx2,
            atm_skew_slope_dsigma_dk: T::from_f64(-0.18),
            spot_vol_regression_beta: T::from_f64(-0.24) + dx3,
            maturity_years_t: T::from_f64(0.5),
            rebalancing_steps_n: T::from_f64(252.0),
        },
    );

    let kva = ql_xva::evaluate_gregory_saccr_kva_regulatory_capital(
        &ql_xva::GregorySaccrKvaRegulatoryCapitalSpec {
            initial_sa_ccr_ead0: T::from_f64(150.0) + x[0],
            counterparty_risk_weight_rw: T::from_f64(0.75) + dx1,
            pillar_1_capital_ratio_k: T::from_f64(0.105),
            cva_capital_add_on_multiplier: T::from_f64(0.35),
            shareholder_hurdle_rate_hk: T::from_f64(0.11) + dx2,
            risk_free_discount_rate_r: T::from_f64(0.038) + dx3,
            exposure_amortization_decay_mu: T::from_f64(0.18),
            portfolio_maturity_years_t: T::from_f64(5.0),
        },
    );

    let crk = ql_commodities::evaluate_eydeland_crack_spread_three_asset_kirk(
        &ql_commodities::EydelandThreeAssetCrackSpreadSpec {
            crude_forward_barrel_fc: T::from_f64(76.0) + x[0],
            gasoline_forward_barrel_fg: T::from_f64(94.0) + x[1],
            distillate_forward_barrel_fh: T::from_f64(98.0) + x[2],
            fixed_refining_strike_k: T::from_f64(6.5),
            crude_vol_sigma_c: T::from_f64(0.34) + dx3,
            gasoline_vol_sigma_g: T::from_f64(0.38),
            distillate_vol_sigma_h: T::from_f64(0.36),
            corr_gas_dist_rho_gh: T::from_f64(0.82),
            corr_product_crude_rho_pc: T::from_f64(0.86),
            risk_free_rate_r: T::from_f64(0.04),
            expiry_years_t: T::from_f64(0.5),
        },
    );

    let prdc_cap =
        ql_fx::evaluate_wystup_fx_prdc_coupon_convexity(&ql_fx::WystupFxPrdcCallableCapSpec {
            spot_fx_s0: T::from_f64(108.0) + x[0],
            initial_fx_s_init: T::from_f64(105.0),
            foreign_coupon_cf: T::from_f64(0.055) + dx1,
            domestic_deduction_cd: T::from_f64(0.035),
            cap_rate_k_cap: T::from_f64(0.030),
            domestic_rate_rd: T::from_f64(0.012) + dx2,
            foreign_rate_rf: T::from_f64(0.045),
            fx_vol_sigma_s: T::from_f64(0.115) + dx3,
            dom_rate_vol_sigma_d: T::from_f64(0.008),
            fx_dom_corr_rho_sd: T::from_f64(0.35),
            coupon_horizon_t: T::from_f64(7.0),
        });

    let eso = ql_exotics::evaluate_haug_eso_vesting_barrier_dilution(
        &ql_exotics::HaugEsoVestingBarrierDilutionSpec {
            spot_price_s0: T::from_f64(100.0) + x[0],
            strike_price_k: T::from_f64(100.0),
            risk_free_rate_r: T::from_f64(0.04) + dx1,
            dividend_yield_q: T::from_f64(0.015),
            volatility_sigma: T::from_f64(0.30) + dx2,
            contractual_maturity_t: T::from_f64(10.0),
            vesting_period_tv: T::from_f64(3.0),
            forfeiture_hazard_lambda_f: T::from_f64(0.06) + dx3,
            suboptimal_exercise_multiple_m: T::from_f64(1.8),
            grant_to_shares_ratio_gamma: T::from_f64(0.05),
        },
    );

    let erc = ql_portfolio::evaluate_qian_risk_parity_spinu_log_barrier(
        &ql_portfolio::QianSpinuRiskParityLogBarrierSpec {
            asset_volatilities: [
                T::from_f64(0.18) + dx0,
                T::from_f64(0.12) + dx1,
                T::from_f64(0.08) + dx2,
            ],
            risk_budgets_b: [
                T::from_f64(1.0 / 3.0),
                T::from_f64(1.0 / 3.0),
                T::from_f64(1.0 / 3.0),
            ],
            corr_01: T::from_f64(0.25) + dx3,
            corr_02: T::from_f64(-0.10),
            corr_12: T::from_f64(0.15),
        },
    );

    let cvar = ql_portfolio::evaluate_rockafellar_uryasev_cvar_minimization(
        &ql_portfolio::RockafellarUryasevCvarAuxiliarySpec {
            portfolio_weights: [T::from_f64(0.6) + dx0, T::from_f64(0.4) - dx0],
            scenario_losses_asset0: [
                T::from_f64(-0.02),
                T::from_f64(0.01) + dx1,
                T::from_f64(0.04) + dx2,
                T::from_f64(0.09) + dx3,
            ],
            scenario_losses_asset1: [
                T::from_f64(-0.01),
                T::from_f64(0.005),
                T::from_f64(0.02),
                T::from_f64(0.05),
            ],
            confidence_alpha: T::from_f64(0.75),
            smoothing_epsilon: T::from_f64(0.002),
        },
    );

    let pls =
        ql_dml::evaluate_htf_pls_vs_pcr_krylov_shrinkage(&ql_dml::HtfPlsKrylovShrinkageSpec {
            pc_eigenvalues_d2: [
                T::from_f64(4.5) + dx0,
                T::from_f64(1.8) + dx1,
                T::from_f64(0.4) + dx2,
            ],
            ols_pc_projections_u: [T::from_f64(0.8), T::from_f64(1.4), T::from_f64(1.1) + dx3],
            ridge_penalty_lambda: T::from_f64(0.6),
            noise_variance_sigma2: T::from_f64(0.05),
        });

    let fomc = ql_models::evaluate_piazzesi_swanson_fomc_futures_hike_tree(
        &ql_models::PiazzesiSwansonFomcFuturesHikeSpec {
            current_target_fed_funds_r0: T::from_f64(0.0475) + dx0,
            futures_implied_month_avg_rate_f0: T::from_f64(0.0498) + dx1,
            meeting_day_of_month_d: T::from_f64(15.0),
            total_days_in_month_n: T::from_f64(30.0),
            standard_hike_step_delta: T::from_f64(0.0025),
            piazzesi_swanson_term_premium_bps: T::from_f64(4.5) + dx2,
            next_meeting_futures_rate_f1: T::from_f64(0.0512) + dx3,
        },
    );

    [
        cms.convexity_adjusted_cms_rate,
        repo.net_basis_after_specialness,
        cds_uf.cash_settlement_upfront_amount,
        ssr.minimum_variance_smile_delta,
        kva.lifetime_capital_valuation_adjustment_kva,
        crk.crack_spread_call_price_per_bbl,
        prdc_cap.capped_prdc_coupon_pv,
        eso.diluted_per_option_grant_cost,
        erc.portfolio_volatility,
        cvar.minimized_auxiliary_cvar,
        pls.pls1_fitted_norm_sq,
        fomc.physical_hike_probability_p,
    ]
}

def_dual4_benchmark! { [12] benchmark_andersen_cms_replication_tuckman_special_repo_okane_cds_upfront_gatheral_ssr_tanaka_gregory_saccr_kva_eydeland_crack_spread_wystup_prdc_cap_haug_eso_dilution_qian_spinu_erc_rockafellar_cvar_htf_pls_krylov_piazzesi_fomc => "53_andersen_cms_replication_tuckman_special_repo_okane_cds_upfront_gatheral_ssr_tanaka_gregory_saccr_kva_eydeland_crack_spread_wystup_prdc_cap_haug_eso_dilution_qian_spinu_erc_rockafellar_cvar_htf_pls_krylov_piazzesi_fomc", "CMS-Replication / Special-Repo-CTD / ISDA-CDS-Upfront / SSR-Tanaka / SA-CCR-KVA / 3-Asset-Crack / PRDC-Cap / ESO-Dilution / Spinu-ERC / Rockafellar-CVaR / PLS-Krylov / FOMC-Hike AD", 1e-4, andersen_cms_replication_tuckman_special_repo_okane_cds_upfront_gatheral_ssr_tanaka_gregory_saccr_kva_eydeland_crack_spread_wystup_prdc_cap_haug_eso_dilution_qian_spinu_erc_rockafellar_cvar_htf_pls_krylov_piazzesi_fomc_workloads }

pub fn darbyshire_step_ois_turn_despiegeleer_cb_soft_call_okane_cds_index_skew_gatheral_varswap_truncation_gregory_fva_overlap_geman_working_storage_wystup_malz_fx_fly_goldman_sosin_lookback_ledoit_wolf_shrinkage_almgren_chriss_cara_tsay_estar_acm_cp_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let s = T::from_f64(0.005);
    let dx0 = x[0] * s;
    let dx1 = x[1] * s;
    let dx2 = x[2] * s;
    let dx3 = x[3] * s;

    let ois_turn = ql_curves::evaluate_darbyshire_central_bank_step_ois_and_turn(
        &ql_curves::DarbyshireCentralBankStepOisTurnSpec {
            current_overnight_ois_r0: T::from_f64(0.045) + dx0,
            meeting_1_time_years_t1: T::from_f64(0.15),
            meeting_1_expected_step_bps: T::from_f64(22.0) + x[1],
            meeting_2_time_years_t2: T::from_f64(0.35),
            meeting_2_expected_step_bps: T::from_f64(18.0) + x[2],
            turn_of_year_spike_bps: T::from_f64(35.0) + x[3],
            turn_effective_day_weight_tau: T::from_f64(3.0 / 360.0),
            horizon_years_t: T::from_f64(0.50),
        },
    );

    let cb_mw = ql_fixed_income::evaluate_despiegeleer_cb_soft_call_make_whole(
        &ql_fixed_income::DeSpiegeleerCbSoftCallMakeWholeSpec {
            spot_price_s0: T::from_f64(105.0) + x[0],
            par_value: T::from_f64(100.0),
            conversion_ratio_cr: T::from_f64(1.0),
            soft_call_trigger_multiple: T::from_f64(1.30),
            make_whole_max_bonus_shares: T::from_f64(0.18) + dx1,
            coupon_rate_c: T::from_f64(0.025),
            risky_bond_yield_y: T::from_f64(0.055) + dx2,
            risk_free_rate_r: T::from_f64(0.040),
            dividend_and_borrow_cost_q: T::from_f64(0.018),
            equity_volatility_sigma: T::from_f64(0.28) + dx3,
            maturity_years_t: T::from_f64(4.0),
        },
    );

    let cdx = ql_credit::evaluate_okane_cds_index_intrinsic_skew_basis(
        &ql_credit::OKaneCdsIndexIntrinsicSkewSpec {
            constituent_spreads_s: [
                T::from_f64(0.0060) + dx0,
                T::from_f64(0.0120) + dx1,
                T::from_f64(0.0300) + dx2,
            ],
            market_quoted_index_spread: T::from_f64(0.0155) + dx3,
            standard_index_coupon_c: T::from_f64(0.0100),
            recovery_rate_r: T::from_f64(0.40),
            ois_discount_rate_r: T::from_f64(0.038),
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let vswp = ql_vol::evaluate_gatheral_varswap_log_strip_tail_truncation(
        &ql_vol::GatheralVarSwapTruncationJumpSpec {
            forward_price_f0: T::from_f64(100.0) + x[0],
            diffusive_vol_sigma: T::from_f64(0.20) + dx1,
            lower_cutoff_moneyness_kl_over_f: T::from_f64(0.65),
            upper_cutoff_moneyness_ku_over_f: T::from_f64(1.40),
            jump_intensity_lambda_j: T::from_f64(0.35) + dx2,
            mean_jump_log_size_mu_j: T::from_f64(-0.12) + dx3,
            jump_log_vol_sigma_j: T::from_f64(0.08),
            maturity_years_t: T::from_f64(0.5),
        },
    );

    let fva_ov = ql_xva::evaluate_gregory_albanese_fva_fca_fba_overlap(
        &ql_xva::GregoryAlbaneseFvaOverlapSpec {
            expected_positive_exposure_epe: T::from_f64(42.0) + x[0],
            expected_negative_exposure_ene: T::from_f64(28.0) + x[1],
            bank_cds_hazard_rate_lambda_b: T::from_f64(0.015) + dx2,
            bank_recovery_rate_rb: T::from_f64(0.40),
            bond_cds_liquidity_basis_s_liq: T::from_f64(0.0045) + dx3,
            treasury_deposit_spread_s_dep: T::from_f64(0.0035),
            counterparty_survival_weight: T::from_f64(0.94),
            risk_free_rate_r: T::from_f64(0.038),
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let wkg = ql_commodities::evaluate_geman_working_curve_inventory_convenience_yield(
        &ql_commodities::GemanWorkingInventoryConvenienceSpec {
            spot_commodity_price_s0: T::from_f64(82.0) + x[0],
            normalized_inventory_i_over_icrit: T::from_f64(0.55) + dx1,
            stockout_convenience_yield_y0: T::from_f64(0.32) + dx2,
            abundance_convenience_floor_yinf: T::from_f64(0.01),
            working_curve_steepness_kappa: T::from_f64(1.8),
            physical_storage_cost_rate_c: T::from_f64(0.04),
            risk_free_rate_r: T::from_f64(0.04) + dx3,
            baseline_spot_vol_sigma0: T::from_f64(0.28),
            scarcity_vol_amplification_eta: T::from_f64(0.65),
            futures_maturity_t: T::from_f64(1.0),
        },
    );

    let fxfly = ql_fx::evaluate_wystup_malz_fx_broker_fly_smile_inversion(
        &ql_fx::WystupMalzFxSmileInversionSpec {
            spot_fx_s0: T::from_f64(1.085) + dx0,
            domestic_rate_rd: T::from_f64(0.045) + dx1,
            foreign_rate_rf: T::from_f64(0.030),
            atm_dns_vol_sigma_atm: T::from_f64(0.085) + dx2,
            risk_reversal_25d_rr: T::from_f64(-0.012) + dx3,
            butterfly_25d_bf: T::from_f64(0.0035),
            expiry_years_t: T::from_f64(0.5),
        },
    );

    let lkb = ql_exotics::evaluate_goldman_sosin_gatto_lookback_reflection(
        &ql_exotics::GoldmanSosinGattoLookbackSpec {
            spot_price_s0: T::from_f64(100.0) + x[0],
            realized_minimum_smin: T::from_f64(92.0) + x[1],
            realized_maximum_smax: T::from_f64(106.0),
            fixed_strike_k: T::from_f64(100.0),
            risk_free_rate_r: T::from_f64(0.05) + dx2,
            dividend_yield_q: T::from_f64(0.015),
            volatility_sigma: T::from_f64(0.25) + dx3,
            maturity_years_t: T::from_f64(1.0),
        },
    );

    let lw = ql_portfolio::evaluate_ledoit_wolf_constant_correlation_shrinkage(
        &ql_portfolio::LedoitWolfConstantCorrelationSpec {
            sample_volatilities: [
                T::from_f64(0.22) + dx0,
                T::from_f64(0.18) + dx1,
                T::from_f64(0.14) + dx2,
            ],
            sample_correlations: [
                T::from_f64(0.65),
                T::from_f64(0.15) + dx3,
                T::from_f64(0.40),
            ],
            asymptotic_pi_hat: T::from_f64(0.045),
            asymptotic_rho_hat: T::from_f64(0.012),
            sample_observations_t: T::from_f64(60.0),
        },
    );

    let ac = ql_portfolio::evaluate_almgren_chriss_cara_optimal_execution(
        &ql_portfolio::AlmgrenChrissCaraExecutionSpec {
            initial_shares_x0: T::from_f64(100.0) + x[0],
            liquidation_horizon_t: T::from_f64(1.0),
            asset_price_volatility_sigma: T::from_f64(0.30) + dx1,
            temporary_impact_eta: T::from_f64(0.02) + dx2,
            permanent_impact_gamma: T::from_f64(0.005),
            cara_risk_aversion_lambda: T::from_f64(0.5) + dx3,
        },
    );

    let estar = ql_dml::evaluate_tsay_star_threshold_autoregression_band(
        &ql_dml::TsayEstarThresholdAutoregressionSpec {
            current_mispricing_z: T::from_f64(1.85) + dx0,
            transaction_cost_threshold_c: T::from_f64(0.90) + dx1,
            transition_smoothness_gamma: T::from_f64(0.85),
            inner_band_reversion_speed_kappa_in: T::from_f64(0.04) + dx2,
            outer_arbitrage_reversion_speed_kappa_out: T::from_f64(0.38) + dx3,
            innovation_volatility_sigma_eps: T::from_f64(0.22),
        },
    );

    let acm = ql_models::evaluate_acm_cochrane_piazzesi_affine_term_premium(
        &ql_models::AcmCochranePiazzesiTermPremiumSpec {
            forward_rates_1y_to_5y: [
                T::from_f64(0.042) + dx0,
                T::from_f64(0.045) + dx1,
                T::from_f64(0.049) + dx2,
                T::from_f64(0.047),
                T::from_f64(0.046) + dx3,
            ],
            tent_weights_gamma: [
                T::from_f64(-1.2),
                T::from_f64(0.4),
                T::from_f64(2.1),
                T::from_f64(0.5),
                T::from_f64(-1.5),
            ],
            long_run_neutral_short_rate_r_star: T::from_f64(0.035),
            physical_var_mean_reversion_phi: T::from_f64(0.22),
            market_price_of_level_risk_lambda0: T::from_f64(0.35),
            market_price_of_slope_risk_lambda1: T::from_f64(0.80),
            horizon_years_n: T::from_f64(10.0),
        },
    );

    [
        ois_turn.all_in_discount_factor_p0t,
        cb_mw.convertible_bond_fair_value,
        cdx.rpv01_weighted_intrinsic_spread,
        vswp.total_fair_variance_swap_strike,
        fva_ov.non_overlapping_net_fva_plus_dva,
        wkg.storage_equilibrium_futures_price,
        fxfly.inverted_25d_call_strike_k25c,
        lkb.floating_strike_lookback_call,
        lw.equal_weight_shrunk_variance,
        ac.cara_certainty_equivalent_cost,
        estar.local_regime_half_life_periods,
        acm.fitted_10y_nominal_yield,
    ]
}

def_dual4_benchmark! { [12] benchmark_darbyshire_step_ois_turn_despiegeleer_cb_soft_call_okane_cds_index_skew_gatheral_varswap_truncation_gregory_fva_overlap_geman_working_storage_wystup_malz_fx_fly_goldman_sosin_lookback_ledoit_wolf_shrinkage_almgren_chriss_cara_tsay_estar_acm_cp => "54_darbyshire_step_ois_turn_despiegeleer_cb_soft_call_okane_cds_index_skew_gatheral_varswap_truncation_gregory_fva_overlap_geman_working_storage_wystup_malz_fx_fly_goldman_sosin_lookback_ledoit_wolf_shrinkage_almgren_chriss_cara_tsay_estar_acm_cp", "Step-OIS-Turn / CB-SoftCall-MW / CDX-Skew-Basis / VarSwap-Trunc / FVA-DVA-Overlap / Working-Storage / FX-Malz-Fly / GSG-Lookback / Ledoit-Wolf-CC / Almgren-CARA / ESTAR-Band / ACM-CP-TP AD", 1e-4, darbyshire_step_ois_turn_despiegeleer_cb_soft_call_okane_cds_index_skew_gatheral_varswap_truncation_gregory_fva_overlap_geman_working_storage_wystup_malz_fx_fly_goldman_sosin_lookback_ledoit_wolf_shrinkage_almgren_chriss_cara_tsay_estar_acm_cp_workloads }

pub fn henrard_tenor_basis_fabozzi_msr_recapture_okane_cdo_base_corr_gatheral_fwd_start_smile_gregory_pykhtin_csa_mta_eydeland_gas_swing_wystup_fx_kiko_stulz_rainbow_jagannathan_ma_obizhaeva_wang_newey_west_hac_gabaix_disaster_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let s = T::from_f64(0.005);
    let dx0 = x[0] * s;
    let dx1 = x[1] * s;
    let dx2 = x[2] * s;
    let dx3 = x[3] * s;

    let tb = ql_curves::evaluate_henrard_tenor_basis_multiplicative_spread(
        &ql_curves::HenrardTenorBasisMultiplicativeSpreadSpec {
            ois_discount_rate_r: T::from_f64(0.038) + dx0,
            forward_3m_period1_f1: T::from_f64(0.041) + dx1,
            forward_3m_period2_f2: T::from_f64(0.043) + dx2,
            quoted_forward_6m_f6: T::from_f64(0.0445) + dx3,
            vol_3m_period1_sigma1: T::from_f64(0.18),
            vol_3m_period2_sigma2: T::from_f64(0.19),
            subperiod_correlation_rho12: T::from_f64(0.85),
            start_time_years_t0: T::from_f64(1.0),
        },
    );

    let msr = ql_fixed_income::evaluate_fabozzi_agency_msr_valuation(
        &ql_fixed_income::FabozziAgencyMsrValuationSpec {
            gross_servicing_fee_rate: T::from_f64(0.0025) + dx0 * T::from_f64(0.1),
            ancillary_float_income_rate: T::from_f64(0.0004),
            annual_servicing_cost_rate: T::from_f64(0.0006),
            wac_mortgage_coupon: T::from_f64(0.060) + dx1,
            current_primary_mortgage_rate: T::from_f64(0.052) + dx2,
            base_turnover_cpr: T::from_f64(0.06),
            max_refi_cpr: T::from_f64(0.42),
            refi_scurve_steepness_kappa: T::from_f64(120.0),
            lender_recapture_fraction_alpha: T::from_f64(0.28) + dx3,
            ois_discount_plus_oas_rate: T::from_f64(0.075),
        },
    );

    let cdo = ql_credit::evaluate_okane_cdo_base_correlation_tranche(
        &ql_credit::OKaneCdoBaseCorrelationTrancheSpec {
            portfolio_hazard_rate_lambda: T::from_f64(0.018) + dx0,
            recovery_rate_r: T::from_f64(0.40),
            attachment_point_k1: T::from_f64(0.03),
            detachment_point_k2: T::from_f64(0.07),
            base_correlation_k1_rho1: T::from_f64(0.24) + dx1,
            base_correlation_k2_rho2: T::from_f64(0.36) + dx2,
            ois_discount_rate_r: T::from_f64(0.035) + dx3,
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let fwd_sm = ql_vol::evaluate_gatheral_forward_start_cliquet_smile(
        &ql_vol::GatheralForwardStartCliquetSmileSpec {
            spot_price_s0: T::from_f64(100.0) + x[0],
            reset_strike_moneyness_alpha: T::from_f64(1.02) + dx1,
            reset_time_years_t1: T::from_f64(0.50),
            maturity_time_years_t2: T::from_f64(1.50),
            forward_initial_variance_v0: T::from_f64(0.04) + dx2,
            mean_reversion_speed_kappa: T::from_f64(1.8),
            vol_of_vol_eta: T::from_f64(0.55) + dx3,
            spot_vol_correlation_rho: T::from_f64(-0.65),
            risk_free_rate_r: T::from_f64(0.04),
            dividend_yield_q: T::from_f64(0.015),
        },
    );

    let csa_mta = ql_xva::evaluate_gregory_pykhtin_csa_threshold_mta_cva(
        &ql_xva::GregoryPykhtinCsaThresholdMtaCvaSpec {
            uncollateralized_exposure_vol_sigma_v: T::from_f64(35.0) + x[0],
            current_mtm_value_v0: T::from_f64(12.0) + x[1],
            csa_threshold_h: T::from_f64(15.0) + x[2],
            minimum_transfer_amount_mta: T::from_f64(2.5),
            independent_amount_ia: T::from_f64(4.0),
            margin_period_of_risk_days: T::from_f64(10.0),
            counterparty_hazard_rate_lambda: T::from_f64(0.022) + dx3,
            recovery_rate_r: T::from_f64(0.40),
            ois_discount_rate_r: T::from_f64(0.038),
            horizon_years_t: T::from_f64(3.0),
        },
    );

    let swing = ql_commodities::evaluate_eydeland_gas_swing_take_or_pay(
        &ql_commodities::EydelandGasSwingTakeOrPaySpec {
            forward_gas_prices_f: [
                T::from_f64(3.20) + dx0,
                T::from_f64(3.85) + dx1,
                T::from_f64(3.45) + dx2,
            ],
            contract_strike_price_k: T::from_f64(3.30),
            min_period_volume_qmin: T::from_f64(0.50),
            max_period_volume_qmax: T::from_f64(1.50),
            min_cumulative_acq_qmin_tot: T::from_f64(2.20),
            max_cumulative_acq_qmax_tot: T::from_f64(3.80),
            shortfall_makeup_penalty_per_unit: T::from_f64(0.85),
            spot_gas_volatility_sigma: T::from_f64(0.45) + dx3,
            risk_free_rate_r: T::from_f64(0.04),
        },
    );

    let kiko =
        ql_fx::evaluate_wystup_fx_window_kiko_barrier(&ql_fx::WystupFxWindowKikoBarrierSpec {
            spot_fx_s0: T::from_f64(1.085) + dx0,
            strike_fx_k: T::from_f64(1.080),
            lower_knock_in_barrier_l: T::from_f64(1.020),
            upper_knock_out_barrier_u: T::from_f64(1.155),
            window_start_years_t1: T::from_f64(0.15),
            window_end_years_t2: T::from_f64(0.75),
            maturity_years_t: T::from_f64(1.00),
            domestic_rate_rd: T::from_f64(0.045) + dx1,
            foreign_rate_rf: T::from_f64(0.030) + dx2,
            volatility_sigma: T::from_f64(0.095) + dx3,
            upper_ko_rebate_r: T::from_f64(0.0080),
        });

    let stulz = ql_exotics::evaluate_stulz_two_asset_rainbow_option(
        &ql_exotics::StulzTwoAssetRainbowOptionSpec {
            spot_asset_1_s1: T::from_f64(100.0) + x[0],
            spot_asset_2_s2: T::from_f64(105.0) + x[1],
            strike_price_k: T::from_f64(98.0),
            vol_asset_1_sigma1: T::from_f64(0.22) + dx2,
            vol_asset_2_sigma2: T::from_f64(0.28),
            correlation_rho: T::from_f64(0.45) + dx3,
            dividend_yield_1_q1: T::from_f64(0.015),
            dividend_yield_2_q2: T::from_f64(0.020),
            risk_free_rate_r: T::from_f64(0.045),
            maturity_years_t: T::from_f64(1.0),
        },
    );

    let jm = ql_portfolio::evaluate_jagannathan_ma_no_short_sale_shrinkage(
        &ql_portfolio::JagannathanMaCovarianceShrinkageSpec {
            asset_volatilities: [
                T::from_f64(0.26) + dx0,
                T::from_f64(0.18) + dx1,
                T::from_f64(0.14) + dx2,
            ],
            correlation_12: T::from_f64(0.85) + dx3,
            correlation_13: T::from_f64(0.25),
            correlation_23: T::from_f64(0.30),
            weight_upper_cap_u: T::from_f64(0.65),
        },
    );

    let ow = ql_portfolio::evaluate_obizhaeva_wang_transient_lob_execution(
        &ql_portfolio::ObizhaevaWangTransientLobExecutionSpec {
            total_order_size_x0: T::from_f64(100.0) + x[0],
            execution_horizon_t: T::from_f64(1.0),
            lob_depth_density_q0: T::from_f64(25.0) + x[1],
            permanent_impact_gamma: T::from_f64(0.008),
            lob_resilience_speed_rho: T::from_f64(3.2) + dx2,
            asset_volatility_sigma: T::from_f64(0.25) + dx3,
            risk_aversion_lambda: T::from_f64(0.15),
        },
    );

    let hac = ql_dml::evaluate_newey_west_andrews_hac_variance(
        &ql_dml::NeweyWestAndrewsHacVarianceSpec {
            sample_variance_gamma0: T::from_f64(0.040) + dx0,
            autocovariance_lag1_gamma1: T::from_f64(0.022) + dx1,
            autocovariance_lag2_gamma2: T::from_f64(0.012) + dx2,
            autocovariance_lag3_gamma3: T::from_f64(0.006),
            sample_size_n: T::from_f64(250.0),
            ols_point_estimate_beta: T::from_f64(0.035) + dx3,
        },
    );

    let gab = ql_models::evaluate_gabaix_rare_disaster_resilience(
        &ql_models::GabaixRareDisasterResilienceSpec {
            disaster_probability_p: T::from_f64(0.018) + dx0,
            consumption_recovery_in_disaster_b: T::from_f64(0.72) + dx1,
            dividend_recovery_in_disaster_f: T::from_f64(0.55) + dx2,
            crra_risk_aversion_gamma: T::from_f64(4.0),
            time_preference_rate_rho: T::from_f64(0.025),
            normal_growth_rate_g: T::from_f64(0.020),
            resilience_deviation_h_hat: T::from_f64(-0.008) + dx3,
            resilience_mean_reversion_phi_h: T::from_f64(0.20),
        },
    );

    [
        tb.ois_discounted_basis_swaplet_pv,
        msr.recapture_adjusted_msr_fair_value_pct,
        cdo.mezzanine_fair_running_spread_bps,
        fwd_sm.stochastic_vol_forward_start_call,
        csa_mta.collateralized_cva,
        swing.total_swing_contract_value,
        kiko.window_kiko_call_value,
        stulz.call_on_max_value,
        jm.constrained_gmv_portfolio_volatility,
        ow.risk_adjusted_total_cost,
        hac.hac_robust_t_statistic,
        gab.linearity_generating_price_dividend_ratio,
    ]
}

def_dual4_benchmark! { [12] benchmark_henrard_tenor_basis_fabozzi_msr_recapture_okane_cdo_base_corr_gatheral_fwd_start_smile_gregory_pykhtin_csa_mta_eydeland_gas_swing_wystup_fx_kiko_stulz_rainbow_jagannathan_ma_obizhaeva_wang_newey_west_hac_gabaix_disaster => "55_henrard_tenor_basis_fabozzi_msr_recapture_okane_cdo_base_corr_gatheral_fwd_start_smile_gregory_pykhtin_csa_mta_eydeland_gas_swing_wystup_fx_kiko_stulz_rainbow_jagannathan_ma_obizhaeva_wang_newey_west_hac_gabaix_disaster", "Tenor-Basis-Mult / MSR-Recapture / CDO-Base-Corr / Fwd-Start-Smile / CSA-MTA-CVA / Gas-Swing / FX-Window-KIKO / Stulz-Rainbow / Jagannathan-Ma / Obizhaeva-Wang / Newey-West-HAC / Gabaix-Disaster AD", 1e-4, henrard_tenor_basis_fabozzi_msr_recapture_okane_cdo_base_corr_gatheral_fwd_start_smile_gregory_pykhtin_csa_mta_eydeland_gas_swing_wystup_fx_kiko_stulz_rainbow_jagannathan_ma_obizhaeva_wang_newey_west_hac_gabaix_disaster_workloads }

pub fn brigo_diff_swap_quanto_fabozzi_callable_muni_ytw_bielecki_step_up_bond_bkm_moment_strip_gregory_break_clause_cva_bessembinder_power_skew_wystup_fx_fader_longstaff_extendible_kan_zhou_3fund_sharpe_rbsa_diebold_mariano_hln_laubach_williams_rstar_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let s = T::from_f64(0.005);
    let dx0 = x[0] * s;
    let dx1 = x[1] * s;
    let dx2 = x[2] * s;
    let dx3 = x[3] * s;

    let dswap = ql_curves::evaluate_brigo_differential_swap_quanto_fra(
        &ql_curves::BrigoDifferentialSwapQuantoFraSpec {
            domestic_ois_rate_rd: T::from_f64(0.042) + dx0,
            domestic_forward_rate_ld: T::from_f64(0.044) + dx1,
            foreign_forward_rate_lf: T::from_f64(0.032) + dx2,
            foreign_rate_vol_sigma_lf: T::from_f64(0.22) + dx3,
            fx_spot_vol_sigma_fx: T::from_f64(0.12),
            rate_fx_correlation_rho: T::from_f64(-0.45),
            reset_time_years_t1: T::from_f64(2.0),
            accrual_fraction_tau: T::from_f64(0.50),
        },
    );

    let muni = ql_fixed_income::evaluate_fabozzi_callable_muni_ytw_refunding(
        &ql_fixed_income::FabozziCallableMuniYtwRefundingSpec {
            tax_exempt_coupon_rate_c: T::from_f64(0.050) + dx0,
            muni_mmd_benchmark_yield_ym: T::from_f64(0.031) + dx1,
            treasury_yield_y_ust: T::from_f64(0.044) + dx2,
            statutory_marginal_tax_rate_tau: T::from_f64(0.37),
            call_protection_years_tc: T::from_f64(5.0),
            final_maturity_years_t: T::from_f64(10.0),
            call_price_par: T::from_f64(100.0),
            muni_yield_volatility_sigma: T::from_f64(0.18) + dx3,
        },
    );

    let step_cb = ql_credit::evaluate_bielecki_rating_step_up_coupon_bond(
        &ql_credit::BieleckiRatingStepUpCouponBondSpec {
            base_coupon_rate_c0: T::from_f64(0.045) + dx0,
            downgrade_step_up_spread_dc: T::from_f64(0.0125) + dx1,
            ig_to_hy_downgrade_intensity_lambda_down: T::from_f64(0.08) + dx2,
            hy_to_ig_upgrade_intensity_lambda_up: T::from_f64(0.03),
            ig_default_hazard_rate_lambda_d_ig: T::from_f64(0.005),
            hy_default_hazard_rate_lambda_d_hy: T::from_f64(0.035) + dx3,
            recovery_rate_r: T::from_f64(0.40),
            ois_discount_rate_r: T::from_f64(0.038),
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let bkm = ql_vol::evaluate_bakshi_kapadia_madan_moment_strip(
        &ql_vol::BakshiKapadiaMadanMomentStripSpec {
            spot_price_s0: T::from_f64(100.0) + x[0],
            atm_implied_vol_sigma0: T::from_f64(0.20) + dx1,
            smile_skew_slope_beta: T::from_f64(-0.25) + dx2,
            smile_curvature_gamma: T::from_f64(0.40) + dx3,
            risk_free_rate_r: T::from_f64(0.04),
            dividend_yield_q: T::from_f64(0.015),
            maturity_years_t: T::from_f64(0.25),
        },
    );

    let brk_cva = ql_xva::evaluate_gregory_break_clause_extinguishable_cva(
        &ql_xva::GregoryBreakClauseExtinguishableCvaSpec {
            unmitigated_swap_epe_profile: [
                T::from_f64(18.0) + x[0],
                T::from_f64(32.0) + x[1],
                T::from_f64(45.0) + x[2],
            ],
            break_clause_date_years_tb: T::from_f64(2.0),
            final_maturity_years_t: T::from_f64(5.0),
            counterparty_hazard_rate_lambda: T::from_f64(0.025) + dx3,
            break_execution_probability_p_exec: T::from_f64(0.85),
            break_settlement_slippage_fraction: T::from_f64(0.08),
            recovery_rate_r: T::from_f64(0.40),
            ois_discount_rate_r: T::from_f64(0.038),
        },
    );

    let pwr = ql_commodities::evaluate_bessembinder_lemmon_power_forward_premium(
        &ql_commodities::BessembinderLemmonPowerForwardPremiumSpec {
            baseline_marginal_fuel_cost_c0: T::from_f64(28.0) + x[0],
            expected_load_to_capacity_ratio_u: T::from_f64(0.84) + dx1,
            load_shock_volatility_sigma_u: T::from_f64(0.12) + dx2,
            supply_stack_convexity_exponent_gamma: T::from_f64(4.5) + dx3,
            peaking_merit_slope_alpha: T::from_f64(65.0),
            producer_variance_aversion_a_var: T::from_f64(0.015),
            retailer_spike_skew_preference_b_skew: T::from_f64(0.0045),
        },
    );

    let fader =
        ql_fx::evaluate_wystup_fx_fader_range_accrual(&ql_fx::WystupFxFaderRangeAccrualSpec {
            spot_fx_s0: T::from_f64(1.085) + dx0,
            strike_fx_k: T::from_f64(1.080),
            accrual_corridor_lower_l: T::from_f64(1.040),
            accrual_corridor_upper_u: T::from_f64(1.130),
            domestic_rate_rd: T::from_f64(0.045) + dx1,
            foreign_rate_rf: T::from_f64(0.030) + dx2,
            volatility_sigma: T::from_f64(0.095) + dx3,
            maturity_years_t: T::from_f64(1.0),
        });

    let ext_opt = ql_exotics::evaluate_longstaff_extendible_option(
        &ql_exotics::LongstaffExtendibleOptionSpec {
            spot_price_s0: T::from_f64(100.0) + x[0],
            initial_strike_k1: T::from_f64(102.0) + x[1],
            extended_strike_k2: T::from_f64(105.0),
            initial_maturity_t1: T::from_f64(0.50),
            extended_maturity_t2: T::from_f64(1.25),
            holder_extension_fee_a: T::from_f64(1.50),
            risk_free_rate_r: T::from_f64(0.045) + dx2,
            dividend_yield_q: T::from_f64(0.015),
            volatility_sigma: T::from_f64(0.25) + dx3,
        },
    );

    let kz = ql_portfolio::evaluate_kan_zhou_three_fund_combine(
        &ql_portfolio::KanZhouThreeFundCombineSpec {
            sample_sharpe_squared_theta2: T::from_f64(0.28) + dx0,
            gmv_sharpe_squared_theta_g2: T::from_f64(0.12) + dx1,
            equal_weight_sharpe_squared_theta_ew2: T::from_f64(0.16) + dx2,
            number_of_assets_n: T::from_f64(25.0),
            sample_observations_t: T::from_f64(120.0) + x[3],
            risk_aversion_gamma: T::from_f64(3.0),
        },
    );

    let rbsa = ql_portfolio::evaluate_sharpe_return_based_style_analysis(
        &ql_portfolio::SharpeReturnBasedStyleAnalysisSpec {
            fund_mean_return_mu_p: T::from_f64(0.105) + dx0,
            fund_return_variance_var_p: T::from_f64(0.032) + dx1,
            style_benchmark_means: [
                T::from_f64(0.095) + dx2,
                T::from_f64(0.075),
                T::from_f64(0.045),
            ],
            style_benchmark_variances: [
                T::from_f64(0.040),
                T::from_f64(0.028) + dx3,
                T::from_f64(0.010),
            ],
            fund_style_covariances: [T::from_f64(0.024), T::from_f64(0.011), T::from_f64(-0.002)],
        },
    );

    let dm_hln = ql_dml::evaluate_diebold_mariano_hln_forecast_test(
        &ql_dml::DieboldMarianoHlnForecastTestSpec {
            model1_mse_loss_l1: T::from_f64(0.025) + dx0,
            model2_mse_loss_l2: T::from_f64(0.036) + dx1,
            forecast_error_correlation_rho12: T::from_f64(0.45) + dx2,
            loss_differential_autocov_lag1: T::from_f64(0.0004) + dx3 * T::from_f64(0.01),
            forecast_horizon_steps_h: T::from_f64(3.0),
            evaluation_sample_size_t: T::from_f64(80.0),
        },
    );

    let lw_rstar = ql_models::evaluate_laubach_williams_natural_rate_r_star(
        &ql_models::LaubachWilliamsNaturalRateRStarSpec {
            prior_trend_growth_g0: T::from_f64(0.018) + dx0,
            prior_other_factor_z0: T::from_f64(-0.004) + dx1,
            nominal_policy_rate_i: T::from_f64(0.0525) + dx2,
            expected_inflation_pi_e: T::from_f64(0.024),
            realized_core_inflation_pi: T::from_f64(0.028) + dx3,
            is_curve_surprise_dy: T::from_f64(0.006),
            is_rate_sensitivity_a_r: T::from_f64(0.09),
            phillips_slope_b_y: T::from_f64(0.15),
            signal_to_noise_ratio_lambda_z: T::from_f64(0.042),
        },
    );

    [
        dswap.domestic_discounted_diff_swaplet_pv,
        muni.callable_muni_market_price,
        step_cb.step_up_covenanted_bond_value,
        bkm.cboe_skew_index_level,
        brk_cva.break_clause_mitigated_cva,
        pwr.equilibrium_power_forward_price,
        fader.fade_in_call_value,
        ext_opt.writer_extendible_call_value,
        kz.three_fund_expected_out_of_sample_utility,
        rbsa.active_information_ratio,
        dm_hln.hln_corrected_dm_statistic,
        lw_rstar.taylor_rule_implied_nominal_rate,
    ]
}

def_dual4_benchmark! { [12] benchmark_brigo_diff_swap_quanto_fabozzi_callable_muni_ytw_bielecki_step_up_bond_bkm_moment_strip_gregory_break_clause_cva_bessembinder_power_skew_wystup_fx_fader_longstaff_extendible_kan_zhou_3fund_sharpe_rbsa_diebold_mariano_hln_laubach_williams_rstar => "56_brigo_diff_swap_quanto_fabozzi_callable_muni_ytw_bielecki_step_up_bond_bkm_moment_strip_gregory_break_clause_cva_bessembinder_power_skew_wystup_fx_fader_longstaff_extendible_kan_zhou_3fund_sharpe_rbsa_diebold_mariano_hln_laubach_williams_rstar", "Diff-Swap-Quanto / Callable-Muni-YTW / Step-Up-Bond / BKM-SKEW / Break-Clause-CVA / Power-Skew / FX-Fader / Longstaff-Extendible / Kan-Zhou-3Fund / Sharpe-RBSA / Diebold-Mariano-HLN / Filtered-Taylor-Rate AD", 1e-4, brigo_diff_swap_quanto_fabozzi_callable_muni_ytw_bielecki_step_up_bond_bkm_moment_strip_gregory_break_clause_cva_bessembinder_power_skew_wystup_fx_fader_longstaff_extendible_kan_zhou_3fund_sharpe_rbsa_diebold_mariano_hln_laubach_williams_rstar_workloads }

pub fn andersen_sofr_futures_fra_hayre_mbs_scurve_pedersen_cdx_fep_gatheral_dupire_total_var_gregory_simm_mva_routledge_stockout_baba_cip_basis_carr_chou_symmetry_pastor_stambaugh_treynor_black_engle_granger_ecm_epstein_zin_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let s = T::from_f64(0.005);
    let dx0 = x[0] * s;
    let dx1 = x[1] * s;
    let dx2 = x[2] * s;
    let dx3 = x[3] * s;

    let sofr_fut = ql_curves::evaluate_andersen_sofr_futures_fra_convexity(
        &ql_curves::AndersenSofrFuturesFraConvexitySpec {
            unadjusted_fra_forward_rate_f0: T::from_f64(0.0435) + dx0,
            short_rate_volatility_sigma_r: T::from_f64(0.0115) + dx1 * T::from_f64(0.2),
            hull_white_mean_reversion_kappa: T::from_f64(0.06) + dx2,
            accrual_start_years_t1: T::from_f64(3.0) + x[3] * T::from_f64(0.1),
            accrual_fraction_tau: T::from_f64(0.25),
            contract_notional_mm: T::from_f64(10.0),
        },
    );

    let mbs_prep = ql_fixed_income::evaluate_hayre_richard_roll_mbs_prepayment(
        &ql_fixed_income::HayreRichardRollMbsPrepaymentSpec {
            pool_wac_coupon_rate: T::from_f64(0.062) + dx0,
            prevailing_mortgage_rate_r_mtg: T::from_f64(0.051) + dx1,
            loan_age_months_wala: T::from_f64(24.0) + x[2],
            cumulative_burnout_exposure: T::from_f64(0.35) + dx3,
            burnout_sensitivity_beta: T::from_f64(0.60),
            s_curve_steepness_gamma: T::from_f64(65.0),
            seasonal_turnover_multiplier: T::from_f64(1.08),
        },
    );

    let cdx_opt = ql_credit::evaluate_pedersen_okane_index_option_fep_smile(
        &ql_credit::PedersenOkaneIndexOptionFepSmileSpec {
            spot_index_spread_s0: T::from_f64(0.0085) + dx0 * T::from_f64(0.2),
            strike_spread_k: T::from_f64(0.0090) + dx1 * T::from_f64(0.2),
            standard_running_coupon_c: T::from_f64(0.0100),
            spread_volatility_sigma: T::from_f64(0.45) + dx2,
            option_expiry_years_te: T::from_f64(0.50),
            index_maturity_years_tm: T::from_f64(5.50),
            recovery_rate_r: T::from_f64(0.40),
            ois_discount_rate_r: T::from_f64(0.040) + dx3,
        },
    );

    let dup_lv = ql_vol::evaluate_gatheral_total_variance_dupire_local_vol(
        &ql_vol::GatheralTotalVarianceDupireLocalVolSpec {
            log_forward_moneyness_y: T::from_f64(-0.08) + dx0,
            atm_implied_vol_sigma0: T::from_f64(0.21) + dx1,
            log_moneyness_skew_s: T::from_f64(-0.24) + dx2,
            log_moneyness_convexity_c: T::from_f64(0.35) + dx3,
            term_structure_slope_theta_t: T::from_f64(0.015),
            maturity_years_t: T::from_f64(0.50),
        },
    );

    let simm_mva = ql_xva::evaluate_gregory_kenyon_simm_mva_funding(
        &ql_xva::GregoryKenyonSimmMvaFundingSpec {
            initial_simm_margin_im0: T::from_f64(42.0) + x[0],
            ccp_cleared_margin_ratio: T::from_f64(0.62) + dx1,
            bank_funding_spread_s_f: T::from_f64(0.0095) + dx2 * T::from_f64(0.2),
            custodian_remuneration_spread_s_c: T::from_f64(0.0015),
            bank_hazard_rate_lambda_b: T::from_f64(0.012),
            counterparty_hazard_rate_lambda_c: T::from_f64(0.018) + dx3,
            ois_discount_rate_r: T::from_f64(0.038),
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let rss_stor = ql_commodities::evaluate_routledge_seppi_spatt_stockout_backwardation(
        &ql_commodities::RoutledgeSeppiSpattStockoutBackwardationSpec {
            spot_commodity_price_s0: T::from_f64(78.0) + x[0],
            discretionary_inventory_i: T::from_f64(0.24) + dx1,
            critical_stockout_threshold_i_star: T::from_f64(0.20),
            base_abundant_volatility_sigma0: T::from_f64(0.22) + dx2,
            stockout_volatility_spike_eta: T::from_f64(0.85) + dx3,
            interest_plus_storage_cost_rate_c: T::from_f64(0.065),
            convenience_scarcity_slope_alpha: T::from_f64(0.16),
            maturity_years_t: T::from_f64(0.50),
        },
    );

    let cip = ql_fx::evaluate_baba_packer_cip_cross_currency_basis_wedge(
        &ql_fx::BabaPackerCipCrossCurrencyBasisWedgeSpec {
            spot_fx_s0: T::from_f64(1.0800) + dx0,
            market_outright_forward_fx_f: T::from_f64(1.1015) + dx1,
            domestic_usd_ois_rate_rd: T::from_f64(0.0480) + dx2,
            foreign_ois_rate_rf: T::from_f64(0.0310) + dx3,
            gsib_leverage_ratio_capital_charge_bps: T::from_f64(14.0),
            fx_swap_bid_ask_and_funding_haircut_bps: T::from_f64(4.5),
            maturity_years_t: T::from_f64(1.0),
        },
    );

    let pcs_bar = ql_exotics::evaluate_carr_chou_put_call_symmetry_barrier_replication(
        &ql_exotics::CarrChouPutCallSymmetryBarrierReplicationSpec {
            spot_price_s0: T::from_f64(100.0) + x[0],
            strike_price_k: T::from_f64(102.0) + x[1],
            down_and_out_barrier_h: T::from_f64(90.0),
            risk_free_rate_r: T::from_f64(0.04) + dx2,
            dividend_yield_q: T::from_f64(0.04),
            volatility_sigma: T::from_f64(0.22) + dx3,
            maturity_years_t: T::from_f64(0.75),
        },
    );

    let ps_shrink = ql_portfolio::evaluate_pastor_stambaugh_factor_prior_shrinkage(
        &ql_portfolio::PastorStambaughFactorPriorShrinkageSpec {
            sample_ols_alpha_hat: T::from_f64(0.035) + dx0,
            sample_factor_beta_hat: T::from_f64(1.12) + dx1,
            residual_return_variance_sigma_eps2: T::from_f64(0.018) + dx2,
            prior_mispricing_std_sigma_alpha: T::from_f64(0.020) + dx3,
            benchmark_excess_mean_mu_m: T::from_f64(0.065),
            benchmark_return_variance_sigma_m2: T::from_f64(0.025),
            sample_length_periods_t: T::from_f64(60.0),
            risk_aversion_gamma: T::from_f64(3.0),
        },
    );

    let tb_app = ql_portfolio::evaluate_treynor_black_appraisal_portfolio(
        &ql_portfolio::TreynorBlackAppraisalPortfolioSpec {
            security_alphas: [
                T::from_f64(0.024) + dx0,
                T::from_f64(0.018) + dx1,
                T::from_f64(0.012) + dx2,
            ],
            security_market_betas: [T::from_f64(1.15), T::from_f64(0.92), T::from_f64(1.05)],
            security_residual_variances: [
                T::from_f64(0.035) + dx3,
                T::from_f64(0.025),
                T::from_f64(0.020),
            ],
            market_excess_return_mu_m: T::from_f64(0.065),
            market_return_variance_sigma_m2: T::from_f64(0.0256),
        },
    );

    let eg_ecm = ql_dml::evaluate_engle_granger_cointegration_ecm_half_life(
        &ql_dml::EngleGrangerCointegrationEcmHalfLifeSpec {
            variance_asset_x: T::from_f64(0.042) + dx0,
            covariance_xy: T::from_f64(0.038) + dx1,
            spread_lag1_autocorrelation_phi: T::from_f64(0.86) + dx2,
            spread_innovation_sigma_e: T::from_f64(0.015) + dx3,
            current_disequilibrium_spread_z: T::from_f64(0.025),
            sample_observations_t: T::from_f64(250.0),
            time_step_years_dt: T::from_f64(1.0 / 252.0),
        },
    );

    let ez_sdf = ql_models::evaluate_epstein_zin_weil_recursive_utility_sdf(
        &ql_models::EpsteinZinWeilRecursiveUtilitySdfSpec {
            subjective_discount_beta: T::from_f64(0.988),
            relative_risk_aversion_gamma: T::from_f64(7.5) + x[0],
            intertemporal_elasticity_psi: T::from_f64(1.5) + dx1,
            expected_consumption_growth_gc: T::from_f64(0.018) + dx2,
            consumption_growth_volatility_sigma_c: T::from_f64(0.022) + dx3,
            wealth_portfolio_return_volatility_sigma_w: T::from_f64(0.145),
            consumption_wealth_correlation_rho_cw: T::from_f64(0.65),
        },
    );

    [
        sofr_fut.hull_white_futures_fra_convexity_bps,
        mbs_prep.annualized_cpr,
        cdx_opt.payer_index_swaption_pv_bps,
        dup_lv.dupire_local_volatility,
        simm_mva.mva_savings_from_central_clearing,
        rss_stor.equilibrium_forward_price,
        cip.covered_interest_parity_basis_bps,
        pcs_bar.static_replicated_down_and_out_call,
        ps_shrink.dogmatic_benchmark_weight,
        tb_app.combined_tangency_sharpe_ratio,
        eg_ecm.expected_next_step_spread_change + eg_ecm.stationary_spread_variance,
        ez_sdf.hansen_jagannathan_max_sharpe_bound + ez_sdf.equilibrium_real_risk_free_rate,
    ]
}

def_dual4_benchmark! { [12] benchmark_andersen_sofr_futures_fra_hayre_mbs_scurve_pedersen_cdx_fep_gatheral_dupire_total_var_gregory_simm_mva_routledge_stockout_baba_cip_basis_carr_chou_symmetry_pastor_stambaugh_treynor_black_engle_granger_ecm_epstein_zin_sdf => "57_andersen_sofr_futures_fra_hayre_mbs_scurve_pedersen_cdx_fep_gatheral_dupire_total_var_gregory_simm_mva_routledge_stockout_baba_cip_basis_carr_chou_symmetry_pastor_stambaugh_treynor_black_engle_granger_ecm_epstein_zin_sdf", "SOFR-Fut-FRA / Hayre-MBS-SCurve / CDX-Option-FEP / Dupire-TotalVar-LV / SIMM-MVA-Funding / Excess-Inventory-Forward / CIP-Basis-Wedge / Carr-Chou-Symmetry / Pastor-Stambaugh / Treynor-Black / Engle-Granger-ECM / Epstein-Zin-SDF AD", 1e-3, andersen_sofr_futures_fra_hayre_mbs_scurve_pedersen_cdx_fep_gatheral_dupire_total_var_gregory_simm_mva_routledge_stockout_baba_cip_basis_carr_chou_symmetry_pastor_stambaugh_treynor_black_engle_granger_ecm_epstein_zin_sdf_workloads }

pub fn litterman_scheinkman_pca_fly_tf_split_cb_hull_white_double_t_cdo_roger_lee_moment_wings_brigo_capponi_cds_contagion_schwartz_ou_futures_wystup_dcd_yield_passport_option_grs_factor_ftest_bouchaud_sqrt_impact_bns_bipower_har_cj_lettau_ludvigson_cay_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let dx0 = x[0] * T::from_f64(0.01);
    let dx1 = x[1] * T::from_f64(0.01);
    let dx2 = x[2] * T::from_f64(0.01);
    let dx3 = x[3] * T::from_f64(0.01);

    let pca_fly = ql_curves::evaluate_litterman_scheinkman_butterfly_pca_carry_rolldown(
        &ql_curves::LittermanScheinkmanButterflyPcaSpec {
            short_wing_duration_d1: T::from_f64(1.92) + dx0,
            belly_duration_d2: T::from_f64(4.55) + dx1,
            long_wing_duration_d3: T::from_f64(8.40) + dx2,
            short_wing_slope_loading_s1: T::from_f64(-0.65),
            belly_slope_loading_s2: T::from_f64(-0.10),
            long_wing_slope_loading_s3: T::from_f64(0.48),
            short_wing_convexity_c1: T::from_f64(4.2),
            belly_convexity_c2: T::from_f64(23.5),
            long_wing_convexity_c3: T::from_f64(82.0),
            parallel_yield_shift_bps: T::from_f64(50.0) + x[3],
        },
    );

    let tf_cb = ql_fixed_income::evaluate_tsiveriotis_fernandes_split_discount_convertible(
        &ql_fixed_income::TsiveriotisFernandesSplitConvertibleSpec {
            stock_price_s0: T::from_f64(96.0) + x[0],
            conversion_ratio_cr: T::from_f64(1.0) + dx1,
            par_redemption_value: T::from_f64(100.0),
            annual_coupon_rate_c: T::from_f64(0.035),
            risk_free_rate_r: T::from_f64(0.040) + dx2,
            credit_spread_sc: T::from_f64(0.025) + dx3,
            dividend_yield_q: T::from_f64(0.012),
            equity_volatility_sigma: T::from_f64(0.28),
            maturity_years_t: T::from_f64(3.0),
        },
    );

    let dt_cdo = ql_credit::evaluate_hull_white_double_t_cdo_tail_copula(
        &ql_credit::HullWhiteDoubleTCdoTailCopulaSpec {
            portfolio_default_probability_q: T::from_f64(0.045) + dx0 * T::from_f64(0.2),
            recovery_rate_r: T::from_f64(0.40) + dx1,
            factor_correlation_rho: T::from_f64(0.30) + dx2,
            student_t_degrees_of_freedom_nu: T::from_f64(4.0) + dx3 * T::from_f64(10.0),
            equity_detachment_k1: T::from_f64(0.03),
            senior_attachment_k2: T::from_f64(0.15),
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let lee_wing = ql_vol::evaluate_roger_lee_wing_moment_slope_bound(
        &ql_vol::RogerLeeWingMomentSlopeBoundSpec {
            critical_upper_moment_p_tilde: T::from_f64(3.5) + x[0],
            critical_lower_moment_q_tilde: T::from_f64(1.8) + x[1],
            atm_total_variance_w0: T::from_f64(0.04) + dx2,
            extreme_log_moneyness_k: T::from_f64(-0.45) + dx3,
            maturity_years_t: T::from_f64(0.50),
        },
    );

    let cds_cont = ql_xva::evaluate_brigo_capponi_cds_contagion_gap_cva(
        &ql_xva::BrigoCapponiCdsContagionGapCvaSpec {
            reference_hazard_rate_lambda_ref: T::from_f64(0.025) + dx0 * T::from_f64(0.2),
            protection_seller_hazard_rate_lambda_c: T::from_f64(0.020) + dx1 * T::from_f64(0.2),
            contractual_running_spread_s_cds: T::from_f64(0.010),
            contagion_spread_jump_gamma: T::from_f64(0.85) + dx2 * T::from_f64(5.0),
            simultaneous_default_prob_p_sim: T::from_f64(0.06) + dx3 * T::from_f64(0.5),
            reference_recovery_rate_r_ref: T::from_f64(0.40),
            counterparty_recovery_rate_r_c: T::from_f64(0.40),
            ois_discount_rate_r: T::from_f64(0.038),
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let sch_fut = ql_commodities::evaluate_schwartz_one_factor_mean_reverting_log_futures(
        &ql_commodities::SchwartzOneFactorLogFuturesSpec {
            spot_commodity_price_s0: T::from_f64(76.0) + x[0],
            risk_neutral_long_run_log_price_mu_star: T::from_f64(4.25) + dx1,
            mean_reversion_speed_kappa: T::from_f64(0.85) + dx2 * T::from_f64(5.0),
            spot_log_volatility_sigma: T::from_f64(0.34) + dx3,
            option_expiry_years_te: T::from_f64(0.50),
            futures_maturity_years_tf: T::from_f64(1.00),
            option_strike_price_k: T::from_f64(74.0),
            risk_free_rate_r: T::from_f64(0.042),
        },
    );

    let dcd = ql_fx::evaluate_wystup_dual_currency_deposit_yield_enhancement(
        &ql_fx::WystupDualCurrencyDepositYieldSpec {
            spot_fx_s0: T::from_f64(1.0850) + dx0,
            conversion_strike_fx_k: T::from_f64(1.0700) + dx1,
            domestic_deposit_rate_rd: T::from_f64(0.045) + dx2,
            foreign_deposit_rate_rf: T::from_f64(0.030),
            fx_volatility_sigma: T::from_f64(0.105) + dx3,
            deposit_tenor_years_t: T::from_f64(0.25),
            bank_structuring_margin_pct: T::from_f64(0.15),
        },
    );

    let pass_opt = ql_exotics::evaluate_hyer_lipton_pugachevsky_passport_option(
        &ql_exotics::HyerLiptonPugachevskyPassportOptionSpec {
            spot_price_s0: T::from_f64(100.0) + x[0],
            initial_trading_account_w0: T::from_f64(2.0) + x[1],
            max_position_limit_q_max: T::from_f64(1.0),
            risk_free_rate_r: T::from_f64(0.04) + dx2,
            cost_of_carry_b: T::from_f64(0.02),
            volatility_sigma: T::from_f64(0.25) + dx3,
            maturity_years_t: T::from_f64(1.0),
        },
    );

    let grs = ql_portfolio::evaluate_gibbons_ross_shanken_multivariate_factor_ftest(
        &ql_portfolio::GibbonsRossShankenFactorFTestSpec {
            alpha_quadratic_form_sr_alpha2: T::from_f64(0.145) + dx0,
            benchmark_factor_sharpe_ratio_sr_f: T::from_f64(0.42) + dx1,
            sample_observations_t: T::from_f64(180.0) + x[2],
            test_assets_count_n: T::from_f64(25.0) + x[3],
            factor_count_k: T::from_f64(3.0),
        },
    );

    let sqrt_imp = ql_portfolio::evaluate_bouchaud_gatheral_square_root_metaorder_impact(
        &ql_portfolio::BouchaudGatheralSquareRootImpactSpec {
            metaorder_shares_q: T::from_f64(250_000.0) + x[0] * T::from_f64(1000.0),
            average_daily_volume_adv: T::from_f64(5_000_000.0),
            daily_return_volatility_sigma_d: T::from_f64(0.018) + dx1 * T::from_f64(0.2),
            y_prefactor_constant: T::from_f64(0.65) + dx2,
            impact_concavity_exponent_delta: T::from_f64(0.50),
            propagator_decay_exponent_beta: T::from_f64(0.55) + dx3,
            post_trade_elapsed_ratio_tau_over_t: T::from_f64(1.0),
        },
    );

    let bns_har = ql_dml::evaluate_barndorff_nielsen_shephard_bipower_jump_har_cj(
        &ql_dml::BarndorffNielsenShephardHarCjSpec {
            daily_realized_variance_rv: T::from_f64(0.00042) + dx0 * T::from_f64(1e-3),
            daily_bipower_variation_bv: T::from_f64(0.00028) + dx1 * T::from_f64(1e-3),
            daily_tripower_quarticity_tq: T::from_f64(1.15e-7),
            weekly_continuous_bv_w: T::from_f64(0.00024) + dx2 * T::from_f64(1e-3),
            monthly_continuous_bv_m: T::from_f64(0.00020) + dx3 * T::from_f64(1e-3),
            intraday_sampling_frequency_m: T::from_f64(78.0),
        },
    );

    let ll_cay = ql_models::evaluate_lettau_ludvigson_cay_consumption_wealth_forecast(
        &ql_models::LettauLudvigsonCayForecastSpec {
            log_consumption_c: T::from_f64(9.865) + dx0,
            log_asset_wealth_a: T::from_f64(11.20) + dx1,
            log_labor_income_y: T::from_f64(9.25) + dx2,
            asset_wealth_cointegrating_share_omega: T::from_f64(0.31),
            unconditional_equity_premium_gamma0: T::from_f64(0.062),
            cay_predictive_slope_beta_cay: T::from_f64(2.15),
            conditional_market_volatility_sigma_m: T::from_f64(0.16) + dx3,
        },
    );

    [
        pca_fly.convexity_pnl_advantage_bps,
        tf_cb.tsiveriotis_fernandes_convertible_value,
        dt_cdo.senior_tranche_tail_spread_bps + dt_cdo.double_t_equity_tranche_expected_loss,
        lee_wing.asymptotic_wing_implied_volatility,
        cds_cont.total_contagion_adjusted_cds_cva,
        sch_fut.futures_call_option_price,
        dcd.enhanced_dcd_coupon_rate,
        pass_opt.carry_adjusted_passport_value,
        grs.grs_f_statistic,
        sqrt_imp.post_trade_decayed_impact_bps,
        bns_har.har_cj_annualized_volatility_forecast,
        ll_cay.conditional_market_sharpe_ratio,
    ]
}

def_dual4_benchmark! { [12] benchmark_litterman_scheinkman_pca_fly_tf_split_cb_hull_white_double_t_cdo_roger_lee_moment_wings_brigo_capponi_cds_contagion_schwartz_ou_futures_wystup_dcd_yield_passport_option_grs_factor_ftest_bouchaud_sqrt_impact_bns_bipower_har_cj_lettau_ludvigson_cay => "58_litterman_scheinkman_pca_fly_tf_split_cb_hull_white_double_t_cdo_roger_lee_moment_wings_brigo_capponi_cds_contagion_schwartz_ou_futures_wystup_dcd_yield_passport_option_grs_factor_ftest_bouchaud_sqrt_impact_bns_bipower_har_cj_lettau_ludvigson_cay", "PCA-Fly-Carry / TF-Split-CB / Double-t-CDO / Roger-Lee-Wings / CDS-Contagion-CVA / Schwartz-Log-Spot-OU-Futures / FX-DCD-Yield / Passport-Opt / GRS-Factor-FTest / Sqrt-Metaorder / BNS-HAR-CJ / Lettau-Ludvigson-cay AD", 1e-3, litterman_scheinkman_pca_fly_tf_split_cb_hull_white_double_t_cdo_roger_lee_moment_wings_brigo_capponi_cds_contagion_schwartz_ou_futures_wystup_dcd_yield_passport_option_grs_factor_ftest_bouchaud_sqrt_impact_bns_bipower_har_cj_lettau_ludvigson_cay_workloads }

pub fn piterbarg_collateral_option_tuckman_rolldown_merton_kmv_dd_hagan_bartlett_sabr_pykhtin_mpor_spike_deng_locational_ftr_wystup_digital_overhedge_conze_fixed_lookback_tasche_hot_spots_es_frazzini_bab_pesaran_timmermann_lucas_mehra_prescott_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let dx0 = x[0] * T::from_f64(0.01);
    let dx1 = x[1] * T::from_f64(0.01);
    let dx2 = x[2] * T::from_f64(0.01);
    let dx3 = x[3] * T::from_f64(0.01);

    let pit_opt = ql_curves::evaluate_piterbarg_collateral_choice_option_funding_wedge(
        &ql_curves::PiterbargCollateralOptionFundingWedgeSpec {
            spot_price_s0: T::from_f64(100.0) + x[0],
            strike_price_k: T::from_f64(100.0),
            csa_collateral_rate_r_c: T::from_f64(0.038) + dx1,
            equity_repo_financing_rate_r_r: T::from_f64(0.042),
            unsecured_funding_spread_s_f: T::from_f64(0.015) + dx2,
            dividend_yield_q: T::from_f64(0.015),
            equity_volatility_sigma_s: T::from_f64(0.24) + dx3,
            funding_spread_volatility_sigma_f: T::from_f64(0.008),
            equity_funding_correlation_rho_sf: T::from_f64(-0.35),
            maturity_years_t: T::from_f64(2.0),
        },
    );

    let tuck_roll = ql_fixed_income::evaluate_tuckman_par_spot_forward_rolldown_horizon_return(
        &ql_fixed_income::TuckmanRolldownHorizonReturnSpec {
            initial_maturity_years_t: T::from_f64(7.0),
            holding_horizon_years_dt: T::from_f64(1.0),
            current_bond_yield_y_t: T::from_f64(0.0445) + dx0,
            rolled_maturity_yield_y_t_minus_dt: T::from_f64(0.0420) + dx1,
            short_financing_rate_r_dt: T::from_f64(0.0380) + dx2,
            annual_coupon_rate_c: T::from_f64(0.0450),
            modified_duration_at_horizon_d_mod: T::from_f64(5.20),
            convexity_at_horizon_conv: T::from_f64(32.5),
            expected_parallel_shift_bps: T::from_f64(15.0) + x[3],
        },
    );

    let kmv_dd = ql_credit::evaluate_merton_kmv_distance_to_default_credit_equity_hedge(
        &ql_credit::MertonKmvDistanceToDefaultHedgeSpec {
            asset_value_v_a: T::from_f64(165.0) + x[0],
            short_term_debt_std: T::from_f64(45.0) + x[1],
            long_term_debt_ltd: T::from_f64(90.0),
            physical_asset_drift_mu_a: T::from_f64(0.075) + dx2,
            risk_free_rate_r: T::from_f64(0.040),
            asset_volatility_sigma_a: T::from_f64(0.24) + dx3,
            horizon_years_t: T::from_f64(3.0),
        },
    );

    let bart_sabr = ql_vol::evaluate_hagan_bartlett_normal_sabr_minimum_variance_greeks(
        &ql_vol::HaganBartlettNormalSabrGreeksSpec {
            forward_rate_f: T::from_f64(0.038) + dx0,
            strike_rate_k: T::from_f64(0.042),
            sabr_alpha: T::from_f64(0.045) + dx1,
            sabr_beta: T::from_f64(0.50),
            sabr_rho: T::from_f64(-0.35) + dx2,
            sabr_nu: T::from_f64(0.40) + dx3,
            option_expiry_t: T::from_f64(2.0),
            ois_discount_factor_df: T::from_f64(0.925),
        },
    );

    let mpor_spk = ql_xva::evaluate_pykhtin_brownian_bridge_mpor_cashflow_spike_epe(
        &ql_xva::PykhtinMporCashflowSpikeEpeSpec {
            annualized_portfolio_mtm_volatility_sigma: T::from_f64(28.0) + x[0],
            margin_period_of_risk_years_tau_mpor: T::from_f64(10.0 / 252.0),
            csa_threshold_plus_mta: T::from_f64(2.5) + dx1 * T::from_f64(10.0),
            independent_amount_held_ia: T::from_f64(1.0),
            contractual_cashflow_paid_in_mpor: T::from_f64(6.0) + x[2],
            post_payment_lookback_weight_theta: T::from_f64(0.60),
            counterparty_hazard_rate_lambda: T::from_f64(0.022) + dx3,
            counterparty_recovery_rate_r: T::from_f64(0.40),
            ois_discount_rate_r: T::from_f64(0.038),
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let ftr_opt = ql_commodities::evaluate_deng_johnson_locational_transmission_congestion_option(
        &ql_commodities::DengJohnsonTransmissionCongestionOptionSpec {
            sink_hub_forward_price_fb: T::from_f64(68.0) + x[0],
            source_hub_forward_price_fa: T::from_f64(54.0) + x[1],
            transmission_loss_factor_eta: T::from_f64(0.96),
            wheeling_tariff_strike_k_trans: T::from_f64(4.5) + dx2 * T::from_f64(10.0),
            sink_hub_volatility_sigma_b: T::from_f64(0.48) + dx3,
            source_hub_volatility_sigma_a: T::from_f64(0.42),
            hub_price_correlation_rho_ab: T::from_f64(0.78),
            risk_free_rate_r: T::from_f64(0.04),
            expiry_years_t: T::from_f64(0.50),
        },
    );

    let fx_dig = ql_fx::evaluate_wystup_fx_digital_call_spread_skew_overhedge(
        &ql_fx::WystupFxDigitalSkewOverhedgeSpec {
            spot_fx_s0: T::from_f64(1.0850) + dx0,
            digital_strike_k: T::from_f64(1.1000) + dx1,
            domestic_rate_rd: T::from_f64(0.045),
            foreign_rate_rf: T::from_f64(0.030),
            atm_or_strike_vol_sigma_k: T::from_f64(0.095) + dx2,
            smile_slope_dsigma_dk: T::from_f64(-0.18) + dx3,
            call_spread_half_width_dk: T::from_f64(0.0050),
            expiry_years_t: T::from_f64(0.50),
        },
    );

    let cv_lb = ql_exotics::evaluate_conze_viswanathan_fixed_strike_lookback_excursion(
        &ql_exotics::ConzeViswanathanFixedStrikeLookbackSpec {
            spot_price_s0: T::from_f64(100.0) + x[0],
            fixed_strike_k: T::from_f64(105.0) + x[1],
            risk_free_rate_r: T::from_f64(0.050) + dx2,
            dividend_yield_q: T::from_f64(0.015),
            volatility_sigma: T::from_f64(0.25) + dx3,
            maturity_years_t: T::from_f64(1.0),
        },
    );

    let hot_es = ql_portfolio::evaluate_tasche_litterman_hot_spots_best_hedge_es_decomposition(
        &ql_portfolio::TascheLittermanHotSpotsBestHedgeSpec {
            focal_position_weight_w1: T::from_f64(0.45) + dx0,
            core_portfolio_weight_w2: T::from_f64(0.55) + dx1,
            focal_asset_volatility_sigma1: T::from_f64(0.28) + dx2,
            core_portfolio_volatility_sigma2: T::from_f64(0.16),
            asset_core_correlation_rho12: T::from_f64(0.50) + dx3,
            focal_expected_return_mu1: T::from_f64(0.08),
            core_expected_return_mu2: T::from_f64(0.06),
            gaussian_es_tail_multiplier_m_alpha: T::from_f64(2.338),
        },
    );

    let bab = ql_portfolio::evaluate_frazzini_pedersen_betting_against_beta_zero_beta_capm(
        &ql_portfolio::FrazziniPedersenBettingAgainstBetaSpec {
            low_beta_portfolio_beta_l: T::from_f64(0.65) + dx0,
            high_beta_portfolio_beta_h: T::from_f64(1.45) + dx1,
            low_beta_expected_return_r_l: T::from_f64(0.088) + dx2,
            high_beta_expected_return_r_h: T::from_f64(0.118),
            risk_free_rate_r_f: T::from_f64(0.038),
            shadow_funding_constraint_spread_psi: T::from_f64(0.022) + dx3,
            bab_factor_volatility_sigma_bab: T::from_f64(0.105),
        },
    );

    let pt_dir = ql_dml::evaluate_pesaran_timmermann_directional_timing_hit_ratio_test(
        &ql_dml::PesaranTimmermannDirectionalTimingSpec {
            true_positive_up_fraction_p11: T::from_f64(0.34) + dx0,
            true_negative_down_fraction_p00: T::from_f64(0.25) + dx1,
            false_positive_up_fraction_p01: T::from_f64(0.20) + dx2,
            sample_observations_t: T::from_f64(250.0),
            mean_absolute_return_move_bps: T::from_f64(85.0) + x[3],
        },
    );

    let lmp = ql_models::evaluate_lucas_mehra_prescott_endowment_tree_equity_premium(
        &ql_models::LucasMehraPrescottEndowmentTreeSpec {
            mean_consumption_growth_mu_c: T::from_f64(0.018) + dx0 * T::from_f64(0.1),
            consumption_growth_vol_sigma_c: T::from_f64(0.036) + dx1 * T::from_f64(0.2),
            dividend_consumption_leverage_lambda: T::from_f64(3.0) + dx2 * T::from_f64(5.0),
            crra_risk_aversion_gamma: T::from_f64(2.5) + dx3 * T::from_f64(5.0),
            subjective_discount_factor_beta: T::from_f64(0.99),
            historical_observed_equity_premium: T::from_f64(0.0618),
        },
    );

    [
        pit_opt.total_piterbarg_funding_adjusted_call_price,
        tuck_roll.horizon_expected_excess_return_pct,
        kmv_dd.structural_credit_spread_bps
            + kmv_dd.physical_distance_to_default_dd * T::from_f64(10.0),
        bart_sabr.bartlett_minimum_variance_delta,
        mpor_spk.total_mpor_collateralized_cva,
        ftr_opt.ftr_option_value_per_mwh,
        fx_dig.skew_adjusted_digital_call_price,
        cv_lb.fixed_strike_lookback_call_value,
        hot_es.total_portfolio_expected_shortfall + hot_es.focal_component_expected_shortfall,
        bab.bab_factor_sharpe_ratio + bab.theoretical_funding_constrained_bab_alpha,
        pt_dir.pesaran_timmermann_z_statistic + pt_dir.directional_timing_expected_edge_bps,
        lmp.lucas_tree_price_dividend_ratio,
    ]
}

def_dual4_benchmark! { [12] benchmark_piterbarg_collateral_option_tuckman_rolldown_merton_kmv_dd_hagan_bartlett_sabr_pykhtin_mpor_spike_deng_locational_ftr_wystup_digital_overhedge_conze_fixed_lookback_tasche_hot_spots_es_frazzini_bab_pesaran_timmermann_lucas_mehra_prescott => "59_piterbarg_collateral_option_tuckman_rolldown_merton_kmv_dd_hagan_bartlett_sabr_pykhtin_mpor_spike_deng_locational_ftr_wystup_digital_overhedge_conze_fixed_lookback_tasche_hot_spots_es_frazzini_bab_pesaran_timmermann_lucas_mehra_prescott", "Piterbarg-Coll-Opt / Tuckman-Rolldown / Merton-KMV-DD / Bartlett-SABR / Pykhtin-MPoR-Spike / Deng-FTR-Opt / Wystup-FX-Digital / Conze-Fixed-Lookback / Tasche-Hot-Spots-ES / Frazzini-BAB / Pesaran-Timmermann / Lucas-Mehra-Prescott AD", 1e-3, piterbarg_collateral_option_tuckman_rolldown_merton_kmv_dd_hagan_bartlett_sabr_pykhtin_mpor_spike_deng_locational_ftr_wystup_digital_overhedge_conze_fixed_lookback_tasche_hot_spots_es_frazzini_bab_pesaran_timmermann_lucas_mehra_prescott_workloads }

pub fn gsw_svensson_curve_fabozzi_mbs_esf_vasicek_gordy_irb_ga_carr_wu_vol_drift_gregory_marginal_cva_working_brennan_storage_wystup_forward_extra_rubinstein_exchange_opt_hlz_factor_fdr_holden_subrahmanyam_kyle_bollerslev_garch_kurtosis_campbell_shiller_cape_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let dx0 = x[0] * T::from_f64(0.01);
    let dx1 = x[1] * T::from_f64(0.01);
    let dx2 = x[2] * T::from_f64(0.01);
    let dx3 = x[3] * T::from_f64(0.01);

    let gsw = ql_curves::evaluate_gurkaynak_sack_wright_svensson_treasury_forward_curve(
        &ql_curves::GswSvenssonTreasuryCurveSpec {
            svensson_beta0: T::from_f64(0.045) + dx0,
            svensson_beta1: T::from_f64(-0.012),
            svensson_beta2: T::from_f64(0.018) + dx1,
            svensson_beta3: T::from_f64(-0.010),
            svensson_tau1: T::from_f64(1.80) + x[2] * T::from_f64(0.1),
            svensson_tau2: T::from_f64(6.50),
            maturity_years_t: T::from_f64(10.0),
            on_the_run_par_yield_y_otr: T::from_f64(0.0415) + dx3,
        },
    );

    let mbs_esf = ql_fixed_income::evaluate_fabozzi_hayre_mbs_excess_servicing_gfee_strip(
        &ql_fixed_income::FabozziHayreMbsExcessServicingGfeeSpec {
            pool_balance_b0: T::from_f64(100.0),
            gross_wac_rate_w: T::from_f64(0.0640) + dx0,
            net_passthrough_coupon_c: T::from_f64(0.0550),
            agency_guaranty_fee_g: T::from_f64(0.0045) + dx3 * T::from_f64(0.1),
            minimum_servicing_fee_s_min: T::from_f64(0.0025),
            prepayment_speed_cpr: T::from_f64(0.12) + dx1,
            scheduled_principal_amortization_a: T::from_f64(0.018),
            discount_rate_r: T::from_f64(0.045) + dx2,
            pool_horizon_years_t: T::from_f64(10.0),
        },
    );

    let irb_ga = ql_credit::evaluate_vasicek_gordy_asrf_irb_capital_granularity_adjustment(
        &ql_credit::VasicekGordyAsrfIrbGranularitySpec {
            unconditional_pd: T::from_f64(0.015) + dx0 * T::from_f64(0.2),
            downturn_lgd: T::from_f64(0.45) + dx1,
            asset_correlation_rho: T::from_f64(0.18) + dx2,
            confidence_level_alpha: T::from_f64(0.999),
            effective_maturity_years_m: T::from_f64(3.0),
            herfindahl_concentration_index_h: T::from_f64(0.025) + dx3 * T::from_f64(0.2),
        },
    );

    let cw_vol = ql_vol::evaluate_carr_wu_proportional_volatility_smile_drift(
        &ql_vol::CarrWuProportionalVolSmileDriftSpec {
            forward_price_f: T::from_f64(100.0) + x[0],
            strike_price_k: T::from_f64(95.0),
            atm_volatility_sigma0: T::from_f64(0.22) + dx1,
            implied_vol_of_vol_omega: T::from_f64(0.65) + dx2,
            spot_vol_correlation_rho: T::from_f64(-0.70),
            implied_vol_drift_mu: T::from_f64(-0.04) + dx3,
            time_to_expiry_tau: T::from_f64(0.50),
        },
    );

    let greg_cva = ql_xva::evaluate_gregory_incremental_marginal_netting_set_cva(
        &ql_xva::GregoryIncrementalMarginalNettingCvaSpec {
            existing_portfolio_mtm_m1: T::from_f64(12.0) + x[0],
            new_trade_mtm_m2: T::from_f64(-4.0) + x[1],
            existing_portfolio_vol_sigma1: T::from_f64(18.0),
            new_trade_vol_sigma2: T::from_f64(10.0),
            exposure_correlation_rho12: T::from_f64(-0.35) + dx2,
            counterparty_hazard_rate_lambda: T::from_f64(0.024) + dx3,
            counterparty_recovery_rate_r: T::from_f64(0.40),
            ois_discount_rate_r: T::from_f64(0.038),
            maturity_years_t: T::from_f64(4.0),
        },
    );

    let wb_stor = ql_commodities::evaluate_working_brennan_storage_convenience_yield_curve(
        &ql_commodities::WorkingBrennanStorageConvenienceYieldSpec {
            spot_price_s0: T::from_f64(75.0) + x[0],
            inventory_to_consumption_ratio_i: T::from_f64(0.11) + dx1,
            minimum_pipeline_inventory_i_min: T::from_f64(0.08),
            convenience_yield_convexity_alpha: T::from_f64(0.018) + dx2 * T::from_f64(0.2),
            stockout_steepness_exponent_gamma: T::from_f64(0.85),
            physical_storage_cost_rate_u: T::from_f64(0.045),
            risk_free_rate_r: T::from_f64(0.040) + dx3,
            futures_maturity_years_t: T::from_f64(1.0),
        },
    );

    let fx_fe = ql_fx::evaluate_wystup_fx_forward_extra_participating_collar(
        &ql_fx::WystupFxForwardExtraCollarSpec {
            spot_fx_s0: T::from_f64(1.0850) + dx0,
            worst_case_strike_k: T::from_f64(1.0950) + dx1,
            downside_trigger_barrier_b: T::from_f64(1.0350) + dx2,
            domestic_rate_rd: T::from_f64(0.045),
            foreign_rate_rf: T::from_f64(0.030),
            strike_vol_sigma_k: T::from_f64(0.095) + dx3,
            put_wing_skew_slope_xi: T::from_f64(-0.14),
            expiry_years_t: T::from_f64(0.50),
        },
    );

    let ex_on_ex = ql_exotics::evaluate_rubinstein_margrabe_exchange_on_exchange_option(
        &ql_exotics::RubinsteinMargrabeExchangeOnExchangeSpec {
            spot_asset1_s1: T::from_f64(105.0) + x[0],
            spot_asset2_s2: T::from_f64(100.0) + x[1],
            compound_strike_fraction_q: T::from_f64(0.04),
            dividend_yield_q1: T::from_f64(0.015),
            dividend_yield_q2: T::from_f64(0.025),
            volatility_sigma1: T::from_f64(0.24) + dx2,
            volatility_sigma2: T::from_f64(0.20),
            asset_correlation_rho: T::from_f64(0.55) + dx3,
            underlying_expiry_years_t2: T::from_f64(1.50),
        },
    );

    let hlz_fdr = ql_portfolio::evaluate_harvey_liu_zhu_factor_tstat_fdr_haircut(
        &ql_portfolio::HarveyLiuZhuFactorFdrHaircutSpec {
            observed_factor_t_stat: T::from_f64(3.25) + x[0] * T::from_f64(0.1),
            sample_months_t: T::from_f64(240.0),
            total_tested_factors_m: T::from_f64(316.0) + x[1] * T::from_f64(10.0),
            target_fdr_alpha: T::from_f64(0.05) + dx2 * T::from_f64(0.2),
            prior_true_factor_prob_p0: T::from_f64(0.15) + dx3,
            prior_true_sharpe_std_sigma0: T::from_f64(0.35),
        },
    );

    let hs_kyle = ql_portfolio::evaluate_holden_subrahmanyam_multi_insider_kyle_equilibrium(
        &ql_portfolio::HoldenSubrahmanyamMultiInsiderKyleSpec {
            number_of_insiders_n: T::from_f64(4.0) + x[0] * T::from_f64(0.2),
            fundamental_value_vol_sigma_v: T::from_f64(2.50) + dx1 * T::from_f64(10.0),
            noise_trader_volume_vol_sigma_u: T::from_f64(120.0) + x[2],
            private_valuation_surprise_dv: T::from_f64(1.80) + dx3 * T::from_f64(10.0),
            prior_reference_price_p0: T::from_f64(100.0),
        },
    );

    let garch_ts = ql_dml::evaluate_bollerslev_tsay_garch_term_structure_kurtosis(
        &ql_dml::BollerslevTsayGarchTermStructureSpec {
            garch_intercept_omega: T::from_f64(0.000_004),
            arch_shock_alpha: T::from_f64(0.085) + dx0 * T::from_f64(0.2),
            garch_persistence_beta: T::from_f64(0.895) + dx1 * T::from_f64(0.2),
            current_daily_variance_h1: T::from_f64(0.000_32) + dx2 * T::from_f64(0.005),
            innovation_kurtosis_kappa_z: T::from_f64(3.50) + x[3] * T::from_f64(0.1),
            forecast_horizon_days_k: T::from_f64(21.0),
        },
    );

    let cs_cape = ql_models::evaluate_campbell_shiller_cape_excess_yield_forecast(
        &ql_models::CampbellShillerCapeExcessYieldSpec {
            real_equity_index_price_p: T::from_f64(4800.0) + x[0] * T::from_f64(20.0),
            ten_year_real_average_earnings_e10: T::from_f64(160.0) + x[1] * T::from_f64(2.0),
            historical_mean_log_cape: T::from_f64(3.05),
            annual_valuation_reversion_speed_phi: T::from_f64(0.065) + dx2,
            expected_real_earnings_growth_g: T::from_f64(0.018),
            dividend_payout_ratio_d: T::from_f64(0.45),
            ten_year_real_bond_yield_y10: T::from_f64(0.019) + dx3,
        },
    );

    [
        gsw.off_the_run_liquidity_spread_bps
            + gsw.svensson_instantaneous_forward_rate * T::from_f64(100.0),
        mbs_esf.excess_servicing_strip_pv + mbs_esf.remittance_float_income_pv,
        irb_ga.total_granularity_adjusted_capital,
        cw_vol.carr_wu_arbitrage_free_implied_vol + cw_vol.vanna_volga_convexity_theta_cost,
        greg_cva.incremental_trade_cva + greg_cva.euler_marginal_trade_cva,
        wb_stor.equilibrium_futures_price,
        fx_fe.forward_extra_client_npv,
        ex_on_ex.exchange_on_exchange_call_value,
        hlz_fdr.posterior_haircutted_sharpe_ratio + hlz_fdr.bhy_fdr_critical_t_hurdle,
        hs_kyle.expected_clearing_price + hs_kyle.aggregate_insider_expected_profit,
        garch_ts.annualized_term_structure_volatility * T::from_f64(10.0)
            + garch_ts.unconditional_return_excess_kurtosis,
        cs_cape.implied_ten_year_equity_risk_premium * T::from_f64(100.0),
    ]
}

def_dual4_benchmark! { [12] benchmark_gsw_svensson_curve_fabozzi_mbs_esf_vasicek_gordy_irb_ga_carr_wu_vol_drift_gregory_marginal_cva_working_brennan_storage_wystup_forward_extra_rubinstein_exchange_opt_hlz_factor_fdr_holden_subrahmanyam_kyle_bollerslev_garch_kurtosis_campbell_shiller_cape => "60_gsw_svensson_curve_fabozzi_mbs_esf_vasicek_gordy_irb_ga_carr_wu_vol_drift_gregory_marginal_cva_working_brennan_storage_wystup_forward_extra_rubinstein_exchange_opt_hlz_factor_fdr_holden_subrahmanyam_kyle_bollerslev_garch_kurtosis_campbell_shiller_cape", "GSW-Svensson-Curve / Fabozzi-MBS-ESF / Vasicek-Gordy-IRB-GA / Carr-Wu-Vol-Drift / Gregory-Marginal-CVA / Working-Brennan-Storage / Wystup-Forward-Extra / Rubinstein-Exchange-Opt / HLZ-Factor-FDR / Holden-Subrahmanyam-Kyle / Bollerslev-GARCH-Kurtosis / Campbell-Shiller-CAPE AD", 1e-3, gsw_svensson_curve_fabozzi_mbs_esf_vasicek_gordy_irb_ga_carr_wu_vol_drift_gregory_marginal_cva_working_brennan_storage_wystup_forward_extra_rubinstein_exchange_opt_hlz_factor_fdr_holden_subrahmanyam_kyle_bollerslev_garch_kurtosis_campbell_shiller_cape_workloads }

pub fn kim_wright_shadow_rate_brennan_schwartz_cb_duffie_singleton_rmv_fukasawa_gamma_swap_burgard_kjaer_fva_carmona_durrleman_spark_wystup_fx_tarf_bgk_discrete_lookback_novy_marx_ff5_acerbi_spectral_es_corsi_har_rv_bll_news_noise_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let dx0 = x[0] * T::from_f64(0.01);
    let dx1 = x[1] * T::from_f64(0.01);
    let dx2 = x[2] * T::from_f64(0.01);
    let dx3 = x[3] * T::from_f64(0.01);

    let kw_shadow = ql_curves::evaluate_kim_wright_shadow_rate_survey_term_premium(
        &ql_curves::KimWrightShadowRateTermPremiumSpec {
            current_shadow_short_rate_s0: T::from_f64(0.015) + dx0,
            effective_lower_bound_r_min: T::from_f64(0.00125),
            mean_reversion_speed_kappa: T::from_f64(0.22) + dx1,
            risk_neutral_long_run_mean_theta_q: T::from_f64(0.044) + dx2,
            physical_long_run_mean_theta_p: T::from_f64(0.032),
            shadow_rate_volatility_sigma_s: T::from_f64(0.014),
            survey_long_run_short_rate_r_surv: T::from_f64(0.028) + dx3,
            survey_kalman_shrinkage_weight_w: T::from_f64(0.35),
            horizon_years_tau: T::from_f64(10.0),
        },
    );

    let bs_cb = ql_fixed_income::evaluate_brennan_schwartz_callable_puttable_convertible_game(
        &ql_fixed_income::BrennanSchwartzCallablePuttableCbSpec {
            stock_price_s0: T::from_f64(98.0) + x[0],
            conversion_ratio_n_c: T::from_f64(1.0),
            par_notional_n: T::from_f64(100.0),
            coupon_rate_c: T::from_f64(0.025),
            risk_free_rate_r: T::from_f64(0.04) + dx1,
            credit_spread_s_c: T::from_f64(0.022) + dx2,
            dividend_yield_q: T::from_f64(0.012),
            equity_volatility_sigma_s: T::from_f64(0.32) + dx3,
            investor_put_price_k_put: T::from_f64(96.0),
            issuer_call_trigger_price_k_call: T::from_f64(130.0),
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let ds_rmv = ql_credit::evaluate_duffie_singleton_rmv_rfv_credit_triangle_basis(
        &ql_credit::DuffieSingletonRmvRfvBasisSpec {
            risk_free_rate_r: T::from_f64(0.04) + dx0,
            hazard_rate_lambda: T::from_f64(0.03) + dx1,
            recovery_rate_rec: T::from_f64(0.40) + dx2,
            bond_coupon_rate_c: T::from_f64(0.055),
            deliverable_recovery_dispersion_sigma_r: T::from_f64(0.08) + dx3,
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let fn_gamma = ql_vol::evaluate_fukasawa_neuberger_gamma_skewness_swap_strip(
        &ql_vol::FukasawaNeubergerGammaSkewnessSwapSpec {
            forward_price_f0: T::from_f64(100.0),
            atm_volatility_sigma0: T::from_f64(0.20) + dx0,
            log_moneyness_skew_slope_alpha: T::from_f64(-0.18) + dx1,
            log_moneyness_curvature_beta: T::from_f64(0.25) + dx2,
            realized_spot_weighted_variance: T::from_f64(0.042) + dx3,
            maturity_years_t: T::from_f64(0.50),
            variance_notional_n_var: T::from_f64(100.0),
        },
    );

    let bk_xva = ql_xva::evaluate_burgard_kjaer_semi_replication_fva_cva_dva(
        &ql_xva::BurgardKjaerSemiReplicationXvaSpec {
            expected_positive_exposure_epe: T::from_f64(25.0) + x[0],
            expected_negative_exposure_ene: T::from_f64(14.0) + x[1],
            counterparty_hazard_rate_lambda_c: T::from_f64(0.022) + dx2,
            counterparty_lgd_c: T::from_f64(0.60),
            bank_hazard_rate_lambda_b: T::from_f64(0.012),
            bank_lgd_b: T::from_f64(0.60),
            bank_funding_shortfall_fraction_gamma_f: T::from_f64(0.65) + dx3,
            ois_discount_rate_r: T::from_f64(0.038),
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let cd_spark = ql_commodities::evaluate_carmona_durrleman_spark_spread_lower_bound(
        &ql_commodities::CarmonaDurrlemanSparkSpreadSpec {
            electricity_forward_f_e: T::from_f64(62.0) + x[0],
            natural_gas_forward_f_g: T::from_f64(7.20) + x[1] * T::from_f64(0.2),
            heat_rate_mmbtu_per_mwh_h: T::from_f64(7.50),
            variable_om_strike_k_om: T::from_f64(6.50),
            electricity_volatility_sigma_e: T::from_f64(0.48) + dx2,
            gas_volatility_sigma_g: T::from_f64(0.42),
            power_gas_correlation_rho: T::from_f64(0.65) + dx3,
            risk_free_rate_r: T::from_f64(0.04),
            maturity_years_t: T::from_f64(0.75),
        },
    );

    let fx_tarf = ql_fx::evaluate_wystup_lipton_fx_tarf_target_redemption_cap(
        &ql_fx::WystupLiptonFxTarfSpec {
            spot_fx_s0: T::from_f64(1.09) + dx0,
            tarf_strike_k: T::from_f64(1.06) + dx1,
            target_redemption_cap_t_cap: T::from_f64(0.25) + dx2,
            downside_gearing_leverage_l: T::from_f64(2.0),
            total_fixing_dates_m: T::from_f64(12.0),
            domestic_rate_rd: T::from_f64(0.045),
            foreign_rate_rf: T::from_f64(0.030),
            fx_volatility_sigma: T::from_f64(0.10) + dx3,
            maturity_years_t: T::from_f64(1.0),
        },
    );

    let bgk_lb = ql_exotics::evaluate_broadie_glasserman_kou_discrete_lookback_option(
        &ql_exotics::BroadieGlassermanKouDiscreteLookbackSpec {
            spot_price_s0: T::from_f64(100.0) + x[0],
            observed_running_minimum_m0: T::from_f64(92.0) + x[1],
            risk_free_rate_r: T::from_f64(0.05) + dx2,
            dividend_yield_q: T::from_f64(0.015),
            volatility_sigma: T::from_f64(0.25) + dx3,
            discrete_monitoring_dates_n: T::from_f64(52.0),
            maturity_years_t: T::from_f64(1.0),
        },
    );

    let nm_ff5 = ql_portfolio::evaluate_novy_marx_fama_french_five_factor_spanning_alpha(
        &ql_portfolio::NovyMarxFamaFrenchSpanningSpec {
            gross_profitability_premium_rmw: T::from_f64(0.042) + dx0,
            value_premium_hml: T::from_f64(0.038) + dx1,
            investment_premium_cma: T::from_f64(0.032) + dx2,
            hml_on_rmw_loading_phi_rmw: T::from_f64(0.22),
            hml_on_cma_loading_phi_cma: T::from_f64(0.55),
            hml_spanning_residual_vol_sigma_e: T::from_f64(0.068),
            rmw_factor_vol_sigma_rmw: T::from_f64(0.085),
            hml_factor_vol_sigma_hml: T::from_f64(0.105),
            rmw_hml_correlation_rho: T::from_f64(-0.42) + dx3,
        },
    );

    let acerbi_srm = ql_portfolio::evaluate_acerbi_tasche_exponential_spectral_risk_measure(
        &ql_portfolio::AcerbiTascheExponentialSpectralRiskSpec {
            portfolio_expected_return_mu: T::from_f64(0.08) + dx0,
            portfolio_volatility_sigma: T::from_f64(0.18) + dx1,
            return_skewness_gamma1: T::from_f64(-0.55) + dx2,
            return_excess_kurtosis_gamma2: T::from_f64(2.40),
            cara_spectral_risk_aversion_k: T::from_f64(25.0) + x[3],
            reference_es_confidence_alpha: T::from_f64(0.975),
        },
    );

    let corsi_har = ql_dml::evaluate_corsi_har_realized_volatility_multi_horizon_forecast(
        &ql_dml::CorsiHarRealizedVolatilitySpec {
            har_intercept_c: T::from_f64(0.000_012),
            daily_rv_weight_beta_d: T::from_f64(0.36) + dx0,
            weekly_rv_weight_beta_w: T::from_f64(0.34) + dx1,
            monthly_rv_weight_beta_m: T::from_f64(0.25) + dx2,
            current_daily_rv: T::from_f64(0.000_42),
            current_weekly_rv: T::from_f64(0.000_31),
            current_monthly_rv: T::from_f64(0.000_26),
            realized_quarticity_rq: T::from_f64(0.000_000_45) + dx3 * T::from_f64(0.000_005),
            forecast_horizon_days_h: T::from_f64(22.0),
        },
    );

    let bll_nn = ql_models::evaluate_blanchard_lhuillier_lorenzoni_news_noise_kalman_filter(
        &ql_models::BlanchardLhuillierLorenzoniNewsNoiseSpec {
            fundamental_productivity_vol_sigma_a: T::from_f64(0.015) + dx0 * T::from_f64(0.1),
            exogenous_news_noise_vol_sigma_e: T::from_f64(0.020) + dx1 * T::from_f64(0.1),
            shannon_channel_capacity_bits_kappa: T::from_f64(1.50) + dx2 * T::from_f64(5.0),
            observed_macro_news_signal_s: T::from_f64(0.025) + dx3 * T::from_f64(0.2),
            consumption_demand_elasticity_gamma_c: T::from_f64(0.85),
            phillips_curve_slope_kappa_pc: T::from_f64(0.18),
        },
    );

    [
        kw_shadow.survey_anchored_forward_term_premium * T::from_f64(100.0)
            + kw_shadow.zlb_call_option_wedge_bps,
        bs_cb.game_convertible_fair_value,
        ds_rmv.rfv_risky_coupon_bond_price
            + ds_rmv.mod_r_restructuring_cds_basis_bps * T::from_f64(0.01),
        fn_gamma.gamma_swap_mark_to_market_npv + fn_gamma.neuberger_model_free_skewness_swap_rate,
        bk_xva.semi_replication_total_xva_charge,
        cd_spark.carmona_durrleman_spark_call_value,
        fx_tarf.client_tarf_net_present_value,
        bgk_lb.bgk_discrete_lookback_call_value,
        nm_ff5.hmlo_information_ratio + nm_ff5.combined_value_profitability_sharpe,
        acerbi_srm.exponential_spectral_risk_measure,
        corsi_har.cumulative_average_h_day_rv * T::from_f64(1000.0)
            + corsi_har.bns_asymptotic_rv_standard_error * T::from_f64(1000.0),
        bll_nn.phillips_curve_inflation_impulse * T::from_f64(100.0),
    ]
}

def_dual4_benchmark! { [12] benchmark_kim_wright_shadow_rate_brennan_schwartz_cb_duffie_singleton_rmv_fukasawa_gamma_swap_burgard_kjaer_fva_carmona_durrleman_spark_wystup_fx_tarf_bgk_discrete_lookback_novy_marx_ff5_acerbi_spectral_es_corsi_har_rv_bll_news_noise => "61_kim_wright_shadow_rate_brennan_schwartz_cb_duffie_singleton_rmv_fukasawa_gamma_swap_burgard_kjaer_fva_carmona_durrleman_spark_wystup_fx_tarf_bgk_discrete_lookback_novy_marx_ff5_acerbi_spectral_es_corsi_har_rv_bll_news_noise", "Kim-Wright-Shadow / Brennan-Schwartz-CB / Duffie-Singleton-RMV / Fukasawa-Gamma-Swap / Burgard-Kjaer-FVA / Carmona-Durrleman-Spark / Wystup-FX-TARF / BGK-Discrete-Lookback / Novy-Marx-FF5 / Acerbi-Spectral-ES / Corsi-HAR-RV / BLL-News-Noise AD", 1e-3, kim_wright_shadow_rate_brennan_schwartz_cb_duffie_singleton_rmv_fukasawa_gamma_swap_burgard_kjaer_fva_carmona_durrleman_spark_wystup_fx_tarf_bgk_discrete_lookback_novy_marx_ff5_acerbi_spectral_es_corsi_har_rv_bll_news_noise_workloads }

pub fn jps_unspanned_macro_kalotay_refunding_hull_white_ntd_derman_sticky_regimes_hull_white_wwr_cva_gibson_schwartz_samuelson_reiner_quanto_fx_turnbull_wakeman_asian_amp_value_momentum_garleanu_pedersen_aim_bai_ng_icp2_bgg_accelerator_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let dx0 = x[0] * T::from_f64(0.01);
    let dx1 = x[1] * T::from_f64(0.01);
    let dx2 = x[2] * T::from_f64(0.01);
    let dx3 = x[3] * T::from_f64(0.01);

    let jps_macro = ql_curves::evaluate_joslin_priebsch_singleton_unspanned_macro_term_structure(
        &ql_curves::JoslinPriebschSingletonUnspannedMacroSpec {
            yield_curve_level_l: T::from_f64(0.042) + dx0,
            yield_curve_slope_s: T::from_f64(-0.014) + dx1,
            yield_curve_curvature_c: T::from_f64(0.008),
            real_output_growth_g: T::from_f64(0.024) + dx2,
            core_inflation_gap_pi: T::from_f64(0.015) + dx3,
            macro_on_yields_projection_beta: T::from_f64(0.25),
            spanned_slope_risk_price_lambda_p: T::from_f64(0.18),
            unspanned_macro_risk_price_lambda_m: T::from_f64(-0.22),
            q_measure_decay_kappa_q: T::from_f64(0.45),
            bond_maturity_years_n: T::from_f64(10.0),
        },
    );

    let kf_ref = ql_fixed_income::evaluate_kalotay_fabozzi_callable_bond_refunding_efficiency(
        &ql_fixed_income::KalotayFabozziRefundingEfficiencySpec {
            notional_par_n: T::from_f64(100.0),
            existing_coupon_rate_c_old: T::from_f64(0.055) + dx0,
            refunding_market_yield_y_ref: T::from_f64(0.038) + dx1,
            call_strike_price_k_call: T::from_f64(101.0) + x[2],
            refunding_issuance_cost_c_iss: T::from_f64(0.65),
            yield_volatility_sigma_y: T::from_f64(0.22) + dx3,
            deferral_option_horizon_t_c: T::from_f64(1.50),
            remaining_maturity_years_t: T::from_f64(10.0),
        },
    );

    let hw_ntd = ql_credit::evaluate_hull_white_nth_to_default_basket_cds_spread(
        &ql_credit::HullWhiteNthToDefaultBasketSpec {
            basket_size_m: T::from_f64(5.0) + x[0] * T::from_f64(0.2),
            individual_hazard_rate_lambda: T::from_f64(0.02) + dx1,
            recovery_rate_rec: T::from_f64(0.40) + dx2,
            gaussian_copula_correlation_rho: T::from_f64(0.30) + dx3,
            risk_free_rate_r: T::from_f64(0.04),
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let derman_reg = ql_vol::evaluate_derman_sticky_smile_regime_delta_adjustment(
        &ql_vol::DermanStickySmileRegimeSpec {
            forward_price_f: T::from_f64(100.0) + x[0],
            strike_price_k: T::from_f64(95.0) + x[1],
            atm_volatility_sigma0: T::from_f64(0.20) + dx2,
            log_moneyness_skew_slope_b1: T::from_f64(-0.15) + dx3,
            log_moneyness_curvature_b2: T::from_f64(0.20),
            risk_free_rate_r: T::from_f64(0.04),
            maturity_years_t: T::from_f64(0.50),
        },
    );

    let hw_wwr = ql_xva::evaluate_hull_white_exponential_hazard_wrong_way_risk_cva(
        &ql_xva::HullWhiteExponentialWwrCvaSpec {
            portfolio_expected_mtm_mu_v: T::from_f64(8.0) + x[0],
            portfolio_exposure_vol_sigma_v: T::from_f64(12.0) + x[1],
            baseline_cds_hazard_rate_lambda0: T::from_f64(0.025) + dx2,
            wwr_exponential_sensitivity_b: T::from_f64(0.035) + dx3,
            counterparty_lgd: T::from_f64(0.60),
            ois_discount_rate_r: T::from_f64(0.038),
            maturity_years_t: T::from_f64(4.0),
        },
    );

    let gs_sam = ql_commodities::evaluate_gibson_schwartz_two_factor_futures_samuelson_vol(
        &ql_commodities::GibsonSchwartzSamuelsonFuturesSpec {
            spot_price_s0: T::from_f64(78.0) + x[0],
            initial_convenience_yield_delta0: T::from_f64(0.14) + dx1,
            convenience_yield_mean_reversion_kappa: T::from_f64(1.35),
            risk_neutral_long_run_convenience_alpha: T::from_f64(0.08),
            spot_volatility_sigma_s: T::from_f64(0.36) + dx2,
            convenience_yield_volatility_sigma_d: T::from_f64(0.28),
            spot_convenience_correlation_rho: T::from_f64(0.80) + dx3,
            risk_free_rate_r: T::from_f64(0.04),
            maturity_years_tau: T::from_f64(1.50),
        },
    );

    let quanto_fx = ql_fx::evaluate_reiner_wystup_quanto_fx_correlation_convexity(
        &ql_fx::ReinerWystupQuantoFxSpec {
            foreign_asset_spot_s0: T::from_f64(100.0) + x[0],
            strike_price_k: T::from_f64(102.0) + x[1],
            fixed_quanto_exchange_rate_q_fx: T::from_f64(1.0),
            domestic_rate_rd: T::from_f64(0.045),
            foreign_rate_rf: T::from_f64(0.025),
            foreign_dividend_yield_q: T::from_f64(0.015),
            asset_volatility_sigma_s: T::from_f64(0.22) + dx2,
            fx_volatility_sigma_x: T::from_f64(0.11),
            asset_fx_correlation_rho_sx: T::from_f64(0.45) + dx3,
            maturity_years_t: T::from_f64(1.0),
        },
    );

    let tw_asian = ql_exotics::evaluate_turnbull_wakeman_edgeworth_arithmetic_asian_option(
        &ql_exotics::TurnbullWakemanArithmeticAsianSpec {
            spot_price_s0: T::from_f64(100.0) + x[0],
            strike_price_k: T::from_f64(100.0) + x[1],
            risk_free_rate_r: T::from_f64(0.05) + dx2,
            dividend_yield_q: T::from_f64(0.015),
            volatility_sigma: T::from_f64(0.25) + dx3,
            maturity_years_t: T::from_f64(1.0),
        },
    );

    let amp_vme = ql_portfolio::evaluate_asness_moskowitz_pedersen_value_momentum_everywhere(
        &ql_portfolio::AsnessMoskowitzPedersenVmeSpec {
            value_expected_excess_return_mu_v: T::from_f64(0.045) + dx0,
            momentum_expected_excess_return_mu_m: T::from_f64(0.062) + dx1,
            value_volatility_sigma_v: T::from_f64(0.10) + dx2,
            momentum_volatility_sigma_m: T::from_f64(0.12),
            value_momentum_correlation_rho_vm: T::from_f64(-0.52) + dx3,
            tsmom_lookback_autocovariance_gamma: T::from_f64(0.18),
        },
    );

    let gp_aim = ql_portfolio::evaluate_garleanu_pedersen_dynamic_aim_portfolio_execution(
        &ql_portfolio::GarleanuPedersenAimPortfolioSpec {
            current_position_x_prev: T::from_f64(0.40) + dx0,
            expected_alpha_return_f: T::from_f64(0.035) + dx1,
            alpha_mean_reversion_speed_phi: T::from_f64(0.25) + dx2,
            return_variance_sigma2: T::from_f64(0.04),
            risk_aversion_gamma: T::from_f64(2.0),
            proportional_tcost_lambda: T::from_f64(1.50) + x[3] * T::from_f64(0.1),
            discount_rate_rho_d: T::from_f64(0.04),
        },
    );

    let bn_icp2 = ql_dml::evaluate_bai_ng_approximate_factor_icp2_diffusion_index(
        &ql_dml::BaiNgApproximateFactorIcp2Spec {
            cross_section_dimension_n: T::from_f64(120.0) + x[0],
            time_series_dimension_t: T::from_f64(240.0),
            candidate_factor_count_k: T::from_f64(4.0) + x[1] * T::from_f64(0.2),
            total_panel_variance_sigma_x2: T::from_f64(1.0),
            explained_variance_fraction_r2_k: T::from_f64(0.58) + dx2,
            diffusion_forecast_beta_f: T::from_f64(0.35),
            factor_shock_signal_s_f: T::from_f64(1.40) + dx3,
        },
    );

    let bgg_acc = ql_models::evaluate_bernanke_gertler_gilchrist_financial_accelerator(
        &ql_models::BernankeGertlerGilchristAcceleratorSpec {
            capital_asset_value_qk: T::from_f64(200.0) + x[0],
            entrepreneur_net_worth_n: T::from_f64(80.0) + x[1],
            csv_auditing_cost_fraction_mu: T::from_f64(0.12) + dx2,
            efp_leverage_elasticity_nu: T::from_f64(0.08),
            risk_free_real_rate_r: T::from_f64(0.02),
            unexpected_asset_price_shock_dq: T::from_f64(0.03) + dx3,
        },
    );

    [
        jps_macro.spanned_model_zero_yield + jps_macro.total_expected_bond_excess_return,
        kf_ref.kalotay_refunding_efficiency_ratio
            + kf_ref.total_embedded_refunding_call_value * T::from_f64(0.1),
        hw_ntd.first_to_default_fair_spread_bps * T::from_f64(0.01),
        derman_reg.sticky_moneyness_delta + derman_reg.sticky_delta_minus_local_vol_wedge,
        hw_wwr.wrong_way_risk_adjusted_cva,
        gs_sam.gibson_schwartz_futures_price,
        quanto_fx.quanto_call_domestic_value,
        tw_asian.turnbull_wakeman_arithmetic_call_value,
        amp_vme.combined_vme_sharpe_ratio,
        gp_aim.optimal_next_period_holding_x,
        bn_icp2.bai_ng_ic_p2_criterion + bn_icp2.attenuated_diffusion_index_forecast,
        bgg_acc.required_expected_return_on_capital * T::from_f64(10.0)
            + bgg_acc.amplified_investment_impulse * T::from_f64(10.0),
    ]
}

def_dual4_benchmark! { [12] benchmark_jps_unspanned_macro_kalotay_refunding_hull_white_ntd_derman_sticky_regimes_hull_white_wwr_cva_gibson_schwartz_samuelson_reiner_quanto_fx_turnbull_wakeman_asian_amp_value_momentum_garleanu_pedersen_aim_bai_ng_icp2_bgg_accelerator => "62_jps_unspanned_macro_kalotay_refunding_hull_white_ntd_derman_sticky_regimes_hull_white_wwr_cva_gibson_schwartz_samuelson_reiner_quanto_fx_turnbull_wakeman_asian_amp_value_momentum_garleanu_pedersen_aim_bai_ng_icp2_bgg_accelerator", "Unspanned-Macro-Return-Scenario / Refunding-Efficiency / Hull-White-NtD / Derman-Sticky-Regimes / Hull-White-WWR-CVA / Gibson-Schwartz-Samuelson / Reiner-Quanto-FX / Vecer-Continuous-Asian / AMP-Value-Momentum / Garleanu-Pedersen-Aim / Bai-Ng-ICp2 / BGG-Accelerator AD", 1e-3, jps_unspanned_macro_kalotay_refunding_hull_white_ntd_derman_sticky_regimes_hull_white_wwr_cva_gibson_schwartz_samuelson_reiner_quanto_fx_turnbull_wakeman_asian_amp_value_momentum_garleanu_pedersen_aim_bai_ng_icp2_bgg_accelerator_workloads }

pub fn lyashenko_fmm_caplet_tuckman_cpi_seasonality_brigo_alfonsi_cir_cds_fouque_multiscale_sv_gregory_bilateral_ftd_eydeland_vpp_heat_rate_wystup_fx_corridor_rubinstein_reiner_barrier_lns_gls_r2_bellini_expectile_bns_quarticity_kiyotaki_moore_cycle_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let dx0 = x[0] * T::from_f64(0.01);
    let dx1 = x[1] * T::from_f64(0.01);
    let dx2 = x[2] * T::from_f64(0.01);
    let dx3 = x[3] * T::from_f64(0.01);

    let lm_cap = ql_curves::evaluate_lyashenko_mercurio_fmm_in_arrears_caplet_convexity(
        &ql_curves::LyashenkoMercurioFmmInArrearsCapletSpec {
            notional_n: T::from_f64(1_000.0),
            forward_rfr_rate_f0: T::from_f64(0.042) + dx0,
            caplet_strike_k: T::from_f64(0.040) + dx1,
            fixing_start_years_t0: T::from_f64(0.50),
            accrual_fraction_tau: T::from_f64(0.25),
            forward_vol_sigma_f: T::from_f64(0.24) + dx2,
            ois_discount_rate_r: T::from_f64(0.040) + dx3,
        },
    );

    let cpi_seas = ql_fixed_income::evaluate_tuckman_cpi_inflation_swap_seasonality_carry(
        &ql_fixed_income::TuckmanCpiInflationSwapSeasonalitySpec {
            notional_n: T::from_f64(100.0),
            nominal_treasury_yield_y_nom: T::from_f64(0.043) + dx0,
            tips_real_yield_r_real: T::from_f64(0.019) + dx1,
            inflation_risk_premium_irp: T::from_f64(0.0025) + dx2,
            tips_liquidity_discount_liq: T::from_f64(0.0015),
            monthly_seasonal_cpi_factor_s_m: T::from_f64(0.0020) + dx3,
            swap_maturity_years_t: T::from_f64(5.0),
        },
    );

    let ba_cir = ql_credit::evaluate_brigo_alfonsi_shifted_cir_stochastic_intensity_cds(
        &ql_credit::BrigoAlfonsiShiftedCirStochasticIntensitySpec {
            initial_intensity_y0: T::from_f64(0.022) + dx0,
            mean_reversion_speed_kappa: T::from_f64(0.45),
            long_run_intensity_theta: T::from_f64(0.028) + dx1,
            intensity_volatility_sigma: T::from_f64(0.14) + dx2,
            deterministic_shift_psi: T::from_f64(0.004),
            rates_credit_correlation_rho: T::from_f64(-0.35) + dx3,
            short_rate_volatility_sigma_r: T::from_f64(0.012),
            risk_free_rate_r: T::from_f64(0.04),
            recovery_rate_rec: T::from_f64(0.40),
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let fpss_sv = ql_vol::evaluate_fouque_papanicolaou_sircar_multiscale_sv_smile(
        &ql_vol::FouquePapanicolaouSircarMultiscaleSvSpec {
            spot_price_s0: T::from_f64(100.0) + x[0],
            strike_price_k: T::from_f64(95.0) + x[1],
            risk_free_rate_r: T::from_f64(0.04),
            effective_volatility_sigma_bar: T::from_f64(0.20) + dx2,
            fast_skew_parameter_v3_eps: T::from_f64(-0.0012) + dx3 * T::from_f64(0.1),
            fast_convexity_parameter_v2_eps: T::from_f64(0.0018),
            slow_skew_parameter_v1_delta: T::from_f64(-0.0015),
            slow_level_parameter_v0_delta: T::from_f64(0.0010),
            maturity_years_t: T::from_f64(0.75),
        },
    );

    let ga_ftd = ql_xva::evaluate_gregory_albanese_bilateral_cva_dva_first_to_default_survival(
        &ql_xva::GregoryAlbaneseBilateralFtdCvaDvaSpec {
            expected_positive_exposure_epe: T::from_f64(15.0) + x[0],
            expected_negative_exposure_ene: T::from_f64(10.0) + x[1],
            counterparty_hazard_rate_lambda_c: T::from_f64(0.030) + dx2,
            own_bank_hazard_rate_lambda_b: T::from_f64(0.018) + dx3,
            counterparty_lgd_c: T::from_f64(0.60),
            own_bank_lgd_b: T::from_f64(0.60),
            ois_discount_rate_r: T::from_f64(0.038),
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let ew_vpp = ql_commodities::evaluate_eydeland_wolyniec_virtual_power_plant_heat_rate_strip(
        &ql_commodities::EydelandWolyniecVppHeatRateStripSpec {
            power_forward_price_f_p: T::from_f64(68.0) + x[0],
            gas_forward_price_f_g: T::from_f64(7.50) + x[1] * T::from_f64(0.1),
            plant_heat_rate_h: T::from_f64(7.80),
            variable_om_cost_v_om: T::from_f64(3.50),
            startup_cost_per_mwh_c_start: T::from_f64(2.20),
            power_volatility_sigma_p: T::from_f64(0.48) + dx2,
            gas_volatility_sigma_g: T::from_f64(0.36),
            power_gas_correlation_rho: T::from_f64(0.72) + dx3,
            risk_free_rate_r: T::from_f64(0.04),
            maturity_years_t: T::from_f64(0.75),
        },
    );

    let fx_corr = ql_fx::evaluate_wystup_fx_corridor_accrual_range_note(
        &ql_fx::WystupFxCorridorAccrualRangeNoteSpec {
            notional_coupon_max: T::from_f64(100.0),
            spot_fx_s0: T::from_f64(1.10) + dx0,
            lower_corridor_barrier_l: T::from_f64(1.04) + dx1,
            upper_corridor_barrier_u: T::from_f64(1.18),
            domestic_rate_rd: T::from_f64(0.045),
            foreign_rate_rf: T::from_f64(0.030),
            atm_volatility_sigma: T::from_f64(0.095) + dx2,
            log_moneyness_skew_slope_xi: T::from_f64(-0.12) + dx3,
            maturity_years_t: T::from_f64(1.0),
        },
    );

    let rr_do = ql_exotics::evaluate_rubinstein_reiner_down_and_out_call_with_rebate(
        &ql_exotics::RubinsteinReinerDownAndOutCallRebateSpec {
            spot_price_s0: T::from_f64(100.0) + x[0],
            strike_price_k: T::from_f64(100.0) + x[1],
            lower_barrier_h: T::from_f64(90.0) + x[2] * T::from_f64(0.5),
            cash_rebate_at_hit_r_rebate: T::from_f64(3.0),
            risk_free_rate_r: T::from_f64(0.05),
            dividend_yield_q: T::from_f64(0.02),
            volatility_sigma: T::from_f64(0.25) + dx3,
            maturity_years_t: T::from_f64(1.0),
        },
    );

    let lns_gls = ql_portfolio::evaluate_lewellen_nagel_shanken_gls_cross_sectional_r2(
        &ql_portfolio::LewellenNagelShankenGlsCrossSectionalSpec {
            factor_tangency_sharpe_sq_theta_f2: T::from_f64(0.085) + dx0,
            residual_alpha_quadratic_form_q_alpha: T::from_f64(0.140) + dx1,
            cross_sectional_ols_r2: T::from_f64(0.78) + dx2,
            factor_risk_premium_lambda: T::from_f64(0.0065) + dx3 * T::from_f64(0.1),
            factor_variance_sigma_f2: T::from_f64(0.0022),
            sample_length_t: T::from_f64(240.0),
            test_asset_count_n: T::from_f64(25.0),
            factor_count_k: T::from_f64(3.0),
        },
    );

    let bc_exp = ql_portfolio::evaluate_bellini_cont_expectile_evar_influence_sensitivity(
        &ql_portfolio::BelliniContExpectileRiskMeasureSpec {
            loss_mean_mu: T::from_f64(0.50) + dx0,
            loss_volatility_sigma: T::from_f64(2.20) + dx1,
            tail_asymmetry_tau: T::from_f64(0.975) + dx2 * T::from_f64(0.1),
            contamination_loss_shock_z: T::from_f64(8.50) + x[3] * T::from_f64(0.1),
            contamination_weight_eps: T::from_f64(0.02),
        },
    );

    let bns_rq = ql_dml::evaluate_barndorff_nielsen_shephard_realized_quarticity_iv_ci(
        &ql_dml::BarndorffNielsenShephardRealizedQuarticitySpec {
            realized_variance_rv: T::from_f64(0.032) + dx0 * T::from_f64(0.1),
            realized_quarticity_rq: T::from_f64(0.0014) + dx1 * T::from_f64(0.01),
            intraday_sampling_frequency_m: T::from_f64(78.0) + x[2],
            first_order_autocovariance_gamma1: T::from_f64(-0.0008) + dx3 * T::from_f64(0.01),
            normal_critical_z_alpha: T::from_f64(1.96),
        },
    );

    let land_held = T::from_f64(10.);
    let km_cyc = ql_models::evaluate_kiyotaki_moore_collateral_credit_cycle_multiplier(
        &ql_models::KiyotakiMooreCollateralCycleSpec {
            land_asset_price_q: T::from_f64(100.0) + x[0],
            expected_next_land_price_q_next: T::from_f64(101.0) + x[1],
            gross_interest_rate_r_gross: T::from_f64(1.05),
            farmer_productivity_a: T::from_f64(6.0) + dx2 * T::from_f64(10.0),
            existing_land_holding_k_prev: land_held,
            inherited_debt_b_prev: T::from_f64(880.0),
            intertemporal_price_elasticity_eta: T::from_f64(0.02) + dx3,
        },
    );

    [
        lm_cap.backward_looking_in_arrears_caplet_npv,
        cpi_seas.zciis_seasonal_mark_to_market_npv,
        ba_cir.correlated_ssrd_cds_fair_spread_bps * T::from_f64(0.01),
        fpss_sv.multiscale_sv_call_option_price,
        ga_ftd.net_bilateral_bcva,
        ew_vpp.vpp_startup_adjusted_tolling_value,
        fx_corr.smile_adjusted_range_note_pv * T::from_f64(0.1),
        rr_do.total_down_and_out_call_with_rebate,
        lns_gls.ols_minus_gls_r2_inflation_wedge + lns_gls.shanken_eiv_covariance_multiplier,
        bc_exp.contaminated_robust_expectile,
        bns_rq.log_transformed_iv_upper_bound + bns_rq.newey_west_microstructure_corrected_rv,
        // Combine the steady-state response with the current land demand ratio.
        km_cyc.dynamic_credit_cycle_amplification_multiplier
            + km_cyc.collateral_constrained_land_demand / land_held,
    ]
}

def_dual4_benchmark! { [12] benchmark_lyashenko_fmm_caplet_tuckman_cpi_seasonality_brigo_alfonsi_cir_cds_fouque_multiscale_sv_gregory_bilateral_ftd_eydeland_vpp_heat_rate_wystup_fx_corridor_rubinstein_reiner_barrier_lns_gls_r2_bellini_expectile_bns_quarticity_kiyotaki_moore_cycle => "63_lyashenko_fmm_caplet_tuckman_cpi_seasonality_brigo_alfonsi_cir_cds_fouque_multiscale_sv_gregory_bilateral_ftd_eydeland_vpp_heat_rate_wystup_fx_corridor_rubinstein_reiner_barrier_lns_gls_r2_bellini_expectile_bns_quarticity_kiyotaki_moore_cycle", "Lyashenko-FMM-Caplet / Tuckman-CPI-Seasonality / Shifted-CIR-CDS-Scenario / Fouque-Multiscale-SV / Gregory-Bilateral-FtD / Eydeland-VPP-Heat-Rate / Wystup-FX-Corridor / Rubinstein-Reiner-Barrier / LNS-GLS-R2 / Bellini-Expectile / BNS-Quarticity / Kiyotaki-Moore-Cycle AD", 1e-3, lyashenko_fmm_caplet_tuckman_cpi_seasonality_brigo_alfonsi_cir_cds_fouque_multiscale_sv_gregory_bilateral_ftd_eydeland_vpp_heat_rate_wystup_fx_corridor_rubinstein_reiner_barrier_lns_gls_r2_bellini_expectile_bns_quarticity_kiyotaki_moore_cycle_workloads }

pub fn jsz_canonical_gdtsm_tsiveriotis_fernandes_cb_laurent_gregory_cdo_broadie_jain_varswap_albanese_sa_ccr_kva_rss_equilibrium_storage_du_tepper_verdelhan_cip_wilmott_cliquet_bsv_parametric_portfolio_ahmadi_javid_evar_engle_kroner_bekk_gabaix_disaster_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let dx0 = x[0] * T::from_f64(0.01);
    let dx1 = x[1] * T::from_f64(0.01);
    let dx2 = x[2] * T::from_f64(0.01);
    let dx3 = x[3] * T::from_f64(0.01);

    let jsz_gdtsm = ql_curves::evaluate_joslin_singleton_zhu_canonical_gdtsm_term_premium(
        &ql_curves::JoslinSingletonZhuGdtsmSpec {
            risk_neutral_long_run_mean_r_inf_q: T::from_f64(0.045) + dx0,
            physical_long_run_mean_r_inf_p: T::from_f64(0.032) + dx1,
            risk_neutral_decay_speeds_kappa_q: [
                T::from_f64(0.06),
                T::from_f64(0.45),
                T::from_f64(1.20),
            ],
            physical_decay_speeds_kappa_p: [
                T::from_f64(0.18),
                T::from_f64(0.65),
                T::from_f64(1.45),
            ],
            canonical_factor_states_x: [
                T::from_f64(0.015) + dx2,
                T::from_f64(0.008),
                T::from_f64(0.012),
            ],
            factor_volatilities_sigma: [
                T::from_f64(0.0065) + dx3 * T::from_f64(0.1),
                T::from_f64(0.0080),
                T::from_f64(0.0095),
            ],
            bond_maturity_years_tau: T::from_f64(10.0),
        },
    );

    let tf_cb = ql_fixed_income::evaluate_tsiveriotis_fernandes_convertible_bond_credit_split(
        &ql_fixed_income::TsiveriotisFernandesConvertibleSpec {
            spot_price_s0: T::from_f64(98.0) + x[0],
            conversion_ratio_gamma: T::from_f64(1.0),
            par_value: T::from_f64(100.0),
            coupon_rate_c: T::from_f64(0.035) + dx1,
            risk_free_rate_r: T::from_f64(0.04),
            credit_spread_sc: T::from_f64(0.025) + dx2,
            dividend_yield_q: T::from_f64(0.015),
            equity_volatility_sigma: T::from_f64(0.28) + dx3,
            call_price_k: T::from_f64(112.0),
            maturity_years_t: T::from_f64(2.0),
        },
    );

    let lg_cdo = ql_credit::evaluate_laurent_gregory_fft_recursion_synthetic_cdo_tranche(
        &ql_credit::LaurentGregoryRecursiveCdoSpec {
            attachment_point_ka: T::from_f64(0.03) + dx0 * T::from_f64(0.1),
            detachment_point_kd: T::from_f64(0.07),
            recovery_rate_rec: T::from_f64(0.40) + dx1,
            tier_hazard_rates_lambda: [
                T::from_f64(0.008) + dx2 * T::from_f64(0.1),
                T::from_f64(0.020),
                T::from_f64(0.045),
            ],
            tier_factor_correlations_rho: [
                T::from_f64(0.25) + dx3,
                T::from_f64(0.35),
                T::from_f64(0.45),
            ],
            risk_free_rate_r: T::from_f64(0.04),
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let bj_vs = ql_vol::evaluate_broadie_jain_discrete_sampling_jump_variance_swap(
        &ql_vol::BroadieJainVarianceSwapSpec {
            diffusive_volatility_sigma: T::from_f64(0.18) + dx0,
            jump_intensity_lambda_j: T::from_f64(0.60) + dx1,
            mean_log_jump_mu_j: T::from_f64(-0.08) + dx2,
            std_log_jump_delta_j: T::from_f64(0.12) + dx3,
            risk_free_rate_r: T::from_f64(0.045),
            dividend_yield_q: T::from_f64(0.015),
            discrete_sampling_periods_n: T::from_f64(52.0),
            maturity_years_t: T::from_f64(1.0),
        },
    );

    let ac_kva = ql_xva::evaluate_albanese_crepey_sa_ccr_kadd_capital_xva(
        &ql_xva::AlbaneseCrepeySaCcrKvaSpec {
            trade_notional: T::from_f64(1_000.0),
            current_mtm_value_v0: T::from_f64(8.0) + x[0],
            collateral_balance_c0: T::from_f64(12.0) + x[1],
            counterparty_risk_weight_w: T::from_f64(0.50) + dx2,
            capital_hurdle_rate_h: T::from_f64(0.10) + dx3,
            ois_discount_rate_r: T::from_f64(0.038),
            joint_hazard_rate_lambda: T::from_f64(0.025),
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let rss_stor = ql_commodities::evaluate_routledge_seppi_spatt_equilibrium_storage_forward_curve(
        &ql_commodities::RoutledgeSeppiSpattStorageSpec {
            spot_price_s0: T::from_f64(78.0) + x[0],
            physical_inventory_buffer_i0: T::from_f64(0.12) + dx1,
            net_demand_shock_x0: T::from_f64(0.18) + dx2,
            demand_mean_reversion_kappa_x: T::from_f64(1.40),
            demand_shock_volatility_sigma_x: T::from_f64(0.26) + dx3,
            storage_cost_rate_cs: T::from_f64(0.035),
            risk_free_rate_r: T::from_f64(0.045),
            forward_maturity_years_tau: T::from_f64(0.75),
        },
    );

    let dtv_cip = ql_fx::evaluate_du_tepper_verdelhan_cip_treasury_basis_arb(
        &ql_fx::DuTepperVerdelhanCipBasisSpec {
            spot_fx_s0: T::from_f64(1.0800) + dx0,
            outright_forward_fx_f0: T::from_f64(1.1015) + dx1,
            domestic_usd_ois_rate_rd: T::from_f64(0.0480),
            foreign_ois_rate_rf: T::from_f64(0.0310),
            domestic_ust_yield: T::from_f64(0.0465) + dx2,
            foreign_gov_yield: T::from_f64(0.0325),
            dealer_slr_balance_sheet_cost: T::from_f64(0.0018) + dx3 * T::from_f64(0.1),
            dealer_funding_spread_delta_s: T::from_f64(0.0012),
            maturity_years_tau: T::from_f64(1.0),
        },
    );

    let wc_cliq = ql_exotics::evaluate_wilmott_carr_globally_floored_locally_capped_cliquet(
        &ql_exotics::WilmottCarrCliquetSpec {
            notional_n: T::from_f64(100.0),
            local_return_floor_f_loc: T::from_f64(0.00),
            local_return_cap_c_loc: T::from_f64(0.08) + dx0,
            global_cumulative_floor_f_glob: T::from_f64(0.10) + dx1,
            risk_free_rate_r: T::from_f64(0.04),
            dividend_yield_q: T::from_f64(0.015),
            forward_atm_volatility_sigma: T::from_f64(0.22) + dx2,
            forward_skew_slope_eta: T::from_f64(-0.25) + dx3,
            maturity_years_t: T::from_f64(2.0),
        },
    );

    let bsv_ppp = ql_portfolio::evaluate_brandt_santa_clara_valkanov_crra_characteristic_tilt(
        &ql_portfolio::BrandtSantaClaraValkanovCharacteristicTiltSpec {
            benchmark_expected_return_mu_b: T::from_f64(0.068) + dx0,
            benchmark_volatility_sigma_b: T::from_f64(0.155),
            value_characteristic_premium_mu_v: T::from_f64(0.042) + dx1,
            momentum_characteristic_premium_mu_m: T::from_f64(0.058) + dx2,
            value_characteristic_vol_sigma_v: T::from_f64(0.115),
            momentum_characteristic_vol_sigma_m: T::from_f64(0.145),
            characteristic_correlation_rho_vm: T::from_f64(-0.35),
            relative_risk_aversion_gamma: T::from_f64(5.0) + x[3],
        },
    );

    let aj_evar = ql_portfolio::evaluate_ahmadi_javid_follmer_schied_entropic_var_evar(
        &ql_portfolio::AhmadiJavidEntropicVarSpec {
            mean_diffusive_loss_mu: T::from_f64(0.25) + dx0,
            diffusive_loss_volatility_sigma: T::from_f64(1.50) + dx1,
            jump_loss_intensity_lambda: T::from_f64(0.15) + dx2,
            mean_jump_loss_mu_j: T::from_f64(2.20) + dx3,
            jump_loss_volatility_delta_j: T::from_f64(0.85),
            tail_significance_alpha: T::from_f64(0.025),
        },
    );

    let ek_bekk = ql_dml::evaluate_engle_kroner_bekk_bivariate_garch_covariance(
        &ql_dml::EngleKronerBekkGarchSpec {
            cholesky_intercept_c: [
                T::from_f64(0.04) + dx0 * T::from_f64(0.1),
                T::from_f64(0.015),
                T::from_f64(0.035),
            ],
            arch_spillover_matrix_a: [
                T::from_f64(0.28) + dx1,
                T::from_f64(0.08),
                T::from_f64(0.06),
                T::from_f64(0.25),
            ],
            garch_persistence_diag_b: [
                T::from_f64(0.92) + dx2 * T::from_f64(0.1),
                T::from_f64(0.90),
            ],
            lagged_innovations_eps: [
                T::from_f64(-0.025) + dx3 * T::from_f64(0.1),
                T::from_f64(-0.018),
            ],
            lagged_covariance_h: [T::from_f64(0.032), T::from_f64(0.018), T::from_f64(0.028)],
        },
    );

    let gab_dis = ql_models::evaluate_gabaix_variable_rare_disaster_resilience_equity_puzzle(
        &ql_models::GabaixVariableRareDisasterSpec {
            risk_aversion_gamma: T::from_f64(4.0) + dx0,
            time_preference_rho: T::from_f64(0.035),
            normal_consumption_growth_gc: T::from_f64(0.020),
            consumption_volatility_sigma_c: T::from_f64(0.018),
            current_disaster_probability_pt: T::from_f64(0.022) + dx1 * T::from_f64(0.1),
            baseline_disaster_probability_p_star: T::from_f64(0.017),
            consumption_disaster_recovery_bc: T::from_f64(0.72) + dx2,
            dividend_disaster_recovery_fd: T::from_f64(0.55),
            resilience_mean_reversion_phi_h: T::from_f64(0.18) + dx3,
        },
    );

    [
        jsz_gdtsm.canonical_yield_term_premium * T::from_f64(100.0),
        tf_cb.convertible_bond_value * T::from_f64(0.1),
        lg_cdo.fair_tranche_running_spread_bps * T::from_f64(0.01),
        bj_vs.convexity_adjusted_vol_swap_strike * T::from_f64(10.0),
        ac_kva.lifetime_sa_ccr_kva,
        rss_stor.equilibrium_forward_price * T::from_f64(0.1),
        dtv_cip.net_actionable_cip_arbitrage_alpha_bps * T::from_f64(0.1),
        wc_cliq.total_cliquet_present_value * T::from_f64(0.1),
        bsv_ppp.crra_certainty_equivalent_return * T::from_f64(100.0),
        aj_evar.jump_diffusion_entropic_var,
        ek_bekk.conditional_correlation_rho12 * T::from_f64(10.0),
        gab_dis.equilibrium_price_dividend_ratio,
    ]
}

def_dual4_benchmark! { [12] benchmark_jsz_canonical_gdtsm_tsiveriotis_fernandes_cb_laurent_gregory_cdo_broadie_jain_varswap_albanese_sa_ccr_kva_rss_equilibrium_storage_du_tepper_verdelhan_cip_wilmott_cliquet_bsv_parametric_portfolio_ahmadi_javid_evar_engle_kroner_bekk_gabaix_disaster => "64_jsz_canonical_gdtsm_tsiveriotis_fernandes_cb_laurent_gregory_cdo_broadie_jain_varswap_albanese_sa_ccr_kva_rss_equilibrium_storage_du_tepper_verdelhan_cip_wilmott_cliquet_bsv_parametric_portfolio_ahmadi_javid_evar_engle_kroner_bekk_gabaix_disaster", "Three-Factor-OU-Term-Premium / Tsiveriotis-Fernandes-CB / Laurent-Gregory-CDO / Broadie-Jain-VolSwap / Albanese-SA-CCR-KVA / OU-Terminal-Shortfall-Forward / Du-Tepper-Verdelhan-CIP / Wilmott-Cliquet / BSV-Mean-Variance-Tilt / Ahmadi-Javid-EVaR / Engle-Kroner-BEKK / Gabaix-Rare-Disaster AD", 1e-3, jsz_canonical_gdtsm_tsiveriotis_fernandes_cb_laurent_gregory_cdo_broadie_jain_varswap_albanese_sa_ccr_kva_rss_equilibrium_storage_du_tepper_verdelhan_cip_wilmott_cliquet_bsv_parametric_portfolio_ahmadi_javid_evar_engle_kroner_bekk_gabaix_disaster_workloads }

pub fn bianchetti_two_curve_quanto_bdt_callable_bond_schonbucher_cds_swaption_bates_svj_smile_brigo_pallavicini_ccp_xva_dmt_cointegrated_crack_piterbarg_prdc_tarn_bgk_discrete_barrier_connor_korajczyk_apt_afs_transient_impact_hamilton_markov_switching_bansal_yaron_lrr_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let dx0 = x[0] * T::from_f64(0.01);
    let dx1 = x[1] * T::from_f64(0.01);
    let dx2 = x[2] * T::from_f64(0.01);
    let dx3 = x[3] * T::from_f64(0.01);

    let bian_q = ql_curves::evaluate_bianchetti_two_curve_forward_measure_quanto_convexity(
        &ql_curves::BianchettiTwoCurveForwardQuantoSpec {
            notional_n: T::from_f64(1_000.0),
            projection_forward_rate_f0: T::from_f64(0.044) + dx0,
            tenor_basis_spread_s0: T::from_f64(0.0035) + dx1 * T::from_f64(0.1),
            caplet_strike_k: T::from_f64(0.042),
            fixing_expiry_years_t1: T::from_f64(2.0),
            accrual_fraction_tau: T::from_f64(0.50),
            forward_rate_vol_sigma_f: T::from_f64(0.25) + dx2,
            basis_spread_vol_sigma_s: T::from_f64(0.35),
            forward_basis_correlation_rho: T::from_f64(0.65) + dx3,
            ois_discount_rate_r: T::from_f64(0.040),
        },
    );

    let bdt_cb = ql_fixed_income::evaluate_black_derman_toy_lognormal_short_rate_callable_bond(
        &ql_fixed_income::BlackDermanToyCallableBondSpec {
            par_value: T::from_f64(100.0),
            coupon_rate_c: T::from_f64(0.055) + dx0,
            initial_short_rate_r0: T::from_f64(0.038) + dx1,
            term_slope_s: T::from_f64(0.002),
            short_rate_log_vol_sigma: T::from_f64(0.22) + dx2,
            option_adjusted_spread_oas: T::from_f64(0.006) + dx3,
            call_price_k: T::from_f64(101.0),
            maturity_years_t: T::from_f64(4.0),
        },
    );

    let sj_swp = ql_credit::evaluate_schonbucher_jamshidian_survival_measure_payer_cds_swaption(
        &ql_credit::SchonbucherJamshidianCdsSwaptionSpec {
            notional_n: T::from_f64(1_000.0),
            short_term_hazard_rate_lambda0: T::from_f64(0.018) + dx0,
            forward_hazard_rate_lambda_fwd: T::from_f64(0.022) + dx1,
            strike_spread_k: T::from_f64(0.012) + dx2 * T::from_f64(0.1),
            spread_volatility_sigma_s: T::from_f64(0.45) + dx3,
            recovery_rate_rec: T::from_f64(0.40),
            risk_free_rate_r: T::from_f64(0.04),
            option_expiry_years_ta: T::from_f64(1.0),
            cds_maturity_years_tb: T::from_f64(6.0),
        },
    );

    let bates_svj = ql_vol::evaluate_bates_svj_stochastic_vol_jump_characteristic_smile(
        &ql_vol::BatesSvjSmileSpec {
            spot_price_s0: T::from_f64(100.0) + x[0],
            strike_price_k: T::from_f64(93.0) + x[1],
            risk_free_rate_r: T::from_f64(0.04),
            initial_variance_v0: T::from_f64(0.04) + dx2 * T::from_f64(0.1),
            long_run_variance_theta: T::from_f64(0.045),
            mean_reversion_kappa: T::from_f64(1.80),
            vol_of_vol_xi: T::from_f64(0.38),
            spot_vol_correlation_rho: T::from_f64(-0.65),
            jump_intensity_lambda_j: T::from_f64(0.35) + dx3,
            mean_log_jump_mu_j: T::from_f64(-0.07),
            std_log_jump_delta_j: T::from_f64(0.11),
            maturity_years_t: T::from_f64(0.75),
        },
    );

    let bp_ccp = ql_xva::evaluate_brigo_pallavicini_ccp_default_fund_cva_mva(
        &ql_xva::BrigoPallaviciniCcpXvaSpec {
            portfolio_mtm_volatility_sigma_v: T::from_f64(45.0) + x[0],
            margin_period_of_risk_years: T::from_f64(10.0 / 252.0),
            im_confidence_alpha: T::from_f64(0.985) + dx1 * T::from_f64(0.1),
            im_funding_spread_s_im: T::from_f64(0.0085) + dx2 * T::from_f64(0.1),
            clearing_member_hazard_lambda_cm: T::from_f64(0.015) + dx3,
            default_fund_scaling_theta_df: T::from_f64(0.18),
            default_fund_mutualization_spread_s_df: T::from_f64(0.025),
            ois_discount_rate_r: T::from_f64(0.038),
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let dmt_crk = ql_commodities::evaluate_dempster_medova_tang_cointegrated_crack_spread_option(
        &ql_commodities::DempsterMedovaTangCrackSpreadSpec {
            refined_product_forward_f1: T::from_f64(96.0) + x[0],
            crude_feedstock_forward_f2: T::from_f64(78.0) + x[1],
            refining_strike_k: T::from_f64(14.0),
            product_volatility_sigma1: T::from_f64(0.34) + dx2,
            crude_volatility_sigma2: T::from_f64(0.30),
            product_crude_correlation_rho: T::from_f64(0.82),
            cointegration_reversion_speed_kappa: T::from_f64(1.50) + dx3,
            risk_free_rate_r: T::from_f64(0.04),
            maturity_years_t: T::from_f64(1.5),
        },
    );

    let pit_prdc =
        ql_fx::evaluate_piterbarg_fx_power_reverse_dual_currency_prdc_bermudan_redemption(
            &ql_fx::PiterbargPrdcBermudanSpec {
                notional_n: T::from_f64(1_000.0),
                spot_fx_s0: T::from_f64(105.0) + x[0],
                foreign_coupon_gearing_gf: T::from_f64(0.10) + dx1,
                domestic_funding_deduction_gd: T::from_f64(0.06),
                domestic_rate_rd: T::from_f64(0.015),
                foreign_rate_rf: T::from_f64(0.045),
                fx_volatility_sigma_fx: T::from_f64(0.14) + dx2,
                domestic_rate_vol_sigma_d: T::from_f64(0.012),
                domestic_fx_correlation_rho: T::from_f64(0.45),
                target_redemption_cap_c_target: T::from_f64(0.12) + dx3,
                maturity_years_t: T::from_f64(4.0),
            },
        );

    let bgk_bar =
        ql_exotics::evaluate_broadie_glasserman_kou_discrete_barrier_continuity_correction(
            &ql_exotics::BroadieGlassermanKouDiscreteBarrierSpec {
                spot_price_s0: T::from_f64(100.0) + x[0],
                strike_price_k: T::from_f64(100.0) + x[1],
                contractual_down_barrier_h: T::from_f64(91.0) + x[2] * T::from_f64(0.5),
                discrete_monitoring_dates_m: T::from_f64(52.0),
                risk_free_rate_r: T::from_f64(0.05),
                dividend_yield_q: T::from_f64(0.02),
                volatility_sigma: T::from_f64(0.25) + dx3,
                maturity_years_t: T::from_f64(1.0),
            },
        );

    let ck_apt = ql_portfolio::evaluate_connor_korajczyk_asymptotic_pca_apt_pricing_error(
        &ql_portfolio::ConnorKorajczykAptSpec {
            asset_expected_excess_return_mu: T::from_f64(0.088) + dx0,
            asset_pca_factor_betas: [T::from_f64(1.15) + dx1, T::from_f64(0.45)],
            pca_factor_risk_premia_lambda: [T::from_f64(0.055) + dx2, T::from_f64(0.032)],
            pca_factor_variances: [T::from_f64(0.025), T::from_f64(0.014)],
            idiosyncratic_residual_variance_sigma_e2: T::from_f64(0.036) + dx3 * T::from_f64(0.1),
            cross_sectional_asset_count_n: T::from_f64(250.0),
            time_series_sample_length_t: T::from_f64(180.0),
        },
    );

    let afs_exec = ql_portfolio::evaluate_alfonsi_fruth_schied_bucket_transient_impact_execution(
        &ql_portfolio::AlfonsiFruthSchiedExecutionSpec {
            parent_order_size_x0: T::from_f64(100.0) + x[0],
            discrete_intervals_n: T::from_f64(10.0),
            lob_resilience_speed_rho: T::from_f64(2.50) + dx1,
            transient_impact_coeff_eta: T::from_f64(0.04) + dx2 * T::from_f64(0.1),
            permanent_impact_coeff_gamma: T::from_f64(0.01),
            asset_volatility_sigma: T::from_f64(0.22) + dx3,
            inventory_risk_aversion_lambda: T::from_f64(0.05),
            horizon_t: T::from_f64(1.0),
        },
    );

    let ham_ms = ql_dml::evaluate_hamilton_markov_switching_regime_filter_step(
        &ql_dml::HamiltonMarkovSwitchingSpec {
            observed_realization_yt: T::from_f64(-0.018) + dx0,
            expansion_mean_mu1: T::from_f64(0.008) + dx1 * T::from_f64(0.1),
            recession_mean_mu2: T::from_f64(-0.022),
            expansion_volatility_sigma1: T::from_f64(0.012) + dx2 * T::from_f64(0.1),
            recession_volatility_sigma2: T::from_f64(0.028),
            stay_expansion_prob_p11: T::from_f64(0.95),
            stay_recession_prob_p22: T::from_f64(0.85),
            prior_expansion_prob_xi1: T::from_f64(0.80) + dx3,
        },
    );

    let by_lrr = ql_models::evaluate_bansal_yaron_long_run_risk_stochastic_vol_equity_premium(
        &ql_models::BansalYaronLongRunRiskSpec {
            risk_aversion_gamma: T::from_f64(7.5) + dx0,
            eis_psi: T::from_f64(1.5) + dx1,
            growth_persistence_rho_x: T::from_f64(0.975),
            growth_shock_scale_phi_e: T::from_f64(0.044) + dx2 * T::from_f64(0.1),
            volatility_persistence_nu: T::from_f64(0.985),
            vol_of_vol_sigma_w: T::from_f64(0.00025),
            current_consumption_vol_sigma_t: T::from_f64(0.027) + dx3 * T::from_f64(0.1),
            dividend_leverage_phi_d: T::from_f64(3.0),
            campbell_shiller_kappa1: T::from_f64(0.99),
        },
    );

    [
        bian_q.bianchetti_quanto_adjusted_caplet_pv,
        bdt_cb.bdt_callable_bond_price * T::from_f64(0.1),
        sj_swp.full_non_knockout_swaption_pv * T::from_f64(0.1),
        bates_svj.bates_svj_call_option_price,
        bp_ccp.total_ccp_clearing_xva,
        dmt_crk.cointegrated_crack_spread_option_price,
        pit_prdc.tarn_capped_prdc_present_value * T::from_f64(0.1),
        bgk_bar.bgk_discrete_down_and_out_call_price,
        ck_apt.connor_korajczyk_wald_statistic,
        afs_exec.optimal_afs_execution_cost * T::from_f64(0.1),
        ham_ms.next_step_conditional_forecast * T::from_f64(100.0),
        by_lrr.conditional_equity_risk_premium * T::from_f64(100.0),
    ]
}

def_dual4_benchmark! { [12] benchmark_bianchetti_two_curve_quanto_bdt_callable_bond_schonbucher_cds_swaption_bates_svj_smile_brigo_pallavicini_ccp_xva_dmt_cointegrated_crack_piterbarg_prdc_tarn_bgk_discrete_barrier_connor_korajczyk_apt_afs_transient_impact_hamilton_markov_switching_bansal_yaron_lrr => "65_bianchetti_two_curve_quanto_bdt_callable_bond_schonbucher_cds_swaption_bates_svj_smile_brigo_pallavicini_ccp_xva_dmt_cointegrated_crack_piterbarg_prdc_tarn_bgk_discrete_barrier_connor_korajczyk_apt_afs_transient_impact_hamilton_markov_switching_bansal_yaron_lrr", "Bianchetti-Two-Curve-Quanto / BDT-Callable-Bond / Schonbucher-CDS-Swaption / Bates-SVJ-Smile / Brigo-Pallavicini-CCP-XVA / DMT-Cointegrated-Crack / Piterbarg-PRDC-TARN / BGK-Discrete-Barrier / Connor-Korajczyk-APT / AFS-Transient-Impact / Hamilton-Markov-Switching / Bansal-Yaron-LRR AD", 1e-3, bianchetti_two_curve_quanto_bdt_callable_bond_schonbucher_cds_swaption_bates_svj_smile_brigo_pallavicini_ccp_xva_dmt_cointegrated_crack_piterbarg_prdc_tarn_bgk_discrete_barrier_connor_korajczyk_apt_afs_transient_impact_hamilton_markov_switching_bansal_yaron_lrr_workloads }

pub fn andersen_piterbarg_cms_spread_fabozzi_z_bond_cmo_duffie_garleanu_affine_cdo_carr_lee_vol_swap_green_leverage_ratio_kva_cortazar_schwartz_3f_oil_fujii_collateralized_xccs_pechtl_haug_time_switch_boudt_cornish_fisher_mvar_rockafellar_quadrangle_hasbrouck_info_share_he_krishnamurthy_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let dx0 = x[0] * T::from_f64(0.01);
    let dx1 = x[1] * T::from_f64(0.01);
    let dx2 = x[2] * T::from_f64(0.01);
    let dx3 = x[3] * T::from_f64(0.01);

    let ap_cms = ql_curves::evaluate_andersen_piterbarg_lsrm_cms_spread_option(
        &ql_curves::AndersenPiterbargCmsSpreadSpec {
            cms1_forward_swap_rate_s1: T::from_f64(0.042) + dx0,
            cms1_tenor_years_tau1: T::from_f64(10.0),
            cms1_normal_volatility_sigma1: T::from_f64(0.0085) + dx2 * T::from_f64(0.1),
            cms2_forward_swap_rate_s2: T::from_f64(0.034) + dx1,
            cms2_tenor_years_tau2: T::from_f64(2.0),
            cms2_normal_volatility_sigma2: T::from_f64(0.0095),
            swap_rate_correlation_rho12: T::from_f64(0.78),
            leg1_gearing_w1: T::one(),
            leg2_gearing_w2: T::one(),
            spread_strike_k: T::from_f64(0.005) + dx3 * T::from_f64(0.1),
            mean_reversion_kappa: T::from_f64(0.08),
            ois_discount_rate_r: T::from_f64(0.035),
            fixing_horizon_years_t0: T::from_f64(3.0),
        },
    );

    let fab_z = ql_fixed_income::evaluate_fabozzi_cmo_accrual_z_bond_sequential_lockout_tranche(
        &ql_fixed_income::FabozziCmoAccrualZBondSpec {
            senior_tranche_initial_balance_ba: T::from_f64(75.0) + x[0],
            z_bond_initial_balance_bz: T::from_f64(25.0) + x[1],
            tranche_coupon_rate_c: T::from_f64(0.055),
            conditional_prepayment_rate_cpr: T::from_f64(0.16) + dx2,
            scheduled_amortization_rate: T::from_f64(0.12),
            base_discount_yield_y: T::from_f64(0.042),
            z_bond_oas_spread: T::from_f64(0.012) + dx3,
        },
    );

    let dg_cdo = ql_credit::evaluate_duffie_garleanu_affine_jump_intensity_cdo_tranche(
        &ql_credit::DuffieGarleanuAffineJumpCdoSpec {
            initial_common_intensity_lambda_c0: T::from_f64(0.015) + dx0 * T::from_f64(0.1),
            common_reversion_speed_kappa_c: T::from_f64(0.45),
            common_long_run_theta_c: T::from_f64(0.018),
            common_feller_volatility_sigma_c: T::from_f64(0.09) + dx1,
            common_jump_arrival_rate_mu_j: T::from_f64(0.25) + dx2,
            common_mean_jump_size_eta_j: T::from_f64(0.03),
            idiosyncratic_intensity_lambda_id: T::from_f64(0.012) + dx3 * T::from_f64(0.1),
            loss_given_default_lgd: T::from_f64(0.60),
            attachment_point_ka: T::from_f64(0.03),
            detachment_point_kd: T::from_f64(0.07),
            risk_free_rate_r: T::from_f64(0.035),
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let cl_vol = ql_vol::evaluate_carr_lee_robust_volatility_swap_convexity_correction(
        &ql_vol::CarrLeeVolatilitySwapSpec {
            initial_variance_v0: T::from_f64(0.045) + dx0 * T::from_f64(0.1),
            long_run_variance_theta: T::from_f64(0.040) + dx1 * T::from_f64(0.1),
            mean_reversion_speed_kappa: T::from_f64(1.80),
            vol_of_vol_xi: T::from_f64(0.45) + dx2,
            realized_variance_skewness_gamma: T::from_f64(0.65) + dx3,
            maturity_years_t: T::one(),
        },
    );

    let gr_kva = ql_xva::evaluate_green_basel_leverage_ratio_rwa_hurdle_kva(
        &ql_xva::GreenBaselLeverageRatioKvaSpec {
            initial_sa_ccr_ead0: T::from_f64(18.0) + x[0],
            gross_trade_notional: T::from_f64(500.0) + x[1],
            sa_ccr_addon_factor_psi: T::from_f64(0.04),
            counterparty_risk_weight_w: T::from_f64(0.50),
            cet1_capital_ratio_k: T::from_f64(0.105),
            leverage_ratio_requirement_gamma: T::from_f64(0.035) + dx2 * T::from_f64(0.1),
            cva_capital_loading_beta: T::from_f64(0.08),
            capital_hurdle_rate_h: T::from_f64(0.11) + dx3,
            capital_funding_offset_phi: T::from_f64(0.35),
            counterparty_hazard_rate_lambda: T::from_f64(0.015),
            ois_discount_rate_r: T::from_f64(0.035),
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let cs_oil = ql_commodities::evaluate_cortazar_schwartz_three_factor_oil_futures_curve(
        &ql_commodities::CortazarSchwartzThreeFactorSpec {
            spot_price_s0: T::from_f64(78.0) + x[0],
            initial_convenience_yield_delta0: T::from_f64(0.08) + dx1,
            initial_long_term_drift_v0: T::from_f64(0.035) + dx2,
            risk_neutral_convenience_mean_alpha2: T::from_f64(0.05),
            risk_neutral_long_run_drift_vbar: T::from_f64(0.03),
            convenience_reversion_speed_kappa2: T::from_f64(1.40),
            drift_reversion_speed_kappa3: T::from_f64(0.35),
            spot_volatility_sigma1: T::from_f64(0.32) + dx3,
            convenience_volatility_sigma2: T::from_f64(0.24),
            drift_volatility_sigma3: T::from_f64(0.08),
            spot_convenience_correlation_rho12: T::from_f64(0.72),
            maturity_years_tau: T::from_f64(2.5),
        },
    );

    let fst_xccs = ql_fx::evaluate_fujii_shimada_takahashi_collateralized_xccs_curve_discount(
        &ql_fx::FujiiShimadaTakahashiXccsSpec {
            spot_fx_s0: T::from_f64(1.08) + dx0,
            domestic_ois_rate_rd: T::from_f64(0.045),
            foreign_ois_rate_rf: T::from_f64(0.030) + dx1,
            xccy_collateral_basis_spread_b: T::from_f64(-0.0025) + dx2 * T::from_f64(0.1),
            foreign_swap_coupon_cf: T::from_f64(0.032) + dx3,
            foreign_rate_volatility_sigma_f: T::from_f64(0.009),
            fx_volatility_sigma_fx: T::from_f64(0.11),
            foreign_fx_correlation_rho: T::from_f64(0.35),
            maturity_years_t: T::from_f64(4.0),
        },
    );

    let ph_tsw = ql_exotics::evaluate_pechtl_haug_discrete_time_switch_accumulator_option(
        &ql_exotics::PechtlHaugTimeSwitchSpec {
            spot_price_s0: T::from_f64(104.0) + x[0],
            strike_price_k: T::from_f64(100.0) + x[1],
            accrual_rate_a: T::from_f64(25.0),
            accumulated_occupation_time_t_acc: T::from_f64(0.25),
            risk_free_rate_r: T::from_f64(0.04),
            dividend_yield_q: T::from_f64(0.015),
            volatility_sigma: T::from_f64(0.22) + dx2,
            smile_skew_slope_nu: T::from_f64(-0.08) + dx3,
            maturity_years_t: T::from_f64(1.5),
        },
    );

    let bcf_mvar = ql_portfolio::evaluate_boudt_cornish_fisher_modified_var_risk_budget_allocation(
        &ql_portfolio::BoudtCornishFisherMvarSpec {
            initial_weight_w1: T::from_f64(0.60) + dx0,
            target_risk_budget_b1: T::from_f64(0.50) + dx1,
            volatility_sigma1: T::from_f64(0.22) + dx2,
            volatility_sigma2: T::from_f64(0.14),
            return_correlation_rho: T::from_f64(0.35),
            loss_skewness_loading_s1: T::from_f64(0.45) + dx3,
            loss_skewness_loading_s2: T::from_f64(0.15),
            excess_kurtosis_loading_k1: T::from_f64(1.80),
            excess_kurtosis_loading_k2: T::from_f64(0.60),
            normal_tail_quantile_z: T::from_f64(2.3263),
        },
    );

    let ru_quad = ql_portfolio::evaluate_rockafellar_uryasev_mixed_cvar_risk_quadrangle(
        &ql_portfolio::RockafellarUryasevMixedCvarSpec {
            mean_loss_mu: T::from_f64(0.012) + dx0,
            loss_volatility_sigma: T::from_f64(0.045) + dx1,
            moderate_confidence_alpha1: T::from_f64(0.95),
            extreme_confidence_alpha2: T::from_f64(0.99),
            moderate_spectral_weight_lambda1: T::from_f64(0.60) + dx2,
            tail_kurtosis_amplification_kappa: T::from_f64(1.50) + dx3,
        },
    );

    let hgg_is = ql_dml::evaluate_hasbrouck_gonzalo_granger_price_discovery_information_share(
        &ql_dml::HasbrouckGonzaloGrangerSpec {
            venue1_error_correction_speed_alpha1: T::from_f64(0.08) + dx0,
            venue2_error_correction_speed_alpha2: T::from_f64(0.24) + dx1,
            venue1_innovation_volatility_sigma1: T::from_f64(0.015) + dx2 * T::from_f64(0.1),
            venue2_innovation_volatility_sigma2: T::from_f64(0.018),
            cross_venue_innovation_correlation_rho: T::from_f64(0.55) + dx3,
        },
    );

    let hk_sdf = ql_models::evaluate_he_krishnamurthy_intermediary_capital_constraint_sdf(
        &ql_models::HeKrishnamurthyIntermediarySdfSpec {
            intermediary_wealth_share_wi: T::from_f64(0.14) + dx0,
            capital_constraint_threshold_w_star: T::from_f64(0.28) + dx1,
            equity_intermediation_pledgeability_m: T::from_f64(0.35),
            specialist_risk_aversion_gamma: T::from_f64(2.20) + dx2,
            fundamental_growth_rate_ga: T::from_f64(0.020),
            asset_return_volatility_sigma_a: T::from_f64(0.15) + dx3,
            subjective_discount_rate_rho: T::from_f64(0.025),
        },
    );

    [
        ap_cms.cms_spread_call_present_value * T::from_f64(100.0),
        // Include both the Z-bond PV and senior sequential WAL so the benchmark
        // exercises the balance/CPR and discount/OAS sensitivities of the waterfall.
        fab_z.z_bond_present_value * T::from_f64(0.1)
            + fab_z.senior_tranche_wal_years * T::from_f64(0.1),
        dg_cdo.tranche_expected_loss_pv * T::from_f64(10.0),
        cl_vol.volatility_swap_fair_strike_k_vol * T::from_f64(10.0),
        gr_kva.total_dual_constraint_kva,
        cs_oil.three_factor_futures_price * T::from_f64(0.1),
        fst_xccs.collateralized_xccs_present_value * T::from_f64(10.0),
        ph_tsw.time_switch_option_present_value,
        bcf_mvar.tail_risk_parity_weight_w1 * T::from_f64(10.0),
        ru_quad.quadrangle_mixed_cvar_risk * T::from_f64(10.0),
        hgg_is.hasbrouck_midpoint_information_share * T::from_f64(10.0),
        hk_sdf.conditional_intermediary_equity_premium * T::from_f64(100.0),
    ]
}

def_dual4_benchmark! { [12] benchmark_andersen_piterbarg_cms_spread_fabozzi_z_bond_cmo_duffie_garleanu_affine_cdo_carr_lee_vol_swap_green_leverage_ratio_kva_cortazar_schwartz_3f_oil_fujii_collateralized_xccs_pechtl_haug_time_switch_boudt_cornish_fisher_mvar_rockafellar_quadrangle_hasbrouck_info_share_he_krishnamurthy_sdf => "66_andersen_piterbarg_cms_spread_fabozzi_z_bond_cmo_duffie_garleanu_affine_cdo_carr_lee_vol_swap_green_leverage_ratio_kva_cortazar_schwartz_3f_oil_fujii_collateralized_xccs_pechtl_haug_time_switch_boudt_cornish_fisher_mvar_rockafellar_quadrangle_hasbrouck_info_share_he_krishnamurthy_sdf", "Andersen-Piterbarg-CMS-Spread / Fabozzi-Z-Bond-CMO / Duffie-Garleanu-Affine-CDO / Carr-Lee-Vol-Swap / Green-Leverage-Ratio-KVA / Cortazar-Schwartz-3F-Oil / Fujii-Collateralized-XCCS / Pechtl-Haug-Time-Switch / Boudt-Cornish-Fisher-MVaR / Rockafellar-Quadrangle / Hasbrouck-Info-Share / Intermediary-Capital-Illustration AD", 1e-3, andersen_piterbarg_cms_spread_fabozzi_z_bond_cmo_duffie_garleanu_affine_cdo_carr_lee_vol_swap_green_leverage_ratio_kva_cortazar_schwartz_3f_oil_fujii_collateralized_xccs_pechtl_haug_time_switch_boudt_cornish_fisher_mvar_rockafellar_quadrangle_hasbrouck_info_share_he_krishnamurthy_sdf_workloads }

pub fn piterbarg_ctd_collateral_tuckman_make_whole_bond_brigo_morini_cmcds_hagan_shifted_sabr_green_kenyon_tva_eydeland_interconnector_spread_wystup_clark_fx_strangle_kunitomo_ikeda_curved_barrier_clmx_variance_decomp_kyle_multi_period_lambda_hansen_lunde_overnight_rv_goldstein_pauzner_bank_run_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let dx0 = x[0] * T::from_f64(0.01);
    let dx1 = x[1] * T::from_f64(0.01);
    let dx2 = x[2] * T::from_f64(0.01);
    let dx3 = x[3] * T::from_f64(0.01);

    let pit_ctd = ql_curves::evaluate_piterbarg_multi_currency_ctd_collateral_choice_discount(
        &ql_curves::PiterbargMultiCurrencyCtdCollateralSpec {
            domestic_ois_rate_rd: T::from_f64(0.042) + dx0,
            domestic_collateral_spread_s1: T::from_f64(0.0010) + dx1 * T::from_f64(0.1),
            foreign_synthetic_collateral_spread_s2: T::from_f64(0.0025) + dx2 * T::from_f64(0.1),
            collateral_spread_diff_volatility_sigma_x: T::from_f64(0.0035) + dx3 * T::from_f64(0.1),
            spread_reversion_speed_kappa_x: T::from_f64(0.45),
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let tuck_mw = ql_fixed_income::evaluate_tuckman_corporate_make_whole_and_par_call_bond(
        &ql_fixed_income::TuckmanMakeWholeCallableBondSpec {
            par_value_f: T::from_f64(100.0),
            coupon_rate_c: T::from_f64(0.056) + dx0,
            treasury_benchmark_yield_y: T::from_f64(0.038) + dx1,
            issuer_credit_spread_s_corp: T::from_f64(0.014) + dx2 * T::from_f64(0.1),
            make_whole_treasury_spread_s_mw: T::from_f64(0.0030),
            credit_spread_volatility_sigma_s: T::from_f64(0.0065) + dx3 * T::from_f64(0.1),
            treasury_yield_volatility_sigma_y: T::from_f64(0.0085),
            make_whole_horizon_t_mw: T::from_f64(2.0),
            par_call_window_start_t_par: T::from_f64(4.5),
            maturity_years_t_mat: T::from_f64(5.0),
        },
    );

    let bm_cmcds = ql_credit::evaluate_brigo_morini_constant_maturity_cds_convexity(
        &ql_credit::BrigoMoriniCmcdsSpec {
            notional_n: T::from_f64(1_000.0),
            forward_reference_cds_spread_s0: T::from_f64(0.015) + dx0 * T::from_f64(0.1),
            reference_cds_tenor_tau_cm: T::from_f64(5.0),
            cds_spread_volatility_sigma_s: T::from_f64(0.45) + dx1,
            survival_hazard_rate_lambda: T::from_f64(0.025) + dx2 * T::from_f64(0.1),
            loss_given_default_lgd: T::from_f64(0.60),
            cmcds_cap_strike_k: T::from_f64(0.025) + dx3 * T::from_f64(0.1),
            risk_free_rate_r: T::from_f64(0.035),
            contract_maturity_years_t: T::from_f64(4.0),
        },
    );

    let hag_sabr = ql_vol::evaluate_hagan_shifted_sabr_negative_rate_implied_volatility(
        &ql_vol::HaganShiftedSabrSpec {
            forward_rate_f: T::from_f64(-0.004) + dx0 * T::from_f64(0.1),
            strike_rate_k: T::from_f64(-0.008) + dx1 * T::from_f64(0.1),
            displacement_shift_s: T::from_f64(0.030),
            sabr_alpha: T::from_f64(0.045) + dx2 * T::from_f64(0.1),
            sabr_beta: T::from_f64(0.50),
            sabr_vol_of_vol_nu: T::from_f64(0.40) + dx3,
            sabr_correlation_rho: T::from_f64(-0.35),
            discount_rate_r: T::from_f64(0.015),
            expiry_years_t: T::from_f64(2.0),
        },
    );

    let gk_tva =
        ql_xva::evaluate_green_kenyon_tax_valuation_adjustment_tva(&ql_xva::GreenKenyonTvaSpec {
            initial_epe0: T::from_f64(25.0) + x[0],
            initial_ene0: T::from_f64(14.0) + x[1],
            counterparty_hazard_rate_lambda_c: T::from_f64(0.022) + dx2 * T::from_f64(0.1),
            bank_hazard_rate_lambda_b: T::from_f64(0.012),
            loss_given_default_lgd: T::from_f64(0.60),
            unsecured_funding_spread_sf: T::from_f64(0.0095) + dx3 * T::from_f64(0.1),
            corporate_tax_rate_tau: T::from_f64(0.25),
            funding_interest_deductibility_phi: T::from_f64(0.85),
            dva_tax_realizability_psi: T::from_f64(0.40),
            ois_discount_rate_r: T::from_f64(0.035),
            maturity_years_t: T::from_f64(5.0),
        });

    let ew_inter =
        ql_commodities::evaluate_eydeland_wolyniec_interconnector_transmission_spread_option(
            &ql_commodities::EydelandWolyniecInterconnectorSpec {
                sink_pool_forward_f_sink: T::from_f64(88.0) + x[0],
                source_pool_forward_f_source: T::from_f64(68.0) + x[1],
                transmission_line_loss_fraction: T::from_f64(0.045) + dx2 * T::from_f64(0.1),
                wheeling_tariff_strike_k: T::from_f64(6.0),
                sink_volatility_sigma1: T::from_f64(0.42) + dx3,
                source_volatility_sigma2: T::from_f64(0.36),
                cross_pool_correlation_rho: T::from_f64(0.74),
                forced_outage_hazard_lambda: T::from_f64(0.80),
                repair_rate_mu: T::from_f64(8.50),
                risk_free_rate_r: T::from_f64(0.04),
                maturity_years_t: T::one(),
            },
        );

    let wc_str = ql_fx::evaluate_wystup_clark_fx_smile_strangle_market_convention(
        &ql_fx::WystupClarkFxSmileStrangleSpec {
            spot_fx_s0: T::from_f64(1.10) + dx0,
            domestic_rate_rd: T::from_f64(0.045) + dx1,
            foreign_rate_rf: T::from_f64(0.030),
            atm_volatility_sigma_atm: T::from_f64(0.095) + dx2,
            risk_reversal_25d_rr: T::from_f64(-0.015),
            butterfly_25d_bf: T::from_f64(0.0035) + dx3 * T::from_f64(0.1),
            expiry_years_t: T::one(),
        },
    );

    let ki_bar = ql_exotics::evaluate_kunitomo_ikeda_curved_exponential_barrier_option(
        &ql_exotics::KunitomoIkedaCurvedBarrierSpec {
            spot_price_s0: T::from_f64(100.0) + x[0],
            strike_price_k: T::from_f64(100.0) + x[1],
            initial_down_barrier_h0: T::from_f64(88.0) + x[2] * T::from_f64(0.5),
            barrier_curvature_rate_delta_h: T::from_f64(0.02),
            risk_free_rate_r: T::from_f64(0.05),
            dividend_yield_q: T::from_f64(0.015),
            volatility_sigma: T::from_f64(0.25) + dx3,
            maturity_years_t: T::one(),
        },
    );

    let clmx_var =
        ql_portfolio::evaluate_campbell_lettau_malkiel_xu_hierarchical_variance_decomposition(
            &ql_portfolio::CampbellLettauMalkielXuSpec {
                market_volatility_sigma_m: T::from_f64(0.16) + dx0,
                industry_residual_volatility_sigma_ind: T::from_f64(0.12) + dx1,
                firm_idiosyncratic_volatility_sigma_firm: T::from_f64(0.32) + dx2,
                industry_herfindahl_index_h_ind: T::from_f64(0.08) + dx3,
                portfolio_stock_count_n: T::from_f64(30.0),
            },
        );

    let kyle_eq = ql_portfolio::evaluate_kyle_multi_period_insider_market_depth_equilibrium(
        &ql_portfolio::KyleMultiPeriodEquilibriumSpec {
            prior_fundamental_variance_sigma0: T::from_f64(4.0) + x[0] * T::from_f64(0.1),
            noise_trader_volatility_sigma_u: T::from_f64(12.0) + x[1] * T::from_f64(0.5),
            insider_valuation_wedge_v_minus_p0: T::from_f64(2.5) + x[2] * T::from_f64(0.1),
            auction_step_dt: T::from_f64(0.5) + dx3,
        },
    );

    let hl_rv = ql_dml::evaluate_hansen_lunde_overnight_intraday_realized_variance_combination(
        &ql_dml::HansenLundeOvernightRvSpec {
            realized_overnight_sq_return_rv1: T::from_f64(0.00012) + dx0 * T::from_f64(1e-4),
            realized_intraday_variance_rv2: T::from_f64(0.00038) + dx1 * T::from_f64(1e-4),
            unconditional_overnight_mean_mu1: T::from_f64(0.00010) + dx2 * T::from_f64(1e-4),
            unconditional_intraday_mean_mu2: T::from_f64(0.00035),
            unconditional_full_day_iv_mu0: T::from_f64(0.00042) + dx3 * T::from_f64(1e-4),
            overnight_estimator_variance_eta1_sq: T::from_f64(2.5e-8),
            intraday_estimator_variance_eta2_sq: T::from_f64(1.8e-8),
            estimator_covariance_eta12: T::from_f64(0.4e-8),
        },
    );

    let dd_gp = ql_models::evaluate_diamond_dybvig_goldstein_pauzner_bank_run_global_game(
        &ql_models::DiamondDybvigGoldsteinPauznerBankRunSpec {
            short_term_deposit_payout_r1: T::from_f64(1.06) + dx0,
            long_term_asset_return_r_bar: T::from_f64(1.55) + dx1,
            liquid_reserve_ratio_l: T::from_f64(0.22) + dx2,
            fire_sale_recovery_fraction_psi: T::from_f64(0.65),
            impatient_depositor_fraction_lambda: T::from_f64(0.30),
            fundamental_prior_mean_mu_theta: T::from_f64(0.85) + dx3,
            fundamental_volatility_sigma_theta: T::from_f64(0.18),
        },
    );

    [
        pit_ctd.ctd_collateral_discount_factor * T::from_f64(10.0),
        tuck_mw.callable_corporate_bond_price * T::from_f64(0.1),
        bm_cmcds.capped_cmcds_floating_leg_pv * T::from_f64(0.1),
        hag_sabr.shifted_bachelier_call_price * T::from_f64(100.0),
        gk_tva.post_tax_net_xva_with_tva,
        ew_inter.expected_interconnector_congestion_rent_pv,
        wc_str.smile_adjusted_strangle_present_value * T::from_f64(10.0),
        ki_bar.kunitomo_ikeda_down_and_out_call_price,
        clmx_var.finite_n_portfolio_volatility * T::from_f64(10.0),
        kyle_eq.expected_insider_information_profit,
        hl_rv.hansen_lunde_combined_realized_volatility * T::from_f64(100.0),
        dd_gp.expected_depositor_welfare_value * T::from_f64(10.0),
    ]
}

def_dual4_benchmark! { [12] benchmark_piterbarg_ctd_collateral_tuckman_make_whole_bond_brigo_morini_cmcds_hagan_shifted_sabr_green_kenyon_tva_eydeland_interconnector_spread_wystup_clark_fx_strangle_kunitomo_ikeda_curved_barrier_clmx_variance_decomp_kyle_multi_period_lambda_hansen_lunde_overnight_rv_goldstein_pauzner_bank_run => "67_piterbarg_ctd_collateral_tuckman_make_whole_bond_brigo_morini_cmcds_hagan_shifted_sabr_green_kenyon_tva_eydeland_interconnector_spread_wystup_clark_fx_strangle_kunitomo_ikeda_curved_barrier_clmx_variance_decomp_kyle_multi_period_lambda_hansen_lunde_overnight_rv_goldstein_pauzner_bank_run", "Piterbarg-CTD-Collateral / Tuckman-Make-Whole-Bond / Brigo-Morini-CMCDS / Hagan-Shifted-SABR / Green-Kenyon-TVA / Eydeland-Interconnector-Spread / Wystup-Clark-FX-Strangle / Kunitomo-Ikeda-Curved-Barrier / CLMX-Variance-Decomp / Kyle-Multi-Period-Lambda / Hansen-Lunde-Overnight-RV / Linear-Bank-Run-Payout AD", 1e-3, piterbarg_ctd_collateral_tuckman_make_whole_bond_brigo_morini_cmcds_hagan_shifted_sabr_green_kenyon_tva_eydeland_interconnector_spread_wystup_clark_fx_strangle_kunitomo_ikeda_curved_barrier_clmx_variance_decomp_kyle_multi_period_lambda_hansen_lunde_overnight_rv_goldstein_pauzner_bank_run_workloads }

pub fn mercurio_fva_multi_curve_swap_ingersoll_contingent_call_cb_hull_white_implied_copula_cdo_gatheral_jacquier_svi_jw_burgard_kjaer_semi_replication_xva_benth_seasonal_hdd_cdd_swap_baba_packer_fx_swap_dollar_basis_conze_viswanathan_lookback_he_litterman_bl_posterior_ghs_importance_sampling_cvar_engle_granger_johansen_vecm_gabaix_rare_disasters_resilience_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let dx0 = x[0] * T::from_f64(0.01);
    let dx1 = x[1] * T::from_f64(0.01);
    let dx2 = x[2] * T::from_f64(0.01);
    let dx3 = x[3] * T::from_f64(0.01);

    let merc_fva = ql_curves::evaluate_mercurio_post_crisis_fva_adjusted_multi_curve_swap_rate(
        &ql_curves::MercurioFvaMultiCurveSwapSpec {
            ois_short_rate_r0: T::from_f64(0.038) + dx0,
            ois_curve_slope_theta: T::from_f64(0.004) + dx1 * T::from_f64(0.5),
            initial_multiplicative_ibor_basis_b0: T::from_f64(0.0025) + dx2 * T::from_f64(0.1),
            basis_term_decay_kappa_b: T::from_f64(0.25),
            funding_borrowing_spread_s_f: T::from_f64(0.0065) + dx3 * T::from_f64(0.1),
            swap_rate_volatility_sigma_s: T::from_f64(0.0085),
            swap_maturity_years_t: T::from_f64(4.0),
        },
    );

    let ing_cb =
        ql_fixed_income::evaluate_ingersoll_contingent_call_forced_conversion_convertible_bond(
            &ql_fixed_income::IngersollConvertibleBondSpec {
                stock_price_s0: T::from_f64(96.0) + x[0],
                conversion_ratio_cr: T::one() + dx1,
                straight_bond_coupon_c: T::from_f64(0.04),
                call_trigger_price_k_call: T::from_f64(125.0) + x[2],
                call_protection_years_t_call: T::from_f64(2.0),
                maturity_years_t: T::from_f64(5.0),
                credit_adjusted_discount_rate_r_c: T::from_f64(0.055),
                equity_volatility_sigma: T::from_f64(0.28) + dx3,
            },
        );

    let hw_cdo = ql_credit::evaluate_hull_white_implied_copula_bespoke_cdo_tranche_calibration(
        &ql_credit::HullWhiteImpliedCopulaCdoSpec {
            base_hazard_rate_lambda0: T::from_f64(0.015) + dx0 * T::from_f64(0.1),
            recession_hazard_multiplier_m_rec: T::from_f64(3.2) + x[1] * T::from_f64(0.1),
            systemic_crash_hazard_lambda_crash: T::from_f64(0.14) + dx2,
            crash_state_probability_p_crash: T::from_f64(0.06) + dx3 * T::from_f64(0.5),
            loss_given_default_lgd: T::from_f64(0.60),
            tranche_attachment_k1: T::from_f64(0.03),
            tranche_detachment_k2: T::from_f64(0.07),
            risk_free_rate_r: T::from_f64(0.035),
        },
    );

    let gj_svi = ql_vol::evaluate_gatheral_jacquier_svi_raw_to_jump_wing_reparameterization(
        &ql_vol::GatheralJacquierSviJumpWingSpec {
            raw_svi_a: T::from_f64(0.012) + dx0 * T::from_f64(0.1),
            raw_svi_b: T::from_f64(0.14) + dx1,
            raw_svi_rho: T::from_f64(-0.42) + dx2,
            raw_svi_m: T::from_f64(0.05),
            raw_svi_sigma: T::from_f64(0.18) + dx3,
            evaluation_log_moneyness_k: T::from_f64(-0.10),
            expiry_years_t: T::from_f64(0.75),
        },
    );

    let bk_xva = ql_xva::evaluate_burgard_kjaer_semi_replication_funding_strategy_xva(
        &ql_xva::BurgardKjaerSemiReplicationFundingStrategyXvaSpec {
            risk_free_derivative_value_v0: T::from_f64(100.0) + x[0],
            negative_exposure_ene0: T::from_f64(45.0) + x[1],
            counterparty_hazard_rate_lambda_c: T::from_f64(0.022) + dx2 * T::from_f64(0.1),
            bank_hazard_rate_lambda_b: T::from_f64(0.015),
            loss_given_default_lgd: T::from_f64(0.60),
            own_bond_recovery_r_b: T::from_f64(0.40),
            semi_replication_hedge_weight_alpha: T::from_f64(0.65) + dx3,
            ois_discount_rate_r: T::from_f64(0.035),
        },
    );

    let benth_hdd =
        ql_commodities::evaluate_benth_cartea_saltyte_benth_seasonal_temperature_hdd_cdd_swap(
            &ql_commodities::BenthSeasonalTemperatureHddCddSpec {
                initial_temperature_t0: T::from_f64(12.5) + x[0] * T::from_f64(0.5),
                seasonal_mean_level_a0: T::from_f64(15.0) + x[1] * T::from_f64(0.5),
                seasonal_amplitude_b1: T::from_f64(11.0),
                mean_reversion_speed_kappa: T::from_f64(6.5),
                temperature_volatility_sigma: T::from_f64(8.0) + x[2] * T::from_f64(0.5),
                degree_day_threshold_k_base: T::from_f64(18.0) + x[3] * T::from_f64(0.5),
                market_price_of_weather_risk_theta: T::from_f64(-0.18),
                discount_rate_r: T::from_f64(0.04),
            },
        );

    let bp_fx = ql_fx::evaluate_baba_packer_nagano_fx_swap_implied_dollar_funding_basis(
        &ql_fx::BabaPackerFxSwapDollarBasisSpec {
            spot_fx_s0: T::from_f64(1.085) + dx0,
            outright_forward_fx_f: T::from_f64(1.096) + dx1,
            usd_ois_rate_r_usd: T::from_f64(0.048) + dx2,
            foreign_ois_rate_r_for: T::from_f64(0.032) + dx3,
            dealer_balance_sheet_leverage_cost_lambda_bs: T::from_f64(0.0022),
            foreign_dollar_funding_demand_pressure_d_usd: T::from_f64(0.0035),
            swap_tenor_years_t: T::from_f64(0.50),
        },
    );

    let cv_lb = ql_exotics::evaluate_conze_viswanathan_floating_and_fixed_lookback_extremum_option(
        &ql_exotics::ConzeViswanathanLookbackSpec {
            spot_price_s0: T::from_f64(100.0) + x[0],
            observed_running_minimum_s_min: T::from_f64(88.0) + x[1] * T::from_f64(0.5),
            risk_free_rate_r: T::from_f64(0.05) + dx2,
            dividend_yield_q: T::from_f64(0.015) + dx3,
            volatility_sigma: T::from_f64(0.24),
            discrete_monitoring_steps_m: T::from_f64(52.0),
            maturity_years_t: T::one(),
        },
    );

    let hl_bl = ql_portfolio::evaluate_litterman_he_institutional_equilibrium_posterior_black_litterman_tilt(
        &ql_portfolio::HeLittermanBlackLittermanTiltSpec {
            risk_aversion_delta: T::from_f64(2.5) + x[0] * T::from_f64(0.1),
            market_cap_weight_asset1_w1: T::from_f64(0.60) + dx1,
            asset1_volatility_sigma1: T::from_f64(0.16) + dx2,
            asset2_volatility_sigma2: T::from_f64(0.22),
            asset_correlation_rho: T::from_f64(0.35),
            prior_uncertainty_scalar_tau: T::from_f64(0.05),
            relative_view_outperformance_q: T::from_f64(0.035) + dx3,
            view_error_volatility_sigma_omega: T::from_f64(0.04),
        },
    );

    let ghs_is =
        ql_portfolio::evaluate_glasserman_heidelberger_shahabuddin_importance_sampling_credit_var(
            &ql_portfolio::GlassermanImportanceSamplingVaRSpec {
                portfolio_linear_delta_exposure_a: T::from_f64(1.80) + dx0 * T::from_f64(5.0),
                portfolio_quadratic_gamma_exposure_b: T::from_f64(0.22) + dx1,
                idiosyncratic_noise_volatility_sigma_e: T::from_f64(0.65) + dx2 * T::from_f64(5.0),
                tail_loss_threshold_x: T::from_f64(5.20) + x[3] * T::from_f64(0.2),
                constant_loss_drift_c0: T::from_f64(0.15),
                confidence_level_alpha: T::from_f64(0.99),
                effective_sample_paths_n: T::from_f64(1000.0),
            },
        );

    let egj_vecm =
        ql_dml::evaluate_engle_granger_johansen_cointegration_error_correction_pairs_spread(
            &ql_dml::EngleGrangerJohansenCointegrationSpec {
                current_log_price_y: T::from_f64(4.65) + dx0,
                current_log_price_x: T::from_f64(4.52) + dx1,
                cointegration_hedge_ratio_beta: T::from_f64(1.04) + dx2,
                equilibrium_intercept_mu: T::from_f64(-0.08),
                error_correction_speed_alpha: T::from_f64(0.28) + dx3,
                innovation_volatility_sigma_eps: T::from_f64(0.032),
                canonical_correlation_r_sq: T::from_f64(0.24),
            },
        );

    let gab_dis = ql_models::evaluate_gabaix_rare_disasters_time_varying_resilience_equity_premium(
        &ql_models::GabaixRareDisastersResilienceSpec {
            subjective_discount_rate_rho: T::from_f64(0.032) + dx0,
            relative_risk_aversion_gamma: T::from_f64(4.0) + x[1] * T::from_f64(0.1),
            normal_consumption_growth_g_c: T::from_f64(0.020),
            normal_consumption_volatility_sigma_c: T::from_f64(0.018),
            disaster_probability_p: T::from_f64(0.017) + dx2 * T::from_f64(0.1),
            consumption_recovery_fraction_b_c: T::from_f64(0.72),
            dividend_recovery_fraction_b_d: T::from_f64(0.18) + dx3,
            resilience_mean_reversion_phi_h: T::from_f64(0.18),
        },
    );

    [
        merc_fva.fva_adjusted_uncollateralized_swap_rate * T::from_f64(100.0),
        ing_cb.convertible_bond_fair_value * T::from_f64(0.1),
        hw_cdo.bespoke_tranche_par_spread * T::from_f64(100.0),
        gj_svi.svi_implied_volatility_sigma_k * T::from_f64(10.0),
        bk_xva.total_burgard_kjaer_xva_charge,
        benth_hdd.discounted_hdd_swap_present_value * T::from_f64(0.01),
        bp_fx.balance_sheet_adjusted_dollar_funding_pv * T::from_f64(100.0),
        cv_lb.discrete_floating_lookback_call_price * T::from_f64(0.5),
        hl_bl.posterior_expected_return_asset1 * T::from_f64(100.0),
        ghs_is.saddlepoint_adjusted_quadratic_var,
        egj_vecm.cointegration_confidence_weighted_sharpe,
        gab_dis.gabaix_equilibrium_price_dividend_ratio,
    ]
}

def_dual4_benchmark! { [12] benchmark_mercurio_fva_multi_curve_swap_ingersoll_contingent_call_cb_hull_white_implied_copula_cdo_gatheral_jacquier_svi_jw_burgard_kjaer_semi_replication_xva_benth_seasonal_hdd_cdd_swap_baba_packer_fx_swap_dollar_basis_conze_viswanathan_lookback_he_litterman_bl_posterior_ghs_importance_sampling_cvar_engle_granger_johansen_vecm_gabaix_rare_disasters_resilience => "68_mercurio_fva_multi_curve_swap_ingersoll_contingent_call_cb_hull_white_implied_copula_cdo_gatheral_jacquier_svi_jw_burgard_kjaer_semi_replication_xva_benth_seasonal_hdd_cdd_swap_baba_packer_fx_swap_dollar_basis_conze_viswanathan_lookback_he_litterman_bl_posterior_ghs_importance_sampling_cvar_engle_granger_johansen_vecm_gabaix_rare_disasters_resilience", "Mercurio-FVA-Multi-Curve-Swap / Ingersoll-Contingent-Call-CB / Hull-White-Implied-Copula-CDO / Gatheral-Jacquier-SVI-JW / Burgard-Kjaer-Semi-Replication-XVA / Benth-Seasonal-HDD-CDD-Swap / Baba-Packer-FX-Swap-Dollar-Basis / Conze-Viswanathan-Lookback / He-Litterman-BL-Posterior / GHS-Importance-Sampling-CVaR / Engle-Granger-Johansen-VECM / Gabaix-Rare-Disasters-Resilience AD", 1e-3, mercurio_fva_multi_curve_swap_ingersoll_contingent_call_cb_hull_white_implied_copula_cdo_gatheral_jacquier_svi_jw_burgard_kjaer_semi_replication_xva_benth_seasonal_hdd_cdd_swap_baba_packer_fx_swap_dollar_basis_conze_viswanathan_lookback_he_litterman_bl_posterior_ghs_importance_sampling_cvar_engle_granger_johansen_vecm_gabaix_rare_disasters_resilience_workloads }

pub fn ametrano_bianchetti_tenor_basis_fabozzi_hayre_io_po_strip_hull_brigo_wwr_cds_bossens_vanna_volga_barrier_gregory_simm_mva_carmona_clean_dark_spread_reiner_haug_quanto_call_hart_ross_soft_barrier_pastor_stambaugh_alpha_shrinkage_obizhaeva_wang_impulse_lob_diebold_mariano_west_hln_piazzesi_schneider_nominal_tp_workloads<
    T: Real,
>(
    x: [T; 4],
) -> [T; 12] {
    let dx0 = x[0] * T::from_f64(0.01);
    let dx1 = x[1] * T::from_f64(0.01);
    let dx2 = x[2] * T::from_f64(0.01);
    let dx3 = x[3] * T::from_f64(0.01);

    let ab_tb = ql_curves::evaluate_ametrano_bianchetti_dual_curve_tenor_basis_swap_bootstrap(
        &ql_curves::AmetranoBianchettiTenorBasisSpec {
            ois_discount_rate_r_ois: T::from_f64(0.036) + dx0,
            ois_slope_theta_ois: T::from_f64(0.004) + dx1 * T::from_f64(0.5),
            ibor_3m_spread_over_ois_s3: T::from_f64(0.0018) + dx2 * T::from_f64(0.1),
            tenor_basis_3m_vs_6m_spread_b36: T::from_f64(0.0014) + dx3 * T::from_f64(0.1),
            tenor_basis_term_steepening_gamma: T::from_f64(0.0005),
            compounding_convexity_vol_sigma3: T::from_f64(0.0075),
            swap_maturity_years_t: T::from_f64(2.0),
        },
    );

    let fh_iopo = ql_fixed_income::evaluate_fabozzi_hayre_io_po_stripped_mbs_prepayment_convexity(
        &ql_fixed_income::FabozziHayreIoPoStripSpec {
            pool_principal_balance: T::from_f64(100.0) + x[0],
            weighted_average_coupon_wac: T::from_f64(0.065) + dx1,
            net_passthrough_coupon_c_net: T::from_f64(0.060),
            current_mortgage_market_rate_r_mkt: T::from_f64(0.052) + dx2,
            baseline_cpr_min: T::from_f64(0.06),
            peak_refi_cpr_max: T::from_f64(0.42) + dx3,
            refi_s_curve_steepness_beta: T::from_f64(35.0),
            option_adjusted_spread_oas: T::from_f64(0.008),
        },
    );

    let hb_wwr = ql_credit::evaluate_hull_white_brigo_cds_counterparty_wrong_way_spread(
        &ql_credit::HullBrigoWwrCdsSpec {
            reference_entity_hazard_lambda_ref: T::from_f64(0.024) + dx0 * T::from_f64(0.1),
            protection_seller_hazard_lambda_cp: T::from_f64(0.016) + dx1 * T::from_f64(0.1),
            default_correlation_rho_wwr: T::from_f64(0.45) + dx2,
            reference_recovery_rate_r_ref: T::from_f64(0.40),
            counterparty_recovery_rate_r_cp: T::from_f64(0.35),
            cds_spread_volatility_sigma_s: T::from_f64(0.42) + dx3,
            risk_free_rate_r: T::from_f64(0.035),
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let brs_vv = ql_vol::evaluate_bossens_rayee_skovmand_vanna_volga_barrier_survival_overhedge(
        &ql_vol::BossensVannaVolgaBarrierSpec {
            spot_fx_s0: T::from_f64(1.10) + dx0,
            strike_k: T::from_f64(1.12) + dx1,
            down_and_out_barrier_h: T::from_f64(1.02) + dx2 * T::from_f64(0.5),
            atm_volatility_sigma_atm: T::from_f64(0.10) + dx3,
            risk_reversal_25d_rr: T::from_f64(-0.018),
            butterfly_25d_bf: T::from_f64(0.0045),
            domestic_foreign_rate_diff_mu: T::from_f64(0.015),
            maturity_years_t: T::one(),
        },
    );

    let greg_mva = ql_xva::evaluate_gregory_isda_simm_dynamic_initial_margin_mva(
        &ql_xva::GregoryIsdaSimmMvaSpec {
            trade_notional_dv01_w0: T::from_f64(120.0) + x[0],
            simm_calibrated_volatility_sigma_im: T::from_f64(0.011) + dx1 * T::from_f64(0.1),
            margin_period_of_risk_days_mpor: T::from_f64(10.0),
            im_funding_spread_s_im: T::from_f64(0.0085) + dx2 * T::from_f64(0.1),
            counterparty_hazard_rate_lambda_c: T::from_f64(0.018) + dx3 * T::from_f64(0.1),
            bank_hazard_rate_lambda_b: T::from_f64(0.012),
            ois_discount_rate_r: T::from_f64(0.035),
            maturity_years_t: T::from_f64(5.0),
        },
    );

    let cd_cds = ql_commodities::evaluate_carmona_durrleman_clean_dark_spread_carbon_power_option(
        &ql_commodities::CarmonaCleanDarkSpreadSpec {
            electricity_forward_f_power: T::from_f64(95.0) + x[0],
            coal_forward_f_coal: T::from_f64(110.0) + x[1],
            carbon_allowance_forward_f_eua: T::from_f64(68.0) + x[2],
            coal_heat_rate_h_coal: T::from_f64(0.38),
            carbon_emission_intensity_e_co2: T::from_f64(0.92),
            fixed_om_strike_k: T::from_f64(4.50),
            power_volatility_sigma_p: T::from_f64(0.38) + dx3,
            fuel_carbon_basket_volatility_sigma_fc: T::from_f64(0.30),
            power_fuel_correlation_rho: T::from_f64(0.72),
        },
    );

    let rh_qto = ql_fx::evaluate_reiner_haug_foreign_equity_domestic_strike_and_quanto_call(
        &ql_fx::ReinerHaugQuantoEquityCallSpec {
            foreign_equity_spot_s0: T::from_f64(100.0) + x[0],
            fx_spot_e0: T::from_f64(1.10) + dx1,
            foreign_strike_k_for: T::from_f64(102.0) + x[2],
            domestic_rate_rd: T::from_f64(0.045),
            foreign_rate_rf: T::from_f64(0.025),
            equity_dividend_yield_q: T::from_f64(0.015),
            equity_volatility_sigma_s: T::from_f64(0.22) + dx3,
            fx_volatility_sigma_e: T::from_f64(0.12),
            equity_fx_correlation_rho: T::from_f64(-0.35),
        },
    );

    let hr_soft = ql_exotics::evaluate_hart_ross_haug_soft_proportional_band_barrier_option(
        &ql_exotics::HartRossSoftBarrierSpec {
            spot_price_s0: T::from_f64(100.0) + x[0],
            strike_price_k: T::from_f64(100.0) + x[1],
            lower_soft_barrier_l: T::from_f64(80.0) + x[2] * T::from_f64(0.5),
            upper_soft_barrier_u: T::from_f64(90.0),
            risk_free_rate_r: T::from_f64(0.05),
            dividend_yield_q: T::from_f64(0.015),
            volatility_sigma: T::from_f64(0.24) + dx3,
            maturity_years_t: T::one(),
        },
    );

    let ps_alp = ql_portfolio::evaluate_pastor_stambaugh_bayesian_mispricing_alpha_shrinkage(
        &ql_portfolio::PastorStambaughAlphaShrinkageSpec {
            ols_sample_alpha_hat: T::from_f64(0.042) + dx0,
            prior_mispricing_uncertainty_sigma_alpha: T::from_f64(0.020) + dx1 * T::from_f64(0.2),
            residual_idiosyncratic_volatility_sigma_eps: T::from_f64(0.15) + dx2,
            sample_history_years_t_obs: T::from_f64(5.0),
            benchmark_factor_sharpe_ratio_sr_f: T::from_f64(0.45),
            asset_factor_beta: T::from_f64(1.10) + dx3,
            benchmark_expected_excess_return_mu_f: T::from_f64(0.065),
        },
    );

    let ow_lob = ql_portfolio::evaluate_obizhaeva_wang_transient_resilience_impulse_block_execution(
        &ql_portfolio::ObizhaevaWangImpulseExecutionSpec {
            order_size_shares_x0: T::from_f64(100.0) + x[0],
            permanent_price_impact_lambda: T::from_f64(0.0015) + dx1 * T::from_f64(0.01),
            transient_lob_impact_kappa: T::from_f64(0.0045) + dx2 * T::from_f64(0.01),
            lob_resilience_speed_rho: T::from_f64(2.20) + dx3 * T::from_f64(10.0),
            execution_horizon_t: T::one(),
            asset_volatility_sigma: T::from_f64(0.25),
            inventory_risk_aversion_gamma: T::from_f64(0.02),
        },
    );

    let dmw_hln = ql_dml::evaluate_diebold_mariano_west_hln_forecast_comparison_test(
        &ql_dml::DieboldMarianoWestForecastSpec {
            mean_loss_differential_d_bar: T::from_f64(0.028) + dx0 * T::from_f64(0.5),
            lag0_loss_diff_variance_gamma0: T::from_f64(0.045) + dx1 * T::from_f64(0.5),
            lag1_loss_diff_autocovariance_gamma1: T::from_f64(0.014) + dx2 * T::from_f64(0.5),
            forecast_horizon_steps_h: T::from_f64(3.0),
            out_of_sample_observations_p: T::from_f64(120.0) + x[3],
            in_sample_estimation_observations_r: T::from_f64(240.0),
            parameter_estimation_variance_v_theta: T::from_f64(0.008),
        },
    );

    let ps_nom = ql_models::evaluate_piazzesi_schneider_stagflation_nominal_bond_term_premium(
        &ql_models::PiazzesiSchneiderNominalBondSpec {
            real_short_rate_r_real: T::from_f64(0.015) + dx0,
            expected_inflation_pi0: T::from_f64(0.025) + dx1,
            relative_risk_aversion_gamma: T::from_f64(8.5) + x[2] * T::from_f64(0.2),
            real_growth_persistence_phi_x: T::from_f64(0.92),
            inflation_persistence_phi_pi: T::from_f64(0.94),
            real_growth_volatility_sigma_x: T::from_f64(0.006),
            inflation_volatility_sigma_pi: T::from_f64(0.008) + dx3 * T::from_f64(0.1),
            growth_inflation_correlation_rho_x_pi: T::from_f64(-0.55),
        },
    );

    [
        ab_tb.bootstrapped_6m_ibor_par_swap_rate * T::from_f64(100.0),
        fh_iopo.io_strip_present_value,
        hb_wwr.wrong_way_adjusted_cds_par_spread * T::from_f64(100.0),
        brs_vv.vanna_volga_barrier_call_price * T::from_f64(100.0),
        greg_mva.lifetime_simm_mva_charge * T::from_f64(10.0),
        cd_cds.clean_dark_spread_call_option_value * T::from_f64(0.5),
        rh_qto.fixed_fx_quanto_call_present_value,
        hr_soft.soft_down_and_out_call_price,
        ps_alp.posterior_predictive_information_ratio * T::from_f64(10.0),
        ow_lob.risk_adjusted_total_execution_cost,
        dmw_hln.hln_adjusted_dmw_t_statistic,
        ps_nom.equilibrium_long_nominal_bond_yield * T::from_f64(100.0),
    ]
}

def_dual4_benchmark! { [12] benchmark_ametrano_bianchetti_tenor_basis_fabozzi_hayre_io_po_strip_hull_brigo_wwr_cds_bossens_vanna_volga_barrier_gregory_simm_mva_carmona_clean_dark_spread_reiner_haug_quanto_call_hart_ross_soft_barrier_pastor_stambaugh_alpha_shrinkage_obizhaeva_wang_impulse_lob_diebold_mariano_west_hln_piazzesi_schneider_nominal_tp => "69_ametrano_bianchetti_tenor_basis_fabozzi_hayre_io_po_strip_hull_brigo_wwr_cds_bossens_vanna_volga_barrier_gregory_simm_mva_carmona_clean_dark_spread_reiner_haug_quanto_call_hart_ross_soft_barrier_pastor_stambaugh_alpha_shrinkage_obizhaeva_wang_impulse_lob_diebold_mariano_west_hln_piazzesi_schneider_nominal_tp", "Ametrano-Bianchetti-Tenor-Basis / Fabozzi-Hayre-IO-PO-Strip / Hull-Brigo-WWR-CDS / Bossens-Vanna-Volga-Barrier / Gregory-SIMM-MVA / Carmona-Clean-Dark-Spread / Reiner-Haug-Quanto-Call / Hart-Ross-Soft-Barrier / Pastor-Stambaugh-Alpha-Shrinkage / Obizhaeva-Wang-Impulse-LOB / Diebold-Mariano-West-HLN / Piazzesi-Schneider-Nominal-TP AD", 1e-3, ametrano_bianchetti_tenor_basis_fabozzi_hayre_io_po_strip_hull_brigo_wwr_cds_bossens_vanna_volga_barrier_gregory_simm_mva_carmona_clean_dark_spread_reiner_haug_quanto_call_hart_ross_soft_barrier_pastor_stambaugh_alpha_shrinkage_obizhaeva_wang_impulse_lob_diebold_mariano_west_hln_piazzesi_schneider_nominal_tp_workloads }
