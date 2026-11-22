//! Stochastic/rough/local volatility, smile asymptotics, variance swaps, and exotic/hybrid option telemetry.

use super::helpers::*;
use crate::prelude::*;
use crate::{DeskWorkstation, MarketSnapshot};

impl DeskWorkstation {
    pub fn cheyette_caplet_adb_ndirs_zabr_qrh_cmcds_adi_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let r = m.ois_quotes.first().copied().unwrap_or(0.03);
        let inf = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let f = m.eq_spot.max(1.0);
        let vol = m.eq_vol.max(0.1);
        let c = ql_models::evaluate_gairat_polala_cheyette_local_vol_caplet(
            &ql_models::GairatPolalaCheyetteCapletSpec {
                forward_rate: r,
                strike_rate: r + credit_bump,
                fixing_time_t1: 1.0,
                payment_time_t2: 1.5,
                mean_reversion_kappa: 0.1,
                initial_sigma0: vol * 0.1,
                initial_skew_b: -0.2,
                target_atm_normal_vol: vol * 0.01,
                target_otm_normal_vol: vol * 0.011,
                discount_factor_t2: (-r * 1.5).exp(),
            },
        );
        let q = ql_models::evaluate_gatheral_jusselin_quadratic_rough_heston(
            &ql_models::GatheralJusselinQuadraticRoughHestonSpec {
                forward: f,
                strike: f * 1.01,
                expiry: 1.0,
                hurst_h: 0.1,
                weight_a: 0.2,
                asymmetry_center_b: 0.3,
                floor_variance_c: 0.02,
                initial_state_z0: 0.1,
                kernel_eta: 0.5,
                mean_reversion_lambda: 1.0,
            },
        );
        let z = ql_vol::evaluate_andreasen_huge_one_step_zabr_calibration(
            &ql_vol::AndreasenHugeOneStepZabrSpec {
                forward: f,
                strike: f * 1.01,
                expiry: 1.0,
                alpha: vol * 0.2,
                beta: 0.5,
                rho: -0.3,
                nu: 0.4,
                discount_factor: 1.0,
            },
        );
        let n = ql_curves::evaluate_adb_rbi_ndirs_and_asset_swap_basis(
            &ql_curves::AdbRbiNdirsAssetSwapSpec {
                payment_tenors: vec![1.0, 2.0],
                onshore_forward_rates: vec![r, r + 0.002],
                usd_ois_discount_factors: vec![1.0, 0.95],
                local_rate_vol: 0.1,
                ndf_fx_vol: vol * 0.1,
                rate_fx_corr: 0.2,
                sovereign_bond_yield: r + inf,
                usd_sofr_yield: r,
                ndf_ccs_basis_spread: 0.005,
                withholding_tax_rate: 0.1,
            },
        );
        let x = ql_xva::evaluate_turlakov_green_kenyon_wwr_and_kva(
            &ql_xva::TurlakovGreenKenyonWwrKvaSpec {
                time_grid: vec![1.0, 2.0],
                independent_epe_profile: vec![f * 0.01, f * 0.012],
                pfe_addon_profile: vec![f * 0.005, f * 0.006],
                base_cpty_hazard: 0.02 + credit_bump,
                hazard_log_vol: 0.3,
                exposure_vol: 0.2,
                wwr_correlation_rho: 0.5,
                lgd: 0.6,
                risk_free_rate: r,
                bank_hazard_rate: 0.01,
                ccr_risk_weight: 0.08,
                shareholder_cost_of_capital: 0.1,
                capital_return_offset_beta: 0.5,
            },
        );
        let e = ql_portfolio::evaluate_ahmadi_javid_entropic_var_portfolio(
            &ql_portfolio::AhmadiJavidEntropicVarPortfolioSpec {
                scenario_returns: vec![vec![0.01, -0.02], vec![-0.03, 0.01]],
                scenario_probabilities: vec![0.5, 0.5],
                initial_weights: vec![0.6, 0.4],
                tail_alpha: 0.05,
                risk_aversion_lambda: 1.0,
            },
        );
        let h = ql_portfolio::evaluate_cotton_schur_hrp_and_rmt_nco(
            &ql_portfolio::CottonSchurHrpRmtNcoSpec {
                covariance_4x4: [
                    [0.04, 0.01, 0.0, 0.0],
                    [0.01, 0.05, 0.0, 0.0],
                    [0.0, 0.0, 0.03, 0.01],
                    [0.0, 0.0, 0.01, 0.06],
                ],
                schur_gamma: 0.5,
                sample_aspect_ratio_q: 0.5,
            },
        );
        let b = ql_portfolio::evaluate_tsay_bekk_garch_volatility_spillover(
            &ql_portfolio::TsayBekkGarchSpilloverSpec {
                chol_c: [[0.1, 0.0], [0.02, 0.1]],
                arch_a: [[0.1, 0.02], [0.01, 0.1]],
                garch_b: [[0.8, 0.0], [0.0, 0.7]],
                initial_cov: [[0.04, 0.0], [0.0, 0.04]],
                return_innovations: vec![[0.01, -0.02], [0.02, 0.01]],
            },
        );
        let ql = ql_fixed_income::evaluate_mayer_brown_ssga_capped_call_overlay_and_make_whole(
            &ql_fixed_income::MayerBrownSsgaCappedCallMakeWholeSpec {
                bond_par: 100.0,
                spot_price: f,
                base_conversion_price: f * 0.9,
                cap_strike_price: f * 1.2,
                volatility: vol,
                risk_free_rate: r,
                maturity_years: 5.0,
                acquisition_offer_price: f * 1.1,
                remaining_years_at_acquisition: 2.0,
                tax_rate_section_163j: 0.21,
            },
        );
        let hhw = ql_pde::evaluate_haentjens_inthout_heston_hull_white_adi(
            &ql_pde::HaentjensInthoutHhwAdiSpec {
                spot: f,
                strike: f,
                expiry: 1.0,
                initial_var_v0: 0.04,
                mean_rev_kappa_v: 1.0,
                long_var_theta_v: 0.04,
                vol_of_vol_sigma_v: 0.3,
                initial_rate_r0: r,
                rate_mean_rev_kappa_r: 0.1,
                rate_vol_sigma_r: 0.01,
                corr_spot_vol: 0.2,
                corr_spot_rate: 0.3,
            },
        );
        let qual = ql_models::evaluate_schilit_sloan_dechow_dichev_earnings_quality(
            &ql_models::SchilitSloanDechowDichevQualitySpec {
                revenue_0: 100.0,
                revenue_1: 105.0,
                cogs_0: 60.0,
                cogs_1: 63.0,
                accounts_receivable_0: 10.0,
                accounts_receivable_1: 12.0,
                inventory_0: 8.0,
                inventory_1: 9.0,
                accounts_payable_0: 7.0,
                accounts_payable_1: 8.0,
                net_operating_assets_0: 50.0,
                net_operating_assets_1: 52.0,
                net_income_1: 8.0,
                cfo_prev: 7.0,
                cfo_curr: 7.5,
                cfo_next: 8.0,
            },
        );
        let cr = ql_credit::evaluate_brigo_morini_cmcds_and_credit_index_option(
            &ql_credit::BrigoMoriniCmcdsCreditOptionSpec {
                reset_times: vec![1.0, 2.0],
                forward_cds_spreads: vec![0.01, 0.012],
                spread_volatility: 0.3,
                annuity_convexity_gamma: 0.5,
                flat_par_cds_spread: 0.011,
                option_expiry: 1.0,
                option_strike_spread: 0.01,
                risky_pv01_annuity: 4.0,
                hazard_rate: 0.02,
                recovery_rate: 0.4,
                risk_free_rate: r,
            },
        );
        c.deterministic_auxiliary_y_bar.val()
            + q.qrh_call_price.val()
            + z.one_step_fd_call_price.val()
            + n.usd_asset_swap_pickup_bps.val() * 1e-4
            + x.total_wwr_cva_plus_kva.val()
            + e.exact_chernoff_evar.val()
            + h.schur_hrp_portfolio_variance.val()
            + b.terminal_var_asset1.val()
            + ql.capped_call_overlay_gross_cost.val() * 1e-2
            + cr.morini_brigo_payer_swaption_pv.val()
            + hhw.hhw_adi_call_price.val()
            + qual.schilit_shenanigan_composite_z.val()
    }

    pub fn cheyette_caplet_adb_ndirs_zabr_qrh_cmcds_adi_live_metric(&self) -> f64 {
        self.eval_live_metric(
            Self::cheyette_caplet_adb_ndirs_zabr_qrh_cmcds_adi_live_metric_from_market,
        )
    }

    pub fn hagan_west_tension_pac_cmo_fama_mac_beth_asvi_bgk_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
        let vol = m.eq_vol.max(0.15);

        let hwt = ql_curves::evaluate_hagan_west_tension_convex_forward_curve(
            &ql_curves::HaganWestTensionCurveSpec {
                pillar_intervals: [1.0, 1.0, 2.0, 3.0],
                discrete_forwards: [r, r + 0.006, r + 0.012, r + 0.015],
                tension_lambda: 1.5,
                eval_coord_x: 0.35,
            },
        );
        let dl = ql_credit::evaluate_duffie_lando_noisy_accounting_credit_spread(
            &ql_credit::DuffieLandoNoisyCreditSpec {
                reported_log_distance_x_hat: 0.45 - credit_bump * 5.0,
                initial_log_distance_x0: 0.55,
                asset_volatility_sigma: vol,
                risk_free_rate: r,
                payout_rate_delta: 0.015,
                report_age_t0: 0.5,
                accounting_noise_std_a: 0.18 + credit_bump * 2.0,
                recovery_rate: 0.40,
                horizon_tau: 2.0,
            },
        );
        let pac = ql_fixed_income::evaluate_fabozzi_pac_companion_cmo_waterfall(
            &ql_fixed_income::FabozziPacCompanionCmoSpec {
                initial_pool_balance: 100.0,
                wac_coupon: 0.06,
                tranche_coupon: 0.055,
                psa_lower_band: 100.0,
                psa_upper_band: 250.0,
                realized_psa_speed: 165.0 + credit_bump * 500.0,
                discount_yield: r + 0.01,
            },
        );
        let fm = ql_portfolio::evaluate_campbell_fama_macbeth_and_shanken_eiv(
            &ql_portfolio::CampbellFamaMacbethShankenSpec {
                asset_mean_excess_returns: [0.045 + r * 0.1, 0.062, 0.078, 0.095 + inflation * 0.2],
                estimated_factor_betas: [0.70, 0.95, 1.20, 1.45],
                idiosyncratic_var_sigma_eps2: 0.015 + credit_bump * 0.1,
                factor_var_sigma_f2: 0.022,
                sample_periods_t: 120.0,
            },
        );
        let svi = ql_vol::evaluate_gatheral_jacquier_arbitrage_free_svi_density(
            &ql_vol::GatheralJacquierSviDensitySpec {
                forward_price: spot,
                strike_price: spot * 1.02,
                expiry_years: 1.0,
                svi_a: 0.015 + credit_bump * 0.1,
                svi_b: 0.12,
                svi_rho: -0.35,
                svi_m: 0.02,
                svi_sigma: vol,
            },
        );
        let bgk = ql_models::evaluate_broadie_glasserman_kou_discrete_barrier_lookback(
            &ql_models::BroadieGlassermanKouDiscreteBarrierSpec {
                spot_price: spot,
                strike_price: 100.0,
                down_barrier_h: 90.0,
                risk_free_rate: r,
                dividend_yield: 0.01,
                volatility: vol,
                maturity_years: 1.0,
                monitoring_steps_m: 50.0,
            },
        );
        let ci = ql_portfolio::evaluate_bouchaud_cross_impact_eigenmode_execution(
            &ql_portfolio::BouchaudCrossImpactEigenmodeSpec {
                parent_order_q1: 50.0,
                parent_order_q2: 30.0,
                self_impact_lambda1: 0.04 + credit_bump,
                self_impact_lambda2: 0.03,
                cross_impact_lambda12: 0.015,
                resilience_decay_rho: 0.60,
                risk_aversion_gamma: 0.10,
                asset_volatility: vol,
            },
        );
        let ks = ql_portfolio::evaluate_karnosky_singer_multicurrency_attribution(
            &ql_portfolio::KarnoskySingerMultiCurrencySpec {
                port_asset_weights: [0.45, 0.35, 0.20],
                bench_asset_weights: [0.40, 0.35, 0.25],
                port_fx_weights: [0.50, 0.30, 0.20],
                bench_fx_weights: [0.40, 0.35, 0.25],
                local_port_returns: [0.065 + r * 0.1, 0.048, 0.032],
                local_bench_returns: [0.058, 0.045, 0.035],
                local_eurodeposit_rates: [r, 0.028, 0.012],
                base_cash_rate: r,
                spot_fx_returns: [0.0, 0.015 - credit_bump, -0.012],
            },
        );
        let mjd = ql_levy::evaluate_cont_tankov_merton_jump_diffusion(
            &ql_levy::ContTankovMertonJumpDiffusionSpec {
                spot_price: spot,
                strike_price: 105.0,
                risk_free_rate: r,
                dividend_yield: 0.01,
                diffusion_vol_sigma: vol,
                jump_intensity_lambda: 0.75 + credit_bump * 5.0,
                log_jump_mean_mu: -0.06,
                log_jump_std_delta: 0.14,
                maturity_years: 1.0,
            },
        );
        let cv = ql_portfolio::evaluate_campbell_viceira_intertemporal_hedging_saa(
            &ql_portfolio::CampbellViceiraIntertemporalSaaSpec {
                current_expected_excess_return_xt: 0.055 + inflation * 0.2,
                long_run_excess_return_xbar: 0.050,
                predictor_persistence_phi: 0.88,
                return_volatility_sigma_r: vol,
                predictor_volatility_sigma_x: 0.035,
                return_predictor_corr_rho: -0.68,
                relative_risk_aversion_gamma: 4.0,
                wealth_consumption_rho_w: 0.96,
            },
        );
        let ohl = ql_models::evaluate_ohlson_penman_linear_information_dynamics(
            &ql_models::OhlsonPenmanLinearInfoDynamicsSpec {
                current_book_value_bt: 100.0,
                current_earnings_xt: 14.5 + inflation * 20.0,
                current_dividends_dt: 4.5,
                other_information_shock_nu: 1.8 - credit_bump * 10.0,
                cost_of_equity_re: 0.09 + r * 0.2,
                abnormal_earnings_persistence_omega: 0.62,
                other_info_persistence_gamma: 0.45,
            },
        );
        let rev = ql_ad::evaluate_griewank_revolve_checkpointed_bsb_pde_adjoint(
            &ql_ad::GriewankRevolveBsbAdjointSpec {
                spot_price: spot,
                strike_price: 100.0,
                risk_free_rate: r,
                sigma_min: 0.15,
                sigma_max: vol + 0.05,
                bsb_switching_steepness: 2.0,
                maturity_years: 0.5,
            },
        );

        hwt.zero_coupon_bond_price
            + dl.noisy_credit_spread_bps * 0.001
            + pac.pac_tranche_pv * 0.01
            + fm.factor_risk_premium_gamma1
            + svi.breeden_litzenberger_pdf
            + bgk.discrete_bgk_down_and_out_call * 0.01
            + ci.total_cross_impact_execution_cost * 0.01
            + ks.total_active_base_return
            + mjd.merton_jump_diffusion_call * 0.01
            + cv.total_strategic_equity_allocation
            + ohl.lid_intrinsic_equity_value * 0.01
            + rev.primal_bsb_option_value * 0.01
    }

    pub fn hagan_west_tension_pac_cmo_fama_mac_beth_asvi_bgk_live_metric(&self) -> f64 {
        self.eval_live_metric(
            Self::hagan_west_tension_pac_cmo_fama_mac_beth_asvi_bgk_live_metric_from_market,
        )
    }

    pub fn darbyshire_step_ois_cb_soft_call_cdx_skew_malz_fly_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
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
        self.eval_live_metric(
            Self::darbyshire_step_ois_cb_soft_call_cdx_skew_malz_fly_live_metric_from_market,
        )
    }

    pub fn litterman_scheinkman_pca_fly_tf_split_cb_double_t_cdo_lee_wings_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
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
        self.eval_live_metric(Self::litterman_scheinkman_pca_fly_tf_split_cb_double_t_cdo_lee_wings_live_metric_from_market)
    }

    pub fn kim_wright_shadow_brennan_schwartz_cb_duffie_singleton_rmv_fukasawa_gamma_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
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
        self.eval_live_metric(Self::kim_wright_shadow_brennan_schwartz_cb_duffie_singleton_rmv_fukasawa_gamma_live_metric_from_market)
    }

    pub fn jsz_canonical_gdtsm_tsiveriotis_fernandes_cb_laurent_gregory_cdo_broadie_jain_varswap_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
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
        self.eval_live_metric(Self::jsz_canonical_gdtsm_tsiveriotis_fernandes_cb_laurent_gregory_cdo_broadie_jain_varswap_live_metric_from_market)
    }

    pub fn andersen_piterbarg_cms_spread_fabozzi_z_bond_cmo_duffie_garleanu_affine_cdo_carr_lee_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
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
        self.eval_live_metric(Self::andersen_piterbarg_cms_spread_fabozzi_z_bond_cmo_duffie_garleanu_affine_cdo_carr_lee_live_metric_from_market)
    }

    pub fn smith_wilson_ufr_kalotay_williams_fabozzi_callable_schonbucher_clayton_cdo_buehler_variance_curve_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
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
        self.eval_live_metric(Self::smith_wilson_ufr_kalotay_williams_fabozzi_callable_schonbucher_clayton_cdo_buehler_variance_curve_live_metric_from_market)
    }

    pub fn mcculloch_tax_curve_andersen_buffum_cb_okane_recovery_lock_cds_derman_kani_implied_tree_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
        let vol = m.eq_vol.max(0.15);

        let mc_tax = ql_curves::evaluate_mcculloch_litzenberger_tax_clientele_discount_curve(
            &ql_curves::McCullochTaxClienteleCurveSpec {
                low_coupon_rate_c_low: 0.025,
                high_coupon_rate_c_high: 0.060,
                low_coupon_bond_price_p_low: 0.985,
                high_coupon_bond_price_p_high: 1.010,
                marginal_income_tax_rate_tau_inc: 0.28 + inflation * 0.2,
                capital_gains_tax_rate_tau_cg: 0.15,
                municipal_credit_liquidity_spread: 0.0035 + credit_bump,
            },
        );
        let ab_cb = ql_fixed_income::evaluate_andersen_buffum_equity_linked_hazard_convertible_bond(
            &ql_fixed_income::AndersenBuffumConvertibleBondSpec {
                spot_price_s0: spot,
                conversion_ratio: 1.05,
                baseline_hazard_lambda0: 0.028 + credit_bump,
                hazard_power_elasticity_p: 1.25,
                bond_recovery_rate_r: 0.40,
                coupon_rate_c: 0.045,
                risk_free_rate_r: r,
                stock_volatility_sigma: vol,
            },
        );
        let ok_rl = ql_credit::evaluate_okane_brigo_recovery_lock_and_digital_default_swap(
            &ql_credit::OkaneBrigoRecoveryLockCdsSpec {
                market_cds_spread_s_mkt: 0.0180 + credit_bump,
                conventional_quoting_recovery_r_conv: 0.40,
                expected_physical_recovery_r_bar: 0.34,
                recovery_lock_strike_r_lock: 0.38,
                hazard_recovery_correlation_rho: -0.45,
                recovery_volatility_sigma_r: 0.18,
                risk_free_rate_r: r,
                maturity_years_t: 5.0,
            },
        );
        let dk_tree = ql_vol::evaluate_derman_kani_implied_tree_arrow_debreu_local_volatility(
            &ql_vol::DermanKaniImpliedTreeSpec {
                central_node_spot_si: spot,
                arrow_debreu_state_price_lambda: 0.96,
                atm_implied_volatility_sigma: vol,
                smile_skew_slope_beta: -0.15 - credit_bump,
                risk_free_rate_r: r,
                dividend_yield_q: 0.015,
                step_years_dt: 0.25,
            },
        );
        let kg_lva = ql_xva::evaluate_kenyon_green_asymmetric_csa_collateral_liquidity_lva(
            &ql_xva::KenyonGreenCsaLvaSpec {
                expected_portfolio_mtm_mu: 6.0,
                portfolio_mtm_volatility_sigma: 24.0 + credit_bump * 50.0,
                csa_receive_threshold_h_rec: 5.0,
                csa_post_threshold_h_post: 2.0,
                posted_collateral_liquidity_spread: 0.0045 + credit_bump,
                received_collateral_remuneration_drag: 0.0020,
                ois_discount_rate_r: r,
                maturity_years_t: 5.0,
            },
        );
        let bdj_gas = ql_commodities::evaluate_boogert_de_jong_gas_storage_ratchet_injection_withdrawal_spread(
            &ql_commodities::BoogertDeJongGasRatchetSpec {
                summer_injection_forward_f_sum: 2.85,
                winter_withdrawal_forward_f_win: 4.10 + inflation * 5.0,
                working_gas_fill_fraction: 0.45,
                ratchet_pressure_attenuation_alpha: 0.35,
                variable_injection_withdrawal_cost: 0.12,
                calendar_spread_normal_volatility_sigma: 0.85 + credit_bump * 2.0,
                risk_free_rate_r: r,
            },
        );
        let gk_baw = ql_fx::evaluate_garman_kohlhagen_biger_hull_fx_early_exercise_premium(
            &ql_fx::GarmanKohlhagenBawFxSpec {
                spot_fx_s0: 1.10,
                strike_k: 1.08,
                domestic_rate_rd: r,
                foreign_rate_rf: 0.055 + credit_bump,
                fx_volatility_sigma: 0.12,
                maturity_years_t: 1.0,
            },
        );
        let hh_bin = ql_exotics::evaluate_hui_haug_one_touch_and_no_touch_binary_barrier(
            &ql_exotics::HuiHaugBinaryBarrierSpec {
                spot_price_s0: spot,
                down_barrier_h: spot * 0.88,
                cash_rebate_k: 10.0,
                risk_free_rate_r: r,
                dividend_yield_q: 0.015,
                volatility_sigma: vol,
                maturity_years_t: 1.0,
            },
        );
        let kr_hj = ql_portfolio::evaluate_kan_robotti_misspecification_robust_hj_factor_distance(
            &ql_portfolio::KanRobottiHjDistanceSpec {
                traded_factor_mean_mu1: 0.068,
                nontraded_factor_price_lambda2: 0.045,
                test_asset_1_pricing_error_alpha1: 0.018 + credit_bump,
                test_asset_2_pricing_error_alpha2: -0.014,
                test_asset_1_variance_v1: 0.036,
                test_asset_2_variance_v2: 0.044,
                test_asset_correlation_rho12: 0.30,
                sample_observations_t_obs: 180.0,
            },
        );
        let cj_of = ql_portfolio::evaluate_cartea_jaimungal_order_flow_alpha_optimal_liquidation(
            &ql_portfolio::CarteaJaimungalOrderFlowLiquidationSpec {
                initial_inventory_q0: 100.0,
                order_flow_signal_mu0: 0.35 - credit_bump * 2.0,
                signal_mean_reversion_kappa: 2.50,
                temporary_impact_k: 0.0040,
                running_inventory_penalty_phi: 0.012,
                terminal_liquidation_penalty_a: 0.080,
                horizon_t: 1.0,
            },
        );
        let asj_jmp = ql_dml::evaluate_ait_sahalia_jacod_power_variation_jump_activity_test(
            &ql_dml::AitSahaliaJacodJumpTestSpec {
                fine_grid_power_variation_b_fine: 0.0085 + credit_bump * 0.02,
                coarse_grid_power_variation_b_coarse: 0.0092,
                power_exponent_p: 4.0,
                subsampling_multiplier_k: 2.0,
                multipower_quarticity_scale_a2p: 0.00018,
                high_frequency_sample_size_n: 390.0,
            },
        );
        let wac_dis = ql_models::evaluate_wachter_time_varying_disaster_intensity_equity_volatility(
            &ql_models::WachterDisasterVolatilitySpec {
                current_disaster_intensity_lambda: 0.0355 + credit_bump,
                long_run_disaster_intensity_lambda_bar: 0.0355,
                intensity_mean_reversion_kappa: 0.080,
                intensity_volatility_sigma_lambda: 0.067,
                diffusive_consumption_volatility_sigma_c: 0.020,
                relative_risk_aversion_gamma: 3.0,
                disaster_contraction_fraction_b: 0.22,
                dividend_leverage_phi: 2.6,
            },
        );

        mc_tax.municipal_to_treasury_yield_ratio * 10.0
            + ab_cb.convertible_bond_value * 0.1
            + ok_rl.recovery_adjusted_digital_protection_pv * 100.0
            + dk_tree.implied_node_local_volatility * 10.0
            + kg_lva.total_asymmetric_csa_lva_charge * 10.0
            + bdj_gas.ratchet_adjusted_storage_option_value * 10.0
            + gk_baw.american_fx_call_value * 100.0
            + hh_bin.cash_at_hit_one_touch_value
            + kr_hj.kan_robotti_hj_t_statistic * 10.0
            + cj_of.optimal_initial_trading_speed * 0.1
            + asj_jmp.standardized_asj_jump_z_statistic
            + wac_dis.equilibrium_equity_risk_premium * 100.0
    }

    pub fn mcculloch_tax_curve_andersen_buffum_cb_okane_recovery_lock_cds_derman_kani_implied_tree_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::mcculloch_tax_curve_andersen_buffum_cb_okane_recovery_lock_cds_derman_kani_implied_tree_live_metric_from_market)
    }

    pub fn hagan_west_monotone_convex_fabozzi_effective_duration_oas_frye_altman_downturn_lgd_gatheral_jacquier_svi_arbitrage_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
        let vol = m.eq_vol.max(0.15);

        let hw_mc = ql_curves::evaluate_hagan_west_monotone_convex_forward_interpolation(
            &ql_curves::HaganWestMonotoneConvexSpec {
                interval_start_years_t0: 2.0,
                interval_end_years_t1: 5.0,
                target_maturity_years_t: 3.4,
                start_zero_rate_r0: r,
                previous_discrete_forward_f_prev: r + 0.001,
                current_discrete_forward_f_curr: r + 0.007,
                next_discrete_forward_f_next: r + 0.013,
                node_blending_weight_w: 0.50,
            },
        );
        let fab_oas =
            ql_fixed_income::evaluate_fabozzi_tuckman_effective_duration_and_convexity_oas(
                &ql_fixed_income::FabozziEffectiveDurationOasSpec {
                    benchmark_yield_y0: r,
                    option_adjusted_spread_oas: 0.0085 + credit_bump,
                    coupon_rate_c: 0.056,
                    call_price_k: 100.5,
                    bond_price_volatility_sigma: 0.065,
                    parallel_yield_shift_dy: 0.0025,
                    maturity_years_t: 5.0,
                },
            );
        let fa_lgd = ql_credit::evaluate_frye_altman_procyclical_downturn_lgd_credit_loss(
            &ql_credit::FryeAltmanDownturnLgdSpec {
                default_threshold_z_pd: -2.0537 + credit_bump * 5.0,
                asset_factor_correlation_rho: 0.18,
                expected_recovery_rate_mu_r: 0.45,
                recovery_volatility_sigma_r: 0.20,
                recovery_factor_loading_q_r: 0.55,
                adverse_macro_quantile_z_alpha: 2.3263,
            },
        );
        let gj_svi = ql_vol::evaluate_gatheral_jacquier_svi_calendar_and_butterfly_arbitrage(
            &ql_vol::GatheralJacquierSviSurfaceArbitrageSpec {
                log_moneyness_k: -0.10,
                svi_level_a: vol * vol * 0.6,
                svi_slope_b: 0.14 + credit_bump,
                svi_correlation_rho: -0.45,
                svi_center_m: 0.02,
                svi_smoothness_sigma: 0.18,
                maturity_years_t1: 1.0,
                calendar_variance_growth_dw_dt: 0.048,
            },
        );
        let gb_bcva = ql_xva::evaluate_gregory_brigo_first_to_default_bilateral_cva_dva(
            &ql_xva::GregoryBrigoBilateralCvaDvaSpec {
                expected_positive_exposure_epe: 18.0,
                expected_negative_exposure_ene: 11.0,
                counterparty_hazard_lambda_c: 0.026 + credit_bump,
                bank_own_hazard_lambda_b: 0.015,
                common_shock_hazard_lambda_cb: 0.004,
                counterparty_lgd_c: 0.60,
                bank_own_lgd_b: 0.60,
                risk_free_rate_r: r,
                maturity_years_t: 5.0,
            },
        );
        let bs_mine =
            ql_commodities::evaluate_brennan_schwartz_natural_resource_mine_hysteresis_option(
                &ql_commodities::BrennanSchwartzMineHysteresisSpec {
                    commodity_spot_price_p0: 4.10 + inflation * 5.0,
                    variable_extraction_cost_c: 2.40,
                    reopening_investment_cost_i: 8.50,
                    suspension_closure_cost_k: 1.80,
                    convenience_yield_delta: 0.045,
                    risk_free_rate_r: r,
                    commodity_volatility_sigma: 0.26 + credit_bump,
                },
            );
        let wys_fad = ql_fx::evaluate_wystup_fx_corridor_fader_option_and_forward(
            &ql_fx::WystupFxFaderOptionSpec {
                spot_fx_s0: 1.09,
                strike_k: 1.07,
                corridor_lower_bound_l: 1.03,
                corridor_upper_bound_u: 1.16,
                domestic_rate_rd: r,
                foreign_rate_rf: 0.024,
                fx_volatility_sigma: 0.11 + credit_bump,
                maturity_years_t: 1.0,
            },
        );
        let bd_cap = ql_exotics::evaluate_broadie_detemple_american_capped_call_option(
            &ql_exotics::BroadieDetempleAmericanCappedCallSpec {
                spot_price_s0: spot,
                strike_k: spot * 0.96,
                cap_level_l: spot * 1.18,
                risk_free_rate_r: r,
                dividend_yield_q: 0.025,
                volatility_sigma: vol,
                maturity_years_t: 1.0,
            },
        );
        let meu_ep =
            ql_portfolio::evaluate_meucci_satchell_scowcroft_entropy_pooling_view_allocation(
                &ql_portfolio::MeucciEntropyPoolingAllocationSpec {
                    prior_mean_asset1_mu1: 0.065,
                    prior_mean_asset2_mu2: 0.050,
                    prior_variance_asset1_v1: 0.040,
                    prior_variance_asset2_v2: 0.030,
                    prior_correlation_rho12: 0.35,
                    spread_view_target_v: 0.032 + credit_bump,
                    spread_view_variance_tau2: 0.022,
                    view_confidence_c: 0.65,
                },
            );
        let cds_rob = ql_portfolio::evaluate_cont_deguest_scandolo_tail_risk_influence_sensitivity(
            &ql_portfolio::ContDeguestScandoloRobustRiskSpec {
                loss_location_mu: 0.012,
                tail_scale_s: 0.025 + credit_bump,
                tail_index_xi: 0.24,
                tail_probability_p: 0.025,
                contamination_epsilon: 0.002,
                stress_outlier_loss_z: 0.28,
            },
        );
        let pss_ardl = ql_dml::evaluate_pesaran_shin_smith_ardl_bounds_cointegration_test(
            &ql_dml::PesaranShinSmithArdlBoundsSpec {
                lagged_dependent_coef_pi_yy: -0.24,
                lagged_regressor_coef_pi_yx: 0.36 + credit_bump,
                lagged_y_variance_s_yy: 1.45,
                lagged_x_variance_s_xx: 1.80,
                lagged_yx_covariance_s_yx: 0.95,
                residual_variance_sigma2: 0.085,
                sample_size_t_obs: 120.0,
            },
        );
        let cee_nk = ql_models::evaluate_christiano_eichenbaum_evans_calvo_investment_nk_impulse(
            &ql_models::ChristianoEichenbaumEvansNkSpec {
                calvo_price_stickiness_xi_p: 0.68,
                inflation_indexation_iota_p: 0.45,
                discount_factor_beta: 0.99,
                habit_persistence_h: 0.70,
                investment_adjustment_curvature_kappa_i: 4.50,
                steady_state_investment_share: 0.22,
                real_interest_rate_shock: 0.010 + credit_bump,
            },
        );

        hw_mc.interpolated_zero_rate * 100.0
            + fab_oas.effective_duration
            + fa_lgd.procyclical_downturn_stressed_loss * 100.0
            + gj_svi.dupire_local_volatility * 10.0
            + gb_bcva.net_bilateral_cva_charge
            + bs_mine.operating_mine_total_value * 0.1
            + wys_fad.fade_in_corridor_call_value * 100.0
            + bd_cap.american_capped_call_value * 0.5
            + meu_ep.posterior_squared_sharpe_ratio * 10.0
            + cds_rob.contaminated_median_to_expected_shortfall_ratio * 10.0
            + pss_ardl.long_run_multiplier_standard_error * 10.0
            + cee_nk.contractionary_inflation_impulse_response * 100.0
    }

    pub fn hagan_west_monotone_convex_fabozzi_effective_duration_oas_frye_altman_downturn_lgd_gatheral_jacquier_svi_arbitrage_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::hagan_west_monotone_convex_fabozzi_effective_duration_oas_frye_altman_downturn_lgd_gatheral_jacquier_svi_arbitrage_live_metric_from_market)
    }

    pub fn filipovic_larsson_trolle_linear_rational_duffie_krishnamurthy_special_repo_duffie_saita_wang_stochastic_default_carr_madan_neuberger_log_contract_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
        let vol = m.eq_vol.max(0.15);

        let flt_lr = ql_curves::evaluate_filipovic_larsson_trolle_linear_rational_zlb_curve(
            &ql_curves::FilipovicLarssonTrolleLinearRationalCurveSpec {
                asymptotic_rate_alpha: r + 0.010,
                factor_1_state_x1: 0.35 + credit_bump * 2.0,
                factor_2_state_x2: 0.25,
                factor_1_mean_theta1: 0.30,
                factor_2_mean_theta2: 0.20,
                factor_1_speed_kappa1: 0.45,
                factor_2_speed_kappa2: 0.18,
                factor_1_volatility_sigma1: 0.14 + credit_bump,
                maturity_years_t: 5.0,
            },
        );
        let dk_repo =
            ql_fixed_income::evaluate_duffie_krishnamurthy_on_the_run_special_repo_premium(
                &ql_fixed_income::DuffieKrishnamurthySpecialRepoTreasurySpec {
                    general_collateral_repo_rate: r,
                    initial_repo_specialness_s0: 0.0110 + credit_bump,
                    specialness_decay_rate_kappa: 3.20,
                    short_squeeze_sensitivity_gamma: 0.0085,
                    short_to_float_ratio_q: 0.35,
                    remaining_auction_cycle_years: 0.25,
                    modified_duration_d_mod: 7.80,
                    dealer_intermediation_haircut_h: 0.18,
                },
            );
        let dsw_def = ql_credit::evaluate_duffie_saita_wang_stochastic_covariate_survival(
            &ql_credit::DuffieSaitaWangMultiPeriodDefaultSpec {
                baseline_log_hazard_beta0: -2.40 + credit_bump * 5.0,
                initial_distance_to_default_dd0: 2.60 - credit_bump * 5.0,
                long_run_distance_to_default_bar: 2.20,
                dd_mean_reversion_kappa: 0.38,
                dd_volatility_sigma: 0.45,
                dd_hazard_loading_beta_d: 0.85,
                horizon_years_t: 3.0,
            },
        );
        let cmn_log = ql_vol::evaluate_carr_madan_neuberger_log_contract_variance_replication(
            &ql_vol::CarrMadanNeubergerLogContractReplicationSpec {
                atm_implied_volatility_sigma: vol,
                smile_skew_slope_psi: -0.22 - credit_bump,
                smile_wing_curvature_kappa: 0.45,
                strike_grid_spacing_dk: 0.025,
                discrete_rebalancing_count_n: 252.0,
                maturity_years_t: 1.0,
            },
        );
        let hwbk_fva = ql_xva::evaluate_hull_white_burgard_kjaer_fva_dva2_separation(
            &ql_xva::HullWhiteBurgardKjaerFvaWindfallSpec {
                expected_positive_exposure_epe: 22.0,
                expected_negative_exposure_ene: 9.5,
                bank_default_hazard_lambda_b: 0.016 + credit_bump,
                bank_loss_given_default_lgd_b: 0.60,
                pure_liquidity_funding_spread_s_liq: 0.0045 + credit_bump * 0.5,
                counterparty_hazard_lambda_c: 0.020 + credit_bump,
                ois_risk_free_rate_r: r,
                maturity_years_t: 5.0,
            },
        );
        let ccd_cy =
            ql_commodities::evaluate_casassus_collin_dufresne_level_dependent_convenience_yield(
                &ql_commodities::CasassusCollinDufresneConvenienceYieldSpec {
                    spot_price_s0: 82.0 + inflation * 50.0,
                    equilibrium_spot_anchor_s_bar: 70.0,
                    baseline_convenience_yield_delta0: 0.035,
                    spot_level_sensitivity_alpha_x: 0.42,
                    rate_sensitivity_alpha_r: 0.30,
                    risk_free_rate_r0: r,
                    spot_volatility_sigma_s: 0.28 + credit_bump,
                    market_price_of_risk_lambda_s: 0.35,
                    maturity_years_t: 1.5,
                },
            );
        let lrv_fx = ql_fx::evaluate_lustig_roussanov_verdelhan_fx_carry_factor_pricing(
            &ql_fx::LustigRoussanovVerdelhanFxCarryFactorSpec {
                interest_rate_differential_di: 0.038 + credit_bump,
                dollar_factor_beta_dol: 0.95,
                carry_slope_beta_hml: 0.65,
                global_vol_beta_vol: -0.42,
                dollar_factor_risk_price_lambda_dol: 0.015,
                carry_slope_risk_price_lambda_hml: 0.048,
                global_vol_risk_price_lambda_vol: -0.025,
                carry_factor_volatility_sigma_hml: 0.095 + credit_bump,
            },
        );
        let cl_corr = ql_exotics::evaluate_carr_lee_corridor_conditional_variance_swap(
            &ql_exotics::CarrLeeCorridorVarianceSwapSpec {
                forward_price_f0: spot,
                lower_corridor_barrier_b: spot * 0.94,
                atmf_volatility_sigma0: vol,
                skew_slope_psi: -0.18 - credit_bump,
                risk_free_rate_r: r,
                maturity_years_t: 1.0,
            },
        );
        let guw_mp = ql_portfolio::evaluate_garlappi_uppal_wang_multi_prior_ambiguity_portfolio(
            &ql_portfolio::GarlappiUppalWangMultiPriorPortfolioSpec {
                sample_mean_asset1_mu1: 0.085,
                sample_mean_asset2_mu2: 0.050,
                variance_asset1_v1: vol * vol,
                variance_asset2_v2: 0.026,
                correlation_rho12: 0.25,
                risk_aversion_gamma: 3.0,
                ambiguity_radius_epsilon: 0.42 + credit_bump * 5.0,
                estimation_sample_size_t: 60.0,
            },
        );
        let mf_evt = ql_portfolio::evaluate_mcneil_frey_garch_filtered_evt_pot_tail_risk(
            &ql_portfolio::McNeilFreyConditionalEvtGarchRiskSpec {
                conditional_loss_mean_mu: 0.0005,
                garch_omega: 0.000012,
                garch_arch_shock_term: 0.00018 + credit_bump * 0.01,
                garch_lagged_variance_term: 0.00022,
                standardized_pot_threshold_u: 1.65,
                threshold_exceedance_rate_pu: 0.060,
                gpd_shape_index_xi: 0.22 + credit_bump,
                gpd_scale_beta: 0.52,
            },
        );
        let pat_sjc = ql_dml::evaluate_patton_symmetrized_joe_clayton_tail_dependence(
            &ql_dml::PattonSymmetrizedJoeClaytonCopulaSpec {
                lower_tail_intercept_omega_l: -0.35 + credit_bump * 5.0,
                lower_tail_persistence_beta_l: 1.40,
                lagged_lower_tail_tau_l: 0.38,
                upper_tail_intercept_omega_u: -0.85,
                upper_tail_persistence_beta_u: 1.10,
                lagged_upper_tail_tau_u: 0.24,
                pit_discrepancy_forcing_delta: 0.18,
                forcing_sensitivity_alpha: -1.60,
            },
        );
        let pv_pol = ql_models::evaluate_pastor_veronesi_political_uncertainty_risk_premium(
            &ql_models::PastorVeronesiPoliticalUncertaintySpec {
                perceived_policy_impact_g_hat: -0.012 - credit_bump,
                prior_policy_uncertainty_sigma_g0: 0.035 + credit_bump,
                fundamental_macro_volatility_sigma_m: 0.14,
                political_cost_dispersion_sigma_pol: 0.085,
                investor_risk_aversion_gamma: 3.50,
                bayesian_learning_duration_tau: 2.0,
            },
        );

        flt_lr.state_dependent_yield_volatility * 10.0
            + dk_repo.annualized_specialness_pickup_rate
            + dsw_def.multi_period_default_probability * 10.0
            + cmn_log.discrete_replication_rmse * 1000.0
            + hwbk_fva.funding_benefit_adjustment_fba
            + ccd_cy.equilibrium_futures_price * 0.1
            + lrv_fx.carry_factor_sharpe_ratio * 10.0
            + cl_corr.corridor_variance_swap_pv
            + guw_mp.max_min_certainty_equivalent * 100.0
            + mf_evt.conditional_evt_garch_es99 * 100.0
            + pat_sjc.symmetrized_tail_asymmetry_wedge * 10.0
            + pv_pol.political_uncertainty_equity_risk_premium * 100.0
    }

    pub fn filipovic_larsson_trolle_linear_rational_duffie_krishnamurthy_special_repo_duffie_saita_wang_stochastic_default_carr_madan_neuberger_log_contract_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::filipovic_larsson_trolle_linear_rational_duffie_krishnamurthy_special_repo_duffie_saita_wang_stochastic_default_carr_madan_neuberger_log_contract_live_metric_from_market)
    }

    pub fn lyashenko_mercurio_rfr_in_arrears_pennacchi_sundaresan_coco_at1_pedersen_brigo_cds_index_fep_broadie_jain_sepp_svj_volswap_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
        let vol = m.eq_vol.max(0.15);

        let lm_rfr = ql_curves::evaluate_lyashenko_mercurio_rfr_in_arrears_caplet_convexity(
            &ql_curves::LyashenkoMercurioRfrInArrearsCapletSpec {
                forward_rfr_rate_f0: r + 0.010,
                strike_rate_k: 0.040,
                fixing_start_years_t_prev: 0.50,
                accrual_fraction_tau: 0.25,
                rfr_forward_volatility_sigma: 0.24 + credit_bump * 2.0,
                discount_factor_p_ti: (-0.75 * r).exp(),
            },
        );
        let ps_coco = ql_fixed_income::evaluate_pennacchi_sundaresan_coco_at1_trigger_valuation(
            &ql_fixed_income::PennacchiSundaresanCocoAt1TriggerSpec {
                current_cet1_ratio_c0: 0.132 - credit_bump,
                trigger_cet1_ratio_c_trig: 0.070,
                cet1_drift_mu_c: 0.008,
                cet1_volatility_sigma_c: 0.19 + credit_bump * 2.0,
                at1_coupon_rate_q: 0.068,
                equity_conversion_share_chi: 0.45,
                write_down_loss_severity_lwd: 0.85,
                risk_free_rate_r: r,
                horizon_years_t: 5.0,
            },
        );
        let pb_cdx = ql_credit::evaluate_pedersen_brigo_cds_index_option_fep_swaption(
            &ql_credit::PedersenBrigoCdsIndexOptionFepSpec {
                current_index_spread_s0: 0.0095 + credit_bump,
                strike_spread_k: 0.0108,
                index_running_coupon_c: 0.0100,
                forward_rpv01_annuity_a0: 4.15,
                spread_volatility_sigma_s: 0.48 + credit_bump * 2.0,
                recovery_rate_r: 0.40,
                risk_free_rate_rf: r,
                option_expiry_years_te: 0.50,
            },
        );
        let bjs_svj = ql_vol::evaluate_broadie_jain_sepp_svj_volatility_swap_convexity(
            &ql_vol::BroadieJainSeppSvjVolatilitySwapSpec {
                initial_variance_v0: vol * vol,
                long_run_variance_theta: 0.036,
                mean_reversion_kappa: 2.10,
                vol_of_vol_xi: 0.45 + credit_bump * 2.0,
                jump_intensity_lambda_j: 0.65 + credit_bump * 5.0,
                jump_mean_mu_j: -0.075,
                jump_std_sigma_j: 0.095,
                maturity_years_t: 1.0,
            },
        );
        let bcp_wwr = ql_xva::evaluate_brigo_capponi_pallavicini_cds_contagion_wwr_cva(
            &ql_xva::BrigoCapponiPallaviciniCdsContagionWwrSpec {
                counterparty_hazard_lambda_c: 0.022 + credit_bump,
                reference_hazard_lambda_r: 0.018 + credit_bump,
                reference_spread_vol_sigma_r: 0.52,
                spread_correlation_rho_rc: 0.55,
                contagion_hazard_jump_eta: 0.65 + credit_bump * 4.0,
                counterparty_lgd: 0.60,
                risk_free_rate_r: r,
                maturity_years_t: 5.0,
            },
        );
        let rss_store =
            ql_commodities::evaluate_routledge_seppi_spatt_competitive_storage_equilibrium(
                &ql_commodities::RoutledgeSeppiSpattCompetitiveStorageSpec {
                    spot_price_s0: 78.0 + inflation * 40.0,
                    current_inventory_i0: 28.0 - credit_bump * 50.0,
                    critical_stockout_inventory_i_star: 22.0,
                    stockout_convenience_spike_delta: 0.28,
                    storage_cost_rate_c: 0.075,
                    base_spot_volatility_sigma: 0.24 + credit_bump,
                    stockout_vol_amplification_beta: 0.85,
                    maturity_years_t: 1.0,
                },
            );
        let pit_prdc = ql_fx::evaluate_piterbarg_prdc_fx_ir_hybrid_coupon_valuation(
            &ql_fx::PiterbargPrdcHybridSmileCouponSpec {
                spot_fx_s0: 104.0,
                domestic_rate_rd: 0.008,
                foreign_rate_rf: r + 0.012,
                foreign_coupon_gearing_gf: 0.12,
                domestic_coupon_strike_gd: 0.08,
                fx_spot_volatility_sigma_s: 0.115 + credit_bump,
                rate_diff_volatility_sigma_ir: 0.012,
                fx_ir_correlation_rho: 0.35,
                maturity_years_t: 10.0,
            },
        );
        let bgk_bar = ql_exotics::evaluate_broadie_glasserman_kou_discrete_barrier_call(
            &ql_exotics::BroadieGlassermanKouDiscreteBarrierCallSpec {
                spot_price_s0: spot,
                strike_price_k: spot,
                lower_barrier_h: spot * 0.88,
                risk_free_rate_r: r,
                volatility_sigma: vol,
                maturity_years_t: 1.0,
                monitoring_intervals_m: 52.0,
            },
        );
        let bsv_ppp =
            ql_portfolio::evaluate_brandt_santa_clara_valkanov_parametric_portfolio_policy(
                &ql_portfolio::BrandtSantaClaraValkanovPppSpec {
                    value_characteristic_mean_return: 0.045,
                    momentum_characteristic_mean_return: 0.062 - credit_bump,
                    value_characteristic_variance: 0.018,
                    momentum_characteristic_variance: 0.024,
                    value_momentum_covariance: -0.008,
                    benchmark_value_covariance: 0.002,
                    benchmark_momentum_covariance: -0.001,
                    relative_risk_aversion_gamma: 5.0,
                },
            );
        let gss_imp = ql_portfolio::evaluate_gatheral_schied_slynko_transient_impact_execution(
            &ql_portfolio::GatheralSchiedSlynkoTransientImpactSpec {
                order_size_shares_x0: 10.0,
                transient_impact_coeff_eta: 0.085 + credit_bump,
                resilience_decay_rate_rho: 1.60,
                permanent_impact_coeff_gamma: 0.025,
                price_volatility_sigma: vol,
                risk_aversion_lambda: 0.15,
                execution_horizon_hours_t: 4.0,
            },
        );
        let bpq_harq = ql_dml::evaluate_corsi_bollerslev_patton_quaedvlieg_harq_volatility(
            &ql_dml::CorsiBollerslevPattonQuaedvliegHarqSpec {
                intercept_beta0: 0.000018,
                daily_persistence_beta_d: 0.42,
                weekly_persistence_beta_w: 0.34,
                monthly_persistence_beta_m: 0.20,
                quarticity_attenuation_beta_q: -0.16,
                daily_realized_variance_rv_d: 0.00024 + credit_bump * 0.005,
                weekly_realized_variance_rv_w: 0.00018,
                monthly_realized_variance_rv_m: 0.00015,
                realized_quarticity_excess_rq: 0.65 + credit_bump * 5.0,
            },
        );
        let ll_cay = ql_models::evaluate_lettau_ludvigson_cay_conditional_equity_premium(
            &ql_models::LettauLudvigsonCayConditionalRiskPremiumSpec {
                log_consumption_c: 10.24 + inflation * 0.5,
                log_asset_wealth_a: 10.05 - credit_bump * 2.0,
                log_labor_income_y: 10.28,
                asset_wealth_cointegration_share_omega: 0.32,
                baseline_risk_aversion_gamma0: 12.0,
                cay_conditioning_sensitivity_gamma1: 185.0,
                consumption_volatility_sigma_c: 0.018,
                equity_return_volatility_sigma_m: vol,
            },
        );

        lm_rfr.in_arrears_rfr_caplet_pv * 10.0
            + ps_coco.coco_at1_fair_price_pct * 0.1
            + pb_cdx.cds_index_payer_swaption_pv_pct * 10.0
            + bjs_svj.svj_fair_volatility_strike * 10.0
            + bcp_wwr.total_contagion_wwr_cva_pct * 10.0
            + rss_store.equilibrium_futures_price * 0.1
            + pit_prdc.cancelable_prdc_net_value
            + bgk_bar.discrete_bgk_down_and_out_call
            + bsv_ppp.certainty_equivalent_utility_gain_bps * 0.01
            + gss_imp.expected_implementation_shortfall_cost
            + bpq_harq.annualized_harq_volatility_forecast * 10.0
            + ll_cay.conditional_equity_risk_premium * 100.0
    }

    pub fn lyashenko_mercurio_rfr_in_arrears_pennacchi_sundaresan_coco_at1_pedersen_brigo_cds_index_fep_broadie_jain_sepp_svj_volswap_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::lyashenko_mercurio_rfr_in_arrears_pennacchi_sundaresan_coco_at1_pedersen_brigo_cds_index_fep_broadie_jain_sepp_svj_volswap_live_metric_from_market)
    }

    pub fn duffie_singleton_swap_spread_chen_lesmond_wei_lot_illiquidity_giesecke_longstaff_schaefer_strebulaev_default_regime_drechsler_yaron_uncertainty_jump_vrp_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let (inflation, r) = inflation_adjusted_ois_rate(m, credit_bump);
        let spot = clamped_spot(m, 50.0);
        let vol = m.eq_vol.max(0.15);

        let ds_swap = ql_curves::evaluate_duffie_singleton_swap_spread_credit_liquidity(
            &ql_curves::DuffieSingletonSwapSpreadCreditLiquiditySpec {
                spot_interbank_credit_loss_rate_sc: 0.0024 + credit_bump * 0.3,
                long_run_credit_loss_rate_theta_c: 0.0018,
                credit_mean_reversion_kappa_c: 0.35,
                spot_treasury_specialness_convenience_sl: 0.0019 + inflation * 0.05,
                long_run_liquidity_convenience_theta_l: 0.0014,
                liquidity_mean_reversion_kappa_l: 0.65,
                credit_liquidity_covariance_psi: 0.000015,
                maturity_years_tau: 5.0,
            },
        );
        let clw_lot = ql_fixed_income::evaluate_chen_lesmond_wei_lot_zero_return_bond_illiquidity(
            &ql_fixed_income::ChenLesmondWeiLotBondIlliquiditySpec {
                zero_return_day_proportion_z: 0.28 + credit_bump * 2.0,
                latent_daily_return_volatility_sigma: 0.0045 + vol * 0.01,
                quoted_bid_ask_spread_bps: 36.0 + credit_bump * 800.0,
                bond_maturity_years_d: 6.5,
                issuer_leverage_ratio_l: 0.42,
                lot_yield_spread_loading_beta: 0.85,
            },
        );
        let glss_def = ql_credit::evaluate_giesecke_longstaff_schaefer_strebulaev_default_regime(
            &ql_credit::GieseckeLongstaffSchaeferStrebulaevDefaultSpec {
                low_regime_hazard_rate_lambda_l: 0.0035,
                high_regime_hazard_rate_lambda_h: 0.0420 + credit_bump * 0.5,
                equity_market_volatility_sigma_eq: vol + credit_bump * 2.0,
                trailing_equity_return_r_eq: -0.05 - credit_bump * 2.0,
                real_gdp_growth_rate_g: 0.015,
                loss_given_default_lgd: 0.55,
            },
        );
        let dy_vrp = ql_vol::evaluate_drechsler_yaron_uncertainty_jump_variance_premium(
            &ql_vol::DrechslerYaronUncertaintyJumpVrpSpec {
                spot_macro_variance_sigma2: 0.0025 + credit_bump * 0.05,
                jump_intensity_variance_slope_l1: 320.0,
                effective_jump_risk_aversion_gamma: 8.5 + credit_bump * 20.0,
                mean_variance_jump_size_mu_j: 0.018,
                growth_jump_volatility_sigma_jx: 0.045,
                market_variance_leverage_beta: 1.85,
            },
        );
        let gy_wwr = ql_xva::evaluate_glasserman_yang_entropy_bounded_wrong_way_cva(
            &ql_xva::GlassermanYangEntropyBoundedWwrCvaSpec {
                baseline_expected_exposure_mu_e: 45.0 + credit_bump * 200.0,
                exposure_volatility_sigma_e: 28.0 + vol * 10.0,
                counterparty_default_probability_pd: 0.045 + credit_bump,
                loss_given_default_lgd: 0.60,
                kl_divergence_radius_eta: 0.08 + credit_bump * 2.0,
            },
        );
        let hw_comm = ql_commodities::evaluate_hamilton_wu_affine_commodity_index_risk_premium(
            &ql_commodities::HamiltonWuAffineCommodityRiskPremiumSpec {
                commercial_net_short_hedging_h: 0.42 + inflation * 2.0,
                financial_index_long_share_i: 0.25 + credit_bump * 2.0,
                arbitrageur_risk_aversion_gamma: 2.80,
                futures_factor_volatility_sigma_f: 0.30,
                curve_mean_reversion_kappa_f: 0.45,
                contract_maturity_years_tau: 0.50,
            },
        );
        let has_fx = ql_fx::evaluate_hassan_country_size_currency_safety_premium(
            &ql_fx::HassanCountrySizeCurrencySafetySpec {
                large_economy_wealth_share_omega_l: 0.28,
                small_economy_wealth_share_omega_s: 0.03,
                nontraded_goods_expenditure_share: 0.58,
                relative_risk_aversion_gamma: 6.0 + credit_bump * 30.0,
                nontraded_shock_volatility_sigma_nt: 0.065 + credit_bump * 0.5,
                currency_union_size_increment_domega: 0.12,
            },
        );
        let lin_asian = ql_exotics::evaluate_linetsky_whittaker_spectral_asian_option(
            &ql_exotics::LinetskyWhittakerSpectralAsianSpec {
                spot_price_s0: spot,
                strike_price_k: spot * 0.98,
                risk_free_rate_r: r + 0.02,
                dividend_yield_q: 0.015,
                volatility_sigma: vol,
                maturity_years_t: 1.0,
            },
        );
        let bs_fac = ql_portfolio::evaluate_barillas_shanken_nested_factor_model_squared_sharpe(
            &ql_portfolio::BarillasShankenFactorComparisonSpec {
                benchmark_factor_squared_sharpe_theta_a2: 0.085,
                candidate_factor_spanning_alpha: 0.0065 + credit_bump * 0.1,
                candidate_factor_residual_volatility_sigma_e: 0.032,
                sample_size_t: 360.0,
                prior_variance_multiplier_c: 2.50,
            },
        );
        let gkp_pqr = ql_portfolio::evaluate_giglio_kelly_pruitt_partial_quantile_macro_downside(
            &ql_portfolio::GiglioKellyPruittSystemicDownsideSpec {
                covar_mes_tail_indicator_s1: 1.45 + credit_bump * 20.0,
                srisk_capital_shortfall_indicator_s2: 1.20 + credit_bump * 15.0,
                credit_funding_illiquidity_indicator_s3: 1.60 + credit_bump * 25.0,
                unconditional_macro_growth_mean_mu: 0.022,
                baseline_macro_volatility_sigma_y: 0.015,
                pqr_downside_quantile_slope_beta: 0.018,
            },
        );
        let man_trv = ql_dml::evaluate_mancini_threshold_realized_bipower_jump_separation(
            &ql_dml::ManciniThresholdRealizedVarianceSpec {
                total_realized_variance_rv: 0.000285 + credit_bump * 0.002,
                bipower_variation_proxy_bv: 0.000210 + credit_bump * 0.001,
                jump_candidate_squared_sum_jcand: 0.000072 + credit_bump * 0.001,
                threshold_multiplier_c_theta: 3.50,
                sampling_interval_delta_n: 0.0128,
                integrated_quarticity_iq: 0.00000014,
            },
        );
        let cd_sdf = ql_models::evaluate_constantinides_duffie_heterogeneous_idiosyncratic_sdf(
            &ql_models::ConstantinidesDuffieHeterogeneousSdfSpec {
                subjective_discount_factor_beta: 0.985,
                relative_risk_aversion_gamma: 4.5 + credit_bump * 20.0,
                aggregate_consumption_growth_dc: -0.012 - credit_bump,
                baseline_idiosyncratic_variance_y02: 0.0085 + credit_bump * 0.2,
                countercyclical_variance_slope_b: 0.65,
                aggregate_consumption_volatility_sigma_c: 0.022,
            },
        );

        ds_swap.total_swap_spread_bps * 0.02
            + clw_lot.lot_corporate_yield_spread_component_bps * 0.02
            + glss_def.secular_regime_credit_spread_bps * 0.02
            + dy_vrp.drechsler_yaron_variance_risk_premium * 10.0
            + gy_wwr.worst_case_entropy_wwr_cva * 0.2
            + hw_comm.net_futures_risk_premium * 10.0
            + has_fx.systemic_size_currency_premium_bps * 0.05
            + lin_asian.linetsky_spectral_asian_call_price * 0.2
            + bs_fac.log_bayes_factor_augmented_vs_benchmark * 0.5
            + gkp_pqr.conditional_5pct_macro_growth_quantile * 20.0
            + man_trv.threshold_realized_variance_trv * 2_000.0
            + cd_sdf.constantinides_duffie_sdf * 2.0
    }

    pub fn duffie_singleton_swap_spread_chen_lesmond_wei_lot_illiquidity_giesecke_longstaff_schaefer_strebulaev_default_regime_drechsler_yaron_uncertainty_jump_vrp_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::duffie_singleton_swap_spread_chen_lesmond_wei_lot_illiquidity_giesecke_longstaff_schaefer_strebulaev_default_regime_drechsler_yaron_uncertainty_jump_vrp_live_metric_from_market)
    }

    pub fn dai_singleton_yang_regime_term_structure_bongaerts_de_jong_driessen_bond_liquidity_chen_collin_dufresne_goldstein_habit_credit_neuberger_realized_skewness_swap_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
        let dsy = ql_curves::evaluate_dai_singleton_yang_regime_shift_term_structure(
            &ql_curves::DaiSingletonYangRegimeShiftTermStructureSpec {
                low_vol_regime_yield: 0.030 + rate * 0.05,
                high_vol_regime_yield: 0.052 + vol * 0.01,
                physical_transition_prob: 0.11 + credit_bump,
                regime_shift_risk_price: 0.60 + vol,
                diffusive_risk_premium: 0.0032 + rate * 0.01,
                maturity_years: 9.5,
            },
        );
        let bdd =
            ql_fixed_income::evaluate_bongaerts_de_jong_driessen_corporate_bond_liquidity_spread(
                &ql_fixed_income::BongaertsDeJongDriessenBondLiquiditySpec {
                    transaction_cost_half_spread_bps: 40.0 + credit_bump * 100.0,
                    holding_horizon_years: 1.6,
                    systematic_liquidity_beta: 0.80 + vol * 0.1,
                    liquidity_risk_price_bps: 36.0 + credit_bump * 400.0,
                    equity_market_beta: 0.25,
                    speculative_grade_amplification: 0.60 + credit_bump,
                },
            );
        let ccdg = ql_credit::evaluate_chen_collin_dufresne_goldstein_habit_credit_puzzle(
            &ql_credit::ChenCollinDufresneGoldsteinHabitCreditSpec {
                physical_distance_to_default: 2.5 - credit_bump * 5.0,
                asset_consumption_correlation: 0.38 + vol * 0.1,
                habit_sharpe_ratio: 0.48 + vol,
                countercyclical_boundary_shift: 0.35 + credit_bump,
                loss_given_default: 0.52,
                horizon_years: 3.8,
            },
        );
        let neuberger = ql_vol::evaluate_neuberger_realized_skewness_third_moment_swap(
            &ql_vol::NeubergerRealizedSkewnessSwapSpec {
                realized_return_cubed_sum: -0.0014 * (1.0 + vol),
                variance_return_cov_sum: -0.0030 * (1.0 + vol),
                implied_third_moment: -0.0150 * (1.0 + vol),
                realized_variance: 0.034 + vol * 0.01,
                implied_variance: 0.042 + vol * 0.01,
            },
        );
        let gy = ql_xva::evaluate_glasserman_young_network_contagion_cva_amplification(
            &ql_xva::GlassermanYoungNetworkContagionXvaSpec {
                financial_connectivity_beta: 0.58 + credit_bump,
                outside_leverage_gamma: 8.0 + credit_bump * 20.0,
                relative_net_worth_ratio: 1.6,
                deadweight_bankruptcy_loss: 0.20,
                standalone_cva_bps: 32.0 + credit_bump * 400.0,
                shock_tail_exponent: 2.2,
            },
        );
        let dl = ql_commodities::evaluate_deaton_laroque_competitive_storage_stockout_kink(
            &ql_commodities::DeatonLaroqueCompetitiveStorageSpec {
                spot_price: 82.0 + m.eq_spot * 0.02,
                expected_harvest_price: 78.0,
                real_interest_rate: rate,
                storage_depreciation_rate: 0.042,
                normalized_inventory: 0.30,
                harvest_volatility: 0.20 + vol * 0.1,
            },
        );
        let cc = ql_fx::evaluate_colacito_croce_long_run_risk_real_fx_corr(
            &ql_fx::ColacitoCroceLongRunRiskFxSpec {
                risk_aversion_gamma: 8.0 + vol,
                inverse_eis: 0.60,
                short_run_consumption_vol: 0.016 + vol * 0.01,
                short_run_cross_country_corr: 0.28,
                long_run_growth_vol: 0.012 + vol * 0.005,
                long_run_cross_country_corr: 0.92,
            },
        );
        let lin = ql_exotics::evaluate_linetsky_spectral_eigenfunction_lookback_option(
            &ql_exotics::LinetskySpectralLookbackSpec {
                spot: m.eq_spot.max(1.0),
                realized_minimum: (m.eq_spot * 0.90).max(0.5),
                risk_free_rate: rate,
                dividend_yield: 0.012,
                volatility: vol,
                maturity: 0.80,
            },
        );
        let gx = ql_portfolio::evaluate_giglio_xiu_three_pass_pca_omitted_factor_premium(
            &ql_portfolio::GiglioXiuThreePassPcaFactorSpec {
                latent_factor_1_premium_bps: 60.0 + vol * 20.0,
                latent_factor_2_premium_bps: 35.0 + rate * 100.0,
                projection_loading_1: 0.52,
                projection_loading_2: 0.40,
                factor_spanning_r2: 0.65,
                omitted_factor_bias_bps: 17.0 + credit_bump * 100.0,
            },
        );
        let pss = ql_portfolio::evaluate_predoiu_shaikhet_shreve_general_lob_execution(
            &ql_portfolio::PredoiuShaikhetShreveOrderBookExecutionSpec {
                order_size: 11.0,
                horizon: 1.4,
                lob_depth_slope: 0.42 + vol,
                fast_resilience_rate: 4.0,
                slow_resilience_rate: 0.80,
                fast_resilience_weight: 0.58,
            },
        );
        let br = ql_dml::evaluate_bandi_russell_microstructure_noise_optimal_sampling(
            &ql_dml::BandiRussellMicrostructureNoiseSamplingSpec {
                tick_realized_variance: 0.00045 + vol * 1e-4,
                tick_sample_count: 4600.0,
                integrated_quarticity: 2.2e-8,
                sparse_realized_variance: 0.00016 + credit_bump * 1e-4,
                trading_session_hours: 6.2,
            },
        );
        let ak = ql_models::evaluate_ai_kiku_growth_to_value_option_exercise_sdf(
            &ql_models::AiKikuGrowthToValueOptionExerciseSpec {
                long_run_growth_state: 0.15 + rate,
                assets_in_place_beta: 0.92,
                growth_option_leverage_multiplier: 1.80,
                exercise_attenuation_sensitivity: 1.40,
                option_exercise_cost: 0.72,
                aggregate_risk_premium_bps: 560.0 + credit_bump * 400.0,
            },
        );

        dsy.regime_weighted_yield_bps * 0.01
            + bdd.total_non_default_liquidity_spread_bps * 0.01
            + ccdg.habit_risk_neutral_spread_bps * 0.01
            + neuberger.skewness_risk_premium
            + gy.contagion_amplified_cva_bps * 0.01
            + dl.equilibrium_futures_price * 0.01
            + cc.real_exchange_rate_volatility
            + lin.spectral_lookback_call_price * 0.01
            + gx.biased_two_pass_premium_bps * 0.01
            + pss.minimum_execution_cost * 0.1
            + br.bias_corrected_annualized_vol
            + ak.value_minus_growth_spread_bps * 0.01
    }

    pub fn dai_singleton_yang_regime_term_structure_bongaerts_de_jong_driessen_bond_liquidity_chen_collin_dufresne_goldstein_habit_credit_neuberger_realized_skewness_swap_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::dai_singleton_yang_regime_term_structure_bongaerts_de_jong_driessen_bond_liquidity_chen_collin_dufresne_goldstein_habit_credit_neuberger_realized_skewness_swap_live_metric_from_market)
    }

    pub fn duffee_hidden_factor_term_premium_longstaff_callable_treasury_puzzle_coval_jurek_stafford_catastrophe_tranche_dew_becker_giglio_forward_variance_claim_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
        let duffee = ql_curves::evaluate_duffee_hidden_unspanned_factor_term_premium(
            &ql_curves::DuffeeHiddenFactorTermStructureSpec {
                spanned_level_factor: 0.042 + rate * 0.2,
                spanned_slope_factor: 0.012,
                hidden_risk_premium_factor: 0.60 + credit_bump * 4.0,
                physical_expectation_loading: 0.40,
                market_price_of_risk_loading: 0.44,
                maturity_years: 5.0,
            },
        );
        let longstaff =
            ql_fixed_income::evaluate_longstaff_callable_treasury_negative_option_puzzle(
                &ql_fixed_income::LongstaffCallableTreasuryPuzzleSpec {
                    strips_replicated_straight_price: 103.5 - rate * 10.0,
                    embedded_call_intrinsic_vol_value: 1.75 + vol * 0.5,
                    strips_illiquidity_premium: 2.05 + credit_bump * 5.0,
                    deliverable_ctd_convenience_value: 0.44,
                    tax_timing_straddle_benefit: 0.30,
                },
            );
        let cjs = ql_credit::evaluate_coval_jurek_stafford_economic_catastrophe_tranche(
            &ql_credit::CovalJurekStaffordCatastropheTrancheSpec {
                physical_expected_loss_bps: 26.0 + credit_bump * 400.0,
                asset_pool_correlation: 0.30,
                crash_state_price_multiplier: 4.4 + credit_bump * 20.0,
                index_put_skew_wedge: 0.080 + vol * 0.05,
                tranche_attachment_point: 0.065,
            },
        );
        let dbg = ql_vol::evaluate_dew_becker_giglio_le_rodriguez_forward_variance_claim(
            &ql_vol::DewBeckerGiglioForwardVarianceSpec {
                spot_variance: 0.034 + vol * 0.02,
                long_run_variance: 0.038,
                realized_variance_shock_price: 1.40 + credit_bump * 5.0,
                forward_variance_news_price: 0.075,
                forward_horizon_months: 3.0,
            },
        );
        let gp = ql_xva::evaluate_garleanu_pedersen_margin_capm_csa_basis(
            &ql_xva::GarleanuPedersenMarginCapmBasisSpec {
                cash_asset_haircut: 0.26,
                csa_derivative_margin: 0.038,
                shadow_funding_cost_bps: 175.0 + credit_bump * 800.0,
                consumption_capm_beta: 0.72,
                market_risk_premium_bps: 500.0,
            },
        );
        let lr = ql_commodities::evaluate_litzenberger_rabinowitz_extraction_option_backwardation(
            &ql_commodities::LitzenbergerRabinowitzExtractionOptionSpec {
                spot_price: 72.0,
                marginal_extraction_cost: 45.0,
                risk_free_rate: rate.max(0.01),
                spot_volatility: 0.31 + vol * 0.1,
                maturity_years: 1.0,
            },
        );
        let bft = ql_fx::evaluate_backus_foresi_telmer_affine_fx_forward_anomaly(
            &ql_fx::BackusForesiTelmerAffineFxSpec {
                domestic_state_z1: 0.030 + rate * 0.1,
                foreign_state_z2: 0.046,
                domestic_kernel_vol_loading: 1.80,
                cross_kernel_vol_loading: 0.40,
                state_volatility_scale: 0.060 + credit_bump,
            },
        );
        let cjm = ql_exotics::evaluate_carr_jarrow_myneni_early_exercise_premium_decomposition(
            &ql_exotics::CarrJarrowMyneniEarlyExerciseSpec {
                spot_price: m.eq_spot.max(10.0),
                strike_price: (m.eq_spot * 1.04).max(12.0),
                risk_free_rate: rate.max(0.01),
                dividend_yield: 0.016,
                volatility: vol,
                maturity_years: 1.0,
            },
        );
        let lp = ql_portfolio::evaluate_lettau_pelger_risk_premium_pca_eigenvalue(
            &ql_portfolio::LettauPelgerRiskPremiumPcaSpec {
                factor_timeseries_variance: 0.016 + vol * 0.01,
                factor_mean_signal_norm_sq: 0.0042,
                rp_pca_penalty_gamma: 9.5 + credit_bump * 20.0,
                noise_eigenvalue_threshold: 0.022,
                aspect_ratio_n_over_t: 0.42,
            },
        );
        let gatheral = ql_portfolio::evaluate_gatheral_power_law_no_dynamic_arbitrage_impact(
            &ql_portfolio::GatheralPowerLawImpactSpec {
                metaorder_volume_fraction: 0.055,
                impact_concavity_delta: 0.53,
                resilience_decay_gamma: 0.50,
                daily_volatility: 0.020 + vol * 0.02,
                execution_horizon_fraction: 0.48,
            },
        );
        let mz = ql_dml::evaluate_mykland_zhang_block_local_spot_volatility_inference(
            &ql_dml::MyklandZhangBlockLocalVolSpec {
                block_spot_variance_mean: 0.036 + vol * 0.02,
                volatility_of_volatility: 0.40,
                block_tick_count_m: 24.0,
                total_sample_size_n: 1480.0,
                volatility_power_p: 2.8,
            },
        );
        let pap = ql_models::evaluate_papanikolaou_two_sector_investment_specific_sdf(
            &ql_models::PapanikolaouTwoSectorIstSdfSpec {
                ist_shock_volatility: 0.064 + credit_bump,
                neutral_productivity_volatility: 0.022,
                risk_aversion_gamma: 8.0 + vol,
                eis_psi: 0.33,
                investment_growth_option_beta: 0.46,
            },
        );
        duffee.observed_zero_yield_bps * 0.01
            + longstaff.callable_treasury_market_price * 0.01
            + cjs.catastrophe_tranche_fair_spread_bps * 0.01
            + dbg.forward_variance_swap_strike * 10.0
            + gp.margin_basis_spread_bps * 0.01
            + lr.equilibrium_futures_price * 0.01
            + bft.conditional_fx_risk_premium_bps * 0.01
            + cjm.american_put_price * 0.1
            + lp.rp_pca_boosted_eigenvalue * 10.0
            + gatheral.expected_implementation_shortfall_bps * 0.01
            + mz.bias_corrected_volatility_power * 10.0
            + pap.value_minus_growth_ist_premium_bps * 0.01
    }

    pub fn duffee_hidden_factor_term_premium_longstaff_callable_treasury_puzzle_coval_jurek_stafford_catastrophe_tranche_dew_becker_giglio_forward_variance_claim_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::duffee_hidden_factor_term_premium_longstaff_callable_treasury_puzzle_coval_jurek_stafford_catastrophe_tranche_dew_becker_giglio_forward_variance_claim_live_metric_from_market)
    }

    pub fn ahn_dittmar_gallant_quadratic_term_structure_dunn_mcconnell_gnma_mbs_prepayment_feldhutter_schaefer_credit_spread_myth_carr_wu_short_maturity_smile_tail_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
        let adg = ql_curves::evaluate_ahn_dittmar_gallant_quadratic_gaussian_term_structure(
            &ql_curves::AhnDittmarGallantQuadraticTermStructureSpec {
                floor_rate_alpha0: 0.011 + rate * 0.1,
                gaussian_state_x1: 0.16 + credit_bump * 2.0,
                gaussian_state_x2: 0.10,
                quadratic_matrix_psi: 0.80,
                mean_reversion_kappa_q: 0.32,
                maturity_years: 5.0,
            },
        );
        let dm = ql_fixed_income::evaluate_dunn_mcconnell_gnma_mbs_rational_prepayment(
            &ql_fixed_income::DunnMcconnellGnmaMbsPrepaymentSpec {
                mortgage_coupon_rate: 0.063,
                current_market_rate: 0.046 + rate * 0.2,
                long_run_rate_mean: 0.050,
                rate_volatility: 0.013 + vol * 0.01,
                mobility_prepayment_hazard: 0.056,
                remaining_maturity_years: 14.0,
            },
        );
        let fs = ql_credit::evaluate_feldhutter_schaefer_heterogeneous_black_cox_credit_spread(
            &ql_credit::FeldhutterSchaeferCreditSpreadSpec {
                mean_leverage_ratio: 0.32 + credit_bump * 2.0,
                mean_asset_volatility: 0.22 + vol * 0.05,
                cross_sectional_dd_dispersion: 0.58,
                asset_sharpe_ratio: 0.26,
                loss_given_default: 0.53,
                maturity_years: 5.0,
            },
        );
        let cw = ql_vol::evaluate_carr_wu_short_maturity_smile_tail_type(
            &ql_vol::CarrWuShortMaturitySmileTailSpec {
                continuous_diffusive_vol: 0.16 + vol * 0.05,
                jump_arrival_intensity: 1.10 + credit_bump * 5.0,
                mean_jump_size: -0.080,
                otm_log_moneyness: 0.09,
                short_maturity_years: 0.04,
            },
        );
        let bo = ql_xva::evaluate_brunnermeier_oehmke_maturity_rat_race_rollover_xva(
            &ql_xva::BrunnermeierOehmkeMaturityRatRaceXvaSpec {
                interim_signal_volatility: 0.24 + vol * 0.05,
                fire_sale_liquidation_discount: 0.30,
                short_term_debt_fraction: 0.62,
                baseline_long_term_spread_bps: 120.0 + credit_bump * 1000.0,
                rollover_fragility_intensity: 0.45,
            },
        );
        let ckt = ql_commodities::evaluate_carlson_khokher_titman_exhaustible_resource_equilibrium(
            &ql_commodities::CarlsonKhokherTitmanResourceSpec {
                demand_state_level: 76.0,
                unit_extraction_cost: 33.0,
                adjustment_cost_convexity: 0.42,
                reserve_depletion_rate: 0.035,
                demand_volatility: 0.26 + vol * 0.05,
            },
        );
        let bd = ql_fx::evaluate_bansal_dahlquist_state_dependent_uip_asymmetry(
            &ql_fx::BansalDahlquistStateDependentUipSpec {
                nominal_rate_differential_bps: 155.0 + rate * 200.0,
                foreign_inflation_rate: 0.022,
                institutional_development_score: 0.80,
                global_dollar_volatility: 0.10 + credit_bump,
                sovereign_risk_spread_bps: 42.0,
            },
        );
        let bdz = ql_exotics::evaluate_beaglehole_dybvig_zhou_extreme_bridge_barrier_option(
            &ql_exotics::BeagleholeDybvigZhouExtremeBridgeSpec {
                start_spot_price: m.eq_spot.max(10.0),
                end_spot_price: (m.eq_spot * 1.05).max(11.0),
                upper_barrier_level: (m.eq_spot * 1.15).max(13.0),
                strike_price: (m.eq_spot * 0.98).max(9.0),
                volatility: vol,
                step_horizon_years: 0.25,
            },
        );
        let ll = ql_portfolio::evaluate_liu_loewenstein_transaction_cost_no_trade_zone_allocation(
            &ql_portfolio::LiuLoewensteinTransactionCostNoTradeSpec {
                equity_excess_return: 0.064,
                return_volatility: 0.17 + vol * 0.05,
                risk_aversion_gamma: 3.3,
                proportional_transaction_cost: 0.011 + credit_bump * 0.1,
                expected_horizon_years: 5.0,
            },
        );
        let as_risk = ql_portfolio::evaluate_aumann_serrano_economic_riskiness_index(
            &ql_portfolio::AumannSerranoEconomicRiskinessSpec {
                expected_payoff_mu: 4.2,
                gaussian_payoff_volatility: 10.5 + vol * 2.0,
                tail_loss_probability: 0.055 + credit_bump,
                tail_loss_severity: 17.0,
            },
        );
        let lm = ql_dml::evaluate_lee_mykland_nonparametric_intraday_jump_test(
            &ql_dml::LeeMyklandIntradayJumpTestSpec {
                observed_abs_log_return: 0.0175 + credit_bump * 0.1,
                local_bipower_mean_product: 0.000013,
                sample_size_n: 1520.0,
                significance_alpha: 0.01,
            },
        );
        let bgn = ql_models::evaluate_berk_green_naik_endogenous_growth_option_sdf(
            &ql_models::BerkGreenNaikGrowthOptionSdfSpec {
                book_to_market_ratio: 0.64,
                interest_rate: rate.max(0.01),
                active_project_systematic_beta: 1.08,
                project_obsolescence_hazard: 0.10,
                pricing_kernel_volatility: 0.23 + vol * 0.05,
            },
        );
        adg.quadratic_zero_yield_bps * 0.01
            + dm.gnma_mbs_fair_price * 0.01
            + fs.heterogeneous_cohort_spread_bps * 0.01
            + cw.short_maturity_implied_vol
            + bo.total_rat_race_xva_spread_bps * 0.01
            + ckt.equilibrium_spot_price * 0.01
            + bd.expected_currency_excess_return_bps * 0.01
            + bdz.bridge_corrected_up_and_out_value * 0.1
            + ll.no_trade_zone_width
            + as_risk.aumann_serrano_riskiness_index * 0.01
            + lm.lee_mykland_l_statistic * 0.1
            + bgn.expected_firm_excess_return_bps * 0.01
    }

    pub fn ahn_dittmar_gallant_quadratic_term_structure_dunn_mcconnell_gnma_mbs_prepayment_feldhutter_schaefer_credit_spread_myth_carr_wu_short_maturity_smile_tail_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::ahn_dittmar_gallant_quadratic_term_structure_dunn_mcconnell_gnma_mbs_prepayment_feldhutter_schaefer_credit_spread_myth_carr_wu_short_maturity_smile_tail_live_metric_from_market)
    }

    pub fn hu_pan_wang_treasury_noise_he_milbradt_endogenous_bond_liquidity_cousin_laurent_local_intensity_cdo_gatheral_jaisson_rosenbaum_rough_vol_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
        let hpw = ql_curves::evaluate_hu_pan_wang_treasury_noise_illiquidity_factor(
            &ql_curves::HuPanWangYieldCurveNoiseConfig {
                rmse_fitting_deviation_bps: 3.2 + credit_bump * 45.0,
                intermediary_leverage_tightness: 1.35 + credit_bump * 6.0,
                seasoned_issue_age_dispersion: 2.4,
                repo_haircut_shock_bps: 18.0 + credit_bump * 120.0,
                noise_beta_sensitivity: 0.85,
            },
        );
        let hm = ql_fixed_income::evaluate_he_milbradt_endogenous_default_liquidity_spiral(
            &ql_fixed_income::HeMilbradtEndogenousBondLiquidityConfig {
                cash_flow_volatility: vol,
                dealer_bargaining_bid_ask_bps: 65.0 + credit_bump * 800.0,
                liquidity_shock_arrival_intensity: 0.45 + credit_bump * 2.0,
                rollover_refinancing_rate: 0.35,
                distance_to_default_ratio: 0.42,
            },
        );
        let cl = ql_credit::evaluate_cousin_laurent_local_intensity_cdo_tranche(
            &ql_credit::CousinLaurentLocalIntensityCdoConfig {
                base_portfolio_hazard_rate: 0.022 + credit_bump * 0.5,
                contagion_convexity_slope: 0.38 + credit_bump * 1.5,
                attachment_point: 0.03,
                detachment_point: 0.07,
                recovery_rate: 0.40,
            },
        );
        let gjr = ql_vol::evaluate_gatheral_jaisson_rosenbaum_rough_volatility_scaling(
            &ql_vol::GatheralJaissonRosenbaumRoughVolConfig {
                hurst_exponent: 0.12,
                vol_of_vol_nu: 0.32 + credit_bump * 1.2,
                spot_instantaneous_vol: vol,
                spot_vol_correlation_rho: -0.72,
                time_to_maturity: 0.25,
            },
        );
        let ekpq = ql_xva::evaluate_el_karoui_peng_quenez_asymmetric_rate_bsde_xva(
            &ql_xva::ElKarouiPengQuenezNonlinearBsdeFundingConfig {
                uncollateralized_borrowing_rate: rate + 0.018,
                lending_placement_rate: rate + 0.002,
                net_cash_account_balance: -0.65 - credit_bump * 2.0,
                hedging_portfolio_volatility_z: vol,
                ambiguity_aversion_kappa: 0.28,
            },
        );
        let gn = ql_commodities::evaluate_geman_nguyen_scarcity_forward_curve_dynamics(
            &ql_commodities::GemanNguyenInventoryForwardCurveConfig {
                spot_price: 12.4 + credit_bump * 10.0,
                reconstructed_world_inventory: 0.16,
                scarcity_elasticity_gamma: 0.42,
                seasonal_harvest_amplitude: 0.065,
                maturity_years: 0.75,
            },
        );
        let bp = ql_fx::evaluate_bakshi_panayotov_dynamic_fx_carry_predictability(
            &ql_fx::BakshiPanayotovCarryPredictabilityConfig {
                average_forward_discount_bps: 285.0 + credit_bump * 500.0,
                commodity_index_growth: 0.042,
                global_fx_volatility_change: -0.015 + credit_bump * 0.5,
                global_equity_liquidity_beta: 0.68,
                crash_protection_strike_otm: 0.05,
            },
        );
        let vecer = ql_exotics::evaluate_vecer_tradable_account_asian_option(
            &ql_exotics::VecerUnifiedAsianPdeConfig {
                spot_price: m.eq_spot.max(92.0),
                fixed_strike: (m.eq_spot * 0.98).max(90.0),
                volatility: vol,
                risk_free_rate: rate.max(0.01),
                maturity_years: 1.0,
            },
        );
        let cdt = ql_portfolio::evaluate_clarke_de_silva_thorley_analytic_min_variance(
            &ql_portfolio::ClarkeDeSilvaThorleyMinVarianceConfig {
                market_factor_volatility: vol,
                asset_market_beta: 0.72,
                cross_sectional_beta_threshold: 0.95,
                idiosyncratic_volatility: 0.21,
                average_idiosyncratic_variance: 0.045,
            },
        );
        let bhr = ql_portfolio::evaluate_brogaard_hendershott_riordan_hft_price_discovery(
            &ql_portfolio::BrogaardHendershottRiordanHftDiscoveryConfig {
                hft_aggressive_order_imbalance: 1.45 + credit_bump * 8.0,
                hft_passive_limit_imbalance: -0.85,
                permanent_information_beta_bps: 3.8,
                transitory_pricing_error_bps: 4.5,
                adverse_selection_passive_cost_bps: 2.1,
            },
        );
        let cpv = ql_dml::evaluate_christensen_podolskij_vetter_hy_preaveraged_cov(
            &ql_dml::ChristensenPodolskijVetterModulatedPreaverageConfig {
                raw_preaveraged_hayashi_yoshida_cov: 0.00042 + credit_bump * 0.002,
                microstructure_noise_cross_cov: 0.000035,
                preaveraging_bandwidth_theta: 0.85,
                refresh_time_sample_fraction: 0.64,
                asset_volatilities_product: 0.00068,
            },
        );
        let ksw = ql_models::evaluate_kuehn_simutin_wang_labor_search_tightness_sdf(
            &ql_models::KuehnSimutinWangLaborSearchCapmConfig {
                vacancy_to_unemployment_tightness: 0.78 + credit_bump * 3.0,
                matching_efficiency_shock: 0.035,
                firm_hiring_replacement_intensity: 0.62,
                market_factor_beta: 1.05,
                vacancy_posting_cost_ratio: 0.18,
            },
        );
        hpw.noise_risk_premium_bps * 0.02
            + hm.total_corporate_yield_spread_bps * 0.01
            + cl.tranche_par_spread_bps * 0.005
            + gjr.rough_forward_variance_level
            + ekpq.nonlinear_bsde_total_xva_bps * 0.005
            + gn.equilibrium_futures_price * 0.1
            + bp.dynamic_hedged_carry_sharpe
            + vecer.vecer_pde_asian_call_price * 0.2
            + cdt.optimal_min_variance_weight
            + bhr.net_hft_trading_revenue_bps * 0.1
            + cpv.epps_corrected_correlation
            + ksw.expected_equity_excess_return_bps * 0.01
    }

    pub fn hu_pan_wang_treasury_noise_he_milbradt_endogenous_bond_liquidity_cousin_laurent_local_intensity_cdo_gatheral_jaisson_rosenbaum_rough_vol_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::hu_pan_wang_treasury_noise_he_milbradt_endogenous_bond_liquidity_cousin_laurent_local_intensity_cdo_gatheral_jaisson_rosenbaum_rough_vol_live_metric_from_market)
    }

    pub fn schrimpf_sushko_rfr_credit_spread_acharya_carpenter_hostile_call_bond_burtschell_gregory_laurent_random_recovery_cdo_filipovic_gourier_mancini_quadratic_varswap_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
        let ss = ql_curves::evaluate_schrimpf_sushko_rfr_term_credit_sensitive_spread(
            &ql_curves::SchrimpfSushkoRfrCreditBasisSpec {
                overnight_rfr_rate: rate.max(0.01),
                bank_wholesale_funding_spread_bps: 28.0 + credit_bump * 800.0,
                treasury_collateral_scarcity_bps: 9.5 + credit_bump * 300.0,
                expected_policy_rate_slope_bps: 35.0,
                benchmark_tenor_years: 0.25,
            },
        );
        let ac = ql_fixed_income::evaluate_acharya_carpenter_hostile_call_default_bond(
            &ql_fixed_income::AcharyaCarpenterCallableDefaultBondSpec {
                straight_default_free_bond_value: 102.0 - credit_bump * 60.0,
                call_strike_price: 104.0,
                firm_solvency_ratio: (1.45 - credit_bump * 8.0).max(0.75),
                interest_rate_volatility: 0.012 + credit_bump * 0.4,
                firm_asset_volatility: vol,
            },
        );
        let bgl = ql_credit::evaluate_burtschell_gregory_laurent_random_recovery_cdo(
            &ql_credit::BurtschellGregoryLaurentRandomRecoveryCdoSpec {
                portfolio_default_probability: 0.052 + credit_bump * 1.5,
                baseline_loss_given_default: 0.60,
                factor_default_correlation_rho: 0.34 + credit_bump * 2.0,
                recovery_mark_down_sensitivity: 0.42 + credit_bump * 4.0,
                senior_tranche_attachment: 0.12,
            },
        );
        let fgm = ql_vol::evaluate_filipovic_gourier_mancini_quadratic_variance_swap(
            &ql_vol::FilipovicGourierManciniQuadraticVarSwapSpec {
                latent_ou_state_x: 0.35 + credit_bump * 4.0,
                quadratic_intercept_c0: 0.015,
                quadratic_curvature_c2: 0.18,
                risk_neutral_reversion_kappa: 2.4,
                state_diffusion_sigma: 0.65 + credit_bump * 3.0,
            },
        );
        let ks = ql_xva::evaluate_kenyon_stamm_double_collateral_funding_xva(
            &ql_xva::KenyonStammDoubleCollateralXvaSpec {
                uncollateralized_epe: 0.055 + credit_bump,
                csa_collateral_coverage_fraction: 0.65,
                counterparty_credit_spread_bps: 145.0 + credit_bump * 1200.0,
                treasury_funding_spread_bps: 65.0 + credit_bump * 500.0,
                collateral_ctd_spread_bps: 14.0,
            },
        );
        let ckn = ql_commodities::evaluate_chiarella_kang_nikitopoulos_hump_oil_futures_vol(
            &ql_commodities::ChiarellaKangNikitopoulosHumpVolSpec {
                short_spot_volatility_sigma0: 0.32 + credit_bump * 2.0,
                hump_amplitude_sigma1: 0.28 + credit_bump * 1.5,
                long_run_volatility_floor: 0.18,
                reversion_decay_kappa: 1.25,
                futures_maturity_years: 0.65,
            },
        );
        let rs_fx = ql_fx::evaluate_ranaldo_soderlind_safe_haven_currency_hedging(
            &ql_fx::RanaldoSoderlindSafeHavenFxSpec {
                global_equity_drawdown_shock: 0.045 + credit_bump * 2.0,
                fx_volatility_surge_shock: 0.038 + credit_bump * 1.5,
                safe_haven_crisis_beta: 1.35,
                safe_haven_funding_carry_bps: -185.0,
                tail_hedge_valuation_multiplier: 2.6,
            },
        );
        let sepp = ql_exotics::evaluate_sepp_double_exponential_jump_barrier(
            &ql_exotics::SeppDoubleExponentialJumpBarrierSpec {
                log_corridor_width: 0.36,
                diffusive_volatility: vol,
                jump_arrival_intensity: 0.85 + credit_bump * 8.0,
                exponential_jump_decay_eta: 8.5,
                option_maturity_years: 0.50,
            },
        );
        let nm = ql_portfolio::evaluate_novy_marx_gross_profitability_value_hedge(
            &ql_portfolio::NovyMarxGrossProfitabilitySpec {
                gross_profits_to_assets: 0.34,
                book_to_market_ratio: 0.72 + credit_bump * 2.0,
                profitability_value_correlation: -0.36,
                standalone_factor_volatility: 0.11 + credit_bump * 0.5,
                asset_turnover_efficiency: 1.18,
            },
        );
        let rosu = ql_portfolio::evaluate_rosu_dynamic_waiting_cost_limit_order_book(
            &ql_portfolio::RosuDynamicLimitOrderBookSpec {
                limit_trader_arrival_rate: 6.2,
                market_order_arrival_rate: 2.8 + credit_bump * 15.0,
                waiting_cost_rate_bps: 0.42 + credit_bump * 4.0,
                book_liquidity_depth_n: 5.0,
                fundamental_volatility_intensity: 1.25,
            },
        );
        let mr = ql_dml::evaluate_mancini_reno_threshold_jump_drift(
            &ql_dml::ManciniRenoThresholdJumpDriftSpec {
                state_rate_level_x: rate.max(0.05),
                stationary_mean_level: 0.042,
                raw_quadratic_variation: 0.00028 + credit_bump * 0.003,
                extreme_increment_squared: 0.00011,
                jump_truncation_threshold: 0.000075,
            },
        );
        let kpss = ql_models::evaluate_kogan_papanikolaou_seru_stoffman_patent_innovation_sdf(
            &ql_models::KoganPapanikolaouSeruStoffmanPatentSdfConfig {
                own_patent_innovation_intensity: 0.14,
                rival_patent_creative_destruction: 0.19 + credit_bump * 2.0,
                creative_destruction_erosion_theta: 0.58,
                aggregate_innovation_volatility: 0.12 + credit_bump,
                displacement_sdf_risk_price: 2.8,
            },
        );
        ss.wholesale_term_benchmark_rate_bps * 0.005
            + ac.callable_defaultable_bond_price * 0.02
            + bgl.senior_tranche_expected_loss_bps * 0.01
            + fgm.fair_quadratic_variance_swap_rate * 5.0
            + ks.net_double_collateral_xva_bps * 0.05
            + ckn.integrated_black_option_volatility
            + rs_fx.net_safe_haven_excess_return_bps * 0.005
            + sepp.double_barrier_knockout_price * 0.2
            + nm.combined_quality_value_sharpe_ratio
            + rosu.equilibrium_bid_ask_spread_bps * 0.2
            + mr.nonlinear_mean_reversion_drift_bps * 0.01
            + kpss.patent_innovation_equity_premium_bps * 0.002
    }

    pub fn schrimpf_sushko_rfr_credit_spread_acharya_carpenter_hostile_call_bond_burtschell_gregory_laurent_random_recovery_cdo_filipovic_gourier_mancini_quadratic_varswap_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::schrimpf_sushko_rfr_credit_spread_acharya_carpenter_hostile_call_bond_burtschell_gregory_laurent_random_recovery_cdo_filipovic_gourier_mancini_quadratic_varswap_live_metric_from_market)
    }

    pub fn corradin_maddaloni_special_repo_scarcity_brennan_kraus_volatility_signaling_convertible_cousin_jeanblanc_laurent_markovian_contagion_cdo_kallsen_muhle_karbe_voss_affine_variance_option_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
        let cm = ql_curves::evaluate_corradin_maddaloni_special_repo_scarcity_basis(
            &ql_curves::CorradinMaddaloniSpecialRepoSpec {
                general_collateral_repo_rate_bps: rate.max(0.01) * 10_000.0,
                central_bank_qe_holding_share: 0.34 + credit_bump * 3.0,
                dealer_short_covering_intensity: 0.28 + credit_bump * 4.0,
                fail_to_deliver_penalty_bps: 250.0,
                securities_lending_fee_cap_bps: 85.0,
            },
        );
        let bk = ql_fixed_income::evaluate_brennan_kraus_volatility_signaling_convertible(
            &ql_fixed_income::BrennanKrausSignalingConvertibleSpec {
                true_firm_asset_volatility: vol,
                market_prior_volatility: 0.24,
                straight_debt_face_value: 82.0,
                conversion_dilution_fraction: 0.26 + credit_bump * 2.0,
                risk_free_discount_factor: (-rate * 3.0).exp(),
            },
        );
        let cjl = ql_credit::evaluate_cousin_jeanblanc_laurent_markovian_contagion_cdo(
            &ql_credit::CousinJeanblancLaurentMarkovianCdoSpec {
                baseline_default_intensity: 0.018 + credit_bump * 0.8,
                contagion_amplification_beta: 0.36 + credit_bump * 3.0,
                realized_default_fraction: 0.045 + credit_bump * 1.2,
                tranche_attachment_point: 0.07,
                index_cds_spread_sensitivity: 0.28,
            },
        );
        let kmkv = ql_vol::evaluate_kallsen_muhle_karbe_voss_affine_variance_option(
            &ql_vol::KallsenMuhleKarbeVossVarianceOptionSpec {
                initial_instantaneous_variance: vol * vol,
                long_run_mean_variance: 0.048 + credit_bump * 0.5,
                vol_of_variance_eta: 0.44 + credit_bump * 2.0,
                jump_quartic_cumulant_k4: 0.0035 + credit_bump * 0.05,
                variance_option_strike: 0.044,
            },
        );
        let mp = ql_xva::evaluate_morini_prampolini_risky_funding_dva_liquidity(
            &ql_xva::MoriniPrampoliniRiskyFundingSpec {
                positive_asset_exposure: 0.058 + credit_bump,
                negative_liability_exposure: 0.046,
                bank_default_intensity_bps: 95.0 + credit_bump * 900.0,
                bank_funding_liquidity_basis_bps: 38.0 + credit_bump * 450.0,
                bank_recovery_rate: 0.40,
            },
        );
        let bc = ql_commodities::evaluate_bessembinder_chan_macro_hedging_futures_premium(
            &ql_commodities::BessembinderChanFuturesPremiumSpec {
                treasury_bill_yield: rate.max(0.01),
                junk_bond_default_spread: 0.018 + credit_bump * 0.8,
                aggregate_dividend_yield: 0.026 + credit_bump * 0.3,
                commercial_net_short_hedging: 0.24 + credit_bump * 2.0,
                macro_default_spread_beta: 1.35,
            },
        );
        let im = ql_fx::evaluate_itskhoki_mukhin_financial_shock_fx_disconnect(
            &ql_fx::ItskhokiMukhinFxDisconnectSpec {
                noise_trader_currency_demand_shock: 0.045 + credit_bump * 1.5,
                intermediary_risk_bearing_friction: 0.28 + credit_bump * 2.0,
                trade_openness_gamma: 0.12,
                financial_shock_persistence_rho: 0.88,
                interest_rate_differential: 0.015,
            },
        );
        let gm = ql_exotics::evaluate_gobet_menozzi_stopped_diffusion_boundary_shift(
            &ql_exotics::GobetMenozziBoundaryShiftSpec {
                continuous_barrier_option_price: 7.45 + credit_bump * 25.0,
                boundary_normal_volatility: vol,
                monitoring_time_step_dt: 0.004,
                boundary_normal_gradient: 1.65,
                boundary_local_drift_curvature: 0.08,
            },
        );
        let dhs = ql_portfolio::evaluate_daniel_hirshleifer_sun_behavioral_pead_fin_factors(
            &ql_portfolio::DanielHirshleiferSunBehavioralSpec {
                market_beta: 1.02,
                pead_inattention_beta: 0.45 + credit_bump * 3.0,
                fin_overconfidence_beta: 0.58 + credit_bump * 4.0,
                earnings_surprise_premia: 0.062,
                financing_mispricing_premia: 0.078,
            },
        );
        let gpr = ql_portfolio::evaluate_goettler_parlour_rajan_dynamic_limit_order_market(
            &ql_portfolio::GoettlerParlourRajanDynamicLobSpec {
                trader_private_valuation_gain_bps: 16.0,
                fundamental_innovation_volatility_bps: 8.5 + credit_bump * 120.0,
                quoted_spread_width_bps: 11.0 + credit_bump * 80.0,
                best_quote_queue_depth: 4.2,
                arrival_discount_factor: 0.92,
            },
        );
        let flm = ql_dml::evaluate_fan_liao_mincheva_poet_threshold_factor_cov(
            &ql_dml::FanLiaoMinchevaPoetCovSpec {
                spiked_factor_eigenvalue: 0.42 + credit_bump * 2.5,
                idiosyncratic_diagonal_variance: 0.028 + credit_bump * 0.4,
                off_diagonal_residual_cov: 0.0085,
                poet_convergence_rate_omega: 0.095,
                adaptive_threshold_constant: 0.55,
            },
        );
        let lvn = ql_models::evaluate_lustig_van_nieuwerburgh_housing_collateral_sdf(
            &ql_models::LustigVanNieuwerburghHousingSdfConfig {
                housing_collateral_ratio_my: (0.34 - credit_bump * 4.0).max(0.12),
                aggregate_consumption_volatility: 0.018 + credit_bump * 0.3,
                idiosyncratic_income_dispersion: 0.14 + credit_bump * 1.2,
                household_risk_aversion: 7.5,
                housing_expenditure_share: 0.22,
            },
        );
        cm.implied_special_repo_rate_bps * 0.005
            + bk.separating_convertible_bond_price * 0.02
            + cjl.fair_contagion_tranche_spread_bps * 0.01
            + kmkv.variance_call_option_price * 0.5
            + mp.net_risky_funding_adjustment_bps * 0.05
            + bc.forecasted_futures_excess_return_bps * 0.003
            + im.equilibrium_real_exchange_rate_shift * 2.0
            + gm.discrete_stopped_diffusion_price * 0.2
            + dhs.total_dhs_expected_excess_return_bps * 0.002
            + gpr.limit_vs_market_order_surplus_bps * 0.1
            + flm.relative_covariance_loss_bound * 5.0
            + lvn.conditional_equity_risk_premium_bps * 0.002
    }

    pub fn corradin_maddaloni_special_repo_scarcity_brennan_kraus_volatility_signaling_convertible_cousin_jeanblanc_laurent_markovian_contagion_cdo_kallsen_muhle_karbe_voss_affine_variance_option_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::corradin_maddaloni_special_repo_scarcity_brennan_kraus_volatility_signaling_convertible_cousin_jeanblanc_laurent_markovian_contagion_cdo_kallsen_muhle_karbe_voss_affine_variance_option_live_metric_from_market)
    }

    pub fn taylor_williams_black_swan_libor_ois_basis_constantinides_warrant_convertible_dilution_brigo_pallavicini_torresetti_gpl_cdo_javaheri_wilmott_haug_garch_volswap_convexity_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
        let tw = ql_curves::evaluate_taylor_williams_black_swan_libor_ois_basis(
            &ql_curves::TaylorWilliamsLiborOisBasisSpec {
                bank_panel_cds_spread_bps: 142.0 + credit_bump * 1500.0,
                libor_minus_repo_spread_bps: 88.0 + credit_bump * 900.0,
                taf_auction_liquidity_ratio: 0.35,
                ois_expectations_dispersion_bps: 18.0 + credit_bump * 200.0,
                term_maturity_years: 0.25,
            },
        );
        let con = ql_fixed_income::evaluate_constantinides_warrant_convertible_dilution(
            &ql_fixed_income::ConstantinidesConvertibleDilutionSpec {
                pre_conversion_firm_value_per_share: 112.0 - credit_bump * 120.0,
                conversion_strike_per_share: 95.0,
                equity_dilution_fraction_q: 0.24,
                common_dividend_yield: 0.035 + credit_bump * 0.2,
                competitive_holder_dispersion: 0.80,
            },
        );
        let bpt = ql_credit::evaluate_brigo_pallavicini_torresetti_gpl_cdo(
            &ql_credit::BrigoPallaviciniTorresettiGplCdoSpec {
                idiosyncratic_poisson_intensity: 0.012 + credit_bump * 0.4,
                sector_cluster_poisson_intensity: 0.0045 + credit_bump * 0.2,
                systemic_armageddon_intensity: 0.0012 + credit_bump * 0.08,
                portfolio_loss_given_default: 0.60,
                senior_tranche_attachment: 0.15,
            },
        );
        let jwh = ql_vol::evaluate_javaheri_wilmott_haug_garch_volswap_convexity(
            &ql_vol::JavaheriWilmottHaugGarchVolSwapSpec {
                spot_instantaneous_variance: vol * vol,
                long_run_equilibrium_variance: 0.048 + credit_bump * 0.3,
                variance_reversion_speed_kappa: 2.4,
                garch_proportional_vol_of_var_xi: 0.85 + credit_bump * 4.0,
                swap_maturity_years: 1.0,
            },
        );
        let aa = ql_xva::evaluate_albanese_andersen_fva_shareholder_wealth_transfer(
            &ql_xva::AlbaneseAndersenFvaWealthTransferSpec {
                expected_funding_borrowing_exposure: 65.0 + credit_bump * 400.0,
                expected_funding_lending_exposure: 40.0,
                bank_unsecured_credit_spread_bps: 115.0 + credit_bump * 1000.0,
                treasury_liquidity_buffer_spread_bps: 28.0 + credit_bump * 200.0,
                effective_portfolio_duration: 4.2,
            },
        );
        let drnv = ql_commodities::evaluate_de_roon_nijman_veld_cross_hedging_futures_premium(
            &ql_commodities::DeRoonNijmanVeldCrossHedgingSpec {
                own_commodity_hedging_pressure: 0.28 + credit_bump * 3.0,
                cross_commodity_hedging_pressure: 0.22 + credit_bump * 2.0,
                systematic_market_beta: 0.18,
                own_variance_risk_aversion_product: 0.16,
                cross_covariance_risk_aversion_product: 0.095,
            },
        );
        let abdv = ql_fx::evaluate_andersen_bollerslev_diebold_vega_macro_fx_jump(
            &ql_fx::AndersenBollerslevDieboldVegaFxSpec {
                standardized_macro_news_surprise: 1.65 + credit_bump * 12.0,
                conditional_mean_jump_beta_bps: 38.0,
                bad_times_uncertainty_regime: 0.45 + credit_bump * 5.0,
                pre_announcement_fx_vol_bps: 24.0 + credit_bump * 150.0,
                post_announcement_vol_decay: 0.68,
            },
        );
        let rit = ql_exotics::evaluate_ritchken_stretched_trinomial_barrier(
            &ql_exotics::RitchkenStretchedTrinomialBarrierSpec {
                log_distance_to_barrier: 0.16,
                underlying_volatility_sigma: vol,
                option_maturity_years: 0.50,
                trinomial_step_count: 80.0,
                vanilla_european_value: 8.60,
            },
        );
        let nmv = ql_portfolio::evaluate_novy_marx_velikov_anomaly_turnover_shrinkage(
            &ql_portfolio::NovyMarxVelikovAnomalyTurnoverSpec {
                gross_anomaly_alpha_bps: 68.0 + rate * 100.0,
                monthly_one_way_turnover: 0.34,
                effective_trading_spread_bps: 95.0 + credit_bump * 600.0,
                banding_mitigation_width: 0.25,
                signal_persistence_rho: 0.78,
            },
        );
        let bgpw = ql_portfolio::evaluate_bouchaud_gefen_potters_wyart_propagator_impact(
            &ql_portfolio::BouchaudGefenPottersWyartPropagatorSpec {
                order_sign_correlation_gamma: 0.46,
                bare_single_trade_impact_bps: 4.2 + credit_bump * 40.0,
                metaorder_trade_count: 120.0,
                market_maker_relaxation_kappa: 0.18,
                market_maker_spread_bps: 3.5 + credit_bump * 30.0,
            },
        );
        let abh = ql_dml::evaluate_andersen_bollerslev_huang_continuous_jump_har(
            &ql_dml::AndersenBollerslevHuangHarCjSpec {
                daily_continuous_variation_ct: 0.032 + credit_bump * 0.4,
                weekly_continuous_variation_cw: 0.036,
                monthly_continuous_variation_cm: 0.041,
                daily_realized_jump_variation_jt: 0.0085 + credit_bump * 0.2,
                jump_hazard_persistence_theta: 0.28,
            },
        );
        let jer = ql_models::evaluate_jermann_habit_capital_adjustment_cost_sdf(
            &ql_models::JermannHabitCapitalAdjustmentSdfConfig {
                habit_persistence_parameter_b: 0.82 + credit_bump,
                capital_adjustment_curvature: 4.35 + credit_bump * 20.0,
                productivity_shock_volatility: 0.018 + credit_bump * 0.2,
                utility_curvature_tau: 5.0,
                financial_leverage_multiplier: 1.65,
            },
        );
        tw.equilibrium_libor_ois_spread_bps * 0.01
            + con.equilibrium_conversion_option_value * 0.05
            + bpt.senior_tranche_par_spread_bps * 0.05
            + jwh.fair_volatility_swap_strike * 5.0
            + aa.symmetrical_accounting_fva * 0.2
            + drnv.total_futures_risk_premium_bps * 0.005
            + abdv.total_announcement_window_vol_bps * 0.02
            + rit.stretched_trinomial_barrier_price * 0.1
            + nmv.banded_net_anomaly_alpha_bps * 0.02
            + bgpw.cumulative_metaorder_impact_bps * 0.02
            + abh.forecasted_annualized_vol_pct * 0.05
            + jer.production_habit_equity_premium_bps * 0.002
    }

    pub fn taylor_williams_black_swan_libor_ois_basis_constantinides_warrant_convertible_dilution_brigo_pallavicini_torresetti_gpl_cdo_javaheri_wilmott_haug_garch_volswap_convexity_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::taylor_williams_black_swan_libor_ois_basis_constantinides_warrant_convertible_dilution_brigo_pallavicini_torresetti_gpl_cdo_javaheri_wilmott_haug_garch_volswap_convexity_live_metric_from_market)
    }

    pub fn mcandrews_sarkar_wang_taf_interbank_basis_dunn_spatt_due_on_sale_prepayment_penalty_ericsson_reneby_barrier_corporate_security_friz_gerhold_gulisashvili_sturm_refined_wing_smile_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
        let msw = ql_curves::evaluate_mcandrews_sarkar_wang_taf_interbank_basis(
            &ql_curves::McAndrewsSarkarWangTafBasisSpec {
                interbank_cds_spread_bps: 95.0 + credit_bump * 1200.0,
                funding_hoarding_intensity: 0.65 + credit_bump * 8.0,
                taf_allotment_fraction: 0.42,
                auction_participation_elasticity: 0.78,
                ois_rate_volatility_bps: 38.0 + credit_bump * 300.0,
            },
        );
        let ds = ql_fixed_income::evaluate_dunn_spatt_due_on_sale_prepayment_penalty(
            &ql_fixed_income::DunnSpattMortgageContractingSpec {
                frictionless_par_coupon: 0.068 + credit_bump * 0.5,
                prepayment_penalty_fraction: 0.025,
                borrower_mobility_hazard: 0.11,
                due_on_sale_strictness: 0.85,
                rate_volatility: 0.014 + credit_bump * 0.2,
            },
        );
        let er = ql_credit::evaluate_ericsson_reneby_barrier_corporate_security(
            &ql_credit::EricssonRenebyCorporateSecuritySpec {
                firm_asset_value: 100.0 - credit_bump * 150.0,
                default_barrier_value: 58.0,
                asset_volatility: vol,
                risk_free_rate: rate,
                debt_maturity_years: 5.0,
            },
        );
        let fggs = ql_vol::evaluate_friz_gerhold_gulisashvili_sturm_refined_wing_smile(
            &ql_vol::FrizGerholdGulisashviliSturmWingSpec {
                wing_log_moneyness: 0.45,
                critical_moment_exponent: 4.8 - credit_bump * 10.0,
                vol_of_vol: 0.52 + credit_bump * 3.0,
                spot_vol_correlation: -0.68,
                maturity_years: 1.0,
            },
        );
        let bci = ql_xva::evaluate_bielecki_cialenco_iyigunler_collateralized_cds_wwr(
            &ql_xva::BieleckiCialencoIyigunlerCdsWwrSpec {
                reference_default_intensity: 0.022 + credit_bump * 0.5,
                counterparty_default_intensity: 0.015 + credit_bump * 0.4,
                contagion_intensity_multiplier: 3.4 + credit_bump * 20.0,
                collateralization_fraction: 0.75,
                cure_period_years: 0.04,
            },
        );
        let pil = ql_commodities::evaluate_pilipovic_two_factor_energy_forward(
            &ql_commodities::PilipovicTwoFactorEnergySpec {
                spot_price: 68.0 + credit_bump * 200.0,
                equilibrium_long_term_price: 62.0,
                spot_mean_reversion_speed: 2.6,
                risk_neutral_equilibrium_drift: 0.025,
                spot_volatility: 0.44 + credit_bump * 2.0,
            },
        );
        let lv = ql_fx::evaluate_lustig_verdelhan_consumption_currency_carry(
            &ql_fx::LustigVerdelhanConsumptionCarrySpec {
                nondurable_consumption_beta: 1.15 + credit_bump * 8.0,
                durable_consumption_beta: 1.65 + credit_bump * 10.0,
                market_return_beta: 0.42,
                consumption_growth_volatility: 0.015 + credit_bump * 0.2,
                effective_risk_aversion: 52.0,
            },
        );
        let bt = ql_exotics::evaluate_boyle_tian_equity_indexed_annuity_cliquet(
            &ql_exotics::BoyleTianEquityIndexedAnnuitySpec {
                risk_free_rate: rate,
                guaranteed_floor_rate: 0.015,
                index_volatility: vol,
                annual_cap_rate: 0.11,
                reset_periods_years: 7.0,
            },
        );
        let fs = ql_portfolio::evaluate_frost_savarino_empirical_bayes_portfolio(
            &ql_portfolio::FrostSavarinoEmpiricalBayesSpec {
                sample_asset_mean: 0.095 + credit_bump,
                grand_mean_prior: 0.062,
                sample_pairwise_correlation: 0.58 + credit_bump * 4.0,
                average_correlation_prior: 0.36,
                sample_months: 60.0,
            },
        );
        let hms = ql_portfolio::evaluate_hollifield_miller_sandas_limit_order_tradeoff(
            &ql_portfolio::HollifieldMillerSandasLobSpec {
                quote_distance_ticks: 2.0,
                execution_probability: 0.48,
                conditional_pick_off_loss_ticks: 0.85 + credit_bump * 10.0,
                market_order_half_spread_ticks: 1.50 + credit_bump * 12.0,
                trader_private_valuation_ticks: 2.40,
            },
        );
        let mg = ql_dml::evaluate_mancini_gobbi_threshold_cojump_covariation(
            &ql_dml::ManciniGobbiThresholdCovSpec {
                raw_realized_covariation: 0.00032 + credit_bump * 0.004,
                truncated_continuous_covariation: 0.00021,
                truncated_variance_asset_1: 0.00028,
                truncated_variance_asset_2: 0.00025,
                threshold_power_exponent: 0.47,
            },
        );
        let tal = ql_models::evaluate_tallarini_risk_sensitive_rbc_sdf(
            &ql_models::TallariniRiskSensitiveRbcSdfConfig {
                risk_aversion_coefficient: 45.0 + credit_bump * 300.0,
                subjective_discount_factor: 0.992,
                productivity_volatility: 0.014 + credit_bump * 0.15,
                capital_share: 0.34,
                productivity_persistence: 0.95,
            },
        );
        msw.equilibrium_libor_ois_basis_bps * 0.01
            + ds.optimal_refinancing_threshold_bps * 0.02
            + er.credit_yield_spread_bps * 0.01
            + fggs.refined_wing_implied_vol * 2.0
            + bci.wwr_collateralized_cva_bps * 0.05
            + pil.pilipovic_forward_price * 0.02
            + lv.predicted_carry_excess_return_pct * 0.2
            + bt.fair_participation_rate * 1.5
            + fs.empirical_bayes_portfolio_weight * 0.8
            + hms.indifference_valuation_threshold_ticks * 0.3
            + mg.continuous_brownian_correlation * 2.0
            + tal.hansen_jagannathan_sharpe_ratio * 1.2
    }

    pub fn mcandrews_sarkar_wang_taf_interbank_basis_dunn_spatt_due_on_sale_prepayment_penalty_ericsson_reneby_barrier_corporate_security_friz_gerhold_gulisashvili_sturm_refined_wing_smile_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::mcandrews_sarkar_wang_taf_interbank_basis_dunn_spatt_due_on_sale_prepayment_penalty_ericsson_reneby_barrier_corporate_security_friz_gerhold_gulisashvili_sturm_refined_wing_smile_live_metric_from_market)
    }

    pub fn gyntelberg_wooldridge_trimmed_interbank_fixing_lewis_convertible_forcing_call_dilution_okane_livesey_base_correlation_tranche_benaim_friz_regular_variation_smile_wing_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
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
        self.eval_live_metric(Self::gyntelberg_wooldridge_trimmed_interbank_fixing_lewis_convertible_forcing_call_dilution_okane_livesey_base_correlation_tranche_benaim_friz_regular_variation_smile_wing_live_metric_from_market)
    }

    pub fn schwarz_mind_the_gap_liquidity_credit_spread_chakraborty_yilmaz_adverse_selection_convertible_frey_backhaus_interacting_intensity_cdo_de_marco_hillairet_jacquier_atom_zero_smile_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
        let sch = ql_curves::evaluate_schwarz_mind_the_gap_liquidity_credit_spread(
            &ql_curves::SchwarzMindTheGapSpreadSpec {
                agency_sovereign_liquidity_bps: 34.0 + credit_bump * 600.0,
                interbank_order_book_spread_bps: 18.0 + credit_bump * 400.0,
                bank_tier_credit_differential_bps: 52.0 + credit_bump * 900.0,
                tenor_years: 0.50,
                liquidity_amplification_beta: 1.28,
            },
        );
        let cy = ql_fixed_income::evaluate_chakraborty_yilmaz_adverse_selection_convertible(
            &ql_fixed_income::ChakrabortyYilmazConvertibleSpec {
                conversion_equity_value: 124.0 - credit_bump * 200.0,
                contractual_call_price: 104.0,
                information_asymmetry_dispersion: 0.28 + credit_bump * 3.0,
                financial_distress_cost: 18.0 + credit_bump * 150.0,
                call_protection_horizon_years: 1.5,
            },
        );
        let fb = ql_credit::evaluate_frey_backhaus_interacting_intensity_cdo(
            &ql_credit::FreyBackhausInteractingCdoSpec {
                baseline_default_intensity: 0.018 + credit_bump * 0.6,
                contagion_interaction_alpha: 0.24 + credit_bump * 2.0,
                current_default_fraction: 0.04,
                tranche_attachment_point: 0.07,
                loss_given_default: 0.60,
            },
        );
        let dmhj = ql_vol::evaluate_de_marco_hillairet_jacquier_atom_zero_smile(
            &ql_vol::DeMarcoHillairetJacquierAtomSmileSpec {
                atom_at_zero_probability: 0.025 + credit_bump * 0.5,
                negative_log_moneyness_depth: 0.55,
                continuous_tail_density_exponent: 2.4,
                maturity_years: 1.0,
                diffusive_atm_volatility: vol,
            },
        );
        let cast = ql_xva::evaluate_castagna_asymmetric_funding_liquidity_value(
            &ql_xva::CastagnaFundingLiquidityXvaSpec {
                expected_positive_funding_bps: 420.0 + credit_bump * 2500.0,
                expected_negative_funding_bps: 310.0,
                bank_pure_funding_liquidity_bps: 46.0 + credit_bump * 600.0,
                bank_own_cds_spread_bps: 88.0 + credit_bump * 1000.0,
                funding_horizon_years: 3.6,
            },
        );
        let bak = ql_commodities::evaluate_baker_financialization_commodity_futures(
            &ql_commodities::BakerCommodityFinancializationSpec {
                producer_hedging_supply: 0.34,
                financial_investor_participation: 0.46 - credit_bump * 2.0,
                commodity_spot_volatility: 0.26 + credit_bump * 1.5,
                baseline_equity_correlation: 0.12,
                storage_carry_elasticity: 0.58,
            },
        );
        let cdcw = ql_fx::evaluate_cenedese_della_corte_wang_dealer_leverage_cip(
            &ql_fx::CenedeseDellaCorteWangDealerCipSpec {
                dealer_leverage_buffer_pct: 1.15 - credit_bump * 8.0,
                client_dollar_demand_imbalance: 1.65 + credit_bump * 15.0,
                quarter_end_window_dressing_intensity: 0.85,
                forward_maturity_years: 0.25,
                dealer_funding_spread_bps: 38.0 + credit_bump * 500.0,
            },
        );
        let ms = ql_exotics::evaluate_milevsky_salisbury_gmwb_withdrawal_guarantee(
            &ql_exotics::MilevskySalisburyGmwbSpec {
                guaranteed_withdrawal_rate: 0.07,
                subaccount_volatility: 0.20 + credit_bump * 1.5,
                risk_free_rate: rate.max(0.01),
                contractual_rider_fee_bps: 65.0,
                dynamic_lapse_efficiency: 0.35,
            },
        );
        let krs = ql_portfolio::evaluate_koijen_rodriguez_sbuelz_momentum_mean_reversion_allocation(
            &ql_portfolio::KoijenRodriguezSbuelzAllocationSpec {
                momentum_state_signal: 0.032 - credit_bump * 0.5,
                mean_reversion_valuation_signal: 0.048 + credit_bump * 0.8,
                equity_volatility: 0.16 + credit_bump * 1.0,
                relative_risk_aversion: 5.0,
                investment_horizon_years: 10.0,
            },
        );
        let par = ql_portfolio::evaluate_parlour_queue_depth_limit_order_game(
            &ql_portfolio::ParlourQueueLimitOrderSpec {
                own_side_queue_depth_lots: 14.0 + credit_bump * 60.0,
                opposite_side_queue_depth_lots: 9.5,
                half_tick_spread_bps: 4.2 + credit_bump * 40.0,
                order_arrival_intensity: 6.8,
                impatience_waiting_cost_bps: 0.45,
            },
        );
        let pat = ql_dml::evaluate_patton_imperfect_proxy_robust_volatility_loss(
            &ql_dml::PattonRobustVolatilityLossSpec {
                realized_variance_proxy: 142.0 + credit_bump * 1200.0,
                candidate_forecast_h1: 128.0,
                benchmark_forecast_h2: 165.0,
                patton_b_shape_parameter: -1.2,
                proxy_noise_variance_ratio: 0.35,
            },
        );
        let klvn = ql_models::evaluate_koijen_lustig_van_nieuwerburgh_bond_stock_cyclical_sdf(
            &ql_models::KoijenLustigVanNieuwerburghCyclicalSdfConfig {
                cochrane_piazzesi_bond_factor: 0.024 + credit_bump * 0.4,
                nominal_yield_level_factor: rate.max(0.01),
                value_cyclical_cashflow_beta: 2.15,
                macro_business_cycle_risk_price: 0.62 + credit_bump * 4.0,
                stock_bond_nominal_correlation: -0.34,
            },
        );
        sch.total_ibor_ois_spread_bps * 0.05
            + cy.equilibrium_convertible_value * 0.05
            + fb.interacting_tranche_spread_bps * 0.02
            + dmhj.atom_adjusted_otm_put_vol * 2.0
            + cast.net_shareholder_funding_cost_bps * 0.15
            + bak.financialization_hedging_cost_reduction_bps * 0.05
            + cdcw.dealer_quoted_cip_mispricing_bps * 0.05
            + ms.dynamic_bang_bang_fair_fee_bps * 0.03
            + krs.total_strategic_equity_weight * 1.0
            + par.optimal_order_choice_surplus_bps * 0.3
            + pat.qlike_over_mse_power_efficiency_ratio * 1.5
            + klvn.cyclical_value_premium_pct * 0.25
    }

    pub fn schwarz_mind_the_gap_liquidity_credit_spread_chakraborty_yilmaz_adverse_selection_convertible_frey_backhaus_interacting_intensity_cdo_de_marco_hillairet_jacquier_atom_zero_smile_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::schwarz_mind_the_gap_liquidity_credit_spread_chakraborty_yilmaz_adverse_selection_convertible_frey_backhaus_interacting_intensity_cdo_de_marco_hillairet_jacquier_atom_zero_smile_live_metric_from_market)
    }

    pub fn dubecq_monfort_renne_roussellet_quadratic_interbank_basis_mcconnell_schwartz_lyon_convertible_note_graziano_rogers_markov_cdo_tranche_figueroa_lopez_olafsson_short_time_levy_smile_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
        let dmrr = ql_curves::evaluate_dubecq_monfort_renne_roussellet_quadratic_interbank_basis(
            &ql_curves::DubecqMonfortQuadraticBasisSpec {
                credit_latent_state: 0.045 + credit_bump * 1.5,
                liquidity_latent_state: 0.055 + credit_bump * 2.0,
                cross_quadratic_interaction: 0.42,
                credit_mean_reversion: 0.65,
                liquidity_mean_reversion: 1.15,
                credit_state_vol: 0.018,
                liquidity_state_vol: 0.024,
                tenor_years: 0.5,
            },
        );
        let lyon = ql_fixed_income::evaluate_mcconnell_schwartz_lyon_convertible_note(
            &ql_fixed_income::McConnellSchwartzLyonSpec {
                stock_price: 42.0 - credit_bump * 150.0,
                conversion_ratio: 7.5,
                issue_price: 250.0,
                accreted_yield_rate: 0.06,
                put_horizon_years: 3.0,
                call_schedule_markup: 0.08,
                risk_free_rate: rate.max(0.01),
                credit_spread: 0.025 + credit_bump * 1.2,
                equity_volatility: vol,
                maturity_years: 10.0,
            },
        );
        let gr = ql_credit::evaluate_graziano_rogers_markov_cdo_tranche(
            &ql_credit::GrazianoRogersMarkovCdoSpec {
                calm_regime_intensity: 0.012 + credit_bump * 0.4,
                stressed_regime_intensity: 0.085 + credit_bump * 2.0,
                transition_rate_to_stressed: 0.25 + credit_bump * 3.0,
                transition_rate_to_calm: 0.85,
                initial_stressed_regime_prob: 0.18 + credit_bump * 4.0,
                attachment_point: 0.03,
                detachment_point: 0.07,
                loss_given_default: 0.60,
                risk_free_rate: rate.max(0.01),
                maturity_years: 5.0,
            },
        );
        let flo = ql_vol::evaluate_figueroa_lopez_olafsson_short_time_levy_smile(
            &ql_vol::FigueroaLopezOlafssonLevySmileSpec {
                spot_diffusive_vol: vol,
                levy_activity_index_y: 1.45,
                jump_intensity_scale: 0.032 + credit_bump * 0.5,
                jump_skew_asymmetry: -0.015 - credit_bump * 0.3,
                leverage_vol_of_vol: -0.28,
                log_moneyness: -0.06,
                maturity_years: 0.08,
            },
        );
        let bcs = ql_xva::evaluate_bichuch_capponi_sturm_arbitrage_free_xva_band(
            &ql_xva::BichuchCapponiSturmXvaBandSpec {
                clean_derivative_value: 0.04,
                exposure_volatility: 0.09 + credit_bump * 0.5,
                csa_collateral_fraction: 0.65,
                funding_borrowing_spread: 0.014 + credit_bump * 0.8,
                funding_lending_spread: 0.004,
                counterparty_lgd_hazard: 0.018 + credit_bump * 1.0,
                institution_lgd_hazard: 0.010,
                repo_hedge_spread: 0.003,
                maturity_years: 4.0,
            },
        );
        let ms_opt = ql_commodities::evaluate_miltersen_schwartz_convenience_futures_option(
            &ql_commodities::MiltersenSchwartzFuturesOptionSpec {
                futures_price: 82.0,
                option_strike: 80.0,
                spot_volatility: 0.30 + credit_bump * 1.5,
                convenience_yield_volatility: 0.22,
                interest_rate_volatility: 0.015,
                convenience_mean_reversion: 1.35,
                rate_mean_reversion: 0.45,
                corr_spot_convenience: 0.65,
                corr_spot_rate: 0.12,
                corr_convenience_rate: 0.18,
                discount_rate: rate.max(0.01),
                option_expiry: 0.5,
                futures_maturity: 1.0,
            },
        );
        let br = ql_fx::evaluate_bahaj_reis_central_bank_swap_line_cip_ceiling(
            &ql_fx::BahajReisSwapLineCipSpec {
                unconstrained_cip_deviation_bps: 85.0 + credit_bump * 1500.0,
                swap_line_penalty_spread_bps: 25.0,
                collateral_stigma_cost_bps: 12.0,
                auction_settlement_friction_bps: 6.0,
                dealer_arbitrage_elasticity: 1.8,
            },
        );
        let bal = ql_exotics::evaluate_ballotta_participating_cliquet_surplus_option(
            &ql_exotics::BallottaParticipatingCliquetSpec {
                initial_policy_reserve: 100.0,
                guaranteed_minimum_rate: 0.03,
                participation_rate: 0.85,
                reserve_smoothing_weight: 0.75,
                asset_diffusive_volatility: vol,
                jump_volatility: 0.09 + credit_bump * 0.5,
                risk_free_rate: rate.max(0.01),
                contract_years: 10.0,
            },
        );
        let shk = ql_portfolio::evaluate_shanken_errors_in_variables_beta_pricing(
            &ql_portfolio::ShankenErrorsInVariablesSpec {
                estimated_factor_premia: [0.0065 + credit_bump * 0.1, 0.0042],
                factor_variances: [0.0020 + credit_bump * 0.02, 0.0014],
                factor_correlation: 0.22,
                cross_sectional_beta_dispersion: 0.18,
                idiosyncratic_residual_variance: 0.0035 + credit_bump * 0.05,
                sample_size_t: 240.0,
            },
        );
        let ms_quote = ql_portfolio::evaluate_madhavan_smidt_specialist_inventory_quote_revision(
            &ql_portfolio::MadhavanSmidtInventoryQuoteSpec {
                signed_order_flow: 4.5,
                order_flow_surprise: 3.2,
                inventory_deviation: 6.0 + credit_bump * 80.0,
                fundamental_prior_variance: 0.08 + credit_bump * 1.0,
                signal_noise_variance: 0.12,
                inventory_risk_aversion: 0.35,
                order_processing_cost: 0.02,
            },
        );
        let kp = ql_dml::evaluate_kinnebrock_podolskij_bipower_clt_variance(
            &ql_dml::KinnebrockPodolskijBipowerCltSpec {
                first_power_exponent_r: 1.0,
                second_power_exponent_s: 1.0,
                realized_bipower_estimate: 0.038 + credit_bump * 0.5,
                integrated_quarticity: 0.0022 + credit_bump * 0.04,
                sample_size_n: 390.0,
            },
        );
        let sv = ql_models::evaluate_santos_veronesi_labor_income_share_sdf(
            &ql_models::SantosVeronesiLaborShareSdfConfig {
                labor_income_share: 0.82 - credit_bump * 2.0,
                steady_state_labor_share: 0.85,
                share_mean_reversion: 0.16,
                consumption_volatility: 0.022 + credit_bump * 0.3,
                share_volatility: 0.065,
                risk_aversion_gamma: 6.0,
                corr_consumption_dividend_share: 0.45,
            },
        );
        dmrr.term_ibor_ois_spread_bps * 0.15
            + lyon.lyon_fair_value * 0.03
            + gr.markov_tranche_spread_bps * 0.02
            + flo.expanded_implied_volatility * 5.00
            + bcs.seller_ask_xva_bps * 0.10
            + ms_opt.futures_call_option_price * 0.40
            + br.capped_equilibrium_cip_bps * 0.10
            + bal.total_participating_policy_value * 0.05
            + shk.shanken_adjusted_t_statistic * 1.20
            + ms_quote.effective_half_spread * 4.00
            + kp.confidence_interval_half_width * 20.0
            + sv.conditional_equity_premium_bps * 0.02
    }

    pub fn dubecq_monfort_renne_roussellet_quadratic_interbank_basis_mcconnell_schwartz_lyon_convertible_note_graziano_rogers_markov_cdo_tranche_figueroa_lopez_olafsson_short_time_levy_smile_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::dubecq_monfort_renne_roussellet_quadratic_interbank_basis_mcconnell_schwartz_lyon_convertible_note_graziano_rogers_markov_cdo_tranche_figueroa_lopez_olafsson_short_time_levy_smile_live_metric_from_market)
    }

    pub fn jarrow_protter_liquidity_supply_term_structure_boudoukh_richardson_smith_whitelaw_mbs_convexity_density_glasserman_suchintabandid_correlation_copula_cdo_tranche_gobet_miri_asymptotic_time_dependent_heston_smile_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
        let jp = ql_curves::evaluate_jarrow_protter_liquidity_supply_term_structure(
            &ql_curves::JarrowProtterLiquidityCurveSpec {
                frictionless_zero_yield: rate.max(0.01),
                block_order_size: 2.5 + credit_bump * 30.0,
                linear_supply_slope: 0.0018 + credit_bump * 0.04,
                quadratic_supply_curvature: 0.0004,
                maturity_resiliency_decay: 0.25,
                maturity_years: 5.0,
            },
        );
        let brsw =
            ql_fixed_income::evaluate_boudoukh_richardson_smith_whitelaw_mbs_convexity_density(
                &ql_fixed_income::BoudoukhRichardsonMbsDensitySpec {
                    mortgage_coupon_rate: 0.058,
                    ten_year_yield_level: rate.max(0.01) + 0.01,
                    yield_curve_slope: 0.012 - credit_bump * 0.5,
                    level_volatility: 0.016 + credit_bump * 0.4,
                    slope_volatility: 0.011,
                    burnout_slope_sensitivity: 0.45,
                    effective_maturity_years: 7.0,
                },
            );
        let gs = ql_credit::evaluate_glasserman_suchintabandid_correlation_copula_cdo_tranche(
            &ql_credit::GlassermanSuchintabandidCdoSpec {
                marginal_default_prob: 0.085 + credit_bump * 2.0,
                asset_correlation: 0.24 + credit_bump * 3.0,
                systemic_factor_skewness: 0.45 + credit_bump * 5.0,
                attachment_point: 0.03,
                detachment_point: 0.07,
                loss_given_default: 0.60,
                maturity_years: 5.0,
            },
        );
        let gm = ql_vol::evaluate_gobet_miri_asymptotic_time_dependent_heston_smile(
            &ql_vol::GobetMiriTimeDependentHestonSpec {
                initial_variance: vol * vol,
                long_run_variance: 0.045 + credit_bump * 0.8,
                mean_reversion_speed: 1.8,
                initial_vol_of_vol: 0.35 + credit_bump * 2.0,
                vol_of_vol_time_slope: 0.08,
                spot_vol_correlation: -0.65,
                log_moneyness: -0.10,
                maturity_years: 1.0,
            },
        );
        let cf = ql_xva::evaluate_capponi_frei_dynamic_collateral_optimization_xva(
            &ql_xva::CapponiFreiCollateralXvaSpec {
                gross_notional_exposure: 0.14 + credit_bump * 1.5,
                compression_efficiency: 0.42,
                funding_spread_ois: 0.012 + credit_bump * 0.8,
                initial_margin_spread: 0.004,
                counterparty_lgd_intensity: 0.018 + credit_bump * 1.2,
                collateral_posting_convexity: 0.015,
                maturity_years: 4.0,
            },
        );
        let kw = ql_commodities::evaluate_kaldor_working_storage_curve_convenience_yield(
            &ql_commodities::KaldorWorkingStorageCurveSpec {
                spot_price: 78.0,
                normalized_inventory_ratio: 0.65 - credit_bump * 5.0,
                physical_storage_cost_rate: 0.035,
                scarcity_convenience_scale: 0.28 + credit_bump * 1.5,
                working_curve_steepness: 1.5,
                risk_free_rate: rate.max(0.01),
                maturity_years: 1.0,
            },
        );
        let kouri = ql_fx::evaluate_kouri_balance_of_payments_portfolio_exchange_rate(
            &ql_fx::KouriBalanceOfPaymentsFxSpec {
                net_foreign_asset_stock: 85.0 - credit_bump * 200.0,
                domestic_monetary_stock: 190.0,
                desired_foreign_portfolio_share: 0.35 + credit_bump * 2.0,
                trade_balance_elasticity: 0.65,
                current_account_shock: 0.04,
            },
        );
        let dk = ql_exotics::evaluate_detemple_kitapbayev_american_step_double_barrier(
            &ql_exotics::DetempleKitapbayevStepBarrierSpec {
                spot_price: 100.0,
                strike_price: 98.0,
                first_step_upper_barrier: 122.0,
                second_step_upper_barrier: 132.0,
                volatility: vol,
                risk_free_rate: rate.max(0.01),
                dividend_yield: 0.02,
                step_switch_time: 0.5,
                maturity_years: 1.0,
            },
        );
        let dz = ql_portfolio::evaluate_detemple_zapatero_habit_formation_portfolio_hedging(
            &ql_portfolio::DetempleZapateroHabitPortfolioSpec {
                current_consumption: 100.0 - credit_bump * 300.0,
                habit_stock_level: 72.0,
                utility_curvature_gamma: 2.0,
                habit_decay_rate: 0.35,
                habit_consumption_sensitivity: 0.15,
                market_sharpe_ratio: 0.42,
                market_volatility: vol,
            },
        );
        let stoll = ql_portfolio::evaluate_stoll_dealer_inventory_holding_cost_spread(
            &ql_portfolio::StollDealerInventorySpreadSpec {
                dealer_risk_aversion: 3.5 + credit_bump * 20.0,
                dealer_initial_wealth: 50.0,
                holding_period_return_variance: 0.008 + credit_bump * 0.2,
                transaction_dollar_size: 4.0,
                current_dollar_inventory: 2.5,
                adverse_order_cost_ratio: 0.0012,
            },
        );
        let gj = ql_dml::evaluate_gloter_jacod_diffusions_with_measurement_errors(
            &ql_dml::GloterJacodMeasurementErrorSpec {
                diffusion_volatility: vol,
                measurement_error_scale: 0.012 + credit_bump * 0.2,
                sample_size_n: 5000.0,
                horizon_t: 1.0,
            },
        );
        let kog = ql_models::evaluate_kogan_real_investment_irreversibility_production_sdf(
            &ql_models::KoganIrreversibleInvestmentSdfConfig {
                tobins_q_ratio: 1.05 - credit_bump * 4.0,
                upper_investment_trigger_q: 1.45,
                lower_irreversibility_boundary_q: 0.85,
                productivity_shock_volatility: 0.14 + credit_bump * 1.5,
                max_investment_capacity_rate: 0.18,
                risk_aversion_gamma: 4.5,
            },
        );
        jp.execution_supply_bond_price * 12.0
            + brsw.mbs_passthrough_price * 0.10
            + gs.fair_tranche_spread_bps * 0.02
            + gm.expanded_implied_volatility * 8.00
            + cf.optimized_total_xva_bps * 0.15
            + kw.equilibrium_futures_price * 0.15
            + kouri.long_run_stationary_exchange_rate * 5.00
            + dk.step_barrier_option_value * 0.40
            + dz.total_optimal_equity_weight * 10.0
            + stoll.dealer_ask_markup_bps * 0.25
            + gj.efficient_estimator_standard_error * 30.0
            + kog.conditional_equity_premium_bps * 0.01
    }

    pub fn jarrow_protter_liquidity_supply_term_structure_boudoukh_richardson_smith_whitelaw_mbs_convexity_density_glasserman_suchintabandid_correlation_copula_cdo_tranche_gobet_miri_asymptotic_time_dependent_heston_smile_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::jarrow_protter_liquidity_supply_term_structure_boudoukh_richardson_smith_whitelaw_mbs_convexity_density_glasserman_suchintabandid_correlation_copula_cdo_tranche_gobet_miri_asymptotic_time_dependent_heston_smile_live_metric_from_market)
    }

    pub fn kijima_tanaka_linear_basis_multi_curve_swap_lau_kwok_credit_spread_reset_convertible_schloegl_okane_distributional_tranche_loss_lorig_pagliarani_pascucci_explicit_implied_vols_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = bumped_ois_or(m, credit_bump, 0.03);
        let vol = credit_scaled_vol(m, credit_bump, 0.12);
        let kt = ql_curves::evaluate_kijima_tanaka_linear_basis_multi_curve_swap(
            &ql_curves::KijimaTanakaMultiCurveSpec {
                initial_ibor_ois_spread: 0.0025 + credit_bump * 0.5,
                long_run_ibor_ois_spread: 0.0038 + credit_bump * 0.6,
                spread_mean_reversion: 0.45,
                ois_volatility: 0.0090 + credit_bump * 0.2,
                spread_volatility: 0.0045 + credit_bump * 0.2,
                rate_spread_correlation: -0.40,
                swap_maturity_years: 5.0,
            },
        );
        let lk = ql_fixed_income::evaluate_lau_kwok_credit_spread_reset_convertible(
            &ql_fixed_income::LauKwokResetConvertibleSpec {
                stock_price: 92.0 - credit_bump * 200.0,
                initial_conversion_price: 100.0,
                reset_floor_multiplier: 0.80,
                equity_volatility: vol,
                credit_spread: 0.025 + credit_bump * 1.5,
                risk_free_rate: rate.max(0.01),
                maturity_years: 4.0,
            },
        );
        let so = ql_credit::evaluate_schloegl_okane_distributional_tranche_loss(
            &ql_credit::SchloeglOKaneTrancheSpec {
                portfolio_default_probability: 0.045 + credit_bump * 1.5,
                asset_correlation: 0.24 + credit_bump * 1.0,
                student_t_inv_dof: 0.125 + credit_bump * 0.5,
                attachment_point: 0.07,
                detachment_point: 0.12,
                recovery_rate: 0.40,
            },
        );
        let lpp = ql_vol::evaluate_lorig_pagliarani_pascucci_explicit_implied_vols(
            &ql_vol::LorigPagliaraniPascucciLsvSpec {
                initial_composite_volatility: vol,
                local_vol_log_slope: -0.65 - credit_bump * 2.0,
                stochastic_vol_of_vol: 0.45 + credit_bump * 1.5,
                spot_vol_correlation: -0.60,
                log_moneyness: -0.15,
                maturity_years: 0.75,
            },
        );
        let pit = ql_xva::evaluate_piterbarg_choice_of_collateral_currency_csa_convexity(
            &ql_xva::PiterbargCollateralCurrencyCsaSpec {
                expected_collateral_basis_spread: 0.0018 + credit_bump * 0.4,
                collateral_basis_volatility: 0.0035 + credit_bump * 0.2,
                derivative_exposure_volatility: 0.12 + credit_bump * 0.8,
                payoff_collateral_correlation: -0.45,
                maturity_years: 4.0,
            },
        );
        let bren = ql_commodities::evaluate_brennan_supply_of_storage_convenience_yield(
            &ql_commodities::BrennanSupplyOfStorageSpec {
                spot_price: 85.0 + credit_bump * 100.0,
                inventory_level: 0.55,
                physical_storage_cost_slope: 0.04,
                inventory_risk_aversion: 0.40 + credit_bump * 2.0,
                spot_volatility: 0.28 + credit_bump * 1.5,
                convenience_decay_rate: 1.90,
                maturity_years: 0.75,
            },
        );
        let fl = ql_fx::evaluate_frenkel_levich_covered_interest_arbitrage_neutral_band(
            &ql_fx::FrenkelLevichNeutralBandSpec {
                observed_cip_deviation_bps: 38.0 + credit_bump * 400.0,
                spot_fx_transaction_cost: 0.0005,
                forward_fx_transaction_cost: 0.0006,
                domestic_security_transaction_cost: 0.0004,
                foreign_security_transaction_cost: 0.0005,
                horizon_years: 1.0,
            },
        );
        let ss = ql_exotics::evaluate_shepp_shiryaev_russian_perpetual_lookback(
            &ql_exotics::SheppShiryaevRussianSpec {
                spot_price: 100.0,
                running_maximum: 112.0,
                discount_rate: rate.max(0.02),
                dividend_yield: 0.03,
                volatility: vol,
            },
        );
        let fh = ql_portfolio::evaluate_ferson_harvey_conditional_beta_time_varying_risk(
            &ql_portfolio::FersonHarveyConditionalBetaSpec {
                baseline_factor_beta: 1.10,
                beta_macro_sensitivity: 0.45,
                baseline_risk_premium: 0.065 + credit_bump * 1.0,
                premium_macro_sensitivity: 0.035,
                macro_instrument_deviation: 0.50 + credit_bump * 5.0,
                macro_instrument_volatility: 0.80,
            },
        );
        let hs = ql_portfolio::evaluate_huang_stoll_three_way_spread_decomposition(
            &ql_portfolio::HuangStollThreeWaySpreadSpec {
                traded_half_spread: 0.06 + credit_bump * 0.5,
                adverse_selection_share: 0.28 + credit_bump * 1.0,
                inventory_holding_share: 0.18,
                trade_reversal_probability: 0.62,
                reference_price: 50.0,
            },
        );
        let bnhls = ql_dml::evaluate_barndorff_nielsen_hansen_lunde_shephard_subsampled_rv(
            &ql_dml::BnhlsSubsampledRealizedKernelSpec {
                raw_realized_variance: 0.056 + credit_bump * 0.8,
                subsampled_realized_variance: 0.041 + credit_bump * 0.5,
                subsampling_grid_count: 15.0,
                sample_size_n: 3600.0,
            },
        );
        let bcf = ql_models::evaluate_boldrin_christiano_fisher_habit_multisector_production_sdf(
            &ql_models::BoldrinChristianoFisherHabitConfig {
                habit_persistence_b: 0.78 + credit_bump * 1.0,
                intersectoral_immobility: 1.40 + credit_bump * 5.0,
                productivity_shock_volatility: 0.032 + credit_bump * 0.3,
                consumption_growth_rate: 0.018,
                time_discount_factor: 0.985,
            },
        );
        kt.multi_curve_basis_swap_spread_bps * 0.15
            + lk.reset_convertible_value * 0.10
            + so.student_t_tranche_spread_bps * 0.03
            + lpp.explicit_lsv_implied_volatility * 25.0
            + pit.total_ctd_csa_adjustment_bps * 0.08
            + bren.equilibrium_futures_price * 0.12
            + fl.exploitable_arbitrage_profit_bps * 0.20
            + ss.russian_option_value * 0.08
            + fh.conditional_expected_return_bps * 0.02
            + hs.effective_three_way_spread_bps * 0.25
            + bnhls.parzen_kernel_standard_error * 40.0
            + bcf.production_equity_risk_premium_bps * 0.04
    }

    pub fn kijima_tanaka_linear_basis_multi_curve_swap_lau_kwok_credit_spread_reset_convertible_schloegl_okane_distributional_tranche_loss_lorig_pagliarani_pascucci_explicit_implied_vols_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::kijima_tanaka_linear_basis_multi_curve_swap_lau_kwok_credit_spread_reset_convertible_schloegl_okane_distributional_tranche_loss_lorig_pagliarani_pascucci_explicit_implied_vols_live_metric_from_market)
    }

    pub fn carpenter_demiralp_liquidity_effect_reserve_balances_titman_torous_commercial_mortgage_contingent_claims_finger_one_factor_creditmetrics_cdo_granularity_antonov_konikov_spector_free_boundary_sabr_smile_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate_bps =
            m.ois_quotes.first().copied().unwrap_or(0.045) * 10_000.0 + credit_bump * 10_000.0;
        let vol = credit_scaled_vol(m, credit_bump, 0.18);
        let cd = ql_curves::evaluate_carpenter_demiralp_liquidity_effect_reserve_balances(
            &ql_curves::CarpenterDemiralpLiquidityEffectSpec {
                target_fed_funds_rate_bps: rate_bps,
                unanticipated_reserve_shock: -3.5 - credit_bump * 40.0,
                baseline_reserve_balance: 22.0,
                maintenance_period_day_weight: 1.35 + credit_bump * 4.0,
                large_bank_clearing_share: 0.62,
            },
        );
        let tt = ql_fixed_income::evaluate_titman_torous_commercial_mortgage_contingent_claims(
            &ql_fixed_income::TitmanTorousCommercialMortgageSpec {
                commercial_property_ltv: 0.72 + credit_bump * 2.0,
                property_asset_volatility: 0.17 + credit_bump,
                net_operating_income_yield: 0.065,
                interest_rate_volatility: 0.014 + credit_bump * 0.2,
                remaining_balloon_maturity_years: 7.0,
            },
        );
        let fin = ql_credit::evaluate_finger_one_factor_creditmetrics_cdo_granularity(
            &ql_credit::FingerCreditMetricsGranularityCdoSpec {
                obligor_default_probability: 0.042 + credit_bump,
                asset_factor_correlation: 0.24 + credit_bump * 2.0,
                effective_obligor_count: 125.0,
                senior_tranche_attachment: 0.10,
                loss_given_default: 0.60,
            },
        );
        let aks = ql_vol::evaluate_antonov_konikov_spector_free_boundary_sabr_smile(
            &ql_vol::AntonovKonikovSpectorFreeSabrSpec {
                forward_rate: 0.008 + credit_bump,
                strike_rate: -0.002,
                initial_sabr_alpha: 0.012 + credit_bump * 0.5,
                cev_backbone_beta: 0.25,
                vol_of_vol_nu: 0.45 + credit_bump * 2.0,
                rate_vol_correlation_rho: -0.35,
            },
        );
        let jy = ql_xva::evaluate_jarrow_yu_primary_secondary_contagion_counterparty_cva(
            &ql_xva::JarrowYuPrimarySecondaryContagionSpec {
                primary_firm_hazard_rate: 0.025 + credit_bump,
                secondary_firm_baseline_hazard: 0.018 + credit_bump,
                contagion_hazard_jump: 0.065 + credit_bump * 2.0,
                contract_maturity_years: 5.0,
                reference_exposure: 20.0,
            },
        );
        let kolb = ql_commodities::evaluate_kolb_is_normal_backwardation_normal_commodity_futures(
            &ql_commodities::KolbBackwardationTestSpec {
                net_short_hedging_imbalance: 0.22 + credit_bump * 2.0,
                storage_difficulty_index: 0.65,
                cost_of_carry_rate: 0.068 + credit_bump,
                sample_return_standard_error: 0.025,
                spot_commodity_price: 85.0,
            },
        );
        let mgr = ql_fx::evaluate_mancini_griffoli_ranaldo_excess_liquidity_fx_swap_cip(
            &ql_fx::ManciniGriffoliRanaldoCipSpec {
                usd_libor_ois_spread_bps: 45.0 + credit_bump * 1_500.0,
                foreign_ibor_ois_spread_bps: 28.0 + credit_bump * 800.0,
                repo_funding_scarcity_bps: 32.0 + credit_bump * 1_200.0,
                central_bank_swap_line_relief: 0.35,
                fx_spot_volatility: 0.14 + credit_bump,
            },
        );
        let hlps =
            ql_exotics::evaluate_haastrecht_lord_pelsser_schrager_stochastic_rate_vol_cliquet(
                &ql_exotics::HaastrechtLordPelsserSchragerCliquetSpec {
                    initial_equity_volatility: vol,
                    schobel_zhu_vol_of_vol: 0.32 + credit_bump * 2.0,
                    hull_white_rate_volatility: 0.013 + credit_bump * 0.2,
                    equity_rate_correlation: 0.28,
                    equity_vol_correlation: -0.62,
                    periodic_ratchet_cap: 0.09,
                },
            );
        let vic = ql_portfolio::evaluate_viceira_labor_income_retirement_portfolio_choice(
            &ql_portfolio::ViceiraLaborIncomeRetirementConfig {
                equity_risk_premium: 0.062 + credit_bump,
                equity_volatility: vol,
                labor_income_shock_volatility: 0.10 + credit_bump,
                labor_stock_correlation: 0.25,
                retirement_hazard_probability: 0.04,
            },
        );
        let saar = ql_portfolio::evaluate_saar_institutional_order_flow_search_price_impact(
            &ql_portfolio::SaarBlockImpactAsymmetryConfig {
                block_trade_size: 5.0 + credit_bump * 20.0,
                favorable_signal_prior_prob: 0.24,
                institutional_holding_fraction: 0.12,
                prior_price_run_up_index: 0.15,
            },
        );
        let mz = ql_dml::evaluate_mykland_zhang_econometrics_of_high_frequency_data_anova(
            &ql_dml::MyklandZhangDiffusionAnovaConfig {
                dependent_realized_quadratic_variation: 0.042 + credit_bump * 0.5,
                regressor_realized_quadratic_variation: 0.028,
                realized_quadratic_covariation: 0.026,
                local_beta_variation_volatility: 0.18 + credit_bump,
                block_window_size_k: 26.0,
            },
        );
        let gali =
            ql_models::evaluate_gali_keeping_up_with_the_joneses_consumption_externalities_sdf(
                &ql_models::GaliKeepingUpWithTheJonesesConfig {
                    individual_risk_aversion_sigma: 5.5,
                    consumption_externality_gamma: 0.45,
                    mean_consumption_growth: 0.019,
                    consumption_growth_volatility: 0.022 + credit_bump * 0.5,
                    equity_dividend_volatility: 0.14 + credit_bump,
                },
            );
        cd.realized_fed_funds_rate_bps * 0.04
            + tt.total_commercial_mortgage_spread_bps * 0.08
            + fin.granularity_adjusted_senior_spread_bps * 0.15
            + aks.bachelier_payer_option_price_bps * 0.12
            + jy.jarrow_yu_contagion_cva * 2.50
            + kolb.equilibrium_futures_price * 0.18
            + mgr.total_libor_cip_deviation_bps * 0.30
            + hlps.szhw_cliquet_fair_value_pct * 0.40
            + vic.employed_investor_optimal_equity_weight * 15.0
            + saar.buy_minus_sell_asymmetry_wedge_bps * 1.20
            + mz.residual_orthogonal_quadratic_variation * 80.0
            + gali.equilibrium_risk_free_rate_bps * 0.04
    }

    pub fn carpenter_demiralp_liquidity_effect_reserve_balances_titman_torous_commercial_mortgage_contingent_claims_finger_one_factor_creditmetrics_cdo_granularity_antonov_konikov_spector_free_boundary_sabr_smile_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::carpenter_demiralp_liquidity_effect_reserve_balances_titman_torous_commercial_mortgage_contingent_claims_finger_one_factor_creditmetrics_cdo_granularity_antonov_konikov_spector_free_boundary_sabr_smile_live_metric_from_market)
    }

    pub fn demiralp_preslopsky_whitesell_fed_funds_intraday_regime_constantinides_competitive_block_warrant_conversion_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo_derman_kani_stochastic_implied_tree_surface_drift_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let vol = credit_scaled_vol(m, credit_bump, 0.18);
        let dpw = ql_curves::evaluate_demiralp_preslopsky_whitesell_fed_funds_intraday_regime(
            &ql_curves::DemiralpPreslopskyWhitesellIntradayFedFundsSpec {
                late_afternoon_flow_volatility_bps: 16.5 + credit_bump * 150.0,
                daylight_overdraft_fee_bps: 36.0 + credit_bump * 200.0,
                settlement_day_urgency_weight: 0.55 + credit_bump * 5.0,
                morning_omo_injection_bn: 6.5,
                brokered_market_share: 0.60,
            },
        );
        let cw = ql_fixed_income::evaluate_constantinides_competitive_block_warrant_conversion(
            &ql_fixed_income::ConstantinidesCompetitiveBlockWarrantSpec {
                firm_equity_value_per_share: 52.0 - credit_bump * 100.0,
                conversion_strike_price: 48.0,
                warrant_dilution_fraction: 0.25,
                dividend_payout_rate: 0.035,
                firm_asset_volatility: vol,
            },
        );
        let grd = ql_credit::evaluate_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo(
            &ql_credit::GordyAsrfPortfolioInvariantCdoSpec {
                unconditional_default_probability: 0.020 + credit_bump,
                loss_given_default: 0.45 + credit_bump * 3.0,
                systemic_asset_correlation: 0.18 + credit_bump * 2.0,
                herfindahl_exposure_index: 0.012,
                systematic_lgd_sensitivity: 0.25,
            },
        );
        let dk = ql_vol::evaluate_derman_kani_stochastic_implied_tree_surface_drift(
            &ql_vol::DermanKaniStochasticImpliedTreeSpec {
                base_local_volatility: vol,
                local_variance_factor_volatility: 0.32 + credit_bump * 2.0,
                spot_surface_correlation: -0.65,
                log_moneyness: -0.15,
                time_to_maturity: 1.0,
            },
        );
        let hl = ql_xva::evaluate_huge_lando_rating_based_two_sided_swap_credit(
            &ql_xva::HugeLandoRatingBasedSwapSpec {
                payer_default_intensity_bps: 180.0 + credit_bump * 1500.0,
                receiver_default_intensity_bps: 45.0,
                rating_downgrade_trigger_intensity: 0.40 + credit_bump * 4.0,
                swap_rate_volatility_bps: 85.0 + credit_bump * 500.0,
                swap_maturity_years: 5.0,
            },
        );
        let hir = ql_commodities::evaluate_hirshleifer_producer_quantity_risk_futures_premium(
            &ql_commodities::HirshleiferProducerQuantityFuturesSpec {
                spot_price_volatility: 0.28 + credit_bump * 2.0,
                output_quantity_volatility: 0.16,
                price_quantity_correlation: -0.35,
                speculator_entry_cost: 0.012 + credit_bump * 0.2,
                producer_risk_aversion: 2.40,
            },
        );
        let or_fx = ql_fx::evaluate_obstfeld_rogoff_redux_net_foreign_asset_exchange_rate(
            &ql_fx::ObstfeldRogoffReduxFxSpec {
                relative_money_supply_shock: 0.050 + credit_bump,
                variety_substitution_elasticity_theta: 6.0,
                intertemporal_wealth_multiplier: 20.0,
                initial_net_foreign_asset_ratio: 0.08,
                short_run_price_rigidity: 0.75,
            },
        );
        let tl = ql_exotics::evaluate_tanskanen_lukkarinen_participating_bonus_ratchet_cliquet(
            &ql_exotics::TanskanenLukkarinenParticipatingBonusSpec {
                guaranteed_technical_rate: 0.025,
                reference_portfolio_volatility: vol,
                surplus_bonus_participation: 0.75,
                reserve_smoothing_speed: 0.55,
                market_risk_free_rate: 0.038 + credit_bump,
            },
        );
        let brb =
            ql_portfolio::evaluate_barberis_parameter_uncertainty_predictable_long_run_allocation(
                &ql_portfolio::BarberisParameterUncertaintyAllocationSpec {
                    point_estimate_excess_return: 0.062,
                    point_estimate_return_variance: vol * vol,
                    predictability_mean_reversion_strength: 0.24,
                    posterior_parameter_uncertainty_variance: 0.0008 + credit_bump * 0.02,
                    relative_risk_aversion: 5.0,
                    investment_horizon_years: 10.0,
                },
            );
        let hlm = ql_portfolio::evaluate_holthausen_leftwich_mayers_block_speed_permanent_temporary(
            &ql_portfolio::HolthausenLeftwichMayersBlockSpeedSpec {
                block_to_adv_ratio: 0.25 + credit_bump * 2.0,
                post_block_elapsed_trades: 3.0,
                specialist_recovery_speed: 0.85,
                seller_initiated_asymmetry_weight: 0.60,
                information_signal_ratio: 0.70 + credit_bump * 3.0,
            },
        );
        let cc = ql_dml::evaluate_curci_corsi_discrete_sine_transform_realized_volatility(
            &ql_dml::CurciCorsiDiscreteSineRealizedVolSpec {
                low_frequency_sine_energy: 0.038 + credit_bump * 0.4,
                high_frequency_sine_energy: 0.024 + credit_bump * 0.2,
                retained_sine_mode_count: 45.0,
                total_observation_count: 1800.0,
                spectral_shrinkage_weight: 0.68,
            },
        );
        let jrm = ql_models::evaluate_jermann_production_capital_adjustment_habit_sdf(
            &ql_models::JermannProductionCapitalAdjustmentSdfSpec {
                capital_adjustment_curvature: 4.30 + credit_bump * 20.0,
                habit_persistence_parameter: 0.82,
                utility_curvature_tau: 5.0,
                tfp_shock_volatility: 0.015 + credit_bump * 0.2,
                equity_leverage_multiplier: 1.65,
            },
        );
        dpw.late_afternoon_volatility_bps * 0.15
            + cw.competitive_equilibrium_warrant_value * 0.35
            + grd.total_finite_portfolio_capital * 20.0
            + dk.stochastic_tree_implied_volatility * 18.0
            + hl.rating_adjusted_swap_spread_bps * 0.12
            + hir.total_equilibrium_futures_risk_premium * 12.0
            + or_fx.equilibrium_exchange_rate_depreciation * 35.0
            + tl.total_fair_contract_value_pct * 0.06
            + brb.bayesian_uncertainty_adjusted_weight * 8.00
            + hlm.total_remaining_impact_at_k_bps * 0.15
            + cc.dst_integrated_variance_estimate * 40.0
            + jrm.production_equity_risk_premium_pct * 0.50
    }

    pub fn demiralp_preslopsky_whitesell_fed_funds_intraday_regime_constantinides_competitive_block_warrant_conversion_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo_derman_kani_stochastic_implied_tree_surface_drift_live_metric(
        &self,
    ) -> f64 {
        self.eval_live_metric(Self::demiralp_preslopsky_whitesell_fed_funds_intraday_regime_constantinides_competitive_block_warrant_conversion_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo_derman_kani_stochastic_implied_tree_surface_drift_live_metric_from_market)
    }

    pub fn veronesi_conv_lando_gen_gatheral_corridor_live_metric_from_market(
        m: &MarketSnapshot,
    ) -> f64 {
        Self::veronesi_conv_lando_gen_gatheral_corridor_live_metric_from_market_with_bump(m, 0.0)
    }

    pub fn veronesi_conv_lando_gen_gatheral_corridor_live_metric_from_market_with_bump(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let r = m.ois_quotes.first().copied().unwrap_or(0.03);
        let spot = m.eq_spot.max(1e-6);
        let vol = m.eq_vol.max(1e-4);
        let inf = first_inflation_or(m, 0.023);
        let a = ql_fixed_income::evaluate_veronesi_fabozzi_futures_convexity_and_prepayment(
            &ql_fixed_income::VeronesiFabozziConvexityPrepaymentSpec {
                forward_rate: r,
                short_rate_vol: vol,
                mean_reversion_kappa: 0.1,
                fixing_time_t1: 1.0,
                maturity_time_t2: 2.0,
                wac_coupon: 0.05,
                current_mortgage_rate: r + inf,
                min_cpr_turnover: 0.02,
                max_cpr_refi: 0.3,
                refi_steepness_gamma: 8.0,
                refi_incentive_threshold: 0.0,
                pool_age_months: 24.0,
                psa_ramp_months: 30.0,
            },
        );
        let b = ql_credit::compute_lando_israel_generator_logarithm_and_migration(
            &ql_credit::LandoIsraelGeneratorLogarithmSpec {
                transition_matrix_3x3: [[0.9, 0.08, 0.02], [0.03, 0.92, 0.05], [0.0, 0.0, 1.0]],
                series_order_k: 12,
                fractional_horizon_years: 0.5,
                recovery_rate: 0.4,
                risk_free_rate: r + credit_bump,
            },
        );
        let c = ql_vol::evaluate_gatheral_demeterfi_corridor_variance_and_skew(
            &ql_vol::GatheralDemeterfiCorridorVarianceSkewSpec {
                forward: spot,
                maturity: 1.0,
                atm_vol: vol,
                atm_skew: -0.2,
                smile_curvature: 0.1,
                corridor_lower_strike: spot * 0.9,
                corridor_upper_strike: spot * 1.1,
                sampling_steps_n: 12,
                vol_of_vol_eta: vol,
                lsv_mixing_weight: 0.3,
            },
        );
        let d = ql_exotics::price_shepp_shiryaev_shreve_perpetual_russian_and_mckean(
            &ql_exotics::SheppShiryaevShrevePerpetualRussianSpec {
                spot,
                running_max: spot * 1.1,
                fixed_put_strike: spot,
                risk_free_rate: r,
                dividend_yield: inf,
                volatility: vol,
            },
        );
        let e = ql_levy::evaluate_cont_tankov_bates_svj_characteristic_and_pide(
            &ql_levy::ContTankovBatesSvjPideSpec {
                spot,
                strike: spot,
                maturity: 1.0,
                risk_free_rate: r,
                dividend_yield: inf,
                v0: vol * vol,
                kappa: 1.0,
                theta: vol * vol,
                sigma_v: vol,
                rho: -0.5,
                jump_intensity_lambda: 0.2,
                jump_mean_mu_j: -0.1,
                jump_std_sigma_j: 0.2,
            },
        );
        let f = ql_fixed_income::evaluate_koziol_asquith_fasb_strategic_convertible(
            &ql_fixed_income::KoziolAsquithFasbStrategicConvertibleSpec {
                firm_value: spot * 100.0,
                debt_face_value: spot * 80.0,
                existing_shares: 100.0,
                new_shares_blockholder1: 10.0,
                new_shares_blockholder2: 8.0,
                coupon_rate: 0.04,
                corporate_tax_rate: 0.25,
                dividend_yield: inf,
                stock_price: spot,
                base_conversion_ratio: 1.0,
                induced_sweetened_conversion_ratio: 1.1,
                cash_sweetener_amount: 1.0,
                call_price: spot * 1.2,
                firm_volatility: vol,
                risk_free_rate: r,
                maturity: 5.0,
            },
        );
        let g = ql_models::solve_carmona_delarue_mean_field_systemic_interbank_game(
            &ql_models::CarmonaDelarueMeanFieldSystemicSpec {
                initial_log_reserve_spread: 0.01 + credit_bump,
                interbank_mean_reversion_a: 0.4,
                control_quadratic_penalty_q: 0.2,
                systemic_risk_preference_epsilon: 0.3,
                terminal_systemic_penalty_c: 1.0,
                idiosyncratic_vol_sigma: vol,
                common_noise_corr_rho0: 0.2,
                distress_barrier_d: -0.1,
                horizon_t: 1.0,
            },
        );
        let h = ql_xva::evaluate_bcbs_d424_output_floor_and_sma_op_risk(
            &ql_xva::BcbsD424OutputFloorAndSmaOpRiskSpec {
                irb_credit_rwa: 100.0,
                ima_market_rwa: 50.0,
                standardized_credit_rwa: 120.0,
                standardized_market_rwa: 60.0,
                standardized_cva_rwa: 20.0,
                output_floor_multiplier: 0.725,
                interest_lease_dividend_component: 20.0,
                services_component: 15.0,
                financial_component: 30.0,
                average_annual_operational_loss: 2.0,
                cet1_capital: 20.0,
                at1_and_tier2_capital: 10.0,
                eligible_tlac_senior_debt: 40.0,
            },
        );
        let i = ql_portfolio::solve_cartea_jaimungal_penalva_lob_fill_hjb(
            &ql_portfolio::CarteaJaimungalPenalvaLobFillHjbSpec {
                initial_inventory: 10,
                horizon_seconds: 60.0,
                base_arrival_rate_lambda: 0.5,
                fill_decay_kappa: 1.0,
                running_inventory_penalty_phi: 0.01,
                terminal_liquidation_penalty_alpha: 0.1,
                ofi_short_term_drift: 0.02,
                adverse_selection_cost: 0.01,
            },
        );
        let j = ql_portfolio::evaluate_madhavan_abner_hill_etf_ap_arbitrage_and_tax_alpha(
            &ql_portfolio::MadhavanAbnerHillEtfApArbitrageSpec {
                etf_market_price: spot * 1.01,
                reported_inav: spot,
                futures_beta_return: 0.01,
                stale_underlying_weight: 0.4,
                ap_creation_fee_bps: 5.0,
                basket_bid_ask_spread_bps: 8.0,
                creation_unit_volatility_bps: 10.0,
                ap_risk_aversion: 0.5,
                embedded_unrealized_gain_fraction: 0.3,
                annual_redemption_turnover: 0.2,
                capital_gains_tax_rate: 0.25,
            },
        );
        let k = ql_portfolio::evaluate_grinold_qian_christopherson_ic_decay_and_timing(
            &ql_portfolio::GrinoldQianChristophersonAlphaDecaySpec {
                fast_signal_ic0: 0.1,
                fast_signal_half_life_months: 3.0,
                slow_signal_ic0: 0.08,
                slow_signal_half_life_months: 12.0,
                signal_correlation: 0.2,
                rebalance_horizon_months: 1.0,
                transaction_cost_penalty: 0.01,
                factor_active_exposures: vec![0.1, -0.05],
                factor_benchmark_returns: vec![0.02, 0.01],
                normal_factor_exposures: vec![0.05, -0.02],
            },
        );
        let l = ql_dml::evaluate_glasserman_saddlepoint_is_and_stratified_lhs_aad(
            &ql_dml::GlassermanSaddlepointIsStratifiedLhsSpec {
                spot,
                deep_otm_strike: spot * 1.3,
                risk_free_rate: r,
                volatility: vol,
                maturity: 1.0,
                num_strata: 16,
            },
        );
        a.implied_futures_rate
            + b.ig_to_default_fractional_pd
            + c.full_variance_swap_fair_vol
            + d.perpetual_russian_option_value
            + e.bates_svj_call_price
            + f.strategic_convertible_fair_value * 1e-3
            + g.mean_field_value_function_cost
            + h.floored_cet1_ratio
            + i.expected_terminal_inventory * 1e-3
            + j.net_ap_creation_redemption_profit_bps * 1e-3
            + k.total_factor_contribution
            + l.importance_sampled_call_price
            + inf
    }

    pub fn veronesi_conv_lando_gen_gatheral_corridor_live_metric(&self) -> f64 {
        self.eval_live_metric(
            Self::veronesi_conv_lando_gen_gatheral_corridor_live_metric_from_market_with_bump,
        )
    }
}
