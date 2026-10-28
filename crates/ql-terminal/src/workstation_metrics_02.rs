impl DeskWorkstation {
    pub fn tuckman_repo_bk_fva_decs_io_po_kyle_pin_gjr_lppl_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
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
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::tuckman_repo_bk_fva_decs_io_po_kyle_pin_gjr_lppl_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn hagan_west_ctd_switch_afv_cb_kth_default_sa_cva_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);
        let hw = ql_curves::evaluate_hagan_west_monotone_convex_forward_curve(
            &ql_curves::HaganWestMonotoneConvexCurveSpec {
                knot_tenors: [0.0, 1.0, 2.0, 3.0],
                discrete_forwards: [r, r + 0.008, r + 0.012],
                eval_tenor: 1.4,
            },
        );
        let ctd = ql_fixed_income::evaluate_fabozzi_treasury_futures_ctd_and_switch_option(
            &ql_fixed_income::FabozziTreasuryFuturesCtdSwitchSpec {
                bond_coupons: [0.06, 0.045],
                bond_maturities: [7.0, 9.5],
                bond_clean_prices: [101.0 - r * 20.0, 94.5 - r * 25.0],
                bond_modified_durations: [5.8, 7.6],
                futures_price: 100.2 - r * 15.0,
                delivery_horizon_years: 0.25,
                repo_rate: r,
                yield_volatility: 0.01,
            },
        );
        let afv = ql_fixed_income::evaluate_ayache_forsyth_vetzal_default_coupled_cb(
            &ql_fixed_income::AyacheForsythVetzalConvertibleSpec {
                spot_price: spot,
                bond_par: 100.0,
                coupon_rate: 0.04,
                conversion_ratio: 1.0,
                maturity_years: 3.0,
                risk_free_rate: r,
                dividend_yield: 0.015,
                equity_volatility: vol,
                hazard_rate: 0.025 + credit_bump,
                bond_recovery_rate: 0.4,
                equity_default_jump_loss_eta: 0.7,
            },
        );
        let kth = ql_credit::evaluate_lando_schonbucher_kth_to_default_basket(
            &ql_credit::LandoSchonbucherBasketDefaultSpec {
                obligor_hazard_rates: [
                    0.015 + credit_bump,
                    0.02 + credit_bump,
                    0.025 + credit_bump,
                    0.03 + credit_bump,
                ],
                factor_loading_beta: 0.5,
                recovery_rate: 0.4,
                risk_free_rate: r,
                maturity_years: 5.0,
            },
        );
        let sacva = ql_xva::evaluate_gregory_sa_cva_and_euler_netting_allocation(
            &ql_xva::GregorySaCvaEulerNettingSpec {
                cva_delta_sensitivities: [10.0 + r * 10.0, 8.0],
                cva_hedge_sensitivities: [6.0, 5.0],
                delta_risk_weights: [0.05, 0.06],
                intra_bucket_corr_rho: 0.5,
                cva_vega_sensitivity: 4.0 + vol * 5.0,
                vega_risk_weight: 0.1,
                subportfolio_exposures: [20.0, 15.0, 10.0],
                exposure_corr_3x3: [[1.0, 0.3, 0.1], [0.3, 1.0, 0.2], [0.1, 0.2, 1.0]],
                cpty_hazard_rate: 0.02 + credit_bump,
                cpty_lgd: 0.6,
                horizon_years: 3.0,
            },
        );
        let kirk = ql_commodities::evaluate_eydeland_gibson_schwartz_and_kirk_spread(
            &ql_commodities::EydelandGibsonSchwartzKirkSpreadSpec {
                spot_price: 55.0 + inflation * 50.0,
                initial_convenience_yield: 0.06,
                mean_reversion_kappa: 1.2,
                long_run_convenience_yield: 0.05,
                spot_volatility: 0.32,
                convenience_yield_vol: 0.20,
                spot_cy_correlation: 0.4,
                risk_free_rate: r,
                maturity_years: 1.0,
                fuel_futures_price: 6.0,
                heat_rate_multiplier: 7.5,
                fixed_strike_cost: 5.0,
                fuel_volatility: 0.28,
                power_fuel_correlation: 0.6,
            },
        );
        let fx = ql_fx::evaluate_clark_wystup_fx_vanna_volga_smile(
            &ql_fx::ClarkWystupFxVannaVolgaSmileSpec {
                spot_fx: 1.10 + r * 0.1,
                domestic_rate: r,
                foreign_rate: 0.015,
                expiry_years: 1.0,
                atm_vol: 0.10 + vol * 0.1,
                risk_reversal_25d: 0.012,
                butterfly_25d: 0.004,
                target_strike: 1.14,
            },
        );
        let nap = ql_exotics::evaluate_bouzoubaa_napoleon_and_reverse_cliquet(
            &ql_exotics::BouzoubaaNapoleonReverseCliquetSpec {
                period_returns: vec![0.03, -0.04 - credit_bump, 0.02, -0.025],
                napoleon_fixed_coupon: 0.08,
                global_floor: 0.0,
                local_cap: 0.04,
                local_floor: -0.04,
                forward_volatility: vol,
                forward_skew: -0.15,
                risk_free_rate: r,
                maturity_years: 2.0,
            },
        );
        let tc = ql_portfolio::evaluate_grinold_qian_transfer_coefficient_and_flam(
            &ql_portfolio::GrinoldQianTransferCoefficientFlAmSpec {
                information_coefficient_ic: 0.06,
                breadth_br: 100.0,
                target_active_risk: 0.04 + r * 0.1,
                residual_volatilities: [0.15, 0.20, 0.18],
                alpha_forecasts: [0.03, 0.02, -0.025],
                constrained_active_weights: [0.12, 0.05, -0.08],
            },
        );
        let ep = ql_portfolio::evaluate_meucci_relative_entropy_view_pooling(
            &ql_portfolio::MeucciEntropyPoolingViewSpec {
                prior_probabilities: [0.25, 0.25, 0.25, 0.25],
                scenario_returns: [-0.04, 0.01, 0.03, 0.08 + r * 0.1],
                target_view_return: 0.035,
                view_confidence: 0.75,
            },
        );
        let krr = ql_dml::evaluate_hastie_kernel_ridge_and_exact_loocv(
            &ql_dml::HastieKernelRidgeLoocvSpec {
                feature_x: [-1.0, -0.3, 0.4, 1.1],
                target_y: [0.8 + r, 0.2, 0.5, 1.3],
                rbf_bandwidth_ell: 0.8,
                ridge_penalty_lambda: 0.15,
            },
        );
        let eva = ql_models::evaluate_koller_mckinsey_kvd_dcf_and_eva_valuation(
            &ql_models::KollerMckinseyKvdEvaValuationSpec {
                invested_capital_0: 500.0,
                noplat_1: 75.0 + spot * 0.05,
                ronic: 0.16,
                wacc: 0.09 + r * 0.2,
                perpetual_growth_g: 0.04,
                net_debt: 150.0,
                diluted_shares: 50.0,
            },
        );
        hw.eval_discount_factor
            + ctd.switch_adjusted_theoretical_futures * 0.01
            + afv.afv_convertible_fair_value * 0.01
            + kth.first_to_default_spread_bps * 0.001
            + sacva.total_sa_cva_capital
            + kirk.kirk_spark_spread_call_pv * 0.1
            + fx.vanna_volga_call_price * 10.0
            + nap.napoleon_capital_protected_note_pv
            + tc.expected_constrained_alpha * 10.0
            + ep.posterior_expected_return * 10.0
            + krr.loocv_shortcut_mse
            + eva.intrinsic_share_price * 0.1
    }
    pub fn hagan_west_ctd_switch_afv_cb_kth_default_sa_cva_live_metric(&self) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::hagan_west_ctd_switch_afv_cb_kth_default_sa_cva_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn brigo_csa_ctd_callable_oas_jlt_corridor_lsm_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
        let vol = m.eq_vol.max(0.15);

        let csa = ql_curves::evaluate_brigo_gregory_multicurrency_csa_ctd(
            &ql_curves::BrigoGregoryMultiCurrencyCsaCtdSpec {
                domestic_ois_rate: r,
                foreign_ois_rate: r - 0.012,
                xccy_basis_spread: -0.0025 - credit_bump * 0.2,
                csa_spread_volatility: 0.0065 + vol * 0.01,
                spot_fx: 1.085,
                maturity_years: 5.0,
                promised_cashflow: 100.0,
            },
        );
        let oas = ql_fixed_income::evaluate_fabozzi_callable_putable_oas_and_convexity(
            &ql_fixed_income::FabozziCallablePutableOasSpec {
                initial_short_rate: r,
                rate_drift_per_year: 0.002,
                short_rate_vol: 0.18 + vol * 0.1,
                oas_spread: 0.006 + credit_bump,
                coupon_rate: 0.055,
                call_strike_price: 100.5,
                put_strike_price: 99.5,
                maturity_years: 3.0,
                yield_shift_dy: 0.0025,
            },
        );
        let jlt = ql_credit::evaluate_lando_jlt_markov_rating_migration(
            &ql_credit::LandoJltMarkovMigrationSpec {
                ig_to_hy_rate: 0.045 + credit_bump * 2.0,
                ig_to_default_rate: 0.002 + credit_bump * 0.5,
                hy_to_ig_rate: 0.030,
                hy_to_ccc_rate: 0.080 + credit_bump * 2.0,
                hy_to_default_rate: 0.025 + credit_bump,
                ccc_to_hy_rate: 0.040,
                ccc_to_default_rate: 0.140 + credit_bump * 3.0,
                risk_premium_multiplier_pi: 1.45,
                recovery_rate: 0.40,
                risk_free_rate: r,
                horizon_years: 3.0,
            },
        );
        let corr_vs = ql_vol::evaluate_gatheral_bergomi_variance_swap_and_corridor(
            &ql_vol::GatheralBergomiVarianceSwapCorridorSpec {
                forward_price: spot,
                risk_free_rate: r,
                maturity_years: 1.0,
                atm_vol: vol,
                skew_slope_beta: -0.15,
                smile_curvature_gamma: 0.08,
                strike_grid: vec![spot * 0.80, spot * 0.90, spot, spot * 1.10, spot * 1.20],
                corridor_lower_barrier: spot * 0.85,
                corridor_upper_barrier: spot * 1.15,
            },
        );
        let lsm = ql_pde::evaluate_glasserman_lsm_and_rogers_dual_bound(
            &ql_pde::GlassermanLsmDualUpperBoundSpec {
                spot_price: spot,
                strike_price: 100.0,
                risk_free_rate: r,
                volatility: vol,
                maturity_years: 1.0,
                shock_paths_t1: [-1.35, -0.75, -0.25, 0.25, 0.75, 1.35],
                shock_paths_t2: [-0.95, 0.85, -0.45, 0.45, -0.85, 0.95],
            },
        );
        let lob = ql_portfolio::evaluate_cartea_jaimungal_lob_market_making(
            &ql_portfolio::CarteaJaimungalLobMarketMakingSpec {
                mid_price: spot,
                current_inventory_q: 3.0,
                running_inventory_penalty_phi: 0.02,
                terminal_inventory_penalty_alpha: 0.05,
                risk_aversion_gamma: 0.10,
                asset_volatility: vol,
                order_arrival_baseline_a: 12.0,
                lob_depth_decay_kappa: 1.5,
                remaining_horizon_tau: 0.5,
            },
        );
        let clm = ql_portfolio::evaluate_campbell_lo_mackinlay_vr_and_campbell_shiller(
            &ql_portfolio::CampbellLoMackinlayVrPresentValueSpec {
                returns: vec![
                    0.012,
                    0.015 - credit_bump,
                    -0.004,
                    0.009,
                    0.014,
                    -0.003,
                    0.011,
                    0.013,
                ],
                steady_state_dividend_yield: 0.032 + r * 0.1,
                expected_dividend_growth: 0.045 + inflation * 0.2,
                expected_discount_rate: 0.078 + r * 0.5,
                dividend_growth_ar1_phi: 0.35,
                discount_rate_ar1_phi: 0.85,
            },
        );
        let dsr = ql_dml::evaluate_lopez_de_prado_deflated_sharpe_and_purged_cv(
            &ql_dml::LopezDePradoDsrPurgedCvSpec {
                observed_sharpe_ratio: 1.45 - credit_bump * 5.0,
                sample_length_t: 60.0,
                return_skewness: -0.65,
                return_kurtosis: 4.5,
                num_independent_trials_k: 25.0,
                trials_sharpe_std: 0.45 + vol * 0.1,
                total_cv_samples_n: 1000.0,
                cv_folds_k: 5.0,
                label_overlap_horizon_h: 5.0,
                embargo_fraction_pct: 0.01,
            },
        );
        let erc = ql_portfolio::evaluate_roncalli_spinu_erc_risk_parity(
            &ql_portfolio::RoncalliSpinuErcRiskParitySpec {
                covariance_3x3: [
                    [vol * vol, 0.008, 0.002],
                    [0.008, 0.0225 + credit_bump * 0.1, 0.003],
                    [0.002, 0.003, 0.0064],
                ],
                target_risk_budgets: [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            },
        );
        let ilm = ql_portfolio::evaluate_ilmanen_carry_rolldown_and_vmc_factors(
            &ql_portfolio::IlmanenCarryRolldownVmcFactorSpec {
                current_yield_yt: r + 0.015,
                rolled_horizon_yield: r + 0.011,
                repo_financing_rate: r,
                modified_duration: 7.5,
                bond_convexity: 68.0,
                expected_yield_change: 0.001 + credit_bump * 0.2,
                yield_volatility: 0.0085 + vol * 0.01,
                value_style_sharpe: 0.45,
                momentum_style_sharpe: 0.50,
                carry_style_sharpe: 0.48,
                value_momentum_corr_rho: -0.45,
            },
        );
        let pen = ql_models::evaluate_penman_nissim_dupont_and_reoi_valuation(
            &ql_models::PenmanNissimDuPontReoiValuationSpec {
                net_operating_assets_0: 500.0,
                net_financial_obligations_0: 180.0,
                sales_revenue_1: 650.0 + spot * 0.5,
                after_tax_operating_income_1: 72.0 + inflation * 50.0,
                after_tax_net_financial_expense_1: 9.0 + credit_bump * 100.0,
                required_return_operations_rho: 0.09 + r * 0.2,
                perpetual_growth_g: 0.03,
            },
        );
        let mc = ql_models::evaluate_ljungqvist_sargent_mccall_bellman_search(
            &ql_models::LjungqvistSargentMccallSearchSpec {
                offer_states: [40.0, 55.0, 72.0, 95.0 + spot * 0.05],
                offer_probabilities: [0.25, 0.35, 0.25, 0.15],
                waiting_compensation_c: 32.0 + inflation * 20.0,
                discount_factor_beta: (1.0 / (1.0 + r)).clamp(0.80, 0.99),
            },
        );

        csa.ctd_csa_discounted_pv * 0.01
            + oas.callable_bond_fair_value * 0.01
            + jlt.ig_credit_spread_bps * 0.001
            + corr_vs.replicated_volatility_strike
            + lsm.lsm_control_variate_price * 0.01
            + lob.reservation_mid_price * 0.01
            + clm.equilibrium_log_dividend_price_ratio * 0.1
            + dsr.deflated_sharpe_ratio_dsr
            + erc.erc_portfolio_volatility
            + ilm.total_expected_excess_return
            + pen.intrinsic_common_equity_value * 0.001
            + mc.reservation_threshold_w_bar * 0.01
    }
    pub fn brigo_csa_ctd_callable_oas_jlt_corridor_lsm_live_metric(&self) -> f64 {
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::brigo_csa_ctd_callable_oas_jlt_corridor_lsm_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn brigo_nss_krd_tips_floor_rmv_triangle_sticky_lv_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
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
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::brigo_nss_krd_tips_floor_rmv_triangle_sticky_lv_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn hagan_west_tension_pac_cmo_fama_mac_beth_asvi_bgk_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inflation = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump + inflation * 0.05;
        let spot = m.eq_spot.max(50.0);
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
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::hagan_west_tension_pac_cmo_fama_mac_beth_asvi_bgk_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
}
