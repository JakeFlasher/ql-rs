impl DeskWorkstation {
    pub(super) fn bcbs_irrbb_turfus_rfr_baran_mtm_bourgey_bg_live_metric_from_market_with_bump(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let spot = m.eq_spot;
        let vol = m.eq_vol.max(1e-4);
        let credit = (m.fwd_quotes.first().copied().unwrap_or(r) - r)
            .abs()
            .max(0.01);
        let inf = m.inflation_quotes.first().map(|(_, z)| *z).unwrap_or(0.023);
        let irr = evaluate_bcbs_d368_six_scenario_irrbb(&BcbsD368SixScenarioIrrbbSpec {
            bucket_midpoints_years: vec![0.5, 2.0, 5.0],
            asset_repricing_cashflows: vec![10.0 + inf, 8.0, 5.0],
            liability_repricing_cashflows: vec![7.0, 6.0, 4.0],
            baseline_zero_rates: vec![r, r + 0.002, r + 0.004],
            parallel_shock_bps: 200.0,
            short_shock_bps: 250.0,
            long_shock_bps: 100.0,
            decay_tau_years: 4.0,
            tier1_capital: 100.0,
            pass_through_deposit_beta: 0.5,
        });
        let rfr = evaluate_turfus_willems_rfr_in_arrears_caplet_smile(
            &TurfusWillemsRfrInArrearsSmileSpec {
                accrual_start_t1: 0.1,
                accrual_end_t2: 0.6,
                forward_rfr_rate: r,
                strike_rate: r * 0.9,
                discount_factor_t2: (-r * 0.6).exp(),
                sabr_alpha: vol * 0.1,
                sabr_beta: 0.5,
                sabr_rho: -0.2,
                sabr_nu: vol,
                hull_white_mean_reversion: 0.1,
                notional: 1e6,
            },
        );
        let fx_spot = 1.1 + spot * 1e-4;
        let xccy =
            evaluate_baran_bianchetti_mtm_xccy_basis_swap(&BaranBianchettiMtmXccyBasisSpec {
                spot_fx_dom_per_for: fx_spot,
                foreign_notional: 100.0,
                payment_times: vec![0.5, 1.0, 1.5],
                dom_ois_discount_factors: vec![(-r * 0.5).exp(), (-r).exp(), (-r * 1.5).exp()],
                for_xccy_discount_factors: vec![0.98, 0.96, 0.94],
                dom_forward_rates: vec![r; 3],
                for_forward_rates: vec![r - 0.005; 3],
                quoted_dom_basis_spread: credit * 0.01,
                dom_rate_vol: vol,
                fx_spot_vol: vol,
                corr_dom_rate_fx: -0.3,
            });
        let bg = evaluate_bourgey_gatheral_bergomi_guyon_expansion(
            &BourgeyGatheralBergomiGuyonSmileSpec {
                forward_price: spot,
                strike_price: spot,
                maturity: 1.0,
                initial_instantaneous_vol: vol,
                vol_of_vol_eta: vol,
                spot_vol_corr_rho: -0.5,
                hurst_exponent: 0.1,
                mean_reversion_lambda: 1.0,
            },
        );
        let coco = evaluate_feds_despiegeleer_at1_coco_dual_trigger(
            &FedsDeSpiegeleerAt1CocoDualTriggerSpec {
                notional: 100.0,
                coupon_rate: 0.08,
                maturity: 5.0,
                risk_free_rate: r,
                initial_cet1_ratio: 0.12 + credit,
                mechanical_cet1_trigger: 0.07,
                ponv_cet1_trigger: 0.05,
                supervisory_ponv_hazard_lambda: credit,
                asset_volatility: vol,
                cet1_asset_elasticity: 1.0,
                initial_stock_price: spot,
                conversion_price: spot * 0.8,
                floor_stock_price: spot * 0.2,
                existing_common_shares: 100.0,
                write_down_fraction: 0.5,
                is_equity_conversion: true,
            },
        );
        let xv = evaluate_albanese_crepey_zeron_balance_sheet_xva(
            &AlbaneseCrepeyZeronBalanceSheetXvaSpec {
                maturity: 2.0,
                num_time_steps: 8,
                risk_free_rate: r,
                cpty_hazard_rate: credit,
                cpty_recovery: 0.4,
                bank_hazard_rate: credit * 0.5,
                bank_recovery: 0.4,
                bank_liquidity_basis: credit * 0.2,
                im_funding_spread: credit,
                shareholder_hurdle_rate: 0.1,
                base_unmargined_epe: 10.0 + inf,
                base_ene: 4.0,
                simm_delta_weight: 0.6,
                simm_vega_weight: 0.4,
                simm_delta_vega_corr: 0.2,
                regulatory_capital_ratio: 0.08,
            },
        );
        let rb =
            evaluate_jacquier_chebyshev_rough_vol_surrogate(&JacquierDeepRoughVolSurrogateSpec {
                forward: spot,
                maturity: 1.0,
                initial_var_xi0: vol * vol,
                hurst_h: 0.1,
                vol_of_vol_eta: vol,
                spot_vol_corr_rho: -0.7,
                target_market_vols_3_strikes: [vol * 1.1, vol, vol * 1.05],
                log_moneyness_strikes: [-0.1, 0.0, 0.1],
            });
        let sp = evaluate_choi_li_deng_multi_asset_spread_basket(
            &ChoiLiDengMultiAssetSpreadBasketSpec {
                long_leg_forward: spot,
                long_leg_weight: 1.0,
                long_leg_vol: vol,
                short_leg_forwards: vec![spot * 0.95],
                short_leg_weights: vec![1.0],
                short_leg_vols: vec![vol * 1.1],
                corr_long_short: vec![0.4],
                corr_short_short_equicorr: 0.0,
                strike: spot * 0.02,
                maturity: 1.0,
                risk_free_rate: r,
            },
        );
        let bs = evaluate_bess_analytical_sdp_degradation_storage(
            &BessAnalyticalSdpDegradationStorageSpec {
                energy_capacity_mwh: 100.0,
                max_power_mw: 50.0,
                initial_soc_fraction: 0.5,
                min_soc_fraction: 0.1,
                max_soc_fraction: 0.9,
                charge_efficiency: 0.9,
                discharge_efficiency: 0.9,
                battery_capex_usd: 100000.0,
                rated_cycle_life: 4000.0,
                peak_mean_price_mwh: spot,
                offpeak_mean_price_mwh: spot * 0.5,
                price_volatility_mwh: spot * 0.2,
                horizon_days: 365,
                discount_rate_annual: r,
            },
        );
        let dk = evaluate_mitchell_pedersen_slow_capital_and_kratz_dark_pool(
            &MitchellPedersenKratzDarkPoolSpiralSpec {
                initial_inventory_shares: 1e5,
                reference_price: spot,
                execution_horizon_days: 5.0,
                daily_volatility: vol,
                lit_temporary_impact_eta: 1e-6,
                lit_permanent_impact_gamma: 2e-6,
                risk_aversion_lambda: 0.1,
                dark_pool_poisson_intensity: 0.3,
                dark_pool_adverse_selection_bps: 5.0,
                specialist_immediate_capital: 1e7,
                slow_moving_external_capital: 2e7,
                capital_arrival_speed_beta: 0.4,
            },
        );
        let rm = evaluate_follmer_schied_convex_risk_and_diagnostic_expectations(
            &FollmerSchiedGennaioliDiagnosticRiskSpec {
                scenario_pnl: vec![spot * 0.01, -spot * 0.02, -spot * 0.05],
                baseline_probabilities: vec![0.5, 0.3, 0.2],
                entropic_ambiguity_theta: 2.0,
                kl_divergence_budget_eta: 0.1,
                diagnostic_overreaction_theta: 1.5,
                boom_news_drift_shock: inf,
                bust_news_drift_shock: credit,
            },
        );
        let pc =
            evaluate_huge_savine_differential_pca_and_twin_dml(&HugeSavineDifferentialPcaSpec {
                state_samples: vec![vec![0.2, 2.0], vec![0.3, -1.8], vec![-0.25, 1.5]],
                payoff_samples: vec![spot, spot * 0.98, spot * 1.02],
                aad_gradient_samples: vec![vec![2.2, 0.1], vec![1.8, -0.15], vec![-2.0, 0.12]],
                twin_fd_gradient_samples: vec![vec![2.0, 0.12], vec![1.7, -0.1], vec![-1.9, 0.1]],
                retained_rank: 1,
                ridge_regularization: 1e-6,
            });
        irr.baseline_eve
            + rfr.in_arrears_caplet_pv * 1e-6
            + xccy.mtm_swap_npv_in_dom
            + bg.atm_implied_vol_second_order
            + coco.at1_coco_fair_value * 1e-3
            + xv.ftd_cva
            + rb.surrogate_smile_vols[0]
            + sp.choi_gauss_hermite_price * 1e-2
            + bs.total_bess_npv_usd * 1e-5
            + dk.kratz_schoneborn_dark_lit_cost * 1e-3
            + rm.follmer_schied_entropic_risk_measure
            + pc.truncation_gradient_mse_bound
            + inf
    }


    pub fn cheyette_caplet_adb_ndirs_zabr_qrh_cmcds_adi_live_metric(&self) -> f64 {
        let bump = if self.scenario == ScenarioKind::CreditWideningPlus100Bp {
            0.01
        } else if self.scenario == ScenarioKind::StagflationPlus150Bp {
            0.005
        } else {
            0.0
        };
        Self::cheyette_caplet_adb_ndirs_zabr_qrh_cmcds_adi_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn fabozzi_krd_cmo_pac_asquith_cb_asc470_colva_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let r = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let inf = m.inflation_quotes.first().map(|(_, v)| *v).unwrap_or(0.02);
        let k = ql_curves::evaluate_fabozzi_tuckman_key_rate_and_lsc_immunization(
            &ql_curves::FabozziKeyRateLscImmunizationSpec {
                cashflow_tenors: vec![1.0, 3.0, 5.0, 10.0],
                cashflows: vec![2.0, 2.0, 2.0, 102.0],
                zero_rates: vec![r, r + 0.002, r + 0.004, r + 0.006],
                key_rate_tenors: vec![1.0, 5.0, 10.0],
                ns_decay_lambda: 0.5 + inf,
                liability_horizon_years: 5.0,
                barbell_short_tenor: 1.0,
                barbell_long_tenor: 10.0,
                twist_slope_shock_bps: 25.0,
                butterfly_curvature_shock_bps: 15.0,
            },
        );
        let cmo = ql_fixed_income::evaluate_davidson_levin_cmo_pac_companion_waterfall(
            &ql_fixed_income::DavidsonLevinCmoPacCompanionSpec {
                initial_pool_balance: 100.0,
                gross_wac_rate: r + 0.03,
                net_coupon_rate: r + 0.02,
                num_periods: 24,
                pac_lower_psa: 100.0,
                pac_upper_psa: 300.0,
                realized_psa: 180.0 + credit_bump * 100.0,
                discount_yield: r,
            },
        );
        let cb = ql_fixed_income::evaluate_asquith_sirbu_shreve_cb_call_delay_and_dynkin_game(
            &ql_fixed_income::AsquithSirbuShreveCbGameSpec {
                firm_value: 130.0,
                stock_price: 100.0,
                conversion_ratio: 1.0,
                annual_coupon_amount: 3.0,
                annual_dividend_per_share: 1.0,
                corporate_tax_rate: 0.25,
                effective_call_price: 105.0,
                call_notice_period_years: 30.0 / 365.0,
                firm_volatility: m.eq_vol.max(0.05),
                risk_free_rate: r,
                firm_payout_rate: 0.02,
                dilution_gamma: 0.8,
            },
        );
        let asu = ql_fixed_income::evaluate_fasb_asu2024_induced_conversion_and_cpdi_oid(
            &ql_fixed_income::FasbAsu2024InducedConversionCpdiSpec {
                net_income: 12.0,
                basic_shares: 100.0,
                bond_par: 100.0,
                stated_coupon_rate: 0.03,
                comparable_noncontingent_yield: r + 0.01,
                tax_rate: 0.25,
                original_conversion_shares: 1.0,
                induced_sweetener_extra_shares: 0.05,
                induced_sweetener_cash: 1.0,
                stock_price_at_acceptance: m.eq_spot,
                maturity_years: 5.0,
            },
        );
        let modif = ql_credit::evaluate_rsm_asc470_debt_modification_and_restructuring(
            &ql_credit::RsmAsc470DebtModificationSpec {
                carrying_amount: 100.0,
                original_par: 100.0,
                original_coupon_rate: 0.03,
                original_effective_rate: r,
                modified_par: 100.0,
                modified_coupon_rate: 0.025,
                remaining_years: 5.0,
                lender_fee_paid: 1.0,
                conversion_option_fv_change: 0.5,
                market_exit_yield: r + 0.01,
            },
        );
        let colva = ql_xva::evaluate_gregory_csa_threshold_mta_and_ctd_colva(
            &ql_xva::GregoryCsaThresholdMtaCtdColvaSpec {
                time_grid: vec![1.0, 2.0, 3.0, 5.0],
                expected_mtm_profile: vec![5.0, 8.0, 10.0, 12.0],
                exposure_vol: 3.0 + m.eq_vol,
                mpor_years: 10.0 / 252.0,
                csa_threshold: 2.0,
                minimum_transfer_amount: 1.0,
                independent_amount: 0.5,
                hazard_rate: 0.02 + credit_bump,
                lgd: 0.6,
                risk_free_rate: r,
                ccy1_collateral_spread: 0.01,
                ccy2_collateral_spread: 0.008,
                collateral_spread_vol: 0.01,
            },
        );
        let evt = ql_portfolio::evaluate_embrechts_hill_pickands_and_subexponential_tail(
            &ql_portfolio::EmbrechtsHillPickandsSubexponentialSpec {
                loss_samples: vec![
                    160.0, 110.0, 82.0, 66.0, 56.0, 50.0, 46.0, 43.0, 40.0, 38.0, 36.0, 35.0,
                ],
                tail_order_k: 2,
                extreme_tail_prob: 0.01,
                portfolio_positions_count: 8,
            },
        );
        let tlf = ql_portfolio::evaluate_bouchaud_potters_power_law_cumulant_and_smile_scaling(
            &ql_portfolio::BouchaudPottersCumulantSmileSpec {
                single_period_vol: m.eq_vol,
                single_period_skewness: -0.2,
                single_period_excess_kurtosis: 3.0,
                vol_of_vol_kurtosis_component: 2.0,
                vol_decorrelation_steps: 10.0,
                horizon_steps_n: 20.0,
                log_moneyness: 0.0,
                confidence_z: 2.33,
            },
        );
        let attr = ql_portfolio::evaluate_karnosky_singer_multicurrency_and_menchero_attribution(
            &ql_portfolio::KarnoskySingerMencheroAttributionSpec {
                portfolio_asset_weights: vec![0.6, 0.4],
                benchmark_asset_weights: vec![0.5, 0.5],
                portfolio_currency_weights: vec![0.6, 0.4],
                benchmark_currency_weights: vec![0.5, 0.5],
                local_portfolio_returns: vec![0.08, 0.03],
                local_benchmark_returns: vec![0.06, 0.04],
                local_eurodollar_rates: vec![0.02, 0.025],
                base_eurodollar_rate: r,
                spot_fx_returns: vec![0.01, -0.005],
                multi_period_port_returns: vec![0.02, 0.03],
                multi_period_bench_returns: vec![0.018, 0.025],
            },
        );
        let tm = ql_portfolio::evaluate_dgtw_characteristic_and_treynor_mazuy_timing(
            &ql_portfolio::DgtwTreynorMazuyTimingSpec {
                current_weights: vec![0.6, 0.4],
                lagged_weights: vec![0.5, 0.5],
                stock_returns: vec![0.08, 0.03],
                current_char_bench_returns: vec![0.06, 0.04],
                lagged_char_bench_returns: vec![0.05, 0.04],
                portfolio_excess_series: vec![0.01, 0.02, 0.04, 0.08],
                market_excess_series: vec![0.0, 0.02, 0.04, 0.08],
            },
        );
        let bh = ql_portfolio::evaluate_brock_hommes_adaptive_belief_switching(
            &ql_portfolio::BrockHommesAdaptiveBeliefSpec {
                initial_price_deviation: 0.1,
                risk_free_rate: r,
                fundamentalist_damping_v1: 0.8,
                chartist_trend_extrapolation_g: 1.2,
                fundamentalist_info_cost_c1: 0.1,
                intensity_of_choice_beta: 8.0,
                fitness_memory_eta: 0.8,
                risk_aversion_sigma2: 1.0,
                shock_innovations: vec![0.01, -0.005, 0.003],
            },
        );
        let pen = ql_models::evaluate_penman_reoi_and_ohlson_juettner_aeg_valuation(
            &ql_models::PenmanReoiOhlsonJuettnerSpec {
                net_operating_assets_0: 100.0,
                net_financial_obligations_0: 30.0,
                operating_income_after_tax_1: 12.0,
                operating_income_after_tax_2: 13.0,
                net_financial_expense_after_tax_1: 2.0,
                wacc: r + 0.02,
                terminal_reoi_growth: 0.02,
                current_share_price: m.eq_spot,
                forward_eps_1: 5.0,
                forward_eps_2: 5.5,
                forward_dps_1: 2.0,
                perpetual_aeg_growth: 0.03,
            },
        );
        k.bond_present_value
            + cmo.pac_present_value
            + cb.perpetual_dynkin_cb_fair_value
            + cb.asquith_safety_call_trigger_stock_price * 1e-2
            + cb.conversion_value_to_call_ratio
            + asu.basic_eps
            + asu.asu2020_06_instrument_c_net_share_eps
            + asu.asu2024_04_induced_conversion_expense * 1e-2
            + asu.cpdi_projected_contingent_terminal_payment * 1e-3
            + modif.pv_modified_cashflows_at_orig_eir
            + modif.prospective_modified_eir
            + colva.ctd_multi_currency_colva
            + evt.weissman_extreme_var * 1e-3
            + tlf.bouchaud_potters_non_gaussian_var
            + attr.cumulative_active_return
            + attr.karnosky_singer_security_selection
            + attr.karnosky_singer_currency_management
            + attr.menchero_natural_scaling_multiplier * 1e-3
            + tm.treynor_mazuy_timing_gamma
            + tm.dgtw_characteristic_selectivity_cs
            + bh.terminal_price_deviation
            + pen.reoi_intrinsic_equity_value * 1e-2
            + pen.ohlson_juettner_implied_cost_of_equity
    }
    pub fn fabozzi_krd_cmo_pac_asquith_cb_asc470_colva_live_metric(&self) -> f64 {
        let bump = if self.scenario == ScenarioKind::CreditWideningPlus100Bp {
            0.01
        } else {
            0.0
        };
        Self::fabozzi_krd_cmo_pac_asquith_cb_asc470_colva_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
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
        let inf = m.inflation_quotes.first().map(|(_, z)| *z).unwrap_or(0.023);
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
        let credit_bump = if self.scenario == ScenarioKind::CreditWideningPlus100Bp {
            0.01
        } else {
            0.0
        };
        Self::veronesi_conv_lando_gen_gatheral_corridor_live_metric_from_market_with_bump(
            &self.scenario_market(),
            credit_bump,
        )
    }
    pub fn bcbs_irrbb_turfus_rfr_baran_mtm_bourgey_bg_live_metric_from_market(
        m: &MarketSnapshot,
    ) -> f64 {
        Self::bcbs_irrbb_turfus_rfr_baran_mtm_bourgey_bg_live_metric_from_market_with_bump(m, 0.0)
    }
    pub fn bcbs_irrbb_turfus_rfr_baran_mtm_bourgey_bg_live_metric(&self) -> f64 {
        let credit_bump = if self.scenario == ScenarioKind::CreditWideningPlus100Bp {
            0.01
        } else {
            0.0
        };
        Self::bcbs_irrbb_turfus_rfr_baran_mtm_bourgey_bg_live_metric_from_market_with_bump(
            &self.scenario_market(),
            credit_bump,
        )
    }
    pub fn cochrane_ftpl_g2_twist_essvi_offshore_cb_live_metric(&self) -> f64 {
        let market = self.scenario_market();
        let credit_bump = if self.scenario == ScenarioKind::CreditWideningPlus100Bp {
            0.01
        } else {
            0.0
        };
        Self::cochrane_ftpl_g2_twist_essvi_offshore_cb_live_metric_from_market(&market, credit_bump)
    }
    pub fn mf_rates_wildcard_ctd_pivot_tarf_bergomi_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let r = m.ois_quotes[0] + credit_bump;
        let spot = m.eq_spot;
        let vol = m.eq_vol.max(1e-4);
        let inf = m.inflation_quotes.first().map(|(_, z)| *z).unwrap_or(0.023);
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
}
