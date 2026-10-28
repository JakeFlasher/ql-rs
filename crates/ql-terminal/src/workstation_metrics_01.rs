impl DeskWorkstation {
    fn krd_lpi_coco_bergomi2f_cgmy_gueant_meucci_live_metric(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let r = m.ois_quotes[0] + credit_bump;
        let bg = ql_models::evaluate_bergomi_forward_start_and_var_strip(
            &ql_models::BergomiForwardStartAndVarStripSpec {
                params: ql_models::Bergomi2FParams {
                    xi0: m.eq_vol * m.eq_vol,
                    omega: 1.0,
                    theta: 0.5,
                    k1: 1.2,
                    k2: 2.4,
                    rho12: 0.2,
                    rho_s1: -0.5,
                    rho_s2: -0.3,
                },
                xi_long_run: m.eq_vol * m.eq_vol,
                xi_curve_decay: 1.0,
                forward_start_t1: 0.0,
                expiry_t2: 1.0,
                log_moneyness_k: 0.0,
            },
        )
        .forward_start_implied_vol
        .val();
        let levy = cos_levy_price(
            &VarianceGamma {
                sigma: m.eq_vol.max(1e-4),
                nu: 0.2,
                theta: -0.1,
            },
            m.eq_spot,
            m.eq_spot,
            r,
            0.01,
            1.0,
            ql_instruments::OptionType::Call,
            128,
        )
        .val();
        let cg = evaluate_cgmy_fractional_fft_and_pide(&ql_levy::CgmyFractionalFftAndPideSpec {
            spot: m.eq_spot,
            strikes: vec![m.eq_spot],
            risk_free_rate: r,
            dividend_yield: 0.01,
            expiry: 1.0,
            process: CgmyProcess {
                sigma: m.eq_vol.max(1e-4),
                c: 0.5,
                g: 5.0,
                m: 5.0,
                y: 0.7,
            },
            damping_alpha: 1.0,
            fourier_step_eta: 0.1,
            log_strike_step_lambda: 0.1,
            small_jump_cutoff_eps: 1e-4,
        })
        .frft_call_prices
        .first()
        .copied()
        .unwrap_or(0.0)
        .val();
        let mm = ql_portfolio::solve_gueant_lehalle_bounded_market_making(
            &ql_portfolio::GueantLehalleMarketMakingSpec {
                max_inventory_q: 2,
                current_inventory_q: 0,
                horizon: 1.0,
                num_time_steps: 4,
                volatility: m.eq_vol.max(1e-4),
                risk_aversion_gamma: 0.5,
                intensity_decay_k: 1.5,
                base_intensity_a: 2.0,
                terminal_inventory_penalty: 0.1,
                adverse_selection_zeta: 0.0,
            },
        )
        .current_optimal_bid_offset
        .val();
        let bl = ql_portfolio::solve_meucci_idzorek_black_litterman_and_plausibility(
            &ql_portfolio::MeucciIdzorekBlackLittermanSpec {
                covariance: vec![vec![0.04, 0.01], vec![0.01, 0.09]],
                market_weights: vec![0.6, 0.4],
                risk_aversion_lambda: 2.5,
                tau: 0.05,
                view_matrix_p: vec![vec![1.0, -1.0]],
                view_returns_q: vec![0.03],
                view_confidences: vec![0.65],
            },
        )
        .mahalanobis_plausibility_squared
        .val();
        let coco =
            price_despiegeleer_coco_and_mandatory_convertible(&DeSpiegeleerCoCoMandatoryConvSpec {
                notional: 100.0,
                spot: m.eq_spot,
                risk_free_rate: r,
                dividend_yield: 0.01,
                credit_spread: 0.02,
                maturity: 2.0,
                coupon_rate: 0.05,
                coupon_freq: 2,
                decs_lower_strike: 90.0,
                decs_upper_strike: 110.0,
                vol_lower_strike: m.eq_vol,
                vol_upper_strike: m.eq_vol,
                coco_cet1_trigger_spot: 70.0,
                coco_ponv_trigger_spot: 50.0,
                coco_conversion_floor_price: 60.0,
                coco_equity_vol: m.eq_vol,
            })
            .dual_trigger_coco_value
            .val();
        // Four remaining cross-domain pillars are evaluated on the same
        // live market snapshot (and credit bump) as the existing telemetry.
        let krd = analyze_tuckman_key_rate_durations_and_pca_hedge(&TuckmanKeyRateDurationSpec {
            nss_curve: NelsonSiegelSvensson {
                reference_date: m.ref_date,
                beta0: r + 0.01,
                beta1: -0.01,
                beta2: 0.02,
                beta3: -0.005,
                tau1: 1.5,
                tau2: 4.0,
            },
            cashflow_times: vec![1.0, 2.0, 3.0, 5.0],
            cashflow_amounts: vec![2.0, 2.0, 2.0, 102.0],
            key_rate_tenors: vec![1.0, 2.0, 5.0, 10.0],
            pca_decay_lambda: 0.25,
            benchmark_hedge_tenors: [2.0, 5.0, 10.0],
        })
        .dirty_price
        .val();
        let lpi =
            price_brigo_mercurio_yoy_and_lpi_market_model(&BrigoMercurioInflationMarketModelSpec {
                notional: 1_000_000.0,
                base_cpi: 100.0,
                payment_times: vec![1.0, 2.0, 3.0],
                forward_cpis: vec![102.0, 104.0, 106.0],
                nominal_forward_rates: vec![r; 3],
                nominal_discount_factors: vec![(-r).exp(), (-2.0 * r).exp(), (-3.0 * r).exp()],
                forward_cpi_vols: vec![m.eq_vol; 3],
                nominal_forward_vols: vec![m.eq_vol * 0.5; 3],
                inter_maturity_cpi_corr: 0.5,
                nominal_cpi_corr: 0.2,
                lpi_floor: -0.02,
                lpi_cap: 0.03,
                fixed_swap_rate: 0.02 + credit_bump,
            })
            .fimm_convexity_adjusted_lpi_swap_npv
            .val();
        let cdo =
            price_okane_bespoke_tranche_and_student_t_basket(&OKaneBespokeBaseCorrelationSpec {
                index_detachments: vec![0.03, 0.07, 0.10, 0.15],
                index_base_correlations: vec![0.35, 0.40, 0.45, 0.50],
                index_expected_loss: 0.04 + credit_bump,
                bespoke_hazard_rates: vec![0.02 + credit_bump; 5],
                bespoke_recovery_rate: 0.4,
                bespoke_attachment: 0.03,
                bespoke_detachment: 0.10,
                strike_mapping_exponent_gamma: 1.0,
                student_t_dof_nu: 6.0 + 10.0 * credit_bump,
                maturity: 5.0,
                risk_free_rate: r,
            })
            .student_t_copula_senior_tranche_loss
            .val();
        let fx = evaluate_wystup_fx_accumulator_and_dcd(&WystupFxStructuredProductSpec {
            spot: m.eq_spot,
            accumulator_strike: m.eq_spot * 0.95,
            knockout_barrier: m.eq_spot * 1.10,
            downside_gearing: 2.0,
            domestic_rate: r,
            foreign_rate: 0.01,
            volatility: m.eq_vol.max(1e-4),
            fixing_times: vec![0.25, 0.5, 0.75, 1.0],
            guaranteed_fixings: 1,
            dcd_conversion_strike: m.eq_spot,
            dcd_tenor: 1.0,
        })
        .total_accumulator_npv
        .val();
        let pde = ql_pde::solve_rannacher_crank_nicolson_sinh_pde(&ql_pde::RannacherSinhPdeSpec {
            spot: m.eq_spot,
            strike: m.eq_spot,
            volatility: m.eq_vol.max(1e-4),
            risk_free_rate: r,
            dividend_yield: 0.01,
            expiry: 1.0,
            is_call: true,
            n_space: 31,
            n_time: 8,
            rannacher_steps: 2,
            sinh_concentration: 0.15,
        })
        .pde_price
        .val();
        let mot =
            ql_ad::solve_mot_super_replication_bounds_and_ift(&ql_ad::MotSuperReplicationIftSpec {
                support_grid: vec![0.8, 1.0, 1.2],
                marginal_t1_probs: vec![0.2, 0.5, 0.3],
                marginal_t2_probs: vec![0.25, 0.5, 0.25],
                forward_start_strike: 0.95 + 0.001 * credit_bump,
                entropic_regularization_eps: 0.02,
            })
            .entropic_mot_price
            .val();
        let exotic = ql_dml::evaluate_ift_calibrated_exotic_quote_hedge(
            &ql_dml::IftCalibratedExoticHedgeSpec {
                spot: m.eq_spot,
                risk_free_rate: r,
                expiry: 1.0,
                calibration_strikes: [0.9 * m.eq_spot, m.eq_spot, 1.1 * m.eq_spot],
                market_implied_vols: [m.eq_vol * 1.1, m.eq_vol, m.eq_vol * 1.05],
                exotic_strike: 1.05 * m.eq_spot,
                exotic_power_p: 1.2,
            },
        )
        .exotic_option_price
        .val();
        let revolve = ql_ad::execute_savine_revolve_checkpointed_adjoint(
            &ql_ad::SavineRevolveCheckpointSpec {
                num_time_steps: 8,
                num_checkpoints: 2,
                initial_spot: m.eq_spot,
                drift_rate: r,
                volatility: m.eq_vol.max(1e-4),
                mean_reversion_kappa: 0.5,
                dt: 0.125,
                strike: m.eq_spot,
            },
        )
        .terminal_option_payoff_value
        .val();
        monotone_convex_clark_saccr_rvol_cartea_live_metric(m, credit_bump)
            + bg
            + levy
            + cg
            + mm
            + bl
            + coco
            + krd * 1e-4
            + lpi * 1e-6
            + cdo
            + fx
            + pde
            + mot
            + exotic
            + revolve
    }
    pub fn mbs_io_po_rmv_mo_xva_dilution_sig_garch_pot_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let inf = m.inflation_quotes.first().map(|(_, z)| *z).unwrap_or(0.023);
        let ie_growth = (0.02 + 0.25 * (inf - 0.023)).clamp(0.005, 0.045);
        let mbs_cpr = (0.06 + 0.5 * (inf - 0.023)).clamp(0.02, 0.20);
        let mbs = ql_fixed_income::analyze_davidson_levin_mbs_io_po_strips(
            &ql_fixed_income::DavidsonLevinIoPoStripMbsSpec {
                notional: 100.0,
                wac_annual: 0.065,
                pass_through_coupon_annual: 0.06,
                current_mortgage_rate: m.ois_quotes[0] + credit_bump,
                discount_rate_annual: m.ois_quotes[0],
                remaining_months: 24,
                loan_age_months: 12,
                turnover_base_cpr: mbs_cpr,
                max_refi_cpr: 0.4,
                refi_slope: 80.0,
                refi_threshold_spread: 0.005,
                burnout_exponent: 1.0,
                rate_bump_bps: 1.0,
            },
        );
        let bond = ql_credit::analyze_duffie_singleton_rmv_rfv_and_cds_basis(
            &ql_credit::DuffieSingletonRecoveryAndCdsBasisSpec {
                face_value: 100.0,
                coupon_rate_annual: 0.05,
                payment_freq_per_year: 2,
                maturity_years: 3.0,
                risk_free_rate: m.ois_quotes[0],
                hazard_rate: 0.02 + credit_bump,
                recovery_rate: 0.4,
                market_bond_price: 98.0,
                repo_funding_spread: 0.005,
            },
        );
        let mo = ql_xva::compute_crepey_bielecki_marshall_olkin_bilateral_xva(
            &ql_xva::CrepeyBieleckiMarshallOlkinBilateralXvaSpec {
                times: vec![0.5, 1.0],
                expected_positive_exposure: vec![1.0, 1.0],
                expected_negative_exposure: vec![0.5, 0.5],
                risk_free_rate: m.ois_quotes[0],
                lambda_institution_idio: 0.01,
                lambda_counterparty_idio: 0.02,
                lambda_common_shock_12: 0.01 + credit_bump,
                recovery_institution: 0.4,
                recovery_counterparty: 0.4,
                recovery_counterparty_simultaneous: 0.3,
                gap_exposure_multiplier: 0.2,
                funding_borrowing_spread: 0.01,
                funding_lending_spread: 0.005,
            },
        );
        let cb = ql_fixed_income::price_sirbu_shreve_dilution_and_makewhole_convertible(
            &ql_fixed_income::SirbuShreveDilutionMakeWholeConvertibleSpec {
                spot: m.eq_spot,
                volatility: m.eq_vol,
                risk_free_rate: m.ois_quotes[0],
                dividend_yield: 0.0,
                credit_spread: 0.02 + credit_bump,
                maturity_years: 2.0,
                par_value: 100.0,
                coupon_rate_annual: 0.03,
                conversion_ratio: 0.8,
                existing_shares_millions: 100.0,
                convertible_issue_count_millions: 10.0,
                debt_relief_retention_fraction: 0.0,
                call_price: 105.0,
                soft_call_trigger_spot: 110.0,
                make_whole_max_bonus_shares: 0.2,
                make_whole_time_decay: 0.2,
                make_whole_moneyness_decay: 0.3,
                tree_steps: 8,
            },
        );
        let sig = ql_models::evaluate_bayer_oberhauser_signature_option_pricing(
            &ql_models::BayerHorvathOberhauserPathSignatureSpec {
                time_grid: vec![0.0, 0.5, 1.0],
                sample_paths: vec![vec![m.eq_spot, m.eq_spot * 1.01, m.eq_spot]],
                strike: m.eq_spot,
                discount_factor: (-m.ois_quotes[0]).exp(),
                ridge_lambda: 1e-6,
            },
        );
        let hn = ql_vol::evaluate_heston_nandi_and_tsay_dcc_garch(
            &ql_vol::HestonNandiTsayDccGarchSpec {
                spot: m.eq_spot,
                strike: m.eq_spot,
                daily_risk_free_rate: m.ois_quotes[0] / 252.0,
                days_to_maturity: 30,
                initial_daily_variance: m.eq_vol * m.eq_vol / 252.0,
                omega: 1e-5,
                alpha: 0.05,
                beta: 0.9,
                gamma_asymmetry: 0.2,
                asset1_returns: vec![0.01],
                asset2_returns: vec![0.008],
                dcc_a: 0.02,
                dcc_b: 0.95,
            },
        );
        let pot = ql_portfolio::evaluate_mcneil_embrechts_pot_gpd_and_christoffersen_backtest(
            &ql_portfolio::McNeilEmbrechtsPotGpdBacktestSpec {
                historical_losses: vec![1.0, 2.0, 3.0, 4.0, 5.0],
                threshold_u: 1.0,
                confidence_alpha: 0.95,
                spectral_risk_aversion_k: 2.0,
                backtest_var_threshold: 3.0,
            },
        );
        let rie = ql_portfolio::solve_potters_bouchaud_rie_nonlinear_shrinkage(
            &ql_portfolio::PottersBouchaudRieCovarianceSpec {
                sample_covariance: vec![vec![0.04 + credit_bump, 0.01], vec![0.01, 0.09]],
                num_observations_t: 100,
            },
        );
        let pin = ql_portfolio::evaluate_ohara_ekop_kyle_microstructure_and_etf_band(
            &ql_portfolio::OharaEkopKyleMicrostructureSpec {
                fundamental_value_std: 1.0,
                noise_trader_volume_std: 2.0,
                alpha_info_event_prob: 0.2,
                delta_bad_news_prob: 0.4,
                mu_informed_arrival_rate: 1.0,
                epsilon_uninformed_buy_rate: 2.0,
                epsilon_uninformed_sell_rate: 2.0,
                fundamental_low: 95.0,
                fundamental_high: 105.0,
                position_value: 100.0,
                return_vol_daily: 0.02,
                z_score_alpha: 2.0,
                mean_relative_spread: 0.01,
                std_relative_spread: 0.002,
                etf_price: m.eq_spot,
                etf_inav: 100.0,
                ap_creation_fee_bps: 5.0,
                basket_spread_bps: 2.0,
                etf_spread_bps: 3.0,
            },
        );
        let gp = ql_portfolio::solve_garleanu_pedersen_dynamic_aim_portfolio(
            &ql_portfolio::GarleanuPedersenDynamicAimPortfolioSpec {
                covariance: vec![vec![0.04, 0.01], vec![0.01, 0.09]],
                current_weights: vec![0.5, 0.5],
                slow_alpha_vector: vec![0.03, 0.02],
                fast_alpha_vector: vec![0.01, 0.02],
                slow_mean_reversion_phi: 0.1,
                fast_mean_reversion_phi: 0.5,
                risk_aversion_gamma: 2.0,
                transaction_cost_kappa: 0.1,
                discount_rate_r: m.ois_quotes[0],
            },
        );
        let br = ql_portfolio::evaluate_bacon_carino_brinson_and_karnosky_singer_attribution(
            &ql_portfolio::BaconCarinoMultiPeriodBrinsonSpec {
                portfolio_weights_by_period: vec![vec![0.5, 0.5]],
                benchmark_weights_by_period: vec![vec![0.5, 0.5]],
                portfolio_returns_by_period: vec![vec![0.1, 0.02]],
                benchmark_returns_by_period: vec![vec![0.08, 0.01]],
                fx_spot_returns_by_sector: vec![0.01],
                foreign_cash_rates_by_sector: vec![0.02],
                domestic_cash_rate: m.ois_quotes[0],
            },
        );
        let ie = ql_ad::solve_penman_damodaran_riv_aeg_and_implied_erp_ift(
            &ql_ad::PenmanDamodaranResidualIncomeIerpSpec {
                initial_book_value: 100.0,
                forecast_roe_schedule: vec![0.12, 0.11],
                payout_ratio_schedule: vec![0.4, 0.4],
                terminal_roe: 0.1,
                terminal_growth_rate: ie_growth,
                risk_free_rate: m.ois_quotes[0],
                equity_beta: 1.1,
                observed_market_price: 110.0,
            },
        );
        mbs.io_strip_price
            + bond.raw_cds_bond_basis
            + mo.total_bilateral_xva
            + cb.make_whole_enhanced_price
            + sig.signature_linear_functional_price
            + hn.heston_nandi_call_price
            + pot.pot_gpd_expected_shortfall
            + rie.rie_portfolio_variance
            + pin.ekop_pin
            + gp.next_period_optimal_weights[0]
            + br.carino_linked_selection_total
            + ie.implied_erp
    }
    fn rkhs_fmm_vv_lsv_jlt_ctd_qrh_parisian_aid_nco_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rk = ql_curves::calibrate_filipovic_rkhs_smooth_yield_curve(
            &ql_curves::FilipovicRkhsYieldCurveSpec {
                cashflow_times: vec![1.0, 2.0],
                instrument_cashflow_matrix: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
                instrument_dirty_prices: vec![m.ois_quotes[0], m.ois_quotes[1]],
                decay_alpha: 1.0,
                ridge_penalty_lambda: 1e-8,
                query_times: vec![1.0, 2.0],
            },
        );
        let fmm = ql_rates::price_lyashenko_mercurio_fmm_caplet_and_swaption(
            &ql_rates::LyashenkoMercurioFmmSpec {
                notional: 1.0,
                exercise_time_t0: 1.0,
                period_accruals: vec![0.5, 0.5],
                forward_rates: vec![m.ois_quotes[1], m.ois_quotes[1]],
                discount_factors: vec![0.98, 0.96],
                fmm_volatilities: vec![m.eq_vol, m.eq_vol],
                displacement_shift: 0.0,
                inter_period_correlation_decay: 1.0,
                strike: m.ois_quotes[1],
                is_payer_or_caplet: true,
            },
        );
        let vv = ql_fx::evaluate_castagna_full_vanna_volga_hedge_and_barrier(
            &ql_fx::CastagnaFullVannaVolgaHedgeSpec {
                spot: m.eq_spot,
                r_dom: m.ois_quotes[0],
                r_for: 0.01,
                expiry: 1.0,
                atm_vol: m.eq_vol,
                rr_25d: 0.0,
                bf_25d: 0.0,
                target_strike: m.eq_spot,
                knockout_barrier: m.eq_spot * 1.2,
                unwind_attenuation_factor: 0.5,
                is_up_and_out: true,
                is_call: true,
            },
        );
        let lsv = ql_vol::evaluate_guyon_markovian_projection_lsv_smile(
            &ql_vol::GuyonMarkovianProjectionLsvSpec {
                forward: 100.0,
                strike: 100.0,
                expiry: 1.0,
                forward_start_t1: 0.25,
                atm_vol: m.eq_vol,
                market_atm_skew: -0.1,
                market_atm_curvature: 0.1,
                sv_v0: m.eq_vol * m.eq_vol,
                sv_kappa: 1.0,
                sv_eta: 0.3,
                sv_rho: -0.5,
                sv_mixing_weight_eta: 0.5,
            },
        );
        let jlt = ql_credit::evaluate_jlt_rating_migration_and_crcva(
            &ql_credit::JarrowLandoTurnbullRatingMigrationSpec {
                initial_rating_index: 0,
                physical_generator_4x4: [
                    [-0.1, 0.08, 0.01, 0.01],
                    [0.02, -0.08, 0.04, 0.02],
                    [0.0, 0.02, -0.05, 0.03],
                    [0.0, 0.0, 0.0, 0.0],
                ],
                risk_premium_multipliers: [1.0, 1.1, 1.2],
                recovery_rate: 0.4,
                risk_free_rate: m.ois_quotes[0],
                maturity: 5.0,
                base_coupon_rate: 0.03,
                hy_downgrade_stepup_spread: 0.01,
                counterparty_epe_notional: 1.0,
            },
        );
        let ctd = ql_xva::compute_brigo_pallavicini_ctd_collateral_and_closeout_xva(
            &ql_xva::BrigoPallaviciniCtdCollateralXvaSpec {
                notional_mtm: 1.0,
                maturity: 1.0,
                num_steps: 8,
                base_ois_rate: m.ois_quotes[0],
                csa_spread_ccy1: 0.001,
                csa_spread_ccy2: 0.002,
                csa_spread_ccy3: 0.003,
                csa_mean_reversion: 1.0,
                csa_vol_ccy1: 0.01,
                csa_vol_ccy2: 0.01,
                csa_vol_ccy3: 0.01,
                csa_correlation: 0.2,
                cpty_hazard_rate: 0.02,
                cpty_lgd: 0.6,
                own_hazard_rate: 0.01,
                own_lgd: 0.6,
                exposure_volatility: 0.1,
            },
        );
        let qrh = ql_models::evaluate_gatheral_rosenbaum_joint_spx_vix_qrh(
            &ql_models::GatheralRosenbaumJointSpxVixQrhSpec {
                params: ql_models::QuadraticRoughHestonParams {
                    hurst: 0.1,
                    nu: 0.3,
                    lambda: 1.0,
                    a: 1.0,
                    b: 0.0,
                    c: 0.04,
                    z0: 0.0,
                },
                spot: 100.0,
                spx_strike: 100.0,
                vix_strike: 0.2,
                expiry: 1.0,
                rate: m.ois_quotes[0],
            },
        );
        let par = ql_exotics::price_chesney_yor_cumulative_parisian_and_rainbow(
            &ql_exotics::ChesneyYorCumulativeParisianRainbowSpec {
                spot_1: 100.0,
                spot_2: 102.0,
                strike: 100.0,
                par_barrier: 120.0,
                excursion_window_d: 0.1,
                vol_1: m.eq_vol,
                vol_2: m.eq_vol,
                div_1: 0.0,
                div_2: 0.0,
                correlation: 0.5,
                risk_free_rate: m.ois_quotes[0],
                expiry: 1.0,
                is_up_and_out: true,
            },
        );
        let aid = ql_commodities::price_aid_carmona_structural_electricity_stack(
            &ql_commodities::AidCarmonaStructuralElectricityStackSpec {
                gas_forward: m.fwd_quotes[0] * 1000.0,
                gas_vol: 0.3,
                base_heat_rate: 2.0,
                total_capacity_mw: 100.0,
                baseline_capacity_anchor_mw: 50.0,
                expected_load_mw: 80.0,
                expected_renewable_gen_mw: 20.0,
                residual_load_vol_mw: 10.0,
                stack_convexity_alpha: 1.0,
                negative_price_floor_depth: 5.0,
                curtailment_beta: 1.0,
                load_gas_correlation: 0.2,
                power_option_strike: 50.0,
                spike_threshold_price: 100.0,
                risk_free_rate: m.ois_quotes[0],
                expiry: 1.0,
            },
        );
        let imp = ql_portfolio::solve_bouchaud_webster_square_root_and_propagator_execution(
            &ql_portfolio::BouchaudWebsterPropagatorImpactSpec {
                metaorder_size_q: 1.0,
                daily_volume_vd: 10.0,
                daily_volatility_sigma: 0.2,
                y_prefactor: 1.0,
                propagator_exponent_beta: 0.5,
                propagator_scale_g0: 1.0,
                regularization_tau0: 0.01,
                temporary_impact_eta: 0.1,
                risk_aversion_lambda: 0.1,
                horizon: 1.0,
                num_slices: 8,
            },
        );
        let nco = ql_portfolio::solve_lopez_de_prado_denoised_nco_allocation(
            &ql_portfolio::LopezDePradoNcoDenoisedSpec {
                covariance: vec![
                    vec![0.04 + credit_bump, 0.01],
                    vec![0.01, 0.09 + credit_bump],
                ],
                expected_returns: vec![0.05, 0.06],
                sample_ratio_q: 2.0,
                denoising_alpha: 0.5,
                num_clusters: 2,
            },
        );
        let dml = ql_dml::evaluate_glasserman_savine_hybrid_pw_lrm_and_dml(
            &ql_dml::GlassermanSavineHybridPwLrmSpec {
                spot: 100.0,
                strike: 100.0,
                rate: m.ois_quotes[0],
                div_yield: 0.0,
                volatility: m.eq_vol,
                expiry: 1.0,
                digital_smoothing_eps: 0.5,
                dml_differential_weight_gamma: 1.0,
            },
        );
        rk.query_zero_rates[0].val()
            + fmm.backward_looking_rfr_caplet_npv.val()
            + vv.exact_vv_vanilla_price.val()
            + lsv.lsv_reconstructed_implied_vol.val()
            + jlt.rating_migration_adjusted_crcva.val()
            + ctd.ctd_collateral_switch_option_value.val()
            + qrh.vix_futures_fair_value.val()
            + par.rainbow_call_on_max.val()
            + aid.structural_power_forward.val()
            + imp.optimal_propagator_cost.val()
            + nco.nco_portfolio_volatility.val()
            + dml.hybrid_pw_lrm_digital_delta.val()
            + credit_bump
            + Self::krd_lpi_coco_bergomi2f_cgmy_gueant_meucci_live_metric(m, credit_bump) * 1e-3
    }
    pub fn rkhs_fmm_vv_lsv_jlt_ctd_qrh_parisian_aid_nco_live_metric(&self) -> f64 {
        let market = self.scenario_market();
        let bump = if matches!(self.scenario, ScenarioKind::CreditWideningPlus100Bp) {
            0.01
        } else {
            0.0
        };
        Self::rkhs_fmm_vv_lsv_jlt_ctd_qrh_parisian_aid_nco_live_metric_from_market(&market, bump)
    }
    pub fn kalman_rts_vecm_hj_sdf_ifrs9_cpt_hasbrouck_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let r = m.ois_quotes[0];
        let spot = m.eq_spot;
        let vol = m.eq_vol.max(1e-4);
        let inf = m.inflation_quotes.first().map(|(_, z)| *z).unwrap_or(0.023);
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
    pub fn cochrane_ftpl_g2_twist_essvi_offshore_cb_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let r = m.ois_quotes[0] + credit_bump;
        let spot = m.eq_spot;
        let vol = m.eq_vol.max(1e-4);
        let inf = m.inflation_quotes.first().map(|(_, z)| *z).unwrap_or(0.023);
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
    pub fn romer_taylor_damodaran_crp_christoffersen_var_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        Self::romer_taylor_damodaran_crp_christoffersen_var_live_metric_from_market_with_bump(
            m,
            credit_bump,
        )
    }
    pub fn romer_taylor_damodaran_crp_christoffersen_var_live_metric_from_market_with_bump(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let r = m.ois_quotes.first().copied().unwrap_or(0.03);
        let spot = m.eq_spot.max(1e-6);
        let vol = m.eq_vol.max(1e-4);
        let inf = m.inflation_quotes.first().map(|(_, x)| *x).unwrap_or(0.023);
        let taylor = ql_curves::evaluate_romer_veronesi_taylor_rule_macro_yield_curve(
            &ql_curves::RomerVeronesiTaylorRuleMacroCurveSpec {
                natural_real_rate_r_star: r - inf,
                inflation_target_pi_star: 0.02,
                current_inflation: inf,
                current_output_gap: 0.01,
                taylor_inflation_weight_phi_pi: 1.5,
                taylor_output_weight_phi_y: 0.5,
                inflation_mean_reversion: 0.4,
                output_gap_mean_reversion: 0.3,
                inflation_vol: vol,
                output_gap_vol: vol * 0.5,
                market_price_of_inflation_risk: 0.2,
                zlb_floor_rate: 0.0,
                maturities: vec![1.0, 5.0, 10.0],
            },
        );
        let dam = ql_credit::evaluate_damodaran_rsm_country_risk_and_debt_modification(
            &ql_credit::DamodaranRsmCountryRiskAndDebtModSpec {
                mature_market_erp: 0.05,
                sovereign_cds_spread: 0.012 + credit_bump,
                sovereign_default_drag_bps: 20.0,
                emerging_equity_vol: vol * 1.4,
                emerging_govt_bond_vol: vol.max(0.01),
                firm_domestic_revenue_share: 0.6,
                ebit_operating_income: 12.0,
                annual_interest_expense: 3.0,
                original_debt_carrying_value: 100.0,
                original_effective_interest_rate: r,
                modified_cashflows: vec![4.0, 4.0, 104.0],
                modified_payment_times: vec![1.0, 2.0, 3.0],
                modification_fees_paid: 1.0,
            },
        );
        let var = ql_portfolio::evaluate_christoffersen_bouchaud_var_backtest_and_cumulant_es(
            &ql_portfolio::ChristoffersenBouchaudVarBacktestAndCumulantSpec {
                total_days_t: 250,
                count_n00: 220.0,
                count_n01: 8.0,
                count_n10: 8.0,
                count_n11: 14.0,
                var_tail_probability_p: 0.05,
                portfolio_mean_loss: 0.0,
                portfolio_std_loss: 1.0 + vol,
                loss_skewness_gamma1: 0.2,
                loss_excess_kurtosis_gamma2: 0.4,
            },
        );
        let lvar = ql_portfolio::evaluate_foucault_vandermerwe_lob_schedule_and_lvar(
            &ql_portfolio::FoucaultVanDerMerweLobLiquidityLvarSpec {
                mid_price: spot,
                fundamental_volatility: vol,
                informed_trader_share_pi: 0.25,
                exponential_order_size_rate_lambda: 0.8,
                order_processing_fee_c: 0.0002,
                position_notional: 1_000_000.0,
                mean_relative_bid_ask_spread: 0.001,
                std_relative_bid_ask_spread: 0.0004,
                spread_tail_scaling_a: 1.5,
                confidence_z_alpha: 2.33,
                liquidation_horizon_days: 5.0,
                market_adv_notional: 10_000_000.0,
                permanent_impact_gamma: 0.02,
            },
        );
        let pt = ql_portfolio::evaluate_barberis_jin_wang_prospect_overhang_and_skew_anomaly(
            &ql_portfolio::BarberisJinWangProspectAnomalySpec {
                current_price: spot,
                reference_purchase_price: 95.0,
                return_volatility: vol,
                return_skewness: 0.8,
                prospect_loss_aversion_lambda: 2.25,
                prospect_diminishing_sensitivity_alpha: 0.88,
                prelec_probability_weighting_gamma: 0.7,
                mental_accounting_integration_b0: 0.4,
                capm_beta: 1.1,
                equity_risk_premium: 0.05,
            },
        );
        let regret = ql_portfolio::evaluate_hart_mascolell_regret_matching_allocation(
            &ql_portfolio::HartMasColellRegretMatchingPortfolioSpec {
                strategy_payoff_history: vec![
                    [0.02, 0.01, 0.03],
                    [0.01, 0.02, 0.0],
                    [0.03, 0.01, 0.02],
                ],
                realized_action_weights_history: vec![
                    [0.4, 0.3, 0.3],
                    [0.3, 0.4, 0.3],
                    [0.3, 0.3, 0.4],
                ],
                regret_inertia_mu: 1.0,
                exploration_epsilon: 0.01,
            },
        );
        let forensic = ql_ad::evaluate_beneish_wahlen_forensic_mscore_and_hkas32_bifurcation(
            &ql_ad::BeneishWahlenHkas32ForensicBifurcationSpec {
                dsri: 1.1,
                gmi: 1.05,
                aqi: 1.2,
                sgi: 1.15,
                depi: 1.03,
                sgai: 1.02,
                lvgi: 1.1,
                tata: 0.03,
                net_income: 10.0,
                operating_cash_flow: 8.0,
                average_total_assets: 200.0,
                convertible_issue_proceeds: 100.0,
                convertible_face_value: 100.0,
                contractual_coupon_rate: 0.03,
                comparable_straight_debt_yield: r + credit_bump,
                direct_issuance_transaction_costs: 1.0,
                maturity_years: 5,
            },
        );
        let camp = ql_portfolio::evaluate_colin_bacon_campisi_fixed_income_attribution(
            &ql_portfolio::ColinBaconCampisiFixedIncomeAttributionSpec {
                portfolio_total_return: 0.042 + credit_bump,
                benchmark_total_return: 0.035,
                portfolio_coupon_yield: 0.04,
                benchmark_coupon_yield: 0.035,
                portfolio_eff_duration: 5.2,
                benchmark_eff_duration: 5.0,
                portfolio_spread_duration: 4.0,
                benchmark_spread_duration: 4.2,
                parallel_treasury_shift: 0.005,
                portfolio_key_rate_twist_shift: 0.001,
                benchmark_key_rate_twist_shift: 0.001,
                portfolio_credit_spread_change: 0.002,
                benchmark_credit_spread_change: 0.002,
                fx_spot_return: 0.01,
                domestic_cash_rate: r,
                foreign_cash_rate: 0.032,
            },
        );
        let heck = ql_dml::evaluate_greene_wooldridge_heckman_survivorship_and_gmm(
            &ql_dml::GreeneWooldridgeHeckmanSelectionGmmSpec {
                selection_z_scores: vec![-0.5, 0.0, 0.5, 1.0],
                factor_exposures_x: vec![0.5, 1.0, 1.5, 2.0],
                observed_returns_y: vec![0.02, 0.04, 0.06, 0.09],
                gmm_moment_conditions_bar_g: [0.01, -0.02, 0.015],
                gmm_weighting_matrix_diag: [2.0, 1.5, 1.0],
                sample_size_n: 100.0,
            },
        );
        let en = ql_dml::solve_hastie_tibshirani_elastic_net_and_gcv(
            &ql_dml::HastieTibshiraniElasticNetGcvSpec {
                design_matrix_x: vec![
                    [1.0, 0.2, 0.1],
                    [1.0, 0.4, 0.5],
                    [1.0, 0.6, 0.2],
                    [1.0, 0.8, 0.9],
                ],
                response_y: vec![0.1, 0.2, 0.3, 0.4],
                l1_penalty_lambda1: 0.05 + credit_bump,
                l2_penalty_lambda2: 0.1,
                smoothing_eps: 1e-4,
            },
        );
        let cb = ql_fixed_income::evaluate_an_daoquan_clifford_chance_resettable_convertible(
            &ql_fixed_income::AnDaoquanCliffordChanceResettableCbSpec {
                spot_price: spot,
                initial_conversion_price: 100.0,
                book_value_per_share_bps: 80.0,
                avg_20day_price: spot * 0.95,
                face_value: 100.0,
                coupon_rate: 0.02,
                redemption_maturity_price: 105.0,
                put_back_trigger_ratio: 0.7,
                put_back_price: 103.0,
                soft_call_trigger_ratio: 1.3,
                soft_call_price: 105.0,
                stock_volatility: vol,
                risk_free_rate: r,
                credit_spread: 0.01 + credit_bump,
                maturity: 3.0,
            },
        );
        let bail = ql_credit::evaluate_fsb_finma_gsib_resolution_bail_in_waterfall(
            &ql_credit::FsbFinmaGsibResolutionBailInWaterfallSpec {
                total_rwa: 1000.0,
                pre_resolution_cet1: 120.0,
                at1_principal: 50.0,
                tier2_principal: 60.0,
                senior_tlac_principal: 100.0,
                valuation_loss_shock: 0.08 + credit_bump,
                target_post_resolution_cet1_ratio: 0.1,
                liquidation_insolvency_haircut: 0.4,
                existing_share_count: 100.0,
                bail_in_conversion_discount: 0.2 + credit_bump * 0.01,
            },
        );
        taylor.macro_affine_zero_yields.iter().copied().sum::<f64>()
            + dam.country_risk_premium_crp
            + var.cornish_fisher_var
            + lvar.total_liquidity_adjusted_var_lvar * 1e-6
            + pt.bjw_equilibrium_expected_excess_return
            + regret.hannan_external_regret_per_period
            + forensic.beneish_8var_m_score
            + camp.total_active_local_return
            + heck.heckman_corrected_alpha
            + en.generalized_cross_validation_gcv
            + cb.three_line_duplex_fair_value * 1e-3
            + bail.post_bail_in_creditor_ownership_share
            + bail.ncwo_compensation_shortfall * 1e-3
            + dam.total_cost_of_equity_ke
            + dam.extinguishment_gain_or_loss * 1e-3
            + forensic.manipulation_probit_probability
            + forensic.year1_effective_interest_expense * 1e-2
            + camp.active_security_selection_residual
            + camp.karnosky_singer_unhedged_currency_surprise
    }
    pub fn romer_taylor_damodaran_crp_christoffersen_var_live_metric(&self) -> f64 {
        let bump = if self.scenario == ScenarioKind::CreditWideningPlus100Bp {
            0.01
        } else {
            0.0
        };
        Self::romer_taylor_damodaran_crp_christoffersen_var_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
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
}
