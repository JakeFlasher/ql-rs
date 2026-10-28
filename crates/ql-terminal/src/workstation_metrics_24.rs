impl DeskWorkstation {
    pub fn mf_rates_wildcard_ctd_pivot_tarf_bergomi_live_metric(&self) -> f64 {
        let market = self.scenario_market();
        let bump = if self.scenario == ScenarioKind::CreditWideningPlus100Bp {
            0.01
        } else {
            0.0
        };
        Self::mf_rates_wildcard_ctd_pivot_tarf_bergomi_live_metric_from_market(&market, bump)
    }
    pub fn kalman_rts_vecm_hj_sdf_ifrs9_cpt_hasbrouck_live_metric(&self) -> f64 {
        let market = self.scenario_market();
        let bump = if matches!(self.scenario, ScenarioKind::CreditWideningPlus100Bp) {
            0.01
        } else {
            0.0
        };
        Self::kalman_rts_vecm_hj_sdf_ifrs9_cpt_hasbrouck_live_metric_from_market(&market, bump)
    }
    pub fn mbs_io_po_rmv_mo_xva_dilution_sig_garch_pot_live_metric(&self) -> f64 {
        let market = self.scenario_market();
        let bump = if matches!(self.scenario, ScenarioKind::CreditWideningPlus100Bp) {
            0.01
        } else {
            0.0
        };
        Self::mbs_io_po_rmv_mo_xva_dilution_sig_garch_pot_live_metric_from_market(&market, bump)
    }
    pub fn step_tick(&mut self) -> WorkstationFrameData {
        self.tick += 1;
        let market = self.scenario_market();
        let start = Instant::now();
        let summary = self.dag.evaluate_portfolio(&market, &self.trades);
        let elapsed = start.elapsed().as_secs_f64() * 1e6;
        let (credit_raw, jtd, _, cds_npv) = self.credit_metrics(self.scenario);
        let (cva, dva, fva) = self.xva_metrics();
        let mva = self.mva_metric();
        let (inflation, inflation_npv) = self.inflation_metrics(self.scenario);
        let active_curves = self.active_curve_system(&market);
        let curve = FlatForwardCurve::new(self.base_market.ref_date, market.ois_quotes[0]);
        let credit_bump = if self.scenario == ScenarioKind::CreditWideningPlus100Bp {
            0.01
        } else {
            0.0
        };
        // Live telemetry evaluates representative engines on the
        // current market/scenario snapshot so every tick and stress path is
        // reflected in the workstation metric.
        let sinhou_metric = price_sinh_ou_rfr_caplet(
            &SinhOuRfrCapletSpec {
                notional: 100.0,
                start_time: 0.5,
                end_time: 0.75,
                strike: market.ois_quotes[0] + credit_bump,
                alpha_mean_reversion: 0.05,
                sigma_short_rate: (0.01 + market.eq_vol * 0.03).max(1e-4),
                gamma_smile: 1.0 + market.eq_vol,
                y_star_skew: -0.15,
                is_caplet: true,
                is_backward_compounded: true,
            },
            &curve,
        )
        .npv
        .val();
        let mrb_metric = evaluate_mixed_rough_bergomi_vix(&MixedRoughBergomiVixSpec {
            xi0: (market.eq_vol * market.eq_vol).max(1e-4),
            hurst: 0.12,
            mixing_weight_lambda: 0.55,
            nu1: 0.9,
            nu2: 2.0 + market.eq_vol,
            expiry: 0.25,
            vix_window: 1.0 / 12.0,
            strike: 20.0,
            discount_factor: (-market.ois_quotes[0] * 0.25).exp(),
        })
        .vix_call_price
        .val();
        let choi_metric =
            ql_exotics::price_choi_sum_of_bsm_basket_option(&ql_exotics::ChoiSumOfBsmBasketSpec {
                spots: vec![market.eq_spot.max(1e-4), (0.9 * market.eq_spot).max(1e-4)],
                weights: vec![1.0, -1.0],
                vols: vec![market.eq_vol.max(1e-4), (0.8 * market.eq_vol).max(1e-4)],
                div_yields: vec![0.01, 0.02],
                correlation_matrix: vec![vec![1.0, 0.5], vec![0.5, 1.0]],
                strike: 5.0 + credit_bump * 100.0,
                risk_free_rate: market.ois_quotes[0],
                expiry: 1.0,
                is_call: true,
            })
            .price
            .val();
        let afs_metric = solve_alfonsi_fruth_schied_lob_execution(&AlfonsiFruthSchiedLobSpec {
            total_order_size: 100.0 + market.eq_spot * 0.01,
            horizon: 1.0,
            num_intervals: 4,
            lob_density_q: 50.0,
            shape_exponent_alpha: 0.4,
            resilience_rho: 1.2 + market.eq_vol,
        })
        .volume_resilience_cost
        .val();
        let exvar_metric =
            evaluate_and_optimize_expectile_portfolio(&ExpectileRiskAndPortfolioSpec {
                scenario_returns: vec![
                    vec![-0.07 - credit_bump, -0.01],
                    vec![-0.04, -0.005],
                    vec![0.02 - market.eq_vol * 0.01, 0.008],
                    vec![0.05, 0.012],
                ],
                initial_weights: vec![0.5, 0.5],
                tau_confidence: 0.85,
                return_weight_lambda: 0.2,
                smoothing_eps: 1e-3,
            })
            .optimal_expectile_exvar
            .val();
        let speed_metric =
            evaluate_third_order_speed_vol_expansion(&ThirdOrderSpeedVolExpansionSpec {
                xi0: (market.eq_vol * market.eq_vol).max(1e-4),
                omega_vol_of_vol: 1.8,
                k_mean_reversion: 3.0,
                expiry: 0.25,
                window_delta: 1.0 / 12.0,
                strike: 0.20,
                discount_factor: (-market.ois_quotes[0] * 0.25).exp(),
            })
            .call_price
            .val();

        // Complete telemetry: all fourteen engines consume the live
        // market/scenario snapshot so rates, equity, credit and tick changes
        // propagate through the aggregate metric.
        let cir_metric = ql_rates::price_cirpp_sofr_futures(
            &ql_rates::CirppSofrFuturesSpec {
                start_time: 0.5,
                end_time: 0.75,
                x0: market.ois_quotes[0] + credit_bump,
                b_drift: 0.006,
                beta_mean_reversion: 0.20,
                sigma: 0.06 + market.eq_vol * 0.02,
            },
            &curve,
        )
        .futures_rate_3m_compounded
        .val();
        let bk_metric = ql_fixed_income::analyze_black_karasinski_callable_frn_oas_ad(
            &ql_fixed_income::BlackKarasinskiCallableFrnSpec {
                face_amount: 100.0,
                quoted_margin: 0.008,
                cap_rate: 0.055,
                floor_rate: 0.020,
                maturity: 2.0,
                coupon_steps: 6,
                mean_reversion: 0.15,
                log_rate_vol: 0.22 + market.eq_vol * 0.005,
                flat_zero_rate: market.ois_quotes[0],
                call_price: 100.2,
                first_call_time: 1.0,
                target_market_price: 99.8 + credit_bump * 100.0,
                smoothing_eps: 1e-3,
            },
        )
        .oas_spread
        .val();
        let surv = ql_credit::SurvivalProbabilityCurve::new(
            self.base_market.ref_date,
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
            vec![0.025 + credit_bump; 5],
        );
        let mb_metric = ql_credit::price_morini_brigo_credit_index_option(
            &ql_credit::MoriniBrigoIndexOptionSpec {
                notional: 100.0,
                strike_spread: 0.025 + credit_bump,
                option_expiry: 1.0,
                payment_times: vec![2.0, 3.0, 4.0, 5.0],
                recovery_rate: 0.40,
                spread_vol: 0.45 + market.eq_vol * 0.01,
                num_constituents: 50,
                systemic_copula_corr: 0.60,
                is_payer: true,
            },
            &curve,
            &surv,
        )
        .npv
        .val();
        let wwm_metric = ql_xva::compute_brigo_vrins_wwm_cva(&ql_xva::BrigoVrinsWwmCvaSpec {
            times: vec![0.5, 1.0, 2.0],
            discount_rate: market.ois_quotes[0],
            base_mtm_profile: vec![10.0 + market.eq_spot * 0.01, 12.0, 11.0],
            exposure_vol_nu: 8.0,
            is_brownian_bridge_swap: false,
            y0: 0.02,
            cir_kappa: 0.35,
            cir_theta: 0.025,
            cir_vol: 0.08,
            intensity_shift_psi: 0.005,
            wwr_correlation: 0.60,
            lgd: 0.60,
        })
        .wwm_cva
        .val();
        let bcs_metric =
            ql_xva::compute_bichuch_capponi_sturm_xva_band(&ql_xva::AsymmetricRateXvaBandSpec {
                maturity: 1.0,
                num_steps: 6,
                clean_claim_value: 25.0 + market.eq_spot * 0.01,
                clean_delta_notional: 40.0,
                asset_vol: 0.20 + market.eq_vol * 0.005,
                collateral_alpha: 0.50,
                dividend_discount_rate: 0.02,
                repo_lend_rate: 0.020,
                repo_borrow_rate: 0.024,
                funding_lend_rate: 0.022,
                funding_borrow_rate: 0.036 + credit_bump,
                collateral_lend_rate: 0.020,
                collateral_borrow_rate: 0.022,
                own_bond_yield_mu_i: 0.042,
                cpty_bond_yield_mu_c: 0.048 + credit_bump,
                own_lgd: 0.60,
                cpty_lgd: 0.60,
            })
            .no_arbitrage_band_width
            .val();
        let ldz_metric = ql_exotics::price_li_deng_zhou_multi_spread_option(
            &ql_exotics::LiDengZhouMultiSpreadSpec {
                long_spot: market.eq_spot,
                long_div_yield: 0.01,
                long_vol: market.eq_vol.max(1e-4),
                short_spots: vec![0.9 * market.eq_spot, 0.85 * market.eq_spot],
                short_weights: vec![0.5, 0.5],
                short_div_yields: vec![0.015, 0.02],
                short_vols: vec![0.20, 0.22],
                correlation_matrix: vec![
                    vec![1.0, 0.5, 0.4],
                    vec![0.5, 1.0, 0.6],
                    vec![0.4, 0.6, 1.0],
                ],
                strike: 5.0 + credit_bump * 100.0,
                risk_free_rate: market.ois_quotes[0],
                expiry: 1.0,
                is_call: true,
            },
        )
        .price
        .val();
        let mrjd_metric = ql_commodities::price_hikspoors_jaimungal_mrjd_commodity(
            &ql_commodities::HikspoorsJaimungalMrjdSpec {
                x0: 0.10,
                y0: 4.20 + market.eq_spot * 0.001,
                j0_spike: 0.04,
                seasonal_phi: 0.0,
                kappa_x: 1.5,
                sigma_x: 0.35 + market.eq_vol * 0.005,
                mu_y_rn: 0.02,
                sigma_y: 0.18,
                rho_xy: -0.2,
                kappa_j_spike: 12.0,
                jump_intensity: 2.5 + credit_bump * 10.0,
                mean_jump_size: 0.22,
                option_expiry: 0.5,
                futures_maturity: 1.0,
                strike: 70.0,
                risk_free_rate: market.ois_quotes[0],
                is_call: true,
            },
        )
        .futures_option_price
        .val();
        let pcrp_metric = ql_portfolio::solve_principal_component_risk_parity(
            &ql_portfolio::FactorEigenRiskParitySpec {
                covariance: vec![
                    vec![0.04 + market.eq_vol * 0.0005, 0.02],
                    vec![0.02, 0.05 + credit_bump * 0.01],
                ],
                factor_risk_budgets: vec![0.5, 0.5],
            },
        )
        .weights[0]
            .val();
        let sinhou_mb_rbergomi_choi_afs_expectile_metric = sinhou_metric
            + mrb_metric
            + choi_metric
            + afs_metric
            + exvar_metric
            + speed_metric
            + cir_metric
            + bk_metric
            + mb_metric
            + wwm_metric
            + bcs_metric
            + ldz_metric
            + mrjd_metric
            + pcrp_metric;
        let fx = FxVannaVolgaSmile::new(
            market.eq_spot,
            0.03,
            0.01,
            1.0,
            FxSmileQuote {
                atm_vol: 0.1,
                rr_25d: 0.01,
                bf_25d: 0.005,
            },
        );
        let fx_delta =
            garman_kohlhagen_spot_delta(market.eq_spot, fx.k3, fx.sigma3, 1.0, 0.03, 0.01, true)
                .val();
        // Assemble the actual cross-asset SIMM buckets from the current
        // sensitivities, rather than applying one arbitrary scalar weight to
        // the whole IR ladder.  All values are expressed in the same dollar
        // sensitivity units before the risk weights are applied.
        let mut buckets = vec![SimmBucket {
            sensitivities: summary
                .total_par_dv01
                .iter()
                .map(|x| ql_ad::TapeVar::from_f64(*x * 1e-4))
                .collect(),
            risk_weights: vec![50.0; summary.total_par_dv01.len()],
            concentration_threshold: 1e6,
            intra_corr: vec![vec![1.0; summary.total_par_dv01.len()]; summary.total_par_dv01.len()],
        }];
        buckets.push(SimmBucket {
            sensitivities: credit_raw
                .iter()
                .map(|(_, value)| ql_ad::TapeVar::from_f64(*value * 1e-4))
                .collect(),
            risk_weights: vec![100.0; credit_raw.len()],
            concentration_threshold: 1e6,
            intra_corr: vec![vec![1.0; credit_raw.len()]; credit_raw.len()],
        });
        buckets.push(SimmBucket {
            sensitivities: vec![ql_ad::TapeVar::from_f64(
                summary.total_eq_delta * market.eq_spot,
            )],
            risk_weights: vec![0.15],
            concentration_threshold: 1e6,
            intra_corr: vec![vec![1.0]],
        });
        buckets.push(SimmBucket {
            sensitivities: vec![ql_ad::TapeVar::from_f64(fx_delta * market.eq_spot)],
            risk_weights: vec![0.08],
            concentration_threshold: 1e6,
            intra_corr: vec![vec![1.0]],
        });
        buckets.push(SimmBucket {
            sensitivities: vec![ql_ad::TapeVar::from_f64(inflation)],
            risk_weights: vec![50.0],
            concentration_threshold: 1e6,
            intra_corr: vec![vec![1.0]],
        });
        let class = |bucket: &SimmBucket<ql_ad::TapeVar<f64>>| {
            compute_isda_simm(std::slice::from_ref(bucket), &[vec![1.0]])
        };
        let ir_margin = compute_isda_simm(
            &[buckets[0].clone(), buckets[4].clone()],
            &[vec![1.0, 0.5], vec![0.5, 1.0]],
        );
        let class_margins = [
            ir_margin,
            class(&buckets[1]),
            ql_ad::TapeVar::zero(),
            class(&buckets[2]),
            ql_ad::TapeVar::zero(),
            class(&buckets[3]),
        ];
        let simm = compute_isda_simm_6_risk_classes(&class_margins).val();
        let adjusted_total_npv = summary.total_npv + cds_npv + inflation_npv;
        let prev = self
            .npv_history
            .last()
            .copied()
            .unwrap_or(adjusted_total_npv);
        self.npv_history.push(adjusted_total_npv);
        self.last_summary = summary.clone();
        let rate = active_curves.curves[0].zero_rate(1.0).val();
        let eq_vega = {
            let params = HestonParams {
                v0: ql_ad::Dual::<1>::variable(market.eq_vol * market.eq_vol, 0),
                kappa: ql_ad::Dual::from_value(market.heston_params.kappa),
                theta: ql_ad::Dual::from_value(market.heston_params.theta),
                sigma_v: ql_ad::Dual::from_value(market.heston_params.sigma_v),
                rho: ql_ad::Dual::from_value(market.heston_params.rho),
            };
            let v = ql_models::heston_cos_price(
                ql_ad::Dual::from_value(market.eq_spot),
                ql_ad::Dual::from_value(100.0),
                ql_ad::Dual::from_value(1.0),
                ql_ad::Dual::from_value(rate),
                ql_ad::Dual::from_value(0.0),
                &params,
                128,
                10.0,
                true,
            );
            v.d[0] * 2.0 * market.eq_vol
        };
        let ir_buckets: Vec<(String, f64)> = summary
            .total_par_dv01
            .iter()
            .enumerate()
            .map(|(i, x)| {
                let label = ["OIS 1Y", "OIS 2Y", "OIS 5Y", "FWD 1Y", "FWD 2Y", "FWD 5Y"]
                    .get(i)
                    .map(|s| (*s).to_string())
                    .unwrap_or_else(|| format!("Pillar {}", i + 1));
                (label, *x * 1e-4)
            })
            .collect();
        let credit_buckets: Vec<(String, f64)> = credit_raw
            .iter()
            .map(|(label, value)| (label.clone(), *value * 1e-4))
            .collect();
        let irs_npv = if let (Some(ois), Some(fwd)) =
            (active_curves.curves.first(), active_curves.curves.get(1))
        {
            let spec = VanillaSwapSpec {
                effective_date: market.ref_date,
                termination_date: market.ref_date.add_months(60, false),
                notional: 1_000_000.0,
                fixed_rate_or_coupon: 0.02,
                fixed_tenor: Period::Years(1),
                float_tenor: Period::Years(1),
                calendar: Arc::new(BitsetCalendar::weekend_only()),
                bdc: BusinessDayConvention::Unadjusted,
                fixed_dc: DayCounter::Act365Fixed,
                float_dc: DayCounter::Act365Fixed,
                swap_type: SwapType::Payer,
            };
            spec.resolve(market.ref_date).npv(ois, fwd)
        } else {
            0.0
        };
        let heston_params = HestonParams {
            v0: market.heston_params.v0,
            kappa: market.heston_params.kappa,
            theta: market.heston_params.theta,
            sigma_v: market.heston_params.sigma_v,
            rho: market.heston_params.rho,
        };
        let heston_npv = ql_models::heston_cos_price(
            market.eq_spot,
            100.0,
            1.0,
            rate,
            0.0,
            &heston_params,
            128,
            10.0,
            true,
        );
        let script_npv = match self.trades.get(5) {
            Some(PortfolioTrade::ScriptedNote { program, .. }) => ql_scripting::ScriptMcEngine {
                n_paths: 1024,
                seed: 42,
            }
            .price_gbm(program, market.eq_spot, market.eq_vol, rate, 0.0)
            .val(),
            _ => 0.0,
        };
        let (_, inflation_curve) = self.inflation_calibration(self.scenario);
        let zciis = ZeroCouponInflationSwap {
            notional: 1_000_000.0,
            fixed_rate: 0.021,
            maturity_years: 5.0,
            target_month: Some(7),
            pay_fixed: true,
        };
        let zciis_npv = zciis
            .npv(&inflation_curve.discount, &inflation_curve.curve)
            .val();
        let g2_swaption = EuropeanSwaption {
            notional: 1_000_000.0,
            strike: 0.025,
            expiry: 1.0,
            swap_times: (1..=6).map(|x| x as f64).collect(),
            is_payer: true,
            settlement: SwaptionSettlement::Physical,
        };
        let g2 = G2PlusPlus {
            a: 0.1,
            sigma: 0.01,
            b: 0.3,
            eta: 0.015,
            rho: -0.75,
        };
        let g2_npv = g2
            .swaption_price(&active_curves.curves[0], &g2_swaption, 16)
            .val();
        let vg = VarianceGamma {
            sigma: 0.18,
            nu: 0.20,
            theta: -0.10,
        };
        let levy_npv = cos_levy_price(
            &vg,
            market.eq_spot,
            100.0,
            rate,
            0.0,
            1.0,
            ql_instruments::OptionType::Call,
            128,
        )
        .val();
        let conv_spec = ConvertibleBondSpec {
            spot: market.eq_spot,
            conversion_ratio: 1.0,
            face_value: 100.0,
            coupon_rate: 0.03,
            coupon_times: (1..=3).map(|x| x as f64).collect(),
            maturity: 3.0,
            rate,
            div_yield: 0.0,
            credit_spread: 0.02,
            vol: market.eq_vol,
            call_price: None,
            put_price: None,
        };
        let (conv_npv, _) = price_convertible_bond_tf(&conv_spec, 48);
        let rfr_spec = RfrCapletSpec {
            notional: 1_000_000.0,
            forward_rate: 0.045,
            strike: 0.04,
            tau_0: 0.5,
            tau_1: 1.0,
            accrual_fraction: 0.5,
            discount_tau_1: active_curves.curves[0].discount_factor(1.0).val(),
            is_caplet: true,
            rate_type: RfrRateType::BackwardLooking,
        };
        let rfr_npv =
            willems_backward_sabr_caplet_price(&rfr_spec, 0.08, 0.5, -0.35, 0.45, 1.0).val();
        let xccs = ConstNotionalXccs {
            dom_notional: 1_100_000.0,
            for_notional: 1_000_000.0,
            spot_fx: 1.1,
            payment_times: (1..=5).map(|x| x as f64).collect(),
            accrual_fractions: vec![1.0; 5],
            for_basis_spread: 0.001,
            dom_spread: 0.0,
            receive_foreign: true,
        };
        let xccs_npv = xccs
            .npv(
                &active_curves.curves[0],
                &active_curves.curves[1],
                &active_curves.curves[1],
            )
            .val();
        let es = gaussian_expected_shortfall(
            ql_ad::TapeVar::from_f64(summary.total_npv),
            ql_ad::TapeVar::from_f64(summary.total_eq_delta.abs().max(1.0)),
            0.975,
        )
        .val();
        let rough_params = LiftedHestonParams {
            v0: market.heston_params.v0,
            lambda: market.heston_params.kappa,
            theta: market.heston_params.theta,
            nu: market.heston_params.sigma_v,
            rho: market.heston_params.rho,
            hurst: 0.1,
            n_factors: 8,
            r_n: 2.5,
        };
        let rough_npv = lifted_heston_cos_price(
            market.eq_spot,
            100.0,
            1.0,
            rate,
            0.0,
            &rough_params,
            64,
            8.0,
            16,
            true,
        )
        .val();
        let barrier_spec = BarrierOptionSpec {
            option_type: ql_instruments::OptionType::Call,
            barrier_type: ExoticBarrierType::DownOut,
            spot: market.eq_spot,
            strike: 100.0,
            barrier: 90.0,
            rebate: 0.0,
            rate,
            div_yield: 0.0,
            vol: market.eq_vol,
            expiry: 1.0,
            monitoring: MonitoringFrequency::Discrete { observations: 12 },
        };
        let barrier_npv = price_barrier_option(&barrier_spec).val();
        let commodity = SchwartzSmith2F {
            chi0: 0.0,
            xi0: market.eq_spot.ln(),
            kappa: 1.0,
            sigma_chi: 0.3,
            mu_xi: 0.0,
            sigma_xi: 0.2,
            rho: -0.3,
        };
        let commodity_futures = commodity.futures_price(1.0);
        let commodity_option = commodity
            .price_futures_option(
                1.0,
                1.5,
                commodity_futures,
                rate,
                ql_instruments::OptionType::Call,
            )
            .val();
        let crack = kirk_spread_option(
            commodity_futures,
            3.0,
            0.0,
            0.3,
            0.25,
            0.2,
            rate,
            1.0,
            ql_instruments::OptionType::Call,
        )
        .val();
        // Live telemetry for the final two workstation tabs.  These
        // are deliberately computed from the active scenario curves rather
        // than being display-only constants.
        let bermudan = BermudanSwaption {
            notional: 1_000_000.0,
            strike: 0.02,
            exercise_times: vec![1.0, 2.0, 3.0],
            swap_times: (0..=5).map(|x| x as f64).collect(),
            is_payer: true,
            settlement: SwaptionSettlement::Physical,
        };
        let bermudan_value = HullWhiteBermudanTreeEngine { steps: 30 }
            .price_single_curve(
                &HullWhite1F {
                    a: 0.05,
                    sigma: 0.01,
                },
                &active_curves.curves[0],
                &bermudan,
            )
            .val();
        let sa_report = compute_sa_ccr_ead(&SaCcrNettingSet {
            trades: vec![SaCcrTrade {
                mtm: ql_ad::TapeVar::from_f64(irs_npv),
                notional: ql_ad::TapeVar::from_f64(1_000_000.0),
                maturity: 5.0,
                asset_class: SaCcrAssetClass::InterestRate {
                    ccy: "USD".to_string(),
                    start_time: 0.0,
                    end_time: 5.0,
                },
                is_long_primary: true,
                option_spec: None,
            }],
            collateral: ql_ad::TapeVar::zero(),
            is_margined: false,
            threshold: ql_ad::TapeVar::zero(),
            mta: ql_ad::TapeVar::zero(),
            nica: ql_ad::TapeVar::zero(),
            mpor_years: 0.5,
        });
        let commodity_curve = CommodityFuturesCurve::from_futures_pillars(
            vec![1.0, 2.0, 3.0],
            &[80.0, 81.0, 82.0],
            ql_commodities::SeasonalParams {
                a1: 0.0,
                b1: 0.0,
                a2: 0.0,
                b2: 0.0,
            },
        );
        let swing_value = price_swing_option(
            &SwingOptionSpec {
                exercise_times: vec![1.0, 2.0, 3.0],
                strike: 80.0,
                unit_volume: 1.0,
                min_exercises: 0,
                max_exercises: 2,
                is_call: true,
            },
            &commodity_curve,
            1.0,
            0.3,
            rate,
            2,
        )
        .val();
        let qp = box_constrained_markowitz_weights(&BoxConstrainedMarkowitzSpec {
            covariance: vec![vec![0.04, 0.01], vec![0.01, 0.09]],
            expected_returns: vec![0.06, market.ois_quotes[2]],
            risk_aversion: 3.0,
            lower_bounds: vec![0.15, 0.15],
            upper_bounds: vec![0.80, 0.80],
        });
        let qp_value = qp[0];
        let storage_value = price_gas_storage(
            &GasStorageSpec {
                decision_times: vec![1.0, 2.0],
                max_capacity: 10.0,
                initial_inventory: 5.0,
                max_injection_rate: 5.0,
                max_withdrawal_rate: 5.0,
                injection_loss: 0.0,
                withdrawal_loss: 0.0,
                injection_cost: 0.0,
                withdrawal_cost: 0.0,
                inventory_grid_points: 10,
            },
            &commodity_curve,
            1.0,
            0.3,
            rate,
        );
        let sabr_forward = market.eq_spot / 100.0;
        let sabr_quotes = (0..5)
            .map(|i| SmileStrikeQuote {
                strike: sabr_forward * (0.96 + 0.02 * i as f64),
                market_vol: 0.20 + 0.004 * (i as f64 - 2.0).abs(),
                weight: 1.0,
            })
            .collect::<Vec<_>>();
        let sabr_live =
            CalibratedSabrSmile::calibrate(sabr_forward, 1.0, 0.5, (0.1, -0.2, 0.4), &sabr_quotes)
                .expect("live SABR telemetry");
        let (sabr_atm, sabr_vega) = sabr_live.vol_and_quote_vega(sabr_forward);
        let sabr_metric = sabr_atm + sabr_vega.iter().sum::<f64>();
        let rough_metric = rbergomi_hybrid_mc_price(
            market.eq_spot,
            100.0,
            1.0,
            rate,
            0.0,
            &RoughBergomiParams {
                xi0: market.heston_params.v0,
                eta: market.heston_params.sigma_v,
                rho: market.heston_params.rho,
                hurst: 0.1,
            },
            8,
            64,
            true,
            self.tick as u64,
        )
        .val()
            + price_worst_of_autocallable(
                &WorstOfAutocallableSpec {
                    notional: 1.0,
                    spots: vec![market.eq_spot, market.eq_spot * 0.98],
                    vols: vec![market.eq_vol, market.eq_vol * 1.05],
                    divs: vec![0.0, 0.0],
                    rate,
                    correlation: vec![vec![1.0, 0.5], vec![0.5, 1.0]],
                    observation_times: vec![0.5, 1.0],
                    autocall_barriers: vec![1.05, 1.05],
                    redemption_bonuses: vec![0.0, 0.0],
                    coupon_barriers: vec![0.8, 0.8],
                    coupon_rates: vec![0.03, 0.03],
                    memory_coupon: true,
                    knock_in_barrier: 0.65,
                    put_strike: 1.0,
                    observe_ki_all_dates: true,
                    smoothing_half_width: 0.01,
                    smooth_min_temp: 0.01,
                },
                32,
                self.tick as u64 + 17,
            )
            .unwrap_or(0.0);
        let execution_metric = obizhaeva_wang_execution(&ObizhaevaWangSpec {
            initial_inventory: 1_000_000.0,
            trade_times: (0..=8).map(|i| i as f64 / 8.0).collect(),
            volatility: market.eq_vol,
            transient_impact: 0.01,
            resilience_speed: 0.5,
            temporary_impact: 0.001,
            risk_aversion: 0.1,
        })
        .mean_variance_utility
        .val()
            + compute_frtb_sa(&ql_xva::FrtbSaSpec {
                buckets: vec![ql_xva::FrtbSensitivityBucket {
                    risk_class: ql_xva::FrtbRiskClass::Girr,
                    bucket_id: 0,
                    delta_sensitivities: vec![ql_ad::TapeVar::from_f64(
                        summary.total_par_dv01.iter().sum::<f64>(),
                    )],
                    delta_risk_weights: vec![0.015],
                    vega_sensitivities: vec![ql_ad::TapeVar::from_f64(sabr_metric)],
                    vega_risk_weights: vec![0.55],
                    curvature_up_pnl: vec![ql_ad::TapeVar::zero()],
                    curvature_down_pnl: vec![ql_ad::TapeVar::zero()],
                    curvature_shock_weights: vec![0.015],
                    intra_bucket_corr: vec![vec![1.0]],
                }],
                inter_bucket_corr: vec![],
                drc_obligors: vec![],
                exotic_residual_notionals: vec![],
                other_residual_notionals: vec![],
            })
            .sbm_med
            .val()
                * 1e-3
            + sabr_metric * 1e-3;
        // Tab 23 telemetry must be sourced from the four engines named
        // by the tab, rather than reusing the SLV/FRTB aggregates above.  Keep
        // each contribution tied to the active scenario so a stress tick is
        // observable in the workstation frame and in the rendered dashboard.
        let monotone_curve = MonotoneConvexZeroCurve::new(
            market.ref_date,
            vec![1.0, 2.0, 5.0],
            market.ois_quotes.to_vec(),
        );
        let monotone_metric = [0.5, 1.5, 3.0]
            .iter()
            .map(|&t| monotone_curve.zero_rate(t).val())
            .sum::<f64>();
        let vix_params = BatesParams {
            heston: HestonParams {
                v0: market.heston_params.v0,
                kappa: market.heston_params.kappa,
                theta: market.heston_params.theta,
                sigma_v: market.heston_params.sigma_v,
                rho: market.heston_params.rho,
            },
            lambda: 0.1,
            mu_j: -0.05,
            sigma_j: 0.2,
        };
        let vix =
            heston_bates_vix_future_and_option_price(&vix_params, 1.0, 30.0 / 365.0, 0.2, 0.98);
        let parisian = ParisianBarrierOptionSpec {
            option_type: ql_instruments::OptionType::Call,
            barrier_type: ExoticBarrierType::DownOut,
            clock_kind: ExcursionClockKind::ParisianConsecutive,
            spot: market.eq_spot,
            strike: 100.0,
            barrier: 90.0,
            rebate: 0.0,
            window_duration: 0.20,
            rate,
            div_yield: 0.0,
            vol: market.eq_vol,
            expiry: 1.0,
        };
        let parisian_metric = price_parisian_option_mc_ad(&parisian, 64, 16, 0.01, 23).val();
        let robust_weights = robust_markowitz_weights(&RobustMarkowitzSpec {
            covariance: vec![vec![0.04, 0.01], vec![0.01, 0.09]],
            return_uncertainty_cov: vec![vec![0.01, 0.0], vec![0.0, 0.02]],
            expected_returns: vec![0.06, market.ois_quotes[2]],
            risk_aversion: 3.0,
            uncertainty_radius: 0.1,
            lower_bounds: vec![0.0, 0.0],
            upper_bounds: vec![0.8, 0.8],
        });
        let robust_metric = robust_weights
            .iter()
            .enumerate()
            .map(|(i, weight)| (i + 1) as f64 * weight)
            .sum::<f64>();
        let vix_parisian_robust_metric = monotone_metric
            + vix.vix_future
            + vix.call_price
            + vix.put_price
            + parisian_metric
            + robust_metric;
        let dh_metric = double_heston_cos_price(
            market.eq_spot,
            100.0,
            1.0,
            rate,
            0.0,
            &DoubleHestonParams {
                factor1: heston_params,
                factor2: HestonParams {
                    v0: 0.01,
                    kappa: 2.0,
                    theta: 0.01,
                    sigma_v: 0.2,
                    rho: -0.3,
                },
            },
            48,
            10.0,
            true,
        )
        .val();
        let tarf_metric = price_fx_tarf_mc_ad(
            &FxTarfSpec {
                notional: 100.0,
                spot: 1.05,
                strike: 1.0,
                r_dom: rate,
                r_for: 0.01,
                vol: 0.12,
                fixing_times: vec![0.25, 0.5, 0.75, 1.0],
                target_profit: 0.15,
                downside_leverage: 1.5,
                is_exporter_call: true,
                cap_convention: FxTarfCapConvention::ExactCap,
                smoothing_eps: 1e-3,
            },
            32,
            7,
        )
        .npv;
        let coco_metric = price_coco_bond_ds(&CocoBondSpec {
            face_value: 100.0,
            coupon_rate: 0.05,
            coupon_times: vec![1.0, 2.0],
            maturity: 2.0,
            rate,
            credit_spread: 0.015,
            spot: market.eq_spot,
            trigger_barrier: 60.0,
            div_yield: 0.0,
            eq_vol: market.eq_vol,
            trigger_payoff: CocoTriggerPayoff::WriteDown {
                recovery_fraction: 0.4,
            },
        })
        .dirty_price;
        let hrp_w = hierarchical_risk_parity_weights(&[vec![0.04, 0.01], vec![0.01, 0.09]]);
        let double_heston_tarf_coco_hrp_metric =
            dh_metric + tarf_metric + coco_metric + hrp_w[0] + 2.0 * hrp_w[1];
        let jy_curve = ZeroInflationCurve::new(
            market.ref_date,
            100.0,
            vec![1.0, 2.0, 5.0, 10.0],
            vec![0.02, 0.021, 0.023, 0.025],
            None,
        );
        let jy_instrument = YoYInflationCapFloor {
            notional: 1.0,
            maturity_years: 10,
            cap_rate: Some(0.025),
            floor_rate: None,
            gearing: 1.0,
            spread: 0.0,
            cap_floor_type: YoYInflationCapFloorType::Cap,
        };
        let jy_value = price_yoy_capfloor_jarrow_yildirim(
            &jy_instrument,
            &active_curves.curves[0],
            &jy_curve,
            &JarrowYildirimParams {
                a_nom: 0.1,
                sigma_nom: 0.01,
                a_real: 0.08,
                sigma_real: 0.012,
                sigma_cpi: 0.01,
                rho_nom_real: 0.2,
                rho_nom_cpi: 0.1,
                rho_real_cpi: -0.2,
            },
        )
        .0
        .val();
        let tba = analyze_tba_dollar_roll(&TbaDollarRollSpec {
            front_clean_price: 99.0,
            back_clean_price: 98.5,
            wac: 0.04,
            pass_through_rate: 0.035,
            remaining_months: 120,
            front_accrued_fraction: 0.5,
            back_accrued_fraction: 0.5,
            roll_period_years: 1.0,
            assumed_cpr: 0.06,
            repo_rate: rate,
        });
        let pool = price_specified_pool_mbs(
            &SpecifiedPoolMbsSpec {
                original_balance: 100.0,
                wac: 0.04,
                pass_through_rate: 0.035,
                term_months: 120,
                seasoning_months: 30,
                cpr_min: 0.02,
                cpr_max: 0.10,
                refi_slope: 2.0,
                refi_inflection: 0.0,
                primary_secondary_spread: 0.01,
                cdr: 0.002,
                loss_severity: 0.4,
            },
            &active_curves.curves[0],
            0.0,
        );
        let bg = bergomi_2f_implied_vol_bg(
            &Bergomi2FParams {
                xi0: 0.04,
                omega: 0.4,
                theta: 0.5,
                k1: 1.0,
                k2: 2.0,
                rho12: 0.25,
                rho_s1: -0.5,
                rho_s2: -0.3,
            },
            100.0,
            100.0,
            1.0,
        )
        .val();
        let returns = (0..16)
            .map(|i| {
                vec![
                    0.01 * (i as f64 - 7.0),
                    0.02 * ((i % 5) as f64 - 2.0),
                    0.015 * ((i % 3) as f64 - 1.0),
                    0.01 * ((i % 4) as f64 - 1.5),
                ]
            })
            .collect::<Vec<_>>();
        let gerber = gerber_covariance_matrix(&returns, 0.5, 1e-3).unwrap_or_default();
        let nco =
            nested_clustered_optimization_weights(&ql_portfolio::NestedClusteredOptimizationSpec {
                covariance: gerber.clone(),
                expected_returns: None,
                risk_aversion: 1.0,
                num_clusters: 2,
            });
        let jy_tba_bergomi_nco_metric = jy_value
            + tba.net_roll_advantage.val()
            + pool.pv.val() * 1e-3
            + bg
            + nco.iter().sum::<f64>();
        let cheyette = price_cheyette_swaption_markov_projection(
            &CheyetteSwaptionSpec {
                notional: 100.0,
                strike: 0.032,
                option_expiry: 1.0,
                payment_times: vec![2.0, 3.0, 4.0, 5.0],
                mean_reversion: 0.05,
                sigma0: 0.008,
                skew_b: -1.5,
                is_payer: true,
            },
            &active_curves.curves[0],
        );
        let cmo = price_cmo_waterfall(
            &CmoWaterfallSpec {
                original_balance: 100.0,
                wac: 0.05,
                pass_through_rate: 0.045,
                term_months: 24,
                psa_speed: 150.0,
                pac_collar_psa: Some((100.0, 300.0)),
                tranches: vec![
                    CmoTrancheSpec {
                        initial_balance: 60.0,
                        coupon_rate: 0.04,
                        is_pac: true,
                    },
                    CmoTrancheSpec {
                        initial_balance: 40.0,
                        coupon_rate: 0.045,
                        is_pac: false,
                    },
                ],
            },
            &active_curves.curves[0],
            0.0,
        );
        let qrh = qrh_implied_vol_expansion(
            &QuadraticRoughHestonParams {
                hurst: 0.1,
                nu: 0.35,
                lambda: 1.2,
                a: 0.45,
                b: 0.2,
                c: market.eq_vol * market.eq_vol,
                z0: 0.0,
            },
            market.eq_spot,
            market.eq_spot,
            1.0,
        );
        let ctd = analyze_treasury_futures_ctd(&TreasuryFuturesBasketSpec {
            futures_price: 98.5,
            delivery_time: 0.25,
            repo_rate: rate,
            notional_standard_yield: 0.06,
            deliverables: vec![
                TreasuryFutureDeliverable {
                    clean_price: 99.2,
                    coupon_rate: 0.06,
                    remaining_semiannual_periods: 16,
                    accrued_interest_spot: 0.5,
                    accrued_interest_delivery: 1.0,
                    interim_coupon: 0.0,
                    yield_vol: 0.008,
                    modified_duration: 6.5,
                },
                TreasuryFutureDeliverable {
                    clean_price: 89.0,
                    coupon_rate: 0.045,
                    remaining_semiannual_periods: 18,
                    accrued_interest_spot: 0.4,
                    accrued_interest_delivery: 0.8,
                    interim_coupon: 0.0,
                    yield_vol: 0.008,
                    modified_duration: 7.2,
                },
            ],
        })
        .option_adjusted_futures_price;
        let prdc = price_prdc_note_hybrid(&PrdcNoteSpec {
            notional: 100.0,
            spot_fx: 150.0,
            r_dom: 0.01,
            r_for: 0.04,
            a_dom: 0.05,
            sigma_dom: 0.008,
            a_for: 0.08,
            sigma_for: 0.01,
            sigma_fx: 0.12,
            rho_fx_dom: 0.3,
            rho_fx_for: -0.2,
            rho_dom_for: 0.25,
            coupon_times: vec![1.0, 2.0],
            foreign_gearing: 0.15,
            domestic_gearing: 0.10,
            coupon_cap: 0.08,
            fx_knockout_barrier: Some(180.0),
        })
        .npv;
        let factor_attr = factor_risk_attribution(
            &[0.4, 0.6],
            &[vec![1.1, 0.3], vec![0.8, 0.9]],
            &[vec![0.04, 0.005], vec![0.005, 0.02]],
            &[0.01, 0.015],
        )
        .total_volatility;
        let dd_returns = (0..16)
            .map(|i| -0.045 + 0.006 * i as f64 - 0.002 * rate)
            .collect::<Vec<_>>();
        let evar_cdar = conditional_drawdown_at_risk(&dd_returns, 0.75).cdar
            + entropic_value_at_risk(&dd_returns, 0.90);
        let base_quotes = vec![
            BaseCorrelationTrancheQuote {
                attachment: 0.0,
                detachment: 0.03,
                running_spread: 0.015 + rate,
                upfront: 0.0,
            },
            BaseCorrelationTrancheQuote {
                attachment: 0.03,
                detachment: 0.07,
                running_spread: 0.02 + rate,
                upfront: 0.0,
            },
        ];
        let base_corr = bootstrap_base_correlation_curve(
            &base_quotes,
            0.02 + rate * 0.1,
            0.4,
            rate,
            &[1.0, 2.0, 3.0, 4.0, 5.0],
        );
        let (_, base_fair, _) = ql_credit::price_mezzanine_tranche_base_correlation(
            &base_corr,
            0.02,
            0.05,
            0.02 + rate,
            100.0,
        );
        let cheyette_cmo_qrh_evar_metric = cheyette.npv.val()
            + cmo.total_structure_pv.val()
            + qrh.val()
            + ctd
            + prdc
            + evar_cdar
            + factor_attr
            + base_fair.val();
        let suite29_curve = FlatForwardCurve::new(market.ref_date, rate);
        let asw = analyze_bond_asset_swap_and_z_spread(
            &BondAssetSwapSpec {
                clean_price: 0.97,
                accrued_interest: 0.01,
                coupon_rate: 0.04,
                payment_times: vec![1.0, 2.0, 3.0, 4.0, 5.0],
                accrual_fractions: vec![1.0; 5],
            },
            &suite29_curve,
        );
        let mf = price_markov_functional_1f(
            &MarkovFunctionalSwaptionSpec {
                expiry: 1.0,
                payment_times: vec![2.0, 3.0, 4.0, 5.0],
                mean_reversion: 0.05 + rate * 0.1,
                atm_normal_vol: 0.008 + market.eq_vol * 0.01,
                sabr_rho: -0.25,
                sabr_nu: 0.35,
                strike: 0.031 + rate * 0.05,
                notional: 100.0,
                is_payer: true,
            },
            &suite29_curve,
            12,
        );
        let ba_cva = compute_ba_cva_capital(&BaCvaPortfolioSpec {
            counterparties: vec![BaCvaCounterpartySpec {
                risk_weight: 0.05,
                effective_maturity: 3.0,
                ead: 100.0 + market.eq_vol * 20.0,
                single_name_hedges: vec![BaCvaSingleNameHedge {
                    notional: 35.0,
                    maturity: 3.0,
                    hedge_correlation: 0.8,
                }],
            }],
            index_hedges: vec![],
            hurdle_rate: 0.10,
            risk_free_rate: rate,
        });
        let black_cox = analyze_structural_credit_black_cox(&BlackCoxStructuralSpec {
            asset_value: 140.0,
            debt_face_value: 100.0,
            default_barrier: 85.0,
            barrier_growth_rate: 0.02,
            asset_vol: 0.20 + market.eq_vol,
            risk_free_rate: rate + credit_bump,
            asset_payout_rate: 0.01,
            maturity: 3.0,
            recovery_rate: 0.40,
        });
        let ah_slice = solve_andreasen_huge_step(
            &AndreasenHugeGridSpec {
                forward: 100.0,
                rate,
                dt: 0.5,
                strike_min: 70.0,
                strike_max: 130.0,
                n_grid: 25,
                local_vol_atm: 0.18 + market.eq_vol,
                local_vol_skew: -0.15,
                local_vol_smile: 0.10,
            },
            None,
        );
        let ah_call = interpolate_andreasen_huge_call(&ah_slice, 100.0);
        let suite29_curve_futures = CommodityFuturesCurve::from_futures_pillars(
            vec![0.25, 0.50, 0.75, 1.0],
            &[
                45.0 + market.eq_vol * 5.0 + market.eq_spot * 1e-3,
                58.0,
                42.0,
                62.0,
            ],
            ql_commodities::SeasonalParams {
                a1: 0.0,
                b1: 0.0,
                a2: 0.0,
                b2: 0.0,
            },
        );
        let bess = price_bess_arbitrage_dp(
            &BessSpec {
                decision_times: vec![0.25, 0.50, 0.75, 1.0],
                energy_capacity_mwh: 4.0,
                initial_soc_mwh: 2.0,
                max_charge_mw: 8.0,
                max_discharge_mw: 8.0,
                charge_efficiency: 0.92,
                discharge_efficiency: 0.92,
                cycle_degradation_cost: 1.5,
                ancillary_reserve_rate: 2.0,
                soc_grid_points: 3,
            },
            &suite29_curve_futures,
            1.5,
            0.35 + market.eq_vol,
            rate,
        );
        let fx_accumulator = price_fx_accumulator_strip_no_ko(&FxAccumulatorSpec {
            base_notional_per_fixing: 1.0,
            spot: market.eq_spot,
            strike: 100.0,
            knockout_barrier: 120.0,
            r_dom: rate + credit_bump,
            r_for: 0.01,
            vol: market.eq_vol.max(0.01),
            fixing_times: vec![0.25, 0.50, 0.75, 1.0],
            guaranteed_fixings: 0,
            downside_gearing: 1.2,
            is_accumulator: true,
            smoothing_eps: 1e-6,
        });
        let atlas = price_atlas_option_mc_ad(
            &AtlasOptionSpec {
                spots: vec![market.eq_spot, market.eq_spot * 1.02, market.eq_spot * 0.98],
                vols: vec![market.eq_vol.max(0.01); 3],
                div_yields: vec![0.01; 3],
                correlation: 0.35,
                rate: rate + credit_bump,
                expiry: 1.0,
                strike: 0.0,
                notional: 1.0,
                remove_best: 0,
                remove_worst: 0,
            },
            32,
            17,
        );
        let take_or_pay = price_take_or_pay_contract(
            &TakeOrPayContractSpec {
                decision_times: vec![0.25, 0.50, 0.75, 1.0],
                strike: 50.0 + credit_bump,
                daily_min_qty: 1.0,
                daily_max_qty: 3.0,
                cumulative_min_qty: 6.0,
                cumulative_max_qty: 10.0,
                shortfall_penalty_rate: 50.0,
                daily_discretization_steps: 2,
            },
            &suite29_curve_futures,
            1.5,
            0.30 + market.eq_vol,
            rate + credit_bump,
        );
        let bl = idzorek_black_litterman_posterior(&IdzorekBlackLittermanSpec {
            covariance: vec![vec![0.04, 0.01], vec![0.01, 0.09]],
            market_weights: vec![0.6, 0.4],
            risk_aversion: 2.5,
            tau: 0.05,
            view_matrix: vec![vec![1.0, -1.0]],
            view_returns: vec![0.03 + rate * 0.1],
            view_confidences: vec![0.65 + market.eq_vol * 0.1],
        });
        let kelly = kelly_fractional_allocation(&KellyAllocationSpec {
            expected_returns: vec![0.05 + rate, 0.07 + market.eq_vol],
            covariance: vec![vec![0.04, 0.01], vec![0.01, 0.09]],
            risk_free_rate: rate,
            max_kelly_fraction: 0.50,
            max_drawdown_limit: 0.20,
            drawdown_tail_prob: 0.10,
        });
        let dark_lit = optimal_dark_lit_execution(&DarkLitRoutingSpec {
            initial_inventory: 100.0,
            horizon: 1.0,
            num_steps: 4,
            volatility: market.eq_vol,
            lit_temporary_impact: 1e-3,
            lit_permanent_impact: 2e-4,
            dark_fill_intensity: 1.5 + rate * 2.0,
            risk_aversion: 0.25,
        });
        let asw_mf1f_ah_bess_ep_metric = asw.z_spread.val()
            + asw.par_asset_swap_spread.val()
            + mf.swaption_npv.val()
            + mf.cms_swaplet_rate.val()
            + ba_cva.capital_charge.val()
            + black_cox.black_cox_cds_spread.val()
            + ah_call.val()
            + bess.total_npv.val()
            + bl.weights.iter().map(|x| x.val()).sum::<f64>()
            + kelly.effective_kelly_fraction.val()
            + kelly.expected_log_growth_rate.val()
            + dark_lit.expected_total_cost.val()
            + fx_accumulator.val()
            + atlas.val()
            + take_or_pay.npv.val()
            + market.eq_spot * 1e-6;
        let suite30_for_curve =
            FlatForwardCurve::new(market.ref_date, rate * 0.85 + inflation * 0.2);
        let suite30_csa_curve =
            FlatForwardCurve::new(market.ref_date, rate * 0.90 + credit_bump * 0.3);
        let mtm_xccs = price_mtm_resetting_xccs(
            &MtmResettingXccs {
                for_notional: 100.0,
                spot_fx: market.eq_spot + (market.eq_spot - 100.0) * 0.001,
                payment_times: vec![0.5, 1.0, 1.5, 2.0],
                accrual_fractions: vec![0.5; 4],
                for_basis_spread: -0.0015 - credit_bump * 0.2,
                dom_spread: 0.0,
                receive_foreign: true,
            },
            &suite29_curve,
            &suite30_for_curve,
            &suite30_csa_curve,
        );
        let tenor_basis = price_tenor_basis_swap(
            &TenorBasisSwapSpec {
                notional: 100.0,
                short_leg_times: vec![0.5, 1.0],
                long_leg_times: vec![1.0],
                short_leg_basis_spread: 0.001 + credit_bump * 0.1,
                pay_short_leg: true,
            },
            &suite29_curve,
            &suite30_for_curve,
            &suite30_csa_curve,
        );
        let callable_oas = analyze_callable_bond_oas_ad(&CallableBondOasSpec {
            market_dirty_price: 100.0 - credit_bump * 50.0,
            face_amount: 100.0,
            coupon_rate: 0.04 + inflation * 0.2,
            payment_times: vec![1.0, 2.0, 3.0],
            call_price: Some(101.0),
            put_price: None,
            short_rate: rate,
            short_rate_vol: 0.012 + market.eq_vol * 0.02,
            tree_steps: 8,
            smoothing_eps: 1e-3,
        });
        let ctd_colva = compute_multicurrency_ctd_colva(&MultiCurrencyCsaSpec {
            eligible_currency_spreads: vec![
                0.008 + rate * 0.1,
                0.010 + credit_bump * 0.5,
                0.009 + inflation * 0.3,
            ],
            spread_vols: vec![0.006 + market.eq_vol * 0.01, 0.008, 0.007],
            cross_currency_corr: 0.25,
            collateral_balance_profile: vec![50.0, 40.0],
            payment_times: vec![0.5, 1.0],
        });
        let turlakov_wwr = compute_turlakov_wwr_cva_fva(&TurlakovWwrSpec {
            times: vec![0.5, 1.0],
            base_epe: vec![10.0, 14.0],
            stressed_epe: vec![25.0 + (100.0 - market.eq_spot).max(0.0), 32.0],
            base_mtm: vec![8.0, 10.0],
            stressed_mtm: vec![20.0, 24.0],
            sovereign_hazard_rate: 0.02 + credit_bump,
            counterparty_hazard_rate: 0.025 + credit_bump,
            crisis_prob_threshold: 0.08,
            coupling_lambda: 0.45,
            lgd: 0.60,
            base_funding_spread: 0.01,
            stressed_funding_spread: 0.025 + credit_bump,
            discount_rate: rate,
        });
        let zabr_q = evaluate_zabr_smile(
            &ZabrParams {
                alpha: 0.18 + market.eq_vol * 0.5,
                beta: 0.7,
                nu: 0.40,
                rho: -0.25,
                gamma: 0.85,
            },
            market.eq_spot,
            105.0,
            1.0,
        );
        let pdv_iv = pdv_implied_vol_expansion(
            &GuyonPdvParams {
                beta0: 0.15 + market.eq_vol * 0.5,
                beta1: -0.12,
                beta2: 0.25,
                theta1: 0.5,
                theta2: 0.5,
                r10: -0.05,
                r11: -0.02,
                r20: 0.04,
                r21: 0.04,
            },
            market.eq_spot,
            95.0,
            1.0,
        );
        let fx_kiko = price_fx_kiko_option(&FxKikoOptionSpec {
            spot: market.eq_spot,
            strike: 100.0,
            lower_barrier: 75.0,
            upper_barrier: 125.0,
            vol: market.eq_vol,
            expiry: 1.0,
            r_dom: rate,
            r_for: 0.01,
            is_call: true,
            lower_is_ko_upper_is_ki: true,
        });
        let fx_wb = price_fx_window_barrier_option(&FxWindowBarrierSpec {
            spot: market.eq_spot,
            strike: 100.0,
            barrier: 130.0,
            vol: market.eq_vol,
            expiry: 1.0,
            r_dom: rate,
            r_for: 0.01,
            window_start: 0.1,
            window_end: 0.8,
            is_up_and_out: true,
            is_call: true,
        });
        let everest_val = price_everest_option_mc_ad(
            &EverestOptionSpec {
                spots: vec![market.eq_spot, 102.0, 98.0],
                vols: vec![market.eq_vol, 0.22, 0.20],
                correlation: 0.4,
                rate,
                expiry: 1.0,
                strike: 0.85,
                notional: 10.0,
                tau_temp: 0.02,
            },
            16,
        );
        let capped_timer = price_capped_timer_option_quadrature(
            &FiniteCapTimerOptionSpec {
                spot: market.eq_spot,
                strike: 100.0,
                rate,
                div_yield: 0.01,
                variance_budget: 0.04,
                t_max: 0.8,
                is_call: true,
            },
            &market.heston_params,
        );
        let weather_opt = price_weather_hdd_cdd_option(&WeatherDerivativeSpec {
            kind: DegreeDayKind::Hdd,
            temperature_base: 18.0,
            initial_temperature: 12.0 + inflation * 50.0,
            mean_level: 13.0,
            seasonal_amplitude: 5.0,
            seasonal_phase: 0.2,
            mean_reversion: 0.25,
            daily_vol: 2.0,
            market_price_risk: 0.05,
            times: vec![1.0, 2.0, 3.0],
            strike: 14.0,
            notional: 5.0,
            is_call: true,
            cap: Some(60.0),
        });
        let clean_spread = price_clean_spark_dark_spread(&CleanSparkDarkSpreadSpec {
            power: 80.0 + inflation * 100.0,
            fuel: 3.0,
            carbon: 20.0,
            heat_rate: 7.0,
            emission_factor: 0.5,
            strike: 10.0,
            vol_power: 0.22 + market.eq_vol * 0.2,
            vol_fuel: 0.30,
            vol_carbon: 0.35,
            rho_power_fuel: 0.45,
            rho_power_carbon: 0.25,
            rho_fuel_carbon: 0.20,
            rate,
            expiry: 1.0,
            option_type: OptionType::Call,
        });
        let min_torsion_enb = effective_number_of_bets_minimum_torsion(
            &[0.6, 0.4],
            &[
                vec![0.04 + market.eq_vol * 0.05, 0.012],
                vec![0.012, 0.09 + credit_bump * 0.5],
            ],
        );
        let ep_post = entropy_pooling_posterior(&EntropyPoolingSpec {
            scenario_returns: vec![vec![0.08, 0.02], vec![-0.04, 0.06], vec![0.02, -0.03]],
            prior_probs: vec![1.0 / 3.0; 3],
            view_matrix: vec![vec![0.08, -0.04, 0.02]],
            view_targets: vec![0.03 + rate * 0.2],
            risk_aversion: 2.5,
        });
        let mtmxccs_colva_zabr_weather_enb_metric = mtm_xccs.npv
            + tenor_basis.npv
            + callable_oas.oas * 100.0
            + ctd_colva.total_ctd_colva
            + turlakov_wwr.wwr_cva
            + zabr_q.call_price
            + pdv_iv
            + fx_kiko
            + fx_wb
            + everest_val
            + capped_timer.npv
            + weather_opt.npv
            + clean_spread
            + min_torsion_enb.enb
            + ep_post.weights[0];
        // Institutional engines: evaluate each live path against the
        // current scenario market and aggregate into the workstation telemetry.
        let suite31_mbs = analyze_mbs_burnout_oas_ad(
            &MbsBurnoutOasSpec {
                market_price: 101.0 + market.eq_spot * 0.01,
                original_balance: 100.0,
                wac: 0.06,
                pass_through_rate: 0.055,
                term_months: 24,
                seasoning_months: 12,
                turnover_cpr: 0.06,
                max_refi_cpr: 0.30,
                refi_slope: 60.0,
                refi_incentive_threshold: 0.005,
                burnout_beta: 10.0 + market.eq_vol,
                primary_secondary_spread: 0.01,
            },
            &active_curves.curves[0],
        )
        .oas;
        let suite31_zciis = price_zciis_capfloor_jarrow_yildirim(
            &ZciisCapFloorSpec {
                notional: 100.0,
                maturity_years: 5.0,
                strike_annual_rate: 0.02 + credit_bump,
                target_month: None,
                is_cap: true,
            },
            &active_curves.curves[0],
            &inflation_curve.curve,
            &JarrowYildirimParams {
                a_nom: 0.05,
                sigma_nom: 0.008,
                a_real: 0.04,
                sigma_real: 0.006,
                sigma_cpi: 0.012 + market.eq_vol * 0.01,
                rho_nom_real: 0.3,
                rho_nom_cpi: 0.2,
                rho_real_cpi: -0.1,
            },
        )
        .npv;
        let p19_credit = SurvivalProbabilityCurve::new(
            market.ref_date,
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            vec![0.02 + credit_bump; 6],
        );
        let suite31_cmcds = price_cmcds_market_model(
            &CmCdsMarketModelSpec {
                notional: 100.0,
                grid_times: vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                start_idx: 0,
                end_idx: 3,
                cm_tenor_periods: 2,
                participation_rate: 0.95,
                lgd: 0.6,
                forward_cds_vols: vec![0.30 + market.eq_vol * 0.1; 6],
                forward_cds_corr: 0.8,
            },
            &active_curves.curves[0],
            &p19_credit,
        )
        .seller_npv;
        let suite31_simm = compute_dynamic_simm_mva_and_spike(&DynamicSimmMvaSpec {
            times: vec![0.5, 1.0, 1.5],
            bucket_sensitivities_t0: vec![100.0 + summary.total_eq_delta.abs(), 70.0],
            bucket_decay_rates: vec![0.25, 0.30],
            risk_weights: vec![0.5, 0.6],
            concentration_thresholds: vec![80.0, 80.0],
            inter_bucket_corr: 0.35,
            scheduled_cashflows: vec![12.0, 15.0, 18.0],
            mpor_years: 10.0 / 252.0,
            margin_funding_spread: 0.015 + credit_bump,
            hazard_rate: 0.02 + credit_bump,
            lgd: 0.6,
            discount_rate: rate,
        })
        .total_aps_cva;
        let suite31_jlt = evaluate_jlt_rating_migration_credit(&JltRatingMigrationSpec {
            generator_matrix: vec![
                vec![-0.06, 0.045, 0.01, 0.005],
                vec![0.02, -0.09, 0.055, 0.015],
                vec![0.005, 0.025, -0.11, 0.08],
                vec![0.0, 0.0, 0.0, 0.0],
            ],
            risk_premium_multipliers: vec![1.2 + credit_bump, 1.4, 1.6, 1.0],
            initial_rating_index: 0,
            horizon_years: 3.0,
            payment_times: vec![1.0, 2.0, 3.0],
            base_coupon_rate: 0.04,
            downgrade_step_up_spreads: vec![0.0, 0.005, 0.015, 0.0],
            recovery_rate: 0.4,
            risk_free_rate: rate,
        })
        .step_up_bond_price;
        let suite31_qou = evaluate_quintic_ou_spx_vix(
            &QuinticOuParams {
                xi0: 0.04 + market.eq_vol * 0.01,
                kappa: 2.5,
                nu: 0.8,
                rho: -0.7,
                alpha0: 1.0,
                alpha1: 0.30,
                alpha3: 0.10,
                alpha5: 0.02,
            },
            0.5,
            1.0 / 12.0,
            20.0,
            (-rate * 0.5).exp(),
        )
        .vix_call_price;
        let suite31_fbs = evaluate_free_boundary_sabr(
            &FreeBoundarySabrParams {
                forward: -0.003 + market.eq_spot * 1e-5,
                expiry: 1.0,
                alpha: 0.008 + market.eq_vol * 0.001,
                beta: 0.25,
                rho: -0.20,
                nu: 0.40,
            },
            -0.001,
            (-rate).exp(),
        )
        .call_price;
        let suite31_afv = price_convertible_bond_afv_pde(
            &AfvConvertibleBondSpec {
                spot: market.eq_spot,
                conversion_ratio: 1.0,
                face_value: 100.0,
                coupon_rate: 0.03,
                maturity: 1.5,
                rate,
                div_yield: 0.01,
                vol: market.eq_vol,
                base_hazard_rate: 0.02 + credit_bump,
                hazard_equity_elasticity: 1.2,
                equity_loss_on_default_eta: 0.5,
                bond_recovery_rate: 0.4,
                call_price: Some(115.0),
                soft_call_trigger_spot: Some(130.0),
                put_price: Some(95.0),
            },
            15,
            8,
        )
        .total_price;
        let suite31_gswap = price_gamma_swap_and_variance_option(&GammaSwapAndVarOptionSpec {
            spot: market.eq_spot,
            rate,
            div_yield: 0.01,
            expiry: 1.0,
            cut_strike: 100.0,
            variance_strike: 0.04,
            quotes: vec![
                VarianceSwapStrikeQuote {
                    strike: 85.0,
                    implied_vol: 0.24,
                },
                VarianceSwapStrikeQuote {
                    strike: 100.0,
                    implied_vol: 0.20,
                },
                VarianceSwapStrikeQuote {
                    strike: 115.0,
                    implied_vol: 0.18,
                },
            ],
            heston: HestonParams {
                v0: market.heston_params.v0,
                kappa: 2.0,
                theta: 0.04,
                sigma_v: 0.35,
                rho: -0.7,
            },
            is_variance_call: true,
        })
        .variance_option_price;
        let suite31_cs = price_clewlow_strickland_strip_swaption(&ClewlowStricklandSwaptionSpec {
            option_expiry: 0.5,
            delivery_times: vec![0.75, 1.0, 1.25],
            forward_prices: vec![75.0 + market.eq_spot * 0.01, 76.0, 74.0],
            delivery_weights: vec![1.0 / 3.0; 3],
            strike: 74.5,
            rate,
            sigma_short: 0.32 + market.eq_vol * 0.1,
            alpha_short: 1.1,
            sigma_long: 0.15,
            rho_factors: 0.2,
            seasonal_vol_amp: 0.05,
            is_payer_call: true,
        })
        .npv;
        let suite31_mm = solve_avellaneda_stoikov_market_making(&AvellanedaStoikovMmSpec {
            mid_price: market.eq_spot,
            initial_inventory: 3.0 + credit_bump * 100.0,
            horizon: 1.0,
            num_steps: 6,
            volatility: market.eq_vol,
            risk_aversion: 0.5,
            order_book_kappa: 1.5,
            base_arrival_intensity: 10.0,
            alpha_drift: 0.01,
        })
        .expected_spread_capture_pnl;
        let suite31_cdar = optimize_mean_cdar_portfolio(&MeanCdarPortfolioSpec {
            path_asset_returns: vec![
                vec![0.03, 0.01],
                vec![-0.06, -0.01],
                vec![-0.04, -0.005],
                vec![0.04, 0.012],
            ],
            expected_returns: vec![0.09 + market.eq_vol * 0.01, 0.04],
            cdar_aversion: 4.0,
            confidence: 0.80,
            smoothing_eps: 1e-3,
        })
        .cdar;
        let suite31_schur = schur_complementary_hrp(&SchurHrpSpec {
            covariance: vec![
                vec![0.04 + market.eq_vol * 0.01, 0.012],
                vec![0.012, 0.09 + credit_bump],
            ],
            gamma: 0.6,
        })
        .portfolio_variance;
        let suite31_oas = oas_and_nonlinear_shrinkage_covariance(&[
            vec![0.02 + market.eq_vol * 0.001, -0.01],
            vec![-0.015, 0.025 + credit_bump * 0.1],
            vec![0.01, 0.005],
            vec![-0.005, -0.01],
        ])
        .oas_shrinkage_intensity;
        let burnout_cmcds_quintic_afv_cs_schur_metric = suite31_mbs * 100.0
            + suite31_zciis
            + suite31_cmcds
            + suite31_simm
            + suite31_jlt
            + suite31_qou
            + suite31_fbs * 100.0
            + suite31_afv
            + suite31_gswap
            + suite31_cs
            + suite31_mm
            + suite31_cdar
            + suite31_schur
            + suite31_oas;
        let krd_lpi_coco_bergomi2f_cgmy_gueant_meucci_metric =
            Self::krd_lpi_coco_bergomi2f_cgmy_gueant_meucci_live_metric(&market, credit_bump);
        let blotter_rows = vec![
            ("IRS 5Y PayFix".to_string(), irs_npv, "IFT".to_string()),
            ("Heston Call 1Y".to_string(), heston_npv, "COS".to_string()),
            (
                "RoughHest H=.1".to_string(),
                rough_npv,
                "Lift 8-Fac".to_string(),
            ),
            ("Autocall Note".to_string(), script_npv, "AAD".to_string()),
            ("CDS 5Y BuyProt".to_string(), cds_npv, "IFT".to_string()),
            (
                "ZCIIS 5Y CPI".to_string(),
                zciis_npv,
                "Seasonal".to_string(),
            ),
            (
                "FX 25D VV Call".to_string(),
                fx.price_vanna_volga(fx.k3, true).val(),
                "Dual3".to_string(),
            ),
            (
                "EXOT-BAR-DN-OUT-1Y".to_string(),
                barrier_npv,
                "Dual5 BGK".to_string(),
            ),
            (
                "CMDTY-WTI-SS2F-1Y".to_string(),
                commodity_option + crack,
                "SS2F/Kirk".to_string(),
            ),
            ("G2++ Swaption".to_string(), g2_npv, "G2 Quad".to_string()),
            ("LEVY-VG-COS-1Y".to_string(), levy_npv, "COS VG".to_string()),
            (
                "CONV-TF-BOND-3Y".to_string(),
                conv_npv.val(),
                "TF + ASB".to_string(),
            ),
            (
                "SOFR RFR SABR 1Y".to_string(),
                rfr_npv,
                "Willems".to_string(),
            ),
            (
                "EURUSD XCCS 5Y".to_string(),
                xccs_npv,
                "IFT Basis".to_string(),
            ),
            ("Portfolio ES 97.5%".to_string(), es, "Acerbi".to_string()),
            (
                "Bermudan HW 3Y".to_string(),
                bermudan_value,
                "Tree IFT".to_string(),
            ),
            (
                "SA-CCR EAD".to_string(),
                sa_report.ead.val(),
                "BCBS279".to_string(),
            ),
            (
                "Commodity Swing".to_string(),
                swing_value,
                "OU DP".to_string(),
            ),
            ("Box Markowitz".to_string(), qp_value, "KKT IFT".to_string()),
            (
                "Gas Storage DP".to_string(),
                storage_value,
                "OU DP".to_string(),
            ),
        ];
        WorkstationFrameData {
            tick: self.tick,
            scenario: self.scenario,
            chart_mode: self.chart_mode,
            eval_micros: elapsed,
            dag_recomputed_trades: summary.last_trade_recomputes,
            dag_total_trades: self.trades.len(),
            dag_curves_rebuilt: summary.last_curve_recomputes > 0,
            total_npv: adjusted_total_npv,
            intraday_pnl: adjusted_total_npv - prev,
            eq_delta: summary.total_eq_delta,
            eq_vega,
            fx_spot_delta: fx_delta,
            inflation_par_delta_sum: inflation,
            cva,
            dva,
            fva,
            mva,
            simm_initial_margin: simm,
            ir_dv01_buckets: ir_buckets,
            credit_cs01_buckets: credit_buckets,
            jump_to_default: jtd,
            bermudan_sabr_metric: bermudan_value + sabr_metric,
            sacc_swing_qp_metric: sa_report.ead.val() + swing_value + qp_value,
            slv_rough_worst_of_metric: rough_metric,
            frtb_cvar_execution_metric: execution_metric,
            vix_parisian_robust_metric,
            double_heston_tarf_coco_hrp_metric,
            jy_tba_bergomi_nco_metric,
            cheyette_cmo_qrh_evar_metric,
            asw_mf1f_ah_bess_ep_metric,
            mtmxccs_colva_zabr_weather_enb_metric,
            burnout_cmcds_quintic_afv_cs_schur_metric,
            sinhou_mb_rbergomi_choi_afs_expectile_metric,
            monotone_convex_clark_saccr_rvol_cartea_paleologo_metric: monotone_convex_clark_saccr_rvol_cartea_live_metric(
                &market,
                credit_bump,
            ),
            krd_lpi_coco_bergomi2f_cgmy_gueant_meucci_metric,
            rkhs_fmm_vv_lsv_jlt_ctd_qrh_parisian_aid_propagator_nco_dml_metric: self
                .rkhs_fmm_vv_lsv_jlt_ctd_qrh_parisian_aid_nco_live_metric(),
            mbs_rmv_mo_sig_garch_rie_gp_ierp_metric: self.mbs_io_po_rmv_mo_xva_dilution_sig_garch_pot_live_metric(),
            kalman_vecm_hj_ifrs9_cpt_hasbrouck_fv_lando_lppl_cbarb_causal_malliavin_metric:
                Self::kalman_rts_vecm_hj_sdf_ifrs9_cpt_hasbrouck_live_metric_from_market(&market, credit_bump),
            mf_rates_wildcard_ctd_pivot_tarf_bergomi_metric: Self::mf_rates_wildcard_ctd_pivot_tarf_bergomi_live_metric_from_market(&market, credit_bump),
            cochrane_ftpl_g2_twist_essvi_offshore_cb_metric: Self::cochrane_ftpl_g2_twist_essvi_offshore_cb_live_metric_from_market(&market, credit_bump),
            veronesi_conv_lando_gen_gatheral_corridor_metric: Self::veronesi_conv_lando_gen_gatheral_corridor_live_metric_from_market_with_bump(
                &market,
                credit_bump,
            ),
            romer_taylor_damodaran_crp_christoffersen_var_metric: Self::romer_taylor_damodaran_crp_christoffersen_var_live_metric_from_market_with_bump(
                &market,
                credit_bump,
            ),
            fabozzi_krd_cmo_pac_asquith_cb_asc470_colva_metric: Self::fabozzi_krd_cmo_pac_asquith_cb_asc470_colva_live_metric_from_market(&market, credit_bump),
            cheyette_caplet_adb_ndirs_zabr_qrh_cmcds_adi_metric: Self::cheyette_caplet_adb_ndirs_zabr_qrh_cmcds_adi_live_metric_from_market(&market, credit_bump),
            rebonato_cms_leland_toft_ascot_pool_roll_rie_metric: Self::rebonato_cms_leland_toft_ascot_pool_roll_rie_live_metric_from_market(&market, credit_bump),
            tuckman_repo_bk_fva_decs_io_po_kyle_pin_gjr_lppl_metric: Self::tuckman_repo_bk_fva_decs_io_po_kyle_pin_gjr_lppl_live_metric_from_market(&market, credit_bump),
            hagan_west_ctd_switch_afv_cb_kth_default_sa_cva_metric: Self::hagan_west_ctd_switch_afv_cb_kth_default_sa_cva_live_metric_from_market(&market, credit_bump),
            brigo_csa_ctd_callable_oas_jlt_corridor_lsm_metric: Self::brigo_csa_ctd_callable_oas_jlt_corridor_lsm_live_metric_from_market(&market, credit_bump),
            brigo_nss_krd_tips_floor_rmv_triangle_sticky_lv_metric: Self::brigo_nss_krd_tips_floor_rmv_triangle_sticky_lv_live_metric_from_market(&market, credit_bump),
            hagan_west_tension_pac_cmo_fama_mac_beth_asvi_bgk_metric: Self::hagan_west_tension_pac_cmo_fama_mac_beth_asvi_bgk_live_metric_from_market(&market, credit_bump),
            brigo_xccy_mtm_spec_pool_marshall_olkin_vix_vvix_metric: Self::brigo_xccy_mtm_spec_pool_marshall_olkin_vix_vvix_live_metric_from_market(&market, credit_bump),
            brigo_ois_fallback_collared_frn_cds_fep_spark_prdc_metric: Self::brigo_ois_fallback_collared_frn_cds_fep_spark_prdc_live_metric_from_market(&market, credit_bump),
            andersen_cms_special_repo_cds_upfront_ssr_kva_crack_metric: Self::andersen_cms_special_repo_cds_upfront_ssr_kva_crack_live_metric_from_market(&market, credit_bump),
            darbyshire_step_ois_cb_soft_call_cdx_skew_malz_fly_metric: Self::darbyshire_step_ois_cb_soft_call_cdx_skew_malz_fly_live_metric_from_market(&market, credit_bump),
            henrard_tenor_basis_msr_recapture_cdo_base_corr_kiko_metric:
                Self::henrard_tenor_basis_msr_recapture_cdo_base_corr_kiko_live_metric_from_market(
                    &market,
                    credit_bump,
                ),
            brigo_diff_swap_callable_muni_bkm_skew_break_cva_metric:
                Self::brigo_diff_swap_callable_muni_bkm_skew_break_cva_live_metric_from_market(
                    &market,
                    credit_bump,
                ),
            andersen_sofr_fut_hayre_mbs_pedersen_cdx_dupire_lv_metric:
                Self::andersen_sofr_fut_hayre_mbs_pedersen_cdx_dupire_lv_live_metric_from_market(
                    &market,
                    credit_bump,
                ),
            litterman_scheinkman_pca_fly_tf_split_cb_double_t_cdo_lee_wings_metric:
                Self::litterman_scheinkman_pca_fly_tf_split_cb_double_t_cdo_lee_wings_live_metric_from_market(
                    &market,
                    credit_bump,
                ),
            piterbarg_collateral_opt_tuckman_rolldown_merton_kmv_bartlett_sabr_metric:
                Self::piterbarg_collateral_opt_tuckman_rolldown_merton_kmv_bartlett_sabr_live_metric_from_market(
                    &market,
                    credit_bump,
                ),
            gsw_svensson_curve_fabozzi_mbs_esf_vasicek_gordy_irb_carr_wu_vol_metric:
                Self::gsw_svensson_curve_fabozzi_mbs_esf_vasicek_gordy_irb_carr_wu_vol_live_metric_from_market(
                    &market,
                    credit_bump,
                ),
            kim_wright_shadow_brennan_schwartz_cb_duffie_singleton_rmv_fukasawa_gamma_metric:
                Self::kim_wright_shadow_brennan_schwartz_cb_duffie_singleton_rmv_fukasawa_gamma_live_metric_from_market(
                    &market,
                    credit_bump,
                ),
            jps_unspanned_macro_kalotay_refunding_hull_white_ntd_derman_sticky_metric:
                Self::jps_unspanned_macro_kalotay_refunding_hull_white_ntd_derman_sticky_live_metric_from_market(
                    &market,
                    credit_bump,
                ),
            lyashenko_fmm_caplet_tuckman_cpi_seasonality_brigo_alfonsi_cir_fouque_sv_metric:
                Self::lyashenko_fmm_caplet_tuckman_cpi_seasonality_brigo_alfonsi_cir_fouque_sv_live_metric_from_market(
                    &market,
                    credit_bump,
                ),
            jsz_canonical_gdtsm_tsiveriotis_fernandes_cb_laurent_gregory_cdo_broadie_jain_varswap_metric:
                Self::jsz_canonical_gdtsm_tsiveriotis_fernandes_cb_laurent_gregory_cdo_broadie_jain_varswap_live_metric_from_market(
                    &market,
                    credit_bump,
                ),
            bianchetti_two_curve_quanto_bdt_callable_bond_schonbucher_cds_swaption_bates_svj_metric:
                Self::bianchetti_two_curve_quanto_bdt_callable_bond_schonbucher_cds_swaption_bates_svj_live_metric_from_market(
                    &market,
                    credit_bump,
                ),
            andersen_piterbarg_cms_spread_fabozzi_z_bond_cmo_duffie_garleanu_affine_cdo_carr_lee_metric:
                Self::andersen_piterbarg_cms_spread_fabozzi_z_bond_cmo_duffie_garleanu_affine_cdo_carr_lee_live_metric_from_market(
                    &market,
                    credit_bump,
                ),
            piterbarg_ctd_collateral_tuckman_make_whole_bond_brigo_morini_cmcds_hagan_shifted_sabr_metric:
                Self::piterbarg_ctd_collateral_tuckman_make_whole_bond_brigo_morini_cmcds_hagan_shifted_sabr_live_metric_from_market(
                    &market,
                    credit_bump,
                ),
            mercurio_fva_multi_curve_swap_ingersoll_contingent_call_cb_hull_white_implied_copula_cdo_gatheral_jacquier_svi_jw_metric:
                Self::mercurio_fva_multi_curve_swap_ingersoll_contingent_call_cb_hull_white_implied_copula_cdo_gatheral_jacquier_svi_jw_live_metric_from_market(
                    &market,
                    credit_bump,
                ),
            ametrano_bianchetti_tenor_basis_fabozzi_hayre_io_po_strip_hull_brigo_wwr_cds_bossens_vanna_volga_barrier_metric:
                Self::ametrano_bianchetti_tenor_basis_fabozzi_hayre_io_po_strip_hull_brigo_wwr_cds_bossens_vanna_volga_barrier_live_metric_from_market(
                    &market,
                    credit_bump,
                ),
            smith_wilson_ufr_kalotay_williams_fabozzi_callable_schonbucher_clayton_cdo_buehler_variance_curve_metric:
                Self::smith_wilson_ufr_kalotay_williams_fabozzi_callable_schonbucher_clayton_cdo_buehler_variance_curve_live_metric_from_market(
                    &market,
                    credit_bump,
                ),
            mcculloch_tax_curve_andersen_buffum_cb_okane_recovery_lock_cds_derman_kani_implied_tree_metric:
                Self::mcculloch_tax_curve_andersen_buffum_cb_okane_recovery_lock_cds_derman_kani_implied_tree_live_metric_from_market(
                    &market,
                    credit_bump,
                ),
            hagan_west_monotone_convex_fabozzi_effective_duration_oas_frye_altman_downturn_lgd_gatheral_jacquier_svi_arbitrage_metric:
                Self::hagan_west_monotone_convex_fabozzi_effective_duration_oas_frye_altman_downturn_lgd_gatheral_jacquier_svi_arbitrage_live_metric_from_market(
                    &market,
                    credit_bump,
                ),
            mercurio_russo_ibor_ois_basis_jarrow_yildirim_yoy_inflation_duffie_lando_hybrid_cds_bayer_friz_gatheral_rough_skew_metric:
                Self::mercurio_russo_ibor_ois_basis_jarrow_yildirim_yoy_inflation_duffie_lando_hybrid_cds_bayer_friz_gatheral_rough_skew_live_metric_from_market(
                    &market,
                    credit_bump,
                ),
            filipovic_larsson_trolle_linear_rational_duffie_krishnamurthy_special_repo_duffie_saita_wang_stochastic_default_carr_madan_neuberger_log_contract_metric:
                Self::filipovic_larsson_trolle_linear_rational_duffie_krishnamurthy_special_repo_duffie_saita_wang_stochastic_default_carr_madan_neuberger_log_contract_live_metric_from_market(
                    &market,
                    credit_bump,
                ),
            lyashenko_mercurio_rfr_in_arrears_pennacchi_sundaresan_coco_at1_pedersen_brigo_cds_index_fep_broadie_jain_sepp_svj_volswap_metric:
                Self::lyashenko_mercurio_rfr_in_arrears_pennacchi_sundaresan_coco_at1_pedersen_brigo_cds_index_fep_broadie_jain_sepp_svj_volswap_live_metric_from_market(
                    &market,
                    credit_bump,
                ),
            cieslak_povala_trend_inflation_cycle_gabaix_krishnamurthy_vigneron_mbs_oas_errais_giesecke_goldberg_hawkes_credit_martin_bondarenko_svix_lower_bound_metric:
                Self::cieslak_povala_trend_inflation_cycle_gabaix_krishnamurthy_vigneron_mbs_oas_errais_giesecke_goldberg_hawkes_credit_martin_bondarenko_svix_lower_bound_live_metric_from_market(
                    &market,
                    credit_bump,
                ),
            bianchetti_mercurio_multi_curve_fra_quanto_acharya_amihud_bharath_liquidity_stress_brigo_alfonsi_correlated_cir_cds_fukasawa_asymptotic_skew_varswap_metric:
                Self::bianchetti_mercurio_multi_curve_fra_quanto_acharya_amihud_bharath_liquidity_stress_brigo_alfonsi_correlated_cir_cds_fukasawa_asymptotic_skew_varswap_live_metric_from_market(
                    &market,
                    credit_bump,
                ),
            hanson_stein_greenwood_vayanos_duration_supply_fleckenstein_longstaff_lustig_tips_puzzle_collin_dufresne_goldstein_yang_super_senior_cdo_todorov_option_spot_volatility_metric:
                Self::hanson_stein_greenwood_vayanos_duration_supply_fleckenstein_longstaff_lustig_tips_puzzle_collin_dufresne_goldstein_yang_super_senior_cdo_todorov_option_spot_volatility_live_metric_from_market(
                    &market,
                    credit_bump,
                ),
            klingler_syrstad_sofr_repo_spike_longstaff_mithal_neis_cds_bond_basis_pan_singleton_sovereign_cds_medvedev_scaillet_short_maturity_smile_metric:
                Self::klingler_syrstad_sofr_repo_spike_longstaff_mithal_neis_cds_bond_basis_pan_singleton_sovereign_cds_medvedev_scaillet_short_maturity_smile_live_metric_from_market(
                    &market,
                    credit_bump,
                ),
            bauer_rudebusch_qe_signaling_boyarchenko_fuster_lucca_mbs_oas_azizpour_giesecke_schwenkler_default_clustering_bollerslev_todorov_jump_fear_metric:
                Self::bauer_rudebusch_qe_signaling_boyarchenko_fuster_lucca_mbs_oas_azizpour_giesecke_schwenkler_default_clustering_bollerslev_todorov_jump_fear_live_metric_from_market(
                    &market,
                    credit_bump,
                ),
            gurkaynak_sack_swanson_fomc_path_bao_pan_wang_bond_illiquidity_collin_dufresne_goldstein_martin_credit_determinants_andersen_fusari_todorov_left_tail_metric:
                Self::gurkaynak_sack_swanson_fomc_path_bao_pan_wang_bond_illiquidity_collin_dufresne_goldstein_martin_credit_determinants_andersen_fusari_todorov_left_tail_live_metric_from_market(
                    &market,
                    credit_bump,
                ),
            nakamura_steinsson_fomc_info_dick_nielsen_feldhutter_lando_illiquidity_berndt_duffie_credit_premia_christoffersen_heston_jacobs_variance_kernel_metric:
                Self::nakamura_steinsson_fomc_info_dick_nielsen_feldhutter_lando_illiquidity_berndt_duffie_credit_premia_christoffersen_heston_jacobs_variance_kernel_live_metric_from_market(
                    &market,
                    credit_bump,
                ),
            wright_inflation_uncertainty_damico_fan_kitsul_tips_liquidity_culp_nozawa_veronesi_pseudo_firm_bollerslev_todorov_xu_tail_predictability_metric:
                Self::wright_inflation_uncertainty_damico_fan_kitsul_tips_liquidity_culp_nozawa_veronesi_pseudo_firm_bollerslev_todorov_xu_tail_predictability_live_metric_from_market(
                    &market,
                    credit_bump,
                ),
            duffie_singleton_swap_spread_chen_lesmond_wei_lot_illiquidity_giesecke_longstaff_schaefer_strebulaev_default_regime_drechsler_yaron_uncertainty_jump_vrp_metric:
                Self::duffie_singleton_swap_spread_chen_lesmond_wei_lot_illiquidity_giesecke_longstaff_schaefer_strebulaev_default_regime_drechsler_yaron_uncertainty_jump_vrp_live_metric_from_market(
                    &market,
                    credit_bump,
                ),
            bikbov_chernov_macro_yield_krishnamurthy_vissing_jorgensen_treasury_convenience_bhamra_kuehn_strebulaev_credit_equity_pan_implicit_jump_fear_vrp_metric:
                Self::bikbov_chernov_macro_yield_krishnamurthy_vissing_jorgensen_treasury_convenience_bhamra_kuehn_strebulaev_credit_equity_pan_implicit_jump_fear_vrp_live_metric_from_market(
                    &market,
                    credit_bump,
                ),
            ang_piazzesi_macro_var_he_kelly_manela_intermediary_bond_hackbarth_miao_morellec_regime_credit_bates_two_factor_crash_skew_metric:
                Self::ang_piazzesi_macro_var_he_kelly_manela_intermediary_bond_hackbarth_miao_morellec_regime_credit_bates_two_factor_crash_skew_live_metric_from_market(
                    &market,
                    credit_bump,
                ),
            ludvigson_ng_macro_pca_bond_gurkaynak_sack_wright_tips_breakeven_eom_helwege_huang_structural_spread_bakshi_cao_chen_svj_rate_smile_metric:
                Self::ludvigson_ng_macro_pca_bond_gurkaynak_sack_wright_tips_breakeven_eom_helwege_huang_structural_spread_bakshi_cao_chen_svj_rate_smile_live_metric_from_market(
                    &market,
                    credit_bump,
                ),
            suite88_live_metric: Self::dai_singleton_yang_regime_term_structure_bongaerts_de_jong_driessen_bond_liquidity_chen_collin_dufresne_goldstein_habit_credit_neuberger_realized_skewness_swap_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite89_live_metric: Self::froot_survey_expectations_hypothesis_deng_quigley_van_order_mbs_hazard_ericsson_jacobs_oviedo_cds_determinants_bondarenko_price_weighted_variance_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite90_live_metric: Self::balduzzi_das_foresi_sundaram_central_tendency_campbell_cocco_mortgage_choice_cremers_driessen_maenhout_option_credit_ait_sahalia_karaman_mancini_varswap_term_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite91_live_metric: Self::bekaert_cho_moreno_new_keynesian_yield_stanton_heterogeneous_mbs_burnout_friewald_jankowitsch_subrahmanyam_bond_illiquidity_santa_clara_yan_jump_intensity_rp_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite92_live_metric: Self::duffee_hidden_factor_term_premium_longstaff_callable_treasury_puzzle_coval_jurek_stafford_catastrophe_tranche_dew_becker_giglio_forward_variance_claim_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite93_live_metric: Self::ahn_dittmar_gallant_quadratic_term_structure_dunn_mcconnell_gnma_mbs_prepayment_feldhutter_schaefer_credit_spread_myth_carr_wu_short_maturity_smile_tail_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite94_live_metric: Self::bauer_hamilton_robust_bond_premia_lou_yan_zhang_treasury_auction_concession_giesecke_incomplete_info_cdo_todorov_jump_variance_risk_premium_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite95_live_metric: Self::crump_eusepi_moench_survey_term_structure_chernov_dunn_longstaff_macro_prepayment_mbs_benzoni_collin_dufresne_goldstein_helwege_fragile_beliefs_buraschi_jackwerth_option_smile_spanning_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite96_live_metric: Self::abrahams_adrian_crump_moench_yu_real_nominal_yield_stein_backdoor_equity_convertible_mortensen_correlated_affine_cdo_feunou_jahan_parvar_okou_downside_vrp_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite97_live_metric: Self::bansal_shaliastovich_bond_uncertainty_kang_pflueger_corporate_inflation_oehmke_zawadowski_cds_anatomy_garleanu_pedersen_poteshman_demand_option_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite98_live_metric: Self::boenkost_schmidt_xccy_basis_ammann_kind_wilde_convertible_andersen_sidenius_basu_recursive_cdo_bekaert_hoerova_vix_variance_premium_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite99_live_metric: Self::fontaine_garcia_bond_liquidity_kitsul_wright_inflation_density_hull_predescu_white_cds_rating_basis_cont_da_fonseca_implied_surface_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite100_live_metric: Self::hu_pan_wang_treasury_noise_he_milbradt_endogenous_bond_liquidity_cousin_laurent_local_intensity_cdo_gatheral_jaisson_rosenbaum_rough_vol_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite101_live_metric: Self::hordahl_tristani_vestin_macro_yield_schwartz_torous_proportional_hazards_mbs_duffie_pedersen_singleton_sovereign_spread_dumas_fleming_whaley_implied_vol_function_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite102_live_metric: Self::filipovic_trolle_interbank_risk_korkeamaki_moore_convertible_call_kalemanova_schmid_werner_nig_cdo_egloff_leippold_wu_varswap_term_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite103_live_metric: Self::diebold_rudebusch_aruoba_macro_yield_kau_keenan_muller_epperson_mortgage_augustin_sovereign_cds_slope_foresi_wu_crashophobia_smirk_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite104_live_metric: Self::schrimpf_sushko_rfr_credit_spread_acharya_carpenter_hostile_call_bond_burtschell_gregory_laurent_random_recovery_cdo_filipovic_gourier_mancini_quadratic_varswap_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite105_live_metric: Self::joslin_le_singleton_macro_canonical_yield_downing_stanton_wallace_two_factor_mbs_junge_trolle_cds_liquidity_beta_carr_wu_near_term_implied_vol_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite106_live_metric: Self::corradin_maddaloni_special_repo_scarcity_brennan_kraus_volatility_signaling_convertible_cousin_jeanblanc_laurent_markovian_contagion_cdo_kallsen_muhle_karbe_voss_affine_variance_option_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite107_live_metric: Self::rudebusch_wu_macro_taylor_yield_curve_duarte_mortgage_convexity_hedging_vol_berndt_douglas_duffie_ferguson_cds_risk_premium_alos_leon_vives_short_time_mallavin_skew_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite108_live_metric: Self::eisenschmidt_tapking_interbank_liquidity_basis_king_mauer_callable_bond_refunding_efficiency_duffie_eckner_horel_saita_frailty_correlated_default_cont_kokholm_spot_variance_levy_varswap_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite109_live_metric: Self::chernov_mueller_hidden_survey_inflation_yield_boudoukh_whitelaw_richardson_stanton_mbs_pricing_blanco_brennan_marsh_cds_price_discovery_deuschel_friz_jacquier_violante_tail_smile_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite110_live_metric: Self::taylor_williams_black_swan_libor_ois_basis_constantinides_warrant_convertible_dilution_brigo_pallavicini_torresetti_gpl_cdo_javaheri_wilmott_haug_garch_volswap_convexity_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite111_live_metric: Self::mcandrews_sarkar_wang_taf_interbank_basis_dunn_spatt_due_on_sale_prepayment_penalty_ericsson_reneby_barrier_corporate_security_friz_gerhold_gulisashvili_sturm_refined_wing_smile_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite112_live_metric: Self::campbell_sunderam_viceira_nominal_bond_hedge_leland_agency_cost_risk_management_debt_buhler_trapp_bond_cds_liquidity_basis_sepp_svjj_realized_variance_option_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite113_live_metric: Self::gyntelberg_wooldridge_trimmed_interbank_fixing_lewis_convertible_forcing_call_dilution_okane_livesey_base_correlation_tranche_benaim_friz_regular_variation_smile_wing_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite114_live_metric: Self::kozicki_tinsley_shifting_endpoint_term_structure_badoer_james_long_term_corporate_gap_filling_packer_zhu_cds_restructuring_clause_premium_kaeck_alexander_non_affine_variance_swap_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite115_live_metric: Self::gefang_koop_potter_libor_ois_decomposition_fuster_lo_willen_intermediary_mortgage_spread_schonbucher_schubert_copula_intensity_jump_forde_jacquier_lee_small_time_heston_smile_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite116_live_metric: Self::orphanides_wei_evolving_macro_term_structure_mauer_lewellen_tax_timing_callable_bond_hilscher_pollet_wilson_equity_to_cds_lead_lag_kozhan_neuberger_schneider_skew_risk_premium_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite117_live_metric: Self::schwarz_mind_the_gap_liquidity_credit_spread_chakraborty_yilmaz_adverse_selection_convertible_frey_backhaus_interacting_intensity_cdo_de_marco_hillairet_jacquier_atom_zero_smile_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite118_live_metric: Self::chun_survey_monetary_policy_term_structure_sarkar_callable_bond_refunding_probability_siriwardane_dealer_capital_cds_spread_demeterfi_derman_kamal_zou_varswap_strike_grid_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite119_live_metric: Self::dubecq_monfort_renne_roussellet_quadratic_interbank_basis_mcconnell_schwartz_lyon_convertible_note_graziano_rogers_markov_cdo_tranche_figueroa_lopez_olafsson_short_time_levy_smile_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite120_live_metric: Self::smith_taylor_policy_rule_term_structure_narayanan_lim_zero_coupon_call_provision_cao_yu_zhong_option_implied_cds_spread_little_pant_discrete_dividend_varswap_pde_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite121_live_metric: Self::jarrow_protter_liquidity_supply_term_structure_boudoukh_richardson_smith_whitelaw_mbs_convexity_density_glasserman_suchintabandid_correlation_copula_cdo_tranche_gobet_miri_asymptotic_time_dependent_heston_smile_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite122_live_metric: Self::gallmeyer_hollifield_zin_taylor_rule_term_structure_ho_singer_sinking_fund_delivery_option_tang_yan_liquidity_characteristics_cds_spread_neuberger_log_contract_realized_variance_aggregation_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite123_live_metric: Self::kijima_tanaka_linear_basis_multi_curve_swap_lau_kwok_credit_spread_reset_convertible_schloegl_okane_distributional_tranche_loss_lorig_pagliarani_pascucci_explicit_implied_vols_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite124_live_metric: Self::ireland_macro_no_arbitrage_term_structure_dunn_spatt_callable_refinancing_cost_cap_subrahmanyam_tang_wang_cds_inception_credit_risk_zhu_lian_heston_discrete_variance_swap_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite125_live_metric: Self::filipovic_trolle_interbank_risk_term_structure_stanton_rational_prepayment_heterogeneous_mbs_shelton_semi_analytic_cdo_saddlepoint_gulisashvili_asymptotic_wing_tail_smile_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite126_live_metric: Self::bekaert_engstrom_grenadier_moody_investor_term_structure_jordan_jorgensen_kuipers_callable_puttable_bond_zhang_zhou_zhu_equity_volatility_jump_cds_spread_zheng_kwok_generalized_corridor_variance_swap_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite127_live_metric: Self::angelini_nobili_picillo_interbank_borrower_lender_spread_mayers_sequential_financing_convertible_call_hull_predescu_white_structural_passage_cdo_tranche_fukasawa_normalizing_transformation_smile_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite128_live_metric: Self::jardet_monfort_pegoraro_near_cointegrated_term_structure_king_callable_coupon_bond_agency_tax_value_acharya_johnson_informed_bank_cds_lead_lag_broadie_kaya_exact_affine_integrated_variance_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite129_live_metric: Self::bech_klee_fed_funds_bargaining_basis_archer_ling_mcgill_collateral_income_constrained_mbs_herbertsson_matrix_analytic_contagion_cdo_tranche_tehranchi_long_maturity_asymptotic_smile_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite130_live_metric: Self::bansal_zhou_regime_switching_term_structure_asquith_mullins_convertible_call_cash_flow_advantage_carr_wu_joint_stock_option_cds_valuation_crosby_davis_ratio_generalized_variance_swap_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite131_live_metric: Self::hamilton_daily_reserve_maintenance_fed_funds_mattey_wallace_housing_price_dispersion_mbs_burnout_longstaff_rajan_three_factor_portfolio_credit_cdo_backus_foresi_wu_gram_charlier_yield_option_smile_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite132_live_metric: Self::buraschi_jiltsov_monetary_habit_inflation_risk_premium_kish_livingston_callable_debt_determinants_value_forte_pena_stock_implied_cds_price_discovery_carr_pelts_convexity_free_implied_volatility_surface_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite133_live_metric: Self::afonso_lagos_otc_fed_funds_search_bargaining_ambrose_buttimer_embedded_mortgage_default_prepayment_krekel_distressed_stochastic_recovery_cdo_tranche_romano_touzi_correlated_stochastic_vol_smile_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite134_live_metric: Self::monfort_pegoraro_switching_varma_term_structure_loncarski_ter_horst_veld_convertible_arbitrage_delta_norden_weber_stock_cds_bond_co_movement_lead_keller_ressel_muhle_karbe_variance_option_asymptotics_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite135_live_metric: Self::furfine_interbank_overnight_credit_tiering_lacour_little_borrower_credit_migration_prepayment_tarashev_zhu_correlation_misspecification_cdo_tranche_durrleman_spot_dynamics_local_implied_vol_surface_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite136_live_metric: Self::ang_piazzesi_wei_yield_curve_gdp_growth_forecast_sarkar_hong_callable_corporate_bond_effective_duration_jorion_zhang_intra_industry_cds_credit_contagion_jacquier_roome_forward_start_implied_vol_asymptotics_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite137_live_metric: Self::poole_whitesell_corridor_reserve_demand_green_shoven_interest_rate_lock_in_mortgage_duration_chapovsky_rennie_tavares_stochastic_intensity_cdo_ren_madan_qian_calibrated_local_stochastic_vol_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite138_live_metric: Self::bernanke_reinhart_sack_monetary_policy_alternatives_yield_choi_getmansky_tookes_convertible_arbitrage_liquidity_das_hanouna_sarin_accounting_transparency_cds_spread_howison_rafailidis_rasmussen_volatility_derivatives_pde_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite139_live_metric: Self::carpenter_demiralp_liquidity_effect_reserve_balances_titman_torous_commercial_mortgage_contingent_claims_finger_one_factor_creditmetrics_cdo_granularity_antonov_konikov_spector_free_boundary_sabr_smile_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite140_live_metric: Self::kuttner_monetary_policy_surprises_bill_bond_yield_bliss_ronn_callable_treasury_implied_volatility_spread_nashikkar_subrahmanyam_mahanti_latent_liquidity_cds_basis_swishchuk_markov_modulated_stochastic_vol_variance_swap_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite141_live_metric: Self::bartolini_bertola_prati_day_to_day_monetary_policy_fed_funds_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing_mortensen_intensity_gamma_structural_cdo_tranche_castagna_mercurio_consistent_vanna_volga_fx_smile_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite142_live_metric: Self::fleming_remolona_macro_announcement_yield_curve_response_green_risk_shifting_convertible_warrant_debt_bai_wu_firm_fundamentals_anchored_cds_spread_elliott_siu_chan_regime_switching_heston_volatility_swap_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite143_live_metric: Self::ashcraft_mcandrews_skeie_precautionary_reserves_interbank_hendershott_van_order_contingent_claims_mortgage_refinancing_pykhtin_multi_factor_gaussian_copula_granularity_cdo_fouque_lorig_sircar_second_order_multiscale_vol_smile_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite144_live_metric: Self::balduzzi_bertola_foresi_target_change_term_structure_vu_nonconvertible_bond_call_delay_wealth_transfer_qiu_yu_endogenous_dealer_depth_cds_liquidity_bernard_cui_discrete_sampling_variance_swap_asymptotics_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite145_live_metric: Self::demiralp_preslopsky_whitesell_fed_funds_intraday_regime_constantinides_competitive_block_warrant_conversion_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo_derman_kani_stochastic_implied_tree_surface_drift_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite146_live_metric: Self::poole_rasche_thornton_market_anticipation_monetary_policy_ederington_stock_refunding_call_optimal_delay_yield_campbell_taksler_idiosyncratic_equity_volatility_credit_spread_itkin_carr_generalized_power_levy_variance_swap_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite147_live_metric: Self::clouse_dow_discount_window_stigma_fixed_cost_fed_funds_mcconnell_singh_rational_prepayment_cmo_tranche_valuation_gibson_synthetic_cdo_tranche_correlation_leverage_britten_jones_neuberger_option_implied_stochastic_vol_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite148_live_metric: Self::backus_zin_reverse_engineering_arma_yield_curve_crabbe_callable_corporate_bond_interest_rate_uncertainty_rutkowski_armstrong_credit_default_swaption_fep_cui_kirkby_nguyen_general_stochastic_vol_discrete_varswap_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite149_live_metric: Self::ho_saunders_dealer_interest_rate_margin_interbank_spread_mikkelson_convertible_debt_forced_conversion_signaling_frey_mcneil_dependent_defaults_latent_variable_cdo_rubinstein_implied_binomial_tree_edgeworth_smile_live_metric_from_market(
                &market,
                credit_bump,
            ),
            suite150_live_metric: suite150_live_metric(&market, credit_bump),
            bcbs_irrbb_turfus_rfr_baran_mtm_bourgey_bg_metric: Self::bcbs_irrbb_turfus_rfr_baran_mtm_bourgey_bg_live_metric_from_market_with_bump(
                &market,
                if self.scenario == ScenarioKind::CreditWideningPlus100Bp {
                    0.01
                } else {
                    0.0
                },
            ),
            blotter_rows,
        }
    }
    fn chart(&self, frame: &WorkstationFrameData) -> BrailleCanvas {
        let mut canvas = BrailleCanvas::new(58, 10);
        let market = self.scenario_market();
        let curves = self.active_curve_system(&market);
        let x32: Vec<f64> = (0..32).map(|i| 0.25 + i as f64 * 9.75 / 31.0).collect();
        match self.chart_mode {
            ChartMode::YieldAndInflationCurves => {
                let (_, inflation) = self.inflation_calibration(self.scenario);
                let ois: Vec<f64> = x32
                    .iter()
                    .map(|&t| curves.curves[0].zero_rate(t).val())
                    .collect();
                let fwd: Vec<f64> = x32
                    .iter()
                    .map(|&t| curves.curves[1].zero_rate(t).val())
                    .collect();
                let cpi: Vec<f64> = x32
                    .iter()
                    .map(|&t| {
                        let month = (((t * 12.0).round() as i32 - 1).rem_euclid(12) + 1) as u8;
                        ZeroCouponInflationSwap {
                            notional: 1.0,
                            fixed_rate: 0.0,
                            maturity_years: t,
                            target_month: Some(month),
                            pay_fixed: true,
                        }
                        .fair_rate(&inflation.curve)
                        .val()
                    })
                    .collect();
                let (lo, hi) = range3(&ois, &fwd, &cpi);
                canvas.plot_series(&x32, &ois, lo, hi, [0, 220, 255]);
                canvas.plot_series(&x32, &fwd, lo, hi, [0, 255, 140]);
                canvas.plot_series(&x32, &cpi, lo, hi, [255, 200, 60]);
            }
            ChartMode::RoughHestonAndFxSmiles => {
                let strikes: Vec<f64> = (0..25).map(|i| 85.0 + i as f64 * 30.0 / 24.0).collect();
                let expiry = 1.0;
                let rate = curves.curves[0].zero_rate(expiry).val();
                let discount = (-rate * expiry).exp();
                let forward = market.eq_spot * (rate * expiry).exp();
                let rough = LiftedHestonParams {
                    v0: market.heston_params.v0,
                    lambda: market.heston_params.kappa,
                    theta: market.heston_params.theta,
                    nu: market.heston_params.sigma_v,
                    rho: market.heston_params.rho,
                    hurst: 0.1,
                    n_factors: 8,
                    r_n: 2.5,
                };
                let heston: Vec<f64> = strikes
                    .iter()
                    .map(|&k| {
                        let price = lifted_heston_cos_price(
                            market.eq_spot,
                            k,
                            expiry,
                            rate,
                            0.0,
                            &rough,
                            64,
                            8.0,
                            16,
                            true,
                        )
                        .val();
                        implied_black_vol(forward, k, expiry, price / discount, true)
                            .map(|v| v.val())
                            .unwrap_or(0.0)
                    })
                    .collect();
                let fx = FxVannaVolgaSmile::new(
                    100.0,
                    0.03,
                    0.01,
                    expiry,
                    FxSmileQuote {
                        atm_vol: 0.1 + 0.1 * market.eq_vol,
                        rr_25d: 0.01,
                        bf_25d: 0.005,
                    },
                );
                let fx_vol: Vec<f64> = strikes.iter().map(|&k| fx.implied_vol(k).val()).collect();
                let (lo, hi) = range2(&heston, &fx_vol);
                canvas.plot_series(&strikes, &heston, lo, hi, [0, 220, 255]);
                canvas.plot_series(&strikes, &fx_vol, lo, hi, [255, 200, 60]);
            }
            ChartMode::XvaExposureProfile => {
                let cube = self.exposure_cube();
                let epe = expected_positive_exposure(&cube);
                let pfe = potential_future_exposure(&cube, 0.975);
                let dim = {
                    let d = self.base_market.ref_date;
                    let active = self.scenario_market();
                    let curve = FlatForwardCurve::new(d, active.ois_quotes[0]);
                    let model = HullWhite1F {
                        a: 0.05,
                        sigma: 0.01 + 0.25 * active.eq_vol,
                    };
                    let swap = NettingSetSwap {
                        notional: 1_000_000.0,
                        fixed_rate: active.ois_quotes[1],
                        payment_times: (1..=5).map(|x| x as f64).collect(),
                        accruals: vec![1.0; 5],
                        is_payer: true,
                    };
                    let times = (1..=16).map(|k| k as f64 * 5.0 / 16.0).collect::<Vec<_>>();
                    ql_xva::compute_chebyshev_dim_and_mva(
                        &model,
                        &curve,
                        &[swap],
                        &times,
                        64,
                        6,
                        0.01,
                        29,
                    )
                    .eim_profile
                };
                let xs: Vec<f64> = cube.times.clone();
                let (lo, hi) = range3(&epe, &pfe, &dim);
                canvas.plot_series(&xs, &epe, lo, hi, [0, 255, 140]);
                canvas.plot_series(&xs, &pfe, lo, hi, [255, 90, 90]);
                canvas.plot_series(&xs, &dim, lo, hi, [180, 130, 255]);
            }
        }
        let _ = frame;
        canvas
    }
    pub fn render_dashboard(&self, frame: &WorkstationFrameData, ansi_color: bool) -> String {
        const LEFT: usize = 57;
        const RIGHT: usize = 58;
        let chart_lines = self.chart(frame).render_lines(ansi_color);
        let mut left_top = Vec::with_capacity(10);
        left_top.push("1. BOOK SUMMARY, XVA & ISDA SIMM".to_string());
        left_top.push(format!(
            "Total NPV: {:>14.2} {}",
            frame.total_npv,
            render_sparkline(&self.npv_history, 16)
        ));
        left_top.push(format!("Intraday PnL: {:>11.2}", frame.intraday_pnl));
        left_top.push(format!(
            "Eq Delta: {:>12.2}  Eq Vega: {:>10.2}",
            frame.eq_delta, frame.eq_vega
        ));
        left_top.push(format!(
            "FX Delta: {:>12.5}  CPI Δ01: {:>10.2}",
            frame.fx_spot_delta, frame.inflation_par_delta_sum
        ));
        left_top.push(format!(
            "XVA CVA/DVA/FVA: {:>7.2}/{:>7.2}/{:>7.2}  MVA:{:>7.2}",
            frame.cva, frame.dva, frame.fva, frame.mva
        ));
        left_top.push(format!("ISDA SIMM IM: {:>14.2}", frame.simm_initial_margin));
        left_top.push(format!("Jump-to-default: {:>12.2}", frame.jump_to_default));
        let cached = frame
            .dag_total_trades
            .saturating_sub(frame.dag_recomputed_trades);
        left_top.push(format!(
            "DAG cache hit: {cached}/{}",
            frame.dag_total_trades
        ));
        left_top.push(format!(
            "Eval: {:>8.0} µs  Mode: {}",
            frame.eval_micros,
            frame.scenario.label()
        ));
        let right_top = chart_lines;

        let max_ir = frame
            .ir_dv01_buckets
            .iter()
            .map(|x| x.1.abs())
            .fold(0.0, f64::max)
            .max(1.0);
        let max_cs = frame
            .credit_cs01_buckets
            .iter()
            .map(|x| x.1.abs())
            .fold(0.0, f64::max)
            .max(1.0);
        let mut left_bottom = Vec::with_capacity(11);
        for (label, value) in &frame.ir_dv01_buckets {
            left_bottom.push(format!(
                "IRS DV01 {label:>3}: {:>9.2} {}",
                value,
                render_diverging_bar(*value, max_ir, 10, ansi_color)
            ));
        }
        for (label, value) in &frame.credit_cs01_buckets {
            left_bottom.push(format!(
                "CDS CS01 {label:>3}: {:>9.2} {}",
                value,
                render_diverging_bar(*value, max_cs, 10, ansi_color)
            ));
        }
        let american = BaroneAdesiWhaleyEngine::price(100.0, 100.0, 0.03, 0.01, 0.2, 1.0, true);
        let erc = equal_risk_contribution_weights(&[vec![0.04, 0.01], vec![0.01, 0.09]]);
        left_bottom.extend([
            format!("19 Bermudan/SABR IFT: {:.2}", frame.bermudan_sabr_metric),
            format!("20 SA-CCR/Swing/QP: {:.2}", frame.sacc_swing_qp_metric),
            format!(
                "21 SLV/rBergomi/WoF: {:.2}",
                frame.slv_rough_worst_of_metric
            ),
            format!("22 FRTB/CVaR/Exec: {:.2}", frame.frtb_cvar_execution_metric),
            format!(
                "23 Monotone/VIX/Parisian/Robust: {:.2}",
                frame.vix_parisian_robust_metric
            ),
            format!(
                "24 Double Heston/TARF/CoCo/HRP: {:.2}",
                frame.double_heston_tarf_coco_hrp_metric
            ),
            format!(
                "25 JY-Inflation/TBA/Bergomi2F/NCO: {:.2}",
                frame.jy_tba_bergomi_nco_metric
            ),
            format!(
                "26 Cheyette/CMO/QRH/BaseCorr/EVaR: {:.2}",
                frame.cheyette_cmo_qrh_evar_metric
            ),
            format!(
                "27 ASW/MF1F/AH-LV/BESS/Idzorek-DP: {:.2}",
                frame.asw_mf1f_ah_bess_ep_metric
            ),
            format!(
                "28 MtM-XCCS/COLVA/ZABR/Weather/ENB: {:.2}",
                frame.mtmxccs_colva_zabr_weather_enb_metric
            ),
            format!(
                "29 Burnout/CMCDS/Quintic/AFV/Schur: {:.2}",
                frame.burnout_cmcds_quintic_afv_cs_schur_metric
            ),
            format!(
                "30 SinhOU/MB/mrBergomi/Choi/EXVaR: {:.2}",
                frame.sinhou_mb_rbergomi_choi_afs_expectile_metric
            ),
            format!(
                "31 HW-MC/Clark/SACCR/rVol/Cartea/Paleo: {:.2}",
                frame.monotone_convex_clark_saccr_rvol_cartea_paleologo_metric
            ),
            format!(
                "32 KRD/LPI/CoCo/Bergomi2F/CGMY/Guéant/Meucci: {:.2}",
                frame.krd_lpi_coco_bergomi2f_cgmy_gueant_meucci_metric
            ),
            format!(
                "33 RKHS/FMM/VV/LSV/JLT/CTD/QRH/NCO/DML: {:.2}",
                frame.rkhs_fmm_vv_lsv_jlt_ctd_qrh_parisian_aid_propagator_nco_dml_metric
            ),
            format!(
                "34 MBS/RMV/MO/CB/Sig/HN/POT/RIE/PIN/GP/BC/IERP: {:.2}",
                frame.mbs_rmv_mo_sig_garch_rie_gp_ierp_metric
            ),
            format!(
                "35 Kalman/VECM/HJ/IFRS9/CPT/Hasbrouck/FV/Lando/LPPL/CB-Arb/Causal/Malliavin: {:.2}",
                frame
                    .kalman_vecm_hj_ifrs9_cpt_hasbrouck_fv_lando_lppl_cbarb_causal_malliavin_metric
            ),
            format!("36 MF-Rates/Wildcard/TARF/Bergomi/Schönbucher/FRTB-CVA/Lookback/VTA/FLAM/ACD/HLZ/MLMC: {:.2}", frame.mf_rates_wildcard_ctd_pivot_tarf_bergomi_metric),
            format!("37 FTPL/G2/eSSVI/CB/CoCo/MPOR/Double-Heston/Curran/Warin/Roll/Busseti/KKT: {:.2}", frame.cochrane_ftpl_g2_twist_essvi_offshore_cb_metric),
            format!("38 IRRBB/RFR/XCCY/BG/CoCo/SIMM/rBergomi/Spread/BESS/Dark/Risk/Diff-PCA: {:.2}", frame.bcbs_irrbb_turfus_rfr_baran_mtm_bourgey_bg_metric),
            format!("39 Veronesi/Lando/Corridor/Russian/Bates/Koziol/MFG/BCBS/CJP/ETF/IC/IS: {:.2}", frame.veronesi_conv_lando_gen_gatheral_corridor_metric),
            format!("40 Taylor/Damodaran/VaR/LVaR/CGO/Regret/Beneish/Campisi/Heckman/Elastic/ResetCB/FSB: {:.2}", frame.romer_taylor_damodaran_crp_christoffersen_var_metric),
            format!("41 KRD-LSC/CMO-PAC/Asquith-CB/ASU2024/ASC470/ColVA/Hill/Bouchaud/Karnosky/DGTW/Brock/Penman: {:.2}", frame.fabozzi_krd_cmo_pac_asquith_cb_asc470_colva_metric),
            format!("42 Cheyette/NDIRS/ZABR/QRH/CMCDS/WWR/HHW/CB/EVaR/Schur/BEKK/Quality: {:.2}", frame.cheyette_caplet_adb_ndirs_zabr_qrh_cmcds_adi_metric),
            format!("43 Rebonato-CMS/Leland-Toft/Calamos/RIE/Arrow-Debreu: {:.2}", frame.rebonato_cms_leland_toft_ascot_pool_roll_rie_metric),
            format!("44 Tuckman-Repo/BK-FVA/DECS/MBS-IO-PO/Kyle-PIN/GP-Aim/GJR-DCC/LPPL/Spectral-Risk/Brinson-Carino/Prelec-CPT/Path-Sig: {:.2}", frame.tuckman_repo_bk_fva_decs_io_po_kyle_pin_gjr_lppl_metric),
            format!("45 Hagan-West-MC/CTD-Switch/AFV-CB/Kth-Default/SA-CVA/GS-Kirk/FX-VV/Napoleon/TC-FLAM/Meucci/KRR/EVA: {:.2}", frame.hagan_west_ctd_switch_afv_cb_kth_default_sa_cva_metric),
            format!("46 Multi-CSA-CTD/Callable-OAS/JLT-Migration/Corridor-VarSwap/LSM-Dual/Cartea-LOB-MM/Lo-MacKinlay-VR/Lopez-DSR/Roncalli-ERC/Ilmanen-VMC/Penman-ReOI/McCall: {:.2}", frame.brigo_csa_ctd_callable_oas_jlt_corridor_lsm_metric),
            format!("47 NSS-KRD/TIPS-Floor/RMV-RT-RFV/Sticky-LV/SIMM-CCP/Schwartz-Smith/FX-DNT/Timer/BL-Woodbury/AC-Sinh/ENet/NK: {:.2}", frame.brigo_nss_krd_tips_floor_rmv_triangle_sticky_lv_metric),
            format!("48 Tension-Curve/Duffie-Lando/PAC-CMO/FM-Shanken/aSVI/BGK-Barrier/Cross-Impact/Karnosky/Merton/CV/Ohlson/Revolve: {:.2}", frame.hagan_west_tension_pac_cmo_fama_mac_beth_asvi_bgk_metric),
            format!("49 XCCY-MtM/Spec-Pool/Marshall-Olkin/VIX-VVIX/WWR-CVA/Gibson-Schwartz/FX-FVA/Chooser/FLAM/ES-Euler/SURE/Habit: {:.2}", frame.brigo_xccy_mtm_spec_pool_marshall_olkin_vix_vvix_metric),
            format!("50 OIS-Fallback/FRN/CDS-Swaption/Bergomi-2F/SA-CCR/Spark-Spread/PRDC/Geske/Alpha-Decay/ENB/VECM/Bansal-Yaron: {:.2}", frame.brigo_ois_fallback_collared_frn_cds_fep_spark_prdc_metric),
            format!("51 CMS-Rep/Spec-Repo/CDS-Upfront/SSR-Tanaka/SA-CCR-KVA/Crack/PRDC-Cap/ESO/Spinu-ERC/CVaR/PLS-Krylov/FOMC: {:.2}", frame.andersen_cms_special_repo_cds_upfront_ssr_kva_crack_metric),
            format!("52 Step-OIS-Turn/CB-SoftCall/CDX-Skew/VarSwap-Trunc/FVA-Overlap/Working-Storage/FX-Fly/Lookback/Ledoit-Wolf/Almgren-CARA/ESTAR/ACM-CP: {:.2}", frame.darbyshire_step_ois_cb_soft_call_cdx_skew_malz_fly_metric),
            format!("53 Tenor-Basis/MSR-Recap/CDO-BaseCorr/Fwd-Smile/CSA-MTA/Gas-Swing/FX-KIKO/Stulz-Rainbow/Jagannathan-Ma/Obizhaeva-Wang/Newey-West/Gabaix-Disaster: {:.2}", frame.henrard_tenor_basis_msr_recapture_cdo_base_corr_kiko_metric),
            format!("54 Diff-Swap/Muni-YTW/Step-Up-Bond/BKM-SKEW/Break-CVA/Power-Skew/FX-Fader/Extendible/Kan-Zhou/Sharpe-RBSA/DM-HLN/Laubach-r*: {:.2}", frame.brigo_diff_swap_callable_muni_bkm_skew_break_cva_metric),
            format!("55 SOFR-Fut/Hayre-MBS/CDX-Opt/Dupire-LV/SIMM-MVA/RSS-Stockout/CIP-Basis/Carr-Chou/Pastor-Stambaugh/Treynor-Black/Engle-Granger/Epstein-Zin: {:.2}", frame.andersen_sofr_fut_hayre_mbs_pedersen_cdx_dupire_lv_metric),
            format!("56 PCA-Fly/TF-CB/Double-t-CDO/Lee-Wings/CDS-Contagion/Schwartz-OU/FX-DCD/Passport/GRS-FTest/Sqrt-Impact/BNS-HAR-CJ/LL-cay: {:.2}", frame.litterman_scheinkman_pca_fly_tf_split_cb_double_t_cdo_lee_wings_metric),
            format!("57 Piterbarg-Opt/Tuckman-Roll/Merton-KMV/Bartlett-SABR/Pykhtin-MPoR/Deng-FTR/FX-Digital/Conze-LB/Hot-Spots-ES/Frazzini-BAB/PT-Test/Lucas-MP: {:.2}", frame.piterbarg_collateral_opt_tuckman_rolldown_merton_kmv_bartlett_sabr_metric),
            format!("58 GSW-Svensson/MBS-ESF/Vasicek-IRB-GA/Carr-Wu-Vol/Marginal-CVA/Working-Storage/FX-Fwd-Extra/Exch-on-Exch/HLZ-FDR/HS-Kyle/GARCH-Kurt/CS-CAPE: {:.2}", frame.gsw_svensson_curve_fabozzi_mbs_esf_vasicek_gordy_irb_carr_wu_vol_metric),
            format!("59 Kim-Wright-Shadow/Brennan-Schwartz-CB/Duffie-RMV/Fukasawa-Gamma/Burgard-Kjaer-FVA/CD-Spark/FX-TARF/BGK-Lookback/Novy-Marx-FF5/Acerbi-SRM/Corsi-HAR-RV/BLL-News-Noise: {:.2}", frame.kim_wright_shadow_brennan_schwartz_cb_duffie_singleton_rmv_fukasawa_gamma_metric),
            format!("60 JPS-Unspanned-Macro/Kalotay-Refunding/Hull-White-NtD/Derman-Sticky/HW-WWR-CVA/GS-Samuelson/Reiner-Quanto-FX/TW-Asian/AMP-VME/GP-Aim/Bai-Ng-ICp2/BGG-Accelerator: {:.2}", frame.jps_unspanned_macro_kalotay_refunding_hull_white_ntd_derman_sticky_metric),
            format!("61 Lyashenko-FMM-Caplet/Tuckman-CPI-Seasonality/Brigo-Alfonsi-CIR/Fouque-SV/Gregory-FtD/Eydeland-VPP/Wystup-Corridor/RR-Barrier/LNS-GLS-R2/Bellini-Expectile/BNS-Quarticity/Kiyotaki-Moore: {:.2}", frame.lyashenko_fmm_caplet_tuckman_cpi_seasonality_brigo_alfonsi_cir_fouque_sv_metric),
            format!("62 JSZ-Canonical-GDTSM/Tsiveriotis-Fernandes-CB/Laurent-Gregory-CDO/Broadie-Jain-VarSwap/Albanese-SA-CCR-KVA/RSS-Storage/DTV-CIP/Wilmott-Cliquet/BSV-PPP/Ahmadi-Javid-EVaR/Engle-Kroner-BEKK/Gabaix-Disaster: {:.2}", frame.jsz_canonical_gdtsm_tsiveriotis_fernandes_cb_laurent_gregory_cdo_broadie_jain_varswap_metric),
            format!("63 Bianchetti-Two-Curve-Quanto/BDT-Callable/Schonbucher-Swaption/Bates-SVJ/Brigo-Pallavicini-CCP/DMT-Crack/Piterbarg-PRDC/BGK-Barrier/Connor-Korajczyk-APT/AFS-Impact/Hamilton-MS/Bansal-Yaron: {:.2}", frame.bianchetti_two_curve_quanto_bdt_callable_bond_schonbucher_cds_swaption_bates_svj_metric),
            format!("64 Andersen-Piterbarg-CMS-Spread/Fabozzi-Z-Bond/Duffie-Garleanu-CDO/Carr-Lee-VolSwap/Green-LR-KVA/Cortazar-Schwartz-3F/Fujii-XCCS/Pechtl-Haug-TimeSwitch/Boudt-CF-MVaR/Rockafellar-Quadrangle/Hasbrouck-IS/He-Krishnamurthy: {:.2}", frame.andersen_piterbarg_cms_spread_fabozzi_z_bond_cmo_duffie_garleanu_affine_cdo_carr_lee_metric),
            format!("65 Piterbarg-CTD-Collateral/Tuckman-Make-Whole/Brigo-Morini-CMCDS/Hagan-Shifted-SABR/Green-Kenyon-TVA/Eydeland-Interconnector/Wystup-Clark-Strangle/Kunitomo-Ikeda-Barrier/CLMX-Var/Kyle-Lambda/Hansen-Lunde-RV/Goldstein-Pauzner: {:.2}", frame.piterbarg_ctd_collateral_tuckman_make_whole_bond_brigo_morini_cmcds_hagan_shifted_sabr_metric),
            format!("66 Mercurio-FVA-Swap/Ingersoll-CB/Hull-White-Implied-Copula/Gatheral-Jacquier-SVI-JW/Burgard-Kjaer-XVA/Benth-HDD-CDD/Baba-Packer-FX-Basis/Conze-Viswanathan-Lookback/He-Litterman-BL/GHS-IS-CVaR/Engle-Granger-Johansen/Gabaix-Disasters: {:.2}", frame.mercurio_fva_multi_curve_swap_ingersoll_contingent_call_cb_hull_white_implied_copula_cdo_gatheral_jacquier_svi_jw_metric),
            format!("67 Ametrano-Bianchetti-Tenor-Basis/Fabozzi-Hayre-IO-PO/Hull-Brigo-WWR-CDS/Bossens-Vanna-Volga-Barrier/Gregory-SIMM-MVA/Carmona-Clean-Dark-Spread/Reiner-Haug-Quanto/Hart-Ross-Soft-Barrier/Pastor-Stambaugh-Alpha/Obizhaeva-Wang-LOB/DMW-HLN/Piazzesi-Schneider: {:.2}", frame.ametrano_bianchetti_tenor_basis_fabozzi_hayre_io_po_strip_hull_brigo_wwr_cds_bossens_vanna_volga_barrier_metric),
            format!("68 Smith-Wilson-UFR/Kalotay-Williams-Fabozzi/Schonbucher-Clayton-CDO/Buehler-Variance-Curve/Pykhtin-Rosen-Marginal-CVA/Hilliard-Reis-Futures/Gabaix-Maggiori-FX/Cheuk-Vorst-Shout/Grossman-Zhou-Kelly/GLS-Tasche-RAROC/Andrews-Ploberger/Jermann-Quadrini: {:.2}", frame.smith_wilson_ufr_kalotay_williams_fabozzi_callable_schonbucher_clayton_cdo_buehler_variance_curve_metric),
            format!("69 McCulloch-Tax-Curve/Andersen-Buffum-CB/OKane-Recovery-Lock/Derman-Kani-Tree/Kenyon-Green-LVA/Boogert-de-Jong-Gas/Garman-Kohlhagen-BAW/Hui-Haug-Binary/Kan-Robotti-HJ/Cartea-Jaimungal-OF/Ait-Sahalia-Jacod/Wachter-Disaster: {:.2}", frame.mcculloch_tax_curve_andersen_buffum_cb_okane_recovery_lock_cds_derman_kani_implied_tree_metric),
            format!("70 Hagan-West-Monotone-Convex/Fabozzi-Effective-Duration-OAS/Frye-Altman-LGD/Gatheral-Jacquier-SVI/Gregory-Brigo-BCVA/Brennan-Schwartz-Mine/Wystup-FX-Fader/Broadie-Detemple-Cap/Meucci-Entropy/Cont-Deguest-Scandolo/Pesaran-Shin-Smith/CEE-NK: {:.2}", frame.hagan_west_monotone_convex_fabozzi_effective_duration_oas_frye_altman_downturn_lgd_gatheral_jacquier_svi_arbitrage_metric),
            format!("71 Mercurio-Russo-IBOR-OIS-Basis/Jarrow-Yildirim-YoY-Inflation/Duffie-Lando-CDS/Bayer-Friz-Gatheral-Skew/Andersen-Pykhtin-Sokol-MPoR/Bjerksund-Stensland-Crack/Carr-Chou-PCS/Chesney-Jeanblanc-Yor-Parisian/DeMiguel-Brodie-Norm/Gueant-Lehalle-Tapia-MM/Hansen-White-SPA/Brunnermeier-Sannikov-Paradox: {:.2}", frame.mercurio_russo_ibor_ois_basis_jarrow_yildirim_yoy_inflation_duffie_lando_hybrid_cds_bayer_friz_gatheral_rough_skew_metric),
            format!("72 Filipovic-Larsson-Trolle-LRTSM/Duffie-Krishnamurthy-Repo/Duffie-Saita-Wang-Default/Carr-Madan-Neuberger-LogContract/Hull-White-Burgard-Kjaer-FVA/Casassus-Collin-Dufresne-CY/Lustig-Roussanov-Verdelhan-FX/Carr-Lee-Corridor-VarSwap/Garlappi-Uppal-Wang-MultiPrior/McNeil-Frey-EVT-GARCH/Patton-SJC-Copula/Pastor-Veronesi-Political: {:.2}", frame.filipovic_larsson_trolle_linear_rational_duffie_krishnamurthy_special_repo_duffie_saita_wang_stochastic_default_carr_madan_neuberger_log_contract_metric),
            format!("73 Lyashenko-Mercurio-RFR/Pennacchi-Sundaresan-CoCo/Pedersen-Brigo-CDX-FEP/Broadie-Jain-Sepp-SVJ-VolSwap/Brigo-Capponi-Pallavicini-WWR/Routledge-Seppi-Spatt-Storage/Piterbarg-PRDC-Hybrid/Broadie-Glasserman-Kou-Barrier/Brandt-Santa-Clara-Valkanov-PPP/Gatheral-Schied-Slynko-Impact/Corsi-BPQ-HARQ/Lettau-Ludvigson-CAY: {:.2}", frame.lyashenko_mercurio_rfr_in_arrears_pennacchi_sundaresan_coco_at1_pedersen_brigo_cds_index_fep_broadie_jain_sepp_svj_volswap_metric),
            format!("74 Cieslak-Povala-Cycle/Gabaix-Krishnamurthy-Vigneron-MBS/Errais-Giesecke-Goldberg-Hawkes/Martin-Bondarenko-SVIX/Crepey-Bichuch-Capponi-BSDE/Trolle-Schwartz-USV/Ivashina-Scharfstein-Stein-CIP/Wilmott-Windcliff-Cliquet/Ledoit-Wolf-Nonlinear-Shrinkage/Adrian-Brunnermeier-CoVaR/Bollerslev-Tauchen-Zhou-VRP/Campbell-Vuolteenaho-Beta: {:.2}", frame.cieslak_povala_trend_inflation_cycle_gabaix_krishnamurthy_vigneron_mbs_oas_errais_giesecke_goldberg_hawkes_credit_martin_bondarenko_svix_lower_bound_metric),
            format!("75 Bianchetti-Mercurio-FRA-Quanto/Acharya-Amihud-Bharath-Liq/Brigo-Alfonsi-SSRD-CDS/Fukasawa-Skew-VarSwap/Andersen-Duffie-Song-FVA/Pirrong-Inventory-Spread/Lipton-Castagna-FX-DNT/Linetsky-Step-Barrier/Koijen-Yogo-Demand-System/Kyle-Obizhaeva-Invariance/Gu-Kelly-Xiu-OOS-R2/Drechsler-Savov-Schnabl-Deposit: {:.2}", frame.bianchetti_mercurio_multi_curve_fra_quanto_acharya_amihud_bharath_liquidity_stress_brigo_alfonsi_correlated_cir_cds_fukasawa_asymptotic_skew_varswap_metric),
            format!("76 Hanson-Stein-Duration/Fleckenstein-Longstaff-Lustig-TIPS/Collin-Dufresne-Goldstein-Yang-CDO/Todorov-Spot-Vol/Albanese-Caenazzo-Crepey-KVA/Acharya-Lochstoer-Ramadorai-Hedging/Brunnermeier-Nagel-Pedersen-FX/Broadie-Yamamoto-FGT-Asian/Kelly-Pruitt-Su-IPCA/Brownlees-Engle-SRISK/ABDL-ARFIMA-RV/Farhi-Gabaix-Disaster-FX: {:.2}", frame.hanson_stein_greenwood_vayanos_duration_supply_fleckenstein_longstaff_lustig_tips_puzzle_collin_dufresne_goldstein_yang_super_senior_cdo_todorov_option_spot_volatility_metric),
            format!("77 Klingler-Syrstad-SOFR-Spike/Longstaff-Mithal-Neis-CDS-Bond/Pan-Singleton-Sovereign-CDS/Medvedev-Scaillet-Short-Smile/Duffie-Zhu-CCP-Netting/Gorton-Hayashi-Rouwenhorst-Inventory/Della-Corte-Ramadorai-Sarno-FX-VRP/Pelsser-Laplace-Double-Barrier/Moreira-Muir-Vol-Managed/Budish-Cramton-Shim-FBA/AMZ-Two-Scales-RV/Gertler-Karadi-QE: {:.2}", frame.klingler_syrstad_sofr_repo_spike_longstaff_mithal_neis_cds_bond_basis_pan_singleton_sovereign_cds_medvedev_scaillet_short_maturity_smile_metric),
            format!("78 Bauer-Rudebusch-QE/Boyarchenko-Fuster-Lucca-MBS-OAS/Azizpour-Giesecke-Schwenkler-Clustering/Bollerslev-Todorov-Jump-Fear/Ghamami-Glasserman-Clearing-MVA/Szymanowska-de-Roon-Nijman-Commodity/Menkhoff-Sarno-Schmeling-Schrimpf-FX-Vol/Milevsky-Posner-Reciprocal-Gamma-Asian/Kozak-Nagel-Santosh-SDF-Shrinkage/APPR-Systemic-SES/BNHLS-Realized-Kernel/Brunnermeier-Pedersen-Margin-Spiral: {:.2}", frame.bauer_rudebusch_qe_signaling_boyarchenko_fuster_lucca_mbs_oas_azizpour_giesecke_schwenkler_default_clustering_bollerslev_todorov_jump_fear_metric),
            format!("79 Gurkaynak-Sack-Swanson-FOMC/Bao-Pan-Wang-Bond-Illiquidity/CDGM-Credit-Determinants/Andersen-Fusari-Todorov-Left-Tail/Capponi-Cheng-CCP-Margin/Kang-Rouwenhorst-Tang-Two-Premiums/LRV-Dollar-Carry/Geman-Yor-Bessel-Asian/Tu-Zhou-Markowitz-Talmud/Biais-Foucault-Moinas-Fast-Trading/COP-UHF-Preaveraged-Jumps/Gabaix-Granular-Residual: {:.2}", frame.gurkaynak_sack_swanson_fomc_path_bao_pan_wang_bond_illiquidity_collin_dufresne_goldstein_martin_credit_determinants_andersen_fusari_todorov_left_tail_metric),
            format!("80 Nakamura-Steinsson-FOMC-Info/Dick-Nielsen-Feldhutter-Lando-Illiquidity/Berndt-Duffie-Credit-Premia/Christoffersen-Heston-Jacobs-Variance-Kernel/Brigo-Francischello-Pallavicini-Closeout-XVA/Boons-Prado-Basis-Momentum/Colacito-Croce-Gavazzoni-Ready-Recursive-FX/Fusai-Meucci-Erlang-Asian/Freyberger-Neuhierl-Weber-Characteristics/Kelly-Jiang-Tail-Risk/JLMPV-Preaveraging/Adrian-Etula-Muir-Broker-Dealer-SDF: {:.2}", frame.nakamura_steinsson_fomc_info_dick_nielsen_feldhutter_lando_illiquidity_berndt_duffie_credit_premia_christoffersen_heston_jacobs_variance_kernel_metric),
            format!("81 Wright-Inflation-Uncertainty/DAmico-Fan-Kitsul-TIPS-Liquidity/Culp-Nozawa-Veronesi-Pseudo-Firm/Bollerslev-Todorov-Xu-Tail-Predictability/Piterbarg-Lou-Multicurrency-CSA-CTD/Basak-Pavlova-Commodity-Financialization/Mueller-Tahbaz-Salehi-Vedolin-FOMC-FX/Kou-Wang-Jump-First-Passage-Barrier/Ao-Li-Zheng-MAXSER-Portfolio/Menkveld-Multi-Venue-HFT/Patton-Sheppard-Realized-Semivariance/BKSY-Macro-Volatility-LRR: {:.2}", frame.wright_inflation_uncertainty_damico_fan_kitsul_tips_liquidity_culp_nozawa_veronesi_pseudo_firm_bollerslev_todorov_xu_tail_predictability_metric),
            format!("82 Duffie-Singleton-Swap-Spread/Chen-Lesmond-Wei-LOT-Illiquidity/GLSS-Default-Regime/Drechsler-Yaron-Uncertainty-Jump-VRP/Glasserman-Yang-Entropy-WWR-CVA/Hamilton-Wu-Affine-Commodity-Premia/Hassan-Country-Size-Currency-Safety/Linetsky-Whittaker-Spectral-Asian/Barillas-Shanken-Factor-Squared-Sharpe/Giglio-Kelly-Pruitt-Systemic-PQR/Mancini-Threshold-Realized-Variance/Constantinides-Duffie-Heterogeneous-SDF: {:.2}", frame.duffie_singleton_swap_spread_chen_lesmond_wei_lot_illiquidity_giesecke_longstaff_schaefer_strebulaev_default_regime_drechsler_yaron_uncertainty_jump_vrp_metric),
            format!("83 Bikbov-Chernov-Macro-Yield/KVJ-Treasury-Convenience/BKS-Credit-Equity/Pan-Implicit-Jump-Fear-VRP/Bo-Capponi-Contagion-BCVA/Singleton-Commodity-Investor-Flows/Verdelhan-Habit-FX-Premium/Davydov-Linetsky-CEV-Barrier/DeMiguel-Garlappi-Uppal-Naive-1N/Engle-Manganelli-Asymmetric-CAViaR/BNGJPS-Multipower-Variation-CLT/Kogan-Papanikolaou-IST-Shock-SDF: {:.2}", frame.bikbov_chernov_macro_yield_krishnamurthy_vissing_jorgensen_treasury_convenience_bhamra_kuehn_strebulaev_credit_equity_pan_implicit_jump_fear_vrp_metric),
            format!("84 Ang-Piazzesi-Macro-VAR/He-Kelly-Manela-Intermediary-Bond/Hackbarth-Miao-Morellec-Regime-Credit/Bates-Two-Factor-Crash-Skew/Cont-Minca-CDS-Network-XVA/Henderson-Pearson-Wang-CLN-Hedging/Maggiori-Financial-Fragility-FX/Kou-Petrella-Laplace-Lookback/Britten-Jones-Tangency-OLS/Back-Baruch-Glosten-Kyle/Andersen-Dobrev-Schaumburg-MedRV/Barro-Rietz-Rare-Disaster-SDF: {:.2}", frame.ang_piazzesi_macro_var_he_kelly_manela_intermediary_bond_hackbarth_miao_morellec_regime_credit_bates_two_factor_crash_skew_metric),
            format!("85 Ludvigson-Ng-Macro-PCA-Bond/GSW-TIPS-Breakeven/Eom-Helwege-Huang-Structural-Spread/Bakshi-Cao-Chen-SVSI-J-Smile/Crepey-Sabbagh-Song-Capital-XVA/Gorton-Rouwenhorst-Commodity-Rebalancing/BEKR-Peso-Carry/BCI-Large-Deviations-Barrier/Jorion-Bayes-Stein-Shrinkage/Artzner-Delbaen-Kusuoka-Coherent-Risk/Corsi-Pirino-Reno-Threshold-Bipower-HAR/Gomes-Kogan-Zhang-Production-SDF: {:.2}", frame.ludvigson_ng_macro_pca_bond_gurkaynak_sack_wright_tips_breakeven_eom_helwege_huang_structural_spread_bakshi_cao_chen_svj_rate_smile_metric),
            format!("86 Dai-Singleton-Yang-Regime-Yield/BDD-Bond-Liquidity/CCDG-Habit-Credit-Puzzle/Neuberger-Realized-Skewness/Glasserman-Young-Network-Contagion-XVA/Deaton-Laroque-Competitive-Storage/Colacito-Croce-Long-Run-FX/Linetsky-Spectral-Lookback/Giglio-Xiu-Three-Pass-PCA/PSS-General-LOB-Execution/Bandi-Russell-Microstructure-Sampling/Ai-Kiku-Growth-To-Value-SDF: {:.2}", frame.suite88_live_metric),
            format!("87 Froot-Survey-EH-Slope/DQVO-Competing-Risks-MBS/EJO-CDS-Determinants/Bondarenko-Price-Weighted-Variance/AOTS-Network-Phase-Transition-XVA/Hong-Yogo-Commodity-Open-Interest/RRW-Commodity-Importer-Exporter-FX/FAS-Wiener-Hopf-Discrete-Barrier/MMR-Alpha-Ambiguity-Portfolio/Cherny-Madan-MINMAXVAR-Acceptability/ZMA-Two-Scales-Realized-Variance/Kaltenbrunner-Lochstoer-Production-LRR: {:.2}", frame.suite89_live_metric),
            format!("88 BDFS-Central-Tendency-Yield/Campbell-Cocco-Mortgage-Choice/CDMW-Option-Skew-Credit/AKM-VarSwap-Term-Structure/EGJ-Cross-Holdings-Cascade-XVA/BCSS-Futures-Mean-Reversion/Jurek-Crash-Neutral-FX-Carry/Gerber-Shiu-Discounted-Penalty-Lookback/Chamberlain-Rothschild-Factor-Bound/Schied-Schoneborn-CARA-Liquidation/Podolskij-Vetter-Modulated-Bipower/Croce-Long-Run-Productivity-SDF: {:.2}", frame.suite90_live_metric),
            format!("89 BCM-New-Keynesian-Yield/Stanton-MBS-Burnout/FJS-Crisis-Bond-Illiquidity/Santa-Clara-Yan-Jump-RP/DSV-CCP-Collateral-Demand/Pindyck-Inventory-Convenience/Engel-FX-Level-Reversal/Peskir-Maximum-Process-Lookback/Pastor-Stambaugh-Mispricing/Follmer-Knispel-Entropic-Risk/ASX-High-Frequency-PCA/GPY-Embodied-Technology-SDF: {:.2}", frame.suite91_live_metric),
            format!("90 Duffee-Hidden-Factor-Yield/Longstaff-Callable-Treasury/CJS-Catastrophe-Tranche/DBG-Forward-Variance-Claim/GP-Margin-CAPM-Basis/LR-Extraction-Backwardation/BFT-Affine-FX-Anomaly/CJM-Early-Exercise-Premium/Lettau-Pelger-RP-PCA/Gatheral-Power-Law-Impact/Mykland-Zhang-Block-Vol/Papanikolaou-Two-Sector-IST-SDF: {:.2}", frame.suite92_live_metric),
            format!("91 ADG-Quadratic-Term-Structure/Dunn-McConnell-GNMA-MBS/Feldhutter-Schaefer-Credit-Myth/Carr-Wu-Short-Maturity-Tail/Brunnermeier-Oehmke-Rat-Race-XVA/CKT-Exhaustible-Resource/Bansal-Dahlquist-State-UIP/BDZ-Extreme-Bridge-Barrier/Liu-Loewenstein-No-Trade-Zone/Aumann-Serrano-Riskiness-Index/Lee-Mykland-Jump-Test/Berk-Green-Naik-Growth-SDF: {:.2}", frame.suite93_live_metric),
            format!("92 Bauer-Hamilton-Robust-Bond-Premia/Lou-Yan-Zhang-Treasury-Auction/Giesecke-Incomplete-Info-CDO/Todorov-Jump-VRP/Johannes-Sundaresan-Collateral-Swap/Hirshleifer-Residual-Risk-Futures/Engel-Short-Long-Real-FX/Broadie-Detemple-Multi-Asset-American/DMRS-Characteristic-Hedged-Factors/Brunnermeier-Pedersen-Predatory-Trading/BLT-Continuous-Jump-Beta/GKP-Displacement-Risk-SDF: {:.2}", frame.suite94_live_metric),
            format!("93 CEM-Survey-Term-Structure/CDL-Macro-Prepayment-MBS/BCDGH-Fragile-Beliefs-Credit/Buraschi-Jackwerth-Smile-Spanning/BHH-Margin-Incentive-XVA/KLY-Investment-Constraint-Oil/Jorda-Taylor-FEER-FX-Carry/Gobet-Killed-Diffusion-Barrier/Balduzzi-Lynch-Predictability-TC/Foster-Hart-Operational-Riskiness/Kalnina-Linton-Endogenous-TSRV/BLB-Labor-Hiring-Q-SDF: {:.2}", frame.suite95_live_metric),
            format!("94 AACMY-Real-Nominal-Yield/Stein-Backdoor-Convertible/Mortensen-Affine-CDO/FJPO-Downside-VRP/AGL-Dealer-CDS-XVA/Ready-Oil-Demand-Supply/Hassan-Mano-Multi-Currency-Carry/WFV-Jump-Cliquet/DMNU-Characteristic-Netting/FHR-News-Speed-Execution/ABM-RV-Forecast-Correction/ACL-Intangible-Capital-SDF: {:.2}", frame.suite96_live_metric),
            format!("95 Bansal-Shaliastovich-Bond-Uncertainty/Kang-Pflueger-Corporate-Inflation/Oehmke-Zawadowski-CDS-Anatomy/GPP-Demand-Option-Skew/Brigo-Chourdakis-CDS-Vol-WWR/Gospodinov-Ng-CY-Inflation/LSV-Term-FX-Carry/Geman-Yor-Double-Barrier/Stambaugh-Predictive-Allocation/NPS-Asymmetric-Robust-VaR/AFX-QMLE-Covariance/Eisfeldt-Papanikolaou-Org-Capital-SDF: {:.2}", frame.suite97_live_metric),
            format!("96 Boenkost-Schmidt-XCCY-Basis/Ammann-Kind-Wilde-Convertible/ASB-Recursive-CDO/Bekaert-Hoerova-VIX-VRP/PPB-Nonlinear-Funding-XVA/Geman-Ohana-Scarcity-Vol/Evans-Lyons-FX-Order-Flow/CEG-Static-Barrier-Hedge/AFP-Quality-Minus-Junk/CKS-LOB-OFI-Impact/Todorov-Tauchen-Activity-Signature/Lin-Palazzo-Yang-Capital-Age-SDF: {:.2}", frame.suite98_live_metric),
            format!("97 Fontaine-Garcia-Bond-Liquidity/Kitsul-Wright-Inflation-Density/HPW-CDS-Rating-Basis/Cont-da-Fonseca-Implied-Surface/Fujii-Takahashi-Asymmetric-CVA/BGR-Commodity-3Factor/CDP-FX-Carry-Regime/Avellaneda-Paras-BSB-UVM/Stambaugh-Yuan-Mispricing/HJM-Algo-Liquidity-Spread/Jacod-Todorov-Cojump-Test/CKNS-Fiscal-Uncertainty-SDF: {:.2}", frame.suite99_live_metric),
            format!("98 Hu-Pan-Wang-Treasury-Noise/He-Milbradt-Bond-Liquidity/Cousin-Laurent-Local-CDO/GJR-Rough-Vol-Scaling/EKPQ-Nonlinear-BSDE-XVA/Geman-Nguyen-Soybean-Scarcity/Bakshi-Panayotov-FX-Carry/Vecer-Tradable-Asian-PDE/CDT-Analytic-Min-Variance/BHR-HFT-Price-Discovery/CPV-Preaveraged-HY-Cov/KSW-Labor-Search-CAPM: {:.2}", frame.suite100_live_metric),
            format!("99 HTV-Macro-Term-Structure/Schwartz-Torous-PH-MBS/DPS-Sovereign-Restructuring/DFW-Implied-Vol-Function/CAF-American-MC-CVA/Sorensen-Seasonal-Ag-Futures/DCRS-Global-Imbalance-FX/Boyle-Lau-Barrier-Lattice/Pastor-Asset-Pricing-Prior/Goh-Sim-Tractable-DRO/ASM-TSRV-QV-Forecast/GKY-Durable-Output-SDF: {:.2}", frame.suite101_live_metric),
            format!("100 Filipovic-Trolle-Interbank-Risk/Korkeamaki-Moore-Convertible-Call/KSW-NIG-Copula-CDO/ELW-2Factor-VarSwap-Term/Cherubini-CCDS-Copula-CVA/Fama-French-Storage-Basis/CRS-Business-Cycle-FX/Howison-Steinberg-MAE-Barrier/HXZ-Investment-Q-Factor/FKK-Dynamic-LOB-Resiliency/Corsi-Reno-LHAR-CJ/BLV-Brand-Capital-SDF: {:.2}", frame.suite102_live_metric),
            format!("101 DRA-Macro-Yield-Curve/KKME-Two-State-Mortgage/Augustin-Sovereign-CDS-Slope/Foresi-Wu-Crashophobia-Smirk/Rosen-Saunders-Copula-WWR-CVA/CLT-Commodity-Network-Spread/MRW-FX-Illiquidity-Carry/Kruse-Noegel-Heston-Cliquet/BDDM-Sparse-L1-Markowitz/ZKR-SDP-Worst-Case-VaR/BCL-Outlyingness-Weighted-Cov/Garlappi-Song-Utilization-SDF: {:.2}", frame.suite103_live_metric),
            format!("102 Schrimpf-Sushko-RFR-Credit/Acharya-Carpenter-Callable-Bond/BGL-Random-Recovery-CDO/FGM-Quadratic-VarSwap/Kenyon-Stamm-Double-CSA-XVA/CKN-Hump-Oil-Futures-Vol/Ranaldo-Soderlind-Safe-Haven-FX/Sepp-Kou-Jump-Double-Barrier/Novy-Marx-Gross-Profitability/Rosu-Dynamic-Waiting-LOB/Mancini-Reno-Threshold-Drift/KPSS-Patent-Innovation-SDF: {:.2}", frame.suite104_live_metric),
            format!("103 JLS-Macro-Canonical-Yield/DSW-Two-Factor-MBS-OAS/Junge-Trolle-CDS-Liquidity-Beta/Carr-Wu-Near-Term-IV-Surface/BLPS-Nonlinear-Funding-BSDE-XVA/Carmona-Coulon-Merit-Order-Power/MSSS-FX-Momentum-Limits/Bergomi-Forward-Skew-Cliquet/Frahm-Memmel-Stein-MinVar/EPR-Rearrangement-VaR-Bound/HKO-Blocking-Regularized-Cov/Kung-Schmid-Endogenous-RD-SDF: {:.2}", frame.suite105_live_metric),
            format!("104 Corradin-Maddaloni-Special-Repo/Brennan-Kraus-Signaling-CB/CJL-Markovian-Contagion-CDO/KMKV-Affine-Variance-Option/Morini-Prampolini-Risky-Funding/Bessembinder-Chan-Futures-Prem/Itskhoki-Mukhin-FX-Disconnect/Gobet-Menozzi-Boundary-Shift/DHS-Behavioral-PEAD-FIN/GPR-Dynamic-Limit-Order-Book/FLM-POET-Factor-Covariance/LVN-Housing-Collateral-SDF: {:.2}", frame.suite106_live_metric),
            format!("105 Rudebusch-Wu-Macro-Taylor-Yield/Duarte-Mortgage-Convexity-Vol/BDDF-Corporate-CDS-Premia/ALV-Malliavin-Short-Time-Skew/Duffie-Huang-Asymmetric-Swap/BKMB-Non-Gaussian-OU-Power/MNS-Currency-Capital-Alloc/DGR-Markov-Modulated-Cliquet/Chopra-Ziemba-MV-Sensitivity/Basak-Shapiro-VaR-Risk-Shifting/CKP-Pre-Averaging-Realized-Cov/Gourio-Disaster-Cycle-SDF: {:.2}", frame.suite107_live_metric),
            format!("106 Eisenschmidt-Tapking-Interbank-Basis/King-Mauer-Callable-Refunding/DEHS-Frailty-Correlated-Default/Cont-Kokholm-Levy-VarSwap/DQS-Defaultable-Game-BSDE/Lucia-Schwartz-Nordic-Power/DIS-US-Treasury-CIP-Convenience/Roberts-Shortland-Hazard-Barrier/CRS-Liquidity-Commonality/Handa-Schwartz-Limit-Order/Podolskij-Ziggel-Truncated-Jump/GJS-Sticky-Nominal-Debt-SDF: {:.2}", frame.suite108_live_metric),
            format!("107 Chernov-Mueller-Survey-Inflation/BWRS-Multifactor-MBS-Pricing/BBM-CDS-Bond-Price-Discovery/DFJV-Laplace-Tail-Smile/Armenti-Crepey-CCP-Default-Fund/ACNT-Structural-Electricity/BvW-Infrequent-FX-Portfolio/Cariboni-Schoutens-Levy-Napoleon/MacKinlay-Pastor-Missing-Factor/CHI-Dynamic-VaR-Trading-Limit/BTL-Systemic-Jump-Tail-Beta/Favilukis-Lin-Sticky-Wage-SDF: {:.2}", frame.suite109_live_metric),
            format!("108 Taylor-Williams-LIBOR-OIS-Basis/Constantinides-Convertible-Dilution/BPT-GPL-Multi-Cluster-CDO/JWH-GARCH-VolSwap-Convexity/Albanese-Andersen-FVA-Transfer/dRNV-Cross-Hedging-Futures/ABDV-Macro-Announcement-FX/Ritchken-Stretched-Barrier/NMV-Anomaly-Turnover-Banding/BGPW-Propagator-Price-Impact/ABH-Continuous-Jump-HAR-CJ/Jermann-Habit-Adjustment-SDF: {:.2}", frame.suite110_live_metric),
            format!("109 MSW-TAF-Interbank-Basis/Dunn-Spatt-Due-on-Sale-MBS/Ericsson-Reneby-Barrier-Debt/FGGS-Refined-Heston-Wing/BCI-Collateralized-CDS-WWR/Pilipovic-2Factor-Energy/Lustig-Verdelhan-Consumption-FX/Boyle-Tian-EIA-Cliquet-Cap/Frost-Savarino-Empirical-Bayes/HMS-Limit-Order-PickOff/Mancini-Gobbi-Threshold-CoJump/Tallarini-Risk-Sensitive-RBC: {:.2}", frame.suite111_live_metric),
            format!("110 CSV-Nominal-Bond-Hedge/Leland-Agency-Risk-Management/Buhler-Trapp-Bond-CDS-Basis/Sepp-SVJJ-Variance-Option/Gregory-German-CloseOut-XVA/Cartea-Figueroa-Jump-Power/Gourinchas-Rey-External-FX/Shepp-Maximum-Location-Claim/Acerbi-Szekely-ES-Backtest/BHS-Diagonal-Order-Flow/Veraart-Jump-QV-Inference/Routledge-Zin-GDA-SDF: {:.2}", frame.suite112_live_metric),
            format!("111 GW-Trimmed-LIBOR-Fixing/Lewis-Forcing-Call-Convertible/OKane-Livesey-Base-Correlation/Benaim-Friz-Regular-Variation/Fujii-Takahashi-CSA-Choice/Cortazar-Naranjo-Oil-Futures/SSW-Affine-FX-Risk-Premium/BKT-Segregated-Fund-Reset/Kandel-Stambaugh-Predictive/Seppi-Specialist-Hybrid-LOB/BLT-CoJump-Diversification/PST-Housing-Composition-SDF: {:.2}", frame.suite113_live_metric),
            format!("112 KT-Shifting-Endpoint-Yield/Badoer-James-Gap-Filling-Bond/Packer-Zhu-CDS-Restructuring/Kaeck-Alexander-CEV-VarSwap/Elouerkhaoui-Trigger-CSA-XVA/Paschke-Prokopczuk-CARMA-Spread/MSV-FX-Correlation-Risk/BCI-Sharp-Bridge-Barrier/Bellini-Bignozzi-Expectile/BRW-Dark-Pool-Competition/BHMR-Spectral-LMM-Cov/Lochstoer-Muir-Sticky-Vol-SDF: {:.2}", frame.suite114_live_metric),
            format!("113 GKP-LIBOR-OIS-Decomp/Fuster-Lo-Willen-MBS-Spread/Schonbucher-Schubert-Copula-Jump/FJL-Small-Time-Heston-Smile/Bielecki-Rutkowski-Hedger-BSDE/Sockin-Xiong-Commodity-Info/CHS-Capital-Constraint-CIP/Hardy-Regime-Switching-GMMB/PRS-CCA-Factor-Protocol/OHara-HFT-Quote-Toxicity/BLL-Self-Exciting-Jump/Constantinides-Ghosh-Skewness-SDF: {:.2}", frame.suite115_live_metric),
            format!("114 Orphanides-Wei-Macro-Learning/Mauer-Lewellen-Tax-Timing-Bond/HPW-Equity-CDS-Lead-Lag/KNS-Skew-Risk-Premium/Kenyon-Green-SIMM-MVA/BSB-Temperature-Energy-Spread/FFGRV-FX-Crash-Risk/Buchen-Image-Barrier/Wang-Distortion-Risk/Large-Hawkes-LOB-Resiliency/ASX-Hausman-Noise-Test/Lettau-Wachter-Duration-SDF: {:.2}", frame.suite116_live_metric),
            format!("115 Schwarz-Mind-The-Gap-Spread/Chakraborty-Yilmaz-Convertible/Frey-Backhaus-Interacting-CDO/DMHJ-Atom-Zero-Smile/Castagna-Funding-Liquidity-XVA/Baker-Commodity-Financialization/CDCW-Dealer-Leverage-CIP/Milevsky-Salisbury-GMWB/KRS-Momentum-Mean-Reversion/Parlour-Queue-Limit-Order/Patton-Robust-Vol-Loss/KLVN-Bond-Stock-Cyclical-SDF: {:.2}", frame.suite117_live_metric),
            format!("116 Chun-Survey-Monetary-Yield/Sarkar-Callable-Refunding/Siriwardane-Dealer-Capital-CDS/DDKZ-Varswap-Strike-Grid/BBM-Closeout-Convention-CVA/Shimko-Convenience-Spread-Option/LMW-Downside-Risk-FX-Carry/KWY-External-Barrier-Option/Pflug-Romisch-Wasserstein-Risk/Huberman-Stanzl-No-Manipulation/Meddahi-Eigenfunction-RV-Noise/VBBK-Short-Dividend-Strip-SDF: {:.2}", frame.suite118_live_metric),
            format!("117 DMRR-Quadratic-Interbank-Basis/McConnell-Schwartz-LYON/Graziano-Rogers-Markov-CDO/FLO-Short-Time-Levy-Smile/BCS-Arbitrage-Free-XVA-Band/Miltersen-Schwartz-Futures-Option/Bahaj-Reis-Swap-Line-CIP/Ballotta-Participating-Cliquet/Shanken-EIV-Beta-Pricing/Madhavan-Smidt-Inventory-Quote/KP-Bipower-CLT-Variance/Santos-Veronesi-Labor-Share-SDF: {:.2}", frame.suite119_live_metric),
            format!("118 Smith-Taylor-Policy-Rule-Yield/Narayanan-Lim-Zero-Callable/Cao-Yu-Zhong-Implied-Vol-CDS/Little-Pant-Discrete-Div-Varswap/Pykhtin-Zhu-MPOR-Threshold-CVA/Alexander-Venkatramanan-Spread/Campa-Chang-Target-Zone-Option/He-Keirstead-Rebholz-Lookback/Kusuoka-Spectral-Coherent-Risk/Glosten-Harris-Spread-Decomp/JPV-Noisy-Quadratic-Variation/Veronesi-Bayesian-Learning-SDF: {:.2}", frame.suite120_live_metric),
            format!("119 Jarrow-Protter-Liquidity-Curve/BRSW-MBS-Convexity-Density/Glasserman-Suchintabandid-CDO/Gobet-Miri-TD-Heston-Smile/Capponi-Frei-Collateral-XVA/Kaldor-Working-Storage-Curve/Kouri-BoP-Portfolio-FX/Detemple-Kitapbayev-Step-Barrier/Detemple-Zapatero-Habit-Portfolio/Stoll-Dealer-Inventory-Spread/Gloter-Jacod-LAN-Measurement/Kogan-Irreversible-Investment-SDF: {:.2}", frame.suite121_live_metric),
            format!("120 GHZ-Taylor-McCallum-Yield/Ho-Singer-Sinking-Fund-Option/Tang-Yan-Liquidity-CDS-Spread/Neuberger-Log-Contract-Variance/Hull-White-Wrong-Way-Hazard-CVA/Girma-Paulson-Soybean-Crush/Brennan-Xia-International-SDF/Buchen-Konstandatos-Images-Barrier/DBC-Exponential-Spectral-Risk/MRR-Structural-Order-Flow-Spread/Fan-Wang-Wavelet-Jump-RV/MSV-Cash-Flow-Share-SDF: {:.2}", frame.suite122_live_metric),
            format!("121 Kijima-Tanaka-Basis/Lau-Kwok-Reset-Convertible/Schloegl-OKane-StudentT-CDO/LPP-Explicit-LSV-Smile/Piterbarg-CTD-CSA-Convexity/Brennan-Supply-Of-Storage/Frenkel-Levich-CIP-Band/Shepp-Shiryaev-Russian-Option/Ferson-Harvey-Conditional-Beta/Huang-Stoll-3Way-Spread/BNHLS-Subsampled-RK/BCF-Habit-Multisector-SDF: {:.2}", frame.suite123_live_metric),
            format!("122 Ireland-Macro-Yield-Curve/Dunn-Spatt-Refinancing-Cap/STW-Empty-Creditor-CDS/Zhu-Lian-Discrete-Varswap/Ghamami-Goldberg-Bilateral-CVA/Ng-Pirrong-Metal-Spread/Engel-FX-Risk-Premium/Roberts-Shortland-Hazard-Barrier/KPH-Median-Shortfall-Risk/Sadka-Permanent-Variable-Impact/Tauchen-Todorov-Realized-Laplace/Guvenen-Limited-Participation-SDF: {:.2}", frame.suite124_live_metric),
            format!("123 Filipovic-Trolle-Interbank/Stanton-Prepayment-MBS/Shelton-Saddlepoint-CDO/Gulisashvili-Wing-Smile/BCPP-Rehypothecation-CVA/Telser-Storage-Equilibrium/McBrady-Mortal-Schill-CIP/Wilmott-Cliquet-Gamma/Balduzzi-Lynch-Transaction-Alloc/FKK-Make-Take-Cycles/Reiss-Spectral-Volatility/Jermann-Quadrini-Financial-SDF: {:.2}", frame.suite125_live_metric),
            format!("124 BEG-Moody-Investor-Term/JJK-Callable-Puttable-Bond/ZZZ-Volatility-Jump-CDS/Zheng-Kwok-Corridor-Varswap/Crepey-Song-Beyond-Immersion-XVA/BCK-Power-Forward-Premia/CGZ-FX-Crash-Jump/Boyarchenko-Levendorski-RLPE-Barrier/Artzner-Multiperiod-Bellman-Risk/Parlour-LOB-Queue-Crowding/Xiu-High-Frequency-QMLE/BEX-Uncertainty-Risk-Aversion-SDF: {:.2}", frame.suite126_live_metric),
            format!("125 ANP-Interbank-Spread/Mayers-Sequential-Convertible/HPW-Structural-Passage-CDO/Fukasawa-Normalizing-Smile/Lou-Economic-Collateral-XVA/Chambers-Bailey-Storage/RSS-Segmented-Funding-CIP/Dai-Kwok-Extendible-Option/Jagannathan-Wang-Cond-CAPM/Admati-Pfleiderer-Intraday/Mykland-Zhang-Block-Martingale/Krusell-Smith-Heterogeneity-SDF: {:.2}", frame.suite127_live_metric),
            format!("126 JMP-Near-Cointegrated-Yield/King-Callable-Agency-Tax/Acharya-Johnson-Informed-CDS/Broadie-Kaya-Affine-Variance/Gregory-Two-Faced-BCVA/Cartea-Villaplana-Demand-Capacity/Pasquariello-Central-Bank-FX/Rich-Barrier-Rebate-Option/RUZ-Generalized-Deviation-CAPM/BMR-Competing-Liquidity-Supply/Linton-Whang-Quantilogram/CFG-Operating-Leverage-SDF: {:.2}", frame.suite128_live_metric),
            format!("127 Bech-Klee-Fed-Funds/ALM-Constrained-MBS/Herbertsson-Contagion-CDO/Tehranchi-Long-Maturity-Smile/Lomibao-Zhu-Bridge-CVA/Considine-Larson-Oil-CY/ARS-High-Frequency-CIP/BBV-Cost-Efficient-Payoff/CCV-Strategic-Allocation/Glosten-Open-LOB-Spread/CAR-HAR-Cascade-Vol/Yogo-Durable-Consumption-SDF: {:.2}", frame.suite129_live_metric),
            format!("128 Bansal-Zhou-Regime-Yield/Asquith-Mullins-Convertible-Call/Carr-Wu-Joint-Option-CDS/Crosby-Davis-Ratio-Varswap/Kenyon-Post-Crisis-Basis-XVA/Knittel-Roberts-Electricity-Jump/CRS-Regime-FX-Carry/ABR-Exact-Barrier-Bridge/Huberman-Kandel-Spanning/Hendershott-Menkveld-Price-Pressure/Todorov-Bollerslev-Jump-Beta/Pastor-Veronesi-Tech-Adoption-SDF: {:.2}", frame.suite130_live_metric),
            format!("129 Hamilton-Daily-Reserve-FedFunds/Mattey-Wallace-Housing-MBS/Longstaff-Rajan-3Factor-CDO/Backus-Foresi-Wu-Gram-Charlier/Bielecki-Crepey-Markovian-BSDE/Pindyck-Cash-Storage-Equil/CCHV-Algorithmic-FX-Arbitrage/Schoutens-Symens-Napoleon-Cliquet/Ang-Bekaert-International-Regime/Foucault-Pick-Off-Risk-Spread/ABD-Sequential-Jump-Variation/KPS-Technological-Innovation-SDF: {:.2}", frame.suite131_live_metric),
            format!("130 Buraschi-Jiltsov-Monetary-Habit/Kish-Livingston-Callable-Debt/Forte-Pena-Stock-CDS-Discovery/Carr-Pelts-Convexity-Free-Vol/Ruiz-XVA-Dynamic-WWR/Pirrong-Jermakyan-Power-Load/Muller-Dacorogna-HARCH-FX/Rogers-Zane-TimeChanged-Barrier/Tasche-Euler-ES-Allocation/Parlour-Seppi-Venue-Competition/BNV-Stochastic-Vol-Of-Vol/BKY-CashFlow-Volatility-LRR: {:.2}", frame.suite132_live_metric),
            format!("131 Afonso-Lagos-FedFunds-Search/Ambrose-Buttimer-Mortgage-Options/Krekel-Stochastic-Recovery-CDO/Romano-Touzi-StochVol-Smile/Canabarro-Duffie-LEQ-Alpha-CVA/Frechette-Fackler-Backwardation/Borio-Iqbal-McCauley-FX-CIP/Kijima-Wong-Ratchet-EIA/Bodie-Merton-Samuelson-Labor/Hasbrouck-Saar-Fleeting-Orders/CMP-Volatility-Of-RV/Ai-Information-Quality-LRR: {:.2}", frame.suite133_live_metric),
            format!("132 Monfort-Pegoraro-Switching-VARMA/Loncarski-TerHorst-Veld-Convertible/Norden-Weber-Stock-CDS-Bond/KR-MK-Variance-Option-Asymptotics/DePrisco-Rosen-Exposure-Bridge/Swindle-Generation-Stack-Spread/Melvin-Taylor-FX-Crisis-Carry/ZFV-Penalty-PDE-Barrier/Ferguson-Shockley-Debt-Proxy/Harris-Minimum-Tick-Spread/Brandt-Diebold-Range-Covariance/Hall-Intangible-Tobin-Q: {:.2}", frame.suite134_live_metric),
            format!("133 Furfine-Interbank-Tiering/LaCour-Little-Credit-Prepayment/Tarashev-Zhu-CDO-Misspecification/Durrleman-Implied-To-Spot-Vol/Skoglund-Chen-Collateral-WWR/Carter-Rausser-Schmitz-Hedging/Frankel-Froot-Chartist-FX/Bernard-Li-Locally-Capped-Cliquet/Cvitanic-Karatzas-Convex-Duality/Chakravarty-Stealth-Trading/Huang-Tauchen-Jump-Contribution/STY-Countercyclical-OLG-SDF: {:.2}", frame.suite135_live_metric),
            format!("134 Ang-Piazzesi-Wei-GDP-Yield/Sarkar-Hong-Callable-Duration/Jorion-Zhang-CDS-Contagion/Jacquier-Roome-Forward-Smile/Redon-Hazard-Exposure-WWR/Emery-Liu-Cointegrated-Spark/Sarno-Valente-Evolving-FX/Jeannin-Pistorius-Levy-Barrier/Gordy-Juneja-Nested-Risk/Madhavan-Cheng-Upstairs-Block/McAleer-Medeiros-HARST-RV/Mankiw-Zeldes-Stockholder-SDF: {:.2}", frame.suite136_live_metric),
            format!("135 Poole-Whitesell-Corridor-Reserves/Green-Shoven-Mortgage-LockIn/CRT-Stochastic-Intensity-CDO/Ren-Madan-Qian-Calibrated-LSV/Sorensen-Bollier-Swap-Default/HHH-RealOption-Convenience-Yield/Jeanne-Rose-Noise-Trader-FX/Ballotta-Haberman-GAO-Cliquet/Heaton-Lucas-Background-Risk/Seppi-Upstairs-Block-Impact/Gobbi-Mancini-Jump-Covariation/Campbell-Mankiw-RuleOfThumb-SDF: {:.2}", frame.suite137_live_metric),
            format!("136 BRS-Unconventional-Policy-Yield/CGT-Convertible-Arb-Liquidity/DHS-Accounting-Market-CDS/HRR-Volatility-Swap-PDE/Li-Mercurio-Jump-Default-CVA/Caldana-Fusai-Spread-Bound/Froot-Ramadorai-FX-Flows/Gobet-Euler-Killed-Barrier/CPV-Growth-Glamour-Beta/Barclay-Warner-Stealth-Lots/BNSW-Levy-Multipower-Variation/Abel-Catching-Up-Joneses-SDF: {:.2}", frame.suite138_live_metric),
            format!("137 Carpenter-Demiralp-Liquidity-Reserves/Titman-Torous-CMBS-Default/Finger-CreditMetrics-Granularity/AKS-Free-Boundary-SABR/Jarrow-Yu-Contagion-CVA/Kolb-Backwardation-Regime/MGR-FX-Swap-CIP-Liquidity/HLPS-SZHW-Ratchet-Cliquet/Viceira-Labor-Retirement-Portfolio/Saar-Block-Impact-Asymmetry/Mykland-Zhang-HFD-ANOVA/Gali-Keeping-Up-Joneses-SDF: {:.2}", frame.suite139_live_metric),
            format!("138 Kuttner-FOMC-Surprise-Yield/Bliss-Ronn-Callable-Treasury/NSM-Latent-Liquidity-CDS-Basis/Swishchuk-Markov-Modulated-Varswap/BBPS-Collateralized-Longevity-CVA/Alexander-Cointegration-Spread/Mark-Monetary-FX-Predictability/Pelsser-Contour-Double-Barrier/Kalkbrener-Axiomatic-Allocation/Chan-Lakonishok-Trade-Package/Kristensen-Kernel-Spot-Vol/CLM-Markov-Switching-Dividend-SDF: {:.2}", frame.suite140_live_metric),
            format!("139 BBP-FedFunds-Settlement-Vol/CFT-Collateral-Damage-MBS/Mortensen-Intensity-Gamma-CDO/Castagna-Mercurio-Vanna-Volga/Picoult-Loan-Equivalent-CVA/Wright-Williams-Storage-Welfare/TPS-ESTAR-Nonlinear-FX/BMOP-Variable-Annuity-Surrender/BCDG-Cointegrated-Labor-Portfolio/CS-Order-Imbalance-Autocorr/Veraart-Jump-Part-Inference/BRZ-Exotic-Ambiguity-SDF: {:.2}", frame.suite141_live_metric),
            format!("140 Fleming-Remolona-Macro-Yield/Green-Convertible-Risk-Shifting/Bai-Wu-Fundamentals-CDS/Elliott-Siu-Chan-Regime-VolSwap/Cooper-Mello-Swap-Default/RSS-Equilibrium-Spark-Storage/Bekaert-Hodrick-FX-Predictability/Figlewski-Gao-AMM-Barrier/Lehmann-Modest-APT-Mimicking/Dufour-Engle-Duration-Impact/Lee-Hannig-Small-Jump-Test/Weil-NonExpected-Utility-SDF: {:.2}", frame.suite142_live_metric),
            format!("141 AMS-Precautionary-Reserves/HVO-Contingent-Claims-Mortgage/Pykhtin-MultiFactor-CDO/FLS-SecondOrder-Multiscale-Smile/Lipton-Sepp-Structural-Jump-CVA/Working-Supply-Of-Storage/Dumas-Shipping-Cost-Real-FX/BKR-Universal-VA-GMB-Ratchet/Wachter-Mean-Reverting-Portfolio/Keim-Madhavan-Upstairs-Leakage/Todorov-Characteristic-Jump-SV/Constantinides-Internal-Habit-SDF: {:.2}", frame.suite143_live_metric),
            format!("142 BBF-Target-Change-Yield/Vu-Bond-Call-Delay/Qiu-Yu-Endogenous-CDS-Depth/Bernard-Cui-Discrete-Varswap/Hull-White-FVA-DVA-Wedge/Borovkova-Geman-Seasonal-Spread/Flood-Rose-Virtual-FX/Carr-Protected-Barrier/Cherny-Weighted-VaR-Allocation/JKL-Trade-Frequency-Volatility/Zhang-Multiscale-RV/Labadie-Stochastic-Inflation-SDF: {:.2}", frame.suite144_live_metric),
            format!("143 DPW-Intraday-FedFunds/Constantinides-Competitive-Warrant/Gordy-ASRF-Granularity-CDO/Derman-Kani-Stochastic-Tree/Huge-Lando-Rating-Swap/Hirshleifer-Producer-Futures/Obstfeld-Rogoff-Redux-FX/TL-Participating-Bonus-Cliquet/Barberis-Parameter-Uncertainty/HLM-Block-Speed-Impact/Curci-Corsi-DST-RV/Jermann-Production-Habit-SDF: {:.2}", frame.suite145_live_metric),
            format!("144 PRT-Policy-Anticipation/Ederington-Stock-Call-Delay/Campbell-Taksler-Idio-Vol-Credit/Itkin-Carr-Power-Levy-Varswap/Litzenberger-Swap-Default-Reset/Fama-French-Metals-Inventory/Krugman-Target-Zone-FX/LLH-Moving-Barrier-Mirror/JST-Inf-Convolution-Risk/Subramanian-Jarrow-Liquidity-Discount/Mykland-Zhang-ANOVA-Vol/HST-Robust-Permanent-Income-SDF: {:.2}", frame.suite146_live_metric),
            format!("145 Clouse-Dow-Discount-Stigma/McConnell-Singh-Rational-CMO/Gibson-Synthetic-CDO-Leverage/BJN-Option-Implied-SV/Duffie-Liu-Floating-Fixed-Spread/Roll-Orange-Juice-Weather/Meese-Rogoff-OOS-FX-Disconnect/Persson-Aase-Guaranteed-Cliquet/Kim-Omberg-Nonmyopic-Allocation/Hasbrouck-VAR-Information-Share/Patton-Robust-QLIKE-MSE/Alvarez-Jermann-Solvency-SDF: {:.2}", frame.suite147_live_metric),
            format!("146 Backus-Zin-ARMA-Yield/Crabbe-Callable-Uncertainty/Rutkowski-Armstrong-CDS-FEP/CKN-Discrete-SV-Varswap/Jarrow-Turnbull-XCCS-Credit/Dempster-Hong-Spread-FFT/Svensson-Target-Zone-Drift/Hui-Time-Dependent-Barrier/Fischer-One-Sided-Moment-Risk/BHK-Net-Turnover-Impact/ASM-Random-Discrete-Sampling/Sundaresan-Habit-Smoothness-SDF: {:.2}", frame.suite148_live_metric),
            format!("147 Ho-Saunders-Dealer-Margin/Mikkelson-Forced-Conversion/Frey-McNeil-Latent-Tail-CDO/Rubinstein-Implied-Tree-Smile/Titman-Asymmetric-Swap-Choice/Dusak-Commodity-CAPM-Beta/Dornbusch-FX-Overshooting/Boyle-Schwartz-Equity-Guarantee/BSL-Strategic-Allocation/Easley-OHara-Trade-Size-Spread/BNS-Realized-Vol-Error-CLT/Mankiw-Shock-Concentration-SDF: {:.2}", frame.suite149_live_metric),
            format!("148 Ang-Piazzesi/Bergomi/Gordy/Pykhtin/Kunitomo/Gibson/Bauer/Bekaert/Kalkbrener/Obizhaeva/BNS/Merton: {:.2}", frame.suite150_live_metric),
            format!(
                "DAG recomputed: {}/{}",
                frame.dag_recomputed_trades, frame.dag_total_trades
            ),
            format!("Chart: {}", self.chart_mode.label()),
            format!("American / Hybrid: {:.4}", american),
            format!("BL / Risk Parity ERC: {:.3}/{:.3}", erc[0], erc[1]),
        ]);
        // There are six IR buckets, five credit buckets and ten telemetry
        // lines (including Tab 23).  Render all 21 rows instead of silently
        // dropping the final BL/Risk-Parity line.

        let mut right_bottom = vec![];
        right_bottom.extend(
            frame
                .blotter_rows
                .iter()
                .map(|(name, value, tag)| format!("{name:<20} {:>12.2} {tag:<10}", value)),
        );
        right_bottom.push("32 KRD/LPI/CoCo/Bergomi/CGMY/AAD live".to_string());
        right_bottom.push("33 RKHS/FMM/VV/LSV/JLT/CTD/QRH/NCO/DML live".to_string());
        right_bottom.push("34 Davidson-Levin MBS IO/PO/Duffie-Singleton RMV/MO-XVA/Sirbu-Shreve CB/PathSig/HN-DCC-GARCH/POT-GPD/RIE/PIN/GP-Aim/Brinson/IERP".to_string());
        right_bottom.push(format!(
            "35 Kalman/VECM/HJ/IFRS9/CPT/Hasbrouck/FV/Lando/LPPL/CB-Arb/Causal/Malliavin: {:.4}",
            self.kalman_rts_vecm_hj_sdf_ifrs9_cpt_hasbrouck_live_metric()
        ));
        right_bottom.push(format!("36 MF-Rates/Wildcard/TARF/Bergomi/Schönbucher/FRTB-CVA/Lookback/VTA/FLAM/ACD/HLZ/MLMC: {:.4}", self.mf_rates_wildcard_ctd_pivot_tarf_bergomi_live_metric()));
        right_bottom.push(format!(
            "37 FTPL/G2/eSSVI/CB/CoCo/MPOR/Double-Heston/Curran/Warin/Roll/Busseti/KKT: {:.4}",
            self.cochrane_ftpl_g2_twist_essvi_offshore_cb_live_metric()
        ));
        right_bottom.push(format!(
            "38 IRRBB/RFR/XCCY/BG/CoCo/SIMM/rBergomi/Spread/BESS/Dark/Risk/Diff-PCA: {:.4}",
            self.bcbs_irrbb_turfus_rfr_baran_mtm_bourgey_bg_live_metric()
        ));
        right_bottom.push(format!(
            "39 Veronesi/Lando/Corridor/Russian/Bates/Koziol/MFG/BCBS/CJP/ETF/IC/IS: {:.4}",
            self.veronesi_conv_lando_gen_gatheral_corridor_live_metric()
        ));
        right_bottom.push(format!("40 Taylor/Damodaran/VaR/LVaR/CGO/Regret/Beneish/Campisi/Heckman/Elastic/ResetCB/FSB: {:.4}", self.romer_taylor_damodaran_crp_christoffersen_var_live_metric()));
        right_bottom.push(format!("41 KRD-LSC/CMO-PAC/Asquith-CB/ASU2024/ASC470/ColVA/Hill/Bouchaud/Karnosky/DGTW/Brock/Penman: {:.4}", self.fabozzi_krd_cmo_pac_asquith_cb_asc470_colva_live_metric()));
        right_bottom.push(format!(
            "42 Cheyette/NDIRS/ZABR/QRH/CMCDS/WWR/HHW/CB/EVaR/Schur/BEKK/Quality: {:.4}",
            self.cheyette_caplet_adb_ndirs_zabr_qrh_cmcds_adi_live_metric()
        ));
        right_bottom.push(format!(
            "43 Rebonato-CMS/Leland-Toft/Calamos/RIE/Arrow-Debreu: {:.4}",
            self.rebonato_cms_leland_toft_ascot_pool_roll_rie_live_metric()
        ));
        right_bottom.push(format!("44 Tuckman-Repo/BK-FVA/DECS/MBS-IO-PO/Kyle-PIN/GP-Aim/GJR-DCC/LPPL/Spectral-Risk/Brinson-Carino/Prelec-CPT/Path-Sig: {:.4}", self.tuckman_repo_bk_fva_decs_io_po_kyle_pin_gjr_lppl_live_metric()));
        right_bottom.push(format!("45 Hagan-West-MC/CTD-Switch/AFV-CB/Kth-Default/SA-CVA/GS-Kirk/FX-VV/Napoleon/TC-FLAM/Meucci/KRR/EVA: {:.4}", self.hagan_west_ctd_switch_afv_cb_kth_default_sa_cva_live_metric()));
        right_bottom.push(format!("46 Multi-CSA-CTD/Callable-OAS/JLT-Migration/Corridor-VarSwap/LSM-Dual/Cartea-LOB-MM/Lo-MacKinlay-VR/Lopez-DSR/Roncalli-ERC/Ilmanen-VMC/Penman-ReOI/McCall: {:.4}", self.brigo_csa_ctd_callable_oas_jlt_corridor_lsm_live_metric()));
        right_bottom.push(format!("47 NSS-KRD/TIPS-Floor/RMV-RT-RFV/Sticky-LV/SIMM-CCP/Schwartz-Smith/FX-DNT/Timer/BL-Woodbury/AC-Sinh/ENet/NK: {:.4}", self.brigo_nss_krd_tips_floor_rmv_triangle_sticky_lv_live_metric()));
        right_bottom.push(format!("48 Tension-Curve/Duffie-Lando/PAC-CMO/FM-Shanken/aSVI/BGK-Barrier/Cross-Impact/Karnosky/Merton/CV/Ohlson/Revolve: {:.4}", self.hagan_west_tension_pac_cmo_fama_mac_beth_asvi_bgk_live_metric()));
        right_bottom.push(format!("49 XCCY-MtM/Spec-Pool/Marshall-Olkin/VIX-VVIX/WWR-CVA/Gibson-Schwartz/FX-FVA/Chooser/FLAM/ES-Euler/SURE/Habit: {:.4}", self.brigo_xccy_mtm_spec_pool_marshall_olkin_vix_vvix_live_metric()));
        right_bottom.push(format!("50 OIS-Fallback/FRN/CDS-Swaption/Bergomi-2F/SA-CCR/Spark-Spread/PRDC/Geske/Alpha-Decay/ENB/VECM/Bansal-Yaron: {:.4}", self.brigo_ois_fallback_collared_frn_cds_fep_spark_prdc_live_metric()));
        right_bottom.push(format!("51 CMS-Rep/Spec-Repo/CDS-Upfront/SSR-Tanaka/SA-CCR-KVA/Crack/PRDC-Cap/ESO/Spinu-ERC/CVaR/PLS-Krylov/FOMC: {:.4}", self.andersen_cms_special_repo_cds_upfront_ssr_kva_crack_live_metric()));
        right_bottom.push(format!("52 Step-OIS-Turn/CB-SoftCall/CDX-Skew/VarSwap-Trunc/FVA-Overlap/Working-Storage/FX-Fly/Lookback/Ledoit-Wolf/Almgren-CARA/ESTAR/ACM-CP: {:.4}", self.darbyshire_step_ois_cb_soft_call_cdx_skew_malz_fly_live_metric()));
        right_bottom.push(format!("53 Tenor-Basis/MSR-Recap/CDO-BaseCorr/Fwd-Smile/CSA-MTA/Gas-Swing/FX-KIKO/Stulz-Rainbow/Jagannathan-Ma/Obizhaeva-Wang/Newey-West/Gabaix-Disaster: {:.4}", self.henrard_tenor_basis_msr_recapture_cdo_base_corr_kiko_live_metric()));
        right_bottom.push(format!("54 Diff-Swap/Muni-YTW/Step-Up-Bond/BKM-SKEW/Break-CVA/Power-Skew/FX-Fader/Extendible/Kan-Zhou/Sharpe-RBSA/DM-HLN/Laubach-r*: {:.4}", self.brigo_diff_swap_callable_muni_bkm_skew_break_cva_live_metric()));
        right_bottom.push(format!("55 SOFR-Fut/Hayre-MBS/CDX-Opt/Dupire-LV/SIMM-MVA/RSS-Stockout/CIP-Basis/Carr-Chou/Pastor-Stambaugh/Treynor-Black/Engle-Granger/Epstein-Zin: {:.4}", self.andersen_sofr_fut_hayre_mbs_pedersen_cdx_dupire_lv_live_metric()));
        right_bottom.push(format!("56 PCA-Fly/TF-CB/Double-t-CDO/Lee-Wings/CDS-Contagion/Schwartz-OU/FX-DCD/Passport/GRS-FTest/Sqrt-Impact/BNS-HAR-CJ/LL-cay: {:.4}", self.litterman_scheinkman_pca_fly_tf_split_cb_double_t_cdo_lee_wings_live_metric()));
        right_bottom.push(format!("57 Piterbarg-Opt/Tuckman-Roll/Merton-KMV/Bartlett-SABR/Pykhtin-MPoR/Deng-FTR/FX-Digital/Conze-LB/Hot-Spots-ES/Frazzini-BAB/PT-Test/Lucas-MP: {:.4}", self.piterbarg_collateral_opt_tuckman_rolldown_merton_kmv_bartlett_sabr_live_metric()));
        right_bottom.push(format!("58 GSW-Svensson/MBS-ESF/Vasicek-IRB-GA/Carr-Wu-Vol/Marginal-CVA/Working-Storage/FX-Fwd-Extra/Exch-on-Exch/HLZ-FDR/HS-Kyle/GARCH-Kurt/CS-CAPE: {:.4}", self.gsw_svensson_curve_fabozzi_mbs_esf_vasicek_gordy_irb_carr_wu_vol_live_metric()));
        right_bottom.push(format!("59 Kim-Wright-Shadow/Brennan-Schwartz-CB/Duffie-RMV/Fukasawa-Gamma/Burgard-Kjaer-FVA/CD-Spark/FX-TARF/BGK-Lookback/Novy-Marx-FF5/Acerbi-SRM/Corsi-HAR-RV/BLL-News-Noise: {:.4}", self.kim_wright_shadow_brennan_schwartz_cb_duffie_singleton_rmv_fukasawa_gamma_live_metric()));
        right_bottom.push(format!("60 JPS-Unspanned-Macro/Kalotay-Refunding/Hull-White-NtD/Derman-Sticky/HW-WWR-CVA/GS-Samuelson/Reiner-Quanto-FX/TW-Asian/AMP-VME/GP-Aim/Bai-Ng-ICp2/BGG-Accelerator: {:.4}", self.jps_unspanned_macro_kalotay_refunding_hull_white_ntd_derman_sticky_live_metric()));
        right_bottom.push(format!("61 Lyashenko-FMM-Caplet/Tuckman-CPI-Seasonality/Brigo-Alfonsi-CIR/Fouque-SV/Gregory-FtD/Eydeland-VPP/Wystup-Corridor/RR-Barrier/LNS-GLS-R2/Bellini-Expectile/BNS-Quarticity/Kiyotaki-Moore: {:.4}", self.lyashenko_fmm_caplet_tuckman_cpi_seasonality_brigo_alfonsi_cir_fouque_sv_live_metric()));
        right_bottom.push(format!("62 JSZ-Canonical-GDTSM/Tsiveriotis-Fernandes-CB/Laurent-Gregory-CDO/Broadie-Jain-VarSwap/Albanese-SA-CCR-KVA/RSS-Storage/DTV-CIP/Wilmott-Cliquet/BSV-PPP/Ahmadi-Javid-EVaR/Engle-Kroner-BEKK/Gabaix-Disaster: {:.4}", self.jsz_canonical_gdtsm_tsiveriotis_fernandes_cb_laurent_gregory_cdo_broadie_jain_varswap_live_metric()));
        right_bottom.push(format!("63 Bianchetti-Two-Curve-Quanto/BDT-Callable/Schonbucher-Swaption/Bates-SVJ/Brigo-Pallavicini-CCP/DMT-Crack/Piterbarg-PRDC/BGK-Barrier/Connor-Korajczyk-APT/AFS-Impact/Hamilton-MS/Bansal-Yaron: {:.4}", self.bianchetti_two_curve_quanto_bdt_callable_bond_schonbucher_cds_swaption_bates_svj_live_metric()));
        right_bottom.push(format!("64 Andersen-Piterbarg-CMS-Spread/Fabozzi-Z-Bond/Duffie-Garleanu-CDO/Carr-Lee-VolSwap/Green-LR-KVA/Cortazar-Schwartz-3F/Fujii-XCCS/Pechtl-Haug-TimeSwitch/Boudt-CF-MVaR/Rockafellar-Quadrangle/Hasbrouck-IS/He-Krishnamurthy: {:.4}", self.andersen_piterbarg_cms_spread_fabozzi_z_bond_cmo_duffie_garleanu_affine_cdo_carr_lee_live_metric()));
        right_bottom.push(format!("65 Piterbarg-CTD-Collateral/Tuckman-Make-Whole/Brigo-Morini-CMCDS/Hagan-Shifted-SABR/Green-Kenyon-TVA/Eydeland-Interconnector/Wystup-Clark-Strangle/Kunitomo-Ikeda-Barrier/CLMX-Var/Kyle-Lambda/Hansen-Lunde-RV/Goldstein-Pauzner: {:.4}", self.piterbarg_ctd_collateral_tuckman_make_whole_bond_brigo_morini_cmcds_hagan_shifted_sabr_live_metric()));
        right_bottom.push(format!("66 Mercurio-FVA-Swap/Ingersoll-CB/Hull-White-Implied-Copula/Gatheral-Jacquier-SVI-JW/Burgard-Kjaer-XVA/Benth-HDD-CDD/Baba-Packer-FX-Basis/Conze-Viswanathan-Lookback/He-Litterman-BL/GHS-IS-CVaR/Engle-Granger-Johansen/Gabaix-Disasters: {:.4}", self.mercurio_fva_multi_curve_swap_ingersoll_contingent_call_cb_hull_white_implied_copula_cdo_gatheral_jacquier_svi_jw_live_metric()));
        right_bottom.push(format!("67 Ametrano-Bianchetti-Tenor-Basis/Fabozzi-Hayre-IO-PO/Hull-Brigo-WWR-CDS/Bossens-Vanna-Volga-Barrier/Gregory-SIMM-MVA/Carmona-Clean-Dark-Spread/Reiner-Haug-Quanto/Hart-Ross-Soft-Barrier/Pastor-Stambaugh-Alpha/Obizhaeva-Wang-LOB/DMW-HLN/Piazzesi-Schneider: {:.4}", self.ametrano_bianchetti_tenor_basis_fabozzi_hayre_io_po_strip_hull_brigo_wwr_cds_bossens_vanna_volga_barrier_live_metric()));
        right_bottom.push(format!("68 Smith-Wilson-UFR/Kalotay-Williams-Fabozzi/Schonbucher-Clayton-CDO/Buehler-Variance-Curve/Pykhtin-Rosen-Marginal-CVA/Hilliard-Reis-Futures/Gabaix-Maggiori-FX/Cheuk-Vorst-Shout/Grossman-Zhou-Kelly/GLS-Tasche-RAROC/Andrews-Ploberger/Jermann-Quadrini: {:.4}", self.smith_wilson_ufr_kalotay_williams_fabozzi_callable_schonbucher_clayton_cdo_buehler_variance_curve_live_metric()));
        right_bottom.push(format!("69 McCulloch-Tax-Curve/Andersen-Buffum-CB/OKane-Recovery-Lock/Derman-Kani-Tree/Kenyon-Green-LVA/Boogert-de-Jong-Gas/Garman-Kohlhagen-BAW/Hui-Haug-Binary/Kan-Robotti-HJ/Cartea-Jaimungal-OF/Ait-Sahalia-Jacod/Wachter-Disaster: {:.4}", self.mcculloch_tax_curve_andersen_buffum_cb_okane_recovery_lock_cds_derman_kani_implied_tree_live_metric()));
        right_bottom.push(format!("70 Hagan-West-Monotone-Convex/Fabozzi-Effective-Duration-OAS/Frye-Altman-LGD/Gatheral-Jacquier-SVI/Gregory-Brigo-BCVA/Brennan-Schwartz-Mine/Wystup-FX-Fader/Broadie-Detemple-Cap/Meucci-Entropy/Cont-Deguest-Scandolo/Pesaran-Shin-Smith/CEE-NK: {:.4}", self.hagan_west_monotone_convex_fabozzi_effective_duration_oas_frye_altman_downturn_lgd_gatheral_jacquier_svi_arbitrage_live_metric()));
        right_bottom.push(format!("71 Mercurio-Russo-IBOR-OIS-Basis/Jarrow-Yildirim-YoY-Inflation/Duffie-Lando-CDS/Bayer-Friz-Gatheral-Skew/Andersen-Pykhtin-Sokol-MPoR/Bjerksund-Stensland-Crack/Carr-Chou-PCS/Chesney-Jeanblanc-Yor-Parisian/DeMiguel-Brodie-Norm/Gueant-Lehalle-Tapia-MM/Hansen-White-SPA/Brunnermeier-Sannikov-Paradox: {:.4}", self.mercurio_russo_ibor_ois_basis_jarrow_yildirim_yoy_inflation_duffie_lando_hybrid_cds_bayer_friz_gatheral_rough_skew_live_metric()));
        right_bottom.push(format!("72 Filipovic-Larsson-Trolle-LRTSM/Duffie-Krishnamurthy-Repo/Duffie-Saita-Wang-Default/Carr-Madan-Neuberger-LogContract/Hull-White-Burgard-Kjaer-FVA/Casassus-Collin-Dufresne-CY/Lustig-Roussanov-Verdelhan-FX/Carr-Lee-Corridor-VarSwap/Garlappi-Uppal-Wang-MultiPrior/McNeil-Frey-EVT-GARCH/Patton-SJC-Copula/Pastor-Veronesi-Political: {:.4}", self.filipovic_larsson_trolle_linear_rational_duffie_krishnamurthy_special_repo_duffie_saita_wang_stochastic_default_carr_madan_neuberger_log_contract_live_metric()));
        right_bottom.push(format!("73 Lyashenko-Mercurio-RFR/Pennacchi-Sundaresan-CoCo/Pedersen-Brigo-CDX-FEP/Broadie-Jain-Sepp-SVJ-VolSwap/Brigo-Capponi-Pallavicini-WWR/Routledge-Seppi-Spatt-Storage/Piterbarg-PRDC-Hybrid/Broadie-Glasserman-Kou-Barrier/Brandt-Santa-Clara-Valkanov-PPP/Gatheral-Schied-Slynko-Impact/Corsi-BPQ-HARQ/Lettau-Ludvigson-CAY: {:.4}", self.lyashenko_mercurio_rfr_in_arrears_pennacchi_sundaresan_coco_at1_pedersen_brigo_cds_index_fep_broadie_jain_sepp_svj_volswap_live_metric()));
        right_bottom.push(format!("74 Cieslak-Povala-Cycle/Gabaix-Krishnamurthy-Vigneron-MBS/Errais-Giesecke-Goldberg-Hawkes/Martin-Bondarenko-SVIX/Crepey-Bichuch-Capponi-BSDE/Trolle-Schwartz-USV/Ivashina-Scharfstein-Stein-CIP/Wilmott-Windcliff-Cliquet/Ledoit-Wolf-Nonlinear-Shrinkage/Adrian-Brunnermeier-CoVaR/Bollerslev-Tauchen-Zhou-VRP/Campbell-Vuolteenaho-Beta: {:.4}", self.cieslak_povala_trend_inflation_cycle_gabaix_krishnamurthy_vigneron_mbs_oas_errais_giesecke_goldberg_hawkes_credit_martin_bondarenko_svix_lower_bound_live_metric()));
        right_bottom.push(format!("75 Bianchetti-Mercurio-FRA-Quanto/Acharya-Amihud-Bharath-Liq/Brigo-Alfonsi-SSRD-CDS/Fukasawa-Skew-VarSwap/Andersen-Duffie-Song-FVA/Pirrong-Inventory-Spread/Lipton-Castagna-FX-DNT/Linetsky-Step-Barrier/Koijen-Yogo-Demand-System/Kyle-Obizhaeva-Invariance/Gu-Kelly-Xiu-OOS-R2/Drechsler-Savov-Schnabl-Deposit: {:.4}", self.bianchetti_mercurio_multi_curve_fra_quanto_acharya_amihud_bharath_liquidity_stress_brigo_alfonsi_correlated_cir_cds_fukasawa_asymptotic_skew_varswap_live_metric()));
        right_bottom.push(format!("76 Hanson-Stein-Duration/Fleckenstein-Longstaff-Lustig-TIPS/Collin-Dufresne-Goldstein-Yang-CDO/Todorov-Spot-Vol/Albanese-Caenazzo-Crepey-KVA/Acharya-Lochstoer-Ramadorai-Hedging/Brunnermeier-Nagel-Pedersen-FX/Broadie-Yamamoto-FGT-Asian/Kelly-Pruitt-Su-IPCA/Brownlees-Engle-SRISK/ABDL-ARFIMA-RV/Farhi-Gabaix-Disaster-FX: {:.4}", self.hanson_stein_greenwood_vayanos_duration_supply_fleckenstein_longstaff_lustig_tips_puzzle_collin_dufresne_goldstein_yang_super_senior_cdo_todorov_option_spot_volatility_live_metric()));
        right_bottom.push(format!("77 Klingler-Syrstad-SOFR-Spike/Longstaff-Mithal-Neis-CDS-Bond/Pan-Singleton-Sovereign-CDS/Medvedev-Scaillet-Short-Smile/Duffie-Zhu-CCP-Netting/Gorton-Hayashi-Rouwenhorst-Inventory/Della-Corte-Ramadorai-Sarno-FX-VRP/Pelsser-Laplace-Double-Barrier/Moreira-Muir-Vol-Managed/Budish-Cramton-Shim-FBA/AMZ-Two-Scales-RV/Gertler-Karadi-QE: {:.4}", self.klingler_syrstad_sofr_repo_spike_longstaff_mithal_neis_cds_bond_basis_pan_singleton_sovereign_cds_medvedev_scaillet_short_maturity_smile_live_metric()));
        right_bottom.push(format!("78 Bauer-Rudebusch-QE/Boyarchenko-Fuster-Lucca-MBS-OAS/Azizpour-Giesecke-Schwenkler-Clustering/Bollerslev-Todorov-Jump-Fear/Ghamami-Glasserman-Clearing-MVA/Szymanowska-de-Roon-Nijman-Commodity/Menkhoff-Sarno-Schmeling-Schrimpf-FX-Vol/Milevsky-Posner-Reciprocal-Gamma-Asian/Kozak-Nagel-Santosh-SDF-Shrinkage/APPR-Systemic-SES/BNHLS-Realized-Kernel/Brunnermeier-Pedersen-Margin-Spiral: {:.4}", self.bauer_rudebusch_qe_signaling_boyarchenko_fuster_lucca_mbs_oas_azizpour_giesecke_schwenkler_default_clustering_bollerslev_todorov_jump_fear_live_metric()));
        right_bottom.push(format!("79 Gurkaynak-Sack-Swanson-FOMC/Bao-Pan-Wang-Bond-Illiquidity/CDGM-Credit-Determinants/Andersen-Fusari-Todorov-Left-Tail/Capponi-Cheng-CCP-Margin/Kang-Rouwenhorst-Tang-Two-Premiums/LRV-Dollar-Carry/Geman-Yor-Bessel-Asian/Tu-Zhou-Markowitz-Talmud/Biais-Foucault-Moinas-Fast-Trading/COP-UHF-Preaveraged-Jumps/Gabaix-Granular-Residual: {:.4}", self.gurkaynak_sack_swanson_fomc_path_bao_pan_wang_bond_illiquidity_collin_dufresne_goldstein_martin_credit_determinants_andersen_fusari_todorov_left_tail_live_metric()));
        right_bottom.push(format!("80 Nakamura-Steinsson-FOMC-Info/Dick-Nielsen-Feldhutter-Lando-Illiquidity/Berndt-Duffie-Credit-Premia/Christoffersen-Heston-Jacobs-Variance-Kernel/Brigo-Francischello-Pallavicini-Closeout-XVA/Boons-Prado-Basis-Momentum/Colacito-Croce-Gavazzoni-Ready-Recursive-FX/Fusai-Meucci-Erlang-Asian/Freyberger-Neuhierl-Weber-Characteristics/Kelly-Jiang-Tail-Risk/JLMPV-Preaveraging/Adrian-Etula-Muir-Broker-Dealer-SDF: {:.4}", self.nakamura_steinsson_fomc_info_dick_nielsen_feldhutter_lando_illiquidity_berndt_duffie_credit_premia_christoffersen_heston_jacobs_variance_kernel_live_metric()));
        right_bottom.push(format!("81 Wright-Inflation-Uncertainty/DAmico-Fan-Kitsul-TIPS-Liquidity/Culp-Nozawa-Veronesi-Pseudo-Firm/Bollerslev-Todorov-Xu-Tail-Predictability/Piterbarg-Lou-Multicurrency-CSA-CTD/Basak-Pavlova-Commodity-Financialization/Mueller-Tahbaz-Salehi-Vedolin-FOMC-FX/Kou-Wang-Jump-First-Passage-Barrier/Ao-Li-Zheng-MAXSER-Portfolio/Menkveld-Multi-Venue-HFT/Patton-Sheppard-Realized-Semivariance/BKSY-Macro-Volatility-LRR: {:.4}", self.wright_inflation_uncertainty_damico_fan_kitsul_tips_liquidity_culp_nozawa_veronesi_pseudo_firm_bollerslev_todorov_xu_tail_predictability_live_metric()));
        right_bottom.push(format!("82 Duffie-Singleton-Swap-Spread/Chen-Lesmond-Wei-LOT-Illiquidity/GLSS-Default-Regime/Drechsler-Yaron-Uncertainty-Jump-VRP/Glasserman-Yang-Entropy-WWR-CVA/Hamilton-Wu-Affine-Commodity-Premia/Hassan-Country-Size-Currency-Safety/Linetsky-Whittaker-Spectral-Asian/Barillas-Shanken-Factor-Squared-Sharpe/Giglio-Kelly-Pruitt-Systemic-PQR/Mancini-Threshold-Realized-Variance/Constantinides-Duffie-Heterogeneous-SDF: {:.4}", self.duffie_singleton_swap_spread_chen_lesmond_wei_lot_illiquidity_giesecke_longstaff_schaefer_strebulaev_default_regime_drechsler_yaron_uncertainty_jump_vrp_live_metric()));
        right_bottom.push(format!("83 Bikbov-Chernov-Macro-Yield/KVJ-Treasury-Convenience/BKS-Credit-Equity/Pan-Implicit-Jump-Fear-VRP/Bo-Capponi-Contagion-BCVA/Singleton-Commodity-Investor-Flows/Verdelhan-Habit-FX-Premium/Davydov-Linetsky-CEV-Barrier/DeMiguel-Garlappi-Uppal-Naive-1N/Engle-Manganelli-Asymmetric-CAViaR/BNGJPS-Multipower-Variation-CLT/Kogan-Papanikolaou-IST-Shock-SDF: {:.4}", self.bikbov_chernov_macro_yield_krishnamurthy_vissing_jorgensen_treasury_convenience_bhamra_kuehn_strebulaev_credit_equity_pan_implicit_jump_fear_vrp_live_metric()));
        right_bottom.push(format!("84 Ang-Piazzesi-Macro-VAR/He-Kelly-Manela-Intermediary-Bond/Hackbarth-Miao-Morellec-Regime-Credit/Bates-Two-Factor-Crash-Skew/Cont-Minca-CDS-Network-XVA/Henderson-Pearson-Wang-CLN-Hedging/Maggiori-Financial-Fragility-FX/Kou-Petrella-Laplace-Lookback/Britten-Jones-Tangency-OLS/Back-Baruch-Glosten-Kyle/Andersen-Dobrev-Schaumburg-MedRV/Barro-Rietz-Rare-Disaster-SDF: {:.4}", self.ang_piazzesi_macro_var_he_kelly_manela_intermediary_bond_hackbarth_miao_morellec_regime_credit_bates_two_factor_crash_skew_live_metric()));
        right_bottom.push(format!("85 Ludvigson-Ng-Macro-PCA-Bond/GSW-TIPS-Breakeven/Eom-Helwege-Huang-Structural-Spread/Bakshi-Cao-Chen-SVSI-J-Smile/Crepey-Sabbagh-Song-Capital-XVA/Gorton-Rouwenhorst-Commodity-Rebalancing/BEKR-Peso-Carry/BCI-Large-Deviations-Barrier/Jorion-Bayes-Stein-Shrinkage/Artzner-Delbaen-Kusuoka-Coherent-Risk/Corsi-Pirino-Reno-Threshold-Bipower-HAR/Gomes-Kogan-Zhang-Production-SDF: {:.4}", self.ludvigson_ng_macro_pca_bond_gurkaynak_sack_wright_tips_breakeven_eom_helwege_huang_structural_spread_bakshi_cao_chen_svj_rate_smile_live_metric()));
        right_bottom.push(format!("86 Dai-Singleton-Yang-Regime-Yield/BDD-Bond-Liquidity/CCDG-Habit-Credit-Puzzle/Neuberger-Realized-Skewness/Glasserman-Young-Network-Contagion-XVA/Deaton-Laroque-Competitive-Storage/Colacito-Croce-Long-Run-FX/Linetsky-Spectral-Lookback/Giglio-Xiu-Three-Pass-PCA/PSS-General-LOB-Execution/Bandi-Russell-Microstructure-Sampling/Ai-Kiku-Growth-To-Value-SDF: {:.4}", self.dai_singleton_yang_regime_term_structure_bongaerts_de_jong_driessen_bond_liquidity_chen_collin_dufresne_goldstein_habit_credit_neuberger_realized_skewness_swap_live_metric()));
        right_bottom.push(format!("87 Froot-Survey-EH-Slope/DQVO-Competing-Risks-MBS/EJO-CDS-Determinants/Bondarenko-Price-Weighted-Variance/AOTS-Network-Phase-Transition-XVA/Hong-Yogo-Commodity-Open-Interest/RRW-Commodity-Importer-Exporter-FX/FAS-Wiener-Hopf-Discrete-Barrier/MMR-Alpha-Ambiguity-Portfolio/Cherny-Madan-MINMAXVAR-Acceptability/ZMA-Two-Scales-Realized-Variance/Kaltenbrunner-Lochstoer-Production-LRR: {:.4}", self.froot_survey_expectations_hypothesis_deng_quigley_van_order_mbs_hazard_ericsson_jacobs_oviedo_cds_determinants_bondarenko_price_weighted_variance_live_metric()));
        right_bottom.push(format!("88 BDFS-Central-Tendency-Yield/Campbell-Cocco-Mortgage-Choice/CDMW-Option-Skew-Credit/AKM-VarSwap-Term-Structure/EGJ-Cross-Holdings-Cascade-XVA/BCSS-Futures-Mean-Reversion/Jurek-Crash-Neutral-FX-Carry/Gerber-Shiu-Discounted-Penalty-Lookback/Chamberlain-Rothschild-Factor-Bound/Schied-Schoneborn-CARA-Liquidation/Podolskij-Vetter-Modulated-Bipower/Croce-Long-Run-Productivity-SDF: {:.4}", self.balduzzi_das_foresi_sundaram_central_tendency_campbell_cocco_mortgage_choice_cremers_driessen_maenhout_option_credit_ait_sahalia_karaman_mancini_varswap_term_live_metric()));
        right_bottom.push(format!("89 BCM-New-Keynesian-Yield/Stanton-MBS-Burnout/FJS-Crisis-Bond-Illiquidity/Santa-Clara-Yan-Jump-RP/DSV-CCP-Collateral-Demand/Pindyck-Inventory-Convenience/Engel-FX-Level-Reversal/Peskir-Maximum-Process-Lookback/Pastor-Stambaugh-Mispricing/Follmer-Knispel-Entropic-Risk/ASX-High-Frequency-PCA/GPY-Embodied-Technology-SDF: {:.4}", self.bekaert_cho_moreno_new_keynesian_yield_stanton_heterogeneous_mbs_burnout_friewald_jankowitsch_subrahmanyam_bond_illiquidity_santa_clara_yan_jump_intensity_rp_live_metric()));
        right_bottom.push(format!("90 Duffee-Hidden-Factor-Yield/Longstaff-Callable-Treasury/CJS-Catastrophe-Tranche/DBG-Forward-Variance-Claim/GP-Margin-CAPM-Basis/LR-Extraction-Backwardation/BFT-Affine-FX-Anomaly/CJM-Early-Exercise-Premium/Lettau-Pelger-RP-PCA/Gatheral-Power-Law-Impact/Mykland-Zhang-Block-Vol/Papanikolaou-Two-Sector-IST-SDF: {:.4}", self.duffee_hidden_factor_term_premium_longstaff_callable_treasury_puzzle_coval_jurek_stafford_catastrophe_tranche_dew_becker_giglio_forward_variance_claim_live_metric()));
        right_bottom.push(format!("91 ADG-Quadratic-Term-Structure/Dunn-McConnell-GNMA-MBS/Feldhutter-Schaefer-Credit-Myth/Carr-Wu-Short-Maturity-Tail/Brunnermeier-Oehmke-Rat-Race-XVA/CKT-Exhaustible-Resource/Bansal-Dahlquist-State-UIP/BDZ-Extreme-Bridge-Barrier/Liu-Loewenstein-No-Trade-Zone/Aumann-Serrano-Riskiness-Index/Lee-Mykland-Jump-Test/Berk-Green-Naik-Growth-SDF: {:.4}", self.ahn_dittmar_gallant_quadratic_term_structure_dunn_mcconnell_gnma_mbs_prepayment_feldhutter_schaefer_credit_spread_myth_carr_wu_short_maturity_smile_tail_live_metric()));
        right_bottom.push(format!("92 Bauer-Hamilton-Robust-Bond-Premia/Lou-Yan-Zhang-Treasury-Auction/Giesecke-Incomplete-Info-CDO/Todorov-Jump-VRP/Johannes-Sundaresan-Collateral-Swap/Hirshleifer-Residual-Risk-Futures/Engel-Short-Long-Real-FX/Broadie-Detemple-Multi-Asset-American/DMRS-Characteristic-Hedged-Factors/Brunnermeier-Pedersen-Predatory-Trading/BLT-Continuous-Jump-Beta/GKP-Displacement-Risk-SDF: {:.4}", self.bauer_hamilton_robust_bond_premia_lou_yan_zhang_treasury_auction_concession_giesecke_incomplete_info_cdo_todorov_jump_variance_risk_premium_live_metric()));
        right_bottom.push(format!("93 CEM-Survey-Term-Structure/CDL-Macro-Prepayment-MBS/BCDGH-Fragile-Beliefs-Credit/Buraschi-Jackwerth-Smile-Spanning/BHH-Margin-Incentive-XVA/KLY-Investment-Constraint-Oil/Jorda-Taylor-FEER-FX-Carry/Gobet-Killed-Diffusion-Barrier/Balduzzi-Lynch-Predictability-TC/Foster-Hart-Operational-Riskiness/Kalnina-Linton-Endogenous-TSRV/BLB-Labor-Hiring-Q-SDF: {:.4}", self.crump_eusepi_moench_survey_term_structure_chernov_dunn_longstaff_macro_prepayment_mbs_benzoni_collin_dufresne_goldstein_helwege_fragile_beliefs_buraschi_jackwerth_option_smile_spanning_live_metric()));
        right_bottom.push(format!("94 AACMY-Real-Nominal-Yield/Stein-Backdoor-Convertible/Mortensen-Affine-CDO/FJPO-Downside-VRP/AGL-Dealer-CDS-XVA/Ready-Oil-Demand-Supply/Hassan-Mano-Multi-Currency-Carry/WFV-Jump-Cliquet/DMNU-Characteristic-Netting/FHR-News-Speed-Execution/ABM-RV-Forecast-Correction/ACL-Intangible-Capital-SDF: {:.4}", self.abrahams_adrian_crump_moench_yu_real_nominal_yield_stein_backdoor_equity_convertible_mortensen_correlated_affine_cdo_feunou_jahan_parvar_okou_downside_vrp_live_metric()));
        right_bottom.push(format!("95 Bansal-Shaliastovich-Bond-Uncertainty/Kang-Pflueger-Corporate-Inflation/Oehmke-Zawadowski-CDS-Anatomy/GPP-Demand-Option-Skew/Brigo-Chourdakis-CDS-Vol-WWR/Gospodinov-Ng-CY-Inflation/LSV-Term-FX-Carry/Geman-Yor-Double-Barrier/Stambaugh-Predictive-Allocation/NPS-Asymmetric-Robust-VaR/AFX-QMLE-Covariance/Eisfeldt-Papanikolaou-Org-Capital-SDF: {:.4}", self.bansal_shaliastovich_bond_uncertainty_kang_pflueger_corporate_inflation_oehmke_zawadowski_cds_anatomy_garleanu_pedersen_poteshman_demand_option_live_metric()));
        right_bottom.push(format!("96 Boenkost-Schmidt-XCCY-Basis/Ammann-Kind-Wilde-Convertible/ASB-Recursive-CDO/Bekaert-Hoerova-VIX-VRP/PPB-Nonlinear-Funding-XVA/Geman-Ohana-Scarcity-Vol/Evans-Lyons-FX-Order-Flow/CEG-Static-Barrier-Hedge/AFP-Quality-Minus-Junk/CKS-LOB-OFI-Impact/Todorov-Tauchen-Activity-Signature/Lin-Palazzo-Yang-Capital-Age-SDF: {:.4}", self.boenkost_schmidt_xccy_basis_ammann_kind_wilde_convertible_andersen_sidenius_basu_recursive_cdo_bekaert_hoerova_vix_variance_premium_live_metric()));
        right_bottom.push(format!("97 Fontaine-Garcia-Bond-Liquidity/Kitsul-Wright-Inflation-Density/HPW-CDS-Rating-Basis/Cont-da-Fonseca-Implied-Surface/Fujii-Takahashi-Asymmetric-CVA/BGR-Commodity-3Factor/CDP-FX-Carry-Regime/Avellaneda-Paras-BSB-UVM/Stambaugh-Yuan-Mispricing/HJM-Algo-Liquidity-Spread/Jacod-Todorov-Cojump-Test/CKNS-Fiscal-Uncertainty-SDF: {:.4}", self.fontaine_garcia_bond_liquidity_kitsul_wright_inflation_density_hull_predescu_white_cds_rating_basis_cont_da_fonseca_implied_surface_live_metric()));
        right_bottom.push(format!("98 Hu-Pan-Wang-Treasury-Noise/He-Milbradt-Bond-Liquidity/Cousin-Laurent-Local-CDO/GJR-Rough-Vol-Scaling/EKPQ-Nonlinear-BSDE-XVA/Geman-Nguyen-Soybean-Scarcity/Bakshi-Panayotov-FX-Carry/Vecer-Tradable-Asian-PDE/CDT-Analytic-Min-Variance/BHR-HFT-Price-Discovery/CPV-Preaveraged-HY-Cov/KSW-Labor-Search-CAPM: {:.4}", self.hu_pan_wang_treasury_noise_he_milbradt_endogenous_bond_liquidity_cousin_laurent_local_intensity_cdo_gatheral_jaisson_rosenbaum_rough_vol_live_metric()));
        right_bottom.push(format!("99 HTV-Macro-Term-Structure/Schwartz-Torous-PH-MBS/DPS-Sovereign-Restructuring/DFW-Implied-Vol-Function/CAF-American-MC-CVA/Sorensen-Seasonal-Ag-Futures/DCRS-Global-Imbalance-FX/Boyle-Lau-Barrier-Lattice/Pastor-Asset-Pricing-Prior/Goh-Sim-Tractable-DRO/ASM-TSRV-QV-Forecast/GKY-Durable-Output-SDF: {:.4}", self.hordahl_tristani_vestin_macro_yield_schwartz_torous_proportional_hazards_mbs_duffie_pedersen_singleton_sovereign_spread_dumas_fleming_whaley_implied_vol_function_live_metric()));
        right_bottom.push(format!("100 Filipovic-Trolle-Interbank-Risk/Korkeamaki-Moore-Convertible-Call/KSW-NIG-Copula-CDO/ELW-2Factor-VarSwap-Term/Cherubini-CCDS-Copula-CVA/Fama-French-Storage-Basis/CRS-Business-Cycle-FX/Howison-Steinberg-MAE-Barrier/HXZ-Investment-Q-Factor/FKK-Dynamic-LOB-Resiliency/Corsi-Reno-LHAR-CJ/BLV-Brand-Capital-SDF: {:.4}", self.filipovic_trolle_interbank_risk_korkeamaki_moore_convertible_call_kalemanova_schmid_werner_nig_cdo_egloff_leippold_wu_varswap_term_live_metric()));
        right_bottom.push(format!("101 DRA-Macro-Yield-Curve/KKME-Two-State-Mortgage/Augustin-Sovereign-CDS-Slope/Foresi-Wu-Crashophobia-Smirk/Rosen-Saunders-Copula-WWR-CVA/CLT-Commodity-Network-Spread/MRW-FX-Illiquidity-Carry/Kruse-Noegel-Heston-Cliquet/BDDM-Sparse-L1-Markowitz/ZKR-SDP-Worst-Case-VaR/BCL-Outlyingness-Weighted-Cov/Garlappi-Song-Utilization-SDF: {:.4}", self.diebold_rudebusch_aruoba_macro_yield_kau_keenan_muller_epperson_mortgage_augustin_sovereign_cds_slope_foresi_wu_crashophobia_smirk_live_metric()));
        right_bottom.push(format!("104 Corradin-Maddaloni-Special-Repo/Brennan-Kraus-Signaling-CB/CJL-Markovian-Contagion-CDO/KMKV-Affine-Variance-Option/Morini-Prampolini-Risky-Funding/Bessembinder-Chan-Futures-Prem/Itskhoki-Mukhin-FX-Disconnect/Gobet-Menozzi-Boundary-Shift/DHS-Behavioral-PEAD-FIN/GPR-Dynamic-Limit-Order-Book/FLM-POET-Factor-Covariance/LVN-Housing-Collateral-SDF: {:.4}", self.corradin_maddaloni_special_repo_scarcity_brennan_kraus_volatility_signaling_convertible_cousin_jeanblanc_laurent_markovian_contagion_cdo_kallsen_muhle_karbe_voss_affine_variance_option_live_metric()));
        right_bottom.push(format!("105 Rudebusch-Wu-Macro-Taylor-Yield/Duarte-Mortgage-Convexity-Vol/BDDF-Corporate-CDS-Premia/ALV-Malliavin-Short-Time-Skew/Duffie-Huang-Asymmetric-Swap/BKMB-Non-Gaussian-OU-Power/MNS-Currency-Capital-Alloc/DGR-Markov-Modulated-Cliquet/Chopra-Ziemba-MV-Sensitivity/Basak-Shapiro-VaR-Risk-Shifting/CKP-Pre-Averaging-Realized-Cov/Gourio-Disaster-Cycle-SDF: {:.4}", self.rudebusch_wu_macro_taylor_yield_curve_duarte_mortgage_convexity_hedging_vol_berndt_douglas_duffie_ferguson_cds_risk_premium_alos_leon_vives_short_time_mallavin_skew_live_metric()));
        right_bottom.push(format!("106 Eisenschmidt-Tapking-Interbank-Basis/King-Mauer-Callable-Refunding/DEHS-Frailty-Correlated-Default/Cont-Kokholm-Levy-VarSwap/DQS-Defaultable-Game-BSDE/Lucia-Schwartz-Nordic-Power/DIS-US-Treasury-CIP-Convenience/Roberts-Shortland-Hazard-Barrier/CRS-Liquidity-Commonality/Handa-Schwartz-Limit-Order/Podolskij-Ziggel-Truncated-Jump/GJS-Sticky-Nominal-Debt-SDF: {:.4}", self.eisenschmidt_tapking_interbank_liquidity_basis_king_mauer_callable_bond_refunding_efficiency_duffie_eckner_horel_saita_frailty_correlated_default_cont_kokholm_spot_variance_levy_varswap_live_metric()));
        right_bottom.push(format!("107 Chernov-Mueller-Survey-Inflation/BWRS-Multifactor-MBS-Pricing/BBM-CDS-Bond-Price-Discovery/DFJV-Laplace-Tail-Smile/Armenti-Crepey-CCP-Default-Fund/ACNT-Structural-Electricity/BvW-Infrequent-FX-Portfolio/Cariboni-Schoutens-Levy-Napoleon/MacKinlay-Pastor-Missing-Factor/CHI-Dynamic-VaR-Trading-Limit/BTL-Systemic-Jump-Tail-Beta/Favilukis-Lin-Sticky-Wage-SDF: {:.4}", self.chernov_mueller_hidden_survey_inflation_yield_boudoukh_whitelaw_richardson_stanton_mbs_pricing_blanco_brennan_marsh_cds_price_discovery_deuschel_friz_jacquier_violante_tail_smile_live_metric()));
        right_bottom.push(format!("108 Taylor-Williams-LIBOR-OIS-Basis/Constantinides-Convertible-Dilution/BPT-GPL-Multi-Cluster-CDO/JWH-GARCH-VolSwap-Convexity/Albanese-Andersen-FVA-Transfer/dRNV-Cross-Hedging-Futures/ABDV-Macro-Announcement-FX/Ritchken-Stretched-Barrier/NMV-Anomaly-Turnover-Banding/BGPW-Propagator-Price-Impact/ABH-Continuous-Jump-HAR-CJ/Jermann-Habit-Adjustment-SDF: {:.4}", self.taylor_williams_black_swan_libor_ois_basis_constantinides_warrant_convertible_dilution_brigo_pallavicini_torresetti_gpl_cdo_javaheri_wilmott_haug_garch_volswap_convexity_live_metric()));
        right_bottom.push(format!("109 MSW-TAF-Interbank-Basis/Dunn-Spatt-Due-on-Sale-MBS/Ericsson-Reneby-Barrier-Debt/FGGS-Refined-Heston-Wing/BCI-Collateralized-CDS-WWR/Pilipovic-2Factor-Energy/Lustig-Verdelhan-Consumption-FX/Boyle-Tian-EIA-Cliquet-Cap/Frost-Savarino-Empirical-Bayes/HMS-Limit-Order-PickOff/Mancini-Gobbi-Threshold-CoJump/Tallarini-Risk-Sensitive-RBC: {:.4}", self.mcandrews_sarkar_wang_taf_interbank_basis_dunn_spatt_due_on_sale_prepayment_penalty_ericsson_reneby_barrier_corporate_security_friz_gerhold_gulisashvili_sturm_refined_wing_smile_live_metric()));
        right_bottom.push(format!("110 CSV-Nominal-Bond-Hedge/Leland-Agency-Risk-Management/Buhler-Trapp-Bond-CDS-Basis/Sepp-SVJJ-Variance-Option/Gregory-German-CloseOut-XVA/Cartea-Figueroa-Jump-Power/Gourinchas-Rey-External-FX/Shepp-Maximum-Location-Claim/Acerbi-Szekely-ES-Backtest/BHS-Diagonal-Order-Flow/Veraart-Jump-QV-Inference/Routledge-Zin-GDA-SDF: {:.4}", self.campbell_sunderam_viceira_nominal_bond_hedge_leland_agency_cost_risk_management_debt_buhler_trapp_bond_cds_liquidity_basis_sepp_svjj_realized_variance_option_live_metric()));
        right_bottom.push(format!("111 GW-Trimmed-LIBOR-Fixing/Lewis-Forcing-Call-Convertible/OKane-Livesey-Base-Correlation/Benaim-Friz-Regular-Variation/Fujii-Takahashi-CSA-Choice/Cortazar-Naranjo-Oil-Futures/SSW-Affine-FX-Risk-Premium/BKT-Segregated-Fund-Reset/Kandel-Stambaugh-Predictive/Seppi-Specialist-Hybrid-LOB/BLT-CoJump-Diversification/PST-Housing-Composition-SDF: {:.4}", self.gyntelberg_wooldridge_trimmed_interbank_fixing_lewis_convertible_forcing_call_dilution_okane_livesey_base_correlation_tranche_benaim_friz_regular_variation_smile_wing_live_metric()));
        right_bottom.push(format!("112 KT-Shifting-Endpoint-Yield/Badoer-James-Gap-Filling-Bond/Packer-Zhu-CDS-Restructuring/Kaeck-Alexander-CEV-VarSwap/Elouerkhaoui-Trigger-CSA-XVA/Paschke-Prokopczuk-CARMA-Spread/MSV-FX-Correlation-Risk/BCI-Sharp-Bridge-Barrier/Bellini-Bignozzi-Expectile/BRW-Dark-Pool-Competition/BHMR-Spectral-LMM-Cov/Lochstoer-Muir-Sticky-Vol-SDF: {:.4}", self.kozicki_tinsley_shifting_endpoint_term_structure_badoer_james_long_term_corporate_gap_filling_packer_zhu_cds_restructuring_clause_premium_kaeck_alexander_non_affine_variance_swap_live_metric()));
        right_bottom.push(format!("113 GKP-LIBOR-OIS-Decomp/Fuster-Lo-Willen-MBS-Spread/Schonbucher-Schubert-Copula-Jump/FJL-Small-Time-Heston-Smile/Bielecki-Rutkowski-Hedger-BSDE/Sockin-Xiong-Commodity-Info/CHS-Capital-Constraint-CIP/Hardy-Regime-Switching-GMMB/PRS-CCA-Factor-Protocol/OHara-HFT-Quote-Toxicity/BLL-Self-Exciting-Jump/Constantinides-Ghosh-Skewness-SDF: {:.4}", self.gefang_koop_potter_libor_ois_decomposition_fuster_lo_willen_intermediary_mortgage_spread_schonbucher_schubert_copula_intensity_jump_forde_jacquier_lee_small_time_heston_smile_live_metric()));
        right_bottom.push(format!("114 Orphanides-Wei-Macro-Learning/Mauer-Lewellen-Tax-Timing-Bond/HPW-Equity-CDS-Lead-Lag/KNS-Skew-Risk-Premium/Kenyon-Green-SIMM-MVA/BSB-Temperature-Energy-Spread/FFGRV-FX-Crash-Risk/Buchen-Image-Barrier/Wang-Distortion-Risk/Large-Hawkes-LOB-Resiliency/ASX-Hausman-Noise-Test/Lettau-Wachter-Duration-SDF: {:.4}", self.orphanides_wei_evolving_macro_term_structure_mauer_lewellen_tax_timing_callable_bond_hilscher_pollet_wilson_equity_to_cds_lead_lag_kozhan_neuberger_schneider_skew_risk_premium_live_metric()));
        right_bottom.push(format!("115 Schwarz-Mind-The-Gap-Spread/Chakraborty-Yilmaz-Convertible/Frey-Backhaus-Interacting-CDO/DMHJ-Atom-Zero-Smile/Castagna-Funding-Liquidity-XVA/Baker-Commodity-Financialization/CDCW-Dealer-Leverage-CIP/Milevsky-Salisbury-GMWB/KRS-Momentum-Mean-Reversion/Parlour-Queue-Limit-Order/Patton-Robust-Vol-Loss/KLVN-Bond-Stock-Cyclical-SDF: {:.4}", self.schwarz_mind_the_gap_liquidity_credit_spread_chakraborty_yilmaz_adverse_selection_convertible_frey_backhaus_interacting_intensity_cdo_de_marco_hillairet_jacquier_atom_zero_smile_live_metric()));
        right_bottom.push(format!("116 Chun-Survey-Monetary-Yield/Sarkar-Callable-Refunding/Siriwardane-Dealer-Capital-CDS/DDKZ-Varswap-Strike-Grid/BBM-Closeout-Convention-CVA/Shimko-Convenience-Spread-Option/LMW-Downside-Risk-FX-Carry/KWY-External-Barrier-Option/Pflug-Romisch-Wasserstein-Risk/Huberman-Stanzl-No-Manipulation/Meddahi-Eigenfunction-RV-Noise/VBBK-Short-Dividend-Strip-SDF: {:.4}", self.chun_survey_monetary_policy_term_structure_sarkar_callable_bond_refunding_probability_siriwardane_dealer_capital_cds_spread_demeterfi_derman_kamal_zou_varswap_strike_grid_live_metric()));
        right_bottom.push(format!("117 DMRR-Quadratic-Interbank-Basis/McConnell-Schwartz-LYON/Graziano-Rogers-Markov-CDO/FLO-Short-Time-Levy-Smile/BCS-Arbitrage-Free-XVA-Band/Miltersen-Schwartz-Futures-Option/Bahaj-Reis-Swap-Line-CIP/Ballotta-Participating-Cliquet/Shanken-EIV-Beta-Pricing/Madhavan-Smidt-Inventory-Quote/KP-Bipower-CLT-Variance/Santos-Veronesi-Labor-Share-SDF: {:.4}", self.dubecq_monfort_renne_roussellet_quadratic_interbank_basis_mcconnell_schwartz_lyon_convertible_note_graziano_rogers_markov_cdo_tranche_figueroa_lopez_olafsson_short_time_levy_smile_live_metric()));
        right_bottom.push(format!("118 Smith-Taylor-Policy-Rule-Yield/Narayanan-Lim-Zero-Callable/Cao-Yu-Zhong-Implied-Vol-CDS/Little-Pant-Discrete-Div-Varswap/Pykhtin-Zhu-MPOR-Threshold-CVA/Alexander-Venkatramanan-Spread/Campa-Chang-Target-Zone-Option/He-Keirstead-Rebholz-Lookback/Kusuoka-Spectral-Coherent-Risk/Glosten-Harris-Spread-Decomp/JPV-Noisy-Quadratic-Variation/Veronesi-Bayesian-Learning-SDF: {:.4}", self.smith_taylor_policy_rule_term_structure_narayanan_lim_zero_coupon_call_provision_cao_yu_zhong_option_implied_cds_spread_little_pant_discrete_dividend_varswap_pde_live_metric()));
        right_bottom.push(format!("119 Jarrow-Protter-Liquidity-Curve/BRSW-MBS-Convexity-Density/Glasserman-Suchintabandid-CDO/Gobet-Miri-TD-Heston-Smile/Capponi-Frei-Collateral-XVA/Kaldor-Working-Storage-Curve/Kouri-BoP-Portfolio-FX/Detemple-Kitapbayev-Step-Barrier/Detemple-Zapatero-Habit-Portfolio/Stoll-Dealer-Inventory-Spread/Gloter-Jacod-LAN-Measurement/Kogan-Irreversible-Investment-SDF: {:.4}", self.jarrow_protter_liquidity_supply_term_structure_boudoukh_richardson_smith_whitelaw_mbs_convexity_density_glasserman_suchintabandid_correlation_copula_cdo_tranche_gobet_miri_asymptotic_time_dependent_heston_smile_live_metric()));
        right_bottom.push(format!("120 GHZ-Taylor-McCallum-Yield/Ho-Singer-Sinking-Fund-Option/Tang-Yan-Liquidity-CDS-Spread/Neuberger-Log-Contract-Variance/Hull-White-Wrong-Way-Hazard-CVA/Girma-Paulson-Soybean-Crush/Brennan-Xia-International-SDF/Buchen-Konstandatos-Images-Barrier/DBC-Exponential-Spectral-Risk/MRR-Structural-Order-Flow-Spread/Fan-Wang-Wavelet-Jump-RV/MSV-Cash-Flow-Share-SDF: {:.4}", self.gallmeyer_hollifield_zin_taylor_rule_term_structure_ho_singer_sinking_fund_delivery_option_tang_yan_liquidity_characteristics_cds_spread_neuberger_log_contract_realized_variance_aggregation_live_metric()));
        right_bottom.push(format!("121 Kijima-Tanaka-Basis/Lau-Kwok-Reset-Convertible/Schloegl-OKane-StudentT-CDO/LPP-Explicit-LSV-Smile/Piterbarg-CTD-CSA-Convexity/Brennan-Supply-Of-Storage/Frenkel-Levich-CIP-Band/Shepp-Shiryaev-Russian-Option/Ferson-Harvey-Conditional-Beta/Huang-Stoll-3Way-Spread/BNHLS-Subsampled-RK/BCF-Habit-Multisector-SDF: {:.4}", self.kijima_tanaka_linear_basis_multi_curve_swap_lau_kwok_credit_spread_reset_convertible_schloegl_okane_distributional_tranche_loss_lorig_pagliarani_pascucci_explicit_implied_vols_live_metric()));
        right_bottom.push(format!("122 Ireland-Macro-Yield-Curve/Dunn-Spatt-Refinancing-Cap/STW-Empty-Creditor-CDS/Zhu-Lian-Discrete-Varswap/Ghamami-Goldberg-Bilateral-CVA/Ng-Pirrong-Metal-Spread/Engel-FX-Risk-Premium/Roberts-Shortland-Hazard-Barrier/KPH-Median-Shortfall-Risk/Sadka-Permanent-Variable-Impact/Tauchen-Todorov-Realized-Laplace/Guvenen-Limited-Participation-SDF: {:.4}", self.ireland_macro_no_arbitrage_term_structure_dunn_spatt_callable_refinancing_cost_cap_subrahmanyam_tang_wang_cds_inception_credit_risk_zhu_lian_heston_discrete_variance_swap_live_metric()));
        right_bottom.push(format!("123 Filipovic-Trolle-Interbank/Stanton-Prepayment-MBS/Shelton-Saddlepoint-CDO/Gulisashvili-Wing-Smile/BCPP-Rehypothecation-CVA/Telser-Storage-Equilibrium/McBrady-Mortal-Schill-CIP/Wilmott-Cliquet-Gamma/Balduzzi-Lynch-Transaction-Alloc/FKK-Make-Take-Cycles/Reiss-Spectral-Volatility/Jermann-Quadrini-Financial-SDF: {:.4}", self.filipovic_trolle_interbank_risk_term_structure_stanton_rational_prepayment_heterogeneous_mbs_shelton_semi_analytic_cdo_saddlepoint_gulisashvili_asymptotic_wing_tail_smile_live_metric()));
        right_bottom.push(format!("124 BEG-Moody-Investor-Term/JJK-Callable-Puttable-Bond/ZZZ-Volatility-Jump-CDS/Zheng-Kwok-Corridor-Varswap/Crepey-Song-Beyond-Immersion-XVA/BCK-Power-Forward-Premia/CGZ-FX-Crash-Jump/Boyarchenko-Levendorski-RLPE-Barrier/Artzner-Multiperiod-Bellman-Risk/Parlour-LOB-Queue-Crowding/Xiu-High-Frequency-QMLE/BEX-Uncertainty-Risk-Aversion-SDF: {:.4}", self.bekaert_engstrom_grenadier_moody_investor_term_structure_jordan_jorgensen_kuipers_callable_puttable_bond_zhang_zhou_zhu_equity_volatility_jump_cds_spread_zheng_kwok_generalized_corridor_variance_swap_live_metric()));
        right_bottom.push(format!("125 ANP-Interbank-Spread/Mayers-Sequential-Convertible/HPW-Structural-Passage-CDO/Fukasawa-Normalizing-Smile/Lou-Economic-Collateral-XVA/Chambers-Bailey-Storage/RSS-Segmented-Funding-CIP/Dai-Kwok-Extendible-Option/Jagannathan-Wang-Cond-CAPM/Admati-Pfleiderer-Intraday/Mykland-Zhang-Block-Martingale/Krusell-Smith-Heterogeneity-SDF: {:.4}", self.angelini_nobili_picillo_interbank_borrower_lender_spread_mayers_sequential_financing_convertible_call_hull_predescu_white_structural_passage_cdo_tranche_fukasawa_normalizing_transformation_smile_live_metric()));
        right_bottom.push(format!("126 JMP-Near-Cointegrated-Yield/King-Callable-Agency-Tax/Acharya-Johnson-Informed-CDS/Broadie-Kaya-Affine-Variance/Gregory-Two-Faced-BCVA/Cartea-Villaplana-Demand-Capacity/Pasquariello-Central-Bank-FX/Rich-Barrier-Rebate-Option/RUZ-Generalized-Deviation-CAPM/BMR-Competing-Liquidity-Supply/Linton-Whang-Quantilogram/CFG-Operating-Leverage-SDF: {:.4}", self.jardet_monfort_pegoraro_near_cointegrated_term_structure_king_callable_coupon_bond_agency_tax_value_acharya_johnson_informed_bank_cds_lead_lag_broadie_kaya_exact_affine_integrated_variance_live_metric()));
        right_bottom.push(format!("127 Bech-Klee-Fed-Funds/ALM-Constrained-MBS/Herbertsson-Contagion-CDO/Tehranchi-Long-Maturity-Smile/Lomibao-Zhu-Bridge-CVA/Considine-Larson-Oil-CY/ARS-High-Frequency-CIP/BBV-Cost-Efficient-Payoff/CCV-Strategic-Allocation/Glosten-Open-LOB-Spread/CAR-HAR-Cascade-Vol/Yogo-Durable-Consumption-SDF: {:.4}", self.bech_klee_fed_funds_bargaining_basis_archer_ling_mcgill_collateral_income_constrained_mbs_herbertsson_matrix_analytic_contagion_cdo_tranche_tehranchi_long_maturity_asymptotic_smile_live_metric()));
        right_bottom.push(format!("128 Bansal-Zhou-Regime-Yield/Asquith-Mullins-Convertible-Call/Carr-Wu-Joint-Option-CDS/Crosby-Davis-Ratio-Varswap/Kenyon-Post-Crisis-Basis-XVA/Knittel-Roberts-Electricity-Jump/CRS-Regime-FX-Carry/ABR-Exact-Barrier-Bridge/Huberman-Kandel-Spanning/Hendershott-Menkveld-Price-Pressure/Todorov-Bollerslev-Jump-Beta/Pastor-Veronesi-Tech-Adoption-SDF: {:.4}", self.bansal_zhou_regime_switching_term_structure_asquith_mullins_convertible_call_cash_flow_advantage_carr_wu_joint_stock_option_cds_valuation_crosby_davis_ratio_generalized_variance_swap_live_metric()));
        right_bottom.push(format!("129 Hamilton-Daily-Reserve-FedFunds/Mattey-Wallace-Housing-MBS/Longstaff-Rajan-3Factor-CDO/Backus-Foresi-Wu-Gram-Charlier/Bielecki-Crepey-Markovian-BSDE/Pindyck-Cash-Storage-Equil/CCHV-Algorithmic-FX-Arbitrage/Schoutens-Symens-Napoleon-Cliquet/Ang-Bekaert-International-Regime/Foucault-Pick-Off-Risk-Spread/ABD-Sequential-Jump-Variation/KPS-Technological-Innovation-SDF: {:.4}", self.hamilton_daily_reserve_maintenance_fed_funds_mattey_wallace_housing_price_dispersion_mbs_burnout_longstaff_rajan_three_factor_portfolio_credit_cdo_backus_foresi_wu_gram_charlier_yield_option_smile_live_metric()));
        right_bottom.push(format!("130 Buraschi-Jiltsov-Monetary-Habit/Kish-Livingston-Callable-Debt/Forte-Pena-Stock-CDS-Discovery/Carr-Pelts-Convexity-Free-Vol/Ruiz-XVA-Dynamic-WWR/Pirrong-Jermakyan-Power-Load/Muller-Dacorogna-HARCH-FX/Rogers-Zane-TimeChanged-Barrier/Tasche-Euler-ES-Allocation/Parlour-Seppi-Venue-Competition/BNV-Stochastic-Vol-Of-Vol/BKY-CashFlow-Volatility-LRR: {:.4}", self.buraschi_jiltsov_monetary_habit_inflation_risk_premium_kish_livingston_callable_debt_determinants_value_forte_pena_stock_implied_cds_price_discovery_carr_pelts_convexity_free_implied_volatility_surface_live_metric()));
        right_bottom.push(format!("131 Afonso-Lagos-FedFunds-Search/Ambrose-Buttimer-Mortgage-Options/Krekel-Stochastic-Recovery-CDO/Romano-Touzi-StochVol-Smile/Canabarro-Duffie-LEQ-Alpha-CVA/Frechette-Fackler-Backwardation/Borio-Iqbal-McCauley-FX-CIP/Kijima-Wong-Ratchet-EIA/Bodie-Merton-Samuelson-Labor/Hasbrouck-Saar-Fleeting-Orders/CMP-Volatility-Of-RV/Ai-Information-Quality-LRR: {:.4}", self.afonso_lagos_otc_fed_funds_search_bargaining_ambrose_buttimer_embedded_mortgage_default_prepayment_krekel_distressed_stochastic_recovery_cdo_tranche_romano_touzi_correlated_stochastic_vol_smile_live_metric()));
        right_bottom.push(format!("132 Monfort-Pegoraro-Switching-VARMA/Loncarski-TerHorst-Veld-Convertible/Norden-Weber-Stock-CDS-Bond/KR-MK-Variance-Option-Asymptotics/DePrisco-Rosen-Exposure-Bridge/Swindle-Generation-Stack-Spread/Melvin-Taylor-FX-Crisis-Carry/ZFV-Penalty-PDE-Barrier/Ferguson-Shockley-Debt-Proxy/Harris-Minimum-Tick-Spread/Brandt-Diebold-Range-Covariance/Hall-Intangible-Tobin-Q: {:.4}", self.monfort_pegoraro_switching_varma_term_structure_loncarski_ter_horst_veld_convertible_arbitrage_delta_norden_weber_stock_cds_bond_co_movement_lead_keller_ressel_muhle_karbe_variance_option_asymptotics_live_metric()));
        right_bottom.push(format!("133 Furfine-Interbank-Tiering/LaCour-Little-Credit-Prepayment/Tarashev-Zhu-CDO-Misspecification/Durrleman-Implied-To-Spot-Vol/Skoglund-Chen-Collateral-WWR/Carter-Rausser-Schmitz-Hedging/Frankel-Froot-Chartist-FX/Bernard-Li-Locally-Capped-Cliquet/Cvitanic-Karatzas-Convex-Duality/Chakravarty-Stealth-Trading/Huang-Tauchen-Jump-Contribution/STY-Countercyclical-OLG-SDF: {:.4}", self.furfine_interbank_overnight_credit_tiering_lacour_little_borrower_credit_migration_prepayment_tarashev_zhu_correlation_misspecification_cdo_tranche_durrleman_spot_dynamics_local_implied_vol_surface_live_metric()));
        right_bottom.push(format!("134 Ang-Piazzesi-Wei-GDP-Yield/Sarkar-Hong-Callable-Duration/Jorion-Zhang-CDS-Contagion/Jacquier-Roome-Forward-Smile/Redon-Hazard-Exposure-WWR/Emery-Liu-Cointegrated-Spark/Sarno-Valente-Evolving-FX/Jeannin-Pistorius-Levy-Barrier/Gordy-Juneja-Nested-Risk/Madhavan-Cheng-Upstairs-Block/McAleer-Medeiros-HARST-RV/Mankiw-Zeldes-Stockholder-SDF: {:.4}", self.ang_piazzesi_wei_yield_curve_gdp_growth_forecast_sarkar_hong_callable_corporate_bond_effective_duration_jorion_zhang_intra_industry_cds_credit_contagion_jacquier_roome_forward_start_implied_vol_asymptotics_live_metric()));
        right_bottom.push(format!("135 Poole-Whitesell-Corridor-Reserves/Green-Shoven-Mortgage-LockIn/CRT-Stochastic-Intensity-CDO/Ren-Madan-Qian-Calibrated-LSV/Sorensen-Bollier-Swap-Default/HHH-RealOption-Convenience-Yield/Jeanne-Rose-Noise-Trader-FX/Ballotta-Haberman-GAO-Cliquet/Heaton-Lucas-Background-Risk/Seppi-Upstairs-Block-Impact/Gobbi-Mancini-Jump-Covariation/Campbell-Mankiw-RuleOfThumb-SDF: {:.4}", self.poole_whitesell_corridor_reserve_demand_green_shoven_interest_rate_lock_in_mortgage_duration_chapovsky_rennie_tavares_stochastic_intensity_cdo_ren_madan_qian_calibrated_local_stochastic_vol_live_metric()));
        right_bottom.push(format!("136 BRS-Unconventional-Policy-Yield/CGT-Convertible-Arb-Liquidity/DHS-Accounting-Market-CDS/HRR-Volatility-Swap-PDE/Li-Mercurio-Jump-Default-CVA/Caldana-Fusai-Spread-Bound/Froot-Ramadorai-FX-Flows/Gobet-Euler-Killed-Barrier/CPV-Growth-Glamour-Beta/Barclay-Warner-Stealth-Lots/BNSW-Levy-Multipower-Variation/Abel-Catching-Up-Joneses-SDF: {:.4}", self.bernanke_reinhart_sack_monetary_policy_alternatives_yield_choi_getmansky_tookes_convertible_arbitrage_liquidity_das_hanouna_sarin_accounting_transparency_cds_spread_howison_rafailidis_rasmussen_volatility_derivatives_pde_live_metric()));
        right_bottom.push(format!("137 Carpenter-Demiralp-Liquidity-Reserves/Titman-Torous-CMBS-Default/Finger-CreditMetrics-Granularity/AKS-Free-Boundary-SABR/Jarrow-Yu-Contagion-CVA/Kolb-Backwardation-Regime/MGR-FX-Swap-CIP-Liquidity/HLPS-SZHW-Ratchet-Cliquet/Viceira-Labor-Retirement-Portfolio/Saar-Block-Impact-Asymmetry/Mykland-Zhang-HFD-ANOVA/Gali-Keeping-Up-Joneses-SDF: {:.4}", self.carpenter_demiralp_liquidity_effect_reserve_balances_titman_torous_commercial_mortgage_contingent_claims_finger_one_factor_creditmetrics_cdo_granularity_antonov_konikov_spector_free_boundary_sabr_smile_live_metric()));
        right_bottom.push(format!("138 Kuttner-FOMC-Surprise-Yield/Bliss-Ronn-Callable-Treasury/NSM-Latent-Liquidity-CDS-Basis/Swishchuk-Markov-Modulated-Varswap/BBPS-Collateralized-Longevity-CVA/Alexander-Cointegration-Spread/Mark-Monetary-FX-Predictability/Pelsser-Contour-Double-Barrier/Kalkbrener-Axiomatic-Allocation/Chan-Lakonishok-Trade-Package/Kristensen-Kernel-Spot-Vol/CLM-Markov-Switching-Dividend-SDF: {:.4}", self.kuttner_monetary_policy_surprises_bill_bond_yield_bliss_ronn_callable_treasury_implied_volatility_spread_nashikkar_subrahmanyam_mahanti_latent_liquidity_cds_basis_swishchuk_markov_modulated_stochastic_vol_variance_swap_live_metric()));
        right_bottom.push(format!("139 BBP-FedFunds-Settlement-Vol/CFT-Collateral-Damage-MBS/Mortensen-Intensity-Gamma-CDO/Castagna-Mercurio-Vanna-Volga/Picoult-Loan-Equivalent-CVA/Wright-Williams-Storage-Welfare/TPS-ESTAR-Nonlinear-FX/BMOP-Variable-Annuity-Surrender/BCDG-Cointegrated-Labor-Portfolio/CS-Order-Imbalance-Autocorr/Veraart-Jump-Part-Inference/BRZ-Exotic-Ambiguity-SDF: {:.4}", self.bartolini_bertola_prati_day_to_day_monetary_policy_fed_funds_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing_mortensen_intensity_gamma_structural_cdo_tranche_castagna_mercurio_consistent_vanna_volga_fx_smile_live_metric()));
        right_bottom.push(format!("140 Fleming-Remolona-Macro-Yield/Green-Convertible-Risk-Shifting/Bai-Wu-Fundamentals-CDS/Elliott-Siu-Chan-Regime-VolSwap/Cooper-Mello-Swap-Default/RSS-Equilibrium-Spark-Storage/Bekaert-Hodrick-FX-Predictability/Figlewski-Gao-AMM-Barrier/Lehmann-Modest-APT-Mimicking/Dufour-Engle-Duration-Impact/Lee-Hannig-Small-Jump-Test/Weil-NonExpected-Utility-SDF: {:.4}", self.fleming_remolona_macro_announcement_yield_curve_response_green_risk_shifting_convertible_warrant_debt_bai_wu_firm_fundamentals_anchored_cds_spread_elliott_siu_chan_regime_switching_heston_volatility_swap_live_metric()));
        right_bottom.push(format!("141 AMS-Precautionary-Reserves/HVO-Contingent-Claims-Mortgage/Pykhtin-MultiFactor-CDO/FLS-SecondOrder-Multiscale-Smile/Lipton-Sepp-Structural-Jump-CVA/Working-Supply-Of-Storage/Dumas-Shipping-Cost-Real-FX/BKR-Universal-VA-GMB-Ratchet/Wachter-Mean-Reverting-Portfolio/Keim-Madhavan-Upstairs-Leakage/Todorov-Characteristic-Jump-SV/Constantinides-Internal-Habit-SDF: {:.4}", self.ashcraft_mcandrews_skeie_precautionary_reserves_interbank_hendershott_van_order_contingent_claims_mortgage_refinancing_pykhtin_multi_factor_gaussian_copula_granularity_cdo_fouque_lorig_sircar_second_order_multiscale_vol_smile_live_metric()));
        right_bottom.push(format!("142 BBF-Target-Change-Yield/Vu-Bond-Call-Delay/Qiu-Yu-Endogenous-CDS-Depth/Bernard-Cui-Discrete-Varswap/Hull-White-FVA-DVA-Wedge/Borovkova-Geman-Seasonal-Spread/Flood-Rose-Virtual-FX/Carr-Protected-Barrier/Cherny-Weighted-VaR-Allocation/JKL-Trade-Frequency-Volatility/Zhang-Multiscale-RV/Labadie-Stochastic-Inflation-SDF: {:.4}", self.balduzzi_bertola_foresi_target_change_term_structure_vu_nonconvertible_bond_call_delay_wealth_transfer_qiu_yu_endogenous_dealer_depth_cds_liquidity_bernard_cui_discrete_sampling_variance_swap_asymptotics_live_metric()));
        right_bottom.push(format!("143 DPW-Intraday-FedFunds/Constantinides-Competitive-Warrant/Gordy-ASRF-Granularity-CDO/Derman-Kani-Stochastic-Tree/Huge-Lando-Rating-Swap/Hirshleifer-Producer-Futures/Obstfeld-Rogoff-Redux-FX/TL-Participating-Bonus-Cliquet/Barberis-Parameter-Uncertainty/HLM-Block-Speed-Impact/Curci-Corsi-DST-RV/Jermann-Production-Habit-SDF: {:.4}", self.demiralp_preslopsky_whitesell_fed_funds_intraday_regime_constantinides_competitive_block_warrant_conversion_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo_derman_kani_stochastic_implied_tree_surface_drift_live_metric()));
        right_bottom.push(format!("144 PRT-Policy-Anticipation/Ederington-Stock-Call-Delay/Campbell-Taksler-Idio-Vol-Credit/Itkin-Carr-Power-Levy-Varswap/Litzenberger-Swap-Default-Reset/Fama-French-Metals-Inventory/Krugman-Target-Zone-FX/LLH-Moving-Barrier-Mirror/JST-Inf-Convolution-Risk/Subramanian-Jarrow-Liquidity-Discount/Mykland-Zhang-ANOVA-Vol/HST-Robust-Permanent-Income-SDF: {:.4}", self.poole_rasche_thornton_market_anticipation_monetary_policy_ederington_stock_refunding_call_optimal_delay_yield_campbell_taksler_idiosyncratic_equity_volatility_credit_spread_itkin_carr_generalized_power_levy_variance_swap_live_metric()));
        right_bottom.push(format!("145 Clouse-Dow-Discount-Stigma/McConnell-Singh-Rational-CMO/Gibson-Synthetic-CDO-Leverage/BJN-Option-Implied-SV/Duffie-Liu-Floating-Fixed-Spread/Roll-Orange-Juice-Weather/Meese-Rogoff-OOS-FX-Disconnect/Persson-Aase-Guaranteed-Cliquet/Kim-Omberg-Nonmyopic-Allocation/Hasbrouck-VAR-Information-Share/Patton-Robust-QLIKE-MSE/Alvarez-Jermann-Solvency-SDF: {:.4}", self.clouse_dow_discount_window_stigma_fixed_cost_fed_funds_mcconnell_singh_rational_prepayment_cmo_tranche_valuation_gibson_synthetic_cdo_tranche_correlation_leverage_britten_jones_neuberger_option_implied_stochastic_vol_live_metric()));
        right_bottom.push(format!("146 Backus-Zin-ARMA-Yield/Crabbe-Callable-Uncertainty/Rutkowski-Armstrong-CDS-FEP/CKN-Discrete-SV-Varswap/Jarrow-Turnbull-XCCS-Credit/Dempster-Hong-Spread-FFT/Svensson-Target-Zone-Drift/Hui-Time-Dependent-Barrier/Fischer-One-Sided-Moment-Risk/BHK-Net-Turnover-Impact/ASM-Random-Discrete-Sampling/Sundaresan-Habit-Smoothness-SDF: {:.4}", self.backus_zin_reverse_engineering_arma_yield_curve_crabbe_callable_corporate_bond_interest_rate_uncertainty_rutkowski_armstrong_credit_default_swaption_fep_cui_kirkby_nguyen_general_stochastic_vol_discrete_varswap_live_metric()));
        right_bottom.push(format!("147 Ho-Saunders-Dealer-Margin/Mikkelson-Forced-Conversion/Frey-McNeil-Latent-Tail-CDO/Rubinstein-Implied-Tree-Smile/Titman-Asymmetric-Swap-Choice/Dusak-Commodity-CAPM-Beta/Dornbusch-FX-Overshooting/Boyle-Schwartz-Equity-Guarantee/BSL-Strategic-Allocation/Easley-OHara-Trade-Size-Spread/BNS-Realized-Vol-Error-CLT/Mankiw-Shock-Concentration-SDF: {:.4}", self.ho_saunders_dealer_interest_rate_margin_interbank_spread_mikkelson_convertible_debt_forced_conversion_signaling_frey_mcneil_dependent_defaults_latent_variable_cdo_rubinstein_implied_binomial_tree_edgeworth_smile_live_metric()));
        let bottom_rows = left_bottom.len().max(right_bottom.len());
        left_bottom.resize(bottom_rows, String::new());
        right_bottom.resize(bottom_rows, String::new());

        let mut out = String::new();
        let top_left = pad_visible(
            &format!("─ ql-rs QUANT RISK WORKSTATION  Tick #{:04} ", frame.tick),
            LEFT,
        );
        let top_right = pad_visible(
            &format!("─ 2. BRAILLE CANVAS: {} ", self.chart_mode.label()),
            RIGHT,
        );
        let _ = writeln!(out, "╭{}┬{}╮", top_left, top_right);
        for i in 0..10 {
            let l = left_top.get(i).map(String::as_str).unwrap_or("");
            let r = right_top.get(i).map(String::as_str).unwrap_or("");
            let _ = writeln!(out, "│{}│{}│", pad_visible(l, LEFT), pad_visible(r, RIGHT));
        }
        let _ = writeln!(
            out,
            "├{}┼{}┤",
            pad_visible(" 3. IFT BUCKETED DV01 & CREDIT CS01 LADDERS", LEFT),
            pad_visible(" 4. CROSS-ASSET LIVE BLOTTER & SOTA TELEMETRY", RIGHT)
        );
        for i in 0..bottom_rows {
            let _ = writeln!(
                out,
                "│{}│{}│",
                pad_visible(&left_bottom[i], LEFT),
                pad_visible(&right_bottom[i], RIGHT)
            );
        }
        let _ = writeln!(out, "╰{}┴{}╯", "─".repeat(LEFT), "─".repeat(RIGHT));
        out
    }
}
