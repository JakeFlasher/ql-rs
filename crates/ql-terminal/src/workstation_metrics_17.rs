impl DeskWorkstation {
    pub fn gallmeyer_hollifield_zin_taylor_rule_term_structure_ho_singer_sinking_fund_delivery_option_tang_yan_liquidity_characteristics_cds_spread_neuberger_log_contract_realized_variance_aggregation_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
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
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::gallmeyer_hollifield_zin_taylor_rule_term_structure_ho_singer_sinking_fund_delivery_option_tang_yan_liquidity_characteristics_cds_spread_neuberger_log_contract_realized_variance_aggregation_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn kijima_tanaka_linear_basis_multi_curve_swap_lau_kwok_credit_spread_reset_convertible_schloegl_okane_distributional_tranche_loss_lorig_pagliarani_pascucci_explicit_implied_vols_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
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
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::kijima_tanaka_linear_basis_multi_curve_swap_lau_kwok_credit_spread_reset_convertible_schloegl_okane_distributional_tranche_loss_lorig_pagliarani_pascucci_explicit_implied_vols_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn ireland_macro_no_arbitrage_term_structure_dunn_spatt_callable_refinancing_cost_cap_subrahmanyam_tang_wang_cds_inception_credit_risk_zhu_lian_heston_discrete_variance_swap_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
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
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::ireland_macro_no_arbitrage_term_structure_dunn_spatt_callable_refinancing_cost_cap_subrahmanyam_tang_wang_cds_inception_credit_risk_zhu_lian_heston_discrete_variance_swap_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn filipovic_trolle_interbank_risk_term_structure_stanton_rational_prepayment_heterogeneous_mbs_shelton_semi_analytic_cdo_saddlepoint_gulisashvili_asymptotic_wing_tail_smile_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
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
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::filipovic_trolle_interbank_risk_term_structure_stanton_rational_prepayment_heterogeneous_mbs_shelton_semi_analytic_cdo_saddlepoint_gulisashvili_asymptotic_wing_tail_smile_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
    pub fn bekaert_engstrom_grenadier_moody_investor_term_structure_jordan_jorgensen_kuipers_callable_puttable_bond_zhang_zhou_zhu_equity_volatility_jump_cds_spread_zheng_kwok_generalized_corridor_variance_swap_live_metric_from_market(
        m: &MarketSnapshot,
        credit_bump: f64,
    ) -> f64 {
        let rate = m.ois_quotes.first().copied().unwrap_or(0.03) + credit_bump;
        let vol = m.eq_vol.max(0.12) * (1.0 + credit_bump * 2.0);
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
        let bump = match self.scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        };
        Self::bekaert_engstrom_grenadier_moody_investor_term_structure_jordan_jorgensen_kuipers_callable_puttable_bond_zhang_zhou_zhu_equity_volatility_jump_cds_spread_zheng_kwok_generalized_corridor_variance_swap_live_metric_from_market(
            &self.scenario_market(),
            bump,
        )
    }
}
