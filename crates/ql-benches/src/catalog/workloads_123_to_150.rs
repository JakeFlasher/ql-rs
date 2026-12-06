use super::macros_and_helpers::def_dual4_benchmark;
use ql_ad::Real;

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn kijima_tanaka_linear_basis_multi_curve_swap_lau_kwok_credit_spread_reset_convertible_schloegl_okane_distributional_tranche_loss_lorig_pagliarani_pascucci_explicit_implied_vols_piterbarg_choice_of_collateral_currency_csa_convexity_brennan_supply_of_storage_convenience_yield_frenkel_levich_covered_interest_arbitrage_neutral_band_shepp_shiryaev_russian_perpetual_lookback_ferson_harvey_conditional_beta_time_varying_risk_huang_stoll_three_way_spread_decomposition_barndorff_nielsen_hansen_lunde_shephard_subsampled_rv_boldrin_christiano_fisher_habit_multisector_production_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let kt = ql_curves::evaluate_kijima_tanaka_linear_basis_multi_curve_swap(
        &ql_curves::KijimaTanakaMultiCurveSpec {
            initial_ibor_ois_spread: x0 * 0.0003 + 0.0025,
            long_run_ibor_ois_spread: x1 * 0.0003 + 0.0038,
            spread_mean_reversion: x2 * 0.03 + 0.45,
            ois_volatility: x3 * 0.0005 + 0.0090,
            spread_volatility: x0 * 0.0003 + 0.0045,
            rate_spread_correlation: T::from_f64(-0.40),
            swap_maturity_years: T::from_f64(5.0),
        },
    );

    let lk = ql_fixed_income::evaluate_lau_kwok_credit_spread_reset_convertible(
        &ql_fixed_income::LauKwokResetConvertibleSpec {
            stock_price: x1 * 2.0 + 92.0,
            initial_conversion_price: T::from_f64(100.0),
            reset_floor_multiplier: x2 * 0.02 + 0.80,
            equity_volatility: x3 * 0.015 + 0.30,
            credit_spread: x0 * 0.002 + 0.025,
            risk_free_rate: x1 * 0.002 + 0.04,
            maturity_years: T::from_f64(4.0),
        },
    );

    let so = ql_credit::evaluate_schloegl_okane_distributional_tranche_loss(
        &ql_credit::SchloeglOKaneTrancheSpec {
            portfolio_default_probability: x2 * 0.003 + 0.045,
            asset_correlation: x3 * 0.015 + 0.24,
            student_t_inv_dof: x0 * 0.01 + 0.125,
            attachment_point: T::from_f64(0.07),
            detachment_point: x1 * 0.005 + 0.12,
            recovery_rate: T::from_f64(0.40),
        },
    );

    let lpp = ql_vol::evaluate_lorig_pagliarani_pascucci_explicit_implied_vols(
        &ql_vol::LorigPagliaraniPascucciLsvSpec {
            initial_composite_volatility: x0 * 0.012 + 0.20,
            local_vol_log_slope: x1 * -0.04 - 0.65,
            stochastic_vol_of_vol: x2 * 0.03 + 0.45,
            spot_vol_correlation: x3 * -0.02 - 0.60,
            log_moneyness: x0 * 0.01 - 0.15,
            maturity_years: T::from_f64(0.75),
        },
    );

    let pit = ql_xva::evaluate_piterbarg_choice_of_collateral_currency_csa_convexity(
        &ql_xva::PiterbargCollateralCurrencyCsaSpec {
            expected_collateral_basis_spread: x1 * 0.0002 + 0.0018,
            collateral_basis_volatility: x2 * 0.0002 + 0.0035,
            derivative_exposure_volatility: x3 * 0.008 + 0.12,
            payoff_collateral_correlation: x0 * -0.02 - 0.45,
            maturity_years: T::from_f64(4.0),
        },
    );

    let bren = ql_commodities::evaluate_brennan_supply_of_storage_convenience_yield(
        &ql_commodities::BrennanSupplyOfStorageSpec {
            spot_price: x1 * 2.0 + 85.0,
            inventory_level: x2 * 0.03 + 0.55,
            physical_storage_cost_slope: x3 * 0.003 + 0.04,
            inventory_risk_aversion: x0 * 0.02 + 0.40,
            spot_volatility: x1 * 0.015 + 0.28,
            convenience_decay_rate: T::from_f64(1.90),
            maturity_years: T::from_f64(0.75),
        },
    );

    let fl = ql_fx::evaluate_frenkel_levich_covered_interest_arbitrage_neutral_band(
        &ql_fx::FrenkelLevichNeutralBandSpec {
            observed_cip_deviation_bps: x2 * 2.0 + 38.0,
            spot_fx_transaction_cost: x3 * 0.00003 + 0.0005,
            forward_fx_transaction_cost: x0 * 0.00003 + 0.0006,
            domestic_security_transaction_cost: x1 * 0.00002 + 0.0004,
            foreign_security_transaction_cost: x2 * 0.00002 + 0.0005,
            horizon_years: T::from_f64(1.0),
        },
    );

    let ss = ql_exotics::evaluate_shepp_shiryaev_russian_perpetual_lookback(
        &ql_exotics::SheppShiryaevRussianSpec {
            spot_price: x3 * 1.5 + 100.0,
            running_maximum: x0 * 1.5 + 112.0,
            discount_rate: x1 * 0.002 + 0.06,
            dividend_yield: x2 * 0.002 + 0.03,
            volatility: x3 * 0.015 + 0.25,
        },
    );

    let fh = ql_portfolio::evaluate_ferson_harvey_conditional_beta_time_varying_risk(
        &ql_portfolio::FersonHarveyConditionalBetaSpec {
            baseline_factor_beta: x0 * 0.05 + 1.10,
            beta_macro_sensitivity: x1 * 0.03 + 0.45,
            baseline_risk_premium: x2 * 0.003 + 0.065,
            premium_macro_sensitivity: x3 * 0.002 + 0.035,
            macro_instrument_deviation: x0 * 0.04 + 0.50,
            macro_instrument_volatility: T::from_f64(0.80),
        },
    );

    let hs = ql_portfolio::evaluate_huang_stoll_three_way_spread_decomposition(
        &ql_portfolio::HuangStollThreeWaySpreadSpec {
            traded_half_spread: x1 * 0.004 + 0.06,
            adverse_selection_share: x2 * 0.02 + 0.28,
            inventory_holding_share: x3 * 0.015 + 0.18,
            trade_reversal_probability: x0 * 0.02 + 0.62,
            reference_price: x1 * 1.0 + 50.0,
        },
    );

    let bnhls = ql_dml::evaluate_barndorff_nielsen_hansen_lunde_shephard_subsampled_rv(
        &ql_dml::BnhlsSubsampledRealizedKernelSpec {
            raw_realized_variance: x2 * 0.003 + 0.056,
            subsampled_realized_variance: x3 * 0.002 + 0.041,
            subsampling_grid_count: x0 * 0.5 + 15.0,
            sample_size_n: x1 * 100.0 + 3600.0,
        },
    );

    let bcf = ql_models::evaluate_boldrin_christiano_fisher_habit_multisector_production_sdf(
        &ql_models::BoldrinChristianoFisherHabitConfig {
            habit_persistence_b: x2 * 0.015 + 0.78,
            intersectoral_immobility: x3 * 0.08 + 1.40,
            productivity_shock_volatility: x0 * 0.002 + 0.032,
            consumption_growth_rate: x1 * 0.001 + 0.018,
            time_discount_factor: T::from_f64(0.985),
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

def_dual4_benchmark! { benchmark_kijima_tanaka_linear_basis_multi_curve_swap_lau_kwok_credit_spread_reset_convertible_schloegl_okane_distributional_tranche_loss_lorig_pagliarani_pascucci_explicit_implied_vols_piterbarg_choice_of_collateral_currency_csa_convexity_brennan_supply_of_storage_convenience_yield_frenkel_levich_covered_interest_arbitrage_neutral_band_shepp_shiryaev_russian_perpetual_lookback_ferson_harvey_conditional_beta_time_varying_risk_huang_stoll_three_way_spread_decomposition_barndorff_nielsen_hansen_lunde_shephard_subsampled_rv_boldrin_christiano_fisher_habit_multisector_production_sdf => "123_kijima_tanaka_linear_basis_multi_curve_swap_lau_kwok_credit_spread_reset_convertible_schloegl_okane_distributional_tranche_loss_lorig_pagliarani_pascucci_explicit_implied_vols_piterbarg_choice_of_collateral_currency_csa_convexity_brennan_supply_of_storage_convenience_yield_frenkel_levich_covered_interest_arbitrage_neutral_band_shepp_shiryaev_russian_perpetual_lookback_ferson_harvey_conditional_beta_time_varying_risk_huang_stoll_three_way_spread_decomposition_barndorff_nielsen_hansen_lunde_shephard_subsampled_rv_boldrin_christiano_fisher_habit_multisector_production_sdf", "Kijima-Tanaka-Basis / Lau-Kwok-Reset-Convertible / Schloegl-OKane-StudentT-CDO / LPP-Explicit-LSV-Smile / Piterbarg-CTD-CSA-Convexity / Brennan-Supply-Of-Storage / Frenkel-Levich-CIP-Band / Shepp-Shiryaev-Russian-Option / Ferson-Harvey-Conditional-Beta / Huang-Stoll-3Way-Spread / BNHLS-Subsampled-RK / BCF-Habit-Multisector-SDF AD", 1e-5, kijima_tanaka_linear_basis_multi_curve_swap_lau_kwok_credit_spread_reset_convertible_schloegl_okane_distributional_tranche_loss_lorig_pagliarani_pascucci_explicit_implied_vols_piterbarg_choice_of_collateral_currency_csa_convexity_brennan_supply_of_storage_convenience_yield_frenkel_levich_covered_interest_arbitrage_neutral_band_shepp_shiryaev_russian_perpetual_lookback_ferson_harvey_conditional_beta_time_varying_risk_huang_stoll_three_way_spread_decomposition_barndorff_nielsen_hansen_lunde_shephard_subsampled_rv_boldrin_christiano_fisher_habit_multisector_production_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn ireland_macro_no_arbitrage_term_structure_dunn_spatt_callable_refinancing_cost_cap_subrahmanyam_tang_wang_cds_inception_credit_risk_zhu_lian_heston_discrete_variance_swap_ghamami_goldberg_bilateral_collateral_cva_ng_pirrong_fundamentals_metal_spread_engel_exchange_rate_interest_rate_risk_premium_roberts_shortland_hazard_rate_barrier_kou_peng_heyde_external_risk_measure_sadka_illiquidity_permanent_variable_impact_tauchen_todorov_realized_laplace_transform_volatility_guvenen_limited_stock_market_participation_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let ire = ql_curves::evaluate_ireland_macro_no_arbitrage_term_structure(
        &ql_curves::IrelandMacroTermStructureSpec {
            current_policy_rate: x0 * 0.002 + 0.035,
            steady_state_short_rate: x1 * 0.002 + 0.042,
            output_gap: x2 * -0.002 - 0.015,
            inflation_gap: x3 * 0.001 + 0.008,
            policy_mean_reversion: x0 * 0.02 + 0.32,
            short_rate_volatility: T::from_f64(0.012),
            output_gap_risk_price_slope: T::from_f64(18.0),
            maturity_years: T::from_f64(7.0),
        },
    );

    let ds = ql_fixed_income::evaluate_dunn_spatt_callable_refinancing_cost_cap(
        &ql_fixed_income::DunnSpattRefinancingCapSpec {
            straight_bond_value: x1 * 1.5 + 103.5,
            contractual_call_price: T::from_f64(100.0),
            refinancing_cost_ratio: x2 * 0.002 + 0.025,
            bond_volatility: x3 * 0.008 + 0.11,
            risk_free_rate: x0 * 0.002 + 0.045,
            call_horizon_years: T::from_f64(3.0),
        },
    );

    let stw = ql_credit::evaluate_subrahmanyam_tang_wang_cds_inception_credit_risk(
        &ql_credit::SubrahmanyamTangWangCdsSpec {
            baseline_default_hazard: x1 * 0.002 + 0.018,
            distress_workout_hazard_increment: x2 * 0.002 + 0.025,
            baseline_workout_success_prob: x3 * -0.02 + 0.65,
            cds_coverage_ratio: x0 * 0.03 + 0.45,
            empty_creditor_toughness: x1 * 0.08 + 1.35,
            loss_given_default: T::from_f64(0.60),
        },
    );

    let zl = ql_vol::evaluate_zhu_lian_heston_discrete_variance_swap(
        &ql_vol::ZhuLianDiscreteVarswapSpec {
            initial_variance: x2 * 0.003 + 0.045,
            long_run_variance: x3 * 0.002 + 0.040,
            mean_reversion_speed: x0 * 0.1 + 2.20,
            vol_of_var: x1 * 0.03 + 0.45,
            spot_var_correlation: x2 * -0.02 - 0.65,
            sampling_step_years: T::from_f64(0.02),
            maturity_years: T::from_f64(1.0),
        },
    );

    let gg = ql_xva::evaluate_ghamami_goldberg_bilateral_collateral_cva(
        &ql_xva::GhamamiGoldbergBilateralCvaSpec {
            counterparty_hazard_rate: x3 * 0.002 + 0.026,
            investor_hazard_rate: x0 * 0.001 + 0.012,
            mpor_exposure_volatility: x1 * 0.004 + 0.065,
            counterparty_wrong_way_corr: x2 * 0.03 + 0.55,
            counterparty_hazard_volatility: x3 * 0.03 + 0.40,
            maturity_years: T::from_f64(4.0),
        },
    );

    let np = ql_commodities::evaluate_ng_pirrong_fundamentals_metal_spread(
        &ql_commodities::NgPirrongMetalSpreadSpec {
            baseline_metal_volatility: x0 * 0.015 + 0.22,
            interest_adjusted_spread: x1 * -0.005 - 0.06,
            backwardation_volatility_elasticity: x2 * 0.2 + 3.50,
            convenience_mean_reversion: x3 * 0.1 + 1.40,
            convenience_shock_dispersion: x0 * 0.02 + 0.35,
            maturity_years: T::from_f64(0.50),
        },
    );

    let eng = ql_fx::evaluate_engel_exchange_rate_interest_rate_risk_premium(
        &ql_fx::EngelFxInterestRateRiskPremiumSpec {
            real_interest_differential: x1 * 0.002 + 0.020,
            interest_differential_persistence: x2 * 0.01 + 0.78,
            home_liquidity_yield: x3 * 0.001 + 0.012,
            liquidity_persistence: x0 * 0.005 + 0.94,
            short_horizon_carry_loading: x1 * 0.08 + 1.40,
        },
    );

    let rs = ql_exotics::evaluate_roberts_shortland_hazard_rate_barrier(
        &ql_exotics::RobertsShortlandHazardRateBarrierSpec {
            spot_price: x2 * 2.0 + 100.0,
            strike_price: x3 * 1.0 + 98.0,
            initial_lower_barrier: x0 * -1.0 + 84.0,
            barrier_exponential_slope: x1 * 0.002 + 0.015,
            volatility: x2 * 0.015 + 0.24,
            risk_free_rate: T::from_f64(0.04),
            maturity_years: T::from_f64(1.0),
        },
    );

    let kph = ql_portfolio::evaluate_kou_peng_heyde_external_risk_measure(
        &ql_portfolio::KouPengHeydeMedianShortfallSpec {
            expected_return: x3 * 0.003 + 0.06,
            portfolio_volatility: x0 * 0.01 + 0.16,
            heavy_tail_index_xi: x1 * 0.02 + 0.25,
            confidence_level_alpha: x2 * 0.002 + 0.975,
            horizon_years: T::from_f64(1.0),
        },
    );

    let sad = ql_portfolio::evaluate_sadka_illiquidity_permanent_variable_impact(
        &ql_portfolio::SadkaIlliquidityImpactSpec {
            order_size_thousands: x3 * 0.8 + 12.0,
            unexpected_order_flow_share: x0 * 0.03 + 0.65,
            permanent_variable_slope: x1 * 0.0005 + 0.0085,
            transitory_variable_slope: x2 * 0.0003 + 0.0040,
            fixed_half_spread_cost: x3 * 0.002 + 0.025,
            reference_price: T::from_f64(45.0),
        },
    );

    let tt = ql_dml::evaluate_tauchen_todorov_realized_laplace_transform_volatility(
        &ql_dml::TauchenTodorovRealizedLaplaceSpec {
            mean_diffusive_variance: x0 * 0.003 + 0.042,
            vol_of_vol_dispersion: x1 * 0.02 + 0.35,
            laplace_frequency_u: x2 * 0.5 + 8.0,
            sample_size_n: x3 * 100.0 + 3600.0,
        },
    );

    let guv = ql_models::evaluate_guvenen_limited_stock_market_participation_sdf(
        &ql_models::GuvenenLimitedParticipationConfig {
            stockholder_consumption_share: x0 * -0.015 + 0.32,
            stockholder_eis: x1 * 0.03 + 0.50,
            non_stockholder_eis: x2 * 0.01 + 0.12,
            stockholder_risk_aversion: x3 * 0.3 + 6.0,
            aggregate_output_volatility: x0 * 0.002 + 0.022,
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

def_dual4_benchmark! { benchmark_ireland_macro_no_arbitrage_term_structure_dunn_spatt_callable_refinancing_cost_cap_subrahmanyam_tang_wang_cds_inception_credit_risk_zhu_lian_heston_discrete_variance_swap_ghamami_goldberg_bilateral_collateral_cva_ng_pirrong_fundamentals_metal_spread_engel_exchange_rate_interest_rate_risk_premium_roberts_shortland_hazard_rate_barrier_kou_peng_heyde_external_risk_measure_sadka_illiquidity_permanent_variable_impact_tauchen_todorov_realized_laplace_transform_volatility_guvenen_limited_stock_market_participation_sdf => "124_ireland_macro_no_arbitrage_term_structure_dunn_spatt_callable_refinancing_cost_cap_subrahmanyam_tang_wang_cds_inception_credit_risk_zhu_lian_heston_discrete_variance_swap_ghamami_goldberg_bilateral_collateral_cva_ng_pirrong_fundamentals_metal_spread_engel_exchange_rate_interest_rate_risk_premium_roberts_shortland_hazard_rate_barrier_kou_peng_heyde_external_risk_measure_sadka_illiquidity_permanent_variable_impact_tauchen_todorov_realized_laplace_transform_volatility_guvenen_limited_stock_market_participation_sdf", "Ireland-Macro-Yield-Curve / Dunn-Spatt-Refinancing-Cap / STW-Empty-Creditor-CDS / Zhu-Lian-Discrete-Varswap / Ghamami-Goldberg-Bilateral-CVA / Ng-Pirrong-Metal-Spread / Engel-FX-Risk-Premium / Roberts-Shortland-Hazard-Barrier / KPH-Median-Shortfall-Risk / Sadka-Permanent-Variable-Impact / Tauchen-Todorov-Realized-Laplace / Guvenen-Limited-Participation-SDF AD", 1e-5, ireland_macro_no_arbitrage_term_structure_dunn_spatt_callable_refinancing_cost_cap_subrahmanyam_tang_wang_cds_inception_credit_risk_zhu_lian_heston_discrete_variance_swap_ghamami_goldberg_bilateral_collateral_cva_ng_pirrong_fundamentals_metal_spread_engel_exchange_rate_interest_rate_risk_premium_roberts_shortland_hazard_rate_barrier_kou_peng_heyde_external_risk_measure_sadka_illiquidity_permanent_variable_impact_tauchen_todorov_realized_laplace_transform_volatility_guvenen_limited_stock_market_participation_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn filipovic_trolle_interbank_risk_term_structure_stanton_rational_prepayment_heterogeneous_mbs_shelton_semi_analytic_cdo_saddlepoint_gulisashvili_asymptotic_wing_tail_smile_brigo_capponi_pallavicini_papatheodorou_collateral_cva_telser_futures_trading_storage_equilibrium_mcbrady_mortal_schill_opportunistic_foreign_bond_issuance_cip_wilmott_cliquet_gamma_sensitivity_pricing_balduzzi_lynch_transaction_cost_predictability_allocation_foucault_kadan_kandel_make_take_liquidity_cycles_reiss_asymptotic_equivalence_spectral_volatility_jermann_quadrini_financial_shocks_enforcement_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let ft = ql_curves::evaluate_filipovic_trolle_interbank_risk_term_structure(
        &ql_curves::FilipovicTrolleInterbankSpec {
            initial_default_intensity: x0 * 0.0002 + 0.0025,
            initial_liquidity_spread: x1 * 0.0003 + 0.0040,
            default_mean_reversion: x2 * 0.02 + 0.45,
            liquidity_mean_reversion: x3 * 0.05 + 1.30,
            long_run_default_intensity: T::from_f64(0.0030),
            long_run_liquidity_spread: T::from_f64(0.0025),
            tenor_years: T::from_f64(0.50),
        },
    );

    let stn = ql_fixed_income::evaluate_stanton_rational_prepayment_heterogeneous_mbs(
        &ql_fixed_income::StantonRationalPrepaymentMbsSpec {
            mortgage_coupon_rate: x0 * 0.002 + 0.068,
            current_refinancing_rate: x1 * -0.002 + 0.051,
            mean_transaction_cost: x2 * 0.003 + 0.045,
            transaction_cost_dispersion: x3 * 0.001 + 0.015,
            decision_attention_hazard: x0 * 0.03 + 0.65,
            remaining_maturity_years: T::from_f64(8.0),
        },
    );

    let shl = ql_credit::evaluate_shelton_semi_analytic_cdo_saddlepoint(
        &ql_credit::SheltonSaddlepointCdoSpec {
            expected_portfolio_loss: x1 * 0.003 + 0.030,
            portfolio_loss_volatility: x2 * 0.002 + 0.032,
            portfolio_loss_skewness: x3 * 0.05 + 1.15,
            attachment_point: T::from_f64(0.06),
            detachment_point: x0 * 0.002 + 0.10,
            maturity_years: T::from_f64(5.0),
        },
    );

    let gul = ql_vol::evaluate_gulisashvili_asymptotic_wing_tail_smile(
        &ql_vol::GulisashviliWingTailSmileSpec {
            extreme_log_moneyness: x2 * 0.03 + 0.55,
            tail_critical_moment_p: x3 * 0.3 + 6.50,
            tail_log_exponent_alpha: x0 * -0.1 - 1.80,
            tail_scale_constant: x1 * 0.002 + 0.04,
            maturity_years: T::from_f64(0.50),
        },
    );

    let bcpp = ql_xva::evaluate_brigo_capponi_pallavicini_papatheodorou_collateral_cva(
        &ql_xva::BcppCollateralRehypothecationCvaSpec {
            uncollateralized_epe: x3 * 0.004 + 0.085,
            collateralization_fraction: x0 * 0.02 + 0.80,
            rehypothecation_fraction: x1 * 0.03 + 0.60,
            overcollateralization_ratio: x2 * 0.02 + 0.45,
            counterparty_hazard_rate: x3 * 0.002 + 0.035,
            maturity_years: T::from_f64(4.0),
        },
    );

    let tel = ql_commodities::evaluate_telser_futures_trading_storage_equilibrium(
        &ql_commodities::TelserStorageFuturesEquilibriumSpec {
            spot_price: x0 * 2.0 + 78.0,
            commercial_inventory: x1 * 0.03 + 0.60,
            convenience_scale_alpha: x2 * 0.004 + 0.085,
            storage_cost_slope: x3 * 0.002 + 0.045,
            speculator_risk_aversion: x0 * 0.03 + 0.55,
            spot_volatility: T::from_f64(0.26),
            maturity_years: T::from_f64(0.75),
        },
    );

    let mms = ql_fx::evaluate_mcbrady_mortal_schill_opportunistic_foreign_bond_issuance_cip(
        &ql_fx::McBradyMortalSchillCipIssuanceSpec {
            domestic_credit_spread: x1 * 0.001 + 0.0165,
            foreign_credit_spread: x2 * -0.0005 + 0.0120,
            xccy_basis_swap_spread: x3 * -0.0002 - 0.0020,
            nominal_rate_differential: x0 * 0.001 + 0.0150,
            swap_execution_cost: T::from_f64(0.0008),
        },
    );

    let wil = ql_exotics::evaluate_wilmott_cliquet_gamma_sensitivity_pricing(
        &ql_exotics::WilmottCliquetGammaSpec {
            notional: T::from_f64(100.0),
            local_period_cap: x2 * 0.003 + 0.08,
            forward_atm_volatility: x3 * 0.01 + 0.22,
            forward_skew_slope: x0 * -0.03 - 0.45,
            risk_free_rate: x1 * 0.002 + 0.04,
            reset_period_years: T::from_f64(0.50),
        },
    );

    let bl = ql_portfolio::evaluate_balduzzi_lynch_transaction_cost_predictability_allocation(
        &ql_portfolio::BalduzziLynchTransactionAllocationSpec {
            baseline_excess_return: x3 * 0.002 + 0.06,
            predictor_return_slope: x0 * 0.002 + 0.025,
            current_predictor_z: x1 * 0.05 + 0.80,
            return_volatility: x2 * 0.008 + 0.16,
            proportional_transaction_cost: x3 * 0.0003 + 0.005,
            risk_aversion_gamma: T::from_f64(4.0),
        },
    );

    let fkk = ql_portfolio::evaluate_foucault_kadan_kandel_make_take_liquidity_cycles(
        &ql_portfolio::FoucaultKadanKandelMakeTakeSpec {
            tick_half_spread: x0 * 0.0003 + 0.0050,
            maker_rebate: x1 * 0.0002 + 0.0025,
            taker_fee: x2 * 0.0002 + 0.0030,
            taker_valuation_gain: x3 * 0.0008 + 0.0150,
            maker_monitoring_cost: T::from_f64(0.0012),
        },
    );

    let rss = ql_dml::evaluate_reiss_asymptotic_equivalence_spectral_volatility(
        &ql_dml::ReissSpectralVolatilitySpec {
            spectral_first_mode_sq: x0 * 0.002 + 0.032,
            spectral_second_mode_sq: x1 * 0.002 + 0.038,
            noise_variance: x2 * 0.00001 + 0.0001,
            local_block_count: x3 * 4.0 + 100.0,
            sample_size: T::from_f64(10000.0),
        },
    );

    let jq = ql_models::evaluate_jermann_quadrini_financial_shocks_enforcement_sdf(
        &ql_models::JermannQuadriniFinancialShocksConfig {
            enforcement_capacity_xi: x0 * -0.02 + 0.42,
            equity_payout_adjustment_cost: x1 * 0.10 + 1.85,
            tfp_shock_volatility: x2 * 0.001 + 0.018,
            financial_shock_volatility: x3 * 0.003 + 0.045,
            risk_aversion_gamma: T::from_f64(8.5),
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

def_dual4_benchmark! { benchmark_filipovic_trolle_interbank_risk_term_structure_stanton_rational_prepayment_heterogeneous_mbs_shelton_semi_analytic_cdo_saddlepoint_gulisashvili_asymptotic_wing_tail_smile_brigo_capponi_pallavicini_papatheodorou_collateral_cva_telser_futures_trading_storage_equilibrium_mcbrady_mortal_schill_opportunistic_foreign_bond_issuance_cip_wilmott_cliquet_gamma_sensitivity_pricing_balduzzi_lynch_transaction_cost_predictability_allocation_foucault_kadan_kandel_make_take_liquidity_cycles_reiss_asymptotic_equivalence_spectral_volatility_jermann_quadrini_financial_shocks_enforcement_sdf => "125_filipovic_trolle_interbank_risk_term_structure_stanton_rational_prepayment_heterogeneous_mbs_shelton_semi_analytic_cdo_saddlepoint_gulisashvili_asymptotic_wing_tail_smile_brigo_capponi_pallavicini_papatheodorou_collateral_cva_telser_futures_trading_storage_equilibrium_mcbrady_mortal_schill_opportunistic_foreign_bond_issuance_cip_wilmott_cliquet_gamma_sensitivity_pricing_balduzzi_lynch_transaction_cost_predictability_allocation_foucault_kadan_kandel_make_take_liquidity_cycles_reiss_asymptotic_equivalence_spectral_volatility_jermann_quadrini_financial_shocks_enforcement_sdf", "Filipovic-Trolle-Interbank / Stanton-Prepayment-MBS / Shelton-Saddlepoint-CDO / Gulisashvili-Wing-Smile / BCPP-Rehypothecation-CVA / Telser-Storage-Equilibrium / McBrady-Mortal-Schill-CIP / Wilmott-Cliquet-Gamma / Balduzzi-Lynch-Transaction-Alloc / FKK-Make-Take-Cycles / Reiss-Spectral-Volatility / Jermann-Quadrini-Financial-SDF AD", 1e-5, filipovic_trolle_interbank_risk_term_structure_stanton_rational_prepayment_heterogeneous_mbs_shelton_semi_analytic_cdo_saddlepoint_gulisashvili_asymptotic_wing_tail_smile_brigo_capponi_pallavicini_papatheodorou_collateral_cva_telser_futures_trading_storage_equilibrium_mcbrady_mortal_schill_opportunistic_foreign_bond_issuance_cip_wilmott_cliquet_gamma_sensitivity_pricing_balduzzi_lynch_transaction_cost_predictability_allocation_foucault_kadan_kandel_make_take_liquidity_cycles_reiss_asymptotic_equivalence_spectral_volatility_jermann_quadrini_financial_shocks_enforcement_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn bekaert_engstrom_grenadier_moody_investor_term_structure_jordan_jorgensen_kuipers_callable_puttable_bond_zhang_zhou_zhu_equity_volatility_jump_cds_spread_zheng_kwok_generalized_corridor_variance_swap_crepey_song_immersion_beyond_wrong_way_xva_benth_cartea_kiesel_power_forward_risk_premium_chernov_graveline_zviadadze_fx_crash_jump_intensity_boyarchenko_levendorskii_regular_levy_barrier_artzner_delbaen_eber_heath_ku_multiperiod_coherent_risk_parlour_limit_order_queue_crowding_execution_xiu_high_frequency_qmle_volatility_bekaert_engstrom_xing_uncertainty_risk_aversion_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let beg = ql_curves::evaluate_bekaert_engstrom_grenadier_moody_investor_term_structure(
        &ql_curves::BekaertEngstromGrenadierTermSpec {
            real_consumption_growth: x0 * 0.001 + 0.020,
            expected_inflation: x1 * 0.001 + 0.024,
            investor_risk_aversion_state: x2 * 0.2 + 4.5,
            consumption_volatility: x3 * 0.001 + 0.018,
            inflation_volatility: x0 * 0.001 + 0.014,
            consumption_inflation_corr: T::from_f64(-0.35),
            risk_aversion_mean_reversion: T::from_f64(0.25),
            maturity_years: T::from_f64(10.0),
        },
    );

    let jjk = ql_fixed_income::evaluate_jordan_jorgensen_kuipers_callable_puttable_bond(
        &ql_fixed_income::JordanJorgensenKuipersBondSpec {
            straight_bond_value: x0 * 1.2 + 101.0,
            call_strike_price: x1 * 0.5 + 103.0,
            put_strike_price: x2 * -0.5 + 97.0,
            bond_price_volatility: x3 * 0.008 + 0.12,
            risk_free_rate: T::from_f64(0.04),
            option_horizon_years: T::from_f64(3.0),
        },
    );

    let zzz = ql_credit::evaluate_zhang_zhou_zhu_equity_volatility_jump_cds_spread(
        &ql_credit::ZhangZhouZhuVolatilityJumpCdsSpec {
            firm_leverage_ratio: x1 * 0.02 + 0.45,
            diffusive_equity_volatility: x2 * 0.02 + 0.32,
            equity_jump_volatility: x3 * 0.01 + 0.14,
            negative_jump_tail_intensity: x0 * 0.04 + 0.60,
            loss_given_default: T::from_f64(0.60),
            maturity_years: T::from_f64(5.0),
        },
    );

    let zk = ql_vol::evaluate_zheng_kwok_generalized_corridor_variance_swap(
        &ql_vol::ZhengKwokCorridorVarswapSpec {
            spot_price: x2 * 1.5 + 100.0,
            lower_corridor_barrier: x3 * -0.8 + 85.0,
            upper_corridor_barrier: x0 * 0.8 + 118.0,
            unconditional_variance: x1 * 0.003 + 0.048,
            sampling_interval_years: T::from_f64(0.02),
            maturity_years: T::from_f64(1.0),
        },
    );

    let cs = ql_xva::evaluate_crepey_song_immersion_beyond_wrong_way_xva(
        &ql_xva::CrepeySongImmersionBeyondXvaSpec {
            pre_default_epe: x3 * 3.0 + 100.0,
            default_exposure_jump_ratio: x0 * 0.02 + 0.35,
            counterparty_hazard_rate: x1 * 0.002 + 0.025,
            funding_spread: x2 * 0.0005 + 0.0085,
            counterparty_lgd: T::from_f64(0.60),
            maturity_years: T::from_f64(4.0),
        },
    );

    let bck = ql_commodities::evaluate_benth_cartea_kiesel_power_forward_risk_premium(
        &ql_commodities::BenthCarteaKieselPowerForwardSpec {
            expected_spot_power_price: x0 * 2.0 + 65.0,
            diffusive_spot_volatility: x1 * 0.02 + 0.35,
            spike_jump_intensity: x2 * 0.02 + 0.40,
            mean_spike_jump_size: x3 * 0.03 + 0.55,
            retailer_generator_risk_imbalance: T::from_f64(0.45),
            spike_mean_reversion: T::from_f64(3.50),
            delivery_horizon_years: T::from_f64(0.25),
        },
    );

    let cgz = ql_fx::evaluate_chernov_graveline_zviadadze_fx_crash_jump_intensity(
        &ql_fx::ChernovGravelineZviadadzeFxCrashSpec {
            interest_rate_differential: x1 * 0.002 + 0.035,
            diffusive_fx_volatility: x2 * 0.005 + 0.10,
            baseline_jump_intensity: x3 * 0.008 + 0.12,
            carry_jump_intensity_slope: x0 * 0.2 + 4.5,
            mean_crash_jump_size: T::from_f64(0.14),
            jump_risk_aversion: T::from_f64(5.5),
        },
    );

    let bl = ql_exotics::evaluate_boyarchenko_levendorskii_regular_levy_barrier(
        &ql_exotics::BoyarchenkoLevendorskiLevyBarrierSpec {
            spot_price: x2 * 1.5 + 100.0,
            lower_barrier: x3 * -0.8 + 82.0,
            strike_price: T::from_f64(98.0),
            gaussian_volatility: x0 * 0.01 + 0.22,
            negative_jump_decay_rate: x1 * 0.3 + 8.5,
            risk_free_rate: T::from_f64(0.04),
            maturity_years: T::from_f64(1.0),
        },
    );

    let art = ql_portfolio::evaluate_artzner_delbaen_eber_heath_ku_multiperiod_coherent_risk(
        &ql_portfolio::ArtznerMultiperiodCoherentRiskSpec {
            period_expected_return: x3 * 0.002 + 0.03,
            baseline_period_volatility: x0 * 0.008 + 0.12,
            stressed_period_volatility: x1 * 0.015 + 0.28,
            worst_case_stress_weight: x2 * 0.02 + 0.35,
            tail_risk_multiplier: T::from_f64(2.33),
        },
    );

    let par = ql_portfolio::evaluate_parlour_limit_order_queue_crowding_execution(
        &ql_portfolio::ParlourLimitOrderCrowdingSpec {
            tick_half_spread: x0 * 0.0005 + 0.01,
            own_side_queue_depth: x1 * 0.3 + 6.0,
            opposite_side_queue_depth: x2 * 0.4 + 8.0,
            market_order_arrival_rate: x3 * 0.2 + 4.5,
            trader_urgency_beta: T::from_f64(0.035),
        },
    );

    let xiu =
        ql_dml::evaluate_xiu_high_frequency_qmle_volatility(&ql_dml::XiuHighFrequencyQmleSpec {
            naive_realized_variance: x0 * 0.04 + 0.96,
            negative_first_autocovariance: x1 * 0.000005 + 0.00012,
            sample_size_n: x2 * 100.0 + 3600.0,
            noise_kurtosis_multiplier: x3 * 0.05 + 1.25,
        });

    let bex = ql_models::evaluate_bekaert_engstrom_xing_uncertainty_risk_aversion_sdf(
        &ql_models::BekaertEngstromXingUncertaintyConfig {
            macro_uncertainty_variance: x0 * 0.00003 + 0.0004,
            local_risk_aversion_q: x1 * 0.2 + 3.8,
            uncertainty_persistence: x2 * 0.005 + 0.92,
            risk_aversion_persistence: x3 * 0.005 + 0.88,
            dividend_leverage_phi: T::from_f64(3.2),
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

def_dual4_benchmark! { benchmark_bekaert_engstrom_grenadier_moody_investor_term_structure_jordan_jorgensen_kuipers_callable_puttable_bond_zhang_zhou_zhu_equity_volatility_jump_cds_spread_zheng_kwok_generalized_corridor_variance_swap_crepey_song_immersion_beyond_wrong_way_xva_benth_cartea_kiesel_power_forward_risk_premium_chernov_graveline_zviadadze_fx_crash_jump_intensity_boyarchenko_levendorskii_regular_levy_barrier_artzner_delbaen_eber_heath_ku_multiperiod_coherent_risk_parlour_limit_order_queue_crowding_execution_xiu_high_frequency_qmle_volatility_bekaert_engstrom_xing_uncertainty_risk_aversion_sdf => "126_bekaert_engstrom_grenadier_moody_investor_term_structure_jordan_jorgensen_kuipers_callable_puttable_bond_zhang_zhou_zhu_equity_volatility_jump_cds_spread_zheng_kwok_generalized_corridor_variance_swap_crepey_song_immersion_beyond_wrong_way_xva_benth_cartea_kiesel_power_forward_risk_premium_chernov_graveline_zviadadze_fx_crash_jump_intensity_boyarchenko_levendorskii_regular_levy_barrier_artzner_delbaen_eber_heath_ku_multiperiod_coherent_risk_parlour_limit_order_queue_crowding_execution_xiu_high_frequency_qmle_volatility_bekaert_engstrom_xing_uncertainty_risk_aversion_sdf", "BEG-Moody-Investor-Term / JJK-Callable-Puttable-Bond / ZZZ-Volatility-Jump-CDS / Zheng-Kwok-Corridor-Varswap / Crepey-Song-Beyond-Immersion-XVA / BCK-Power-Forward-Premia / CGZ-FX-Crash-Jump / Boyarchenko-Levendorski-RLPE-Barrier / Artzner-Multiperiod-Bellman-Risk / Parlour-LOB-Queue-Crowding / Xiu-High-Frequency-QMLE / BEX-Uncertainty-Risk-Aversion-SDF AD", 1e-5, bekaert_engstrom_grenadier_moody_investor_term_structure_jordan_jorgensen_kuipers_callable_puttable_bond_zhang_zhou_zhu_equity_volatility_jump_cds_spread_zheng_kwok_generalized_corridor_variance_swap_crepey_song_immersion_beyond_wrong_way_xva_benth_cartea_kiesel_power_forward_risk_premium_chernov_graveline_zviadadze_fx_crash_jump_intensity_boyarchenko_levendorskii_regular_levy_barrier_artzner_delbaen_eber_heath_ku_multiperiod_coherent_risk_parlour_limit_order_queue_crowding_execution_xiu_high_frequency_qmle_volatility_bekaert_engstrom_xing_uncertainty_risk_aversion_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn angelini_nobili_picillo_interbank_borrower_lender_spread_mayers_sequential_financing_convertible_call_hull_predescu_white_structural_passage_cdo_tranche_fukasawa_normalizing_transformation_smile_lou_economic_value_of_collateral_xva_chambers_bailey_periodic_storage_equilibrium_rime_schrimpf_syrstad_segmented_funding_cip_arbitrage_dai_kwok_holder_writer_extendible_option_jagannathan_wang_conditional_human_capital_capm_admati_pfleiderer_intraday_concentrated_trading_mykland_zhang_block_martingale_volatility_efficiency_krusell_smith_wealth_heterogeneity_precautionary_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let anp = ql_curves::evaluate_angelini_nobili_picillo_interbank_borrower_lender_spread(
        &ql_curves::AngeliniNobiliPicilloInterbankSpec {
            aggregate_risk_aversion: x0 * 0.02 + 0.28,
            borrower_credit_weakness: x1 * 0.004 + 0.06,
            lender_liquidity_hoarding: x2 * 0.004 + 0.05,
            loan_tenor_years: x3 * 0.02 + 0.25,
            relationship_lending_discount: T::from_f64(0.15),
        },
    );

    let may = ql_fixed_income::evaluate_mayers_sequential_financing_convertible_call(
        &ql_fixed_income::MayersSequentialConvertibleSpec {
            first_stage_asset_value: x0 * 2.0 + 112.0,
            follow_on_investment_capex: x1 * 1.5 + 40.0,
            conversion_threshold: x2 * 1.0 + 100.0,
            asset_volatility: x3 * 0.015 + 0.28,
            agency_overinvestment_cost: T::from_f64(0.08),
            new_issue_cost_rate: T::from_f64(0.05),
        },
    );

    let hpw = ql_credit::evaluate_hull_predescu_white_structural_passage_cdo_tranche(
        &ql_credit::HullPredescuWhiteStructuralCdoSpec {
            unconditional_default_prob: x1 * 0.003 + 0.055,
            baseline_asset_correlation: x2 * 0.01 + 0.20,
            systemic_stress_corr_increment: x3 * 0.01 + 0.18,
            systemic_factor_realization: x0 * -0.04 - 0.60,
            attachment_point: T::from_f64(0.03),
            loss_given_default: T::from_f64(0.60),
        },
    );

    let fuk = ql_vol::evaluate_fukasawa_normalizing_transformation_smile(
        &ql_vol::FukasawaNormalizingSmileSpec {
            log_moneyness: x2 * -0.01 - 0.15,
            atm_implied_volatility: x3 * 0.01 + 0.20,
            atm_smile_skew: x0 * -0.02 - 0.25,
            atm_smile_curvature: x1 * 0.03 + 0.40,
            maturity_years: T::from_f64(0.50),
        },
    );

    let lou = ql_xva::evaluate_lou_economic_value_of_collateral_xva(
        &ql_xva::LouEconomicCollateralValueSpec {
            expected_collateral_balance: x3 * 3.0 + 100.0,
            ois_rate: x0 * 0.002 + 0.035,
            csa_collateral_rate: x1 * 0.002 + 0.037,
            bank_funding_spread: x2 * 0.0005 + 0.0095,
            collateral_encumbrance_haircut: T::from_f64(0.20),
            maturity_years: T::from_f64(4.0),
        },
    );

    let cb = ql_commodities::evaluate_chambers_bailey_periodic_storage_equilibrium(
        &ql_commodities::ChambersBaileyStorageSpec {
            available_supply_z: x0 * 0.05 + 1.35,
            seasonal_stockout_threshold: x1 * 0.03 + 1.00,
            stockout_threshold_price: x2 * 2.0 + 92.0,
            inverse_demand_elasticity: x3 * 0.03 + 0.65,
            physical_storage_cost: T::from_f64(2.20),
        },
    );

    let rss = ql_fx::evaluate_rime_schrimpf_syrstad_segmented_funding_cip_arbitrage(
        &ql_fx::RimeSchrimpfSyrstadCipSpec {
            ois_cip_basis_magnitude: x1 * 0.0003 + 0.0038,
            marginal_usd_cp_funding_spread: x2 * 0.0002 + 0.0022,
            foreign_cb_deposit_spread: x3 * 0.0001 + 0.0005,
            balance_sheet_leverage_charge: x0 * 0.0001 + 0.0014,
            bank_funding_dispersion: T::from_f64(0.0012),
        },
    );

    let dk = ql_exotics::evaluate_dai_kwok_holder_writer_extendible_option(
        &ql_exotics::DaiKwokExtendibleOptionSpec {
            spot_price: x2 * 1.5 + 100.0,
            initial_strike_k1: x3 * 0.8 + 102.0,
            extended_strike_k2: x0 * 0.8 + 104.0,
            extension_fee: T::from_f64(1.50),
            volatility: x1 * 0.015 + 0.24,
            risk_free_rate: T::from_f64(0.04),
        },
    );

    let jw = ql_portfolio::evaluate_jagannathan_wang_conditional_human_capital_capm(
        &ql_portfolio::JagannathanWangConditionalCapmSpec {
            unconditional_market_beta: x3 * 0.05 + 1.15,
            beta_premium_sensitivity: x0 * 0.5 + 12.0,
            labor_income_beta: x1 * 0.03 + 0.45,
            unconditional_market_premium: x2 * 0.002 + 0.06,
            market_premium_variance: T::from_f64(0.0012),
            labor_income_risk_premium: T::from_f64(0.025),
        },
    );

    let ap = ql_portfolio::evaluate_admati_pfleiderer_intraday_concentrated_trading(
        &ql_portfolio::AdmatiPfleidererIntradaySpec {
            fundamental_innovation_variance: x0 * 0.002 + 0.04,
            baseline_noise_variance: x1 * 0.1 + 1.50,
            discretionary_clustered_variance: x2 * 0.2 + 3.50,
            informed_trader_count: x3 * 0.2 + 4.0,
            information_acquisition_cost: T::from_f64(0.008),
        },
    );

    let mz = ql_dml::evaluate_mykland_zhang_block_martingale_volatility_efficiency(
        &ql_dml::MyklandZhangBlockMartingaleSpec {
            unweighted_realized_variance: x0 * 0.002 + 0.038,
            realized_quarticity: x1 * 0.0002 + 0.0022,
            block_observation_size: x2 * 0.8 + 15.0,
            sample_size_n: x3 * 50.0 + 1950.0,
        },
    );

    let ks = ql_models::evaluate_krusell_smith_wealth_heterogeneity_precautionary_sdf(
        &ql_models::KrusellSmithHeterogeneityConfig {
            aggregate_capital_output_ratio: x0 * 0.10 + 3.10,
            constrained_household_share: x1 * 0.01 + 0.22,
            idiosyncratic_income_volatility: x2 * 0.01 + 0.14,
            aggregate_tfp_volatility: x3 * 0.001 + 0.018,
            risk_aversion_gamma: T::from_f64(4.5),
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

def_dual4_benchmark! { benchmark_angelini_nobili_picillo_interbank_borrower_lender_spread_mayers_sequential_financing_convertible_call_hull_predescu_white_structural_passage_cdo_tranche_fukasawa_normalizing_transformation_smile_lou_economic_value_of_collateral_xva_chambers_bailey_periodic_storage_equilibrium_rime_schrimpf_syrstad_segmented_funding_cip_arbitrage_dai_kwok_holder_writer_extendible_option_jagannathan_wang_conditional_human_capital_capm_admati_pfleiderer_intraday_concentrated_trading_mykland_zhang_block_martingale_volatility_efficiency_krusell_smith_wealth_heterogeneity_precautionary_sdf => "127_angelini_nobili_picillo_interbank_borrower_lender_spread_mayers_sequential_financing_convertible_call_hull_predescu_white_structural_passage_cdo_tranche_fukasawa_normalizing_transformation_smile_lou_economic_value_of_collateral_xva_chambers_bailey_periodic_storage_equilibrium_rime_schrimpf_syrstad_segmented_funding_cip_arbitrage_dai_kwok_holder_writer_extendible_option_jagannathan_wang_conditional_human_capital_capm_admati_pfleiderer_intraday_concentrated_trading_mykland_zhang_block_martingale_volatility_efficiency_krusell_smith_wealth_heterogeneity_precautionary_sdf", "ANP-Interbank-Spread / Mayers-Sequential-Convertible / HPW-Structural-Passage-CDO / Fukasawa-Normalizing-Smile / Lou-Economic-Collateral-XVA / Chambers-Bailey-Storage / RSS-Segmented-Funding-CIP / Dai-Kwok-Extendible-Option / Jagannathan-Wang-Cond-CAPM / Admati-Pfleiderer-Intraday / Mykland-Zhang-Block-Martingale / Krusell-Smith-Heterogeneity-SDF AD", 1e-5, angelini_nobili_picillo_interbank_borrower_lender_spread_mayers_sequential_financing_convertible_call_hull_predescu_white_structural_passage_cdo_tranche_fukasawa_normalizing_transformation_smile_lou_economic_value_of_collateral_xva_chambers_bailey_periodic_storage_equilibrium_rime_schrimpf_syrstad_segmented_funding_cip_arbitrage_dai_kwok_holder_writer_extendible_option_jagannathan_wang_conditional_human_capital_capm_admati_pfleiderer_intraday_concentrated_trading_mykland_zhang_block_martingale_volatility_efficiency_krusell_smith_wealth_heterogeneity_precautionary_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn jardet_monfort_pegoraro_near_cointegrated_term_structure_king_callable_coupon_bond_agency_tax_value_acharya_johnson_informed_bank_cds_lead_lag_broadie_kaya_exact_affine_integrated_variance_gregory_two_faced_bilateral_counterparty_cva_cartea_villaplana_demand_capacity_power_forward_pasquariello_central_bank_intervention_microstructure_fx_rich_mathematical_foundations_barrier_rebate_option_rockafellar_uryasev_zabarankin_generalized_deviation_capm_biais_martimort_rochet_competing_liquidity_supply_linton_whang_quantilogram_directional_predictability_carlson_fisher_giammarino_operating_leverage_growth_option_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let jmp = ql_curves::evaluate_jardet_monfort_pegoraro_near_cointegrated_term_structure(
        &ql_curves::JardetMonfortPegoraroTermStructureSpec {
            short_rate_level: x0 * 0.002 + 0.038,
            long_short_spread: x1 * 0.001 + 0.014,
            near_cointegration_weight: x2 * 0.02 + 0.68,
            stationary_persistence: x3 * 0.01 + 0.86,
            macro_risk_price: T::from_f64(0.24),
            maturity_years: T::from_f64(10.0),
        },
    );

    let king = ql_fixed_income::evaluate_king_callable_coupon_bond_agency_tax_value(
        &ql_fixed_income::KingCallableBondAgencyTaxSpec {
            straight_coupon_bond_price: x0 * 1.2 + 104.5,
            effective_call_price: x1 * 0.8 + 102.0,
            bond_return_volatility: x2 * 0.008 + 0.11,
            tax_advantage_differential: x3 * 0.004 + 0.08,
            agency_cost_mitigation_rate: T::from_f64(0.12),
            call_horizon_years: T::from_f64(4.0),
        },
    );

    let aj = ql_credit::evaluate_acharya_johnson_informed_bank_cds_lead_lag(
        &ql_credit::AcharyaJohnsonInformedCdsSpec {
            public_cds_spread_bps: x1 * 5.0 + 145.0,
            relationship_bank_count: x2 * 0.5 + 12.0,
            credit_deterioration_intensity: x3 * 0.02 + 0.35,
            cds_market_liquidity_depth: x0 * 0.03 + 0.80,
            equity_noise_to_signal_ratio: T::from_f64(1.25),
        },
    );

    let bk = ql_vol::evaluate_broadie_kaya_exact_affine_integrated_variance(
        &ql_vol::BroadieKayaAffineVarianceSpec {
            initial_variance: x2 * 0.002 + 0.042,
            terminal_variance: x3 * 0.003 + 0.050,
            long_run_variance: x0 * 0.002 + 0.045,
            mean_reversion_speed: x1 * 0.10 + 2.20,
            vol_of_var: T::from_f64(0.38),
            horizon_years: T::from_f64(1.0),
        },
    );

    let greg = ql_xva::evaluate_gregory_two_faced_bilateral_counterparty_cva(
        &ql_xva::GregoryTwoFacedBilateralCvaSpec {
            expected_positive_exposure: x3 * 0.004 + 0.075,
            expected_negative_exposure: x0 * 0.003 + 0.068,
            counterparty_hazard_rate: x1 * 0.002 + 0.024,
            institution_hazard_rate: x2 * 0.001 + 0.016,
            default_correlation: T::from_f64(0.28),
            maturity_years: T::from_f64(5.0),
        },
    );

    let cv = ql_commodities::evaluate_cartea_villaplana_demand_capacity_power_forward(
        &ql_commodities::CarteaVillaplanaDemandCapacitySpec {
            expected_demand_load: x0 * 0.03 + 1.15,
            available_generation_capacity: x1 * 0.03 + 1.35,
            demand_volatility: x2 * 0.01 + 0.18,
            capacity_volatility: x3 * 0.008 + 0.12,
            capacity_market_price_of_risk: T::from_f64(-0.40),
            supply_stack_convexity: T::from_f64(2.40),
        },
    );

    let pasq = ql_fx::evaluate_pasquariello_central_bank_intervention_microstructure_fx(
        &ql_fx::PasquarielloCentralBankFxSpec {
            intervention_order_size: x1 * 0.08 + 1.50,
            policy_signal_precision: x2 * 0.04 + 0.65,
            competing_informed_dealers: x3 * 0.3 + 8.0,
            liquidity_flow_volatility: x0 * 0.10 + 2.20,
            dealer_inventory_aversion: T::from_f64(0.18),
        },
    );

    let rich = ql_exotics::evaluate_rich_mathematical_foundations_barrier_rebate_option(
        &ql_exotics::RichBarrierRebateOptionSpec {
            spot_price: x2 * 1.5 + 105.0,
            lower_barrier: x3 * 0.8 + 88.0,
            strike_price: x0 * 0.8 + 100.0,
            knock_out_cash_rebate: T::from_f64(6.50),
            volatility: x1 * 0.012 + 0.24,
            risk_free_rate: T::from_f64(0.045),
            maturity_years: T::from_f64(1.0),
        },
    );

    let ruz = ql_portfolio::evaluate_rockafellar_uryasev_zabarankin_generalized_deviation_capm(
        &ql_portfolio::RockafellarUryasevZabarankinDeviationSpec {
            asset_volatility: x3 * 0.01 + 0.22,
            market_volatility: x0 * 0.008 + 0.16,
            market_correlation: x1 * 0.02 + 0.65,
            downside_tail_asymmetry: x2 * 0.02 + 0.28,
            market_risk_premium: T::from_f64(0.065),
        },
    );

    let bmr = ql_portfolio::evaluate_biais_martimort_rochet_competing_liquidity_supply(
        &ql_portfolio::BiaisMartimortRochetLiquiditySupplySpec {
            competing_liquidity_providers: x0 * 0.2 + 5.0,
            adverse_selection_volatility: x1 * 0.002 + 0.025,
            dealer_inventory_curvature: x2 * 0.02 + 0.40,
            institutional_order_quantity: x3 * 0.08 + 1.80,
            hedging_motive_dispersion: T::from_f64(1.20),
        },
    );

    let lw = ql_dml::evaluate_linton_whang_quantilogram_directional_predictability(
        &ql_dml::LintonWhangQuantilogramSpec {
            quantile_alpha: x0 * 0.004 + 0.10,
            joint_tail_hit_rate: x1 * 0.0008 + 0.0185,
            lag_decay_rate: x2 * 0.015 + 0.78,
            sample_size_t: x3 * 60.0 + 2500.0,
            portmanteau_lag_count: T::from_f64(10.0),
        },
    );

    let cfg_m = ql_models::evaluate_carlson_fisher_giammarino_operating_leverage_growth_option_sdf(
        &ql_models::CarlsonFisherGiammarinoLeverageConfig {
            unlevered_asset_beta: x0 * 0.03 + 0.85,
            operating_fixed_cost_ratio: x1 * 0.02 + 0.34,
            growth_option_value_share: x2 * 0.015 + 0.24,
            growth_option_elasticity: x3 * 0.05 + 1.85,
            aggregate_market_risk_premium: T::from_f64(0.062),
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

def_dual4_benchmark! { benchmark_jardet_monfort_pegoraro_near_cointegrated_term_structure_king_callable_coupon_bond_agency_tax_value_acharya_johnson_informed_bank_cds_lead_lag_broadie_kaya_exact_affine_integrated_variance_gregory_two_faced_bilateral_counterparty_cva_cartea_villaplana_demand_capacity_power_forward_pasquariello_central_bank_intervention_microstructure_fx_rich_mathematical_foundations_barrier_rebate_option_rockafellar_uryasev_zabarankin_generalized_deviation_capm_biais_martimort_rochet_competing_liquidity_supply_linton_whang_quantilogram_directional_predictability_carlson_fisher_giammarino_operating_leverage_growth_option_sdf => "128_jardet_monfort_pegoraro_near_cointegrated_term_structure_king_callable_coupon_bond_agency_tax_value_acharya_johnson_informed_bank_cds_lead_lag_broadie_kaya_exact_affine_integrated_variance_gregory_two_faced_bilateral_counterparty_cva_cartea_villaplana_demand_capacity_power_forward_pasquariello_central_bank_intervention_microstructure_fx_rich_mathematical_foundations_barrier_rebate_option_rockafellar_uryasev_zabarankin_generalized_deviation_capm_biais_martimort_rochet_competing_liquidity_supply_linton_whang_quantilogram_directional_predictability_carlson_fisher_giammarino_operating_leverage_growth_option_sdf", "JMP-Near-Cointegrated-Yield / King-Callable-Agency-Tax / Acharya-Johnson-Informed-CDS / Broadie-Kaya-Affine-Variance / Gregory-Two-Faced-BCVA / Cartea-Villaplana-Demand-Capacity / Pasquariello-Central-Bank-FX / Rich-Barrier-Rebate-Option / RUZ-Generalized-Deviation-CAPM / BMR-Competing-Liquidity-Supply / Linton-Whang-Quantilogram / CFG-Operating-Leverage-SDF AD", 1e-5, jardet_monfort_pegoraro_near_cointegrated_term_structure_king_callable_coupon_bond_agency_tax_value_acharya_johnson_informed_bank_cds_lead_lag_broadie_kaya_exact_affine_integrated_variance_gregory_two_faced_bilateral_counterparty_cva_cartea_villaplana_demand_capacity_power_forward_pasquariello_central_bank_intervention_microstructure_fx_rich_mathematical_foundations_barrier_rebate_option_rockafellar_uryasev_zabarankin_generalized_deviation_capm_biais_martimort_rochet_competing_liquidity_supply_linton_whang_quantilogram_directional_predictability_carlson_fisher_giammarino_operating_leverage_growth_option_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn bech_klee_fed_funds_bargaining_basis_archer_ling_mcgill_collateral_income_constrained_mbs_herbertsson_matrix_analytic_contagion_cdo_tranche_tehranchi_long_maturity_asymptotic_smile_lomibao_zhu_conditional_valuation_bridge_cva_considine_larson_inventory_uncertainty_convenience_yield_akram_rime_sarno_high_frequency_cip_arbitrage_bernard_boyle_vanduffel_cost_efficient_payoff_campbell_chan_viceira_multivariate_strategic_allocation_glosten_open_limit_order_book_upper_tail_spread_corsi_audrino_reno_har_realized_volatility_cascade_yogo_nonseparable_durable_consumption_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let bk = ql_curves::evaluate_bech_klee_fed_funds_bargaining_basis(
        &ql_curves::BechKleeFedFundsBargainingSpec {
            ioer_rate: x0 * 0.002 + 0.045,
            discount_window_rate: x1 * 0.002 + 0.0525,
            bank_bargaining_power: x2 * 0.02 + 0.62,
            reserve_scarcity_probability: x3 * 0.015 + 0.25,
            gse_lending_market_share: T::from_f64(0.58),
        },
    );

    let alm = ql_fixed_income::evaluate_archer_ling_mcgill_collateral_income_constrained_mbs(
        &ql_fixed_income::ArcherLingMcGillConstrainedMbsSpec {
            refinancing_rate_incentive: x0 * 0.001 + 0.014,
            current_ltv_ratio: x1 * 0.02 + 0.82,
            payment_to_income_ratio: x2 * 0.01 + 0.29,
            baseline_mobility_turnover: x3 * 0.003 + 0.065,
            remaining_maturity_years: T::from_f64(12.0),
        },
    );

    let herb = ql_credit::evaluate_herbertsson_matrix_analytic_contagion_cdo_tranche(
        &ql_credit::HerbertssonMatrixContagionCdoSpec {
            baseline_hazard_rate: x1 * 0.001 + 0.012,
            contagion_jump_intensity: x2 * 0.0005 + 0.0085,
            tranche_attachment: x3 * 0.002 + 0.06,
            tranche_width: T::from_f64(0.04),
            loss_given_default: x0 * 0.02 + 0.60,
            maturity_years: T::from_f64(5.0),
        },
    );

    let tehr = ql_vol::evaluate_tehranchi_long_maturity_asymptotic_smile(
        &ql_vol::TehranchiLongMaturitySmileSpec {
            asymptotic_infinite_variance: x2 * 0.002 + 0.042,
            log_moneyness_k: x3 * -0.01 - 0.20,
            cumulant_skewness_rate: x0 * -0.001 - 0.015,
            finite_maturity_offset_c1: x1 * 0.002 + 0.028,
            maturity_years: T::from_f64(5.0),
        },
    );

    let lz = ql_xva::evaluate_lomibao_zhu_conditional_valuation_bridge_cva(
        &ql_xva::LomibaoZhuConditionalBridgeCvaSpec {
            terminal_node_exposure: x3 * 0.5 + 12.5,
            initial_node_exposure: x0 * 0.3 + 8.0,
            bridge_exposure_volatility: x1 * 0.015 + 0.26,
            counterparty_hazard_rate: x2 * 0.002 + 0.022,
            loss_given_default: T::from_f64(0.60),
            bridge_horizon_years: T::from_f64(2.0),
        },
    );

    let cl = ql_commodities::evaluate_considine_larson_inventory_uncertainty_convenience_yield(
        &ql_commodities::ConsidineLarsonInventoryUncertaintySpec {
            spot_oil_price: x0 * 2.0 + 78.0,
            normalized_inventory_ratio: x1 * 0.03 + 0.88,
            oil_price_volatility: x2 * 0.02 + 0.34,
            marginal_storage_cost_rate: x3 * 0.003 + 0.065,
            maturity_years: T::from_f64(0.50),
        },
    );

    let ars = ql_fx::evaluate_akram_rime_sarno_high_frequency_cip_arbitrage(
        &ql_fx::AkramRimeSarnoHighFrequencyCipSpec {
            midpoint_cip_deviation_bps: x1 * 0.30 + 6.80,
            round_trip_bid_ask_cost_bps: x2 * 0.10 + 2.40,
            quote_update_frequency_hz: x3 * 0.20 + 4.50,
            arbitrageur_arrival_intensity: x0 * 0.10 + 1.80,
            intraday_fx_volatility: T::from_f64(0.095),
        },
    );

    let bbv = ql_exotics::evaluate_bernard_boyle_vanduffel_cost_efficient_payoff(
        &ql_exotics::BernardBoyleVanduffelCostEfficientSpec {
            spot_price: x2 * 1.5 + 100.0,
            physical_drift_mu: x3 * 0.003 + 0.085,
            risk_free_rate: x0 * 0.001 + 0.035,
            volatility: x1 * 0.01 + 0.20,
            path_payoff_terminal_correlation: T::from_f64(0.84),
            horizon_years: T::from_f64(1.0),
        },
    );

    let ccv = ql_portfolio::evaluate_campbell_chan_viceira_multivariate_strategic_allocation(
        &ql_portfolio::CampbellChanViceiraStrategicSpec {
            expected_excess_return: x3 * 0.003 + 0.068,
            return_volatility: x0 * 0.008 + 0.165,
            relative_risk_aversion: x1 * 0.2 + 5.0,
            discount_rate_mean_reversion_cov: x2 * 0.02 + 0.42,
            predictor_persistence_phi: T::from_f64(0.92),
        },
    );

    let glos = ql_portfolio::evaluate_glosten_open_limit_order_book_upper_tail_spread(
        &ql_portfolio::GlostenOpenLimitOrderBookSpec {
            fundamental_value_volatility: x0 * 0.004 + 0.08,
            adverse_selection_intensity: x1 * 0.02 + 0.36,
            order_size_decay_lambda: x2 * 0.02 + 0.55,
            executed_order_quantity: x3 * 0.10 + 2.20,
        },
    );

    let car = ql_dml::evaluate_corsi_audrino_reno_har_realized_volatility_cascade(
        &ql_dml::CorsiAudrinoRenoHarCascadeSpec {
            daily_realized_vol: x0 * 0.01 + 0.19,
            weekly_realized_vol: x1 * 0.008 + 0.175,
            monthly_realized_vol: x2 * 0.006 + 0.162,
            negative_return_leverage_shock: x3 * 0.002 + 0.018,
            cascade_persistence_sum: T::from_f64(0.94),
        },
    );

    let yogo = ql_models::evaluate_yogo_nonseparable_durable_consumption_sdf(
        &ql_models::YogoNonseparableDurableConfig {
            nondurable_consumption_cov: x0 * 0.0002 + 0.0022,
            durable_consumption_cov: x1 * 0.0003 + 0.0038,
            wealth_portfolio_cov: x2 * 0.002 + 0.028,
            risk_aversion_gamma: x3 * 0.5 + 18.0,
            durable_nondurable_complementarity: T::from_f64(0.78),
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

def_dual4_benchmark! { benchmark_bech_klee_fed_funds_bargaining_basis_archer_ling_mcgill_collateral_income_constrained_mbs_herbertsson_matrix_analytic_contagion_cdo_tranche_tehranchi_long_maturity_asymptotic_smile_lomibao_zhu_conditional_valuation_bridge_cva_considine_larson_inventory_uncertainty_convenience_yield_akram_rime_sarno_high_frequency_cip_arbitrage_bernard_boyle_vanduffel_cost_efficient_payoff_campbell_chan_viceira_multivariate_strategic_allocation_glosten_open_limit_order_book_upper_tail_spread_corsi_audrino_reno_har_realized_volatility_cascade_yogo_nonseparable_durable_consumption_sdf => "129_bech_klee_fed_funds_bargaining_basis_archer_ling_mcgill_collateral_income_constrained_mbs_herbertsson_matrix_analytic_contagion_cdo_tranche_tehranchi_long_maturity_asymptotic_smile_lomibao_zhu_conditional_valuation_bridge_cva_considine_larson_inventory_uncertainty_convenience_yield_akram_rime_sarno_high_frequency_cip_arbitrage_bernard_boyle_vanduffel_cost_efficient_payoff_campbell_chan_viceira_multivariate_strategic_allocation_glosten_open_limit_order_book_upper_tail_spread_corsi_audrino_reno_har_realized_volatility_cascade_yogo_nonseparable_durable_consumption_sdf", "Bech-Klee-Fed-Funds / ALM-Constrained-MBS / Herbertsson-Contagion-CDO / Tehranchi-Long-Maturity-Smile / Lomibao-Zhu-Bridge-CVA / Considine-Larson-Oil-CY / ARS-High-Frequency-CIP / BBV-Cost-Efficient-Payoff / CCV-Strategic-Allocation / Glosten-Open-LOB-Spread / CAR-HAR-Cascade-Vol / Yogo-Durable-Consumption-SDF AD", 1e-5, bech_klee_fed_funds_bargaining_basis_archer_ling_mcgill_collateral_income_constrained_mbs_herbertsson_matrix_analytic_contagion_cdo_tranche_tehranchi_long_maturity_asymptotic_smile_lomibao_zhu_conditional_valuation_bridge_cva_considine_larson_inventory_uncertainty_convenience_yield_akram_rime_sarno_high_frequency_cip_arbitrage_bernard_boyle_vanduffel_cost_efficient_payoff_campbell_chan_viceira_multivariate_strategic_allocation_glosten_open_limit_order_book_upper_tail_spread_corsi_audrino_reno_har_realized_volatility_cascade_yogo_nonseparable_durable_consumption_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn bansal_zhou_regime_switching_term_structure_asquith_mullins_convertible_call_cash_flow_advantage_carr_wu_joint_stock_option_cds_valuation_crosby_davis_ratio_generalized_variance_swap_kenyon_post_crisis_stochastic_basis_xva_knittel_roberts_restructured_electricity_jump_garch_christiansen_ranaldo_soderlind_regime_fx_carry_beta_andersen_brotherton_ratcliffe_exact_barrier_bridge_huberman_kandel_mean_variance_spanning_test_hendershott_menkveld_intermediary_price_pressure_todorov_bollerslev_disentangled_continuous_jump_beta_pastor_veronesi_technological_revolution_adoption_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let bz = ql_curves::evaluate_bansal_zhou_regime_switching_term_structure(
        &ql_curves::BansalZhouRegimeTermStructureSpec {
            normal_regime_short_rate: x0 * 0.002 + 0.036,
            stress_regime_short_rate: x1 * 0.003 + 0.058,
            stress_regime_probability: x2 * 0.015 + 0.28,
            regime_shift_risk_price: x3 * 0.02 + 0.35,
            factor_mean_reversion: T::from_f64(0.42),
            maturity_years: T::from_f64(7.0),
        },
    );

    let am = ql_fixed_income::evaluate_asquith_mullins_convertible_call_cash_flow_advantage(
        &ql_fixed_income::AsquithMullinsConvertibleCallSpec {
            conversion_value: x0 * 2.0 + 122.0,
            effective_call_price: x1 * 1.0 + 104.0,
            convertible_coupon_rate: x2 * 0.002 + 0.065,
            equity_dividend_yield: x3 * 0.001 + 0.028,
            corporate_tax_rate: T::from_f64(0.25),
            notice_period_volatility: T::from_f64(0.26),
        },
    );

    let cw = ql_credit::evaluate_carr_wu_joint_stock_option_cds_valuation(
        &ql_credit::CarrWuJointOptionCdsSpec {
            diffusive_equity_volatility: x1 * 0.015 + 0.30,
            default_arrival_intensity: x2 * 0.002 + 0.024,
            hazard_variance_co_movement: x3 * 0.02 + 0.45,
            put_moneyness_ratio: x0 * -0.01 + 0.80,
            bond_recovery_rate: T::from_f64(0.40),
            maturity_years: T::from_f64(1.0),
        },
    );

    let cd = ql_vol::evaluate_crosby_davis_ratio_generalized_variance_swap(
        &ql_vol::CrosbyDavisRatioVarswapSpec {
            primary_asset_variance: x2 * 0.003 + 0.048,
            numeraire_asset_variance: x3 * 0.002 + 0.032,
            cross_asset_correlation: x0 * -0.02 + 0.55,
            ratio_power_weight_p: x1 * 0.02 + 0.40,
            maturity_years: T::from_f64(1.0),
        },
    );

    let ken = ql_xva::evaluate_kenyon_post_crisis_stochastic_basis_xva(
        &ql_xva::KenyonPostCrisisBasisXvaSpec {
            ois_discount_rate: x3 * 0.001 + 0.034,
            libor_ois_basis_spread: x0 * 0.0003 + 0.0042,
            basis_spread_volatility: x1 * 0.0002 + 0.0028,
            basis_hazard_correlation: x2 * 0.02 + 0.62,
            counterparty_hazard_rate: T::from_f64(0.025),
            maturity_years: T::from_f64(5.0),
        },
    );

    let kr = ql_commodities::evaluate_knittel_roberts_restructured_electricity_jump_garch(
        &ql_commodities::KnittelRobertsElectricityJumpSpec {
            seasonal_baseline_price: x0 * 1.5 + 54.0,
            positive_demand_shock: x1 * 0.02 + 0.28,
            inverse_leverage_asymmetry: x2 * 0.02 + 0.42,
            peak_hour_jump_intensity: x3 * 0.01 + 0.18,
            mean_spike_jump_size: T::from_f64(85.0),
        },
    );

    let crs = ql_fx::evaluate_christiansen_ranaldo_soderlind_regime_fx_carry_beta(
        &ql_fx::ChristiansenRanaldoSoderlindCarrySpec {
            tranquil_equity_beta: x1 * 0.01 + 0.15,
            crisis_equity_beta_increment: x2 * 0.03 + 0.68,
            fx_volatility_regime_gap: x3 * 0.005 + 0.04,
            transition_steepness: x0 * 0.5 + 12.0,
            equity_risk_premium: T::from_f64(0.065),
        },
    );

    let abr = ql_exotics::evaluate_andersen_brotherton_ratcliffe_exact_barrier_bridge(
        &ql_exotics::AndersenBrothertonRatcliffeBarrierSpec {
            initial_spot_price: x2 * 1.0 + 100.0,
            terminal_step_price: x3 * 1.0 + 108.0,
            upper_knockout_barrier: x0 * 1.5 + 116.0,
            local_volatility: x1 * 0.01 + 0.24,
            step_horizon_years: T::from_f64(0.25),
            endpoint_option_payoff: T::from_f64(12.0),
        },
    );

    let hk = ql_portfolio::evaluate_huberman_kandel_mean_variance_spanning_test(
        &ql_portfolio::HubermanKandelSpanningSpec {
            regression_alpha_intercept: x3 * 0.001 + 0.018,
            beta_sum_deviation_from_unity: x0 * 0.01 + 0.14,
            residual_idiosyncratic_variance: x1 * 0.001 + 0.016,
            benchmark_squared_sharpe: x2 * 0.01 + 0.24,
            sample_size_t: T::from_f64(180.0),
        },
    );

    let hm = ql_portfolio::evaluate_hendershott_menkveld_intermediary_price_pressure(
        &ql_portfolio::HendershottMenkveldPricePressureSpec {
            intermediary_inventory_imbalance: x0 * 0.20 + 4.50,
            risk_aversion_fundamental_var: x1 * 0.0003 + 0.0048,
            inventory_ar1_persistence: x2 * 0.02 + 0.72,
            daily_discount_rate: x3 * 0.002 + 0.04,
        },
    );

    let tb = ql_dml::evaluate_todorov_bollerslev_disentangled_continuous_jump_beta(
        &ql_dml::TodorovBollerslevJumpBetaSpec {
            truncated_continuous_covariation: x0 * 0.001 + 0.024,
            truncated_market_continuous_variance: x1 * 0.001 + 0.022,
            quartic_cojump_variation: x2 * 0.00003 + 0.00042,
            quartic_market_jump_variation: x3 * 0.00002 + 0.00031,
            jump_to_continuous_premium_ratio: T::from_f64(1.65),
        },
    );

    let pv = ql_models::evaluate_pastor_veronesi_technological_revolution_adoption_sdf(
        &ql_models::PastorVeronesiTechnologicalConfig {
            posterior_productivity_mean: x0 * 0.002 + 0.032,
            learning_uncertainty_variance: x1 * 0.001 + 0.018,
            economy_adoption_share: x2 * 0.02 + 0.42,
            risk_aversion_gamma: x3 * 0.2 + 4.0,
            fundamental_volatility: T::from_f64(0.15),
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

def_dual4_benchmark! { benchmark_bansal_zhou_regime_switching_term_structure_asquith_mullins_convertible_call_cash_flow_advantage_carr_wu_joint_stock_option_cds_valuation_crosby_davis_ratio_generalized_variance_swap_kenyon_post_crisis_stochastic_basis_xva_knittel_roberts_restructured_electricity_jump_garch_christiansen_ranaldo_soderlind_regime_fx_carry_beta_andersen_brotherton_ratcliffe_exact_barrier_bridge_huberman_kandel_mean_variance_spanning_test_hendershott_menkveld_intermediary_price_pressure_todorov_bollerslev_disentangled_continuous_jump_beta_pastor_veronesi_technological_revolution_adoption_sdf => "130_bansal_zhou_regime_switching_term_structure_asquith_mullins_convertible_call_cash_flow_advantage_carr_wu_joint_stock_option_cds_valuation_crosby_davis_ratio_generalized_variance_swap_kenyon_post_crisis_stochastic_basis_xva_knittel_roberts_restructured_electricity_jump_garch_christiansen_ranaldo_soderlind_regime_fx_carry_beta_andersen_brotherton_ratcliffe_exact_barrier_bridge_huberman_kandel_mean_variance_spanning_test_hendershott_menkveld_intermediary_price_pressure_todorov_bollerslev_disentangled_continuous_jump_beta_pastor_veronesi_technological_revolution_adoption_sdf", "Bansal-Zhou-Regime-Yield / Asquith-Mullins-Convertible-Call / Carr-Wu-Joint-Option-CDS / Crosby-Davis-Ratio-Varswap / Kenyon-Post-Crisis-Basis-XVA / Knittel-Roberts-Electricity-Jump / CRS-Regime-FX-Carry / ABR-Exact-Barrier-Bridge / Huberman-Kandel-Spanning / Hendershott-Menkveld-Price-Pressure / Todorov-Bollerslev-Jump-Beta / Pastor-Veronesi-Tech-Adoption-SDF AD", 1e-5, bansal_zhou_regime_switching_term_structure_asquith_mullins_convertible_call_cash_flow_advantage_carr_wu_joint_stock_option_cds_valuation_crosby_davis_ratio_generalized_variance_swap_kenyon_post_crisis_stochastic_basis_xva_knittel_roberts_restructured_electricity_jump_garch_christiansen_ranaldo_soderlind_regime_fx_carry_beta_andersen_brotherton_ratcliffe_exact_barrier_bridge_huberman_kandel_mean_variance_spanning_test_hendershott_menkveld_intermediary_price_pressure_todorov_bollerslev_disentangled_continuous_jump_beta_pastor_veronesi_technological_revolution_adoption_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn hamilton_daily_reserve_maintenance_fed_funds_mattey_wallace_housing_price_dispersion_mbs_burnout_longstaff_rajan_three_factor_portfolio_credit_cdo_backus_foresi_wu_gram_charlier_yield_option_smile_bielecki_crepey_markovian_bsde_bilateral_xva_pindyck_cash_and_storage_market_equilibrium_chaboud_chiquoine_hjalmarsson_vega_algorithmic_fx_arbitrage_schoutens_symens_levy_napoleon_reverse_cliquet_ang_bekaert_international_regime_switching_allocation_foucault_order_placement_pick_off_risk_spread_andersen_bollerslev_dobrev_sequential_jump_variation_kogan_papanikolaou_stoffman_technological_innovation_inequality_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let ham = ql_curves::evaluate_hamilton_daily_reserve_maintenance_fed_funds(
        &ql_curves::HamiltonDailyReserveFedFundsSpec {
            baseline_fed_funds_rate: x0 * 0.002 + 0.045,
            discount_window_penalty_spread: x1 * 0.0005 + 0.0075,
            reserve_deficiency_z_score: x2 * 0.02 + 0.32,
            line_of_defense_friction: x3 * 0.0001 + 0.0012,
            remaining_maintenance_days: T::from_f64(2.0),
        },
    );

    let mw = ql_fixed_income::evaluate_mattey_wallace_housing_price_dispersion_mbs_burnout(
        &ql_fixed_income::MatteyWallaceHousingMbsSpec {
            refinancing_coupon_spread: x0 * 0.001 + 0.015,
            cumulative_house_price_growth: x1 * 0.005 + 0.08,
            regional_price_dispersion: x2 * 0.01 + 0.18,
            cumulative_pool_burnout: x3 * 0.02 + 0.35,
            effective_duration_years: T::from_f64(6.5),
        },
    );

    let lr = ql_credit::evaluate_longstaff_rajan_three_factor_portfolio_credit_cdo(
        &ql_credit::LongstaffRajanThreeFactorCdoSpec {
            idiosyncratic_jump_intensity: x1 * 0.03 + 0.85,
            sector_cluster_jump_intensity: x2 * 0.01 + 0.16,
            catastrophic_macro_jump_intensity: x3 * 0.002 + 0.018,
            tranche_attachment: x0 * 0.002 + 0.07,
            tranche_detachment: T::from_f64(0.10),
            maturity_years: T::from_f64(5.0),
        },
    );

    let bfw = ql_vol::evaluate_backus_foresi_wu_gram_charlier_yield_option_smile(
        &ql_vol::BackusForesiWuGramCharlierSpec {
            horizon_volatility_std: x2 * 0.008 + 0.15,
            standardized_skewness_gamma1: x3 * -0.03 - 0.65,
            excess_kurtosis_gamma2: x0 * 0.10 + 1.80,
            standardized_moneyness_d: x1 * 0.05 + 0.75,
            maturity_years: T::from_f64(0.50),
        },
    );

    let bc = ql_xva::evaluate_bielecki_crepey_markovian_bsde_bilateral_xva(
        &ql_xva::BieleckiCrepeyMarkovianBsdeXvaSpec {
            clean_exposure_value: x3 * 0.6 + 18.0,
            csa_collateralization_ratio: x0 * 0.02 + 0.65,
            asymmetric_funding_spread: x1 * 0.0005 + 0.0085,
            counterparty_default_intensity: x2 * 0.002 + 0.022,
            unhedged_jump_residual_variance: T::from_f64(0.032),
            maturity_years: T::from_f64(4.0),
        },
    );

    let pin = ql_commodities::evaluate_pindyck_cash_and_storage_market_equilibrium(
        &ql_commodities::PindyckCashAndStorageSpec {
            net_demand_flow_shock: x0 * 0.02 + 0.42,
            commercial_inventory_stock: x1 * 0.03 + 0.78,
            spot_price_volatility: x2 * 0.02 + 0.32,
            unit_carrying_cost: x3 * 0.20 + 4.50,
            marginal_extraction_cost: T::from_f64(72.0),
        },
    );

    let cchv = ql_fx::evaluate_chaboud_chiquoine_hjalmarsson_vega_algorithmic_fx_arbitrage(
        &ql_fx::ChaboudChiquoineHjalmarssonVegaSpec {
            algorithmic_trading_share: x1 * 0.02 + 0.64,
            baseline_triangular_discrepancy_bps: x2 * 0.10 + 2.80,
            human_order_flow_impact_bps: x3 * 0.08 + 1.45,
            algorithmic_flow_correlation: x0 * 0.02 + 0.38,
            quote_refresh_seconds: T::from_f64(5.0),
        },
    );

    let ss = ql_exotics::evaluate_schoutens_symens_levy_napoleon_reverse_cliquet(
        &ql_exotics::SchoutensSymensNapoleonCliquetSpec {
            napoleon_fixed_coupon: x2 * 0.004 + 0.10,
            diffusive_subperiod_volatility: x3 * 0.01 + 0.18,
            downward_jump_intensity: x0 * 0.02 + 0.45,
            mean_downward_jump_size: x1 * 0.003 + 0.065,
            subperiod_resets_m: T::from_f64(12.0),
            risk_free_rate: T::from_f64(0.038),
        },
    );

    let ab = ql_portfolio::evaluate_ang_bekaert_international_regime_switching_allocation(
        &ql_portfolio::AngBekaertInternationalRegimeSpec {
            normal_regime_excess_return: x3 * 0.003 + 0.075,
            normal_regime_correlation: x0 * 0.02 + 0.42,
            bear_regime_correlation: x1 * 0.02 + 0.82,
            bear_regime_probability: x2 * 0.015 + 0.25,
            relative_risk_aversion: T::from_f64(5.0),
        },
    );

    let fou = ql_portfolio::evaluate_foucault_order_placement_pick_off_risk_spread(
        &ql_portfolio::FoucaultOrderPlacementPickOffSpec {
            fundamental_innovation_volatility: x0 * 0.01 + 0.18,
            private_valuation_dispersion: x1 * 0.03 + 0.65,
            order_expiration_probability: x2 * 0.015 + 0.28,
            pick_off_jump_probability: x3 * 0.015 + 0.32,
        },
    );

    let abd = ql_dml::evaluate_andersen_bollerslev_dobrev_sequential_jump_variation(
        &ql_dml::AndersenBollerslevDobrevJumpSpec {
            realized_quadratic_variation: x0 * 0.002 + 0.036,
            staggered_bipower_variation: x1 * 0.001 + 0.027,
            realized_tripower_quarticity: x2 * 0.00005 + 0.00095,
            intraday_sampling_m: x3 * 2.0 + 78.0,
        },
    );

    let kps =
        ql_models::evaluate_kogan_papanikolaou_stoffman_technological_innovation_inequality_sdf(
            &ql_models::KoganPapanikolaouStoffmanTechConfig {
                frontier_innovation_arrival_rate: x0 * 0.01 + 0.18,
                incumbent_displacement_share: x1 * 0.015 + 0.26,
                firm_growth_option_share: x2 * 0.02 + 0.62,
                stockholder_risk_aversion: x3 * 0.2 + 6.5,
                aggregate_output_volatility: T::from_f64(0.032),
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

def_dual4_benchmark! { benchmark_hamilton_daily_reserve_maintenance_fed_funds_mattey_wallace_housing_price_dispersion_mbs_burnout_longstaff_rajan_three_factor_portfolio_credit_cdo_backus_foresi_wu_gram_charlier_yield_option_smile_bielecki_crepey_markovian_bsde_bilateral_xva_pindyck_cash_and_storage_market_equilibrium_chaboud_chiquoine_hjalmarsson_vega_algorithmic_fx_arbitrage_schoutens_symens_levy_napoleon_reverse_cliquet_ang_bekaert_international_regime_switching_allocation_foucault_order_placement_pick_off_risk_spread_andersen_bollerslev_dobrev_sequential_jump_variation_kogan_papanikolaou_stoffman_technological_innovation_inequality_sdf => "131_hamilton_daily_reserve_maintenance_fed_funds_mattey_wallace_housing_price_dispersion_mbs_burnout_longstaff_rajan_three_factor_portfolio_credit_cdo_backus_foresi_wu_gram_charlier_yield_option_smile_bielecki_crepey_markovian_bsde_bilateral_xva_pindyck_cash_and_storage_market_equilibrium_chaboud_chiquoine_hjalmarsson_vega_algorithmic_fx_arbitrage_schoutens_symens_levy_napoleon_reverse_cliquet_ang_bekaert_international_regime_switching_allocation_foucault_order_placement_pick_off_risk_spread_andersen_bollerslev_dobrev_sequential_jump_variation_kogan_papanikolaou_stoffman_technological_innovation_inequality_sdf", "Hamilton-Daily-Reserve-FedFunds / Mattey-Wallace-Housing-MBS / Longstaff-Rajan-3Factor-CDO / Backus-Foresi-Wu-Gram-Charlier / Bielecki-Crepey-Markovian-BSDE / Pindyck-Cash-Storage-Equil / CCHV-Algorithmic-FX-Arbitrage / Schoutens-Symens-Napoleon-Cliquet / Ang-Bekaert-International-Regime / Foucault-Pick-Off-Risk-Spread / ABD-Sequential-Jump-Variation / KPS-Technological-Innovation-SDF AD", 1e-5, hamilton_daily_reserve_maintenance_fed_funds_mattey_wallace_housing_price_dispersion_mbs_burnout_longstaff_rajan_three_factor_portfolio_credit_cdo_backus_foresi_wu_gram_charlier_yield_option_smile_bielecki_crepey_markovian_bsde_bilateral_xva_pindyck_cash_and_storage_market_equilibrium_chaboud_chiquoine_hjalmarsson_vega_algorithmic_fx_arbitrage_schoutens_symens_levy_napoleon_reverse_cliquet_ang_bekaert_international_regime_switching_allocation_foucault_order_placement_pick_off_risk_spread_andersen_bollerslev_dobrev_sequential_jump_variation_kogan_papanikolaou_stoffman_technological_innovation_inequality_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn buraschi_jiltsov_monetary_habit_inflation_risk_premium_kish_livingston_callable_debt_determinants_value_forte_pena_stock_implied_cds_price_discovery_carr_pelts_convexity_free_implied_volatility_surface_ruiz_xva_desk_dynamic_wrong_way_multiplier_pirrong_jermakyan_power_load_weather_forward_skew_muller_dacorogna_harch_multi_horizon_fx_volatility_rogers_zane_time_changed_curved_barrier_option_tasche_euler_expected_shortfall_capital_allocation_parlour_seppi_intermarket_liquidity_competition_barndorff_nielsen_veraart_stochastic_vol_of_vol_bansal_kiku_yaron_cash_flow_volatility_lrr_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let bj = ql_curves::evaluate_buraschi_jiltsov_monetary_habit_inflation_risk_premium(
        &ql_curves::BuraschiJiltsovMonetaryHabitSpec {
            real_short_rate: x0 * 0.002 + 0.022,
            expected_inflation_rate: x1 * 0.002 + 0.028,
            habit_surplus_consumption_ratio: x2 * 0.005 + 0.085,
            monetary_growth_volatility: x3 * 0.002 + 0.034,
            maturity_years: T::from_f64(10.0),
        },
    );

    let kl = ql_fixed_income::evaluate_kish_livingston_callable_debt_determinants_value(
        &ql_fixed_income::KishLivingstonCallableBondSpec {
            benchmark_treasury_yield: x0 * 0.002 + 0.046,
            interest_rate_volatility: x1 * 0.001 + 0.015,
            call_deferment_years: x2 * 0.2 + 5.0,
            maturity_years: T::from_f64(15.0),
            corporate_credit_spread: x3 * 0.001 + 0.0135,
        },
    );

    let fp = ql_credit::evaluate_forte_pena_stock_implied_cds_price_discovery(
        &ql_credit::FortePenaStockCdsDiscoverySpec {
            stock_implied_credit_spread_bps: x0 * 4.0 + 148.0,
            observed_cds_spread_bps: x1 * 3.0 + 132.0,
            cash_bond_credit_spread_bps: x2 * 4.0 + 156.0,
            cds_error_correction_speed: x3 * 0.02 + 0.34,
            bond_error_correction_speed: T::from_f64(0.52),
        },
    );

    let cp = ql_vol::evaluate_carr_pelts_convexity_free_implied_volatility_surface(
        &ql_vol::CarrPeltsConvexityFreeVolSpec {
            atm_total_variance_clock: x1 * 0.003 + 0.045,
            standardized_moneyness_z: x2 * 0.05 - 0.85,
            left_tail_asymmetry_alpha: x3 * 0.02 + 0.28,
            wing_convexity_nu: x0 * 0.02 + 0.42,
            maturity_years: T::from_f64(1.0),
        },
    );

    let ruiz = ql_xva::evaluate_ruiz_xva_desk_dynamic_wrong_way_multiplier(
        &ql_xva::RuizXvaDeskWrongWaySpec {
            independent_baseline_epe: x2 * 0.5 + 14.5,
            exposure_profile_volatility: x3 * 0.3 + 8.2,
            counterparty_hazard_rate: x0 * 0.002 + 0.024,
            credit_hazard_log_volatility: x1 * 0.02 + 0.55,
            market_credit_correlation: T::from_f64(0.48),
            maturity_years: T::from_f64(5.0),
        },
    );

    let pj = ql_commodities::evaluate_pirrong_jermakyan_power_load_weather_forward_skew(
        &ql_commodities::PirrongJermakyanPowerLoadSpec {
            normalized_system_load: x0 * 0.01 + 0.84,
            marginal_fuel_gas_price: x1 * 0.15 + 4.20,
            load_weather_volatility: x2 * 0.005 + 0.095,
            market_price_of_load_risk: x3 * 0.02 + 0.38,
            heat_rate_convexity_exponent: T::from_f64(6.5),
        },
    );

    let md = ql_fx::evaluate_muller_dacorogna_harch_multi_horizon_fx_volatility(
        &ql_fx::MullerDacorognaHarchFxSpec {
            intraday_dealer_return_sq: x0 * 0.001 + 0.012,
            medium_horizon_return_sq: x1 * 0.001 + 0.014,
            coarse_macro_return_sq: x2 * 0.001 + 0.018,
            coarse_to_fine_transmission: x3 * 0.02 + 0.46,
            baseline_fx_variance: T::from_f64(0.0025),
        },
    );

    let rz = ql_exotics::evaluate_rogers_zane_time_changed_curved_barrier_option(
        &ql_exotics::RogersZaneTimeChangedBarrierSpec {
            spot_price: x0 * 1.5 + 100.0,
            strike_price: T::from_f64(98.0),
            initial_lower_barrier: x1 * 0.8 + 84.0,
            barrier_curvature_slope: x2 * 0.004 + 0.06,
            integrated_variance_clock: x3 * 0.003 + 0.048,
            risk_free_rate: T::from_f64(0.04),
        },
    );

    let tas = ql_portfolio::evaluate_tasche_euler_expected_shortfall_capital_allocation(
        &ql_portfolio::TascheEulerCapitalAllocationSpec {
            subportfolio_weight: x0 * 0.01 + 0.25,
            subportfolio_volatility: x1 * 0.01 + 0.22,
            rest_of_portfolio_volatility: x2 * 0.008 + 0.15,
            portfolio_tail_correlation: x3 * 0.02 + 0.58,
            subportfolio_expected_return: T::from_f64(0.038),
        },
    );

    let ps = ql_portfolio::evaluate_parlour_seppi_intermarket_liquidity_competition(
        &ql_portfolio::ParlourSeppiLiquidityCompetitionSpec {
            specialist_cost_advantage: x0 * 0.01 + 0.18,
            electronic_lob_depth: x1 * 0.05 + 1.45,
            routing_friction_cost: x2 * 0.005 + 0.08,
            large_order_arrival_share: x3 * 0.02 + 0.36,
        },
    );

    let bnv = ql_dml::evaluate_barndorff_nielsen_veraart_stochastic_vol_of_vol(
        &ql_dml::BarndorffNielsenVeraartVolOfVolSpec {
            local_spot_variance: x0 * 0.002 + 0.038,
            realized_variance_of_variance: x1 * 0.0003 + 0.0042,
            local_window_block_size: x2 * 1.0 + 24.0,
            vol_of_vol_leverage_correlation: x3 * 0.02 + 0.52,
        },
    );

    let bky = ql_models::evaluate_bansal_kiku_yaron_cash_flow_volatility_lrr_sdf(
        &ql_models::BansalKikuYaronLrrConfig {
            expected_growth_persistence_rho: x0 * 0.001 + 0.975,
            stochastic_volatility_persistence_nu: T::from_f64(0.988),
            risk_aversion_gamma: x1 * 0.2 + 7.5,
            intertemporal_substitution_psi: x2 * 0.05 + 1.5,
            dividend_leverage_phi: x3 * 0.1 + 3.2,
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

def_dual4_benchmark! { benchmark_buraschi_jiltsov_monetary_habit_inflation_risk_premium_kish_livingston_callable_debt_determinants_value_forte_pena_stock_implied_cds_price_discovery_carr_pelts_convexity_free_implied_volatility_surface_ruiz_xva_desk_dynamic_wrong_way_multiplier_pirrong_jermakyan_power_load_weather_forward_skew_muller_dacorogna_harch_multi_horizon_fx_volatility_rogers_zane_time_changed_curved_barrier_option_tasche_euler_expected_shortfall_capital_allocation_parlour_seppi_intermarket_liquidity_competition_barndorff_nielsen_veraart_stochastic_vol_of_vol_bansal_kiku_yaron_cash_flow_volatility_lrr_sdf => "132_buraschi_jiltsov_monetary_habit_inflation_risk_premium_kish_livingston_callable_debt_determinants_value_forte_pena_stock_implied_cds_price_discovery_carr_pelts_convexity_free_implied_volatility_surface_ruiz_xva_desk_dynamic_wrong_way_multiplier_pirrong_jermakyan_power_load_weather_forward_skew_muller_dacorogna_harch_multi_horizon_fx_volatility_rogers_zane_time_changed_curved_barrier_option_tasche_euler_expected_shortfall_capital_allocation_parlour_seppi_intermarket_liquidity_competition_barndorff_nielsen_veraart_stochastic_vol_of_vol_bansal_kiku_yaron_cash_flow_volatility_lrr_sdf", "Buraschi-Jiltsov-Monetary-Habit / Kish-Livingston-Callable-Debt / Forte-Pena-Stock-CDS-Discovery / Carr-Pelts-Convexity-Free-Vol / Ruiz-XVA-Dynamic-WWR / Pirrong-Jermakyan-Power-Load / Muller-Dacorogna-HARCH-FX / Rogers-Zane-TimeChanged-Barrier / Tasche-Euler-ES-Allocation / Parlour-Seppi-Venue-Competition / BNV-Stochastic-Vol-Of-Vol / BKY-CashFlow-Volatility-LRR AD", 1e-5, buraschi_jiltsov_monetary_habit_inflation_risk_premium_kish_livingston_callable_debt_determinants_value_forte_pena_stock_implied_cds_price_discovery_carr_pelts_convexity_free_implied_volatility_surface_ruiz_xva_desk_dynamic_wrong_way_multiplier_pirrong_jermakyan_power_load_weather_forward_skew_muller_dacorogna_harch_multi_horizon_fx_volatility_rogers_zane_time_changed_curved_barrier_option_tasche_euler_expected_shortfall_capital_allocation_parlour_seppi_intermarket_liquidity_competition_barndorff_nielsen_veraart_stochastic_vol_of_vol_bansal_kiku_yaron_cash_flow_volatility_lrr_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn afonso_lagos_otc_fed_funds_search_bargaining_ambrose_buttimer_embedded_mortgage_default_prepayment_krekel_distressed_stochastic_recovery_cdo_tranche_romano_touzi_correlated_stochastic_vol_smile_canabarro_duffie_epe_alpha_loan_equivalent_cva_frechette_fackler_hedging_carry_backwardation_borio_iqbal_mccauley_fx_hedging_demand_cip_basis_kijima_wong_stochastic_rate_ratchet_eia_cliquet_bodie_merton_samuelson_labor_flexibility_allocation_hasbrouck_saar_fleeting_orders_low_latency_liquidity_corsi_mittnik_pigorsch_volatility_of_realized_volatility_ai_information_quality_long_run_risk_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let al = ql_curves::evaluate_afonso_lagos_otc_fed_funds_search_bargaining(
        &ql_curves::AfonsoLagosFedFundsSearchSpec {
            discount_window_penalty_rate: x0 * 0.002 + 0.055,
            interest_on_reserves_rate: T::from_f64(0.048),
            otc_meeting_intensity: x1 * 0.1 + 3.2,
            aggregate_excess_reserve_ratio: x2 * 0.01 + 0.15,
            reserve_imbalance_dispersion: x3 * 0.01 + 0.24,
        },
    );

    let ab = ql_fixed_income::evaluate_ambrose_buttimer_embedded_mortgage_default_prepayment(
        &ql_fixed_income::AmbroseButtimerMortgageOptionsSpec {
            current_loan_to_value: x0 * 0.02 + 0.86,
            refinancing_rate_incentive: x1 * 0.001 + 0.011,
            house_price_volatility: x2 * 0.01 + 0.14,
            interest_rate_volatility: x3 * 0.001 + 0.015,
            remaining_duration_years: T::from_f64(6.0),
        },
    );

    let kre = ql_credit::evaluate_krekel_distressed_stochastic_recovery_cdo_tranche(
        &ql_credit::KrekelStochasticRecoveryCdoSpec {
            portfolio_default_probability: x0 * 0.01 + 0.12,
            baseline_mean_recovery: T::from_f64(0.40),
            asset_default_correlation: x1 * 0.02 + 0.38,
            stochastic_recovery_markdown_beta: x2 * 0.02 + 0.45,
            senior_tranche_attachment: x3 * 0.005 + 0.15,
            senior_tranche_detachment: T::from_f64(0.30),
        },
    );

    let rt = ql_vol::evaluate_romano_touzi_correlated_stochastic_vol_smile(
        &ql_vol::RomanoTouziCorrelatedStochVolSpec {
            integrated_average_variance: x0 * 0.002 + 0.044,
            vol_of_vol_xi: x1 * 0.02 + 0.36,
            spot_vol_correlation_rho: x2 * 0.02 - 0.68,
            log_moneyness_k: x3 * 0.01 - 0.14,
            maturity_years: T::from_f64(1.0),
        },
    );

    let cd = ql_xva::evaluate_canabarro_duffie_epe_alpha_loan_equivalent_cva(
        &ql_xva::CanabarroDuffieLoanEquivalentSpec {
            current_replacement_value: x0 * 0.5 + 12.0,
            exposure_diffusion_volatility: x1 * 0.5 + 16.5,
            portfolio_granularity_correlation: x2 * 0.02 + 0.32,
            counterparty_credit_spread: x3 * 0.001 + 0.0185,
            maturity_years: T::from_f64(5.0),
        },
    );

    let ff = ql_commodities::evaluate_frechette_fackler_hedging_carry_backwardation(
        &ql_commodities::FrechetteFacklerBackwardationSpec {
            spot_price: x0 * 5.0 + 640.0,
            full_carry_cost_rate: x1 * 0.002 + 0.068,
            stock_to_use_ratio: x2 * 0.005 + 0.16,
            net_short_hedging_pressure: x3 * 0.01 + 0.24,
            maturity_years: T::from_f64(0.75),
        },
    );

    let bim = ql_fx::evaluate_borio_iqbal_mccauley_fx_hedging_demand_cip_basis(
        &ql_fx::BorioIqbalMcCauleyCipBasisSpec {
            net_usd_hedging_demand: x0 * 0.08 + 1.85,
            dealer_balance_sheet_shadow_cost_bps: x1 * 0.8 + 18.0,
            fx_volatility: x2 * 0.005 + 0.105,
            interest_rate_differential: x3 * 0.002 + 0.026,
        },
    );

    let kw = ql_exotics::evaluate_kijima_wong_stochastic_rate_ratchet_eia_cliquet(
        &ql_exotics::KijimaWongRatchetEiaSpec {
            equity_participation_rate: x0 * 0.02 + 0.75,
            annual_ratchet_cap: x1 * 0.005 + 0.11,
            equity_volatility: x2 * 0.01 + 0.20,
            short_rate_volatility: x3 * 0.001 + 0.018,
            equity_rate_correlation: T::from_f64(0.28),
            baseline_yield_rate: T::from_f64(0.042),
        },
    );

    let bms = ql_portfolio::evaluate_bodie_merton_samuelson_labor_flexibility_allocation(
        &ql_portfolio::BodieMertonSamuelsonLaborSpec {
            financial_wealth: x0 * 0.05 + 1.20,
            human_capital_pv: x1 * 0.08 + 1.85,
            equity_risk_premium: x2 * 0.002 + 0.062,
            equity_volatility: T::from_f64(0.18),
            human_capital_equity_beta: T::from_f64(0.22),
            labor_flexibility_elasticity: x3 * 0.02 + 0.45,
        },
    );

    let hs = ql_portfolio::evaluate_hasbrouck_saar_fleeting_orders_low_latency_liquidity(
        &ql_portfolio::HasbrouckSaarFleetingOrdersSpec {
            fleeting_cancellation_rate: x0 * 0.2 + 4.8,
            hidden_liquidity_discovery_rate: x1 * 0.1 + 1.6,
            displayed_half_spread_bps: x2 * 0.2 + 6.5,
            search_urgency_cost: x3 * 0.02 + 0.42,
        },
    );

    let cmp = ql_dml::evaluate_corsi_mittnik_pigorsch_volatility_of_realized_volatility(
        &ql_dml::CorsiMittnikPigorschVoVSpec {
            har_log_rv_forecast: x0 * 0.05 - 1.65,
            lagged_har_residual_sq: x1 * 0.005 + 0.085,
            lagged_vov_variance: x2 * 0.004 + 0.068,
            nig_tail_steepness_alpha: x3 * 0.1 + 2.45,
        },
    );

    let ai = ql_models::evaluate_ai_information_quality_long_run_risk_sdf(
        &ql_models::AiInformationQualityLrrConfig {
            growth_mean_reversion_kappa: x0 * 0.005 + 0.14,
            latent_growth_volatility: x1 * 0.001 + 0.016,
            signal_information_precision: x2 * 0.08 + 1.85,
            risk_aversion_gamma: x3 * 0.2 + 8.0,
            intertemporal_substitution_psi: T::from_f64(1.5),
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

def_dual4_benchmark! { benchmark_afonso_lagos_otc_fed_funds_search_bargaining_ambrose_buttimer_embedded_mortgage_default_prepayment_krekel_distressed_stochastic_recovery_cdo_tranche_romano_touzi_correlated_stochastic_vol_smile_canabarro_duffie_epe_alpha_loan_equivalent_cva_frechette_fackler_hedging_carry_backwardation_borio_iqbal_mccauley_fx_hedging_demand_cip_basis_kijima_wong_stochastic_rate_ratchet_eia_cliquet_bodie_merton_samuelson_labor_flexibility_allocation_hasbrouck_saar_fleeting_orders_low_latency_liquidity_corsi_mittnik_pigorsch_volatility_of_realized_volatility_ai_information_quality_long_run_risk_sdf => "133_afonso_lagos_otc_fed_funds_search_bargaining_ambrose_buttimer_embedded_mortgage_default_prepayment_krekel_distressed_stochastic_recovery_cdo_tranche_romano_touzi_correlated_stochastic_vol_smile_canabarro_duffie_epe_alpha_loan_equivalent_cva_frechette_fackler_hedging_carry_backwardation_borio_iqbal_mccauley_fx_hedging_demand_cip_basis_kijima_wong_stochastic_rate_ratchet_eia_cliquet_bodie_merton_samuelson_labor_flexibility_allocation_hasbrouck_saar_fleeting_orders_low_latency_liquidity_corsi_mittnik_pigorsch_volatility_of_realized_volatility_ai_information_quality_long_run_risk_sdf", "Afonso-Lagos-FedFunds-Search / Ambrose-Buttimer-Mortgage-Options / Krekel-Stochastic-Recovery-CDO / Romano-Touzi-StochVol-Smile / Canabarro-Duffie-LEQ-Alpha-CVA / Frechette-Fackler-Backwardation / Borio-Iqbal-McCauley-FX-CIP / Kijima-Wong-Ratchet-EIA / Bodie-Merton-Samuelson-Labor / Hasbrouck-Saar-Fleeting-Orders / CMP-Volatility-Of-RV / Ai-Information-Quality-LRR AD", 1e-5, afonso_lagos_otc_fed_funds_search_bargaining_ambrose_buttimer_embedded_mortgage_default_prepayment_krekel_distressed_stochastic_recovery_cdo_tranche_romano_touzi_correlated_stochastic_vol_smile_canabarro_duffie_epe_alpha_loan_equivalent_cva_frechette_fackler_hedging_carry_backwardation_borio_iqbal_mccauley_fx_hedging_demand_cip_basis_kijima_wong_stochastic_rate_ratchet_eia_cliquet_bodie_merton_samuelson_labor_flexibility_allocation_hasbrouck_saar_fleeting_orders_low_latency_liquidity_corsi_mittnik_pigorsch_volatility_of_realized_volatility_ai_information_quality_long_run_risk_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn monfort_pegoraro_switching_varma_term_structure_loncarski_ter_horst_veld_convertible_arbitrage_delta_norden_weber_stock_cds_bond_co_movement_lead_keller_ressel_muhle_karbe_variance_option_asymptotics_de_prisco_rosen_stochastic_exposure_bridge_cva_swindle_generation_stack_multi_fuel_spread_melvin_taylor_fx_crisis_liquidity_carry_drawdown_zvan_forsyth_vetzal_penalty_pde_discrete_barrier_ferguson_shockley_debt_proxy_beta_anomaly_harris_minimum_tick_size_discrete_spread_depth_brandt_diebold_no_arbitrage_range_covariance_hall_capital_accumulation_intangible_tobin_q_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let mp = ql_curves::evaluate_monfort_pegoraro_switching_varma_term_structure(
        &ql_curves::MonfortPegoraroSwitchingVarmaSpec {
            current_short_rate: x0 * 0.002 + 0.038,
            lagged_ma_innovation: x1 * 0.001 + 0.0085,
            moving_average_theta: x2 * 0.02 + 0.42,
            esscher_regime_risk_price: x3 * 0.02 + 0.36,
            maturity_years: T::from_f64(5.0),
        },
    );

    let ltv = ql_fixed_income::evaluate_loncarski_ter_horst_veld_convertible_arbitrage_delta(
        &ql_fixed_income::LoncarskiTerHorstVeldConvertibleSpec {
            conversion_moneyness: x0 * 0.02 + 1.04,
            equity_volatility: x1 * 0.02 + 0.32,
            issuer_credit_spread: x2 * 0.002 + 0.024,
            stock_borrow_fee_rate: x3 * 0.0005 + 0.0085,
            maturity_years: T::from_f64(3.5),
        },
    );

    let nw = ql_credit::evaluate_norden_weber_stock_cds_bond_co_movement_lead(
        &ql_credit::NordenWeberCoMovementSpec {
            lagged_stock_return: x0 * -0.005 - 0.032,
            lagged_cds_spread_change_bps: x1 * 0.8 + 14.5,
            lagged_cds_bond_basis_bps: x2 * 0.6 + 18.0,
            issuer_credit_hazard_level: x3 * 0.002 + 0.028,
        },
    );

    let krmk = ql_vol::evaluate_keller_ressel_muhle_karbe_variance_option_asymptotics(
        &ql_vol::KellerResselMuhleKarbeVarianceOptionSpec {
            expected_integrated_variance: x0 * 0.002 + 0.046,
            variance_strike: x1 * 0.001 + 0.052,
            vol_of_variance_eta: x2 * 0.02 + 0.38,
            variance_mean_reversion: x3 * 0.05 + 1.85,
            maturity_years: T::from_f64(0.50),
        },
    );

    let dpr = ql_xva::evaluate_de_prisco_rosen_stochastic_exposure_bridge_cva(
        &ql_xva::DePriscoRosenExposureBridgeSpec {
            coarse_grid_epe: x0 * 0.5 + 15.0,
            intermediate_cashflow_spike: x1 * 0.3 + 6.5,
            bridge_exposure_volatility: x2 * 0.4 + 9.2,
            settlement_grace_period_years: T::from_f64(0.04),
            counterparty_hazard_rate: x3 * 0.002 + 0.022,
        },
    );

    let sw = ql_commodities::evaluate_swindle_generation_stack_multi_fuel_spread(
        &ql_commodities::SwindleGenerationStackSpreadSpec {
            power_forward_price: x0 * 1.5 + 62.0,
            gas_generation_cost_mwh: x1 * 0.8 + 46.0,
            coal_carbon_cost_mwh: x2 * 0.8 + 49.5,
            stack_switching_volatility: x3 * 0.6 + 18.5,
            maturity_years: T::from_f64(0.50),
        },
    );

    let mt = ql_fx::evaluate_melvin_taylor_fx_crisis_liquidity_carry_drawdown(
        &ql_fx::MelvinTaylorFxCrisisSpec {
            carry_rate_differential: x0 * 0.002 + 0.045,
            fx_volatility_shock: x1 * 0.01 + 0.16,
            funding_liquidity_stress: x2 * 0.04 + 0.65,
            carry_crowding_intensity: x3 * 0.04 + 0.85,
        },
    );

    let zfv = ql_exotics::evaluate_zvan_forsyth_vetzal_penalty_pde_discrete_barrier(
        &ql_exotics::ZvanForsythVetzalBarrierPdeSpec {
            spot_price: x0 * 1.5 + 100.0,
            strike_price: T::from_f64(96.0),
            upper_knockout_barrier: x1 * 1.5 + 118.0,
            volatility: x2 * 0.01 + 0.24,
            monitoring_interval_years: T::from_f64(0.04),
            barrier_grid_spacing: x3 * 0.02 + 0.50,
        },
    );

    let fs = ql_portfolio::evaluate_ferguson_shockley_debt_proxy_beta_anomaly(
        &ql_portfolio::FergusonShockleyDebtProxySpec {
            firm_asset_beta: x0 * 0.04 + 0.92,
            firm_debt_to_equity_ratio: x1 * 0.05 + 0.68,
            omitted_market_debt_weight: x2 * 0.02 + 0.28,
            omitted_debt_beta_loading: T::from_f64(0.35),
            true_market_risk_premium: x3 * 0.003 + 0.065,
        },
    );

    let har = ql_portfolio::evaluate_harris_minimum_tick_size_discrete_spread_depth(
        &ql_portfolio::HarrisMinimumTickSpreadSpec {
            minimum_tick_size: x0 * 0.001 + 0.01,
            latent_continuous_spread: x1 * 0.001 + 0.014,
            stock_price_level: x2 * 0.8 + 24.0,
            queue_depth_elasticity: x3 * 0.05 + 1.35,
        },
    );

    let bd = ql_dml::evaluate_brandt_diebold_no_arbitrage_range_covariance(
        &ql_dml::BrandtDieboldRangeCovarianceSpec {
            asset_1_high_low_range: x0 * 0.0005 + 0.0115,
            asset_2_high_low_range: x1 * 0.0005 + 0.0108,
            cross_rate_high_low_range: x2 * 0.0003 + 0.0074,
            range_discretization_correction: x3 * 0.02 + 1.08,
        },
    );

    let hall = ql_models::evaluate_hall_capital_accumulation_intangible_tobin_q_sdf(
        &ql_models::HallCapitalAccumulationIntangibleConfig {
            net_physical_investment_rate: x0 * 0.002 + 0.045,
            physical_adjustment_cost_alpha: x1 * 0.2 + 8.5,
            intangible_capital_ratio: x2 * 0.03 + 0.58,
            intangible_obsolescence_rate: T::from_f64(0.15),
            sdf_pricing_kernel_volatility: x3 * 0.02 + 0.35,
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

def_dual4_benchmark! { benchmark_monfort_pegoraro_switching_varma_term_structure_loncarski_ter_horst_veld_convertible_arbitrage_delta_norden_weber_stock_cds_bond_co_movement_lead_keller_ressel_muhle_karbe_variance_option_asymptotics_de_prisco_rosen_stochastic_exposure_bridge_cva_swindle_generation_stack_multi_fuel_spread_melvin_taylor_fx_crisis_liquidity_carry_drawdown_zvan_forsyth_vetzal_penalty_pde_discrete_barrier_ferguson_shockley_debt_proxy_beta_anomaly_harris_minimum_tick_size_discrete_spread_depth_brandt_diebold_no_arbitrage_range_covariance_hall_capital_accumulation_intangible_tobin_q_sdf => "134_monfort_pegoraro_switching_varma_term_structure_loncarski_ter_horst_veld_convertible_arbitrage_delta_norden_weber_stock_cds_bond_co_movement_lead_keller_ressel_muhle_karbe_variance_option_asymptotics_de_prisco_rosen_stochastic_exposure_bridge_cva_swindle_generation_stack_multi_fuel_spread_melvin_taylor_fx_crisis_liquidity_carry_drawdown_zvan_forsyth_vetzal_penalty_pde_discrete_barrier_ferguson_shockley_debt_proxy_beta_anomaly_harris_minimum_tick_size_discrete_spread_depth_brandt_diebold_no_arbitrage_range_covariance_hall_capital_accumulation_intangible_tobin_q_sdf", "Monfort-Pegoraro-Switching-VARMA / Loncarski-TerHorst-Veld-Convertible / Norden-Weber-Stock-CDS-Bond / KR-MK-Variance-Option-Asymptotics / DePrisco-Rosen-Exposure-Bridge / Swindle-Generation-Stack-Spread / Melvin-Taylor-FX-Crisis-Carry / ZFV-Penalty-PDE-Barrier / Ferguson-Shockley-Debt-Proxy / Harris-Minimum-Tick-Spread / Brandt-Diebold-Range-Covariance / Hall-Intangible-Tobin-Q AD", 1e-5, monfort_pegoraro_switching_varma_term_structure_loncarski_ter_horst_veld_convertible_arbitrage_delta_norden_weber_stock_cds_bond_co_movement_lead_keller_ressel_muhle_karbe_variance_option_asymptotics_de_prisco_rosen_stochastic_exposure_bridge_cva_swindle_generation_stack_multi_fuel_spread_melvin_taylor_fx_crisis_liquidity_carry_drawdown_zvan_forsyth_vetzal_penalty_pde_discrete_barrier_ferguson_shockley_debt_proxy_beta_anomaly_harris_minimum_tick_size_discrete_spread_depth_brandt_diebold_no_arbitrage_range_covariance_hall_capital_accumulation_intangible_tobin_q_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn furfine_interbank_overnight_credit_tiering_lacour_little_borrower_credit_migration_prepayment_tarashev_zhu_correlation_misspecification_cdo_tranche_durrleman_spot_dynamics_local_implied_vol_surface_skoglund_chen_collateralized_wrong_way_risk_cva_carter_rausser_schmitz_systematic_hedging_backwardation_frankel_froot_chartist_fundamentalist_fx_dynamics_bernard_li_locally_capped_cliquet_convexity_cvitanic_karatzas_convex_duality_constrained_portfolio_chakravarty_medium_size_stealth_trading_price_impact_huang_tauchen_relative_jump_contribution_z_statistic_storesletten_telmer_yaron_countercyclical_idiosyncratic_olg_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let fur = ql_curves::evaluate_furfine_interbank_overnight_credit_tiering(
        &ql_curves::FurfineInterbankCreditTieringSpec {
            benchmark_overnight_rate: x0 * 0.002 + 0.045,
            borrower_credit_risk_ratio: x1 * 0.002 + 0.022,
            borrower_capital_buffer: x2 * 0.002 + 0.035,
            bilateral_relationship_intensity: x3 * 0.03 + 0.65,
            log_transaction_size_factor: T::from_f64(1.20),
        },
    );

    let ll = ql_fixed_income::evaluate_lacour_little_borrower_credit_migration_prepayment(
        &ql_fixed_income::LaCourLittleCreditMigrationMbsSpec {
            credit_score_upgrade_z: x0 * 0.05 + 0.55,
            rate_refinancing_incentive: x1 * 0.001 + 0.012,
            origination_credit_spread_premium: x2 * 0.002 + 0.024,
            home_price_appreciation: x3 * 0.01 + 0.14,
        },
    );

    let tz = ql_credit::evaluate_tarashev_zhu_correlation_misspecification_cdo_tranche(
        &ql_credit::TarashevZhuCdoMisspecificationSpec {
            portfolio_default_probability: x0 * 0.003 + 0.045,
            equicorrelation_parameter: x1 * 0.02 + 0.28,
            correlation_heterogeneity_dispersion: x2 * 0.01 + 0.14,
            systemic_tail_kurtosis_excess: x3 * 0.05 + 0.85,
            senior_tranche_attachment: T::from_f64(0.12),
        },
    );

    let dur = ql_vol::evaluate_durrleman_spot_dynamics_local_implied_vol_surface(
        &ql_vol::DurrlemanImpliedToSpotVolSpec {
            short_atm_implied_vol: x0 * 0.01 + 0.21,
            atm_implied_skew: x1 * -0.02 - 0.24,
            atm_implied_convexity: x2 * 0.02 + 0.42,
            atm_term_structure_slope: x3 * 0.002 + 0.035,
            spot_vol_correlation: T::from_f64(-0.72),
        },
    );

    let sc = ql_xva::evaluate_skoglund_chen_collateralized_wrong_way_risk_cva(
        &ql_xva::SkoglundChenCollateralWwrSpec {
            uncollateralized_epe: x0 * 0.8 + 24.0,
            csa_threshold_and_mta: x1 * 0.1 + 2.5,
            mpor_exposure_volatility: x2 * 0.2 + 4.8,
            wwr_default_exposure_coupling: x3 * 0.03 + 0.52,
            counterparty_default_probability: T::from_f64(0.065),
        },
    );

    let crs = ql_commodities::evaluate_carter_rausser_schmitz_systematic_hedging_backwardation(
        &ql_commodities::CarterRausserSchmitzCommoditySpec {
            systematic_market_beta: x0 * 0.02 + 0.42,
            market_excess_return: x1 * 0.002 + 0.064,
            net_hedging_pressure: x2 * 0.02 + 0.34,
            hedging_pressure_price_of_risk: x3 * 0.005 + 0.095,
            spot_commodity_price: T::from_f64(520.0),
        },
    );

    let ff = ql_fx::evaluate_frankel_froot_chartist_fundamentalist_fx_dynamics(
        &ql_fx::FrankelFrootChartistFundamentalistSpec {
            fundamental_overvaluation_gap: x0 * 0.01 + 0.14,
            recent_trend_momentum: x1 * 0.003 + 0.045,
            fundamentalist_reversion_speed: x2 * 0.02 + 0.38,
            chartist_extrapolation_psi: x3 * 0.03 + 0.62,
            chartist_market_weight: T::from_f64(0.58),
        },
    );

    let bl = ql_exotics::evaluate_bernard_li_locally_capped_cliquet_convexity(
        &ql_exotics::BernardLiLocallyCappedCliquetSpec {
            periodic_local_cap: x0 * 0.003 + 0.065,
            asset_volatility: x1 * 0.01 + 0.22,
            risk_free_rate: x2 * 0.002 + 0.04,
            reset_period_years: T::from_f64(0.50),
            number_of_resets: x3 * 0.2 + 6.0,
        },
    );

    let ck = ql_portfolio::evaluate_cvitanic_karatzas_convex_duality_constrained_portfolio(
        &ql_portfolio::CvitanicKaratzasConstrainedPortfolioSpec {
            risky_excess_return: x0 * 0.003 + 0.078,
            risky_volatility: x1 * 0.01 + 0.19,
            risk_aversion_gamma: x2 * 0.10 + 2.20,
            upper_weight_constraint_cap: x3 * 0.02 + 0.65,
        },
    );

    let chak = ql_portfolio::evaluate_chakravarty_medium_size_stealth_trading_price_impact(
        &ql_portfolio::ChakravartyStealthTradingSpec {
            order_size_k_shares: x0 * 0.2 + 3.2,
            institutional_flow_share: x1 * 0.02 + 0.68,
            information_asymmetry_volatility: x2 * 0.01 + 0.26,
            retail_noise_liquidity_depth: x3 * 0.05 + 1.45,
        },
    );

    let ht = ql_dml::evaluate_huang_tauchen_relative_jump_contribution_z_statistic(
        &ql_dml::HuangTauchenJumpContributionSpec {
            realized_variance: x0 * 0.00002 + 0.00028,
            bipower_variation: x1 * 0.00001 + 0.00021,
            tripower_quarticity: x2 * 0.000000005 + 0.000000065,
            intraday_sampling_count: x3 * 2.0 + 78.0,
        },
    );

    let sty = ql_models::evaluate_storesletten_telmer_yaron_countercyclical_idiosyncratic_olg_sdf(
        &ql_models::StoreslettenTelmerYaronOlgConfig {
            aggregate_consumption_volatility: x0 * 0.001 + 0.022,
            expansion_idiosyncratic_volatility: x1 * 0.005 + 0.12,
            recession_idiosyncratic_volatility: x2 * 0.01 + 0.21,
            income_shock_persistence_rho: T::from_f64(0.94),
            risk_aversion_gamma: x3 * 0.2 + 7.5,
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

def_dual4_benchmark! { benchmark_furfine_interbank_overnight_credit_tiering_lacour_little_borrower_credit_migration_prepayment_tarashev_zhu_correlation_misspecification_cdo_tranche_durrleman_spot_dynamics_local_implied_vol_surface_skoglund_chen_collateralized_wrong_way_risk_cva_carter_rausser_schmitz_systematic_hedging_backwardation_frankel_froot_chartist_fundamentalist_fx_dynamics_bernard_li_locally_capped_cliquet_convexity_cvitanic_karatzas_convex_duality_constrained_portfolio_chakravarty_medium_size_stealth_trading_price_impact_huang_tauchen_relative_jump_contribution_z_statistic_storesletten_telmer_yaron_countercyclical_idiosyncratic_olg_sdf => "135_furfine_interbank_overnight_credit_tiering_lacour_little_borrower_credit_migration_prepayment_tarashev_zhu_correlation_misspecification_cdo_tranche_durrleman_spot_dynamics_local_implied_vol_surface_skoglund_chen_collateralized_wrong_way_risk_cva_carter_rausser_schmitz_systematic_hedging_backwardation_frankel_froot_chartist_fundamentalist_fx_dynamics_bernard_li_locally_capped_cliquet_convexity_cvitanic_karatzas_convex_duality_constrained_portfolio_chakravarty_medium_size_stealth_trading_price_impact_huang_tauchen_relative_jump_contribution_z_statistic_storesletten_telmer_yaron_countercyclical_idiosyncratic_olg_sdf", "Furfine-Interbank-Tiering / LaCour-Little-Credit-Prepayment / Tarashev-Zhu-CDO-Misspecification / Durrleman-Implied-To-Spot-Vol / Skoglund-Chen-Collateral-WWR / Carter-Rausser-Schmitz-Hedging / Frankel-Froot-Chartist-FX / Bernard-Li-Locally-Capped-Cliquet / Cvitanic-Karatzas-Convex-Duality / Chakravarty-Stealth-Trading / Huang-Tauchen-Jump-Contribution / STY-Countercyclical-OLG-SDF AD", 1e-5, furfine_interbank_overnight_credit_tiering_lacour_little_borrower_credit_migration_prepayment_tarashev_zhu_correlation_misspecification_cdo_tranche_durrleman_spot_dynamics_local_implied_vol_surface_skoglund_chen_collateralized_wrong_way_risk_cva_carter_rausser_schmitz_systematic_hedging_backwardation_frankel_froot_chartist_fundamentalist_fx_dynamics_bernard_li_locally_capped_cliquet_convexity_cvitanic_karatzas_convex_duality_constrained_portfolio_chakravarty_medium_size_stealth_trading_price_impact_huang_tauchen_relative_jump_contribution_z_statistic_storesletten_telmer_yaron_countercyclical_idiosyncratic_olg_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn ang_piazzesi_wei_yield_curve_gdp_growth_forecast_sarkar_hong_callable_corporate_bond_effective_duration_jorion_zhang_intra_industry_cds_credit_contagion_jacquier_roome_forward_start_implied_vol_asymptotics_redon_stochastic_hazard_exposure_wrong_way_cva_emery_liu_cointegrated_spark_spread_mean_reversion_sarno_valente_time_varying_fundamentals_fx_selection_jeannin_pistorius_wiener_hopf_levy_barrier_greeks_gordy_juneja_nested_simulation_portfolio_risk_allocation_madhavan_cheng_upstairs_downstairs_block_liquidity_mcaleer_medeiros_multiple_regime_smooth_transition_har_mankiw_zeldes_stockholder_consumption_segmentation_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let apw = ql_curves::evaluate_ang_piazzesi_wei_yield_curve_gdp_growth_forecast(
        &ql_curves::AngPiazzesiWeiGdpYieldSpec {
            short_rate_level: x0 * 0.002 + 0.042,
            yield_curve_term_spread: x1 * 0.001 + 0.0115,
            lagged_gdp_growth: x2 * 0.001 + 0.024,
            macro_risk_price_lambda: x3 * 0.02 + 0.32,
            forecast_horizon_quarters: T::from_f64(4.0),
        },
    );

    let sh = ql_fixed_income::evaluate_sarkar_hong_callable_corporate_bond_effective_duration(
        &ql_fixed_income::SarkarHongCallableDurationSpec {
            risk_free_rate: x0 * 0.002 + 0.045,
            firm_coverage_ratio: x1 * 0.05 + 1.55,
            interest_rate_volatility: x2 * 0.001 + 0.016,
            asset_value_volatility: x3 * 0.01 + 0.24,
            straight_bond_duration: T::from_f64(8.2),
        },
    );

    let jz = ql_credit::evaluate_jorion_zhang_intra_industry_cds_credit_contagion(
        &ql_credit::JorionZhangCreditContagionSpec {
            event_firm_cds_jump_bps: x0 * 10.0 + 240.0,
            industry_correlation: x1 * 0.02 + 0.58,
            industry_herfindahl_concentration: x2 * 0.02 + 0.28,
            peer_leverage_ratio: x3 * 0.02 + 0.46,
        },
    );

    let jr = ql_vol::evaluate_jacquier_roome_forward_start_implied_vol_asymptotics(
        &ql_vol::JacquierRoomeForwardSmileSpec {
            forward_start_date_years: x0 * 0.05 + 1.0,
            forward_tenor_years: T::from_f64(0.25),
            long_run_variance_theta: x1 * 0.002 + 0.044,
            vol_of_variance_xi: x2 * 0.02 + 0.42,
            spot_vol_correlation_rho: T::from_f64(-0.68),
            forward_log_moneyness: x3 * -0.005 - 0.08,
        },
    );

    let red = ql_xva::evaluate_redon_stochastic_hazard_exposure_wrong_way_cva(
        &ql_xva::RedonStochasticHazardWwrSpec {
            unconditional_epe: x0 * 0.6 + 18.0,
            hazard_intensity_volatility: x1 * 0.03 + 0.55,
            exposure_relative_volatility: x2 * 0.02 + 0.42,
            exposure_hazard_correlation: x3 * 0.02 + 0.48,
            baseline_hazard_rate: T::from_f64(0.025),
        },
    );

    let el = ql_commodities::evaluate_emery_liu_cointegrated_spark_spread_mean_reversion(
        &ql_commodities::EmeryLiuCointegratedSparkSpec {
            electricity_futures_price: x0 * 1.5 + 58.0,
            natural_gas_futures_price: x1 * 0.1 + 4.80,
            cointegrating_heat_rate: T::from_f64(8.5),
            error_correction_speed: x2 * 0.1 + 2.40,
            spark_spread_volatility: x3 * 0.5 + 16.0,
        },
    );

    let sv = ql_fx::evaluate_sarno_valente_time_varying_fundamentals_fx_selection(
        &ql_fx::SarnoValenteEvolvingFxSpec {
            monetary_ppp_signal: x0 * 0.002 + 0.032,
            taylor_rule_rate_signal: x1 * 0.002 + 0.018,
            net_foreign_asset_signal: x2 * -0.001 - 0.012,
            regime_instability_intensity: x3 * 0.03 + 0.65,
        },
    );

    let jp = ql_exotics::evaluate_jeannin_pistorius_wiener_hopf_levy_barrier_greeks(
        &ql_exotics::JeanninPistoriusLevyBarrierSpec {
            spot_price: x0 * 1.5 + 100.0,
            lower_knockout_barrier: x1 * 1.0 + 86.0,
            diffusion_volatility: x2 * 0.01 + 0.20,
            downward_jump_decay_eta: x3 * 0.2 + 6.5,
            jump_arrival_intensity: T::from_f64(1.20),
        },
    );

    let gj = ql_portfolio::evaluate_gordy_juneja_nested_simulation_portfolio_risk_allocation(
        &ql_portfolio::GordyJunejaNestedRiskSpec {
            total_compute_budget_k: x0 * 25.0 + 500.0,
            inner_repricing_noise_std: x1 * 0.08 + 1.85,
            quantile_loss_density: x2 * 0.002 + 0.042,
            tail_density_steepness: x3 * 0.03 + 0.68,
        },
    );

    let mc = ql_portfolio::evaluate_madhavan_cheng_upstairs_downstairs_block_liquidity(
        &ql_portfolio::MadhavanChengBlockExecutionSpec {
            normalized_block_size: x0 * 0.01 + 0.14,
            liquidity_reputation_credibility: x1 * 0.02 + 0.72,
            downstairs_adverse_selection_slope: x2 * 5.0 + 180.0,
            upstairs_search_commission_bps: x3 * 0.3 + 9.5,
        },
    );

    let mm = ql_dml::evaluate_mcaleer_medeiros_multiple_regime_smooth_transition_har(
        &ql_dml::McAleerMedeirosHarstSpec {
            daily_realized_vol: x0 * 0.01 + 0.18,
            weekly_realized_vol: x1 * 0.008 + 0.165,
            monthly_realized_vol: T::from_f64(0.155),
            return_transition_z: x2 * -0.1 - 1.45,
            smooth_transition_slope: x3 * 0.1 + 2.20,
        },
    );

    let mz = ql_models::evaluate_mankiw_zeldes_stockholder_consumption_segmentation_sdf(
        &ql_models::MankiwZeldesStockholderConfig {
            aggregate_consumption_volatility: x0 * 0.001 + 0.018,
            stockholder_volatility_multiplier: x1 * 0.05 + 1.85,
            stockholder_return_correlation: x2 * 0.02 + 0.68,
            equity_market_volatility: T::from_f64(0.17),
            stockholder_risk_aversion: x3 * 0.3 + 9.5,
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

def_dual4_benchmark! { benchmark_ang_piazzesi_wei_yield_curve_gdp_growth_forecast_sarkar_hong_callable_corporate_bond_effective_duration_jorion_zhang_intra_industry_cds_credit_contagion_jacquier_roome_forward_start_implied_vol_asymptotics_redon_stochastic_hazard_exposure_wrong_way_cva_emery_liu_cointegrated_spark_spread_mean_reversion_sarno_valente_time_varying_fundamentals_fx_selection_jeannin_pistorius_wiener_hopf_levy_barrier_greeks_gordy_juneja_nested_simulation_portfolio_risk_allocation_madhavan_cheng_upstairs_downstairs_block_liquidity_mcaleer_medeiros_multiple_regime_smooth_transition_har_mankiw_zeldes_stockholder_consumption_segmentation_sdf => "136_ang_piazzesi_wei_yield_curve_gdp_growth_forecast_sarkar_hong_callable_corporate_bond_effective_duration_jorion_zhang_intra_industry_cds_credit_contagion_jacquier_roome_forward_start_implied_vol_asymptotics_redon_stochastic_hazard_exposure_wrong_way_cva_emery_liu_cointegrated_spark_spread_mean_reversion_sarno_valente_time_varying_fundamentals_fx_selection_jeannin_pistorius_wiener_hopf_levy_barrier_greeks_gordy_juneja_nested_simulation_portfolio_risk_allocation_madhavan_cheng_upstairs_downstairs_block_liquidity_mcaleer_medeiros_multiple_regime_smooth_transition_har_mankiw_zeldes_stockholder_consumption_segmentation_sdf", "Ang-Piazzesi-Wei-GDP-Yield / Sarkar-Hong-Callable-Duration / Jorion-Zhang-CDS-Contagion / Jacquier-Roome-Forward-Smile / Redon-Hazard-Exposure-WWR / Emery-Liu-Cointegrated-Spark / Sarno-Valente-Evolving-FX / Jeannin-Pistorius-Levy-Barrier / Gordy-Juneja-Nested-Risk / Madhavan-Cheng-Upstairs-Block / McAleer-Medeiros-HARST-RV / Mankiw-Zeldes-Stockholder-SDF AD", 1e-5, ang_piazzesi_wei_yield_curve_gdp_growth_forecast_sarkar_hong_callable_corporate_bond_effective_duration_jorion_zhang_intra_industry_cds_credit_contagion_jacquier_roome_forward_start_implied_vol_asymptotics_redon_stochastic_hazard_exposure_wrong_way_cva_emery_liu_cointegrated_spark_spread_mean_reversion_sarno_valente_time_varying_fundamentals_fx_selection_jeannin_pistorius_wiener_hopf_levy_barrier_greeks_gordy_juneja_nested_simulation_portfolio_risk_allocation_madhavan_cheng_upstairs_downstairs_block_liquidity_mcaleer_medeiros_multiple_regime_smooth_transition_har_mankiw_zeldes_stockholder_consumption_segmentation_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn poole_whitesell_corridor_reserve_demand_green_shoven_interest_rate_lock_in_mortgage_duration_chapovsky_rennie_tavares_stochastic_intensity_cdo_ren_madan_qian_calibrated_local_stochastic_vol_sorensen_bollier_swap_default_replacement_cva_heinkel_howe_hughes_commodity_convenience_yield_jeanne_rose_noise_trader_exchange_rate_regime_ballotta_haberman_floating_ratchet_annuity_cliquet_heaton_lucas_background_income_risk_portfolio_choice_seppi_upstairs_block_market_equilibrium_price_impact_gobbi_mancini_semimartingale_jump_truncation_covariation_campbell_mankiw_rule_of_thumb_consumption_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let pw = ql_curves::evaluate_poole_whitesell_corridor_reserve_demand(
        &ql_curves::PooleWhitesellCorridorReserveSpec {
            deposit_facility_rate_bps: x0 * 5.0 + 425.0,
            lending_facility_rate_bps: x1 * 8.0 + 475.0,
            aggregate_reserve_buffer: x2 * -1.5 + 18.0,
            payment_shock_volatility: x3 * 1.5 + 25.0,
            interbank_friction_wedge_bps: T::from_f64(6.0),
        },
    );

    let gs = ql_fixed_income::evaluate_green_shoven_interest_rate_lock_in_mortgage_duration(
        &ql_fixed_income::GreenShovenMortgageLockInSpec {
            contract_coupon_rate: T::from_f64(0.035),
            current_market_mortgage_rate: x0 * 0.003 + 0.068,
            baseline_mobility_cpr: x1 * 0.005 + 0.11,
            lock_in_sensitivity_beta: x2 * 1.2 + 28.0,
            remaining_amortization_years: x3 * 0.8 + 22.0,
        },
    );

    let crt = ql_credit::evaluate_chapovsky_rennie_tavares_stochastic_intensity_cdo(
        &ql_credit::ChapovskyRennieTavaresCdoSpec {
            baseline_systemic_hazard_rate: x0 * 0.002 + 0.018,
            systemic_intensity_volatility: x1 * 0.002 + 0.032,
            systemic_jump_arrival_rate: x2 * 0.005 + 0.08,
            tranche_attachment_point: T::from_f64(0.03),
            tranche_detachment_point: x3 * 0.003 + 0.07,
        },
    );

    let rmq = ql_vol::evaluate_ren_madan_qian_calibrated_local_stochastic_vol(
        &ql_vol::RenMadanQianLocalStochVolSpec {
            dupire_local_volatility: x0 * 0.01 + 0.22,
            stochastic_volatility_state: x1 * 0.008 + 0.20,
            vol_of_vol_xi: x2 * 0.02 + 0.45,
            spot_vol_correlation: T::from_f64(-0.65),
            log_moneyness_k: x3 * -0.01 - 0.10,
        },
    );

    let sb = ql_xva::evaluate_sorensen_bollier_swap_default_replacement_cva(
        &ql_xva::SorensenBollierSwapDefaultSpec {
            forward_par_swap_rate: x0 * 0.002 + 0.042,
            contract_swap_coupon: T::from_f64(0.040),
            swap_rate_volatility: x1 * 0.01 + 0.22,
            counterparty_hazard_rate: x2 * 0.001 + 0.016,
            own_institution_hazard_rate: x3 * 0.0005 + 0.009,
        },
    );

    let hhh = ql_commodities::evaluate_heinkel_howe_hughes_commodity_convenience_yield(
        &ql_commodities::HeinkelHoweHughesConvenienceSpec {
            spot_commodity_price: x0 * 2.0 + 78.0,
            marginal_production_cost: x1 * 1.0 + 74.0,
            demand_price_volatility: x2 * 0.015 + 0.30,
            inventory_to_consumption_ratio: x3 * -0.008 + 0.16,
            financing_and_storage_rate: T::from_f64(0.065),
        },
    );

    let jr = ql_fx::evaluate_jeanne_rose_noise_trader_exchange_rate_regime(
        &ql_fx::JeanneRoseNoiseTraderFxSpec {
            fundamental_macro_volatility: x0 * 0.002 + 0.055,
            noise_sentiment_volatility: x1 * 0.004 + 0.085,
            noise_trader_entry_cost: x2 * -0.0008 + 0.012,
            arbitrageur_risk_aversion: x3 * 0.15 + 3.2,
            interest_rate_differential: T::from_f64(0.022),
        },
    );

    let bh = ql_exotics::evaluate_ballotta_haberman_floating_ratchet_annuity_cliquet(
        &ql_exotics::BallottaHabermanAnnuityCliquetSpec {
            guaranteed_conversion_rate: x0 * 0.002 + 0.090,
            annual_cliquet_floor_rate: x1 * 0.001 + 0.025,
            reference_portfolio_volatility: x2 * 0.008 + 0.16,
            bond_yield_volatility: x3 * 0.001 + 0.014,
            prevailing_annuity_yield: T::from_f64(0.045),
        },
    );

    let hl = ql_portfolio::evaluate_heaton_lucas_background_income_risk_portfolio_choice(
        &ql_portfolio::HeatonLucasBackgroundRiskConfig {
            equity_excess_return: x0 * 0.003 + 0.065,
            equity_volatility: x1 * 0.005 + 0.18,
            background_income_volatility: x2 * 0.01 + 0.24,
            income_equity_correlation: x3 * 0.02 + 0.35,
            background_income_wealth_share: T::from_f64(0.45),
        },
    );

    let sep = ql_portfolio::evaluate_seppi_upstairs_block_market_equilibrium_price_impact(
        &ql_portfolio::SeppiUpstairsBlockEquilibriumConfig {
            block_order_size_lots: x0 * 0.6 + 12.0,
            fundamental_volatility_bps: x1 * 3.0 + 85.0,
            upstairs_reputation_penalty_bps: x2 * 1.5 + 28.0,
            dealer_inventory_cost_bps_per_lot: x3 * 0.1 + 1.8,
            downstairs_kyle_lambda_bps_per_lot: T::from_f64(4.2),
        },
    );

    let gm = ql_dml::evaluate_gobbi_mancini_semimartingale_jump_truncation_covariation(
        &ql_dml::GobbiManciniJumpCovariationConfig {
            total_realized_quadratic_covariation: x0 * 0.002 + 0.028,
            asset_one_diffusive_volatility: x1 * 0.008 + 0.18,
            asset_two_diffusive_volatility: x2 * 0.008 + 0.22,
            diffusive_brownian_correlation: x3 * 0.02 + 0.52,
            truncation_threshold_multiplier: T::from_f64(3.5),
        },
    );

    let cm = ql_models::evaluate_campbell_mankiw_rule_of_thumb_consumption_sdf(
        &ql_models::CampbellMankiwRuleOfThumbConfig {
            rule_of_thumb_income_share_lambda: x0 * 0.02 + 0.48,
            expected_income_growth: x1 * 0.001 + 0.022,
            optimizer_intertemporal_elasticity: x2 * 0.02 + 0.45,
            disposable_income_volatility: x3 * 0.001 + 0.026,
            optimizer_risk_aversion_gamma: T::from_f64(6.5),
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

def_dual4_benchmark! { benchmark_poole_whitesell_corridor_reserve_demand_green_shoven_interest_rate_lock_in_mortgage_duration_chapovsky_rennie_tavares_stochastic_intensity_cdo_ren_madan_qian_calibrated_local_stochastic_vol_sorensen_bollier_swap_default_replacement_cva_heinkel_howe_hughes_commodity_convenience_yield_jeanne_rose_noise_trader_exchange_rate_regime_ballotta_haberman_floating_ratchet_annuity_cliquet_heaton_lucas_background_income_risk_portfolio_choice_seppi_upstairs_block_market_equilibrium_price_impact_gobbi_mancini_semimartingale_jump_truncation_covariation_campbell_mankiw_rule_of_thumb_consumption_sdf => "137_poole_whitesell_corridor_reserve_demand_green_shoven_interest_rate_lock_in_mortgage_duration_chapovsky_rennie_tavares_stochastic_intensity_cdo_ren_madan_qian_calibrated_local_stochastic_vol_sorensen_bollier_swap_default_replacement_cva_heinkel_howe_hughes_commodity_convenience_yield_jeanne_rose_noise_trader_exchange_rate_regime_ballotta_haberman_floating_ratchet_annuity_cliquet_heaton_lucas_background_income_risk_portfolio_choice_seppi_upstairs_block_market_equilibrium_price_impact_gobbi_mancini_semimartingale_jump_truncation_covariation_campbell_mankiw_rule_of_thumb_consumption_sdf", "Poole-Whitesell-Corridor-Reserves / Green-Shoven-Mortgage-LockIn / CRT-Stochastic-Intensity-CDO / Ren-Madan-Qian-Calibrated-LSV / Sorensen-Bollier-Swap-Default / HHH-RealOption-Convenience-Yield / Jeanne-Rose-Noise-Trader-FX / Ballotta-Haberman-GAO-Cliquet / Heaton-Lucas-Background-Risk / Seppi-Upstairs-Block-Impact / Gobbi-Mancini-Jump-Covariation / Campbell-Mankiw-RuleOfThumb-SDF AD", 1e-5, poole_whitesell_corridor_reserve_demand_green_shoven_interest_rate_lock_in_mortgage_duration_chapovsky_rennie_tavares_stochastic_intensity_cdo_ren_madan_qian_calibrated_local_stochastic_vol_sorensen_bollier_swap_default_replacement_cva_heinkel_howe_hughes_commodity_convenience_yield_jeanne_rose_noise_trader_exchange_rate_regime_ballotta_haberman_floating_ratchet_annuity_cliquet_heaton_lucas_background_income_risk_portfolio_choice_seppi_upstairs_block_market_equilibrium_price_impact_gobbi_mancini_semimartingale_jump_truncation_covariation_campbell_mankiw_rule_of_thumb_consumption_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn bernanke_reinhart_sack_monetary_policy_alternatives_yield_choi_getmansky_tookes_convertible_arbitrage_liquidity_das_hanouna_sarin_accounting_transparency_cds_spread_howison_rafailidis_rasmussen_volatility_derivatives_pde_li_mercurio_jumping_with_default_wrong_way_cva_caldana_fusai_characteristic_function_spread_option_froot_ramadorai_institutional_cross_border_fx_flow_gobet_euler_scheme_killed_diffusion_barrier_campbell_polk_vuolteenaho_growth_or_glamour_beta_barclay_warner_stealth_trading_medium_lot_concentration_barndorff_nielsen_shephard_winkel_levy_multipower_variation_abel_catching_up_with_the_joneses_habit_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let brs = ql_curves::evaluate_bernanke_reinhart_sack_monetary_policy_alternatives_yield(
        &ql_curves::BernankeReinhartSackPolicyYieldSpec {
            zlb_forward_guidance_horizon_years: x0 * 0.1 + 2.2,
            unconstrained_natural_rate: x1 * 0.002 + 0.032,
            lsap_duration_extraction_share: x2 * 0.015 + 0.24,
            bond_yield_volatility: x3 * 0.0008 + 0.011,
            target_bond_maturity_years: T::from_f64(10.0),
        },
    );

    let cgt = ql_fixed_income::evaluate_choi_getmansky_tookes_convertible_arbitrage_liquidity(
        &ql_fixed_income::ChoiGetmanskyTookesConvertibleLiquiditySpec {
            convertible_issue_to_equity_cap: x0 * 0.004 + 0.08,
            arbitrageur_participation_share: x1 * 0.02 + 0.72,
            initial_conversion_delta: x2 * 0.02 + 0.58,
            underlying_stock_volatility: x3 * 0.015 + 0.34,
            baseline_stock_illiquidity_bps: T::from_f64(18.0),
        },
    );

    let dhs = ql_credit::evaluate_das_hanouna_sarin_accounting_transparency_cds_spread(
        &ql_credit::DasHanounaSarinHybridCdsSpec {
            market_distance_to_default: x0 * 0.1 + 2.8,
            accounting_health_z_score: x1 * 0.08 + 1.65,
            accounting_opacity_index: x2 * 0.01 + 0.14,
            firm_leverage_ratio: x3 * 0.02 + 0.44,
            systemic_risk_premium_multiplier: T::from_f64(1.25),
        },
    );

    let hrr = ql_vol::evaluate_howison_rafailidis_rasmussen_volatility_derivatives_pde(
        &ql_vol::HowisonRafailidisRasmussenVolDerivSpec {
            initial_instantaneous_volatility: x0 * 0.01 + 0.21,
            long_run_mean_volatility: x1 * 0.01 + 0.23,
            volatility_mean_reversion_speed: x2 * 0.1 + 2.2,
            volatility_of_volatility: x3 * 0.02 + 0.36,
            discrete_sampling_interval_years: T::from_f64(0.004),
        },
    );

    let lm = ql_xva::evaluate_li_mercurio_jumping_with_default_wrong_way_cva(
        &ql_xva::LiMercurioJumpAtDefaultWwrSpec {
            baseline_pre_default_epe: x0 * 0.6 + 14.0,
            jump_at_default_proportion: x1 * 0.02 + 0.38,
            pre_default_hazard_rate: x2 * 0.001 + 0.022,
            diffusive_exposure_credit_correlation: x3 * 0.02 + 0.42,
            loss_given_default: T::from_f64(0.60),
        },
    );

    let cf = ql_commodities::evaluate_caldana_fusai_characteristic_function_spread_option(
        &ql_commodities::CaldanaFusaiSpreadOptionSpec {
            forward_price_leg_one: x0 * 1.5 + 64.0,
            forward_price_leg_two: x1 * 1.0 + 48.0,
            spread_strike_price: T::from_f64(12.0),
            volatility_leg_one: x2 * 0.015 + 0.32,
            volatility_leg_two: x3 * 0.012 + 0.28,
            cross_leg_correlation: T::from_f64(0.68),
        },
    );

    let fr = ql_fx::evaluate_froot_ramadorai_institutional_cross_border_fx_flow(
        &ql_fx::FrootRamadoraiInstitutionalFxFlowSpec {
            standardized_institutional_flow: x0 * 0.1 + 1.45,
            real_interest_rate_differential_shock: x1 * 0.001 + 0.012,
            flow_price_pressure_lambda_bps: x2 * 2.0 + 42.0,
            expected_return_decay_speed: x3 * 0.02 + 0.38,
        },
    );

    let gob = ql_exotics::evaluate_gobet_euler_scheme_killed_diffusion_barrier(
        &ql_exotics::GobetKilledDiffusionBarrierSpec {
            spot_price: x0 * 1.5 + 100.0,
            upper_knockout_barrier: x1 * 1.0 + 116.0,
            strike_price: T::from_f64(98.0),
            barrier_diffusion_volatility: x2 * 0.01 + 0.22,
            euler_time_step_years: x3 * 0.001 + 0.02,
        },
    );

    let cpv = ql_portfolio::evaluate_campbell_polk_vuolteenaho_growth_or_glamour_beta(
        &ql_portfolio::CampbellPolkVuolteenahoFundamentalBetaConfig {
            firm_cash_flow_news_beta: x0 * 0.02 + 0.42,
            firm_discount_rate_news_beta: x1 * 0.03 + 0.78,
            book_to_market_ratio: x2 * 0.04 + 0.85,
            icapm_risk_aversion_gamma: x3 * 0.2 + 6.5,
            aggregate_market_variance: T::from_f64(0.025),
        },
    );

    let bw = ql_portfolio::evaluate_barclay_warner_stealth_trading_medium_lot_concentration(
        &ql_portfolio::BarclayWarnerStealthTradingConfig {
            private_information_intensity: x0 * 0.08 + 1.35,
            small_lot_fixed_ticket_cost_bps: x1 * 0.6 + 14.0,
            large_block_detection_penalty_bps: x2 * 1.2 + 32.0,
            medium_size_trade_count_share: x3 * 0.02 + 0.38,
        },
    );

    let bnsw = ql_dml::evaluate_barndorff_nielsen_shephard_winkel_levy_multipower_variation(
        &ql_dml::BarndorffNielsenShephardWinkelMpvConfig {
            integrated_diffusive_variance: x0 * 0.002 + 0.032,
            integrated_quarticity: x1 * 0.0001 + 0.0014,
            blumenthal_getoor_jump_index: x2 * 0.04 + 0.85,
            max_adjacent_power_order: x3 * 0.02 + 0.50,
            intraday_sampling_frequency: T::from_f64(78.0),
        },
    );

    let abel = ql_models::evaluate_abel_catching_up_with_the_joneses_habit_sdf(
        &ql_models::AbelCatchingUpWithTheJonesesConfig {
            relative_risk_aversion_alpha: x0 * 0.2 + 6.0,
            external_habit_benchmark_gamma: x1 * 0.02 + 0.85,
            mean_consumption_growth: x2 * 0.001 + 0.018,
            consumption_growth_volatility: x3 * 0.001 + 0.024,
            subjective_discount_beta: T::from_f64(0.985),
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

def_dual4_benchmark! { benchmark_bernanke_reinhart_sack_monetary_policy_alternatives_yield_choi_getmansky_tookes_convertible_arbitrage_liquidity_das_hanouna_sarin_accounting_transparency_cds_spread_howison_rafailidis_rasmussen_volatility_derivatives_pde_li_mercurio_jumping_with_default_wrong_way_cva_caldana_fusai_characteristic_function_spread_option_froot_ramadorai_institutional_cross_border_fx_flow_gobet_euler_scheme_killed_diffusion_barrier_campbell_polk_vuolteenaho_growth_or_glamour_beta_barclay_warner_stealth_trading_medium_lot_concentration_barndorff_nielsen_shephard_winkel_levy_multipower_variation_abel_catching_up_with_the_joneses_habit_sdf => "138_bernanke_reinhart_sack_monetary_policy_alternatives_yield_choi_getmansky_tookes_convertible_arbitrage_liquidity_das_hanouna_sarin_accounting_transparency_cds_spread_howison_rafailidis_rasmussen_volatility_derivatives_pde_li_mercurio_jumping_with_default_wrong_way_cva_caldana_fusai_characteristic_function_spread_option_froot_ramadorai_institutional_cross_border_fx_flow_gobet_euler_scheme_killed_diffusion_barrier_campbell_polk_vuolteenaho_growth_or_glamour_beta_barclay_warner_stealth_trading_medium_lot_concentration_barndorff_nielsen_shephard_winkel_levy_multipower_variation_abel_catching_up_with_the_joneses_habit_sdf", "BRS-Unconventional-Policy-Yield / CGT-Convertible-Arb-Liquidity / DHS-Accounting-Market-CDS / HRR-Volatility-Swap-PDE / Li-Mercurio-Jump-Default-CVA / Caldana-Fusai-Spread-Bound / Froot-Ramadorai-FX-Flows / Gobet-Euler-Killed-Barrier / CPV-Growth-Glamour-Beta / Barclay-Warner-Stealth-Lots / BNSW-Levy-Multipower-Variation / Abel-Catching-Up-Joneses-SDF AD", 1e-5, bernanke_reinhart_sack_monetary_policy_alternatives_yield_choi_getmansky_tookes_convertible_arbitrage_liquidity_das_hanouna_sarin_accounting_transparency_cds_spread_howison_rafailidis_rasmussen_volatility_derivatives_pde_li_mercurio_jumping_with_default_wrong_way_cva_caldana_fusai_characteristic_function_spread_option_froot_ramadorai_institutional_cross_border_fx_flow_gobet_euler_scheme_killed_diffusion_barrier_campbell_polk_vuolteenaho_growth_or_glamour_beta_barclay_warner_stealth_trading_medium_lot_concentration_barndorff_nielsen_shephard_winkel_levy_multipower_variation_abel_catching_up_with_the_joneses_habit_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn carpenter_demiralp_liquidity_effect_reserve_balances_titman_torous_commercial_mortgage_contingent_claims_finger_one_factor_creditmetrics_cdo_granularity_antonov_konikov_spector_free_boundary_sabr_smile_jarrow_yu_primary_secondary_contagion_counterparty_cva_kolb_is_normal_backwardation_normal_commodity_futures_mancini_griffoli_ranaldo_excess_liquidity_fx_swap_cip_haastrecht_lord_pelsser_schrager_stochastic_rate_vol_cliquet_viceira_labor_income_retirement_portfolio_choice_saar_institutional_order_flow_search_price_impact_mykland_zhang_econometrics_of_high_frequency_data_anova_gali_keeping_up_with_the_joneses_consumption_externalities_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let cd = ql_curves::evaluate_carpenter_demiralp_liquidity_effect_reserve_balances(
        &ql_curves::CarpenterDemiralpLiquidityEffectSpec {
            target_fed_funds_rate_bps: x0 * 10.0 + 450.0,
            unanticipated_reserve_shock: x1 * -0.4 - 3.5,
            baseline_reserve_balance: x2 * 1.0 + 22.0,
            maintenance_period_day_weight: x3 * 0.05 + 1.35,
            large_bank_clearing_share: T::from_f64(0.62),
        },
    );

    let tt = ql_fixed_income::evaluate_titman_torous_commercial_mortgage_contingent_claims(
        &ql_fixed_income::TitmanTorousCommercialMortgageSpec {
            commercial_property_ltv: x0 * 0.02 + 0.72,
            property_asset_volatility: x1 * 0.01 + 0.17,
            net_operating_income_yield: x2 * 0.002 + 0.065,
            interest_rate_volatility: x3 * 0.001 + 0.014,
            remaining_balloon_maturity_years: T::from_f64(7.0),
        },
    );

    let fin = ql_credit::evaluate_finger_one_factor_creditmetrics_cdo_granularity(
        &ql_credit::FingerCreditMetricsGranularityCdoSpec {
            obligor_default_probability: x0 * 0.003 + 0.042,
            asset_factor_correlation: x1 * 0.015 + 0.24,
            effective_obligor_count: x2 * 5.0 + 125.0,
            senior_tranche_attachment: x3 * 0.005 + 0.10,
            loss_given_default: T::from_f64(0.60),
        },
    );

    let aks = ql_vol::evaluate_antonov_konikov_spector_free_boundary_sabr_smile(
        &ql_vol::AntonovKonikovSpectorFreeSabrSpec {
            forward_rate: x0 * 0.001 + 0.008,
            strike_rate: x1 * -0.0005 - 0.002,
            initial_sabr_alpha: x2 * 0.001 + 0.012,
            cev_backbone_beta: x3 * 0.01 + 0.25,
            vol_of_vol_nu: T::from_f64(0.45),
            rate_vol_correlation_rho: T::from_f64(-0.35),
        },
    );

    let jy = ql_xva::evaluate_jarrow_yu_primary_secondary_contagion_counterparty_cva(
        &ql_xva::JarrowYuPrimarySecondaryContagionSpec {
            primary_firm_hazard_rate: x0 * 0.002 + 0.025,
            secondary_firm_baseline_hazard: x1 * 0.001 + 0.018,
            contagion_hazard_jump: x2 * 0.004 + 0.065,
            contract_maturity_years: x3 * 0.2 + 5.0,
            reference_exposure: T::from_f64(20.0),
        },
    );

    let kolb = ql_commodities::evaluate_kolb_is_normal_backwardation_normal_commodity_futures(
        &ql_commodities::KolbBackwardationTestSpec {
            net_short_hedging_imbalance: x0 * 0.02 + 0.22,
            storage_difficulty_index: x1 * 0.03 + 0.65,
            cost_of_carry_rate: x2 * 0.003 + 0.068,
            sample_return_standard_error: x3 * 0.001 + 0.025,
            spot_commodity_price: T::from_f64(85.0),
        },
    );

    let mgr = ql_fx::evaluate_mancini_griffoli_ranaldo_excess_liquidity_fx_swap_cip(
        &ql_fx::ManciniGriffoliRanaldoCipSpec {
            usd_libor_ois_spread_bps: x0 * 2.0 + 45.0,
            foreign_ibor_ois_spread_bps: x1 * 1.0 + 28.0,
            repo_funding_scarcity_bps: x2 * 1.5 + 32.0,
            central_bank_swap_line_relief: x3 * 0.02 + 0.35,
            fx_spot_volatility: T::from_f64(0.14),
        },
    );

    let hlps = ql_exotics::evaluate_haastrecht_lord_pelsser_schrager_stochastic_rate_vol_cliquet(
        &ql_exotics::HaastrechtLordPelsserSchragerCliquetSpec {
            initial_equity_volatility: x0 * 0.01 + 0.20,
            schobel_zhu_vol_of_vol: x1 * 0.015 + 0.32,
            hull_white_rate_volatility: x2 * 0.001 + 0.013,
            equity_rate_correlation: x3 * 0.02 + 0.28,
            equity_vol_correlation: T::from_f64(-0.62),
            periodic_ratchet_cap: T::from_f64(0.09),
        },
    );

    let vic = ql_portfolio::evaluate_viceira_labor_income_retirement_portfolio_choice(
        &ql_portfolio::ViceiraLaborIncomeRetirementConfig {
            equity_risk_premium: x0 * 0.002 + 0.062,
            equity_volatility: x1 * 0.008 + 0.18,
            labor_income_shock_volatility: x2 * 0.005 + 0.10,
            labor_stock_correlation: x3 * 0.02 + 0.25,
            retirement_hazard_probability: T::from_f64(0.04),
        },
    );

    let saar = ql_portfolio::evaluate_saar_institutional_order_flow_search_price_impact(
        &ql_portfolio::SaarBlockImpactAsymmetryConfig {
            block_trade_size: x0 * 0.3 + 5.0,
            favorable_signal_prior_prob: x1 * 0.01 + 0.24,
            institutional_holding_fraction: x2 * 0.01 + 0.12,
            prior_price_run_up_index: x3 * 0.01 + 0.15,
        },
    );

    let mz = ql_dml::evaluate_mykland_zhang_econometrics_of_high_frequency_data_anova(
        &ql_dml::MyklandZhangDiffusionAnovaConfig {
            dependent_realized_quadratic_variation: x0 * 0.002 + 0.042,
            regressor_realized_quadratic_variation: x1 * 0.001 + 0.028,
            realized_quadratic_covariation: x2 * 0.001 + 0.026,
            local_beta_variation_volatility: x3 * 0.01 + 0.18,
            block_window_size_k: T::from_f64(26.0),
        },
    );

    let gali = ql_models::evaluate_gali_keeping_up_with_the_joneses_consumption_externalities_sdf(
        &ql_models::GaliKeepingUpWithTheJonesesConfig {
            individual_risk_aversion_sigma: x0 * 0.2 + 5.5,
            consumption_externality_gamma: x1 * 0.02 + 0.45,
            mean_consumption_growth: x2 * 0.001 + 0.019,
            consumption_growth_volatility: x3 * 0.001 + 0.022,
            equity_dividend_volatility: T::from_f64(0.14),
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

def_dual4_benchmark! { benchmark_carpenter_demiralp_liquidity_effect_reserve_balances_titman_torous_commercial_mortgage_contingent_claims_finger_one_factor_creditmetrics_cdo_granularity_antonov_konikov_spector_free_boundary_sabr_smile_jarrow_yu_primary_secondary_contagion_counterparty_cva_kolb_is_normal_backwardation_normal_commodity_futures_mancini_griffoli_ranaldo_excess_liquidity_fx_swap_cip_haastrecht_lord_pelsser_schrager_stochastic_rate_vol_cliquet_viceira_labor_income_retirement_portfolio_choice_saar_institutional_order_flow_search_price_impact_mykland_zhang_econometrics_of_high_frequency_data_anova_gali_keeping_up_with_the_joneses_consumption_externalities_sdf => "139_carpenter_demiralp_liquidity_effect_reserve_balances_titman_torous_commercial_mortgage_contingent_claims_finger_one_factor_creditmetrics_cdo_granularity_antonov_konikov_spector_free_boundary_sabr_smile_jarrow_yu_primary_secondary_contagion_counterparty_cva_kolb_is_normal_backwardation_normal_commodity_futures_mancini_griffoli_ranaldo_excess_liquidity_fx_swap_cip_haastrecht_lord_pelsser_schrager_stochastic_rate_vol_cliquet_viceira_labor_income_retirement_portfolio_choice_saar_institutional_order_flow_search_price_impact_mykland_zhang_econometrics_of_high_frequency_data_anova_gali_keeping_up_with_the_joneses_consumption_externalities_sdf", "Carpenter-Demiralp-Liquidity-Reserves / Titman-Torous-CMBS-Default / Finger-CreditMetrics-Granularity / AKS-Free-Boundary-SABR / Jarrow-Yu-Contagion-CVA / Kolb-Backwardation-Regime / MGR-FX-Swap-CIP-Liquidity / HLPS-SZHW-Ratchet-Cliquet / Viceira-Labor-Retirement-Portfolio / Saar-Block-Impact-Asymmetry / Mykland-Zhang-HFD-ANOVA / Gali-Keeping-Up-Joneses-SDF AD", 1e-5, carpenter_demiralp_liquidity_effect_reserve_balances_titman_torous_commercial_mortgage_contingent_claims_finger_one_factor_creditmetrics_cdo_granularity_antonov_konikov_spector_free_boundary_sabr_smile_jarrow_yu_primary_secondary_contagion_counterparty_cva_kolb_is_normal_backwardation_normal_commodity_futures_mancini_griffoli_ranaldo_excess_liquidity_fx_swap_cip_haastrecht_lord_pelsser_schrager_stochastic_rate_vol_cliquet_viceira_labor_income_retirement_portfolio_choice_saar_institutional_order_flow_search_price_impact_mykland_zhang_econometrics_of_high_frequency_data_anova_gali_keeping_up_with_the_joneses_consumption_externalities_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn kuttner_monetary_policy_surprises_bill_bond_yield_bliss_ronn_callable_treasury_implied_volatility_spread_nashikkar_subrahmanyam_mahanti_latent_liquidity_cds_basis_swishchuk_markov_modulated_stochastic_vol_variance_swap_biffis_blake_pitotti_sun_collateralized_longevity_swap_cva_alexander_cointegration_tracking_commodity_spread_mark_exchange_rate_fundamentals_long_horizon_predictability_pelsser_analytical_contour_double_barrier_option_kalkbrener_axiomatic_capital_allocation_coherent_risk_chan_lakonishok_institutional_trade_package_price_impact_kristensen_nonparametric_filtered_spot_volatility_cecchetti_lam_mark_markov_switching_dividend_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let kut = ql_curves::evaluate_kuttner_monetary_policy_surprises_bill_bond_yield(
        &ql_curves::KuttnerMonetarySurpriseYieldSpec {
            raw_target_rate_change_bps: x0 * 1.0 + 25.0,
            spot_month_futures_change_bps: x1 * 0.5 + 8.5,
            month_elapsed_day_fraction: x2 * 0.02 + 0.50,
            policy_persistence_factor: x3 * 0.02 + 0.82,
            bond_maturity_years: T::from_f64(5.0),
        },
    );

    let br = ql_fixed_income::evaluate_bliss_ronn_callable_treasury_implied_volatility_spread(
        &ql_fixed_income::BlissRonnCallableTreasurySpec {
            forward_tail_par_yield: x0 * 0.002 + 0.052,
            callable_bond_coupon_rate: x1 * 0.002 + 0.060,
            time_to_first_call_years: x2 * 0.1 + 3.5,
            forward_yield_volatility: x3 * 0.01 + 0.16,
            tail_annuity_duration: T::from_f64(4.35),
        },
    );

    let nsm = ql_credit::evaluate_nashikkar_subrahmanyam_mahanti_latent_liquidity_cds_basis(
        &ql_credit::NashikkarSubrahmanyamMahantiCdsBasisSpec {
            latent_bond_liquidity_score: x0 * 0.02 + 0.34,
            bond_short_borrowing_cost_bps: x1 * 2.0 + 42.0,
            cds_bid_ask_spread_bps: x2 * 0.8 + 14.0,
            arbitrageur_funding_spread_bps: x3 * 2.5 + 55.0,
            reference_cds_spread_bps: T::from_f64(165.0),
        },
    );

    let swi = ql_vol::evaluate_swishchuk_markov_modulated_stochastic_vol_variance_swap(
        &ql_vol::SwishchukMarkovModulatedVarswapSpec {
            initial_instantaneous_variance: x0 * 0.002 + 0.042,
            calm_regime_long_run_variance: x1 * 0.002 + 0.032,
            stressed_regime_long_run_variance: x2 * 0.004 + 0.095,
            calm_to_stressed_transition_rate: x3 * 0.04 + 0.85,
            variance_mean_reversion_speed: T::from_f64(2.40),
            vol_of_variance: T::from_f64(0.38),
        },
    );

    let bbps = ql_xva::evaluate_biffis_blake_pitotti_sun_collateralized_longevity_swap_cva(
        &ql_xva::BiffisBlakePitottiSunLongevitySwapCvaSpec {
            uncollateralized_longevity_epe_pct: x0 * 0.2 + 4.2,
            csa_collateral_threshold_pct: x1 * 0.1 + 1.5,
            longevity_improvement_volatility: x2 * 0.01 + 0.14,
            counterparty_hazard_rate: x3 * 0.001 + 0.022,
            longevity_credit_wwr_correlation: T::from_f64(0.35),
        },
    );

    let alex = ql_commodities::evaluate_alexander_cointegration_tracking_commodity_spread(
        &ql_commodities::AlexanderCointegrationSpreadSpec {
            log_price_commodity_one: x0 * 0.02 + 4.35,
            log_price_commodity_two: x1 * 0.02 + 4.18,
            long_run_cointegrating_beta: x2 * 0.01 + 1.04,
            short_run_correlation_beta: x3 * 0.01 + 0.82,
            error_correction_speed_alpha: T::from_f64(0.36),
        },
    );

    let mark = ql_fx::evaluate_mark_exchange_rate_fundamentals_long_horizon_predictability(
        &ql_fx::MarkLongHorizonFxPredictabilitySpec {
            log_monetary_fundamental: x0 * 0.01 + 0.14,
            log_spot_exchange_rate: x1 * 0.005 + 0.05,
            quarterly_mean_reversion_speed: x2 * 0.004 + 0.075,
            forecast_horizon_quarters: x3 * 0.5 + 16.0,
            quarterly_exchange_rate_volatility: T::from_f64(0.048),
        },
    );

    let pel = ql_exotics::evaluate_pelsser_analytical_contour_double_barrier_option(
        &ql_exotics::PelsserContourDoubleBarrierSpec {
            spot_price: x0 * 1.5 + 100.0,
            lower_barrier: x1 * 0.8 + 82.0,
            upper_barrier: x2 * 1.0 + 122.0,
            volatility: x3 * 0.01 + 0.22,
            maturity_years: T::from_f64(1.0),
        },
    );

    let kalk = ql_portfolio::evaluate_kalkbrener_axiomatic_capital_allocation_coherent_risk(
        &ql_portfolio::KalkbrenerAxiomaticAllocationConfig {
            subportfolio_loss_volatility: x0 * 0.8 + 18.0,
            total_portfolio_loss_volatility: x1 * 2.0 + 95.0,
            tail_loss_correlation: x2 * 0.02 + 0.64,
            tail_probability_complement: x3 * 0.001 + 0.025,
            tail_kurtosis_multiplier: T::from_f64(1.28),
        },
    );

    let cl = ql_portfolio::evaluate_chan_lakonishok_institutional_trade_package_price_impact(
        &ql_portfolio::ChanLakonishokTradePackageConfig {
            package_to_daily_volume_ratio: x0 * 0.02 + 0.35,
            package_duration_days: x1 * 0.2 + 4.0,
            manager_urgency_turnover_score: x2 * 0.03 + 0.68,
            market_cap_liquidity_depth: x3 * 0.05 + 1.25,
        },
    );

    let kris = ql_dml::evaluate_kristensen_nonparametric_filtered_spot_volatility(
        &ql_dml::KristensenFilteredSpotVolatilityConfig {
            local_squared_return_intensity: x0 * 0.002 + 0.038,
            spot_variance_curvature: x1 * 0.01 + 0.14,
            spot_variance_diffusion_vol: x2 * 0.02 + 0.35,
            high_frequency_sample_size: x3 * 15.0 + 390.0,
            kernel_roughness_l2_norm: T::from_f64(0.2821),
        },
    );

    let clm = ql_models::evaluate_cecchetti_lam_mark_markov_switching_dividend_sdf(
        &ql_models::CecchettiLamMarkMarkovSwitchingConfig {
            expansion_growth_rate: x0 * 0.002 + 0.028,
            contraction_growth_rate: x1 * -0.002 - 0.035,
            expansion_persistence_prob: x2 * 0.01 + 0.92,
            contraction_persistence_prob: x3 * 0.02 + 0.68,
            relative_risk_aversion_gamma: T::from_f64(4.2),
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

def_dual4_benchmark! { benchmark_kuttner_monetary_policy_surprises_bill_bond_yield_bliss_ronn_callable_treasury_implied_volatility_spread_nashikkar_subrahmanyam_mahanti_latent_liquidity_cds_basis_swishchuk_markov_modulated_stochastic_vol_variance_swap_biffis_blake_pitotti_sun_collateralized_longevity_swap_cva_alexander_cointegration_tracking_commodity_spread_mark_exchange_rate_fundamentals_long_horizon_predictability_pelsser_analytical_contour_double_barrier_option_kalkbrener_axiomatic_capital_allocation_coherent_risk_chan_lakonishok_institutional_trade_package_price_impact_kristensen_nonparametric_filtered_spot_volatility_cecchetti_lam_mark_markov_switching_dividend_sdf => "140_kuttner_monetary_policy_surprises_bill_bond_yield_bliss_ronn_callable_treasury_implied_volatility_spread_nashikkar_subrahmanyam_mahanti_latent_liquidity_cds_basis_swishchuk_markov_modulated_stochastic_vol_variance_swap_biffis_blake_pitotti_sun_collateralized_longevity_swap_cva_alexander_cointegration_tracking_commodity_spread_mark_exchange_rate_fundamentals_long_horizon_predictability_pelsser_analytical_contour_double_barrier_option_kalkbrener_axiomatic_capital_allocation_coherent_risk_chan_lakonishok_institutional_trade_package_price_impact_kristensen_nonparametric_filtered_spot_volatility_cecchetti_lam_mark_markov_switching_dividend_sdf", "Kuttner-FOMC-Surprise-Yield / Bliss-Ronn-Callable-Treasury / NSM-Latent-Liquidity-CDS-Basis / Swishchuk-Markov-Modulated-Varswap / BBPS-Collateralized-Longevity-CVA / Alexander-Cointegration-Spread / Mark-Monetary-FX-Predictability / Pelsser-Contour-Double-Barrier / Kalkbrener-Axiomatic-Allocation / Chan-Lakonishok-Trade-Package / Kristensen-Kernel-Spot-Vol / CLM-Markov-Switching-Dividend-SDF AD", 1e-5, kuttner_monetary_policy_surprises_bill_bond_yield_bliss_ronn_callable_treasury_implied_volatility_spread_nashikkar_subrahmanyam_mahanti_latent_liquidity_cds_basis_swishchuk_markov_modulated_stochastic_vol_variance_swap_biffis_blake_pitotti_sun_collateralized_longevity_swap_cva_alexander_cointegration_tracking_commodity_spread_mark_exchange_rate_fundamentals_long_horizon_predictability_pelsser_analytical_contour_double_barrier_option_kalkbrener_axiomatic_capital_allocation_coherent_risk_chan_lakonishok_institutional_trade_package_price_impact_kristensen_nonparametric_filtered_spot_volatility_cecchetti_lam_mark_markov_switching_dividend_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn bartolini_bertola_prati_day_to_day_monetary_policy_fed_funds_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing_mortensen_intensity_gamma_structural_cdo_tranche_castagna_mercurio_consistent_vanna_volga_fx_smile_picoult_calibrated_loan_equivalent_exposure_cva_wright_williams_welfare_effects_commodity_storage_taylor_peel_sarno_nonlinear_mean_reversion_real_exchange_rate_bacinello_millossovich_olivieri_pitacco_surrender_ratchet_cliquet_benzoni_collin_dufresne_goldstein_cointegrated_labor_income_portfolio_chordia_subrahmanyam_order_imbalance_autocorrelation_return_veraart_realized_multipower_variation_stochastic_volatility_backus_routledge_zin_exotic_preferences_ambiguity_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let bbp = ql_curves::evaluate_bartolini_bertola_prati_day_to_day_monetary_policy_fed_funds(
        &ql_curves::BartoliniBertolaPratiFedFundsSpec {
            target_fed_funds_rate_bps: x0 * 10.0 + 450.0,
            daily_liquidity_shock_vol_bps: x1 * 1.0 + 18.0,
            central_bank_intervention_weight: x2 * 0.02 + 0.72,
            days_to_settlement: x3 * 0.1 + 2.0,
            interbank_transaction_cost_bps: T::from_f64(3.5),
        },
    );

    let cft =
        ql_fixed_income::evaluate_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing(
            &ql_fixed_income::CaplinFreemanTracyCollateralMbsSpec {
                unconstrained_refinancing_cpr: x0 * 0.01 + 0.28,
                regional_house_price_change: x1 * 0.01 - 0.08,
                initial_pool_ltv: x2 * 0.01 + 0.84,
                regional_equity_dispersion: x3 * 0.01 + 0.14,
                underwriting_ltv_cap: T::from_f64(0.90),
            },
        );

    let mort = ql_credit::evaluate_mortensen_intensity_gamma_structural_cdo_tranche(
        &ql_credit::MortensenIntensityGammaCdoSpec {
            obligor_mean_hazard_rate: x0 * 0.001 + 0.019,
            systemic_intensity_loading: x1 * 0.02 + 0.42,
            gamma_process_shape_nu: x2 * 0.08 + 1.85,
            tranche_attachment_point: x3 * 0.002 + 0.06,
            tranche_detachment_point: T::from_f64(0.12),
        },
    );

    let cm = ql_vol::evaluate_castagna_mercurio_consistent_vanna_volga_fx_smile(
        &ql_vol::CastagnaMercurioVannaVolgaSpec {
            log_moneyness: x0 * 0.003 + 0.065,
            atm_implied_volatility: x1 * 0.005 + 0.115,
            risk_reversal_25d: x2 * -0.001 - 0.018,
            butterfly_25d: x3 * 0.0005 + 0.0085,
            pillar_log_moneyness_width: T::from_f64(0.082),
        },
    );

    let pic = ql_xva::evaluate_picoult_calibrated_loan_equivalent_exposure_cva(
        &ql_xva::PicoultLoanEquivalentCvaSpec {
            expected_positive_exposure: x0 * 0.8 + 16.5,
            peak_potential_future_exposure: x1 * 1.5 + 42.0,
            loan_equivalent_alpha_multiplier: x2 * 0.04 + 1.40,
            counterparty_cds_spread_bps: x3 * 5.0 + 145.0,
            effective_risky_duration: T::from_f64(4.2),
        },
    );

    let ww = ql_commodities::evaluate_wright_williams_welfare_effects_commodity_storage(
        &ql_commodities::WrightWilliamsStorageEquilibriumSpec {
            available_commodity_supply: x0 * 2.0 + 108.0,
            normal_consumption_benchmark: x1 * 1.0 + 100.0,
            inverse_demand_elasticity: x2 * 0.02 + 0.45,
            harvest_supply_volatility: x3 * 0.01 + 0.16,
            storage_carry_cost_rate: T::from_f64(0.08),
        },
    );

    let tps = ql_fx::evaluate_taylor_peel_sarno_nonlinear_mean_reversion_real_exchange_rate(
        &ql_fx::TaylorPeelSarnoEstarFxSpec {
            real_exchange_rate_misalignment: x0 * 0.01 + 0.16,
            estar_transition_gamma: x1 * 0.5 + 14.5,
            arbitrage_band_width: x2 * 0.002 + 0.04,
            outer_regime_reversion_speed: x3 * 0.02 + 0.45,
            real_exchange_rate_volatility: T::from_f64(0.085),
        },
    );

    let bmop =
        ql_exotics::evaluate_bacinello_millossovich_olivieri_pitacco_surrender_ratchet_cliquet(
            &ql_exotics::BacinelloMillossovichVariableAnnuitySpec {
                guaranteed_ratchet_rollup_rate: x0 * 0.001 + 0.025,
                reference_fund_volatility: x1 * 0.01 + 0.19,
                contractual_management_fee_rate: x2 * 0.001 + 0.014,
                early_surrender_penalty: x3 * 0.002 + 0.035,
                mortality_hazard_intensity: T::from_f64(0.012),
            },
        );

    let bcdg = ql_portfolio::evaluate_benzoni_collin_dufresne_goldstein_cointegrated_labor_income_portfolio(
        &ql_portfolio::BenzoniCollinDufresneGoldsteinLaborConfig {
            remaining_career_horizon_years: x0 * 1.0 + 28.0,
            labor_dividend_cointegration_kappa: x1 * 0.01 + 0.16,
            equity_risk_premium: x2 * 0.002 + 0.060,
            equity_volatility: x3 * 0.008 + 0.17,
            relative_risk_aversion_gamma: T::from_f64(5.0),
        },
    );

    let cs = ql_portfolio::evaluate_chordia_subrahmanyam_order_imbalance_autocorrelation_return(
        &ql_portfolio::ChordiaSubrahmanyamOrderImbalanceConfig {
            current_order_imbalance: x0 * 0.08 + 1.40,
            lagged_order_imbalance: x1 * 0.06 + 1.15,
            order_imbalance_autocorrelation: x2 * 0.02 + 0.36,
            market_maker_inventory_cost_bps: x3 * 1.0 + 28.0,
        },
    );

    let ver = ql_dml::evaluate_veraart_realized_multipower_variation_stochastic_volatility(
        &ql_dml::VeraartJumpPartInferenceConfig {
            total_realized_variance: x0 * 0.002 + 0.046,
            multipower_continuous_variation: x1 * 0.001 + 0.032,
            diffusive_integrated_quarticity: x2 * 0.0001 + 0.0014,
            jump_modulated_quarticity: x3 * 0.0001 + 0.0019,
            intraday_observation_count: T::from_f64(78.0),
        },
    );

    let brz = ql_models::evaluate_backus_routledge_zin_exotic_preferences_ambiguity_sdf(
        &ql_models::BackusRoutledgeZinExoticPreferencesConfig {
            risk_aversion_alpha: x0 * 0.2 + 4.0,
            ambiguity_aversion_theta: x1 * 0.6 + 16.0,
            known_consumption_shock_vol: x2 * 0.001 + 0.020,
            ambiguous_state_volatility: x3 * 0.001 + 0.015,
            inverse_eis_rho: T::from_f64(0.75),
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

def_dual4_benchmark! { benchmark_bartolini_bertola_prati_day_to_day_monetary_policy_fed_funds_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing_mortensen_intensity_gamma_structural_cdo_tranche_castagna_mercurio_consistent_vanna_volga_fx_smile_picoult_calibrated_loan_equivalent_exposure_cva_wright_williams_welfare_effects_commodity_storage_taylor_peel_sarno_nonlinear_mean_reversion_real_exchange_rate_bacinello_millossovich_olivieri_pitacco_surrender_ratchet_cliquet_benzoni_collin_dufresne_goldstein_cointegrated_labor_income_portfolio_chordia_subrahmanyam_order_imbalance_autocorrelation_return_veraart_realized_multipower_variation_stochastic_volatility_backus_routledge_zin_exotic_preferences_ambiguity_sdf => "141_bartolini_bertola_prati_day_to_day_monetary_policy_fed_funds_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing_mortensen_intensity_gamma_structural_cdo_tranche_castagna_mercurio_consistent_vanna_volga_fx_smile_picoult_calibrated_loan_equivalent_exposure_cva_wright_williams_welfare_effects_commodity_storage_taylor_peel_sarno_nonlinear_mean_reversion_real_exchange_rate_bacinello_millossovich_olivieri_pitacco_surrender_ratchet_cliquet_benzoni_collin_dufresne_goldstein_cointegrated_labor_income_portfolio_chordia_subrahmanyam_order_imbalance_autocorrelation_return_veraart_realized_multipower_variation_stochastic_volatility_backus_routledge_zin_exotic_preferences_ambiguity_sdf", "BBP-FedFunds-Settlement-Vol / CFT-Collateral-Damage-MBS / Mortensen-Intensity-Gamma-CDO / Castagna-Mercurio-Vanna-Volga / Picoult-Loan-Equivalent-CVA / Wright-Williams-Storage-Welfare / TPS-ESTAR-Nonlinear-FX / BMOP-Variable-Annuity-Surrender / BCDG-Cointegrated-Labor-Portfolio / CS-Order-Imbalance-Autocorr / Veraart-Jump-Part-Inference / BRZ-Exotic-Ambiguity-SDF AD", 1e-5, bartolini_bertola_prati_day_to_day_monetary_policy_fed_funds_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing_mortensen_intensity_gamma_structural_cdo_tranche_castagna_mercurio_consistent_vanna_volga_fx_smile_picoult_calibrated_loan_equivalent_exposure_cva_wright_williams_welfare_effects_commodity_storage_taylor_peel_sarno_nonlinear_mean_reversion_real_exchange_rate_bacinello_millossovich_olivieri_pitacco_surrender_ratchet_cliquet_benzoni_collin_dufresne_goldstein_cointegrated_labor_income_portfolio_chordia_subrahmanyam_order_imbalance_autocorrelation_return_veraart_realized_multipower_variation_stochastic_volatility_backus_routledge_zin_exotic_preferences_ambiguity_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn fleming_remolona_macro_announcement_yield_curve_response_green_risk_shifting_convertible_warrant_debt_bai_wu_firm_fundamentals_anchored_cds_spread_elliott_siu_chan_regime_switching_heston_volatility_swap_cooper_mello_risky_swap_wealth_transfer_default_spread_routledge_seppi_spatt_equilibrium_spark_spread_storage_bekaert_hodrick_predictable_fx_forward_excess_return_figlewski_gao_adaptive_mesh_barrier_option_lehmann_modest_apt_factor_mimicking_portfolio_dufour_engle_waiting_time_duration_price_impact_lee_hannig_infinite_activity_levy_small_jump_test_weil_kreps_porteus_nonexpected_utility_risk_free_puzzle_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let fr = ql_curves::evaluate_fleming_remolona_macro_announcement_yield_curve_response(
        &ql_curves::FlemingRemolonaMacroAnnouncementSpec {
            macro_surprise_z: x0 * 0.10 + 1.45,
            stage1_public_info_sensitivity_bps: x1 * 0.20 + 6.80,
            stage2_order_flow_learning_bps: x2 * 0.15 + 3.20,
            maturity_years: x3 * 0.15 + 3.0,
            dealer_liquidity_withdrawal_intensity: T::from_f64(0.55),
        },
    );

    let grn = ql_fixed_income::evaluate_green_risk_shifting_convertible_warrant_debt(
        &ql_fixed_income::GreenRiskShiftingConvertibleSpec {
            safe_project_present_value: x0 * 4.0 + 120.0,
            debt_face_value: x1 * 2.5 + 78.0,
            speculative_project_variance: x2 * 0.02 + 0.28,
            conversion_participation_ratio: x3 * 0.02 + 0.36,
            deadweight_loss_intensity: T::from_f64(0.42),
        },
    );

    let bw = ql_credit::evaluate_bai_wu_firm_fundamentals_anchored_cds_spread(
        &ql_credit::BaiWuFundamentalsAnchoredCdsSpec {
            merton_distance_to_default: x0 * 0.08 + 2.35,
            operating_profitability_roa: x1 * 0.005 + 0.065,
            asset_tangibility_ratio: x2 * 0.02 + 0.48,
            option_implied_downside_skew: x3 * 0.02 + 0.42,
            observed_market_cds_bps: T::from_f64(145.0),
        },
    );

    let esc = ql_vol::evaluate_elliott_siu_chan_regime_switching_heston_volatility_swap(
        &ql_vol::ElliottSiuChanRegimeHestonVolSwapSpec {
            initial_variance: x0 * 0.002 + 0.038,
            calm_regime_theta: x1 * 0.001 + 0.032,
            stressed_regime_theta: x2 * 0.004 + 0.095,
            transition_rate_calm_to_stressed: x3 * 0.04 + 0.65,
            transition_rate_stressed_to_calm: T::from_f64(1.85),
            mean_reversion_vol_of_vol_scale: T::from_f64(2.20),
        },
    );

    let cm = ql_xva::evaluate_cooper_mello_risky_swap_wealth_transfer_default_spread(
        &ql_xva::CooperMelloRiskySwapWealthTransferSpec {
            risk_free_swap_rate: x0 * 0.002 + 0.042,
            risky_bond_credit_spread_bps: x1 * 6.0 + 165.0,
            swap_rate_volatility: x2 * 0.01 + 0.22,
            firm_rate_correlation: x3 * 0.02 - 0.25,
            bondholder_pari_passu_dilution_share: T::from_f64(0.45),
        },
    );

    let rss = ql_commodities::evaluate_routledge_seppi_spatt_equilibrium_spark_spread_storage(
        &ql_commodities::RoutledgeSeppiSpattSparkStorageSpec {
            spot_natural_gas_price: x0 * 0.15 + 3.85,
            normalized_gas_inventory: x1 * 0.02 + 0.42,
            thermal_conversion_heat_rate: x2 * 0.10 + 7.60,
            electricity_peak_load_shock: x3 * 0.06 + 1.35,
            generation_capacity_tightness: T::from_f64(0.58),
        },
    );

    let bh = ql_fx::evaluate_bekaert_hodrick_predictable_fx_forward_excess_return(
        &ql_fx::BekaertHodrickPredictableFxSpec {
            forward_interest_differential: x0 * 0.002 + 0.024,
            dividend_yield_differential: x1 * 0.001 + 0.015,
            lagged_fx_excess_return: x2 * 0.001 + 0.008,
            cross_market_covariance_beta: x3 * 0.03 + 0.65,
            var_forecast_horizon_months: T::from_f64(6.0),
        },
    );

    let fg = ql_exotics::evaluate_figlewski_gao_adaptive_mesh_barrier_option(
        &ql_exotics::FiglewskiGaoAdaptiveMeshBarrierSpec {
            spot_price: x0 * 2.0 + 100.0,
            down_and_out_barrier: x1 * 1.0 + 88.0,
            strike_price: x2 * 1.5 + 102.0,
            volatility: x3 * 0.01 + 0.24,
            coarse_lattice_steps: T::from_f64(32.0),
            adaptive_mesh_refinement_level: T::from_f64(2.0),
        },
    );

    let lm = ql_portfolio::evaluate_lehmann_modest_apt_factor_mimicking_portfolio(
        &ql_portfolio::LehmannModestAptMimickingSpec {
            cross_sectional_beta_dispersion: x0 * 0.01 + 0.22,
            average_idiosyncratic_variance: x1 * 0.002 + 0.045,
            residual_heteroskedasticity_dispersion: x2 * 0.03 + 0.65,
            cross_section_asset_count: x3 * 10.0 + 250.0,
            true_factor_risk_premium: T::from_f64(0.058),
        },
    );

    let de = ql_portfolio::evaluate_dufour_engle_waiting_time_duration_price_impact(
        &ql_portfolio::DufourEngleDurationPriceImpactSpec {
            inter_trade_waiting_duration_sec: x0 * 0.2 + 4.5,
            baseline_volume_impact_bps: x1 * 0.15 + 3.80,
            duration_information_sensitivity: x2 * 0.06 + 1.25,
            signed_trade_volume: x3 * 0.10 + 2.40,
            quote_revision_var_persistence: T::from_f64(0.36),
        },
    );

    let lh = ql_dml::evaluate_lee_hannig_infinite_activity_levy_small_jump_test(
        &ql_dml::LeeHannigSmallJumpTestSpec {
            standardized_intraday_return: x0 * 0.15 + 4.35,
            local_bipower_volatility: x1 * 0.01 + 0.19,
            levy_activity_index_beta: x2 * 0.04 + 1.25,
            intraday_observations_count: x3 * 15.0 + 390.0,
            gumbel_threshold_multiplier: T::from_f64(2.97),
        },
    );

    let weil = ql_models::evaluate_weil_kreps_porteus_nonexpected_utility_risk_free_puzzle_sdf(
        &ql_models::WeilKrepsPorteusPuzzleSdfSpec {
            relative_risk_aversion_gamma: x0 * 0.5 + 12.0,
            intertemporal_substitution_psi: x1 * 0.04 + 0.85,
            time_discount_rate_rho: x2 * 0.001 + 0.015,
            consumption_growth_mean: x3 * 0.001 + 0.020,
            consumption_growth_volatility: T::from_f64(0.018),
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

def_dual4_benchmark! { benchmark_fleming_remolona_macro_announcement_yield_curve_response_green_risk_shifting_convertible_warrant_debt_bai_wu_firm_fundamentals_anchored_cds_spread_elliott_siu_chan_regime_switching_heston_volatility_swap_cooper_mello_risky_swap_wealth_transfer_default_spread_routledge_seppi_spatt_equilibrium_spark_spread_storage_bekaert_hodrick_predictable_fx_forward_excess_return_figlewski_gao_adaptive_mesh_barrier_option_lehmann_modest_apt_factor_mimicking_portfolio_dufour_engle_waiting_time_duration_price_impact_lee_hannig_infinite_activity_levy_small_jump_test_weil_kreps_porteus_nonexpected_utility_risk_free_puzzle_sdf => "142_fleming_remolona_macro_announcement_yield_curve_response_green_risk_shifting_convertible_warrant_debt_bai_wu_firm_fundamentals_anchored_cds_spread_elliott_siu_chan_regime_switching_heston_volatility_swap_cooper_mello_risky_swap_wealth_transfer_default_spread_routledge_seppi_spatt_equilibrium_spark_spread_storage_bekaert_hodrick_predictable_fx_forward_excess_return_figlewski_gao_adaptive_mesh_barrier_option_lehmann_modest_apt_factor_mimicking_portfolio_dufour_engle_waiting_time_duration_price_impact_lee_hannig_infinite_activity_levy_small_jump_test_weil_kreps_porteus_nonexpected_utility_risk_free_puzzle_sdf", "Fleming-Remolona-Macro-Yield / Green-Convertible-Risk-Shifting / Bai-Wu-Fundamentals-CDS / Elliott-Siu-Chan-Regime-VolSwap / Cooper-Mello-Swap-Default / RSS-Equilibrium-Spark-Storage / Bekaert-Hodrick-FX-Predictability / Figlewski-Gao-AMM-Barrier / Lehmann-Modest-APT-Mimicking / Dufour-Engle-Duration-Impact / Lee-Hannig-Small-Jump-Test / Weil-NonExpected-Utility-SDF AD", 1e-5, fleming_remolona_macro_announcement_yield_curve_response_green_risk_shifting_convertible_warrant_debt_bai_wu_firm_fundamentals_anchored_cds_spread_elliott_siu_chan_regime_switching_heston_volatility_swap_cooper_mello_risky_swap_wealth_transfer_default_spread_routledge_seppi_spatt_equilibrium_spark_spread_storage_bekaert_hodrick_predictable_fx_forward_excess_return_figlewski_gao_adaptive_mesh_barrier_option_lehmann_modest_apt_factor_mimicking_portfolio_dufour_engle_waiting_time_duration_price_impact_lee_hannig_infinite_activity_levy_small_jump_test_weil_kreps_porteus_nonexpected_utility_risk_free_puzzle_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn ashcraft_mcandrews_skeie_precautionary_reserves_interbank_hendershott_van_order_contingent_claims_mortgage_refinancing_pykhtin_multi_factor_gaussian_copula_granularity_cdo_fouque_lorig_sircar_second_order_multiscale_vol_smile_lipton_sepp_structural_correlated_jump_cds_cva_working_supply_of_storage_negative_cost_carry_curve_dumas_spatially_separated_shipping_cost_real_fx_bauer_kling_russ_universal_variable_annuity_gmb_ratchet_wachter_exact_complete_market_mean_reverting_allocation_keim_madhavan_upstairs_block_information_leakage_impact_todorov_multipower_characteristic_jump_stochastic_vol_constantinides_internal_habit_persistence_equity_puzzle_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let ams = ql_curves::evaluate_ashcraft_mcandrews_skeie_precautionary_reserves_interbank(
        &ql_curves::AshcraftMcAndrewsSkeiePrecautionaryReservesSpec {
            payment_shock_volatility_bn: x0 * 0.4 + 8.5,
            interbank_credit_reluctance: x1 * 0.02 + 0.48,
            discount_window_stigma_bps: x2 * 3.0 + 85.0,
            aggregate_excess_reserves_bn: x3 * 1.0 + 24.0,
            morning_hoarding_weight: T::from_f64(0.62),
        },
    );

    let hvo =
        ql_fixed_income::evaluate_hendershott_van_order_contingent_claims_mortgage_refinancing(
            &ql_fixed_income::HendershottVanOrderMortgageSpec {
                contract_coupon_rate: x0 * 0.002 + 0.065,
                current_market_mortgage_rate: x1 * 0.002 + 0.052,
                interest_rate_volatility: x2 * 0.001 + 0.014,
                refinancing_transaction_cost_pct: x3 * 0.001 + 0.022,
                exogenous_turnover_hazard: T::from_f64(0.06),
            },
        );

    let pyk = ql_credit::evaluate_pykhtin_multi_factor_gaussian_copula_granularity_cdo(
        &ql_credit::PykhtinMultiFactorCdoSpec {
            portfolio_default_probability: x0 * 0.002 + 0.025,
            intra_sector_correlation: x1 * 0.01 + 0.24,
            inter_sector_correlation: x2 * 0.02 + 0.55,
            effective_sector_count: x3 * 0.3 + 6.0,
            effective_obligor_count: T::from_f64(160.0),
        },
    );

    let fls = ql_vol::evaluate_fouque_lorig_sircar_second_order_multiscale_vol_smile(
        &ql_vol::FouqueLorigSircarMultiscaleSmileSpec {
            effective_homogenized_vol: x0 * 0.01 + 0.21,
            log_moneyness: x1 * 0.01 - 0.12,
            time_to_maturity: x2 * 0.04 + 0.75,
            fast_factor_skew_v3: x3 * -0.002 - 0.028,
            slow_factor_skew_v1: T::from_f64(-0.018),
            second_order_curvature_c2: T::from_f64(0.016),
        },
    );

    let ls = ql_xva::evaluate_lipton_sepp_structural_correlated_jump_cds_cva(
        &ql_xva::LiptonSeppStructuralJumpCdsCvaSpec {
            reference_distance_to_default: x0 * 0.08 + 2.10,
            counterparty_distance_to_default: x1 * 0.08 + 2.35,
            diffusive_asset_correlation: x2 * 0.02 + 0.42,
            simultaneous_downward_jump_intensity: x3 * 0.003 + 0.045,
            reference_cds_lgd_notional: T::from_f64(25.0),
        },
    );

    let wrk = ql_commodities::evaluate_working_supply_of_storage_negative_cost_carry_curve(
        &ql_commodities::WorkingSupplyOfStorageSpec {
            spot_commodity_price: x0 * 2.0 + 76.0,
            commercial_inventory_ratio: x1 * 0.01 + 0.14,
            full_physical_carry_rate: x2 * 0.003 + 0.085,
            working_scarcity_curvature: x3 * 0.02 + 0.28,
            calendar_spread_horizon_years: T::from_f64(0.50),
        },
    );

    let dum = ql_fx::evaluate_dumas_spatially_separated_shipping_cost_real_fx(
        &ql_fx::DumasSpatiallySeparatedRealFxSpec {
            log_capital_stock_imbalance: x0 * 0.004 + 0.065,
            iceberg_shipping_cost_rate: x1 * 0.005 + 0.12,
            relative_risk_aversion: x2 * 0.10 + 2.20,
            productivity_shock_volatility: x3 * 0.004 + 0.085,
            capital_productivity_drift: T::from_f64(0.075),
        },
    );

    let bkr = ql_exotics::evaluate_bauer_kling_russ_universal_variable_annuity_gmb_ratchet(
        &ql_exotics::BauerKlingRussUniversalGmbSpec {
            subaccount_fund_volatility: x0 * 0.01 + 0.20,
            guaranteed_minimum_rollup_rate: x1 * 0.002 + 0.030,
            annual_ratchet_step_up_weight: x2 * 0.03 + 0.65,
            rider_fee_rate: x3 * 0.001 + 0.015,
            dynamic_surrender_rationality: T::from_f64(0.45),
        },
    );

    let wac = ql_portfolio::evaluate_wachter_exact_complete_market_mean_reverting_allocation(
        &ql_portfolio::WachterMeanRevertingAllocationSpec {
            current_sharpe_ratio_state: x0 * 0.02 + 0.36,
            long_run_sharpe_ratio: x1 * 0.01 + 0.34,
            sharpe_mean_reversion_speed: x2 * 0.01 + 0.25,
            return_volatility: x3 * 0.008 + 0.16,
            risk_aversion_gamma: T::from_f64(4.5),
            remaining_horizon_years: T::from_f64(10.0),
        },
    );

    let km = ql_portfolio::evaluate_keim_madhavan_upstairs_block_information_leakage_impact(
        &ql_portfolio::KeimMadhavanUpstairsBlockLeakageSpec {
            block_fraction_shares_outstanding: x0 * 0.002 + 0.035,
            upstairs_search_days: x1 * 0.15 + 2.5,
            information_leakage_intensity: x2 * 0.02 + 0.45,
            stock_return_volatility: x3 * 0.01 + 0.28,
            dealer_inventory_risk_aversion: T::from_f64(1.35),
        },
    );

    let tod = ql_dml::evaluate_todorov_multipower_characteristic_jump_stochastic_vol(
        &ql_dml::TodorovCharacteristicJumpStochVolSpec {
            realized_quadratic_variation: x0 * 0.002 + 0.048,
            realized_bipower_variation: x1 * 0.001 + 0.034,
            realized_tripower_quarticity: x2 * 0.0001 + 0.0018,
            characteristic_transform_frequency: x3 * 0.10 + 2.50,
            diffusive_variance_autocorrelation: T::from_f64(0.76),
        },
    );

    let con = ql_models::evaluate_constantinides_internal_habit_persistence_equity_puzzle_sdf(
        &ql_models::ConstantinidesInternalHabitSdfSpec {
            utility_curvature_gamma: x0 * 0.10 + 2.20,
            habit_to_consumption_ratio: x1 * 0.01 + 0.72,
            habit_decay_rate_a: x2 * 0.02 + 0.45,
            habit_formation_parameter_b: x3 * 0.01 + 0.32,
            consumption_growth_volatility: T::from_f64(0.018),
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

def_dual4_benchmark! { benchmark_ashcraft_mcandrews_skeie_precautionary_reserves_interbank_hendershott_van_order_contingent_claims_mortgage_refinancing_pykhtin_multi_factor_gaussian_copula_granularity_cdo_fouque_lorig_sircar_second_order_multiscale_vol_smile_lipton_sepp_structural_correlated_jump_cds_cva_working_supply_of_storage_negative_cost_carry_curve_dumas_spatially_separated_shipping_cost_real_fx_bauer_kling_russ_universal_variable_annuity_gmb_ratchet_wachter_exact_complete_market_mean_reverting_allocation_keim_madhavan_upstairs_block_information_leakage_impact_todorov_multipower_characteristic_jump_stochastic_vol_constantinides_internal_habit_persistence_equity_puzzle_sdf => "143_ashcraft_mcandrews_skeie_precautionary_reserves_interbank_hendershott_van_order_contingent_claims_mortgage_refinancing_pykhtin_multi_factor_gaussian_copula_granularity_cdo_fouque_lorig_sircar_second_order_multiscale_vol_smile_lipton_sepp_structural_correlated_jump_cds_cva_working_supply_of_storage_negative_cost_carry_curve_dumas_spatially_separated_shipping_cost_real_fx_bauer_kling_russ_universal_variable_annuity_gmb_ratchet_wachter_exact_complete_market_mean_reverting_allocation_keim_madhavan_upstairs_block_information_leakage_impact_todorov_multipower_characteristic_jump_stochastic_vol_constantinides_internal_habit_persistence_equity_puzzle_sdf", "AMS-Precautionary-Reserves / HVO-Contingent-Claims-Mortgage / Pykhtin-MultiFactor-CDO / FLS-SecondOrder-Multiscale-Smile / Lipton-Sepp-Structural-Jump-CVA / Working-Supply-Of-Storage / Dumas-Shipping-Cost-Real-FX / BKR-Universal-VA-GMB-Ratchet / Wachter-Mean-Reverting-Portfolio / Keim-Madhavan-Upstairs-Leakage / Todorov-Characteristic-Jump-SV / Constantinides-Internal-Habit-SDF AD", 1e-5, ashcraft_mcandrews_skeie_precautionary_reserves_interbank_hendershott_van_order_contingent_claims_mortgage_refinancing_pykhtin_multi_factor_gaussian_copula_granularity_cdo_fouque_lorig_sircar_second_order_multiscale_vol_smile_lipton_sepp_structural_correlated_jump_cds_cva_working_supply_of_storage_negative_cost_carry_curve_dumas_spatially_separated_shipping_cost_real_fx_bauer_kling_russ_universal_variable_annuity_gmb_ratchet_wachter_exact_complete_market_mean_reverting_allocation_keim_madhavan_upstairs_block_information_leakage_impact_todorov_multipower_characteristic_jump_stochastic_vol_constantinides_internal_habit_persistence_equity_puzzle_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn balduzzi_bertola_foresi_target_change_term_structure_vu_nonconvertible_bond_call_delay_wealth_transfer_qiu_yu_endogenous_dealer_depth_cds_liquidity_bernard_cui_discrete_sampling_variance_swap_asymptotics_hull_white_fva_dva_funding_spread_irrelevance_wedge_borovkova_geman_seasonal_forward_curve_commodity_spread_flood_rose_virtual_fundamentals_exchange_rate_regime_carr_protected_paris_corridor_barrier_extension_cherny_weighted_var_concave_distortion_capital_allocation_jones_kaul_lipson_trade_frequency_versus_size_volatility_zhang_multiscale_realized_volatility_efficient_estimator_labadie_stochastic_inflation_cash_in_advance_equity_premium_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let bbf = ql_curves::evaluate_balduzzi_bertola_foresi_target_change_term_structure(
        &ql_curves::BalduzziBertolaForesiTargetTermStructureSpec {
            current_target_rate_bps: x0 * 10.0 + 425.0,
            target_change_arrival_hazard: x1 * 0.10 + 2.40,
            expected_target_step_bps: x2 * 1.5 + 25.0,
            expectations_error_persistence: x3 * 0.03 + 0.58,
            maturity_years: T::from_f64(0.50),
        },
    );

    let vu = ql_fixed_income::evaluate_vu_nonconvertible_bond_call_delay_wealth_transfer(
        &ql_fixed_income::VuNonconvertibleBondCallDelaySpec {
            straight_bond_value_pct: x0 * 1.0 + 108.5,
            contractual_call_price_pct: x1 * 0.5 + 103.5,
            refunding_transaction_cost_pct: x2 * 0.10 + 1.85,
            covenant_relief_tax_gain_pct: x3 * 0.08 + 1.40,
            interest_rate_volatility: T::from_f64(0.015),
        },
    );

    let qy = ql_credit::evaluate_qiu_yu_endogenous_dealer_depth_cds_liquidity(
        &ql_credit::QiuYuEndogenousCdsLiquiditySpec {
            distinct_quoting_dealers: x0 * 0.4 + 6.5,
            informed_hedger_share: x1 * 0.02 + 0.28,
            fundamental_credit_spread_bps: x2 * 5.0 + 155.0,
            dealer_entry_cost_bps: x3 * 1.0 + 18.0,
            hedging_demand_volatility: T::from_f64(0.35),
        },
    );

    let bc = ql_vol::evaluate_bernard_cui_discrete_sampling_variance_swap_asymptotics(
        &ql_vol::BernardCuiDiscreteVarianceSwapSpec {
            continuous_variance_swap_strike: x0 * 0.002 + 0.045,
            initial_instantaneous_variance: x1 * 0.002 + 0.042,
            vol_of_variance_xi: x2 * 0.02 + 0.45,
            spot_vol_correlation_rho: x3 * 0.02 - 0.70,
            discrete_observation_count: T::from_f64(52.0),
            risk_free_rate: T::from_f64(0.035),
        },
    );

    let hw = ql_xva::evaluate_hull_white_fva_dva_funding_spread_irrelevance_wedge(
        &ql_xva::HullWhiteFvaDvaIrrelevanceWedgeSpec {
            expected_funding_exposure: x0 * 1.0 + 24.0,
            dealer_total_funding_spread_bps: x1 * 5.0 + 135.0,
            dealer_default_risk_spread_bps: x2 * 3.0 + 90.0,
            effective_funding_maturity: x3 * 0.2 + 4.5,
            dva2_accounting_offset_fraction: T::from_f64(0.35),
        },
    );

    let bg = ql_commodities::evaluate_borovkova_geman_seasonal_forward_curve_commodity_spread(
        &ql_commodities::BorovkovaGemanSeasonalForwardSpreadSpec {
            geometric_average_forward_price: x0 * 0.15 + 4.20,
            stochastic_convenience_spread: x1 * 0.01 + 0.08,
            seasonal_amplitude: x2 * 0.01 + 0.18,
            delivery_phase_radians: x3 * 0.05 + 0.35,
            spread_mean_reversion_rate: T::from_f64(1.45),
        },
    );

    let fr = ql_fx::evaluate_flood_rose_virtual_fundamentals_exchange_rate_regime(
        &ql_fx::FloodRoseVirtualFundamentalsFxSpec {
            traditional_fundamental_volatility: x0 * 0.002 + 0.032,
            money_demand_interest_elasticity: x1 * 0.03 + 0.50,
            floating_regime_portfolio_shift_vol: x2 * 0.005 + 0.115,
            peg_commitment_intensity: x3 * 0.02 + 0.20,
            interest_differential_volatility: T::from_f64(0.018),
        },
    );

    let carr = ql_exotics::evaluate_carr_protected_paris_corridor_barrier_extension(
        &ql_exotics::CarrProtectedBarrierExtensionSpec {
            spot_price: x0 * 2.0 + 100.0,
            knock_out_barrier: x1 * 1.0 + 86.0,
            strike_price: x2 * 1.5 + 100.0,
            volatility: x3 * 0.01 + 0.24,
            protection_window_fraction: T::from_f64(0.25),
        },
    );

    let ch = ql_portfolio::evaluate_cherny_weighted_var_concave_distortion_capital_allocation(
        &ql_portfolio::ChernyWeightedVarAllocationSpec {
            subportfolio_loss_volatility: x0 * 1.0 + 22.0,
            aggregate_portfolio_volatility: x1 * 4.0 + 110.0,
            tail_correlation_with_portfolio: x2 * 0.02 + 0.58,
            distortion_concavity_gamma: x3 * 0.04 + 0.75,
            base_tail_probability: T::from_f64(0.025),
        },
    );

    let jkl = ql_portfolio::evaluate_jones_kaul_lipson_trade_frequency_versus_size_volatility(
        &ql_portfolio::JonesKaulLipsonTradeFrequencyVolSpec {
            daily_transaction_count_k: x0 * 0.2 + 4.2,
            average_trade_size_hundreds: x1 * 0.3 + 5.5,
            baseline_return_volatility_bps: x2 * 2.0 + 45.0,
            transaction_frequency_sensitivity: x3 * 1.5 + 38.0,
            conditional_trade_size_sensitivity: T::from_f64(2.4),
        },
    );

    let zh = ql_dml::evaluate_zhang_multiscale_realized_volatility_efficient_estimator(
        &ql_dml::ZhangMultiscaleRealizedVolSpec {
            all_tick_realized_variance: x0 * 0.003 + 0.068,
            coarse_subsampled_realized_variance: x1 * 0.002 + 0.036,
            integrated_quarticity: x2 * 0.0001 + 0.0016,
            total_tick_count: x3 * 100.0 + 4800.0,
            multiscale_grid_count: T::from_f64(18.0),
        },
    );

    let lab = ql_models::evaluate_labadie_stochastic_inflation_cash_in_advance_equity_premium_sdf(
        &ql_models::LabadieStochasticInflationSdfSpec {
            relative_risk_aversion_gamma: x0 * 0.2 + 4.5,
            real_consumption_volatility: x1 * 0.001 + 0.020,
            inflation_volatility: x2 * 0.001 + 0.018,
            real_inflation_correlation: x3 * -0.02 - 0.45,
            expected_inflation_rate: T::from_f64(0.025),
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

def_dual4_benchmark! { benchmark_balduzzi_bertola_foresi_target_change_term_structure_vu_nonconvertible_bond_call_delay_wealth_transfer_qiu_yu_endogenous_dealer_depth_cds_liquidity_bernard_cui_discrete_sampling_variance_swap_asymptotics_hull_white_fva_dva_funding_spread_irrelevance_wedge_borovkova_geman_seasonal_forward_curve_commodity_spread_flood_rose_virtual_fundamentals_exchange_rate_regime_carr_protected_paris_corridor_barrier_extension_cherny_weighted_var_concave_distortion_capital_allocation_jones_kaul_lipson_trade_frequency_versus_size_volatility_zhang_multiscale_realized_volatility_efficient_estimator_labadie_stochastic_inflation_cash_in_advance_equity_premium_sdf => "144_balduzzi_bertola_foresi_target_change_term_structure_vu_nonconvertible_bond_call_delay_wealth_transfer_qiu_yu_endogenous_dealer_depth_cds_liquidity_bernard_cui_discrete_sampling_variance_swap_asymptotics_hull_white_fva_dva_funding_spread_irrelevance_wedge_borovkova_geman_seasonal_forward_curve_commodity_spread_flood_rose_virtual_fundamentals_exchange_rate_regime_carr_protected_paris_corridor_barrier_extension_cherny_weighted_var_concave_distortion_capital_allocation_jones_kaul_lipson_trade_frequency_versus_size_volatility_zhang_multiscale_realized_volatility_efficient_estimator_labadie_stochastic_inflation_cash_in_advance_equity_premium_sdf", "BBF-Target-Change-Yield / Vu-Bond-Call-Delay / Qiu-Yu-Endogenous-CDS-Depth / Bernard-Cui-Discrete-Varswap / Hull-White-FVA-DVA-Wedge / Borovkova-Geman-Seasonal-Spread / Flood-Rose-Virtual-FX / Carr-Protected-Barrier / Cherny-Weighted-VaR-Allocation / JKL-Trade-Frequency-Volatility / Zhang-Multiscale-RV / Labadie-Stochastic-Inflation-SDF AD", 1e-5, balduzzi_bertola_foresi_target_change_term_structure_vu_nonconvertible_bond_call_delay_wealth_transfer_qiu_yu_endogenous_dealer_depth_cds_liquidity_bernard_cui_discrete_sampling_variance_swap_asymptotics_hull_white_fva_dva_funding_spread_irrelevance_wedge_borovkova_geman_seasonal_forward_curve_commodity_spread_flood_rose_virtual_fundamentals_exchange_rate_regime_carr_protected_paris_corridor_barrier_extension_cherny_weighted_var_concave_distortion_capital_allocation_jones_kaul_lipson_trade_frequency_versus_size_volatility_zhang_multiscale_realized_volatility_efficient_estimator_labadie_stochastic_inflation_cash_in_advance_equity_premium_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn demiralp_preslopsky_whitesell_fed_funds_intraday_regime_constantinides_competitive_block_warrant_conversion_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo_derman_kani_stochastic_implied_tree_surface_drift_huge_lando_rating_based_two_sided_swap_credit_hirshleifer_producer_quantity_risk_futures_premium_obstfeld_rogoff_redux_net_foreign_asset_exchange_rate_tanskanen_lukkarinen_participating_bonus_ratchet_cliquet_barberis_parameter_uncertainty_predictable_long_run_allocation_holthausen_leftwich_mayers_block_speed_permanent_temporary_curci_corsi_discrete_sine_transform_realized_volatility_jermann_production_capital_adjustment_habit_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let dpw = ql_curves::evaluate_demiralp_preslopsky_whitesell_fed_funds_intraday_regime(
        &ql_curves::DemiralpPreslopskyWhitesellIntradayFedFundsSpec {
            late_afternoon_flow_volatility_bps: x0 * 1.0 + 16.5,
            daylight_overdraft_fee_bps: x1 * 2.0 + 36.0,
            settlement_day_urgency_weight: x2 * 0.03 + 0.55,
            morning_omo_injection_bn: x3 * 0.4 + 6.5,
            brokered_market_share: T::from_f64(0.60),
        },
    );

    let cw = ql_fixed_income::evaluate_constantinides_competitive_block_warrant_conversion(
        &ql_fixed_income::ConstantinidesCompetitiveBlockWarrantSpec {
            firm_equity_value_per_share: x0 * 2.0 + 52.0,
            conversion_strike_price: x1 * 1.5 + 48.0,
            warrant_dilution_fraction: x2 * 0.015 + 0.25,
            dividend_payout_rate: x3 * 0.002 + 0.035,
            firm_asset_volatility: T::from_f64(0.28),
        },
    );

    let grd = ql_credit::evaluate_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo(
        &ql_credit::GordyAsrfPortfolioInvariantCdoSpec {
            unconditional_default_probability: x0 * 0.001 + 0.020,
            loss_given_default: x1 * 0.02 + 0.45,
            systemic_asset_correlation: x2 * 0.01 + 0.18,
            herfindahl_exposure_index: x3 * 0.001 + 0.012,
            systematic_lgd_sensitivity: T::from_f64(0.25),
        },
    );

    let dk = ql_vol::evaluate_derman_kani_stochastic_implied_tree_surface_drift(
        &ql_vol::DermanKaniStochasticImpliedTreeSpec {
            base_local_volatility: x0 * 0.01 + 0.20,
            local_variance_factor_volatility: x1 * 0.02 + 0.32,
            spot_surface_correlation: x2 * 0.02 - 0.65,
            log_moneyness: x3 * 0.01 - 0.15,
            time_to_maturity: T::from_f64(1.0),
        },
    );

    let hl = ql_xva::evaluate_huge_lando_rating_based_two_sided_swap_credit(
        &ql_xva::HugeLandoRatingBasedSwapSpec {
            payer_default_intensity_bps: x0 * 8.0 + 180.0,
            receiver_default_intensity_bps: x1 * 3.0 + 45.0,
            rating_downgrade_trigger_intensity: x2 * 0.02 + 0.40,
            swap_rate_volatility_bps: x3 * 4.0 + 85.0,
            swap_maturity_years: T::from_f64(5.0),
        },
    );

    let hir = ql_commodities::evaluate_hirshleifer_producer_quantity_risk_futures_premium(
        &ql_commodities::HirshleiferProducerQuantityFuturesSpec {
            spot_price_volatility: x0 * 0.01 + 0.28,
            output_quantity_volatility: x1 * 0.01 + 0.16,
            price_quantity_correlation: x2 * 0.02 - 0.35,
            speculator_entry_cost: x3 * 0.001 + 0.012,
            producer_risk_aversion: T::from_f64(2.40),
        },
    );

    let or_fx = ql_fx::evaluate_obstfeld_rogoff_redux_net_foreign_asset_exchange_rate(
        &ql_fx::ObstfeldRogoffReduxFxSpec {
            relative_money_supply_shock: x0 * 0.003 + 0.050,
            variety_substitution_elasticity_theta: x1 * 0.2 + 6.0,
            intertemporal_wealth_multiplier: x2 * 0.8 + 20.0,
            initial_net_foreign_asset_ratio: x3 * 0.005 + 0.08,
            short_run_price_rigidity: T::from_f64(0.75),
        },
    );

    let tl = ql_exotics::evaluate_tanskanen_lukkarinen_participating_bonus_ratchet_cliquet(
        &ql_exotics::TanskanenLukkarinenParticipatingBonusSpec {
            guaranteed_technical_rate: x0 * 0.001 + 0.025,
            reference_portfolio_volatility: x1 * 0.01 + 0.16,
            surplus_bonus_participation: x2 * 0.02 + 0.75,
            reserve_smoothing_speed: x3 * 0.02 + 0.55,
            market_risk_free_rate: T::from_f64(0.038),
        },
    );

    let brb = ql_portfolio::evaluate_barberis_parameter_uncertainty_predictable_long_run_allocation(
        &ql_portfolio::BarberisParameterUncertaintyAllocationSpec {
            point_estimate_excess_return: x0 * 0.003 + 0.062,
            point_estimate_return_variance: x1 * 0.001 + 0.025,
            predictability_mean_reversion_strength: x2 * 0.01 + 0.24,
            posterior_parameter_uncertainty_variance: x3 * 0.00005 + 0.0008,
            relative_risk_aversion: T::from_f64(5.0),
            investment_horizon_years: T::from_f64(10.0),
        },
    );

    let hlm = ql_portfolio::evaluate_holthausen_leftwich_mayers_block_speed_permanent_temporary(
        &ql_portfolio::HolthausenLeftwichMayersBlockSpeedSpec {
            block_to_adv_ratio: x0 * 0.02 + 0.25,
            post_block_elapsed_trades: x1 * 0.2 + 3.0,
            specialist_recovery_speed: x2 * 0.03 + 0.85,
            seller_initiated_asymmetry_weight: x3 * 0.02 + 0.60,
            information_signal_ratio: T::from_f64(0.70),
        },
    );

    let cc = ql_dml::evaluate_curci_corsi_discrete_sine_transform_realized_volatility(
        &ql_dml::CurciCorsiDiscreteSineRealizedVolSpec {
            low_frequency_sine_energy: x0 * 0.002 + 0.038,
            high_frequency_sine_energy: x1 * 0.001 + 0.024,
            retained_sine_mode_count: x2 * 2.0 + 45.0,
            total_observation_count: x3 * 50.0 + 1800.0,
            spectral_shrinkage_weight: T::from_f64(0.68),
        },
    );

    let jrm = ql_models::evaluate_jermann_production_capital_adjustment_habit_sdf(
        &ql_models::JermannProductionCapitalAdjustmentSdfSpec {
            capital_adjustment_curvature: x0 * 0.20 + 4.30,
            habit_persistence_parameter: x1 * 0.01 + 0.82,
            utility_curvature_tau: x2 * 0.20 + 5.0,
            tfp_shock_volatility: x3 * 0.001 + 0.015,
            equity_leverage_multiplier: T::from_f64(1.65),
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

def_dual4_benchmark! { benchmark_demiralp_preslopsky_whitesell_fed_funds_intraday_regime_constantinides_competitive_block_warrant_conversion_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo_derman_kani_stochastic_implied_tree_surface_drift_huge_lando_rating_based_two_sided_swap_credit_hirshleifer_producer_quantity_risk_futures_premium_obstfeld_rogoff_redux_net_foreign_asset_exchange_rate_tanskanen_lukkarinen_participating_bonus_ratchet_cliquet_barberis_parameter_uncertainty_predictable_long_run_allocation_holthausen_leftwich_mayers_block_speed_permanent_temporary_curci_corsi_discrete_sine_transform_realized_volatility_jermann_production_capital_adjustment_habit_sdf => "145_demiralp_preslopsky_whitesell_fed_funds_intraday_regime_constantinides_competitive_block_warrant_conversion_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo_derman_kani_stochastic_implied_tree_surface_drift_huge_lando_rating_based_two_sided_swap_credit_hirshleifer_producer_quantity_risk_futures_premium_obstfeld_rogoff_redux_net_foreign_asset_exchange_rate_tanskanen_lukkarinen_participating_bonus_ratchet_cliquet_barberis_parameter_uncertainty_predictable_long_run_allocation_holthausen_leftwich_mayers_block_speed_permanent_temporary_curci_corsi_discrete_sine_transform_realized_volatility_jermann_production_capital_adjustment_habit_sdf", "DPW-Intraday-FedFunds / Constantinides-Competitive-Warrant / Gordy-ASRF-Granularity-CDO / Derman-Kani-Stochastic-Tree / Huge-Lando-Rating-Swap / Hirshleifer-Producer-Futures / Obstfeld-Rogoff-Redux-FX / TL-Participating-Bonus-Cliquet / Barberis-Parameter-Uncertainty / HLM-Block-Speed-Impact / Curci-Corsi-DST-RV / Jermann-Production-Habit-SDF AD", 1e-5, demiralp_preslopsky_whitesell_fed_funds_intraday_regime_constantinides_competitive_block_warrant_conversion_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo_derman_kani_stochastic_implied_tree_surface_drift_huge_lando_rating_based_two_sided_swap_credit_hirshleifer_producer_quantity_risk_futures_premium_obstfeld_rogoff_redux_net_foreign_asset_exchange_rate_tanskanen_lukkarinen_participating_bonus_ratchet_cliquet_barberis_parameter_uncertainty_predictable_long_run_allocation_holthausen_leftwich_mayers_block_speed_permanent_temporary_curci_corsi_discrete_sine_transform_realized_volatility_jermann_production_capital_adjustment_habit_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn poole_rasche_thornton_market_anticipation_monetary_policy_ederington_stock_refunding_call_optimal_delay_yield_campbell_taksler_idiosyncratic_equity_volatility_credit_spread_itkin_carr_generalized_power_levy_variance_swap_litzenberger_swap_default_insensitivity_asymmetric_reset_cva_fama_french_business_cycle_metals_inventory_spread_krugman_target_zone_honeymoon_smooth_pasting_fx_band_lo_lee_hui_time_dependent_moving_barrier_mirror_bound_jouini_schachermayer_touzi_law_invariant_inf_convolution_risk_subramanian_jarrow_liquidity_discount_block_execution_horizon_mykland_zhang_anova_diffusion_discretization_volatility_hansen_sargent_tallarini_robust_permanent_income_pricing_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let prt = ql_curves::evaluate_poole_rasche_thornton_market_anticipation_monetary_policy(
        &ql_curves::PooleRascheThorntonPolicyAnticipationSpec {
            unanticipated_target_shock_bps: x0 * 2.0 + 25.0,
            anticipated_target_change_bps: x1 * 3.0 + 50.0,
            policy_shock_variance_bps2: x2 * 5.0 + 144.0,
            futures_noise_variance_bps2: x3 * 2.0 + 36.0,
            maturity_years: T::from_f64(2.0),
        },
    );

    let es = ql_fixed_income::evaluate_ederington_stock_refunding_call_optimal_delay_yield(
        &ql_fixed_income::EderingtonStockRefundingCallDelaySpec {
            bond_coupon_rate: x0 * 0.002 + 0.072,
            prevailing_refunding_yield: x1 * 0.001 + 0.052,
            interest_rate_volatility: x2 * 0.001 + 0.014,
            notice_and_refunding_friction: x3 * 0.001 + 0.022,
            remaining_maturity_years: T::from_f64(8.0),
        },
    );

    let ct = ql_credit::evaluate_campbell_taksler_idiosyncratic_equity_volatility_credit_spread(
        &ql_credit::CampbellTakslerIdiosyncraticVolCreditSpec {
            idiosyncratic_equity_volatility: x0 * 0.02 + 0.34,
            market_equity_volatility: x1 * 0.01 + 0.18,
            financial_leverage_ratio: x2 * 0.02 + 0.42,
            interest_coverage_ratio: x3 * 0.2 + 4.5,
            operating_return_on_assets: T::from_f64(0.085),
        },
    );

    let ic = ql_vol::evaluate_itkin_carr_generalized_power_levy_variance_swap(
        &ql_vol::ItkinCarrGeneralizedPowerVarswapSpec {
            diffusive_variance_rate: x0 * 0.002 + 0.032,
            jump_arrival_intensity: x1 * 0.1 + 1.8,
            mean_squared_jump_size: x2 * 0.0005 + 0.008,
            fourth_jump_moment: x3 * 0.00002 + 0.00025,
            variation_power_exponent: T::from_f64(0.5),
            maturity_years: T::from_f64(1.0),
        },
    );

    let litz = ql_xva::evaluate_litzenberger_swap_default_insensitivity_asymmetric_reset_cva(
        &ql_xva::LitzenbergerSwapDefaultInsensitivitySpec {
            corporate_bond_credit_spread_bps: x0 * 10.0 + 160.0,
            swap_rate_volatility: x1 * 0.01 + 0.22,
            initial_swap_rate: x2 * 0.002 + 0.045,
            reset_frequency_per_year: x3 * 0.2 + 4.0,
            swap_maturity_years: T::from_f64(5.0),
        },
    );

    let ff = ql_commodities::evaluate_fama_french_business_cycle_metals_inventory_spread(
        &ql_commodities::FamaFrenchBusinessCycleMetalsSpreadSpec {
            relative_inventory_ratio: x0 * 0.03 + 0.68,
            baseline_forward_volatility: x1 * 0.01 + 0.20,
            industrial_demand_cycle_shock: x2 * 0.03 + 0.45,
            inventory_mean_reversion_speed: x3 * 0.05 + 1.4,
            contract_maturity_years: T::from_f64(1.0),
        },
    );

    let krug = ql_fx::evaluate_krugman_target_zone_honeymoon_smooth_pasting_fx_band(
        &ql_fx::KrugmanTargetZoneHoneymoonFxSpec {
            current_fundamental: x0 * 0.002 + 0.045,
            upper_fundamental_boundary: x1 * 0.003 + 0.08,
            fundamental_volatility: x2 * 0.002 + 0.06,
            interest_rate_semi_elasticity: x3 * 0.1 + 2.5,
            fundamental_drift: T::from_f64(0.005),
        },
    );

    let llh = ql_exotics::evaluate_lo_lee_hui_time_dependent_moving_barrier_mirror_bound(
        &ql_exotics::LoLeeHuiMovingBarrierMirrorBoundSpec {
            spot: x0 * 2.0 + 100.0,
            strike: x1 * 1.0 + 100.0,
            initial_lower_barrier: x2 * 1.0 + 82.0,
            barrier_growth_rate: x3 * 0.002 + 0.02,
            rms_volatility: T::from_f64(0.24),
            maturity_years: T::from_f64(1.0),
        },
    );

    let jst = ql_portfolio::evaluate_jouini_schachermayer_touzi_law_invariant_inf_convolution_risk(
        &ql_portfolio::JouiniSchachermayerTouziInfConvolutionSpec {
            aggregate_loss_volatility: x0 * 0.1 + 1.8,
            agent1_risk_tolerance: x1 * 0.05 + 1.2,
            agent2_risk_tolerance: x2 * 0.1 + 2.4,
            tail_quantile_alpha: x3 * 0.002 + 0.95,
            expected_aggregate_loss: T::from_f64(0.35),
        },
    );

    let sj = ql_portfolio::evaluate_subramanian_jarrow_liquidity_discount_block_execution_horizon(
        &ql_portfolio::SubramanianJarrowLiquidityDiscountSpec {
            block_shares: x0 * 10_000.0 + 250_000.0,
            execution_impact_coefficient: x1 * 0.002 + 0.045,
            asset_volatility: x2 * 0.01 + 0.28,
            trader_risk_aversion: x3 * 0.1 + 2.5,
            mark_to_market_price: T::from_f64(50.0),
        },
    );

    let mz = ql_dml::evaluate_mykland_zhang_anova_diffusion_discretization_volatility(
        &ql_dml::MyklandZhangAnovaDiffusionVolSpec {
            raw_discrete_residual_ss: x0 * 0.001 + 0.024,
            covariate_integrated_quarticity: x1 * 0.0005 + 0.006,
            slope_curvature_variation: x2 * 0.01 + 0.18,
            sample_size_n: x3 * 15.0 + 390.0,
            horizon_days: T::from_f64(5.0),
        },
    );

    let hst = ql_models::evaluate_hansen_sargent_tallarini_robust_permanent_income_pricing_sdf(
        &ql_models::HansenSargentTallariniRobustPricingSdfSpec {
            consumption_growth_volatility: x0 * 0.001 + 0.018,
            baseline_risk_aversion: x1 * 0.1 + 2.0,
            robustness_sensitivity_inverse_theta: x2 * 0.5 + 12.0,
            subjective_discount_rate: x3 * 0.001 + 0.025,
            detection_sample_years: T::from_f64(50.0),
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

def_dual4_benchmark! { benchmark_poole_rasche_thornton_market_anticipation_monetary_policy_ederington_stock_refunding_call_optimal_delay_yield_campbell_taksler_idiosyncratic_equity_volatility_credit_spread_itkin_carr_generalized_power_levy_variance_swap_litzenberger_swap_default_insensitivity_asymmetric_reset_cva_fama_french_business_cycle_metals_inventory_spread_krugman_target_zone_honeymoon_smooth_pasting_fx_band_lo_lee_hui_time_dependent_moving_barrier_mirror_bound_jouini_schachermayer_touzi_law_invariant_inf_convolution_risk_subramanian_jarrow_liquidity_discount_block_execution_horizon_mykland_zhang_anova_diffusion_discretization_volatility_hansen_sargent_tallarini_robust_permanent_income_pricing_sdf => "146_poole_rasche_thornton_market_anticipation_monetary_policy_ederington_stock_refunding_call_optimal_delay_yield_campbell_taksler_idiosyncratic_equity_volatility_credit_spread_itkin_carr_generalized_power_levy_variance_swap_litzenberger_swap_default_insensitivity_asymmetric_reset_cva_fama_french_business_cycle_metals_inventory_spread_krugman_target_zone_honeymoon_smooth_pasting_fx_band_lo_lee_hui_time_dependent_moving_barrier_mirror_bound_jouini_schachermayer_touzi_law_invariant_inf_convolution_risk_subramanian_jarrow_liquidity_discount_block_execution_horizon_mykland_zhang_anova_diffusion_discretization_volatility_hansen_sargent_tallarini_robust_permanent_income_pricing_sdf", "PRT-Policy-Anticipation / Ederington-Stock-Call-Delay / Campbell-Taksler-Idio-Vol-Credit / Itkin-Carr-Power-Levy-Varswap / Litzenberger-Swap-Default-Reset / Fama-French-Metals-Inventory / Krugman-Target-Zone-FX / LLH-Moving-Barrier-Mirror / JST-Inf-Convolution-Risk / Subramanian-Jarrow-Liquidity-Discount / Mykland-Zhang-ANOVA-Vol / HST-Robust-Permanent-Income-SDF AD", 1e-5, poole_rasche_thornton_market_anticipation_monetary_policy_ederington_stock_refunding_call_optimal_delay_yield_campbell_taksler_idiosyncratic_equity_volatility_credit_spread_itkin_carr_generalized_power_levy_variance_swap_litzenberger_swap_default_insensitivity_asymmetric_reset_cva_fama_french_business_cycle_metals_inventory_spread_krugman_target_zone_honeymoon_smooth_pasting_fx_band_lo_lee_hui_time_dependent_moving_barrier_mirror_bound_jouini_schachermayer_touzi_law_invariant_inf_convolution_risk_subramanian_jarrow_liquidity_discount_block_execution_horizon_mykland_zhang_anova_diffusion_discretization_volatility_hansen_sargent_tallarini_robust_permanent_income_pricing_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn clouse_dow_discount_window_stigma_fixed_cost_fed_funds_mcconnell_singh_rational_prepayment_cmo_tranche_valuation_gibson_synthetic_cdo_tranche_correlation_leverage_britten_jones_neuberger_option_implied_stochastic_vol_duffie_liu_floating_fixed_credit_spread_swap_wedge_roll_orange_juice_weather_surprise_futures_efficiency_meese_rogoff_out_of_sample_structural_fx_disconnect_persson_aase_guaranteed_minimum_return_life_cliquet_kim_omberg_dynamic_nonmyopic_mean_reverting_allocation_hasbrouck_var_trade_innovation_information_share_patton_volatility_forecast_robust_qlike_mse_loss_alvarez_jermann_endogenous_solvency_constraint_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let cd = ql_curves::evaluate_clouse_dow_discount_window_stigma_fixed_cost_fed_funds(
        &ql_curves::ClouseDowDiscountWindowStigmaSpec {
            discount_window_rate_bps: x0 * 10.0 + 450.0,
            discount_window_stigma_bps: x1 * 4.0 + 65.0,
            reserve_deficiency_ratio: x2 * 0.02 + 0.28,
            reserve_shock_volatility: x3 * 0.01 + 0.12,
            overdraft_penalty_rate_bps: T::from_f64(850.0),
        },
    );

    let ms = ql_fixed_income::evaluate_mcconnell_singh_rational_prepayment_cmo_tranche_valuation(
        &ql_fixed_income::McConnellSinghRationalCmoSpec {
            mortgage_pool_coupon_rate: x0 * 0.002 + 0.068,
            prevailing_mortgage_rate: x1 * 0.001 + 0.055,
            interest_rate_volatility: x2 * 0.001 + 0.014,
            background_turnover_cpr: x3 * 0.003 + 0.06,
            companion_support_share: T::from_f64(0.22),
        },
    );

    let gib = ql_credit::evaluate_gibson_synthetic_cdo_tranche_correlation_leverage(
        &ql_credit::GibsonSyntheticCdoLeverageSpec {
            portfolio_default_probability: x0 * 0.002 + 0.035,
            loss_given_default: x1 * 0.02 + 0.60,
            pairwise_asset_correlation: x2 * 0.01 + 0.25,
            equity_detachment_point: x3 * 0.001 + 0.03,
            mezzanine_detachment_point: T::from_f64(0.07),
        },
    );

    let bjn = ql_vol::evaluate_britten_jones_neuberger_option_implied_stochastic_vol(
        &ql_vol::BrittenJonesNeubergerImpliedVolSpec {
            near_maturity_implied_variance: x0 * 0.001 + 0.022,
            far_maturity_implied_variance: x1 * 0.002 + 0.052,
            forward_horizon_years: x2 * 0.02 + 0.75,
            vol_of_variance: x3 * 0.02 + 0.35,
            log_moneyness: T::from_f64(-0.15),
        },
    );

    let dl = ql_xva::evaluate_duffie_liu_floating_fixed_credit_spread_swap_wedge(
        &ql_xva::DuffieLiuFloatingFixedSpreadSpec {
            fixed_rate_credit_spread_bps: x0 * 8.0 + 150.0,
            rate_hazard_correlation: x1 * 0.02 - 0.40,
            short_rate_volatility: x2 * 0.001 + 0.015,
            hazard_rate_volatility: x3 * 0.001 + 0.018,
            maturity_years: T::from_f64(5.0),
        },
    );

    let roll = ql_commodities::evaluate_roll_orange_juice_weather_surprise_futures_efficiency(
        &ql_commodities::RollOrangeJuiceWeatherFuturesSpec {
            cold_temperature_surprise_deg: x0 * 0.1 + 2.4,
            warm_temperature_surprise_deg: x1 * 0.1 + 1.5,
            freeze_damage_sensitivity: x2 * 0.05 + 1.2,
            total_daily_futures_variance: x3 * 0.00002 + 0.00045,
            price_limit_damping: T::from_f64(0.35),
        },
    );

    let mr = ql_fx::evaluate_meese_rogoff_out_of_sample_structural_fx_disconnect(
        &ql_fx::MeeseRogoffStructuralFxDisconnectSpec {
            random_walk_volatility: x0 * 0.005 + 0.11,
            structural_parameter_count: x1 * 0.2 + 6.0,
            rolling_estimation_window_months: x2 * 2.0 + 48.0,
            money_demand_instability_variance: x3 * 0.0002 + 0.0028,
            forecast_horizon_months: T::from_f64(6.0),
        },
    );

    let pa = ql_exotics::evaluate_persson_aase_guaranteed_minimum_return_life_cliquet(
        &ql_exotics::PerssonAaseGuaranteedLifeCliquetSpec {
            guaranteed_minimum_rate: x0 * 0.002 + 0.035,
            portfolio_volatility: x1 * 0.01 + 0.16,
            interest_rate_volatility: x2 * 0.001 + 0.015,
            market_short_rate: x3 * 0.002 + 0.040,
            mortality_hazard_rate: T::from_f64(0.008),
            policy_horizon_years: T::from_f64(10.0),
        },
    );

    let ko = ql_portfolio::evaluate_kim_omberg_dynamic_nonmyopic_mean_reverting_allocation(
        &ql_portfolio::KimOmbergNonmyopicAllocationSpec {
            current_sharpe_ratio: x0 * 0.02 + 0.35,
            long_run_sharpe_ratio: x1 * 0.01 + 0.32,
            sharpe_mean_reversion_speed: x2 * 0.01 + 0.28,
            sharpe_volatility: x3 * 0.01 + 0.14,
            asset_return_volatility: T::from_f64(0.16),
            relative_risk_aversion: T::from_f64(4.0),
        },
    );

    let hasb = ql_portfolio::evaluate_hasbrouck_var_trade_innovation_information_share(
        &ql_portfolio::HasbrouckVarTradeInformationSpec {
            contemporaneous_trade_impact_bps: x0 * 0.1 + 2.2,
            lagged_var_impulse_multiplier: x1 * 0.03 + 0.65,
            trade_innovation_variance: x2 * 0.05 + 1.4,
            public_quote_innovation_variance_bps2: x3 * 0.3 + 8.5,
            inventory_reversal_damping: T::from_f64(0.25),
        },
    );

    let pat = ql_dml::evaluate_patton_volatility_forecast_robust_qlike_mse_loss(
        &ql_dml::PattonVolatilityForecastRobustLossSpec {
            true_conditional_variance: x0 * 0.002 + 0.036,
            candidate_variance_forecast: x1 * 0.001 + 0.028,
            proxy_multiplicative_noise_variance: x2 * 0.01 + 0.14,
            patton_family_parameter_b: x3 * 0.05 - 1.2,
            tail_outlier_weight: T::from_f64(0.45),
        },
    );

    let aj = ql_models::evaluate_alvarez_jermann_endogenous_solvency_constraint_sdf(
        &ql_models::AlvarezJermannEndogenousSolvencySdfSpec {
            aggregate_consumption_volatility: x0 * 0.001 + 0.018,
            recession_income_dispersion: x1 * 0.002 + 0.045,
            relative_risk_aversion: x2 * 0.15 + 3.5,
            solvency_punishment_tightness: x3 * 0.03 + 0.65,
            subjective_discount_rate: T::from_f64(0.025),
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

def_dual4_benchmark! { benchmark_clouse_dow_discount_window_stigma_fixed_cost_fed_funds_mcconnell_singh_rational_prepayment_cmo_tranche_valuation_gibson_synthetic_cdo_tranche_correlation_leverage_britten_jones_neuberger_option_implied_stochastic_vol_duffie_liu_floating_fixed_credit_spread_swap_wedge_roll_orange_juice_weather_surprise_futures_efficiency_meese_rogoff_out_of_sample_structural_fx_disconnect_persson_aase_guaranteed_minimum_return_life_cliquet_kim_omberg_dynamic_nonmyopic_mean_reverting_allocation_hasbrouck_var_trade_innovation_information_share_patton_volatility_forecast_robust_qlike_mse_loss_alvarez_jermann_endogenous_solvency_constraint_sdf => "147_clouse_dow_discount_window_stigma_fixed_cost_fed_funds_mcconnell_singh_rational_prepayment_cmo_tranche_valuation_gibson_synthetic_cdo_tranche_correlation_leverage_britten_jones_neuberger_option_implied_stochastic_vol_duffie_liu_floating_fixed_credit_spread_swap_wedge_roll_orange_juice_weather_surprise_futures_efficiency_meese_rogoff_out_of_sample_structural_fx_disconnect_persson_aase_guaranteed_minimum_return_life_cliquet_kim_omberg_dynamic_nonmyopic_mean_reverting_allocation_hasbrouck_var_trade_innovation_information_share_patton_volatility_forecast_robust_qlike_mse_loss_alvarez_jermann_endogenous_solvency_constraint_sdf", "Clouse-Dow-Discount-Stigma / McConnell-Singh-Rational-CMO / Gibson-Synthetic-CDO-Leverage / BJN-Option-Implied-SV / Duffie-Liu-Floating-Fixed-Spread / Roll-Orange-Juice-Weather / Meese-Rogoff-OOS-FX-Disconnect / Persson-Aase-Guaranteed-Cliquet / Kim-Omberg-Nonmyopic-Allocation / Hasbrouck-VAR-Information-Share / Patton-Robust-QLIKE-MSE / Alvarez-Jermann-Solvency-SDF AD", 1e-5, clouse_dow_discount_window_stigma_fixed_cost_fed_funds_mcconnell_singh_rational_prepayment_cmo_tranche_valuation_gibson_synthetic_cdo_tranche_correlation_leverage_britten_jones_neuberger_option_implied_stochastic_vol_duffie_liu_floating_fixed_credit_spread_swap_wedge_roll_orange_juice_weather_surprise_futures_efficiency_meese_rogoff_out_of_sample_structural_fx_disconnect_persson_aase_guaranteed_minimum_return_life_cliquet_kim_omberg_dynamic_nonmyopic_mean_reverting_allocation_hasbrouck_var_trade_innovation_information_share_patton_volatility_forecast_robust_qlike_mse_loss_alvarez_jermann_endogenous_solvency_constraint_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn backus_zin_reverse_engineering_arma_yield_curve_crabbe_callable_corporate_bond_interest_rate_uncertainty_rutkowski_armstrong_credit_default_swaption_fep_cui_kirkby_nguyen_general_stochastic_vol_discrete_varswap_jarrow_turnbull_defaultable_swap_cross_currency_credit_dempster_hong_spread_option_fast_fourier_transform_svensson_target_zone_realignment_expected_depreciation_drift_hui_time_dependent_black_scholes_barrier_option_fischer_one_sided_moment_coherent_risk_allocation_breen_hodrick_korajczyk_equity_turnover_net_order_flow_impact_ait_sahalia_mykland_effects_of_random_discrete_sampling_sundaresan_intertemporal_habit_formation_consumption_smoothness_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let bz = ql_curves::evaluate_backus_zin_reverse_engineering_arma_yield_curve(
        &ql_curves::BackusZinArmaYieldCurveSpec {
            unconditional_kernel_drift: x0 * 0.002 + 0.065,
            kernel_ar_persistence_phi: x1 * 0.01 + 0.82,
            kernel_ma_loading_theta: x2 * 0.01 + 0.25,
            kernel_innovation_volatility: x3 * 0.003 + 0.085,
            maturity_years: T::from_f64(5.0),
        },
    );

    let crabbe = ql_fixed_income::evaluate_crabbe_callable_corporate_bond_interest_rate_uncertainty(
        &ql_fixed_income::CrabbeCallableCorporateBondUncertaintySpec {
            straight_bond_par_yield: x0 * 0.002 + 0.068,
            interest_rate_volatility: x1 * 0.001 + 0.016,
            call_protection_years: x2 * 0.1 + 3.0,
            agency_hedging_friction_bps: x3 * 1.0 + 24.0,
            bond_maturity_years: T::from_f64(10.0),
        },
    );

    let ra = ql_credit::evaluate_rutkowski_armstrong_credit_default_swaption_fep(
        &ql_credit::RutkowskiArmstrongCdsSwaptionFepSpec {
            forward_cds_spread_bps: x0 * 5.0 + 140.0,
            strike_spread_bps: x1 * 3.0 + 145.0,
            spread_volatility: x2 * 0.02 + 0.42,
            option_expiry_years: x3 * 0.05 + 0.75,
            forward_risky_annuity: T::from_f64(4.1),
            loss_given_default: T::from_f64(0.60),
        },
    );

    let ckn = ql_vol::evaluate_cui_kirkby_nguyen_general_stochastic_vol_discrete_varswap(
        &ql_vol::CuiKirkbyNguyenDiscreteVarswapSpec {
            initial_variance: x0 * 0.002 + 0.045,
            long_run_variance: x1 * 0.001 + 0.036,
            mean_reversion_speed: x2 * 0.1 + 2.2,
            vol_of_variance: x3 * 0.02 + 0.40,
            monitoring_periods_n: T::from_f64(52.0),
            maturity_years: T::from_f64(1.0),
        },
    );

    let jt = ql_xva::evaluate_jarrow_turnbull_defaultable_swap_cross_currency_credit(
        &ql_xva::JarrowTurnbullDefaultableCrossCurrencySwapSpec {
            counterparty_hazard_rate: x0 * 0.001 + 0.022,
            interest_rate_volatility: x1 * 0.001 + 0.012,
            fx_exchange_rate_volatility: x2 * 0.005 + 0.11,
            fx_hazard_wrong_way_correlation: x3 * 0.02 + 0.35,
            maturity_years: T::from_f64(5.0),
        },
    );

    let dh = ql_commodities::evaluate_dempster_hong_spread_option_fast_fourier_transform(
        &ql_commodities::DempsterHongSpreadOptionFftSpec {
            forward_price_leg1: x0 * 2.0 + 105.0,
            forward_price_leg2: x1 * 1.5 + 95.0,
            spread_strike: x2 * 0.4 + 8.0,
            volatility_leg1: x3 * 0.01 + 0.28,
            volatility_leg2: T::from_f64(0.22),
            leg_correlation: T::from_f64(0.65),
        },
    );

    let sven = ql_fx::evaluate_svensson_target_zone_realignment_expected_depreciation_drift(
        &ql_fx::SvenssonTargetZoneRealignmentDriftSpec {
            interest_rate_differential: x0 * 0.002 + 0.045,
            band_deviation_from_parity: x1 * 0.001 + 0.012,
            within_band_mean_reversion: x2 * 0.05 + 1.6,
            band_half_width: x3 * 0.001 + 0.0225,
            forecast_horizon_years: T::from_f64(0.5),
        },
    );

    let hui = ql_exotics::evaluate_hui_time_dependent_black_scholes_barrier_option(
        &ql_exotics::HuiTimeDependentBarrierOptionSpec {
            spot: x0 * 2.0 + 100.0,
            strike: x1 * 1.0 + 100.0,
            initial_barrier: x2 * 1.0 + 84.0,
            integrated_variance: x3 * 0.002 + 0.0576,
            hui_drift_to_variance_ratio: T::from_f64(0.65),
            integrated_short_rate: T::from_f64(0.04),
        },
    );

    let fisch = ql_portfolio::evaluate_fischer_one_sided_moment_coherent_risk_allocation(
        &ql_portfolio::FischerOneSidedMomentRiskAllocationSpec {
            subportfolio_expected_loss: x0 * 0.02 + 0.25,
            subportfolio_loss_volatility: x1 * 0.05 + 1.4,
            aggregate_loss_volatility: x2 * 0.1 + 3.8,
            subportfolio_aggregate_correlation: x3 * 0.02 + 0.55,
            semideviation_weight_a: T::from_f64(0.85),
            moment_exponent_p: T::from_f64(2.0),
        },
    );

    let bhk = ql_portfolio::evaluate_breen_hodrick_korajczyk_equity_turnover_net_order_flow_impact(
        &ql_portfolio::BreenHodrickKorajczykTurnoverImpactSpec {
            net_share_turnover_pct: x0 * 0.02 + 0.25,
            log_market_capitalization: x1 * 0.2 + 8.5,
            institutional_ownership_fraction: x2 * 0.02 + 0.68,
            recent_return_volatility: x3 * 0.01 + 0.26,
            quoted_spread_bps: T::from_f64(6.0),
        },
    );

    let asm = ql_dml::evaluate_ait_sahalia_mykland_effects_of_random_discrete_sampling(
        &ql_dml::AitSahaliaMyklandRandomDiscreteSamplingSpec {
            diffusion_variance: x0 * 0.002 + 0.036,
            mean_sampling_interval: x1 * 0.001 + 0.02,
            sampling_interval_variance: x2 * 0.00003 + 0.0006,
            drift_mean_reversion_speed: x3 * 0.05 + 1.8,
            sample_size_n: T::from_f64(500.0),
        },
    );

    let sund =
        ql_models::evaluate_sundaresan_intertemporal_habit_formation_consumption_smoothness_sdf(
            &ql_models::SundaresanIntertemporalHabitSmoothnessSdfSpec {
                wealth_return_volatility: x0 * 0.005 + 0.16,
                habit_to_consumption_ratio: x1 * 0.02 + 0.58,
                utility_curvature_gamma: x2 * 0.1 + 2.2,
                habit_memory_decay_speed: x3 * 0.02 + 0.35,
                subjective_discount_rate: T::from_f64(0.03),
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

def_dual4_benchmark! { benchmark_backus_zin_reverse_engineering_arma_yield_curve_crabbe_callable_corporate_bond_interest_rate_uncertainty_rutkowski_armstrong_credit_default_swaption_fep_cui_kirkby_nguyen_general_stochastic_vol_discrete_varswap_jarrow_turnbull_defaultable_swap_cross_currency_credit_dempster_hong_spread_option_fast_fourier_transform_svensson_target_zone_realignment_expected_depreciation_drift_hui_time_dependent_black_scholes_barrier_option_fischer_one_sided_moment_coherent_risk_allocation_breen_hodrick_korajczyk_equity_turnover_net_order_flow_impact_ait_sahalia_mykland_effects_of_random_discrete_sampling_sundaresan_intertemporal_habit_formation_consumption_smoothness_sdf => "148_backus_zin_reverse_engineering_arma_yield_curve_crabbe_callable_corporate_bond_interest_rate_uncertainty_rutkowski_armstrong_credit_default_swaption_fep_cui_kirkby_nguyen_general_stochastic_vol_discrete_varswap_jarrow_turnbull_defaultable_swap_cross_currency_credit_dempster_hong_spread_option_fast_fourier_transform_svensson_target_zone_realignment_expected_depreciation_drift_hui_time_dependent_black_scholes_barrier_option_fischer_one_sided_moment_coherent_risk_allocation_breen_hodrick_korajczyk_equity_turnover_net_order_flow_impact_ait_sahalia_mykland_effects_of_random_discrete_sampling_sundaresan_intertemporal_habit_formation_consumption_smoothness_sdf", "Backus-Zin-ARMA-Yield / Crabbe-Callable-Uncertainty / Rutkowski-Armstrong-CDS-FEP / CKN-Discrete-SV-Varswap / Jarrow-Turnbull-XCCS-Credit / Dempster-Hong-Spread-FFT / Svensson-Target-Zone-Drift / Hui-Time-Dependent-Barrier / Fischer-One-Sided-Moment-Risk / BHK-Net-Turnover-Impact / ASM-Random-Discrete-Sampling / Sundaresan-Habit-Smoothness-SDF AD", 1e-5, backus_zin_reverse_engineering_arma_yield_curve_crabbe_callable_corporate_bond_interest_rate_uncertainty_rutkowski_armstrong_credit_default_swaption_fep_cui_kirkby_nguyen_general_stochastic_vol_discrete_varswap_jarrow_turnbull_defaultable_swap_cross_currency_credit_dempster_hong_spread_option_fast_fourier_transform_svensson_target_zone_realignment_expected_depreciation_drift_hui_time_dependent_black_scholes_barrier_option_fischer_one_sided_moment_coherent_risk_allocation_breen_hodrick_korajczyk_equity_turnover_net_order_flow_impact_ait_sahalia_mykland_effects_of_random_discrete_sampling_sundaresan_intertemporal_habit_formation_consumption_smoothness_sdf_workloads }
/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn ho_saunders_dealer_interest_rate_margin_interbank_spread_mikkelson_convertible_debt_forced_conversion_signaling_frey_mcneil_dependent_defaults_latent_variable_cdo_rubinstein_implied_binomial_tree_edgeworth_smile_titman_asymmetric_information_defaultable_swap_choice_dusak_commodity_futures_systematic_capm_risk_premium_dornbusch_sticky_price_exchange_rate_overshooting_boyle_schwartz_equity_linked_life_insurance_guarantee_cliquet_brennan_schwartz_lagnado_strategic_asset_allocation_easley_ohara_trade_size_adverse_selection_separating_equilibrium_barndorff_nielsen_shephard_realized_volatility_error_clt_mankiw_idiosyncratic_shock_concentration_equity_premium_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let hs = ql_curves::evaluate_ho_saunders_dealer_interest_rate_margin_interbank_spread(
        &ql_curves::HoSaundersDealerInterestMarginSpec {
            arrival_inelasticity_markup_bps: x0 * 1.0 + 18.0,
            bank_risk_aversion: x1 * 0.1 + 2.5,
            refinancing_rate_volatility: x2 * 0.001 + 0.015,
            transaction_block_size: x3 * 0.1 + 1.4,
            inventory_imbalance: T::from_f64(0.25),
        },
    );

    let mikk = ql_fixed_income::evaluate_mikkelson_convertible_debt_forced_conversion_signaling(
        &ql_fixed_income::MikkelsonConvertibleForcedConversionSpec {
            conversion_value_pct_par: x0 * 2.0 + 124.0,
            call_price_pct_par: x1 * 1.0 + 104.0,
            corporate_tax_rate: x2 * 0.01 + 0.28,
            lost_interest_shield_pct_equity: x3 * 0.1 + 3.2,
            adverse_signaling_intensity: T::from_f64(1.15),
        },
    );

    let fm = ql_credit::evaluate_frey_mcneil_dependent_defaults_latent_variable_cdo(
        &ql_credit::FreyMcNeilDependentDefaultsCdoSpec {
            marginal_default_probability: x0 * 0.002 + 0.03,
            latent_factor_correlation: x1 * 0.01 + 0.24,
            inverse_tail_degrees_of_freedom: x2 * 0.01 + 0.20,
            senior_attachment_point: x3 * 0.005 + 0.12,
            loss_given_default: T::from_f64(0.60),
        },
    );

    let rub = ql_vol::evaluate_rubinstein_implied_binomial_tree_edgeworth_smile(
        &ql_vol::RubinsteinImpliedBinomialTreeSmileSpec {
            prior_atm_volatility: x0 * 0.01 + 0.22,
            risk_neutral_skewness: x1 * 0.03 - 0.65,
            risk_neutral_excess_kurtosis: x2 * 0.05 + 1.4,
            log_moneyness: x3 * 0.01 - 0.15,
            maturity_years: T::from_f64(0.75),
        },
    );

    let tit = ql_xva::evaluate_titman_asymmetric_information_defaultable_swap_choice(
        &ql_xva::TitmanAsymmetricInfoSwapChoiceSpec {
            pooling_long_term_credit_spread_bps: x0 * 5.0 + 165.0,
            good_borrower_short_spread_bps: x1 * 3.0 + 75.0,
            floating_rate_distress_cost_bps: x2 * 2.0 + 55.0,
            interest_rate_volatility: x3 * 0.001 + 0.016,
            swap_default_probability: T::from_f64(0.04),
        },
    );

    let dus = ql_commodities::evaluate_dusak_commodity_futures_systematic_capm_risk_premium(
        &ql_commodities::DusakCommodityFuturesCapmSpec {
            commodity_standalone_volatility: x0 * 0.01 + 0.26,
            market_portfolio_volatility: x1 * 0.005 + 0.16,
            commodity_market_correlation: x2 * 0.01 + 0.08,
            market_excess_return: x3 * 0.002 + 0.06,
            residual_hedging_imbalance: T::from_f64(0.12),
        },
    );

    let dorn = ql_fx::evaluate_dornbusch_sticky_price_exchange_rate_overshooting(
        &ql_fx::DornbuschExchangeRateOvershootingSpec {
            permanent_monetary_expansion: x0 * 0.002 + 0.05,
            money_demand_interest_semi_elasticity: x1 * 0.05 + 1.8,
            goods_price_adjustment_speed: x2 * 0.02 + 0.45,
            real_exchange_rate_demand_sensitivity: x3 * 0.02 + 0.60,
            elapsed_horizon_years: T::from_f64(0.5),
        },
    );

    let bs = ql_exotics::evaluate_boyle_schwartz_equity_linked_life_insurance_guarantee_cliquet(
        &ql_exotics::BoyleSchwartzEquityLinkedGuaranteeSpec {
            initial_account_value: x0 * 2.0 + 100.0,
            guaranteed_floor_amount: x1 * 1.0 + 105.0,
            equity_fund_volatility: x2 * 0.01 + 0.22,
            risk_free_rate: x3 * 0.001 + 0.04,
            mortality_hazard_rate: T::from_f64(0.009),
            contract_maturity_years: T::from_f64(8.0),
        },
    );

    let bsl = ql_portfolio::evaluate_brennan_schwartz_lagnado_strategic_asset_allocation(
        &ql_portfolio::BrennanSchwartzLagnadoStrategicAllocationSpec {
            equity_risk_premium: x0 * 0.002 + 0.065,
            equity_volatility: x1 * 0.005 + 0.16,
            dividend_yield_mean_reversion: x2 * 0.01 + 0.25,
            short_rate_mean_reversion: x3 * 0.01 + 0.35,
            relative_risk_aversion: T::from_f64(3.5),
            horizon_years: T::from_f64(10.0),
        },
    );

    let eo =
        ql_portfolio::evaluate_easley_ohara_trade_size_adverse_selection_separating_equilibrium(
            &ql_portfolio::EasleyOHaraTradeSizeAdverseSelectionSpec {
                information_event_probability: x0 * 0.02 + 0.35,
                informed_trader_fraction: x1 * 0.01 + 0.28,
                uninformed_large_trade_fraction: x2 * 0.01 + 0.22,
                fundamental_value_range_bps: x3 * 4.0 + 120.0,
                block_to_small_size_ratio: T::from_f64(5.0),
            },
        );

    let bns = ql_dml::evaluate_barndorff_nielsen_shephard_realized_volatility_error_clt(
        &ql_dml::BarndorffNielsenShephardRvErrorCltSpec {
            realized_variance: x0 * 0.001 + 0.032,
            realized_fourth_power_sum: x1 * 0.000002 + 0.000045,
            intraday_intervals_m: x2 * 2.0 + 78.0,
            prior_integrated_variance_uncertainty: x3 * 0.00001 + 0.00018,
            prior_integrated_variance_mean: T::from_f64(0.026),
        },
    );

    let mank = ql_models::evaluate_mankiw_idiosyncratic_shock_concentration_equity_premium_sdf(
        &ql_models::MankiwShockConcentrationEquityPremiumSdfSpec {
            aggregate_consumption_volatility: x0 * 0.001 + 0.02,
            aggregate_recession_drop: x1 * 0.002 + 0.035,
            affected_population_fraction: x2 * 0.005 + 0.12,
            relative_risk_aversion: x3 * 0.1 + 3.0,
            recession_equity_sensitivity: T::from_f64(2.5),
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

def_dual4_benchmark! { benchmark_ho_saunders_dealer_interest_rate_margin_interbank_spread_mikkelson_convertible_debt_forced_conversion_signaling_frey_mcneil_dependent_defaults_latent_variable_cdo_rubinstein_implied_binomial_tree_edgeworth_smile_titman_asymmetric_information_defaultable_swap_choice_dusak_commodity_futures_systematic_capm_risk_premium_dornbusch_sticky_price_exchange_rate_overshooting_boyle_schwartz_equity_linked_life_insurance_guarantee_cliquet_brennan_schwartz_lagnado_strategic_asset_allocation_easley_ohara_trade_size_adverse_selection_separating_equilibrium_barndorff_nielsen_shephard_realized_volatility_error_clt_mankiw_idiosyncratic_shock_concentration_equity_premium_sdf => "149_ho_saunders_dealer_interest_rate_margin_interbank_spread_mikkelson_convertible_debt_forced_conversion_signaling_frey_mcneil_dependent_defaults_latent_variable_cdo_rubinstein_implied_binomial_tree_edgeworth_smile_titman_asymmetric_information_defaultable_swap_choice_dusak_commodity_futures_systematic_capm_risk_premium_dornbusch_sticky_price_exchange_rate_overshooting_boyle_schwartz_equity_linked_life_insurance_guarantee_cliquet_brennan_schwartz_lagnado_strategic_asset_allocation_easley_ohara_trade_size_adverse_selection_separating_equilibrium_barndorff_nielsen_shephard_realized_volatility_error_clt_mankiw_idiosyncratic_shock_concentration_equity_premium_sdf", "Ho-Saunders-Dealer-Margin / Mikkelson-Forced-Conversion / Frey-McNeil-Latent-Tail-CDO / Rubinstein-Implied-Tree-Smile / Titman-Asymmetric-Swap-Choice / Dusak-Commodity-CAPM-Beta / Dornbusch-FX-Overshooting / Boyle-Schwartz-Equity-Guarantee / BSL-Strategic-Allocation / Easley-OHara-Trade-Size-Spread / BNS-Realized-Vol-Error-CLT / Mankiw-Shock-Concentration-SDF AD", 1e-5, ho_saunders_dealer_interest_rate_margin_interbank_spread_mikkelson_convertible_debt_forced_conversion_signaling_frey_mcneil_dependent_defaults_latent_variable_cdo_rubinstein_implied_binomial_tree_edgeworth_smile_titman_asymmetric_information_defaultable_swap_choice_dusak_commodity_futures_systematic_capm_risk_premium_dornbusch_sticky_price_exchange_rate_overshooting_boyle_schwartz_equity_linked_life_insurance_guarantee_cliquet_brennan_schwartz_lagnado_strategic_asset_allocation_easley_ohara_trade_size_adverse_selection_separating_equilibrium_barndorff_nielsen_shephard_realized_volatility_error_clt_mankiw_idiosyncratic_shock_concentration_equity_premium_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn ang_piazzesi_bergomi_gordy_pykhtin_kunitomo_gibson_bauer_bekaert_kalkbrener_obizhaeva_bns_merton_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let a = |v: f64, k: usize, scale: f64| x[k] * scale + v;
    let ang = ql_curves::evaluate_ang_piazzesi_macro_affine_yield(
        &ql_curves::AngPiazzesiMacroAffineYieldSpec {
            short_rate: a(0.035, 0, 0.001),
            inflation: a(0.021, 1, 0.001),
            output_gap: a(0.008, 2, 0.001),
            risk_aversion: a(2.0, 3, 0.1),
            maturity: a(5.0, 0, 0.1),
            liquidity_premium: a(0.004, 1, 0.0002),
        },
    );
    let berg = ql_vol::evaluate_bergomi_forward_variance(&ql_vol::BergomiForwardVarianceSpec {
        spot_variance: a(0.04, 0, 0.002),
        long_run_variance: a(0.032, 1, 0.001),
        mean_reversion: a(1.4, 2, 0.1),
        vol_of_vol: a(0.55, 3, 0.02),
        correlation: a(-0.45, 0, 0.01),
        expiry: a(2.0, 1, 0.1),
    });
    let gordy = ql_credit::evaluate_gordy_asrf_granularity(&ql_credit::GordyAsrfGranularitySpec {
        default_probability: a(0.025, 0, 0.001),
        loss_given_default: a(0.6, 1, 0.01),
        asset_correlation: a(0.18, 2, 0.01),
        confidence_level: a(0.999, 3, 0.0001),
        granularity_adjustment: a(0.025, 0, 0.001),
        recovery_volatility: a(0.12, 1, 0.005),
    });
    let pyk = ql_xva::evaluate_pykhtin_mpor_exposure(&ql_xva::PykhtinMporExposureSpec {
        mark_to_market: a(12.0, 0, 0.5),
        exposure_volatility: a(4.5, 1, 0.2),
        mpor_years: a(0.04, 2, 0.002),
        hazard_rate: a(0.025, 3, 0.001),
        loss_given_default: a(0.6, 0, 0.01),
        collateral_fraction: a(0.65, 1, 0.01),
    });
    let kun = ql_exotics::evaluate_kunitomo_ikeda_curved_barrier(
        &ql_exotics::KunitomoIkedaCurvedBarrierRebateSpec {
            spot: a(110.0, 0, 0.2),
            strike: a(100.0, 1, 0.1),
            barrier: a(118.0, 2, 0.2),
            volatility: a(0.22, 3, 0.01),
            expiry: a(1.5, 0, 0.1),
            rebate: a(1.2, 1, 0.02),
        },
    );
    let gib = ql_commodities::evaluate_gibson_schwartz_convenience_yield(
        &ql_commodities::GibsonSchwartzConvenienceYieldSpec {
            spot_price: a(78.0, 0, 0.5),
            convenience_yield: a(0.035, 1, 0.001),
            mean_reversion: a(0.9, 2, 0.05),
            spot_volatility: a(0.28, 3, 0.01),
            yield_volatility: a(0.18, 0, 0.01),
            correlation: a(-0.25, 1, 0.01),
        },
    );
    let bauer = ql_fixed_income::evaluate_bauer_rudebusch_qe_signaling(
        &ql_fixed_income::BauerRudebuschQeSignalingSpec {
            yield_level: a(0.042, 0, 0.001),
            duration: a(6.2, 1, 0.1),
            qe_shock: a(-0.01, 2, 0.001),
            liquidity_premium: a(0.006, 3, 0.001),
            convexity: a(42.0, 0, 0.2),
            maturity: a(7.0, 1, 0.1),
        },
    );
    let fx = ql_fx::evaluate_bekaert_hodrick_fx_predictability(
        &ql_fx::BekaertHodrickFxPredictabilitySpec {
            spot_fx: a(1.10, 0, 0.01),
            domestic_rate: a(0.045, 1, 0.001),
            foreign_rate: a(0.025, 2, 0.001),
            carry: a(0.012, 3, 0.001),
            risk_premium: a(0.008, 0, 0.001),
            horizon: a(1.5, 1, 0.1),
        },
    );
    let alloc = ql_portfolio::evaluate_kalkbrener_axiomatic_allocation(
        &ql_portfolio::KalkbrenerAxiomaticAllocationSpec {
            expected_return: a(0.075, 0, 0.001),
            volatility: a(0.18, 1, 0.001),
            correlation: a(0.35, 2, 0.001),
            risk_aversion: a(3.0, 3, 0.1),
            capital: a(100.0, 0, 0.5),
            concentration_limit: a(0.25, 1, 0.001),
        },
    );
    let impact = ql_portfolio::evaluate_obizhaeva_wang_transient_impact(
        &ql_portfolio::ObizhaevaWangTransientImpactSpec {
            order_size: a(1_000.0, 0, 1.0),
            volatility: a(0.22, 1, 0.001),
            liquidity: a(0.015, 2, 0.0001),
            resilience: a(2.2, 3, 0.1),
            horizon: a(0.5, 0, 0.01),
            permanent_impact: a(0.00008, 1, 0.000001),
        },
    );
    let bns = ql_dml::evaluate_bns_quarticity(&ql_dml::BnsQuarticitySpec {
        realized_variance: a(0.032, 0, 0.001),
        realized_quarticity: a(0.00012, 1, 0.00001),
        intervals: a(78.0, 2, 1.0),
        noise_variance: a(0.000004, 3, 0.0000001),
        kernel_bandwidth: a(3.5, 0, 0.1),
        drift: a(0.001, 1, 0.0001),
    });
    let merton = ql_models::evaluate_merton_consumption_capm_equity_premium(
        &ql_models::MertonConsumptionCapmSpec {
            consumption_growth: a(0.02, 0, 0.001),
            consumption_volatility: a(0.018, 1, 0.001),
            covariance_with_market: a(0.006, 2, 0.0002),
            relative_risk_aversion: a(3.0, 3, 0.1),
            risk_free_rate: a(0.03, 0, 0.001),
            horizon: a(1.5, 1, 0.1),
        },
    );
    ang.yield_rate * 0.08
        + berg.forward_variance * 0.10
        + gordy.unexpected_capital * 0.12
        + pyk.cva * 0.07
        + kun.curved_barrier_pv * 0.06
        + gib.futures_price * 0.08
        + bauer.yield_response * 0.06
        + fx.predicted_forward * 0.08
        + alloc.optimal_allocation * 0.10
        + impact.execution_cost * 0.06
        + bns.bias_corrected_variance * 0.10
        + merton.equity_premium * 0.09
}

def_dual4_benchmark! { benchmark_ang_piazzesi_bergomi_gordy_pykhtin_kunitomo_gibson_bauer_bekaert_kalkbrener_obizhaeva_bns_merton_ad => "150_ang_piazzesi_bergomi_gordy_pykhtin_kunitomo_gibson_bauer_bekaert_kalkbrener_obizhaeva_bns_merton_ad", "Ang-Piazzesi / Bergomi / Gordy / Pykhtin / Kunitomo-Ikeda / Gibson-Schwartz / Bauer-Rudebusch / Bekaert-Hodrick / Kalkbrener / Obizhaeva-Wang / BNS / Merton AD", 1e-5, ang_piazzesi_bergomi_gordy_pykhtin_kunitomo_gibson_bauer_bekaert_kalkbrener_obizhaeva_bns_merton_workloads }
