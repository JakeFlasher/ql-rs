use super::macros_and_helpers::def_dual4_benchmark;
use ql_ad::Real;

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline]
pub fn crump_eusepi_moench_survey_term_structure_chernov_dunn_longstaff_macro_prepayment_mbs_benzoni_collin_dufresne_goldstein_helwege_fragile_beliefs_buraschi_jackwerth_option_smile_spanning_biais_heider_hoerova_margin_incentive_xva_kogan_livdan_yaron_investment_constraint_oil_jorda_taylor_feer_conditioned_fx_carry_gobet_killed_diffusion_barrier_bias_balduzzi_lynch_predictability_transaction_cost_foster_hart_operational_no_bankruptcy_riskiness_kalnina_linton_endogenous_diurnal_noise_tsrv_belo_lin_bazdresch_labor_hiring_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let cem = ql_curves::evaluate_crump_eusepi_moench_survey_anchored_term_structure(
        &ql_curves::CrumpEusepiMoenchSurveyAnchoredTermStructureConfig {
            survey_long_run_inflation_endpoint: T::from_f64(0.021) + T::from_f64(0.003) * x0,
            survey_long_run_real_rate_endpoint: T::from_f64(0.010) + T::from_f64(0.002) * x1,
            cyclical_short_rate_gap: T::from_f64(-0.007) + T::from_f64(0.002) * x2,
            cyclical_gap_mean_reversion: T::from_f64(0.40) + T::from_f64(0.05) * x3,
            survey_inflation_disagreement_vol: T::from_f64(0.013) + T::from_f64(0.002) * x0,
        },
    );

    let cdl = ql_fixed_income::evaluate_chernov_dunn_longstaff_macro_prepayment_mbs(
        &ql_fixed_income::ChernovDunnLongstaffMacroPrepaymentMbsConfig {
            mortgage_coupon_rate: T::from_f64(0.058) + T::from_f64(0.004) * x0,
            refinancing_mortgage_rate: T::from_f64(0.046) + T::from_f64(0.003) * x1,
            macro_housing_turnover_factor: T::from_f64(1.10) + T::from_f64(0.10) * x2,
            prepayment_risk_premium_lambda: T::from_f64(0.30) + T::from_f64(0.05) * x3,
            maturity_years: T::from_f64(11.5) + T::from_f64(1.0) * x0,
        },
    );

    let bcdgh =
        ql_credit::evaluate_benzoni_collin_dufresne_goldstein_helwege_fragile_beliefs_credit(
            &ql_credit::BenzoniCollinDufresneGoldsteinHelwegeFragileBeliefsConfig {
                prior_bad_regime_probability: T::from_f64(0.11) + T::from_f64(0.02) * x0,
                good_regime_hazard_lambda: T::from_f64(0.0075) + T::from_f64(0.0010) * x1,
                bad_regime_hazard_lambda: T::from_f64(0.062) + T::from_f64(0.008) * x2,
                ambiguity_aversion_theta: T::from_f64(8.0) + T::from_f64(1.0) * x3,
                loss_given_default: T::from_f64(0.58) + T::from_f64(0.04) * x0,
            },
        );

    let bj = ql_vol::evaluate_buraschi_jackwerth_option_smile_spanning_test(
        &ql_vol::BuraschiJackwerthOptionSmileSpanningTestConfig {
            atm_implied_volatility: T::from_f64(0.17) + T::from_f64(0.02) * x0,
            spanned_local_vol_skew_slope: T::from_f64(0.20) + T::from_f64(0.03) * x1,
            unspanned_stochastic_vol_factor: T::from_f64(0.42) + T::from_f64(0.06) * x2,
            unspanned_smile_risk_price: T::from_f64(0.60) + T::from_f64(0.08) * x3,
            maturity_years: T::from_f64(0.24) + T::from_f64(0.04) * x0,
        },
    );

    let bhh = ql_xva::evaluate_biais_heider_hoerova_margin_incentive_xva(
        &ql_xva::BiaisHeiderHoerovaMarginIncentiveXvaConfig {
            moral_hazard_private_benefit: T::from_f64(1.7) + T::from_f64(0.2) * x0,
            risk_prevention_probability_gain: T::from_f64(0.115) + T::from_f64(0.015) * x1,
            default_state_derivative_exposure: T::from_f64(26.0) + T::from_f64(3.0) * x2,
            segregated_margin_opportunity_cost: T::from_f64(0.033) + T::from_f64(0.004) * x3,
            counterparty_pledgeable_assets: T::from_f64(48.0) + T::from_f64(4.0) * x0,
        },
    );

    let kly = ql_commodities::evaluate_kogan_livdan_yaron_investment_constraint_oil_futures(
        &ql_commodities::KoganLivdanYaronInvestmentConstraintOilFuturesConfig {
            log_futures_basis_slope: T::from_f64(-0.085) - T::from_f64(0.015) * x0,
            neutral_basis_center: T::from_f64(0.002) * x1,
            unconstrained_trough_volatility: T::from_f64(0.21) + T::from_f64(0.02) * x2,
            constraint_volatility_curvature: T::from_f64(1.40) + T::from_f64(0.15) * x3,
            demand_shock_persistence: T::from_f64(0.86) + T::from_f64(0.03) * x0,
        },
    );

    let jt = ql_fx::evaluate_jorda_taylor_feer_conditioned_fx_carry(
        &ql_fx::JordaTaylorFeerConditionedFxCarryConfig {
            nominal_interest_carry_spread: T::from_f64(0.040) + T::from_f64(0.005) * x0,
            feer_real_overvaluation_gap: T::from_f64(0.13) + T::from_f64(0.02) * x1,
            feer_error_correction_speed: T::from_f64(0.36) + T::from_f64(0.04) * x2,
            fundamental_equilibrium_drift: T::from_f64(0.004) + T::from_f64(0.001) * x3,
            fx_return_volatility: T::from_f64(0.10) + T::from_f64(0.01) * x0,
        },
    );

    let gob = ql_exotics::evaluate_gobet_killed_diffusion_barrier_bias_correction(
        &ql_exotics::GobetKilledDiffusionBarrierBiasCorrectionConfig {
            spot_price: T::from_f64(99.0) + T::from_f64(2.0) * x0,
            upper_knockout_barrier: T::from_f64(114.0) + T::from_f64(2.0) * x1,
            strike_price: T::from_f64(97.0) + T::from_f64(2.0) * x2,
            boundary_local_volatility: T::from_f64(0.23) + T::from_f64(0.02) * x3,
            risk_free_rate: T::from_f64(0.043) + T::from_f64(0.004) * x0,
            maturity_years: T::from_f64(0.48) + T::from_f64(0.05) * x1,
            euler_time_steps: T::from_f64(48.0) + T::from_f64(4.0) * x2,
        },
    );

    let bl_tc = ql_portfolio::evaluate_balduzzi_lynch_predictability_transaction_cost_allocation(
        &ql_portfolio::BalduzziLynchPredictabilityTransactionCostAllocationConfig {
            unconditional_excess_return: T::from_f64(0.058) + T::from_f64(0.006) * x0,
            dividend_yield_predictor_state: T::from_f64(0.70) + T::from_f64(0.10) * x1,
            predictor_return_loading: T::from_f64(0.022) + T::from_f64(0.004) * x2,
            return_volatility: T::from_f64(0.155) + T::from_f64(0.015) * x3,
            proportional_transaction_cost: T::from_f64(0.0045) + T::from_f64(0.0008) * x0,
            relative_risk_aversion: T::from_f64(3.8) + T::from_f64(0.4) * x1,
        },
    );

    let fh = ql_portfolio::evaluate_foster_hart_operational_no_bankruptcy_riskiness(
        &ql_portfolio::FosterHartOperationalNoBankruptcyRiskinessConfig {
            upside_gain_amount: T::from_f64(136.0) + T::from_f64(8.0) * x0,
            upside_probability: T::from_f64(0.58) + T::from_f64(0.03) * x1,
            moderate_loss_amount: T::from_f64(43.0) + T::from_f64(4.0) * x2,
            moderate_loss_probability: T::from_f64(0.24) + T::from_f64(0.02) * x3,
            maximum_loss_amount: T::from_f64(98.0) + T::from_f64(4.0) * x0,
        },
    );

    let kl = ql_dml::evaluate_kalnina_linton_endogenous_diurnal_noise_tsrv(
        &ql_dml::KalninaLintonEndogenousDiurnalNoiseTsrvConfig {
            subsampled_slow_grid_rv: T::from_f64(0.00026) + T::from_f64(0.00004) * x0,
            full_fast_grid_rv: T::from_f64(0.00140) + T::from_f64(0.00010) * x1,
            endogenous_noise_correlation: T::from_f64(-0.21) - T::from_f64(0.03) * x2,
            diurnal_noise_variance: T::from_f64(0.000016) + T::from_f64(0.000004) * x3,
            sample_size_n: T::from_f64(4600.0) + T::from_f64(200.0) * x0,
            subgrid_exponent_delta: T::from_f64(0.71) + T::from_f64(0.02) * x1,
        },
    );

    let blb = ql_models::evaluate_belo_lin_bazdresch_labor_hiring_investment_sdf(
        &ql_models::BeloLinBazdreschLaborHiringInvestmentSdfConfig {
            net_labor_hiring_rate: T::from_f64(0.075) + T::from_f64(0.015) * x0,
            capital_investment_rate: T::from_f64(0.115) + T::from_f64(0.015) * x1,
            labor_adjustment_convexity: T::from_f64(2.7) + T::from_f64(0.3) * x2,
            capital_adjustment_convexity: T::from_f64(3.3) + T::from_f64(0.3) * x3,
            labor_operating_leverage: T::from_f64(0.43) + T::from_f64(0.05) * x0,
            productivity_risk_price: T::from_f64(0.092) + T::from_f64(0.010) * x1,
        },
    );

    (cem.ten_year_subjective_rate_expectation + cem.ten_year_survey_term_premium)
        + cdl.macro_kernel_mbs_price * T::from_f64(0.01)
        + bcdgh.five_year_post_contagion_cds_spread_bps * T::from_f64(0.01)
        + bj.gmm_spanning_rejection_j_stat * T::from_f64(0.01)
        + bhh.incentive_compatible_margin_threshold * T::from_f64(0.01)
        + kly.current_v_shaped_futures_volatility
        + jt.feer_conditioned_sharpe_ratio * T::from_f64(0.1)
        + gob.uncorrected_euler_price * T::from_f64(0.1)
        + bl_tc.ignoring_predictability_utility_cost_bps * T::from_f64(0.01)
        + fh.foster_hart_critical_wealth_riskiness * T::from_f64(0.01)
        + kl.kalnina_linton_robust_tsrv * T::from_f64(100.0)
        + (blb.expected_equity_return + blb.low_minus_high_hiring_return_spread)
}

def_dual4_benchmark! { benchmark_crump_eusepi_moench_survey_term_structure_chernov_dunn_longstaff_macro_prepayment_mbs_benzoni_collin_dufresne_goldstein_helwege_fragile_beliefs_buraschi_jackwerth_option_smile_spanning_biais_heider_hoerova_margin_incentive_xva_kogan_livdan_yaron_investment_constraint_oil_jorda_taylor_feer_conditioned_fx_carry_gobet_killed_diffusion_barrier_bias_balduzzi_lynch_predictability_transaction_cost_foster_hart_operational_no_bankruptcy_riskiness_kalnina_linton_endogenous_diurnal_noise_tsrv_belo_lin_bazdresch_labor_hiring_sdf => "95_crump_eusepi_moench_survey_term_structure_chernov_dunn_longstaff_macro_prepayment_mbs_benzoni_collin_dufresne_goldstein_helwege_fragile_beliefs_buraschi_jackwerth_option_smile_spanning_biais_heider_hoerova_margin_incentive_xva_kogan_livdan_yaron_investment_constraint_oil_jorda_taylor_feer_conditioned_fx_carry_gobet_killed_diffusion_barrier_bias_balduzzi_lynch_predictability_transaction_cost_foster_hart_operational_no_bankruptcy_riskiness_kalnina_linton_endogenous_diurnal_noise_tsrv_belo_lin_bazdresch_labor_hiring_sdf", "CEM-Survey-Term-Structure / CDL-Macro-Prepayment-MBS / BCDGH-Fragile-Beliefs-Credit / Buraschi-Jackwerth-Smile-Spanning / BHH-Margin-Incentive-XVA / KLY-Investment-Constraint-Oil / Jorda-Taylor-FEER-FX-Carry / Gobet-Killed-Diffusion-Barrier / Balduzzi-Lynch-Predictability-TC / Foster-Hart-Operational-Riskiness / Kalnina-Linton-Endogenous-TSRV / BLB-Labor-Hiring-Q-SDF AD", 1e-3, crump_eusepi_moench_survey_term_structure_chernov_dunn_longstaff_macro_prepayment_mbs_benzoni_collin_dufresne_goldstein_helwege_fragile_beliefs_buraschi_jackwerth_option_smile_spanning_biais_heider_hoerova_margin_incentive_xva_kogan_livdan_yaron_investment_constraint_oil_jorda_taylor_feer_conditioned_fx_carry_gobet_killed_diffusion_barrier_bias_balduzzi_lynch_predictability_transaction_cost_foster_hart_operational_no_bankruptcy_riskiness_kalnina_linton_endogenous_diurnal_noise_tsrv_belo_lin_bazdresch_labor_hiring_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline]
pub fn abrahams_adrian_crump_moench_yu_real_nominal_yield_stein_backdoor_equity_convertible_mortensen_correlated_affine_cdo_feunou_jahan_parvar_okou_downside_vrp_arora_gandhi_longstaff_dealer_cds_xva_ready_oil_demand_supply_futures_hassan_mano_multi_currency_forward_carry_windcliff_forsyth_vetzal_jump_cliquet_demiguel_martin_utrera_nogales_uppal_netting_foucault_hombert_rosu_news_speed_andersen_bollerslev_meddahi_rv_forecast_ai_croce_li_intangible_capital_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let aacmy =
        ql_curves::evaluate_abrahams_adrian_crump_moench_yu_real_nominal_yield_decomposition(
            &ql_curves::AbrahamsAdrianCrumpMoenchYuRealNominalConfig {
                ten_year_nominal_yield: T::from_f64(0.041) + T::from_f64(0.004) * x0,
                ten_year_observed_tips_yield: T::from_f64(0.018) + T::from_f64(0.002) * x1,
                tips_illiquidity_factor: T::from_f64(0.0042) + T::from_f64(0.0008) * x2,
                long_run_inflation_anchor: T::from_f64(0.021) + T::from_f64(0.002) * x3,
                cyclical_inflation_gap: T::from_f64(0.0035) + T::from_f64(0.0010) * x0,
                inflation_risk_premium_loading: T::from_f64(0.0032) + T::from_f64(0.0006) * x1,
            },
        );

    let stein = ql_fixed_income::evaluate_stein_backdoor_equity_convertible_call_policy(
        &ql_fixed_income::SteinBackdoorEquityConvertibleConfig {
            face_value: T::from_f64(100.0) + T::from_f64(2.0) * x0,
            conversion_ratio: T::from_f64(1.04) + T::from_f64(0.04) * x1,
            initial_stock_price: T::from_f64(93.0) + T::from_f64(3.0) * x2,
            seo_adverse_selection_discount: T::from_f64(12.0) + T::from_f64(1.5) * x3,
            financial_distress_cost: T::from_f64(17.5) + T::from_f64(2.0) * x0,
            downgrade_state_probability: T::from_f64(0.24) + T::from_f64(0.03) * x1,
        },
    );

    let mort = ql_credit::evaluate_mortensen_correlated_affine_intensity_cdo(
        &ql_credit::MortensenCorrelatedAffineIntensityCdoConfig {
            systemic_intensity_level: T::from_f64(0.011) + T::from_f64(0.002) * x0,
            idiosyncratic_intensity_level: T::from_f64(0.0095) + T::from_f64(0.0015) * x1,
            systemic_factor_loading: T::from_f64(0.82) + T::from_f64(0.06) * x2,
            systemic_jump_arrival_rate: T::from_f64(0.24) + T::from_f64(0.04) * x3,
            systemic_jump_mean_size: T::from_f64(0.019) + T::from_f64(0.003) * x0,
            loss_given_default: T::from_f64(0.58) + T::from_f64(0.04) * x1,
        },
    );

    let fjpo = ql_vol::evaluate_feunou_jahan_parvar_okou_downside_variance_risk_premium(
        &ql_vol::FeunouJahanParvarOkouDownsideVrpConfig {
            risk_neutral_downside_variance: T::from_f64(0.025) + T::from_f64(0.004) * x0,
            risk_neutral_upside_variance: T::from_f64(0.011) + T::from_f64(0.002) * x1,
            physical_expected_downside_semivariance: T::from_f64(0.013) + T::from_f64(0.002) * x2,
            physical_expected_upside_semivariance: T::from_f64(0.0115) + T::from_f64(0.0015) * x3,
            downside_vrp_return_loading: T::from_f64(2.75) + T::from_f64(0.30) * x0,
        },
    );

    let agl = ql_xva::evaluate_arora_gandhi_longstaff_dealer_counterparty_cds_xva(
        &ql_xva::AroraGandhiLongstaffDealerCdsXvaConfig {
            reference_risk_free_cds_spread_bps: T::from_f64(160.0) + T::from_f64(15.0) * x0,
            dealer_credit_spread_bps: T::from_f64(175.0) + T::from_f64(20.0) * x1,
            csa_collateralization_fraction: T::from_f64(0.82) + T::from_f64(0.04) * x2,
            dealer_reference_wwr_correlation: T::from_f64(0.28) + T::from_f64(0.05) * x3,
            margin_period_of_risk_years: T::from_f64(0.038) + T::from_f64(0.006) * x0,
        },
    );

    let rdy = ql_commodities::evaluate_ready_oil_demand_supply_futures_decomposition(
        &ql_commodities::ReadyOilDemandSupplyFuturesConfig {
            total_oil_futures_innovation: T::from_f64(0.042) + T::from_f64(0.008) * x0,
            oil_producer_equity_return: T::from_f64(0.036) + T::from_f64(0.006) * x1,
            vix_discount_rate_innovation: T::from_f64(-0.014) - T::from_f64(0.004) * x2,
            demand_producer_loading: T::from_f64(0.80) + T::from_f64(0.05) * x3,
            vix_uncertainty_loading: T::from_f64(-0.44) - T::from_f64(0.04) * x0,
        },
    );

    let hm = ql_fx::evaluate_hassan_mano_multi_currency_forward_carry_decomposition(
        &ql_fx::HassanManoMultiCurrencyForwardCarryConfig {
            static_forward_premium_variance: T::from_f64(0.0017) + T::from_f64(0.0003) * x0,
            dynamic_dollar_forward_variance: T::from_f64(0.00048) + T::from_f64(0.00008) * x1,
            dynamic_cross_currency_variance: T::from_f64(0.00038) + T::from_f64(0.00006) * x2,
            static_carry_return_elasticity: T::from_f64(0.70) + T::from_f64(0.05) * x3,
            dynamic_forward_anomaly_elasticity: T::from_f64(1.45) + T::from_f64(0.10) * x0,
            dynamic_dollar_return_elasticity: T::from_f64(1.80) + T::from_f64(0.12) * x1,
        },
    );

    let wfv = ql_exotics::evaluate_windcliff_forsyth_vetzal_jump_diffusion_cliquet(
        &ql_exotics::WindcliffForsythVetzalJumpCliquetConfig {
            notional_principal: T::from_f64(100.0) + T::from_f64(2.0) * x0,
            local_cap_rate: T::from_f64(0.078) + T::from_f64(0.006) * x1,
            local_floor_rate: T::from_f64(-0.038) - T::from_f64(0.004) * x2,
            global_floor_rate: T::from_f64(0.058) + T::from_f64(0.005) * x3,
            diffusive_volatility: T::from_f64(0.155) + T::from_f64(0.015) * x0,
            jump_arrival_intensity: T::from_f64(0.42) + T::from_f64(0.06) * x1,
            downward_jump_mean: T::from_f64(0.088) + T::from_f64(0.010) * x2,
        },
    );

    let dmnu = ql_portfolio::evaluate_demiguel_martin_utrera_nogales_uppal_characteristic_netting(
        &ql_portfolio::DeMiguelMartinUtreraNogalesUppalNettingConfig {
            active_characteristic_count: T::from_f64(11.0) + T::from_f64(2.0) * x0,
            trade_turnover_correlation: T::from_f64(-0.04) - T::from_f64(0.02) * x1,
            standalone_characteristic_turnover: T::from_f64(0.62) + T::from_f64(0.06) * x2,
            proportional_transaction_cost: T::from_f64(0.0042) + T::from_f64(0.0006) * x3,
            gross_characteristic_premium: T::from_f64(0.082) + T::from_f64(0.008) * x0,
            relative_risk_aversion: T::from_f64(3.4) + T::from_f64(0.3) * x1,
        },
    );

    let fhr = ql_portfolio::evaluate_foucault_hombert_rosu_news_speed_execution(
        &ql_portfolio::FoucaultHombertRosuNewsSpeedConfig {
            news_innovation_variance: T::from_f64(0.015) + T::from_f64(0.003) * x0,
            fundamental_residual_variance: T::from_f64(0.027) + T::from_f64(0.004) * x1,
            noise_trading_variance: T::from_f64(0.044) + T::from_f64(0.005) * x2,
            fundamental_decay_rate: T::from_f64(0.28) + T::from_f64(0.04) * x3,
            latency_advantage_factor: T::from_f64(0.82) + T::from_f64(0.06) * x0,
        },
    );

    let abm = ql_dml::evaluate_andersen_bollerslev_meddahi_rv_forecast_error_correction(
        &ql_dml::AndersenBollerslevMeddahiRvForecastConfig {
            raw_mincer_zarnowitz_r_squared: T::from_f64(0.36) + T::from_f64(0.04) * x0,
            realized_variance_sample_variance: T::from_f64(0.00040) + T::from_f64(0.00004) * x1,
            mean_integrated_quarticity: T::from_f64(0.0045) + T::from_f64(0.0005) * x2,
            sampling_interval_delta: T::from_f64(0.0120) + T::from_f64(0.0015) * x3,
            mincer_zarnowitz_slope: T::from_f64(0.93) + T::from_f64(0.02) * x0,
        },
    );

    let acl = ql_models::evaluate_ai_croce_li_intangible_capital_growth_option_sdf(
        &ql_models::AiCroceLiIntangibleCapitalSdfConfig {
            tangible_assets_in_place_share: T::from_f64(0.60) + T::from_f64(0.05) * x0,
            long_run_productivity_volatility: T::from_f64(0.034) + T::from_f64(0.004) * x1,
            long_run_risk_market_price: T::from_f64(0.40) + T::from_f64(0.05) * x2,
            tangible_adjustment_convexity: T::from_f64(3.5) + T::from_f64(0.4) * x3,
            intangible_growth_option_hedge_elasticity: T::from_f64(0.52) + T::from_f64(0.06) * x0,
            short_run_productivity_risk_price: T::from_f64(0.082) + T::from_f64(0.010) * x1,
        },
    );

    (aacmy.liquidity_corrected_ten_year_breakeven + aacmy.ten_year_expected_inflation)
        + stein.callable_convertible_fair_value * T::from_f64(0.01)
        + mort.mezzanine_tranche_spread_bps * T::from_f64(0.01)
        + fjpo.downside_variance_risk_premium * T::from_f64(10.0)
        + agl.transacted_cds_spread_bps * T::from_f64(0.01)
        + rdy.predicted_stock_market_response * T::from_f64(10.0)
        + hm.decomposed_portfolio_returns[3]
        + wfv.jump_diffusion_cliquet_price * T::from_f64(0.1)
        + dmnu.netted_certainty_equivalent_utility * T::from_f64(10.0)
        + fhr.fast_equilibrium_kyle_lambda
        + abm.corrected_latent_iv_r_squared
        + (acl.value_firm_expected_excess_return + acl.value_minus_growth_risk_premium)
}

def_dual4_benchmark! { benchmark_abrahams_adrian_crump_moench_yu_real_nominal_yield_stein_backdoor_equity_convertible_mortensen_correlated_affine_cdo_feunou_jahan_parvar_okou_downside_vrp_arora_gandhi_longstaff_dealer_cds_xva_ready_oil_demand_supply_futures_hassan_mano_multi_currency_forward_carry_windcliff_forsyth_vetzal_jump_cliquet_demiguel_martin_utrera_nogales_uppal_netting_foucault_hombert_rosu_news_speed_andersen_bollerslev_meddahi_rv_forecast_ai_croce_li_intangible_capital_sdf => "96_abrahams_adrian_crump_moench_yu_real_nominal_yield_stein_backdoor_equity_convertible_mortensen_correlated_affine_cdo_feunou_jahan_parvar_okou_downside_vrp_arora_gandhi_longstaff_dealer_cds_xva_ready_oil_demand_supply_futures_hassan_mano_multi_currency_forward_carry_windcliff_forsyth_vetzal_jump_cliquet_demiguel_martin_utrera_nogales_uppal_netting_foucault_hombert_rosu_news_speed_andersen_bollerslev_meddahi_rv_forecast_ai_croce_li_intangible_capital_sdf", "AACMY-Real-Nominal-Yield / Stein-Backdoor-Convertible / Mortensen-Affine-CDO / FJPO-Downside-VRP / AGL-Dealer-CDS-XVA / Ready-Oil-Demand-Supply / Hassan-Mano-Multi-Currency-Carry / WFV-Jump-Cliquet / DMNU-Characteristic-Netting / FHR-News-Speed-Execution / ABM-RV-Forecast-Correction / ACL-Intangible-Capital-SDF AD", 1e-3, abrahams_adrian_crump_moench_yu_real_nominal_yield_stein_backdoor_equity_convertible_mortensen_correlated_affine_cdo_feunou_jahan_parvar_okou_downside_vrp_arora_gandhi_longstaff_dealer_cds_xva_ready_oil_demand_supply_futures_hassan_mano_multi_currency_forward_carry_windcliff_forsyth_vetzal_jump_cliquet_demiguel_martin_utrera_nogales_uppal_netting_foucault_hombert_rosu_news_speed_andersen_bollerslev_meddahi_rv_forecast_ai_croce_li_intangible_capital_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline]
pub fn bansal_shaliastovich_bond_uncertainty_kang_pflueger_corporate_inflation_oehmke_zawadowski_cds_anatomy_garleanu_pedersen_poteshman_demand_option_brigo_chourdakis_cds_vol_wwr_cva_gospodinov_ng_convenience_yield_inflation_lustig_stathopoulos_verdelhan_term_fx_carry_geman_yor_double_barrier_laplace_stambaugh_predictive_regression_allocation_natarajan_pachamanova_sim_asymmetric_var_ait_sahalia_fan_xiu_qmle_covariance_eisfeldt_papanikolaou_org_capital_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let bs = ql_curves::evaluate_bansal_shaliastovich_bond_inflation_uncertainty_premia(
        &ql_curves::BansalShaliastovichBondUncertaintyConfig {
            real_growth_uncertainty_vol: T::from_f64(0.013) + T::from_f64(0.002) * x0,
            inflation_uncertainty_vol: T::from_f64(0.017) + T::from_f64(0.003) * x1,
            inflation_real_growth_loading: T::from_f64(0.42) + T::from_f64(0.06) * x2,
            relative_risk_aversion: T::from_f64(8.0) + T::from_f64(0.8) * x3,
            elasticity_of_intertemporal_substitution: T::from_f64(1.45) + T::from_f64(0.10) * x0,
        },
    );

    let kp = ql_fixed_income::evaluate_kang_pflueger_corporate_bond_inflation_risk(
        &ql_fixed_income::KangPfluegerCorporateInflationRiskConfig {
            baseline_real_credit_spread_bps: T::from_f64(92.0) + T::from_f64(8.0) * x0,
            inflation_volatility: T::from_f64(0.023) + T::from_f64(0.003) * x1,
            stock_inflation_correlation: T::from_f64(-0.30) - T::from_f64(0.05) * x2,
            firm_leverage_ratio: T::from_f64(0.42) + T::from_f64(0.04) * x3,
            real_asset_volatility: T::from_f64(0.21) + T::from_f64(0.02) * x0,
        },
    );

    let oz = ql_credit::evaluate_oehmke_zawadowski_cds_market_standardization_basis(
        &ql_credit::OehmkeZawadowskiCdsAnatomyConfig {
            underlying_bond_issue_count: T::from_f64(13.0) + T::from_f64(2.0) * x0,
            default_belief_disagreement_bps: T::from_f64(42.0) + T::from_f64(6.0) * x1,
            baseline_bond_illiquidity_bps: T::from_f64(30.0) + T::from_f64(4.0) * x2,
            standardized_cds_transaction_cost_bps: T::from_f64(8.0) + T::from_f64(1.0) * x3,
            arbitrageur_funding_cost_bps: T::from_f64(26.0) + T::from_f64(4.0) * x0,
        },
    );

    let gpp = ql_vol::evaluate_garleanu_pedersen_poteshman_demand_based_option_skew(
        &ql_vol::GarleanuPedersenPoteshmanDemandOptionConfig {
            fundamental_underlying_volatility: T::from_f64(0.16) + T::from_f64(0.02) * x0,
            end_user_net_put_demand: T::from_f64(1.38) + T::from_f64(0.20) * x1,
            dealer_inventory_risk_aversion: T::from_f64(0.52) + T::from_f64(0.08) * x2,
            unhedgeable_gamma_jump_variance: T::from_f64(0.030) + T::from_f64(0.005) * x3,
            maturity_years: T::from_f64(0.24) + T::from_f64(0.04) * x0,
        },
    );

    let bc = ql_xva::evaluate_brigo_chourdakis_cds_spread_vol_wwr_cva(
        &ql_xva::BrigoChourdakisCdsVolWwrCvaConfig {
            reference_initial_hazard_rate: T::from_f64(0.021) + T::from_f64(0.003) * x0,
            counterparty_initial_hazard_rate: T::from_f64(0.015) + T::from_f64(0.002) * x1,
            reference_spread_volatility: T::from_f64(0.33) + T::from_f64(0.05) * x2,
            survival_copula_correlation: T::from_f64(0.40) + T::from_f64(0.06) * x3,
            counterparty_loss_given_default: T::from_f64(0.58) + T::from_f64(0.04) * x0,
        },
    );

    let gn = ql_commodities::evaluate_gospodinov_ng_convenience_yield_inflation_predictor(
        &ql_commodities::GospodinovNgConvenienceYieldInflationConfig {
            convenience_yield_pc1_level: T::from_f64(0.030) + T::from_f64(0.005) * x0,
            convenience_yield_pc2_slope: T::from_f64(0.014) + T::from_f64(0.003) * x1,
            lagged_headline_inflation: T::from_f64(0.023) + T::from_f64(0.003) * x2,
            macro_output_gap: T::from_f64(0.007) + T::from_f64(0.002) * x3,
            convenience_yield_inflation_loading: T::from_f64(0.26) + T::from_f64(0.04) * x0,
        },
    );

    let lsv = ql_fx::evaluate_lustig_stathopoulos_verdelhan_term_structure_fx_carry(
        &ql_fx::LustigStathopoulosVerdelhanTermCarryConfig {
            short_horizon_fx_carry_premium: T::from_f64(0.046) + T::from_f64(0.006) * x0,
            funding_currency_bond_term_premium: T::from_f64(0.023) + T::from_f64(0.003) * x1,
            investment_currency_bond_term_premium: T::from_f64(-0.011) - T::from_f64(0.002) * x2,
            country_factor_mean_reversion: T::from_f64(0.26) + T::from_f64(0.04) * x3,
            permanent_sdf_component_share: T::from_f64(0.75) + T::from_f64(0.05) * x0,
        },
    );

    let gy = ql_exotics::evaluate_geman_yor_double_barrier_probabilistic_laplace(
        &ql_exotics::GemanYorDoubleBarrierLaplaceConfig {
            spot_price: T::from_f64(99.0) + T::from_f64(2.0) * x0,
            lower_knockout_barrier: T::from_f64(81.0) + T::from_f64(2.0) * x1,
            upper_knockout_barrier: T::from_f64(121.0) + T::from_f64(2.0) * x2,
            strike_price: T::from_f64(97.0) + T::from_f64(2.0) * x3,
            volatility: T::from_f64(0.19) + T::from_f64(0.02) * x0,
            risk_free_rate: T::from_f64(0.038) + T::from_f64(0.004) * x1,
            maturity_years: T::from_f64(0.48) + T::from_f64(0.05) * x2,
        },
    );

    let stamb = ql_portfolio::evaluate_stambaugh_predictive_regression_bayesian_allocation(
        &ql_portfolio::StambaughPredictiveRegressionAllocationConfig {
            ols_predictive_slope: T::from_f64(0.036) + T::from_f64(0.005) * x0,
            predictor_persistence_rho: T::from_f64(0.92) + T::from_f64(0.02) * x1,
            return_predictor_innovation_cov: T::from_f64(-0.0017) - T::from_f64(0.0003) * x2,
            predictor_innovation_variance: T::from_f64(0.00085) + T::from_f64(0.00010) * x3,
            sample_size_observations: T::from_f64(230.0) + T::from_f64(20.0) * x0,
            relative_risk_aversion: T::from_f64(3.8) + T::from_f64(0.4) * x1,
        },
    );

    let nps = ql_portfolio::evaluate_natarajan_pachamanova_sim_asymmetric_robust_var(
        &ql_portfolio::NatarajanPachamanovaSimAsymmetricVarConfig {
            expected_portfolio_return: T::from_f64(0.011) + T::from_f64(0.002) * x0,
            backward_downside_deviation: T::from_f64(0.066) + T::from_f64(0.006) * x1,
            forward_upside_deviation: T::from_f64(0.043) + T::from_f64(0.004) * x2,
            tail_probability_epsilon: T::from_f64(0.048) + T::from_f64(0.004) * x3,
            downside_correlation_concentration: T::from_f64(0.52) + T::from_f64(0.06) * x0,
        },
    );

    let afx = ql_dml::evaluate_ait_sahalia_fan_xiu_hayashi_yoshida_qmle_covariance(
        &ql_dml::AitSahaliaFanXiuSynchronizedQmleCovConfig {
            polarized_plus_portfolio_qmle_iv: T::from_f64(0.00070) + T::from_f64(0.00006) * x0,
            polarized_minus_portfolio_qmle_iv: T::from_f64(0.00023) + T::from_f64(0.00003) * x1,
            asset_one_qmle_variance: T::from_f64(0.00024) + T::from_f64(0.00003) * x2,
            asset_two_qmle_variance: T::from_f64(0.00022) + T::from_f64(0.00003) * x3,
            asynchronous_interarrival_seconds: T::from_f64(4.2) + T::from_f64(0.5) * x0,
            microstructure_noise_variance: T::from_f64(0.000016) + T::from_f64(0.000004) * x1,
        },
    );

    let ep_org = ql_models::evaluate_eisfeldt_papanikolaou_organization_capital_sdf(
        &ql_models::EisfeldtPapanikolaouOrgCapitalSdfConfig {
            organization_to_physical_capital_ratio: T::from_f64(0.70) + T::from_f64(0.08) * x0,
            key_talent_outside_option_sensitivity: T::from_f64(0.62) + T::from_f64(0.06) * x1,
            frontier_technology_shock_volatility: T::from_f64(0.135) + T::from_f64(0.015) * x2,
            frontier_shock_risk_price: T::from_f64(0.36) + T::from_f64(0.04) * x3,
            aggregate_productivity_risk_price: T::from_f64(0.052) + T::from_f64(0.006) * x0,
        },
    );

    (bs.ten_year_nominal_bond_risk_premium + bs.inflation_uncertainty_premium_share)
        + kp.equilibrium_nominal_credit_spread_bps * T::from_f64(0.01)
        + oz.total_net_cds_to_debt_pct * T::from_f64(0.1)
        + gpp.equilibrium_atm_implied_volatility
        + bc.wrong_way_stochastic_vol_cva_bps * T::from_f64(0.01)
        + gn.augmented_one_year_inflation_forecast * T::from_f64(10.0)
        + lsv.short_minus_long_carry_slope * T::from_f64(10.0)
        + gy.double_barrier_knockout_call_price * T::from_f64(0.1)
        + stamb.bayesian_posterior_equity_weight
        + nps.asymmetric_robust_var
        + afx.qmle_synchronized_correlation
        + (ep_org.high_org_capital_expected_return + ep_org.omk_organization_capital_spread)
}

def_dual4_benchmark! { benchmark_bansal_shaliastovich_bond_uncertainty_kang_pflueger_corporate_inflation_oehmke_zawadowski_cds_anatomy_garleanu_pedersen_poteshman_demand_option_brigo_chourdakis_cds_vol_wwr_cva_gospodinov_ng_convenience_yield_inflation_lustig_stathopoulos_verdelhan_term_fx_carry_geman_yor_double_barrier_laplace_stambaugh_predictive_regression_allocation_natarajan_pachamanova_sim_asymmetric_var_ait_sahalia_fan_xiu_qmle_covariance_eisfeldt_papanikolaou_org_capital_sdf => "97_bansal_shaliastovich_bond_uncertainty_kang_pflueger_corporate_inflation_oehmke_zawadowski_cds_anatomy_garleanu_pedersen_poteshman_demand_option_brigo_chourdakis_cds_vol_wwr_cva_gospodinov_ng_convenience_yield_inflation_lustig_stathopoulos_verdelhan_term_fx_carry_geman_yor_double_barrier_laplace_stambaugh_predictive_regression_allocation_natarajan_pachamanova_sim_asymmetric_var_ait_sahalia_fan_xiu_qmle_covariance_eisfeldt_papanikolaou_org_capital_sdf", "Bansal-Shaliastovich-Bond-Uncertainty / Kang-Pflueger-Corporate-Inflation / Oehmke-Zawadowski-CDS-Anatomy / GPP-Demand-Option-Skew / Brigo-Chourdakis-CDS-Vol-WWR / Gospodinov-Ng-CY-Inflation / LSV-Term-FX-Carry / Geman-Yor-Double-Barrier / Stambaugh-Predictive-Allocation / NPS-Asymmetric-Robust-VaR / AFX-QMLE-Covariance / Eisfeldt-Papanikolaou-Org-Capital-SDF AD", 1e-3, bansal_shaliastovich_bond_uncertainty_kang_pflueger_corporate_inflation_oehmke_zawadowski_cds_anatomy_garleanu_pedersen_poteshman_demand_option_brigo_chourdakis_cds_vol_wwr_cva_gospodinov_ng_convenience_yield_inflation_lustig_stathopoulos_verdelhan_term_fx_carry_geman_yor_double_barrier_laplace_stambaugh_predictive_regression_allocation_natarajan_pachamanova_sim_asymmetric_var_ait_sahalia_fan_xiu_qmle_covariance_eisfeldt_papanikolaou_org_capital_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline]
pub fn boenkost_schmidt_xccy_basis_ammann_kind_wilde_convertible_andersen_sidenius_basu_recursive_cdo_bekaert_hoerova_vix_variance_premium_pallavicini_perini_brigo_funding_xva_geman_ohana_scarcity_volatility_evans_lyons_fx_order_flow_carr_ellis_gupta_static_barrier_asness_frazzini_pedersen_qmj_cont_kukanov_stoikov_obi_impact_todorov_tauchen_activity_signature_lin_palazzo_yang_capital_age_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let bs_xccy = ql_curves::evaluate_boenkost_schmidt_cross_currency_basis_discounting(
        &ql_curves::BoenkostSchmidtCrossCurrencyBasisConfig {
            domestic_ois_rate: T::from_f64(0.044) + T::from_f64(0.004) * x0,
            foreign_ois_rate: T::from_f64(0.027) + T::from_f64(0.003) * x1,
            domestic_ibor_ois_spread: T::from_f64(0.0017) + T::from_f64(0.0003) * x2,
            foreign_ibor_ois_spread: T::from_f64(0.0025) + T::from_f64(0.0004) * x3,
            cross_currency_basis_spread: T::from_f64(-0.0030) - T::from_f64(0.0005) * x0,
            fx_rate_covariance_adjustment: T::from_f64(0.0006) + T::from_f64(0.0001) * x1,
        },
    );

    let akw = ql_fixed_income::evaluate_ammann_kind_wilde_convertible_decomposition(
        &ql_fixed_income::AmmannKindWildeConvertibleConfig {
            conversion_parity_pct: T::from_f64(95.0) + T::from_f64(4.0) * x0,
            risk_free_rate: T::from_f64(0.034) + T::from_f64(0.004) * x1,
            credit_spread: T::from_f64(0.021) + T::from_f64(0.003) * x2,
            equity_volatility: T::from_f64(0.28) + T::from_f64(0.03) * x3,
            call_trigger_pct: T::from_f64(130.0) + T::from_f64(3.0) * x0,
            observed_market_price_pct: T::from_f64(102.0) + T::from_f64(1.5) * x1,
        },
    );

    let asb = ql_credit::evaluate_andersen_sidenius_basu_recursive_cdo(
        &ql_credit::AndersenSideniusBasuCdoConfig {
            portfolio_hazard_rate: T::from_f64(0.015) + T::from_f64(0.002) * x0,
            systemic_factor_loading: T::from_f64(0.46) + T::from_f64(0.04) * x1,
            baseline_lgd: T::from_f64(0.58) + T::from_f64(0.04) * x2,
            downturn_lgd_sensitivity: T::from_f64(0.42) + T::from_f64(0.05) * x3,
            mezzanine_detachment: T::from_f64(0.07) + T::from_f64(0.005) * x0,
        },
    );

    let bh = ql_vol::evaluate_bekaert_hoerova_vix_variance_premium_decomposition(
        &ql_vol::BekaertHoerovaVixDecompositionConfig {
            vix_squared: T::from_f64(0.042) + T::from_f64(0.005) * x0,
            continuous_realized_variance: T::from_f64(0.021) + T::from_f64(0.003) * x1,
            jump_variation_component: T::from_f64(0.005) + T::from_f64(0.001) * x2,
            downside_leverage_semivariance: T::from_f64(0.013) + T::from_f64(0.002) * x3,
            vrp_return_loading: T::from_f64(1.80) + T::from_f64(0.20) * x0,
        },
    );

    let ppb = ql_xva::evaluate_pallavicini_perini_brigo_nonlinear_funding_collateral_xva(
        &ql_xva::PallaviciniPeriniBrigoFundingConfig {
            collateralization_fraction: T::from_f64(0.62) + T::from_f64(0.05) * x0,
            csa_remuneration_spread: T::from_f64(0.0012) + T::from_f64(0.0003) * x1,
            treasury_borrowing_spread: T::from_f64(0.0082) + T::from_f64(0.0010) * x2,
            counterparty_credit_spread: T::from_f64(0.0135) + T::from_f64(0.0020) * x3,
            rehypothecation_fraction: T::from_f64(0.78) + T::from_f64(0.04) * x0,
        },
    );

    let go = ql_commodities::evaluate_geman_ohana_scarcity_inventory_volatility(
        &ql_commodities::GemanOhanaScarcityVolatilityConfig {
            normalized_inventory: T::from_f64(0.78) + T::from_f64(0.04) * x0,
            scarcity_threshold_inventory: T::from_f64(0.95) + T::from_f64(0.04) * x1,
            baseline_spot_volatility: T::from_f64(0.23) + T::from_f64(0.03) * x2,
            scarcity_volatility_amplification: T::from_f64(0.52) + T::from_f64(0.06) * x3,
            forward_mean_reversion_speed: T::from_f64(0.40) + T::from_f64(0.05) * x0,
        },
    );

    let el = ql_fx::evaluate_evans_lyons_fx_order_flow_microstructure(
        &ql_fx::EvansLyonsOrderFlowConfig {
            net_interdealer_order_flow: T::from_f64(1.35) + T::from_f64(0.20) * x0,
            public_interest_differential_change: T::from_f64(0.0012) + T::from_f64(0.0003) * x1,
            portfolio_shift_impact_coeff: T::from_f64(0.0040) + T::from_f64(0.0005) * x2,
            public_risk_absorption_capacity: T::from_f64(0.84) + T::from_f64(0.06) * x3,
            interdealer_hot_potato_shading: T::from_f64(0.0011) + T::from_f64(0.0002) * x0,
        },
    );

    let ceg = ql_exotics::evaluate_carr_ellis_gupta_static_barrier_hedge(
        &ql_exotics::CarrEllisGuptaStaticHedgeConfig {
            spot: T::from_f64(100.0) + T::from_f64(2.5) * x0,
            strike: T::from_f64(102.0) + T::from_f64(2.0) * x1,
            lower_barrier: T::from_f64(85.0) + T::from_f64(1.5) * x2,
            volatility: T::from_f64(0.23) + T::from_f64(0.02) * x3,
            risk_free_rate: T::from_f64(0.034) + T::from_f64(0.004) * x0,
            smile_skew_parameter: T::from_f64(-0.18) - T::from_f64(0.03) * x1,
        },
    );

    let afp = ql_portfolio::evaluate_asness_frazzini_pedersen_quality_minus_junk(
        &ql_portfolio::AsnessFrazziniPedersenQmjConfig {
            profitability_z_score: T::from_f64(1.10) + T::from_f64(0.15) * x0,
            growth_z_score: T::from_f64(0.92) + T::from_f64(0.12) * x1,
            safety_z_score: T::from_f64(1.20) + T::from_f64(0.15) * x2,
            required_return_discount_rate: T::from_f64(0.062) + T::from_f64(0.006) * x3,
            quality_mispricing_attenuation: T::from_f64(0.40) + T::from_f64(0.05) * x0,
        },
    );

    let cks = ql_portfolio::evaluate_cont_kukanov_stoikov_limit_order_book_impact(
        &ql_portfolio::ContKukanovStoikovOrderFlowImbalanceConfig {
            bid_net_order_flow: T::from_f64(410.0) + T::from_f64(35.0) * x0,
            ask_net_order_flow: T::from_f64(135.0) + T::from_f64(15.0) * x1,
            average_queue_depth: T::from_f64(245.0) + T::from_f64(20.0) * x2,
            impact_proportionality_coeff: T::from_f64(0.70) + T::from_f64(0.08) * x3,
            depth_scaling_exponent: T::from_f64(0.95) + T::from_f64(0.04) * x0,
        },
    );

    let tt = ql_dml::evaluate_todorov_tauchen_activity_signature_jump_diffusion(
        &ql_dml::TodorovTauchenActivitySignatureConfig {
            diffusive_volatility: T::from_f64(0.17) + T::from_f64(0.02) * x0,
            jump_activity_scale: T::from_f64(0.042) + T::from_f64(0.006) * x1,
            true_blumenthal_getoor_index: T::from_f64(1.42) + T::from_f64(0.08) * x2,
            two_scale_mesh_ratio: T::from_f64(2.0) + T::from_f64(0.2) * x3,
            evaluation_power_p: T::from_f64(1.45) + T::from_f64(0.10) * x0,
        },
    );

    let lpy = ql_models::evaluate_lin_palazzo_yang_old_capital_mortality_sdf(
        &ql_models::LinPalazzoYangOldCapitalAgeSdfConfig {
            firm_capital_age_years: T::from_f64(11.0) + T::from_f64(1.2) * x0,
            frontier_tech_volatility: T::from_f64(0.15) + T::from_f64(0.02) * x1,
            adoption_fixed_cost: T::from_f64(0.26) + T::from_f64(0.03) * x2,
            old_capital_operating_cost: T::from_f64(0.17) + T::from_f64(0.02) * x3,
            embodied_tech_risk_price: T::from_f64(0.40) + T::from_f64(0.05) * x0,
        },
    );

    bs_xccy.single_vs_dual_curve_npv_wedge_bps * T::from_f64(0.02)
        + akw.theoretical_convertible_price_pct * T::from_f64(0.05)
        + asb.mezzanine_tranche_spread_bps * T::from_f64(0.01)
        + bh.expected_equity_excess_return_bps * T::from_f64(0.01)
        + ppb.total_nonlinear_xva_bps * T::from_f64(0.02)
        + go.scarcity_spot_volatility
        + el.total_exchange_rate_change_bps * T::from_f64(0.02)
        + ceg.static_replication_doc_price * T::from_f64(0.1)
        + afp.qmj_annualized_alpha_bps * T::from_f64(0.01)
        + cks.predicted_mid_price_change_ticks
        + tt.activity_signature_at_p
        + (lpy.firm_expected_excess_return
            + lpy.old_minus_young_capital_spread_bps * T::from_f64(0.001))
}

def_dual4_benchmark! { benchmark_boenkost_schmidt_xccy_basis_ammann_kind_wilde_convertible_andersen_sidenius_basu_recursive_cdo_bekaert_hoerova_vix_variance_premium_pallavicini_perini_brigo_funding_xva_geman_ohana_scarcity_volatility_evans_lyons_fx_order_flow_carr_ellis_gupta_static_barrier_asness_frazzini_pedersen_qmj_cont_kukanov_stoikov_obi_impact_todorov_tauchen_activity_signature_lin_palazzo_yang_capital_age_sdf => "98_boenkost_schmidt_xccy_basis_ammann_kind_wilde_convertible_andersen_sidenius_basu_recursive_cdo_bekaert_hoerova_vix_variance_premium_pallavicini_perini_brigo_funding_xva_geman_ohana_scarcity_volatility_evans_lyons_fx_order_flow_carr_ellis_gupta_static_barrier_asness_frazzini_pedersen_qmj_cont_kukanov_stoikov_obi_impact_todorov_tauchen_activity_signature_lin_palazzo_yang_capital_age_sdf", "Boenkost-Schmidt-XCCY-Basis / Ammann-Kind-Wilde-Convertible / ASB-Recursive-CDO / Bekaert-Hoerova-VIX-VRP / PPB-Nonlinear-Funding-XVA / Geman-Ohana-Scarcity-Vol / Evans-Lyons-FX-Order-Flow / CEG-Static-Barrier-Hedge / AFP-Quality-Minus-Junk / CKS-LOB-OFI-Impact / Todorov-Tauchen-Activity-Signature / Lin-Palazzo-Yang-Capital-Age-SDF AD", 1e-3, boenkost_schmidt_xccy_basis_ammann_kind_wilde_convertible_andersen_sidenius_basu_recursive_cdo_bekaert_hoerova_vix_variance_premium_pallavicini_perini_brigo_funding_xva_geman_ohana_scarcity_volatility_evans_lyons_fx_order_flow_carr_ellis_gupta_static_barrier_asness_frazzini_pedersen_qmj_cont_kukanov_stoikov_obi_impact_todorov_tauchen_activity_signature_lin_palazzo_yang_capital_age_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline]
pub fn fontaine_garcia_bond_liquidity_kitsul_wright_inflation_density_hull_predescu_white_cds_rating_basis_cont_da_fonseca_implied_surface_fujii_takahashi_asymmetric_collateral_cva_bakshi_gao_rossi_commodity_factors_clarida_davis_pedersen_carry_regime_avellaneda_paras_uncertain_volatility_stambaugh_yuan_mispricing_factors_hendershott_jones_menkveld_algo_liquidity_jacod_todorov_bivariate_cojump_croce_kung_nguyen_schmid_fiscal_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let fg = ql_curves::evaluate_fontaine_garcia_bond_liquidity_funding_factor(
        &ql_curves::FontaineGarciaBondLiquidityConfig {
            funding_liquidity_factor: T::from_f64(1.30) + T::from_f64(0.15) * x0,
            bond_age_years: T::from_f64(2.0) + T::from_f64(0.25) * x1,
            repo_specialness_bps: T::from_f64(23.0) + T::from_f64(3.0) * x2,
            intermediary_funding_shadow_cost: T::from_f64(0.52) + T::from_f64(0.06) * x3,
            age_liquidity_decay_rate: T::from_f64(0.82) + T::from_f64(0.08) * x0,
        },
    );

    let kw = ql_fixed_income::evaluate_kitsul_wright_inflation_caps_floors_density(
        &ql_fixed_income::KitsulWrightInflationOptionDensityConfig {
            mean_inflation_expectation: T::from_f64(0.019) + T::from_f64(0.002) * x0,
            atm_inflation_volatility: T::from_f64(0.014) + T::from_f64(0.002) * x1,
            deflation_wing_skew: T::from_f64(0.34) + T::from_f64(0.04) * x2,
            tail_kurtosis_parameter: T::from_f64(0.27) + T::from_f64(0.03) * x3,
            deflation_state_price_aversion: T::from_f64(0.62) + T::from_f64(0.06) * x0,
        },
    );

    let hpw = ql_credit::evaluate_hull_predescu_white_cds_bond_rating_basis(
        &ql_credit::HullPredescuWhiteCdsRatingBasisConfig {
            corporate_bond_yield_bps: T::from_f64(535.0) + T::from_f64(20.0) * x0,
            benchmark_swap_rate_bps: T::from_f64(378.0) + T::from_f64(10.0) * x1,
            swap_treasury_offset_bps: T::from_f64(34.0) + T::from_f64(4.0) * x2,
            negative_watch_signal_intensity: T::from_f64(1.20) + T::from_f64(0.15) * x3,
            ctd_delivery_option_bps: T::from_f64(10.5) + T::from_f64(1.5) * x0,
        },
    );

    let cdf = ql_vol::evaluate_cont_da_fonseca_implied_surface_karhunen_loeve(
        &ql_vol::ContDaFonsecaImpliedSurfaceFactorConfig {
            baseline_atm_volatility: T::from_f64(0.20) + T::from_f64(0.02) * x0,
            level_eigenmode_shock: T::from_f64(0.05) + T::from_f64(0.01) * x1,
            skew_eigenmode_shock: T::from_f64(0.04) + T::from_f64(0.01) * x2,
            convexity_eigenmode_shock: T::from_f64(0.03) + T::from_f64(0.005) * x3,
            eigenmode_mean_reversion: T::from_f64(2.3) + T::from_f64(0.2) * x0,
        },
    );

    let ft = ql_xva::evaluate_fujii_takahashi_asymmetric_collateral_cva(
        &ql_xva::FujiiTakahashiAsymmetricCollateralXvaConfig {
            counterparty_posting_ratio: T::from_f64(0.44) + T::from_f64(0.04) * x0,
            institution_posting_ratio: T::from_f64(0.82) + T::from_f64(0.04) * x1,
            foreign_collateral_basis_spread: T::from_f64(0.0026) + T::from_f64(0.0004) * x2,
            counterparty_hazard_rate: T::from_f64(0.021) + T::from_f64(0.003) * x3,
            institution_hazard_rate: T::from_f64(0.012) + T::from_f64(0.002) * x0,
        },
    );

    let bgr = ql_commodities::evaluate_bakshi_gao_rossi_commodity_cross_section_factors(
        &ql_commodities::BakshiGaoRossiCommodityThreeFactorConfig {
            average_commodity_factor_return: T::from_f64(0.046) + T::from_f64(0.006) * x0,
            carry_slope_factor_return: T::from_f64(0.080) + T::from_f64(0.008) * x1,
            momentum_factor_return: T::from_f64(0.092) + T::from_f64(0.010) * x2,
            contract_carry_beta: T::from_f64(0.86) + T::from_f64(0.08) * x3,
            global_volatility_risk_shock: T::from_f64(0.15) + T::from_f64(0.02) * x0,
        },
    );

    let cdp = ql_fx::evaluate_clarida_davis_pedersen_fx_carry_vol_regime(
        &ql_fx::ClaridaDavisPedersenCarryRegimeConfig {
            interest_rate_differential: T::from_f64(0.044) + T::from_f64(0.005) * x0,
            fx_volatility_level: T::from_f64(0.092) + T::from_f64(0.008) * x1,
            regime_threshold_volatility: T::from_f64(0.135) + T::from_f64(0.010) * x2,
            low_vol_fama_beta: T::from_f64(-0.62) - T::from_f64(0.06) * x3,
            high_vol_unwind_beta: T::from_f64(1.52) + T::from_f64(0.12) * x0,
        },
    );

    let ap = ql_exotics::evaluate_avellaneda_paras_lagrangian_uncertain_volatility(
        &ql_exotics::AvellanedaParasUncertainVolatilityConfig {
            spot: T::from_f64(99.5) + T::from_f64(2.0) * x0,
            min_volatility: T::from_f64(0.15) + T::from_f64(0.02) * x1,
            max_volatility: T::from_f64(0.27) + T::from_f64(0.03) * x2,
            lower_call_strike: T::from_f64(94.5) + T::from_f64(1.5) * x3,
            upper_call_strike: T::from_f64(105.0) + T::from_f64(2.0) * x0,
        },
    );

    let sy = ql_portfolio::evaluate_stambaugh_yuan_cluster_mispricing_allocation(
        &ql_portfolio::StambaughYuanMispricingFactorConfig {
            management_cluster_score: T::from_f64(1.12) + T::from_f64(0.12) * x0,
            performance_cluster_score: T::from_f64(1.22) + T::from_f64(0.14) * x1,
            investor_sentiment_index: T::from_f64(0.60) + T::from_f64(0.08) * x2,
            short_leg_arbitrage_friction: T::from_f64(0.40) + T::from_f64(0.05) * x3,
            risk_aversion: T::from_f64(3.4) + T::from_f64(0.3) * x0,
        },
    );

    let hjm = ql_portfolio::evaluate_hendershott_jones_menkveld_algo_liquidity_spread(
        &ql_portfolio::HendershottJonesMenkveldAlgoLiquidityConfig {
            algorithmic_message_intensity: T::from_f64(2.1) + T::from_f64(0.25) * x0,
            baseline_effective_spread_bps: T::from_f64(9.4) + T::from_f64(0.8) * x1,
            baseline_adverse_selection_bps: T::from_f64(5.6) + T::from_f64(0.6) * x2,
            algo_quote_defense_efficiency: T::from_f64(0.72) + T::from_f64(0.08) * x3,
            inventory_holding_cost_bps: T::from_f64(1.85) + T::from_f64(0.20) * x0,
        },
    );

    let jt = ql_dml::evaluate_jacod_todorov_bivariate_cojump_test(
        &ql_dml::JacodTodorovCojumpTestConfig {
            fine_scale_cross_power_variation: T::from_f64(0.00046) + T::from_f64(0.00005) * x0,
            coarse_scale_cross_power_variation: T::from_f64(0.00054) + T::from_f64(0.00006) * x1,
            continuous_diffusive_cross_quarticity: T::from_f64(0.000085)
                + T::from_f64(0.000010) * x2,
            sampling_scale_ratio_k: T::from_f64(2.0) + T::from_f64(0.2) * x3,
            systemic_cojump_intensity: T::from_f64(0.70) + T::from_f64(0.06) * x0,
        },
    );

    let ckns = ql_models::evaluate_croce_kung_nguyen_schmid_fiscal_uncertainty_sdf(
        &ql_models::CroceKungNguyenSchmidFiscalSdfConfig {
            public_debt_to_gdp: T::from_f64(0.86) + T::from_f64(0.08) * x0,
            distortionary_tax_rate: T::from_f64(0.31) + T::from_f64(0.03) * x1,
            fiscal_smoothing_persistence: T::from_f64(0.82) + T::from_f64(0.03) * x2,
            fiscal_policy_shock_volatility: T::from_f64(0.023) + T::from_f64(0.003) * x3,
            early_resolution_preference_wedge: T::from_f64(8.2) + T::from_f64(0.6) * x0,
        },
    );

    fg.off_the_run_yield_spread_bps * T::from_f64(0.05)
        + kw.risk_neutral_deflation_prob
        + hpw.equilibrium_cds_spread_bps * T::from_f64(0.01)
        + cdf.perturbed_otm_put_volatility
        + ft.total_asymmetric_xva_bps * T::from_f64(0.02)
        + bgr.expected_commodity_excess_return_bps * T::from_f64(0.005)
        + cdp.expected_carry_excess_return_bps * T::from_f64(0.01)
        + ap.bsb_super_replication_ask_price * T::from_f64(0.2)
        + sy.optimal_mispricing_portfolio_weight
        + hjm.effective_half_spread_bps * T::from_f64(0.1)
        + jt.cojump_covariation_share
        + (ckns.fiscal_augmented_equity_premium_bps * T::from_f64(0.01)
            + ckns.long_run_fiscal_risk_amplification)
}

def_dual4_benchmark! { benchmark_fontaine_garcia_bond_liquidity_kitsul_wright_inflation_density_hull_predescu_white_cds_rating_basis_cont_da_fonseca_implied_surface_fujii_takahashi_asymmetric_collateral_cva_bakshi_gao_rossi_commodity_factors_clarida_davis_pedersen_carry_regime_avellaneda_paras_uncertain_volatility_stambaugh_yuan_mispricing_factors_hendershott_jones_menkveld_algo_liquidity_jacod_todorov_bivariate_cojump_croce_kung_nguyen_schmid_fiscal_sdf => "99_fontaine_garcia_bond_liquidity_kitsul_wright_inflation_density_hull_predescu_white_cds_rating_basis_cont_da_fonseca_implied_surface_fujii_takahashi_asymmetric_collateral_cva_bakshi_gao_rossi_commodity_factors_clarida_davis_pedersen_carry_regime_avellaneda_paras_uncertain_volatility_stambaugh_yuan_mispricing_factors_hendershott_jones_menkveld_algo_liquidity_jacod_todorov_bivariate_cojump_croce_kung_nguyen_schmid_fiscal_sdf", "Fontaine-Garcia-Bond-Liquidity / Kitsul-Wright-Inflation-Density / HPW-CDS-Rating-Basis / Cont-da-Fonseca-Implied-Surface / Fujii-Takahashi-Asymmetric-CVA / BGR-Commodity-3Factor / CDP-FX-Carry-Regime / Avellaneda-Paras-BSB-UVM / Stambaugh-Yuan-Mispricing / HJM-Algo-Liquidity-Spread / Jacod-Todorov-Cojump-Test / CKNS-Fiscal-Uncertainty-SDF AD", 1e-3, fontaine_garcia_bond_liquidity_kitsul_wright_inflation_density_hull_predescu_white_cds_rating_basis_cont_da_fonseca_implied_surface_fujii_takahashi_asymmetric_collateral_cva_bakshi_gao_rossi_commodity_factors_clarida_davis_pedersen_carry_regime_avellaneda_paras_uncertain_volatility_stambaugh_yuan_mispricing_factors_hendershott_jones_menkveld_algo_liquidity_jacod_todorov_bivariate_cojump_croce_kung_nguyen_schmid_fiscal_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn hu_pan_wang_treasury_noise_he_milbradt_endogenous_bond_liquidity_cousin_laurent_local_intensity_cdo_gatheral_jaisson_rosenbaum_rough_vol_el_karoui_peng_quenez_bsde_xva_geman_nguyen_soybean_scarcity_bakshi_panayotov_carry_predictability_vecer_tradable_account_asian_clarke_de_silva_thorley_min_variance_brogaard_hendershott_riordan_hft_discovery_christensen_podolskij_vetter_preaveraged_cov_kuehn_simutin_wang_labor_capm_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let hpw = ql_curves::evaluate_hu_pan_wang_treasury_noise_illiquidity_factor(
        &ql_curves::HuPanWangYieldCurveNoiseConfig {
            rmse_fitting_deviation_bps: x0 * 0.3 + 3.2,
            intermediary_leverage_tightness: x1 * 0.15 + 1.35,
            seasoned_issue_age_dispersion: x2 * 0.25 + 2.4,
            repo_haircut_shock_bps: x3 * 2.0 + 18.0,
            noise_beta_sensitivity: x0 * 0.08 + 0.85,
        },
    );

    let hm = ql_fixed_income::evaluate_he_milbradt_endogenous_default_liquidity_spiral(
        &ql_fixed_income::HeMilbradtEndogenousBondLiquidityConfig {
            cash_flow_volatility: x0 * 0.02 + 0.24,
            dealer_bargaining_bid_ask_bps: x1 * 6.0 + 65.0,
            liquidity_shock_arrival_intensity: x2 * 0.05 + 0.45,
            rollover_refinancing_rate: x3 * 0.04 + 0.35,
            distance_to_default_ratio: x0 * 0.03 + 0.42,
        },
    );

    let cl = ql_credit::evaluate_cousin_laurent_local_intensity_cdo_tranche(
        &ql_credit::CousinLaurentLocalIntensityCdoConfig {
            base_portfolio_hazard_rate: x0 * 0.003 + 0.022,
            contagion_convexity_slope: x1 * 0.04 + 0.38,
            attachment_point: x2 * 0.002 + 0.03,
            detachment_point: x3 * 0.005 + 0.07,
            recovery_rate: x0 * 0.02 + 0.40,
        },
    );

    let gjr = ql_vol::evaluate_gatheral_jaisson_rosenbaum_rough_volatility_scaling(
        &ql_vol::GatheralJaissonRosenbaumRoughVolConfig {
            hurst_exponent: x0 * 0.015 + 0.12,
            vol_of_vol_nu: x1 * 0.03 + 0.32,
            spot_instantaneous_vol: x2 * 0.02 + 0.18,
            spot_vol_correlation_rho: x3 * 0.05 - 0.72,
            time_to_maturity: x0 * 0.03 + 0.25,
        },
    );

    let ekpq = ql_xva::evaluate_el_karoui_peng_quenez_asymmetric_rate_bsde_xva(
        &ql_xva::ElKarouiPengQuenezNonlinearBsdeFundingConfig {
            uncollateralized_borrowing_rate: x0 * 0.004 + 0.048,
            lending_placement_rate: x1 * 0.002 + 0.032,
            net_cash_account_balance: x2 * -0.08 - 0.65,
            hedging_portfolio_volatility_z: x3 * 0.03 + 0.22,
            ambiguity_aversion_kappa: x0 * 0.03 + 0.28,
        },
    );

    let gn = ql_commodities::evaluate_geman_nguyen_scarcity_forward_curve_dynamics(
        &ql_commodities::GemanNguyenInventoryForwardCurveConfig {
            spot_price: x0 * 0.6 + 12.4,
            reconstructed_world_inventory: x1 * 0.015 + 0.16,
            scarcity_elasticity_gamma: x2 * 0.04 + 0.42,
            seasonal_harvest_amplitude: x3 * 0.008 + 0.065,
            maturity_years: x0 * 0.08 + 0.75,
        },
    );

    let bp = ql_fx::evaluate_bakshi_panayotov_dynamic_fx_carry_predictability(
        &ql_fx::BakshiPanayotovCarryPredictabilityConfig {
            average_forward_discount_bps: x0 * 25.0 + 285.0,
            commodity_index_growth: x1 * 0.006 + 0.042,
            global_fx_volatility_change: x2 * 0.004 - 0.015,
            global_equity_liquidity_beta: x3 * 0.06 + 0.68,
            crash_protection_strike_otm: x0 * 0.005 + 0.05,
        },
    );

    let vecer = ql_exotics::evaluate_vecer_tradable_account_asian_option(
        &ql_exotics::VecerUnifiedAsianPdeConfig {
            spot_price: x0 * 2.5 + 100.0,
            fixed_strike: x1 * 1.5 + 98.0,
            volatility: x2 * 0.02 + 0.22,
            risk_free_rate: x3 * 0.004 + 0.04,
            maturity_years: x0 * 0.1 + 1.0,
        },
    );

    let cdt = ql_portfolio::evaluate_clarke_de_silva_thorley_analytic_min_variance(
        &ql_portfolio::ClarkeDeSilvaThorleyMinVarianceConfig {
            market_factor_volatility: x0 * 0.015 + 0.16,
            asset_market_beta: x1 * 0.05 + 0.72,
            cross_sectional_beta_threshold: x2 * 0.06 + 0.95,
            idiosyncratic_volatility: x3 * 0.02 + 0.21,
            average_idiosyncratic_variance: x0 * 0.004 + 0.045,
        },
    );

    let bhr = ql_portfolio::evaluate_brogaard_hendershott_riordan_hft_price_discovery(
        &ql_portfolio::BrogaardHendershottRiordanHftDiscoveryConfig {
            hft_aggressive_order_imbalance: x0 * 0.15 + 1.45,
            hft_passive_limit_imbalance: x1 * -0.10 - 0.85,
            permanent_information_beta_bps: x2 * 0.4 + 3.8,
            transitory_pricing_error_bps: x3 * 0.5 + 4.5,
            adverse_selection_passive_cost_bps: x0 * 0.2 + 2.1,
        },
    );

    let cpv = ql_dml::evaluate_christensen_podolskij_vetter_hy_preaveraged_cov(
        &ql_dml::ChristensenPodolskijVetterModulatedPreaverageConfig {
            raw_preaveraged_hayashi_yoshida_cov: x0 * 0.00004 + 0.00042,
            microstructure_noise_cross_cov: x1 * 0.000004 + 0.000035,
            preaveraging_bandwidth_theta: x2 * 0.06 + 0.85,
            refresh_time_sample_fraction: x3 * 0.04 + 0.64,
            asset_volatilities_product: x0 * 0.00005 + 0.00068,
        },
    );

    let ksw = ql_models::evaluate_kuehn_simutin_wang_labor_search_tightness_sdf(
        &ql_models::KuehnSimutinWangLaborSearchCapmConfig {
            vacancy_to_unemployment_tightness: x0 * 0.08 + 0.78,
            matching_efficiency_shock: x1 * 0.005 + 0.035,
            firm_hiring_replacement_intensity: x2 * 0.06 + 0.62,
            market_factor_beta: x3 * 0.08 + 1.05,
            vacancy_posting_cost_ratio: x0 * 0.02 + 0.18,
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

def_dual4_benchmark! { benchmark_hu_pan_wang_treasury_noise_he_milbradt_endogenous_bond_liquidity_cousin_laurent_local_intensity_cdo_gatheral_jaisson_rosenbaum_rough_vol_el_karoui_peng_quenez_bsde_xva_geman_nguyen_soybean_scarcity_bakshi_panayotov_carry_predictability_vecer_tradable_account_asian_clarke_de_silva_thorley_min_variance_brogaard_hendershott_riordan_hft_discovery_christensen_podolskij_vetter_preaveraged_cov_kuehn_simutin_wang_labor_capm_sdf => "100_hu_pan_wang_treasury_noise_he_milbradt_endogenous_bond_liquidity_cousin_laurent_local_intensity_cdo_gatheral_jaisson_rosenbaum_rough_vol_el_karoui_peng_quenez_bsde_xva_geman_nguyen_soybean_scarcity_bakshi_panayotov_carry_predictability_vecer_tradable_account_asian_clarke_de_silva_thorley_min_variance_brogaard_hendershott_riordan_hft_discovery_christensen_podolskij_vetter_preaveraged_cov_kuehn_simutin_wang_labor_capm_sdf", "Hu-Pan-Wang-Treasury-Noise / He-Milbradt-Bond-Liquidity / Cousin-Laurent-Local-CDO / GJR-Rough-Vol-Scaling / EKPQ-Nonlinear-BSDE-XVA / Geman-Nguyen-Soybean-Scarcity / Bakshi-Panayotov-FX-Carry / Vecer-Tradable-Asian-PDE / CDT-Analytic-Min-Variance / BHR-HFT-Price-Discovery / CPV-Preaveraged-HY-Cov / KSW-Labor-Search-CAPM AD", 1e-3, hu_pan_wang_treasury_noise_he_milbradt_endogenous_bond_liquidity_cousin_laurent_local_intensity_cdo_gatheral_jaisson_rosenbaum_rough_vol_el_karoui_peng_quenez_bsde_xva_geman_nguyen_soybean_scarcity_bakshi_panayotov_carry_predictability_vecer_tradable_account_asian_clarke_de_silva_thorley_min_variance_brogaard_hendershott_riordan_hft_discovery_christensen_podolskij_vetter_preaveraged_cov_kuehn_simutin_wang_labor_capm_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn hordahl_tristani_vestin_macro_yield_schwartz_torous_proportional_hazards_mbs_duffie_pedersen_singleton_sovereign_spread_dumas_fleming_whaley_implied_vol_function_cesari_aquilina_filipovic_american_cva_sorensen_seasonal_agricultural_futures_della_corte_riddiough_sarno_global_imbalance_fx_boyle_lau_binomial_barrier_alignment_pastor_dogmatic_prior_allocation_goh_sim_distributionally_robust_risk_ait_sahalia_mancini_tsrv_forecast_gomes_kogan_yogo_durable_output_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let htv = ql_curves::evaluate_hordahl_tristani_vestin_macro_term_structure(
        &ql_curves::HordahlTristaniVestinMacroTermStructureConfig {
            central_bank_inflation_target: x0 * 0.002 + 0.022,
            realized_inflation_gap: x1 * 0.002 + 0.008,
            output_gap: x2 * 0.002 + 0.006,
            policy_inertia_rho: x3 * 0.04 + 0.72,
            bond_maturity_years: x0 * 0.5 + 5.0,
        },
    );

    let st = ql_fixed_income::evaluate_schwartz_torous_proportional_hazards_mbs(
        &ql_fixed_income::SchwartzTorousProportionalHazardsMbsConfig {
            pool_age_years: x0 * 0.3 + 3.5,
            refinancing_incentive_spread: x1 * 0.003 + 0.012,
            burnout_log_balance_ratio: x2 * -0.02 - 0.15,
            log_logistic_shape_p: x3 * 0.15 + 2.2,
            log_logistic_scale_gamma: x0 * 0.03 + 0.28,
        },
    );

    let dps = ql_credit::evaluate_duffie_pedersen_singleton_sovereign_restructuring_spread(
        &ql_credit::DuffiePedersenSingletonSovereignSpreadConfig {
            restructuring_hazard_rate: x0 * 0.008 + 0.065,
            fractional_loss_given_restructuring: x1 * 0.04 + 0.55,
            sovereign_illiquidity_bps: x2 * 10.0 + 85.0,
            fiscal_reserve_coverage_ratio: x3 * 0.12 + 1.25,
            maturity_years: x0 * 0.5 + 5.0,
        },
    );

    let dfw = ql_vol::evaluate_dumas_fleming_whaley_implied_vol_function(
        &ql_vol::DumasFlemingWhaleyDeterministicVolFunctionConfig {
            baseline_atm_vol_a0: x0 * 0.02 + 0.20,
            log_moneyness: x1 * -0.02 - 0.10,
            moneyness_skew_a1: x2 * -0.03 - 0.24,
            moneyness_curvature_a2: x3 * 0.05 + 0.45,
            time_to_expiration: x0 * 0.06 + 0.50,
        },
    );

    let caf = ql_xva::evaluate_cesari_aquilina_filipovic_american_monte_carlo_cva(
        &ql_xva::CesariAquilinaFilipovicAmericanCvaConfig {
            current_mark_to_market: x0 * 0.05 + 0.35,
            netting_set_exposure_volatility: x1 * 0.03 + 0.28,
            csa_margin_threshold: x2 * 0.05 + 0.50,
            counterparty_hazard_rate: x3 * 0.003 + 0.024,
            break_clause_exercise_intensity: x0 * 0.05 + 0.40,
        },
    );

    let sor = ql_commodities::evaluate_sorensen_seasonal_agricultural_futures_curve(
        &ql_commodities::SorensenSeasonalAgriculturalFuturesConfig {
            long_run_log_price_level: x0 * 0.08 + 2.55,
            short_term_stationary_deviation: x1 * 0.02 + 0.14,
            mean_reversion_speed_kappa: x2 * 0.12 + 1.35,
            harvest_cosine_amplitude: x3 * 0.01 + 0.085,
            delivery_maturity_years: x0 * 0.05 + 0.40,
        },
    );

    let dcrs = ql_fx::evaluate_della_corte_riddiough_sarno_global_imbalance_fx(
        &ql_fx::DellaCorteRiddioughSarnoGlobalImbalanceConfig {
            net_foreign_debt_to_gdp: x0 * 0.05 + 0.42,
            foreign_currency_liability_share: x1 * 0.04 + 0.68,
            intermediary_risk_aversion_gamma: x2 * 0.12 + 1.35,
            interest_rate_differential_bps: x3 * 20.0 + 240.0,
            global_funding_illiquidity_shock: x0 * 0.04 + 0.30,
        },
    );

    let bl = ql_exotics::evaluate_boyle_lau_binomial_barrier_layer_alignment(
        &ql_exotics::BoyleLauLatticeBarrierAlignmentConfig {
            spot_price: x0 * 2.5 + 100.0,
            barrier_level: x1 * 1.0 + 88.0,
            volatility: x2 * 0.02 + 0.24,
            maturity_years: x3 * 0.08 + 0.75,
            target_barrier_layer_index: x0 * 0.3 + 4.0,
        },
    );

    let pas = ql_portfolio::evaluate_pastor_dogmatic_prior_model_mispricing_allocation(
        &ql_portfolio::PastorAssetPricingPriorAllocationConfig {
            sample_alpha_estimate: x0 * 0.004 + 0.035,
            prior_mispricing_std_sigma_alpha: x1 * 0.002 + 0.015,
            sample_alpha_std_error: x2 * 0.002 + 0.018,
            benchmark_beta: x3 * 0.08 + 1.12,
            benchmark_expected_excess_return: x0 * 0.005 + 0.065,
        },
    );

    let gs = ql_portfolio::evaluate_goh_sim_tractable_distributionally_robust_risk(
        &ql_portfolio::GohSimDistributionallyRobustRiskConfig {
            expected_portfolio_loss: x0 * 0.005 + 0.045,
            positive_deviation_bound: x1 * 0.015 + 0.14,
            negative_deviation_bound: x2 * 0.010 + 0.09,
            support_upper_bound: x3 * 0.08 + 0.85,
            ambiguity_aversion_theta: x0 * 0.06 + 0.65,
        },
    );

    let asm = ql_dml::evaluate_ait_sahalia_mancini_tsrv_quadratic_variation_forecast(
        &ql_dml::AitSahaliaManciniTsrvForecastConfig {
            subsampled_slow_scale_rv: x0 * 0.00003 + 0.00024,
            fast_all_tick_rv: x1 * 0.00008 + 0.00068,
            subgrid_scale_ratio: x2 * 0.008 + 0.08,
            multi_horizon_tsrv_persistence: x3 * 0.00002 + 0.00018,
            forecast_horizon_days: x0 * 0.5 + 5.0,
        },
    );

    let gky = ql_models::evaluate_gomes_kogan_yogo_durable_output_cyclicality_sdf(
        &ql_models::GomesKoganYogoDurableGoodsOutputSdfConfig {
            durable_expenditure_to_stock_ratio: x0 * 0.02 + 0.18,
            nondurable_consumption_growth: x1 * 0.002 + 0.018,
            durable_depreciation_rate: x2 * 0.015 + 0.15,
            durable_nondurable_substitution_elasticity: x3 * 0.08 + 0.85,
            sector_output_durability_beta: x0 * 0.05 + 0.90,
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

def_dual4_benchmark! { benchmark_hordahl_tristani_vestin_macro_yield_schwartz_torous_proportional_hazards_mbs_duffie_pedersen_singleton_sovereign_spread_dumas_fleming_whaley_implied_vol_function_cesari_aquilina_filipovic_american_cva_sorensen_seasonal_agricultural_futures_della_corte_riddiough_sarno_global_imbalance_fx_boyle_lau_binomial_barrier_alignment_pastor_dogmatic_prior_allocation_goh_sim_distributionally_robust_risk_ait_sahalia_mancini_tsrv_forecast_gomes_kogan_yogo_durable_output_sdf => "101_hordahl_tristani_vestin_macro_yield_schwartz_torous_proportional_hazards_mbs_duffie_pedersen_singleton_sovereign_spread_dumas_fleming_whaley_implied_vol_function_cesari_aquilina_filipovic_american_cva_sorensen_seasonal_agricultural_futures_della_corte_riddiough_sarno_global_imbalance_fx_boyle_lau_binomial_barrier_alignment_pastor_dogmatic_prior_allocation_goh_sim_distributionally_robust_risk_ait_sahalia_mancini_tsrv_forecast_gomes_kogan_yogo_durable_output_sdf", "HTV-Macro-Term-Structure / Schwartz-Torous-PH-MBS / DPS-Sovereign-Restructuring / DFW-Implied-Vol-Function / CAF-American-MC-CVA / Sorensen-Seasonal-Ag-Futures / DCRS-Global-Imbalance-FX / Boyle-Lau-Barrier-Lattice / Pastor-Asset-Pricing-Prior / Goh-Sim-Tractable-DRO / ASM-TSRV-QV-Forecast / GKY-Durable-Output-SDF AD", 1e-3, hordahl_tristani_vestin_macro_yield_schwartz_torous_proportional_hazards_mbs_duffie_pedersen_singleton_sovereign_spread_dumas_fleming_whaley_implied_vol_function_cesari_aquilina_filipovic_american_cva_sorensen_seasonal_agricultural_futures_della_corte_riddiough_sarno_global_imbalance_fx_boyle_lau_binomial_barrier_alignment_pastor_dogmatic_prior_allocation_goh_sim_distributionally_robust_risk_ait_sahalia_mancini_tsrv_forecast_gomes_kogan_yogo_durable_output_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn filipovic_trolle_interbank_risk_korkeamaki_moore_convertible_call_kalemanova_schmid_werner_nig_cdo_egloff_leippold_wu_varswap_term_cherubini_contingent_cds_cva_fama_french_commodity_storage_basis_colacito_riddiough_sarno_business_cycle_fx_howison_steinberg_matched_asymptotic_barrier_hou_xue_zhang_q_factor_foucault_kadan_kandel_lob_resiliency_corsi_reno_persistent_leverage_har_belo_lin_vitorino_brand_capital_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let ft = ql_curves::evaluate_filipovic_trolle_interbank_basis_decomposition(
        &ql_curves::FilipovicTrolleInterbankRiskConfig {
            panel_bank_default_intensity: x0 * 0.0005 + 0.0045,
            interbank_liquidity_factor: x1 * 0.0004 + 0.0038,
            panel_renewal_attenuation_rate: x2 * 0.05 + 0.45,
            loss_given_interbank_default: x3 * 0.04 + 0.60,
            tenor_horizon_years: x0 * 0.06 + 0.50,
        },
    );

    let km = ql_fixed_income::evaluate_korkeamaki_moore_convertible_call_investment_timing(
        &ql_fixed_income::KorkeamakiMooreConvertibleCallDesignConfig {
            conversion_parity_value: x0 * 3.0 + 96.0,
            call_trigger_price: x1 * 2.0 + 115.0,
            hard_call_protection_years: x2 * 0.2 + 1.5,
            capital_investment_arrival_rate: x3 * 0.05 + 0.45,
            equity_volatility: x0 * 0.03 + 0.28,
        },
    );

    let ksw = ql_credit::evaluate_kalemanova_schmid_werner_nig_copula_cdo_tranche(
        &ql_credit::KalemanovaSchmidWernerNigCdoConfig {
            nig_tail_heaviness_alpha: x0 * 0.15 + 1.65,
            nig_skewness_beta: x1 * -0.05 - 0.45,
            factor_correlation_rho: x2 * 0.03 + 0.32,
            portfolio_default_probability: x3 * 0.005 + 0.045,
            tranche_detachment_point: x0 * 0.006 + 0.07,
        },
    );

    let elw = ql_vol::evaluate_egloff_leippold_wu_two_factor_variance_swap_allocation(
        &ql_vol::EgloffLeippoldWuVarianceSwapTermConfig {
            instantaneous_variance_v: x0 * 0.005 + 0.048,
            central_tendency_variance_m: x1 * 0.004 + 0.036,
            fast_reversion_kappa_v: x2 * 0.4 + 4.5,
            slow_reversion_kappa_m: x3 * 0.06 + 0.65,
            swap_maturity_years: x0 * 0.05 + 0.50,
        },
    );

    let cher = ql_xva::evaluate_cherubini_contingent_cds_copula_cva_replication(
        &ql_xva::CherubiniContingentCdsCopulaCvaConfig {
            underlying_swaption_value: x0 * 0.005 + 0.045,
            counterparty_survival_prob: x1 * -0.01 + 0.88,
            credit_exposure_copula_dependence: x2 * 0.05 + 0.42,
            counterparty_lgd: x3 * 0.04 + 0.60,
            ccds_seller_basis_bps: x0 * 1.5 + 12.0,
        },
    );

    let ff = ql_commodities::evaluate_fama_french_commodity_basis_storage_split(
        &ql_commodities::FamaFrenchCommodityStorageBasisConfig {
            log_futures_spot_basis: x0 * -0.004 - 0.032,
            interest_rate_carry: x1 * 0.004 + 0.045,
            physical_warehousing_cost: x2 * 0.003 + 0.024,
            spot_forecast_slope_beta: x3 * 0.05 + 0.58,
            inventory_scarcity_index: x0 * 0.12 + 1.30,
        },
    );

    let crs = ql_fx::evaluate_colacito_riddiough_sarno_output_gap_currency_factor(
        &ql_fx::ColacitoRiddioughSarnoBusinessCycleFxConfig {
            relative_output_gap_differential: x0 * 0.004 + 0.024,
            nominal_carry_differential_bps: x1 * 15.0 + 180.0,
            sdf_cyclicality_sensitivity: x2 * 0.10 + 1.15,
            real_exchange_rate_misalignment: x3 * -0.005 - 0.04,
            cross_country_gap_dispersion: x0 * 0.002 + 0.018,
        },
    );

    let hs = ql_exotics::evaluate_howison_steinberg_matched_asymptotic_discrete_barrier(
        &ql_exotics::HowisonSteinbergMatchedAsymptoticBarrierConfig {
            spot_price: x0 * 2.5 + 100.0,
            down_barrier_level: x1 * 1.0 + 86.0,
            barrier_local_volatility: x2 * 0.02 + 0.22,
            monitoring_interval_dt: x3 * 0.003 + 0.02,
            risk_free_rate: x0 * 0.004 + 0.04,
        },
    );

    let hxz = ql_portfolio::evaluate_hou_xue_zhang_q_factor_expected_return(
        &ql_portfolio::HouXueZhangInvestmentQFactorConfig {
            market_beta: x0 * 0.08 + 1.02,
            size_me_beta: x1 * 0.04 + 0.25,
            investment_to_assets_rate: x2 * 0.01 + 0.08,
            return_on_equity_roe: x3 * 0.02 + 0.16,
            adjustment_cost_slope: x0 * 0.2 + 2.4,
        },
    );

    let fkk = ql_portfolio::evaluate_foucault_kadan_kandel_dynamic_lob_resiliency(
        &ql_portfolio::FoucaultKadanKandelDynamicLobResiliencyConfig {
            order_arrival_rate_lambda: x0 * 0.4 + 4.5,
            patient_trader_proportion: x1 * 0.05 + 0.62,
            waiting_cost_rate_bps: x2 * 0.08 + 0.85,
            minimum_tick_size_bps: x3 * 0.15 + 1.5,
            current_spread_in_ticks: x0 * 0.3 + 3.0,
        },
    );

    let cr = ql_dml::evaluate_corsi_reno_persistent_leverage_har_cj_forecast(
        &ql_dml::CorsiRenoPersistentLeverageHarConfig {
            daily_continuous_variation: x0 * 0.00002 + 0.00016,
            multi_horizon_continuous_variation: x1 * 0.00002 + 0.00014,
            negative_return_shock: x2 * -0.003 - 0.018,
            realized_jump_variation: x3 * 0.000005 + 0.000045,
            leverage_persistence_gamma: x0 * 0.08 + 0.85,
        },
    );

    let blv = ql_models::evaluate_belo_lin_vitorino_brand_capital_intangible_sdf(
        &ql_models::BeloLinVitorinoBrandCapitalSdfConfig {
            advertising_to_brand_capital_rate: x0 * 0.02 + 0.22,
            brand_to_physical_capital_ratio: x1 * 0.04 + 0.38,
            brand_depreciation_rate: x2 * 0.02 + 0.20,
            brand_adjustment_convexity: x3 * 0.25 + 2.5,
            aggregate_productivity_beta: x0 * 0.08 + 1.05,
        },
    );

    ft.total_interbank_basis_bps * 0.02
        + km.net_convertible_bond_value * 0.02
        + ksw.equity_tranche_expected_loss
        + elw.fair_variance_swap_rate * 5.0
        + cher.copula_ccds_fair_premium_bps * 0.01
        + ff.marginal_convenience_yield_bps * 0.005
        + crs.total_cyclical_currency_return_bps * 0.005
        + hs.discrete_barrier_call_price * 0.1
        + hxz.q_factor_expected_excess_return_bps * 0.005
        + fkk.stationary_inside_spread_bps * 0.1
        + cr.annualized_forecasted_volatility
        + blv.total_expected_equity_return_bps * 0.005
}

def_dual4_benchmark! { benchmark_filipovic_trolle_interbank_risk_korkeamaki_moore_convertible_call_kalemanova_schmid_werner_nig_cdo_egloff_leippold_wu_varswap_term_cherubini_contingent_cds_cva_fama_french_commodity_storage_basis_colacito_riddiough_sarno_business_cycle_fx_howison_steinberg_matched_asymptotic_barrier_hou_xue_zhang_q_factor_foucault_kadan_kandel_lob_resiliency_corsi_reno_persistent_leverage_har_belo_lin_vitorino_brand_capital_sdf => "102_filipovic_trolle_interbank_risk_korkeamaki_moore_convertible_call_kalemanova_schmid_werner_nig_cdo_egloff_leippold_wu_varswap_term_cherubini_contingent_cds_cva_fama_french_commodity_storage_basis_colacito_riddiough_sarno_business_cycle_fx_howison_steinberg_matched_asymptotic_barrier_hou_xue_zhang_q_factor_foucault_kadan_kandel_lob_resiliency_corsi_reno_persistent_leverage_har_belo_lin_vitorino_brand_capital_sdf", "Filipovic-Trolle-Interbank-Risk / Korkeamaki-Moore-Convertible-Call / KSW-NIG-Copula-CDO / ELW-2Factor-VarSwap-Term / Cherubini-CCDS-Copula-CVA / Fama-French-Storage-Basis / CRS-Business-Cycle-FX / Howison-Steinberg-MAE-Barrier / HXZ-Investment-Q-Factor / FKK-Dynamic-LOB-Resiliency / Corsi-Reno-LHAR-CJ / BLV-Brand-Capital-SDF AD", 1e-3, filipovic_trolle_interbank_risk_korkeamaki_moore_convertible_call_kalemanova_schmid_werner_nig_cdo_egloff_leippold_wu_varswap_term_cherubini_contingent_cds_cva_fama_french_commodity_storage_basis_colacito_riddiough_sarno_business_cycle_fx_howison_steinberg_matched_asymptotic_barrier_hou_xue_zhang_q_factor_foucault_kadan_kandel_lob_resiliency_corsi_reno_persistent_leverage_har_belo_lin_vitorino_brand_capital_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn diebold_rudebusch_aruoba_macro_yield_kau_keenan_muller_epperson_mortgage_augustin_sovereign_cds_slope_foresi_wu_crashophobia_smirk_rosen_saunders_copula_wwr_cva_casassus_liu_tang_commodity_network_mancini_ranaldo_wrampelmeyer_fx_liquidity_kruse_noegel_forward_heston_cliquet_brodie_daubechies_de_mol_sparse_markowitz_zymler_kuhn_rustem_worst_case_var_boudt_croux_laurent_outlyingness_cov_garlappi_song_capital_utilization_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let dra = ql_curves::evaluate_diebold_rudebusch_aruoba_macro_yield_curve_factor(
        &ql_curves::DieboldRudebuschAruobaMacroYieldSpec {
            latent_level_factor_l: x0 * 0.004 + 0.042,
            latent_slope_factor_s: x1 * -0.003 - 0.015,
            latent_curvature_factor_c: x2 * 0.002 + 0.008,
            macro_capacity_utilization_gap: x3 * 0.003 + 0.018,
            maturity_years: x0 * 0.4 + 5.0,
        },
    );

    let kkme = ql_fixed_income::evaluate_kau_keenan_muller_epperson_two_state_mortgage(
        &ql_fixed_income::KauKeenanMullerEppersonMortgageSpec {
            straight_mortgage_present_value: x0 * 2.0 + 103.5,
            current_loan_to_value_ratio: x1 * 0.04 + 0.82,
            refinancing_rate_incentive: x2 * 0.002 + 0.012,
            house_price_volatility: x3 * 0.02 + 0.14,
            interest_rate_volatility: x0 * 0.002 + 0.011,
        },
    );

    let aug = ql_credit::evaluate_augustin_sovereign_cds_global_local_slope(
        &ql_credit::AugustinSovereignCdsTermSlopeSpec {
            global_financial_variance: x0 * 0.004 + 0.032,
            domestic_fiscal_distress_intensity: x1 * 0.003 + 0.018,
            domestic_reversion_speed_kappa: x2 * 0.05 + 0.55,
            global_risk_premium_loading: x3 * 0.04 + 0.42,
            sovereign_loss_given_default: x0 * 0.04 + 0.55,
        },
    );

    let fw = ql_vol::evaluate_foresi_wu_global_crashophobia_vol_smirk(
        &ql_vol::ForesiWuCrashophobiaSmirkSpec {
            atm_volatility_level: x0 * 0.02 + 0.19,
            standardized_moneyness_d: x1 * -0.15 - 1.25,
            global_crash_jump_intensity: x2 * 0.08 + 0.65,
            mean_downward_jump_size: x3 * -0.01 - 0.085,
            option_maturity_years: x0 * 0.05 + 0.50,
        },
    );

    let rs = ql_xva::evaluate_rosen_saunders_copula_wrong_way_cva(
        &ql_xva::RosenSaundersWrongWayCvaSpec {
            baseline_unconditional_epe: x0 * 0.005 + 0.042,
            counterparty_default_probability: x1 * 0.008 + 0.065,
            credit_market_factor_correlation: x2 * 0.05 + 0.48,
            exposure_factor_volatility: x3 * 0.04 + 0.35,
            counterparty_lgd: x0 * 0.04 + 0.60,
        },
    );

    let clt = ql_commodities::evaluate_casassus_liu_tang_production_network_commodity_spread(
        &ql_commodities::CasassusLiuTangCommoditySpreadSpec {
            relative_scarcity_log_spread: x0 * 0.01 + 0.085,
            production_linkage_intensity: x1 * 0.06 + 0.68,
            network_cointegration_speed: x2 * 0.12 + 1.35,
            convenience_yield_differential: x3 * 0.004 + 0.032,
            spread_volatility: x0 * 0.02 + 0.22,
        },
    );

    let mrw = ql_fx::evaluate_mancini_ranaldo_wrampelmeyer_fx_illiquidity_carry(
        &ql_fx::ManciniRanaldoWrampelmeyerFxLiquiditySpec {
            interest_rate_carry_bps: x0 * 25.0 + 310.0,
            systematic_fx_illiquidity_bps: x1 * 1.0 + 8.5,
            currency_illiquidity_beta_spread: x2 * 0.15 + 1.45,
            effective_bid_ask_cost_bps: x3 * 0.4 + 4.2,
            liquidity_risk_price_gamma: x0 * 0.2 + 2.2,
        },
    );

    let kn = ql_exotics::evaluate_kruse_noegel_forward_start_heston_cliquet(
        &ql_exotics::KruseNoegelForwardStartCliquetSpec {
            initial_variance_v0: x0 * 0.005 + 0.045,
            long_run_variance_theta: x1 * 0.004 + 0.040,
            variance_reversion_kappa: x2 * 0.2 + 2.2,
            vol_of_var_sigma: x3 * 0.05 + 0.45,
            forward_reset_date_t1: x0 * 0.15 + 1.25,
        },
    );

    let bddm = ql_portfolio::evaluate_brodie_daubechies_de_mol_sparse_markowitz_allocation(
        &ql_portfolio::BrodieDaubechiesDeMolSparseMarkowitzSpec {
            unconstrained_markowitz_weight: x0 * 0.12 + 1.45,
            unconstrained_short_leg_weight: x1 * -0.04 - 0.38,
            l1_sparsity_penalty_tau: x2 * 0.02 + 0.16,
            asset_correlation_rho: x3 * 0.04 + 0.35,
            portfolio_volatility: x0 * 0.015 + 0.15,
        },
    );

    let zkr = ql_portfolio::evaluate_zymler_kuhn_rustem_semidefinite_worst_case_var(
        &ql_portfolio::ZymlerKuhnRustemWorstCaseVarSpec {
            expected_linear_loss: x0 * -0.001 - 0.008,
            linear_delta_volatility: x1 * 0.003 + 0.024,
            gamma_concavity_loss_trace: x2 * 0.0005 + 0.0045,
            gamma_frobenius_dispersion: x3 * 0.001 + 0.009,
            tail_probability_epsilon: x0 * 0.004 + 0.05,
        },
    );

    let bcl = ql_dml::evaluate_boudt_croux_laurent_outlyingness_weighted_cov(
        &ql_dml::BoudtCrouxLaurentOwCovSpec {
            core_diffusive_realized_cov: x0 * 0.00002 + 0.00018,
            outlier_cojump_cross_product: x1 * 0.00001 + 0.00009,
            mahalanobis_outlyingness_d: x2 * 0.8 + 7.8,
            chi_square_threshold_c: x3 * 0.3 + 5.991,
            gaussian_consistency_factor: x0 * 0.02 + 1.094,
        },
    );

    let gs = ql_models::evaluate_garlappi_song_capital_utilization_monopoly_sdf(
        &ql_models::GarlappiSongCapitalUtilizationSdfConfig {
            monopoly_markup_ratio: x0 * 0.04 + 1.25,
            utilization_elasticity_xi: x1 * 0.06 + 0.65,
            ist_shock_volatility: x2 * 0.01 + 0.085,
            firm_investment_beta: x3 * 0.10 + 1.15,
            household_risk_aversion_gamma: x0 * 0.4 + 4.5,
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
        + bddm.stabilized_sparse_sharpe_ratio * 0.2
        + zkr.total_semidefinite_worst_case_var * 2.0
        + bcl.outlyingness_weighted_covariance * 500.0
        + gs.utilization_adjusted_equity_premium_bps * 0.005
}

def_dual4_benchmark! { benchmark_diebold_rudebusch_aruoba_macro_yield_kau_keenan_muller_epperson_mortgage_augustin_sovereign_cds_slope_foresi_wu_crashophobia_smirk_rosen_saunders_copula_wwr_cva_casassus_liu_tang_commodity_network_mancini_ranaldo_wrampelmeyer_fx_liquidity_kruse_noegel_forward_heston_cliquet_brodie_daubechies_de_mol_sparse_markowitz_zymler_kuhn_rustem_worst_case_var_boudt_croux_laurent_outlyingness_cov_garlappi_song_capital_utilization_sdf => "103_diebold_rudebusch_aruoba_macro_yield_kau_keenan_muller_epperson_mortgage_augustin_sovereign_cds_slope_foresi_wu_crashophobia_smirk_rosen_saunders_copula_wwr_cva_casassus_liu_tang_commodity_network_mancini_ranaldo_wrampelmeyer_fx_liquidity_kruse_noegel_forward_heston_cliquet_brodie_daubechies_de_mol_sparse_markowitz_zymler_kuhn_rustem_worst_case_var_boudt_croux_laurent_outlyingness_cov_garlappi_song_capital_utilization_sdf", "DRA-Macro-Yield-Curve / KKME-Two-State-Mortgage / Augustin-Sovereign-CDS-Slope / Foresi-Wu-Crashophobia-Smirk / Rosen-Saunders-Copula-WWR-CVA / CLT-Commodity-Network-Spread / MRW-FX-Illiquidity-Carry / Kruse-Noegel-Heston-Cliquet / BDDM-Sparse-L1-Markowitz / ZKR-SDP-Worst-Case-VaR / BCL-Outlyingness-Weighted-Cov / Garlappi-Song-Utilization-SDF AD", 1e-3, diebold_rudebusch_aruoba_macro_yield_kau_keenan_muller_epperson_mortgage_augustin_sovereign_cds_slope_foresi_wu_crashophobia_smirk_rosen_saunders_copula_wwr_cva_casassus_liu_tang_commodity_network_mancini_ranaldo_wrampelmeyer_fx_liquidity_kruse_noegel_forward_heston_cliquet_brodie_daubechies_de_mol_sparse_markowitz_zymler_kuhn_rustem_worst_case_var_boudt_croux_laurent_outlyingness_cov_garlappi_song_capital_utilization_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn schrimpf_sushko_rfr_credit_spread_acharya_carpenter_hostile_call_bond_burtschell_gregory_laurent_random_recovery_cdo_filipovic_gourier_mancini_quadratic_varswap_kenyon_stamm_double_collateral_xva_chiarella_kang_nikitopoulos_hump_oil_vol_ranaldo_soderlind_safe_haven_fx_sepp_double_exponential_jump_barrier_novy_marx_gross_profitability_rosu_dynamic_waiting_cost_lob_mancini_reno_threshold_jump_drift_kogan_papanikolaou_seru_stoffman_patent_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let ss = ql_curves::evaluate_schrimpf_sushko_rfr_term_credit_sensitive_spread(
        &ql_curves::SchrimpfSushkoRfrCreditBasisSpec {
            overnight_rfr_rate: x0 * 0.004 + 0.045,
            bank_wholesale_funding_spread_bps: x1 * 3.0 + 28.0,
            treasury_collateral_scarcity_bps: x2 * 1.5 + 9.5,
            expected_policy_rate_slope_bps: x3 * 4.0 + 35.0,
            benchmark_tenor_years: x0 * 0.04 + 0.25,
        },
    );

    let ac = ql_fixed_income::evaluate_acharya_carpenter_hostile_call_default_bond(
        &ql_fixed_income::AcharyaCarpenterCallableDefaultBondSpec {
            straight_default_free_bond_value: x0 * 2.5 + 102.0,
            call_strike_price: x1 * 1.5 + 104.0,
            firm_solvency_ratio: x2 * 0.10 + 1.45,
            interest_rate_volatility: x3 * 0.002 + 0.012,
            firm_asset_volatility: x0 * 0.025 + 0.24,
        },
    );

    let bgl = ql_credit::evaluate_burtschell_gregory_laurent_random_recovery_cdo(
        &ql_credit::BurtschellGregoryLaurentRandomRecoveryCdoSpec {
            portfolio_default_probability: x0 * 0.006 + 0.052,
            baseline_loss_given_default: x1 * 0.04 + 0.60,
            factor_default_correlation_rho: x2 * 0.03 + 0.34,
            recovery_mark_down_sensitivity: x3 * 0.05 + 0.42,
            senior_tranche_attachment: x0 * 0.01 + 0.12,
        },
    );

    let fgm = ql_vol::evaluate_filipovic_gourier_mancini_quadratic_variance_swap(
        &ql_vol::FilipovicGourierManciniQuadraticVarSwapSpec {
            latent_ou_state_x: x0 * 0.05 + 0.35,
            quadratic_intercept_c0: x1 * 0.002 + 0.015,
            quadratic_curvature_c2: x2 * 0.02 + 0.18,
            risk_neutral_reversion_kappa: x3 * 0.25 + 2.4,
            state_diffusion_sigma: x0 * 0.06 + 0.65,
        },
    );

    let ks = ql_xva::evaluate_kenyon_stamm_double_collateral_funding_xva(
        &ql_xva::KenyonStammDoubleCollateralXvaSpec {
            uncollateralized_epe: x0 * 0.006 + 0.055,
            csa_collateral_coverage_fraction: x1 * 0.04 + 0.65,
            counterparty_credit_spread_bps: x2 * 12.0 + 145.0,
            treasury_funding_spread_bps: x3 * 6.0 + 65.0,
            collateral_ctd_spread_bps: x0 * 1.5 + 14.0,
        },
    );

    let ckn = ql_commodities::evaluate_chiarella_kang_nikitopoulos_hump_oil_futures_vol(
        &ql_commodities::ChiarellaKangNikitopoulosHumpVolSpec {
            short_spot_volatility_sigma0: x0 * 0.03 + 0.32,
            hump_amplitude_sigma1: x1 * 0.03 + 0.28,
            long_run_volatility_floor: x2 * 0.02 + 0.18,
            reversion_decay_kappa: x3 * 0.12 + 1.25,
            futures_maturity_years: x0 * 0.06 + 0.65,
        },
    );

    let rs_fx = ql_fx::evaluate_ranaldo_soderlind_safe_haven_currency_hedging(
        &ql_fx::RanaldoSoderlindSafeHavenFxSpec {
            global_equity_drawdown_shock: x0 * 0.005 + 0.045,
            fx_volatility_surge_shock: x1 * 0.004 + 0.038,
            safe_haven_crisis_beta: x2 * 0.12 + 1.35,
            safe_haven_funding_carry_bps: x3 * -15.0 - 185.0,
            tail_hedge_valuation_multiplier: x0 * 0.2 + 2.6,
        },
    );

    let sepp = ql_exotics::evaluate_sepp_double_exponential_jump_barrier(
        &ql_exotics::SeppDoubleExponentialJumpBarrierSpec {
            log_corridor_width: x0 * 0.03 + 0.36,
            diffusive_volatility: x1 * 0.02 + 0.20,
            jump_arrival_intensity: x2 * 0.08 + 0.85,
            exponential_jump_decay_eta: x3 * 0.6 + 8.5,
            option_maturity_years: x0 * 0.05 + 0.50,
        },
    );

    let nm = ql_portfolio::evaluate_novy_marx_gross_profitability_value_hedge(
        &ql_portfolio::NovyMarxGrossProfitabilitySpec {
            gross_profits_to_assets: x0 * 0.03 + 0.34,
            book_to_market_ratio: x1 * 0.06 + 0.72,
            profitability_value_correlation: x2 * -0.04 - 0.36,
            standalone_factor_volatility: x3 * 0.01 + 0.11,
            asset_turnover_efficiency: x0 * 0.10 + 1.18,
        },
    );

    let rosu = ql_portfolio::evaluate_rosu_dynamic_waiting_cost_limit_order_book(
        &ql_portfolio::RosuDynamicLimitOrderBookSpec {
            limit_trader_arrival_rate: x0 * 0.5 + 6.2,
            market_order_arrival_rate: x1 * 0.3 + 2.8,
            waiting_cost_rate_bps: x2 * 0.04 + 0.42,
            book_liquidity_depth_n: x3 * 0.4 + 5.0,
            fundamental_volatility_intensity: x0 * 0.12 + 1.25,
        },
    );

    let mr = ql_dml::evaluate_mancini_reno_threshold_jump_drift(
        &ql_dml::ManciniRenoThresholdJumpDriftSpec {
            state_rate_level_x: x0 * 0.005 + 0.068,
            stationary_mean_level: x1 * 0.003 + 0.042,
            raw_quadratic_variation: x2 * 0.00003 + 0.00028,
            extreme_increment_squared: x3 * 0.00001 + 0.00011,
            jump_truncation_threshold: x0 * 0.000005 + 0.000075,
        },
    );

    let kpss = ql_models::evaluate_kogan_papanikolaou_seru_stoffman_patent_innovation_sdf(
        &ql_models::KoganPapanikolaouSeruStoffmanPatentSdfConfig {
            own_patent_innovation_intensity: x0 * 0.015 + 0.14,
            rival_patent_creative_destruction: x1 * 0.02 + 0.19,
            creative_destruction_erosion_theta: x2 * 0.05 + 0.58,
            aggregate_innovation_volatility: x3 * 0.015 + 0.12,
            displacement_sdf_risk_price: x0 * 0.25 + 2.8,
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

def_dual4_benchmark! { benchmark_schrimpf_sushko_rfr_credit_spread_acharya_carpenter_hostile_call_bond_burtschell_gregory_laurent_random_recovery_cdo_filipovic_gourier_mancini_quadratic_varswap_kenyon_stamm_double_collateral_xva_chiarella_kang_nikitopoulos_hump_oil_vol_ranaldo_soderlind_safe_haven_fx_sepp_double_exponential_jump_barrier_novy_marx_gross_profitability_rosu_dynamic_waiting_cost_lob_mancini_reno_threshold_jump_drift_kogan_papanikolaou_seru_stoffman_patent_sdf => "104_schrimpf_sushko_rfr_credit_spread_acharya_carpenter_hostile_call_bond_burtschell_gregory_laurent_random_recovery_cdo_filipovic_gourier_mancini_quadratic_varswap_kenyon_stamm_double_collateral_xva_chiarella_kang_nikitopoulos_hump_oil_vol_ranaldo_soderlind_safe_haven_fx_sepp_double_exponential_jump_barrier_novy_marx_gross_profitability_rosu_dynamic_waiting_cost_lob_mancini_reno_threshold_jump_drift_kogan_papanikolaou_seru_stoffman_patent_sdf", "Schrimpf-Sushko-RFR-Credit / Acharya-Carpenter-Callable-Bond / BGL-Random-Recovery-CDO / FGM-Quadratic-VarSwap / Kenyon-Stamm-Double-CSA-XVA / CKN-Hump-Oil-Futures-Vol / Ranaldo-Soderlind-Safe-Haven-FX / Sepp-Kou-Jump-Double-Barrier / Novy-Marx-Gross-Profitability / Rosu-Dynamic-Waiting-LOB / Mancini-Reno-Threshold-Drift / KPSS-Patent-Innovation-SDF AD", 1e-3, schrimpf_sushko_rfr_credit_spread_acharya_carpenter_hostile_call_bond_burtschell_gregory_laurent_random_recovery_cdo_filipovic_gourier_mancini_quadratic_varswap_kenyon_stamm_double_collateral_xva_chiarella_kang_nikitopoulos_hump_oil_vol_ranaldo_soderlind_safe_haven_fx_sepp_double_exponential_jump_barrier_novy_marx_gross_profitability_rosu_dynamic_waiting_cost_lob_mancini_reno_threshold_jump_drift_kogan_papanikolaou_seru_stoffman_patent_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn joslin_le_singleton_macro_canonical_yield_downing_stanton_wallace_two_factor_mbs_junge_trolle_cds_liquidity_beta_carr_wu_near_term_implied_vol_brigo_liu_pallavicini_sloth_funding_bsde_carmona_coulon_structural_electricity_stack_menkhoff_sarno_schmeling_schrimpf_fx_momentum_bergomi_forward_skew_cliquet_frahm_memmel_dominating_min_variance_embrechts_puccetti_ruschendorf_rearrangement_var_hautsch_kyj_oomen_regularized_cov_kung_schmid_endogenous_rd_lrr_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let jls = ql_curves::evaluate_joslin_le_singleton_macro_canonical_yield(
        &ql_curves::JoslinLeSingletonMacroYieldSpec {
            canonical_level_factor_p1: x0 * 0.004 + 0.044,
            canonical_slope_factor_p2: x1 * 0.002 + 0.014,
            macro_real_growth_gro: x2 * 0.003 + 0.025,
            macro_core_inflation_inf: x3 * 0.003 + 0.028,
            risk_neutral_decay_kappa_q: x0 * 0.05 + 0.48,
        },
    );

    let dsw = ql_fixed_income::evaluate_downing_stanton_wallace_two_factor_mbs_oas(
        &ql_fixed_income::DowningStantonWallaceMbsOasSpec {
            single_factor_interest_rate_oas_bps: x0 * 8.0 + 95.0,
            borrower_loan_to_value_ratio: x1 * 0.04 + 0.84,
            house_price_volatility: x2 * 0.015 + 0.13,
            refinancing_rate_spread: x3 * 0.002 + 0.011,
            rate_house_price_correlation: x0 * -0.03 - 0.22,
        },
    );

    let jt = ql_credit::evaluate_junge_trolle_cds_market_liquidity_beta(
        &ql_credit::JungeTrolleCdsLiquidityBetaSpec {
            pure_default_spread_bps: x0 * 10.0 + 125.0,
            contract_bid_ask_cost_bps: x1 * 1.0 + 9.5,
            market_cds_illiquidity_bps: x2 * 1.5 + 14.0,
            illiquidity_return_beta: x3 * 0.12 + 1.32,
            illiquidity_commonality_beta: x0 * 0.05 + 0.48,
        },
    );

    let cw = ql_vol::evaluate_carr_wu_near_term_implied_vol_proportional_dynamics(
        &ql_vol::CarrWuNearTermImpliedVolSpec {
            atm_implied_volatility: x0 * 0.02 + 0.21,
            log_strike_moneyness_k: x1 * -0.015 - 0.10,
            proportional_vol_of_vol_omega: x2 * 0.10 + 1.15,
            spot_vol_correlation_rho: x3 * -0.04 - 0.68,
            proportional_vol_drift_mu: x0 * 0.01 - 0.08,
        },
    );

    let blps = ql_xva::evaluate_brigo_liu_pallavicini_sloth_nonlinear_funding_bsde(
        &ql_xva::BrigoLiuPallaviciniSlothFundingBsdeSpec {
            positive_exposure_profile: x0 * 0.006 + 0.062,
            negative_exposure_profile: x1 * 0.004 + 0.038,
            treasury_borrowing_spread_bps: x2 * 8.0 + 85.0,
            borrowing_lending_asymmetry_bps: x3 * 5.0 + 45.0,
            uncollateralized_exposure_fraction: x0 * 0.04 + 0.42,
        },
    );

    let cc = ql_commodities::evaluate_carmona_coulon_structural_merit_order_electricity_stack(
        &ql_commodities::CarmonaCoulonStructuralElectricitySpec {
            demand_to_capacity_ratio: x0 * 0.04 + 0.78,
            natural_gas_fuel_price: x1 * 0.35 + 4.20,
            carbon_allowance_price: x2 * 5.0 + 68.0,
            marginal_heat_rate: x3 * 0.3 + 7.2,
            merit_order_convexity_steepness: x0 * 0.2 + 2.8,
        },
    );

    let msss = ql_fx::evaluate_menkhoff_sarno_schmeling_schrimpf_fx_momentum_limits(
        &ql_fx::MenkhoffSarnoSchmelingSchrimpfFxMomentumSpec {
            formation_period_excess_return: x0 * 0.010 + 0.085,
            idiosyncratic_fx_volatility: x1 * 0.012 + 0.11,
            effective_transaction_cost_bps: x2 * 1.5 + 18.0,
            country_convertibility_risk: x3 * 0.15 + 1.35,
            monthly_turnover_fraction: x0 * 0.03 + 0.32,
        },
    );

    let berg = ql_exotics::evaluate_bergomi_forward_skew_cliquet_convexity(
        &ql_exotics::BergomiForwardSkewCliquetSpec {
            initial_forward_variance: x0 * 0.005 + 0.042,
            vol_of_forward_variance_omega: x1 * 0.12 + 1.35,
            short_factor_reversion_k1: x2 * 0.4 + 4.2,
            spot_variance_correlation_rho: x3 * -0.04 - 0.72,
            local_cliquet_cap_strike: x0 * 0.006 + 0.065,
        },
    );

    let fm = ql_portfolio::evaluate_frahm_memmel_dominating_shrinkage_min_variance(
        &ql_portfolio::FrahmMemmelDominatingMinVarSpec {
            sample_gmv_variance: x0 * 0.002 + 0.018,
            naive_reference_variance: x1 * 0.003 + 0.026,
            asset_count_n: x2 * 2.0 + 30.0,
            sample_length_t: x3 * 10.0 + 120.0,
            sample_gmv_active_weight: x0 * 0.008 + 0.085,
        },
    );

    let epr = ql_portfolio::evaluate_embrechts_puccetti_ruschendorf_rearrangement_var_bound(
        &ql_portfolio::EmbrechtsPuccettiRuschendorfVarBoundSpec {
            marginal_standalone_var: x0 * 0.003 + 0.032,
            marginal_expected_shortfall: x1 * 0.005 + 0.048,
            portfolio_dimension_d: x2 * 1.0 + 12.0,
            tail_pareto_shape_xi: x3 * 0.04 + 0.35,
            tail_probability_complement: x0 * 0.002 + 0.01,
        },
    );

    let hko = ql_dml::evaluate_hautsch_kyj_oomen_regularized_realized_cov(
        &ql_dml::HautschKyjOomenRegularizedCovSpec {
            raw_smallest_eigenvalue: x0 * 0.000004 + 0.000035,
            factor_target_eigenvalue: x1 * 0.000015 + 0.00014,
            dimension_to_refresh_sample_ratio: x2 * 0.05 + 0.45,
            asynchronous_epps_attenuation: x3 * 0.03 + 0.24,
            dominant_market_eigenvalue: x0 * 0.0003 + 0.0032,
        },
    );

    let ks = ql_models::evaluate_kung_schmid_endogenous_rd_long_run_risk_sdf(
        &ql_models::KungSchmidEndogenousRdLrrSdfConfig {
            rd_investment_to_output_ratio: x0 * 0.004 + 0.036,
            rd_innovation_elasticity_eta: x1 * 0.03 + 0.82,
            patent_obsolescence_rate: x2 * 0.015 + 0.14,
            epstein_zin_risk_aversion: x3 * 0.6 + 8.5,
            early_resolution_preference_wedge: x0 * 0.5 + 7.8,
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

def_dual4_benchmark! { benchmark_joslin_le_singleton_macro_canonical_yield_downing_stanton_wallace_two_factor_mbs_junge_trolle_cds_liquidity_beta_carr_wu_near_term_implied_vol_brigo_liu_pallavicini_sloth_funding_bsde_carmona_coulon_structural_electricity_stack_menkhoff_sarno_schmeling_schrimpf_fx_momentum_bergomi_forward_skew_cliquet_frahm_memmel_dominating_min_variance_embrechts_puccetti_ruschendorf_rearrangement_var_hautsch_kyj_oomen_regularized_cov_kung_schmid_endogenous_rd_lrr_sdf => "105_joslin_le_singleton_macro_canonical_yield_downing_stanton_wallace_two_factor_mbs_junge_trolle_cds_liquidity_beta_carr_wu_near_term_implied_vol_brigo_liu_pallavicini_sloth_funding_bsde_carmona_coulon_structural_electricity_stack_menkhoff_sarno_schmeling_schrimpf_fx_momentum_bergomi_forward_skew_cliquet_frahm_memmel_dominating_min_variance_embrechts_puccetti_ruschendorf_rearrangement_var_hautsch_kyj_oomen_regularized_cov_kung_schmid_endogenous_rd_lrr_sdf", "JLS-Macro-Canonical-Yield / DSW-Two-Factor-MBS-OAS / Junge-Trolle-CDS-Liquidity-Beta / Carr-Wu-Near-Term-IV-Surface / BLPS-Nonlinear-Funding-BSDE-XVA / Carmona-Coulon-Merit-Order-Power / MSSS-FX-Momentum-Limits / Bergomi-Forward-Skew-Cliquet / Frahm-Memmel-Stein-MinVar / EPR-Rearrangement-VaR-Bound / HKO-Blocking-Regularized-Cov / Kung-Schmid-Endogenous-RD-SDF AD", 1e-3, joslin_le_singleton_macro_canonical_yield_downing_stanton_wallace_two_factor_mbs_junge_trolle_cds_liquidity_beta_carr_wu_near_term_implied_vol_brigo_liu_pallavicini_sloth_funding_bsde_carmona_coulon_structural_electricity_stack_menkhoff_sarno_schmeling_schrimpf_fx_momentum_bergomi_forward_skew_cliquet_frahm_memmel_dominating_min_variance_embrechts_puccetti_ruschendorf_rearrangement_var_hautsch_kyj_oomen_regularized_cov_kung_schmid_endogenous_rd_lrr_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn corradin_maddaloni_special_repo_scarcity_brennan_kraus_volatility_signaling_convertible_cousin_jeanblanc_laurent_markovian_contagion_cdo_kallsen_muhle_karbe_voss_affine_variance_option_morini_prampolini_risky_funding_dva_liquidity_bessembinder_chan_macro_hedging_futures_premium_itskhoki_mukhin_financial_shock_fx_disconnect_gobet_menozzi_stopped_diffusion_boundary_shift_daniel_hirshleifer_sun_behavioral_pead_fin_factors_goettler_parlour_rajan_dynamic_limit_order_market_fan_liao_mincheva_poet_threshold_factor_cov_lustig_van_nieuwerburgh_housing_collateral_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let cm = ql_curves::evaluate_corradin_maddaloni_special_repo_scarcity_basis(
        &ql_curves::CorradinMaddaloniSpecialRepoSpec {
            general_collateral_repo_rate_bps: x0 * 25.0 + 340.0,
            central_bank_qe_holding_share: x1 * 0.04 + 0.34,
            dealer_short_covering_intensity: x2 * 0.03 + 0.28,
            fail_to_deliver_penalty_bps: x3 * 20.0 + 250.0,
            securities_lending_fee_cap_bps: x0 * 8.0 + 85.0,
        },
    );

    let bk = ql_fixed_income::evaluate_brennan_kraus_volatility_signaling_convertible(
        &ql_fixed_income::BrennanKrausSignalingConvertibleSpec {
            true_firm_asset_volatility: x0 * 0.03 + 0.32,
            market_prior_volatility: x1 * 0.025 + 0.24,
            straight_debt_face_value: x2 * 5.0 + 82.0,
            conversion_dilution_fraction: x3 * 0.03 + 0.26,
            risk_free_discount_factor: x0 * 0.02 + 0.86,
        },
    );

    let cjl = ql_credit::evaluate_cousin_jeanblanc_laurent_markovian_contagion_cdo(
        &ql_credit::CousinJeanblancLaurentMarkovianCdoSpec {
            baseline_default_intensity: x0 * 0.002 + 0.018,
            contagion_amplification_beta: x1 * 0.04 + 0.36,
            realized_default_fraction: x2 * 0.005 + 0.045,
            tranche_attachment_point: x3 * 0.008 + 0.07,
            index_cds_spread_sensitivity: x0 * 0.03 + 0.28,
        },
    );

    let kmkv = ql_vol::evaluate_kallsen_muhle_karbe_voss_affine_variance_option(
        &ql_vol::KallsenMuhleKarbeVossVarianceOptionSpec {
            initial_instantaneous_variance: x0 * 0.005 + 0.042,
            long_run_mean_variance: x1 * 0.005 + 0.048,
            vol_of_variance_eta: x2 * 0.04 + 0.44,
            jump_quartic_cumulant_k4: x3 * 0.0004 + 0.0035,
            variance_option_strike: x0 * 0.003 + 0.044,
        },
    );

    let mp = ql_xva::evaluate_morini_prampolini_risky_funding_dva_liquidity(
        &ql_xva::MoriniPrampoliniRiskyFundingSpec {
            positive_asset_exposure: x0 * 0.006 + 0.058,
            negative_liability_exposure: x1 * 0.005 + 0.046,
            bank_default_intensity_bps: x2 * 10.0 + 95.0,
            bank_funding_liquidity_basis_bps: x3 * 4.0 + 38.0,
            bank_recovery_rate: x0 * 0.04 + 0.40,
        },
    );

    let bc = ql_commodities::evaluate_bessembinder_chan_macro_hedging_futures_premium(
        &ql_commodities::BessembinderChanFuturesPremiumSpec {
            treasury_bill_yield: x0 * 0.004 + 0.042,
            junk_bond_default_spread: x1 * 0.002 + 0.018,
            aggregate_dividend_yield: x2 * 0.003 + 0.026,
            commercial_net_short_hedging: x3 * 0.03 + 0.24,
            macro_default_spread_beta: x0 * 0.12 + 1.35,
        },
    );

    let im = ql_fx::evaluate_itskhoki_mukhin_financial_shock_fx_disconnect(
        &ql_fx::ItskhokiMukhinFxDisconnectSpec {
            noise_trader_currency_demand_shock: x0 * 0.005 + 0.045,
            intermediary_risk_bearing_friction: x1 * 0.03 + 0.28,
            trade_openness_gamma: x2 * 0.01 + 0.12,
            financial_shock_persistence_rho: x3 * 0.02 + 0.88,
            interest_rate_differential: x0 * 0.002 + 0.015,
        },
    );

    let gm = ql_exotics::evaluate_gobet_menozzi_stopped_diffusion_boundary_shift(
        &ql_exotics::GobetMenozziBoundaryShiftSpec {
            continuous_barrier_option_price: x0 * 0.6 + 7.45,
            boundary_normal_volatility: x1 * 0.025 + 0.24,
            monitoring_time_step_dt: x2 * 0.0005 + 0.004,
            boundary_normal_gradient: x3 * 0.15 + 1.65,
            boundary_local_drift_curvature: x0 * 0.01 + 0.08,
        },
    );

    let dhs = ql_portfolio::evaluate_daniel_hirshleifer_sun_behavioral_pead_fin_factors(
        &ql_portfolio::DanielHirshleiferSunBehavioralSpec {
            market_beta: x0 * 0.08 + 1.02,
            pead_inattention_beta: x1 * 0.05 + 0.45,
            fin_overconfidence_beta: x2 * 0.06 + 0.58,
            earnings_surprise_premia: x3 * 0.006 + 0.062,
            financing_mispricing_premia: x0 * 0.008 + 0.078,
        },
    );

    let gpr = ql_portfolio::evaluate_goettler_parlour_rajan_dynamic_limit_order_market(
        &ql_portfolio::GoettlerParlourRajanDynamicLobSpec {
            trader_private_valuation_gain_bps: x0 * 1.5 + 16.0,
            fundamental_innovation_volatility_bps: x1 * 0.8 + 8.5,
            quoted_spread_width_bps: x2 * 1.0 + 11.0,
            best_quote_queue_depth: x3 * 0.4 + 4.2,
            arrival_discount_factor: x0 * 0.015 + 0.92,
        },
    );

    let flm = ql_dml::evaluate_fan_liao_mincheva_poet_threshold_factor_cov(
        &ql_dml::FanLiaoMinchevaPoetCovSpec {
            spiked_factor_eigenvalue: x0 * 0.04 + 0.42,
            idiosyncratic_diagonal_variance: x1 * 0.003 + 0.028,
            off_diagonal_residual_cov: x2 * 0.001 + 0.0085,
            poet_convergence_rate_omega: x3 * 0.01 + 0.095,
            adaptive_threshold_constant: x0 * 0.05 + 0.55,
        },
    );

    let lvn = ql_models::evaluate_lustig_van_nieuwerburgh_housing_collateral_sdf(
        &ql_models::LustigVanNieuwerburghHousingSdfConfig {
            housing_collateral_ratio_my: x0 * 0.03 + 0.34,
            aggregate_consumption_volatility: x1 * 0.002 + 0.018,
            idiosyncratic_income_dispersion: x2 * 0.015 + 0.14,
            household_risk_aversion: x3 * 0.5 + 7.5,
            housing_expenditure_share: x0 * 0.02 + 0.22,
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

def_dual4_benchmark! { benchmark_corradin_maddaloni_special_repo_scarcity_brennan_kraus_volatility_signaling_convertible_cousin_jeanblanc_laurent_markovian_contagion_cdo_kallsen_muhle_karbe_voss_affine_variance_option_morini_prampolini_risky_funding_dva_liquidity_bessembinder_chan_macro_hedging_futures_premium_itskhoki_mukhin_financial_shock_fx_disconnect_gobet_menozzi_stopped_diffusion_boundary_shift_daniel_hirshleifer_sun_behavioral_pead_fin_factors_goettler_parlour_rajan_dynamic_limit_order_market_fan_liao_mincheva_poet_threshold_factor_cov_lustig_van_nieuwerburgh_housing_collateral_sdf => "106_corradin_maddaloni_special_repo_scarcity_brennan_kraus_volatility_signaling_convertible_cousin_jeanblanc_laurent_markovian_contagion_cdo_kallsen_muhle_karbe_voss_affine_variance_option_morini_prampolini_risky_funding_dva_liquidity_bessembinder_chan_macro_hedging_futures_premium_itskhoki_mukhin_financial_shock_fx_disconnect_gobet_menozzi_stopped_diffusion_boundary_shift_daniel_hirshleifer_sun_behavioral_pead_fin_factors_goettler_parlour_rajan_dynamic_limit_order_market_fan_liao_mincheva_poet_threshold_factor_cov_lustig_van_nieuwerburgh_housing_collateral_sdf", "Corradin-Maddaloni-Special-Repo / Brennan-Kraus-Signaling-CB / CJL-Markovian-Contagion-CDO / KMKV-Affine-Variance-Option / Morini-Prampolini-Risky-Funding / Bessembinder-Chan-Futures-Prem / Itskhoki-Mukhin-FX-Disconnect / Gobet-Menozzi-Boundary-Shift / DHS-Behavioral-PEAD-FIN / GPR-Dynamic-Limit-Order-Book / FLM-POET-Factor-Covariance / LVN-Housing-Collateral-SDF AD", 1e-3, corradin_maddaloni_special_repo_scarcity_brennan_kraus_volatility_signaling_convertible_cousin_jeanblanc_laurent_markovian_contagion_cdo_kallsen_muhle_karbe_voss_affine_variance_option_morini_prampolini_risky_funding_dva_liquidity_bessembinder_chan_macro_hedging_futures_premium_itskhoki_mukhin_financial_shock_fx_disconnect_gobet_menozzi_stopped_diffusion_boundary_shift_daniel_hirshleifer_sun_behavioral_pead_fin_factors_goettler_parlour_rajan_dynamic_limit_order_market_fan_liao_mincheva_poet_threshold_factor_cov_lustig_van_nieuwerburgh_housing_collateral_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn rudebusch_wu_macro_taylor_yield_curve_duarte_mortgage_convexity_hedging_vol_berndt_douglas_duffie_ferguson_cds_risk_premium_alos_leon_vives_short_time_mallavin_skew_duffie_huang_asymmetric_defaultable_swap_benth_kallsen_meyer_brandis_non_gaussian_ou_electricity_maggiori_neiman_schreger_currency_capital_allocation_di_graziano_rogers_markov_modulated_cliquet_chopra_ziemba_mean_variance_estimation_sensitivity_basak_shapiro_var_risk_management_horizon_christensen_kinnebrock_podolskij_pre_averaging_cov_gourio_time_varying_disaster_business_cycle_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let rw = ql_curves::evaluate_rudebusch_wu_macro_taylor_yield_curve(
        &ql_curves::RudebuschWuMacroTaylorYieldSpec {
            perceived_inflation_target_level: x0 * 0.003 + 0.025,
            inflation_gap_deviation: x1 * 0.002 + 0.012,
            macroeconomic_output_gap: x2 * 0.002 + 0.008,
            policy_rate_smoothing_rho: x3 * 0.03 + 0.76,
            cyclical_risk_price_lambda: x0 * 0.04 + 0.34,
        },
    );

    let dua = ql_fixed_income::evaluate_duarte_mortgage_convexity_hedging_volatility(
        &ql_fixed_income::DuarteMortgageConvexityVolSpec {
            fundamental_rate_volatility_bps: x0 * 8.0 + 85.0,
            aggregate_mbs_negative_convexity: x1 * 0.15 + 1.65,
            active_dealer_hedging_share: x2 * 0.04 + 0.44,
            dealer_risk_absorption_friction: x3 * 0.05 + 0.52,
            refinancing_cusp_distance: x0 * 0.04 + 0.35,
        },
    );

    let bddf = ql_credit::evaluate_berndt_douglas_duffie_ferguson_cds_risk_premium(
        &ql_credit::BerndtDouglasDuffieFergusonCdsSpec {
            physical_edf_intensity_bps: x0 * 6.0 + 58.0,
            physical_loss_given_default: x1 * 0.04 + 0.56,
            diffusive_intensity_risk_multiplier: x2 * 0.15 + 1.65,
            jump_at_default_sdf_factor: x3 * 0.12 + 1.48,
            credit_cycle_volatility_factor: x0 * 0.03 + 0.24,
        },
    );

    let alv = ql_vol::evaluate_alos_leon_vives_short_time_malliavin_skew(
        &ql_vol::AlosLeonVivesShortTimeSkewSpec {
            spot_instantaneous_volatility: x0 * 0.02 + 0.20,
            malliavin_vol_of_vol_rho_nu: x1 * -0.05 - 0.58,
            hurst_regularity_exponent: x2 * 0.02 + 0.14,
            levy_jump_skew_contribution: x3 * -0.02 - 0.18,
            short_maturity_tau: x0 * 0.005 + 0.04,
        },
    );

    let dh = ql_xva::evaluate_duffie_huang_asymmetric_defaultable_swap(
        &ql_xva::DuffieHuangAsymmetricSwapSpec {
            default_free_swap_rate_bps: x0 * 20.0 + 380.0,
            party_a_credit_spread_bps: x1 * 5.0 + 45.0,
            party_b_credit_spread_bps: x2 * 15.0 + 165.0,
            swap_rate_volatility: x3 * 0.02 + 0.22,
            swap_duration_exposure_factor: x0 * 0.015 + 0.14,
        },
    );

    let bkmb = ql_commodities::evaluate_benth_kallsen_meyer_brandis_non_gaussian_ou_electricity(
        &ql_commodities::BenthKallsenMeyerBrandisPowerSpec {
            base_load_ou_level: x0 * 4.0 + 46.0,
            spike_subordinator_level: x1 * 1.5 + 14.0,
            spike_reversion_speed_lambda2: x2 * 1.5 + 18.0,
            spike_jump_intensity: x3 * 1.2 + 12.0,
            mean_spike_jump_size: x0 * 2.0 + 22.0,
        },
    );

    let mns = ql_fx::evaluate_maggiori_neiman_schreger_currency_capital_allocation(
        &ql_fx::MaggioriNeimanSchregerCurrencyAllocSpec {
            investor_home_currency_bias: x0 * 0.03 + 0.78,
            issuer_fx_hedging_cost_bps: x1 * 6.0 + 65.0,
            global_dollar_portfolio_share: x2 * 0.04 + 0.64,
            firm_international_size_factor: x3 * 0.15 + 1.45,
            local_currency_yield_spread_bps: x0 * 15.0 + 185.0,
        },
    );

    let dgr = ql_exotics::evaluate_di_graziano_rogers_markov_modulated_cliquet(
        &ql_exotics::DiGrazianoRogersMarkovCliquetSpec {
            calm_regime_volatility: x0 * 0.015 + 0.15,
            stressed_regime_volatility: x1 * 0.035 + 0.38,
            calm_to_stressed_intensity_q12: x2 * 0.06 + 0.65,
            stressed_to_calm_intensity_q21: x3 * 0.15 + 1.85,
            periodic_cliquet_cap_strike: x0 * 0.006 + 0.07,
        },
    );

    let cz = ql_portfolio::evaluate_chopra_ziemba_mean_variance_estimation_sensitivity(
        &ql_portfolio::ChopraZiembaEstimationSensitivitySpec {
            mean_return_error_sigma: x0 * 0.002 + 0.024,
            variance_error_sigma: x1 * 0.002 + 0.018,
            covariance_error_sigma: x2 * 0.0015 + 0.015,
            investor_risk_aversion_gamma: x3 * 0.4 + 5.0,
            oracle_portfolio_sharpe_ratio: x0 * 0.05 + 0.65,
        },
    );

    let bs_var = ql_portfolio::evaluate_basak_shapiro_var_risk_management_horizon(
        &ql_portfolio::BasakShapiroVarRiskManagementSpec {
            unconstrained_merton_weight: x0 * 0.05 + 0.62,
            var_constraint_tightness: x1 * 0.04 + 0.35,
            var_exception_probability_alpha: x2 * 0.003 + 0.025,
            risky_asset_volatility: x3 * 0.02 + 0.19,
            limited_expected_loss_weight: x0 * 0.04 + 0.42,
        },
    );

    let ckp = ql_dml::evaluate_christensen_kinnebrock_podolskij_pre_averaging_cov(
        &ql_dml::ChristensenKinnebrockPodolskijPreAvgSpec {
            raw_pre_averaged_covariation: x0 * 0.00003 + 0.00034,
            microstructure_noise_variance: x1 * 0.000005 + 0.000045,
            pre_averaging_bandwidth_theta: x2 * 0.05 + 0.65,
            refresh_time_sample_count: x3 * 120.0 + 1600.0,
            psd_modulation_floor: x0 * 0.000002 + 0.000018,
        },
    );

    let gou = ql_models::evaluate_gourio_time_varying_disaster_business_cycle_sdf(
        &ql_models::GourioDisasterBusinessCycleSdfConfig {
            disaster_arrival_probability: x0 * 0.002 + 0.018,
            disaster_capital_destruction_fraction: x1 * 0.03 + 0.32,
            epstein_zin_risk_aversion: x2 * 0.4 + 6.5,
            intertemporal_elasticity_psi: x3 * 0.15 + 1.8,
            corporate_leverage_ratio: x0 * 0.04 + 0.42,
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

def_dual4_benchmark! { benchmark_rudebusch_wu_macro_taylor_yield_curve_duarte_mortgage_convexity_hedging_vol_berndt_douglas_duffie_ferguson_cds_risk_premium_alos_leon_vives_short_time_mallavin_skew_duffie_huang_asymmetric_defaultable_swap_benth_kallsen_meyer_brandis_non_gaussian_ou_electricity_maggiori_neiman_schreger_currency_capital_allocation_di_graziano_rogers_markov_modulated_cliquet_chopra_ziemba_mean_variance_estimation_sensitivity_basak_shapiro_var_risk_management_horizon_christensen_kinnebrock_podolskij_pre_averaging_cov_gourio_time_varying_disaster_business_cycle_sdf => "107_rudebusch_wu_macro_taylor_yield_curve_duarte_mortgage_convexity_hedging_vol_berndt_douglas_duffie_ferguson_cds_risk_premium_alos_leon_vives_short_time_mallavin_skew_duffie_huang_asymmetric_defaultable_swap_benth_kallsen_meyer_brandis_non_gaussian_ou_electricity_maggiori_neiman_schreger_currency_capital_allocation_di_graziano_rogers_markov_modulated_cliquet_chopra_ziemba_mean_variance_estimation_sensitivity_basak_shapiro_var_risk_management_horizon_christensen_kinnebrock_podolskij_pre_averaging_cov_gourio_time_varying_disaster_business_cycle_sdf", "Rudebusch-Wu-Macro-Taylor-Yield / Duarte-Mortgage-Convexity-Vol / BDDF-Corporate-CDS-Premia / ALV-Malliavin-Short-Time-Skew / Duffie-Huang-Asymmetric-Swap / BKMB-Non-Gaussian-OU-Power / MNS-Currency-Capital-Alloc / DGR-Markov-Modulated-Cliquet / Chopra-Ziemba-MV-Sensitivity / Basak-Shapiro-VaR-Risk-Shifting / CKP-Pre-Averaging-Realized-Cov / Gourio-Disaster-Cycle-SDF AD", 1e-3, rudebusch_wu_macro_taylor_yield_curve_duarte_mortgage_convexity_hedging_vol_berndt_douglas_duffie_ferguson_cds_risk_premium_alos_leon_vives_short_time_mallavin_skew_duffie_huang_asymmetric_defaultable_swap_benth_kallsen_meyer_brandis_non_gaussian_ou_electricity_maggiori_neiman_schreger_currency_capital_allocation_di_graziano_rogers_markov_modulated_cliquet_chopra_ziemba_mean_variance_estimation_sensitivity_basak_shapiro_var_risk_management_horizon_christensen_kinnebrock_podolskij_pre_averaging_cov_gourio_time_varying_disaster_business_cycle_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn eisenschmidt_tapking_interbank_liquidity_basis_king_mauer_callable_bond_refunding_efficiency_duffie_eckner_horel_saita_frailty_correlated_default_cont_kokholm_spot_variance_levy_varswap_dumitrescu_quenez_sulem_defaultable_game_bsde_xva_lucia_schwartz_seasonal_nordic_power_futures_du_im_schreger_us_treasury_cip_convenience_roberts_shortland_time_dependent_hazard_barrier_chordia_roll_subrahmanyam_liquidity_commonality_handa_schwartz_limit_order_compensating_spread_podolskij_ziggel_truncated_power_jump_test_gomes_jermann_schmid_sticky_nominal_debt_leverage_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let et = ql_curves::evaluate_eisenschmidt_tapking_interbank_liquidity_basis(
        &ql_curves::EisenschmidtTapkingInterbankBasisSpec {
            borrower_default_probability: x0 * 0.001 + 0.008,
            lender_liquidity_shock_prob: x1 * 0.03 + 0.24,
            lender_refinancing_surcharge_bps: x2 * 12.0 + 145.0,
            central_bank_collateral_haircut: x3 * 0.02 + 0.18,
            money_market_tenor_years: x0 * 0.03 + 0.25,
        },
    );

    let km = ql_fixed_income::evaluate_king_mauer_callable_bond_refunding_efficiency(
        &ql_fixed_income::KingMauerCallableRefundingSpec {
            straight_bond_market_value: x0 * 2.0 + 108.5,
            effective_call_price: x1 * 1.0 + 103.2,
            refunding_transaction_cost: x2 * 0.15 + 1.45,
            yield_volatility_sigma: x3 * 0.02 + 0.18,
            credit_upgrade_refunding_incentive: x0 * 0.04 + 0.35,
        },
    );

    let dehs = ql_credit::evaluate_duffie_eckner_horel_saita_frailty_correlated_default(
        &ql_credit::DuffieEcknerHorelSaitaFrailtySpec {
            observable_covariate_hazard: x0 * 0.002 + 0.014,
            posterior_frailty_factor_mean: x1 * 0.04 + 0.35,
            posterior_frailty_variance: x2 * 0.03 + 0.22,
            frailty_loading_gamma: x3 * 0.06 + 0.68,
            portfolio_tail_loss_threshold: x0 * 0.01 + 0.10,
        },
    );

    let ck = ql_vol::evaluate_cont_kokholm_spot_variance_levy_varswap(
        &ql_vol::ContKokholmLevyVarSwapSpec {
            initial_forward_variance_swap: x0 * 0.005 + 0.044,
            diffusive_vol_of_variance: x1 * 0.06 + 0.62,
            variance_jump_intensity: x2 * 0.12 + 1.25,
            mean_variance_jump_size: x3 * 0.03 + 0.28,
            co_jump_leverage_correlation: x0 * -0.04 - 0.74,
        },
    );

    let dqs = ql_xva::evaluate_dumitrescu_quenez_sulem_defaultable_game_bsde_xva(
        &ql_xva::DumitrescuQuenezSulemGameBsdeSpec {
            continuation_derivative_value: x0 * 1.5 + 102.4,
            holder_lower_exercise_obstacle: x1 * 1.0 + 98.5,
            issuer_upper_cancellation_obstacle: x2 * 1.2 + 106.2,
            bilateral_default_intensity_bps: x3 * 15.0 + 155.0,
            imperfect_funding_spread_bps: x0 * 5.0 + 48.0,
        },
    );

    let ls = ql_commodities::evaluate_lucia_schwartz_seasonal_nordic_power_futures(
        &ql_commodities::LuciaSchwartzNordicPowerFuturesSpec {
            deterministic_seasonal_level: x0 * 3.0 + 42.0,
            short_term_deviation_x: x1 * 1.0 + 8.5,
            long_term_equilibrium_epsilon: x2 * 2.5 + 34.0,
            short_term_reversion_kappa: x3 * 0.3 + 3.2,
            market_price_of_short_risk_lambda: x0 * -0.04 - 0.35,
        },
    );

    let dis = ql_fx::evaluate_du_im_schreger_us_treasury_cip_convenience(
        &ql_fx::DuImSchregerTreasuryPremiumSpec {
            foreign_sovereign_yield_bps: x0 * 20.0 + 245.0,
            us_treasury_yield_bps: x1 * 15.0 + 385.0,
            fx_swap_implied_rate_diff_bps: x2 * -15.0 - 175.0,
            sovereign_cds_differential_bps: x3 * 2.0 + 18.0,
            cip_intermediary_friction_bps: x0 * 3.0 + 24.0,
        },
    );

    let rs = ql_exotics::evaluate_roberts_shortland_time_dependent_hazard_barrier(
        &ql_exotics::RobertsShortlandHazardBarrierSpec {
            log_distance_to_barrier_b: x0 * 0.02 + 0.18,
            integrated_variance_vt: x1 * 0.005 + 0.045,
            operational_boundary_slope: x2 * -0.04 - 0.32,
            operational_boundary_curvature: x3 * 0.02 + 0.14,
            vanilla_european_option_value: x0 * 0.8 + 9.20,
        },
    );

    let crs = ql_portfolio::evaluate_chordia_roll_subrahmanyam_liquidity_commonality(
        &ql_portfolio::ChordiaRollSubrahmanyamCommonalitySpec {
            market_spread_change_bps: x0 * 0.6 + 6.5,
            industry_spread_change_bps: x1 * 0.5 + 4.8,
            market_liquidity_beta: x2 * 0.08 + 0.84,
            industry_liquidity_beta: x3 * 0.05 + 0.52,
            market_downturn_inventory_shock: x0 * 0.003 + 0.022,
        },
    );

    let hs = ql_portfolio::evaluate_handa_schwartz_limit_order_compensating_spread(
        &ql_portfolio::HandaSchwartzLimitOrderSpec {
            limit_order_distance_bps: x0 * 1.2 + 14.0,
            transitory_liquidity_vol_bps: x1 * 2.0 + 22.0,
            permanent_information_vol_bps: x2 * 1.2 + 12.0,
            non_execution_chase_cost_bps: x3 * 0.8 + 9.5,
            monitoring_horizon: x0 * 0.1 + 1.0,
        },
    );

    let pz = ql_dml::evaluate_podolskij_ziggel_truncated_power_jump_test(
        &ql_dml::PodolskijZiggelTruncatedJumpSpec {
            raw_power_variation_v2: x0 * 0.00004 + 0.00038,
            truncated_continuous_variation_t2: x1 * 0.00002 + 0.00024,
            truncated_quarticity_t4: x2 * 0.000008 + 0.000085,
            wild_bootstrap_eta_variance: x3 * 0.04 + 0.36,
            sampling_frequency_n: x0 * 30.0 + 390.0,
        },
    );

    let gjs = ql_models::evaluate_gomes_jermann_schmid_sticky_nominal_debt_leverage_sdf(
        &ql_models::GomesJermannSchmidStickyLeverageSdfConfig {
            nominal_debt_to_output_ratio: x0 * 0.04 + 0.46,
            unanticipated_deflation_shock: x1 * 0.002 + 0.018,
            debt_maturity_stickiness: x2 * 0.03 + 0.82,
            default_overhang_sensitivity: x3 * 0.04 + 0.38,
            sdf_real_kernel_volatility: x0 * 0.04 + 0.44,
        },
    );

    et.total_unsecured_ibor_ois_basis_bps * 0.01
        + km.callable_bond_equilibrium_price * 0.02
        + dehs.frailty_senior_tail_loss_bps * 0.01
        + ck.fair_vix_futures_rate * 5.0
        + dqs.equilibrium_game_option_value * 0.02
        + ls.power_futures_price * 0.02
        + dis.net_sovereign_specialness_bps * 0.02
        + rs.time_dependent_knockout_price * 0.1
        + crs.total_forecasted_spread_shift_bps * 0.05
        + hs.net_limit_order_expected_return_bps * 0.05
        + pz.standardized_pz_jump_statistic * 0.1
        + gjs.sticky_leverage_equity_premium_bps * 0.002
}

def_dual4_benchmark! { benchmark_eisenschmidt_tapking_interbank_liquidity_basis_king_mauer_callable_bond_refunding_efficiency_duffie_eckner_horel_saita_frailty_correlated_default_cont_kokholm_spot_variance_levy_varswap_dumitrescu_quenez_sulem_defaultable_game_bsde_xva_lucia_schwartz_seasonal_nordic_power_futures_du_im_schreger_us_treasury_cip_convenience_roberts_shortland_time_dependent_hazard_barrier_chordia_roll_subrahmanyam_liquidity_commonality_handa_schwartz_limit_order_compensating_spread_podolskij_ziggel_truncated_power_jump_test_gomes_jermann_schmid_sticky_nominal_debt_leverage_sdf => "108_eisenschmidt_tapking_interbank_liquidity_basis_king_mauer_callable_bond_refunding_efficiency_duffie_eckner_horel_saita_frailty_correlated_default_cont_kokholm_spot_variance_levy_varswap_dumitrescu_quenez_sulem_defaultable_game_bsde_xva_lucia_schwartz_seasonal_nordic_power_futures_du_im_schreger_us_treasury_cip_convenience_roberts_shortland_time_dependent_hazard_barrier_chordia_roll_subrahmanyam_liquidity_commonality_handa_schwartz_limit_order_compensating_spread_podolskij_ziggel_truncated_power_jump_test_gomes_jermann_schmid_sticky_nominal_debt_leverage_sdf", "Eisenschmidt-Tapking-Interbank-Basis / King-Mauer-Callable-Refunding / DEHS-Frailty-Correlated-Default / Cont-Kokholm-Levy-VarSwap / DQS-Defaultable-Game-BSDE / Lucia-Schwartz-Nordic-Power / DIS-US-Treasury-CIP-Convenience / Roberts-Shortland-Hazard-Barrier / CRS-Liquidity-Commonality / Handa-Schwartz-Limit-Order / Podolskij-Ziggel-Truncated-Jump / GJS-Sticky-Nominal-Debt-SDF AD", 1e-3, eisenschmidt_tapking_interbank_liquidity_basis_king_mauer_callable_bond_refunding_efficiency_duffie_eckner_horel_saita_frailty_correlated_default_cont_kokholm_spot_variance_levy_varswap_dumitrescu_quenez_sulem_defaultable_game_bsde_xva_lucia_schwartz_seasonal_nordic_power_futures_du_im_schreger_us_treasury_cip_convenience_roberts_shortland_time_dependent_hazard_barrier_chordia_roll_subrahmanyam_liquidity_commonality_handa_schwartz_limit_order_compensating_spread_podolskij_ziggel_truncated_power_jump_test_gomes_jermann_schmid_sticky_nominal_debt_leverage_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn chernov_mueller_hidden_survey_inflation_yield_boudoukh_whitelaw_richardson_stanton_mbs_pricing_blanco_brennan_marsh_cds_price_discovery_deuschel_friz_jacquier_violante_tail_smile_armenti_crepey_ccp_default_fund_mva_kva_aid_campi_nguyen_touzi_structural_electricity_bacchetta_van_wincoop_infrequent_fx_portfolio_cariboni_schoutens_levy_napoleon_cliquet_mackinlay_pastor_missing_factor_portfolio_cuoco_he_issaenko_dynamic_var_limit_bollerslev_todorov_li_systemic_jump_tail_beta_favilukis_lin_sticky_wage_operating_leverage_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let cm = ql_curves::evaluate_chernov_mueller_hidden_survey_inflation_yield(
        &ql_curves::ChernovMuellerSurveyInflationYieldSpec {
            real_short_rate_factor: x0 * 0.002 + 0.015,
            yield_spanned_inflation_factor: x1 * 0.003 + 0.024,
            hidden_survey_inflation_factor: x2 * 0.0015 + 0.008,
            survey_factor_risk_price_lambda: x3 * 0.04 + 0.42,
            survey_inflation_persistence_rho: x0 * 0.02 + 0.88,
        },
    );

    let bwrs = ql_fixed_income::evaluate_boudoukh_whitelaw_richardson_stanton_mbs_pricing(
        &ql_fixed_income::BoudoukhWhitelawRichardsonStantonMbsSpec {
            coupon_minus_long_rate_spread: x0 * 0.002 + 0.012,
            yield_curve_slope_factor: x1 * 0.002 + 0.014,
            historical_burnout_state: x2 * 0.04 + 0.35,
            interest_rate_level_vol: x3 * 0.001 + 0.011,
            option_free_mortgage_pv: x0 * 1.5 + 104.8,
        },
    );

    let bbm = ql_credit::evaluate_blanco_brennan_marsh_cds_price_discovery(
        &ql_credit::BlancoBrennanMarshCdsDiscoverySpec {
            cds_par_spread_bps: x0 * 12.0 + 135.0,
            corporate_bond_swap_spread_bps: x1 * 10.0 + 118.0,
            bond_error_correction_lambda: x2 * 0.03 + 0.24,
            cds_error_correction_lambda: x3 * 0.008 + 0.05,
            bond_short_sale_repo_cost_bps: x0 * 1.5 + 12.0,
        },
    );

    let dfjv = ql_vol::evaluate_deuschel_friz_jacquier_violante_tail_smile(
        &ql_vol::DeuschelFrizJacquierViolanteTailSmileSpec {
            extreme_log_moneyness_k: x0 * 0.03 + 0.35,
            leading_rate_function_ik: x1 * 0.04 + 0.42,
            van_vleck_prefactor_ak: x2 * 0.10 + 1.18,
            laplace_curvature_correction_c2: x3 * 0.01 + 0.08,
            option_maturity_years: x0 * 0.05 + 0.50,
        },
    );

    let ac = ql_xva::evaluate_armenti_crepey_ccp_default_fund_mva_kva(
        &ql_xva::ArmentiCrepeyCcpDefaultFundSpec {
            member_initial_margin: x0 * 4.0 + 42.0,
            tail_expected_shortfall_beyond_im: x1 * 2.0 + 18.5,
            initial_margin_funding_spread_bps: x2 * 6.0 + 68.0,
            default_fund_capital_hurdle_rate: x3 * 0.01 + 0.105,
            mutualized_default_fund_share: x0 * 0.015 + 0.14,
        },
    );

    let acnt = ql_commodities::evaluate_aid_campi_nguyen_touzi_structural_electricity(
        &ql_commodities::AidCampiNguyenTouziElectricitySpec {
            residual_electricity_demand_gw: x0 * 2.0 + 62.0,
            available_generation_capacity_gw: x1 * 2.0 + 74.0,
            marginal_fuel_generation_cost: x2 * 3.0 + 48.0,
            peaker_fuel_cost_surcharge: x3 * 4.0 + 55.0,
            capacity_scarcity_curvature: x0 * 0.12 + 1.35,
        },
    );

    let bvw = ql_fx::evaluate_bacchetta_van_wincoop_infrequent_fx_portfolio(
        &ql_fx::BacchettaVanWincoopInfrequentFxSpec {
            interest_rate_differential_bps: x0 * 15.0 + 180.0,
            active_rebalancing_investor_share: x1 * 0.03 + 0.22,
            rate_differential_persistence_rho: x2 * 0.02 + 0.84,
            fx_risk_aversion_variance_product: x3 * 0.04 + 0.36,
            passive_portfolio_drift_factor: x0 * 0.05 + 0.48,
        },
    );

    let cs = ql_exotics::evaluate_cariboni_schoutens_levy_napoleon_cliquet(
        &ql_exotics::CariboniSchoutensLevyNapoleonSpec {
            guaranteed_napoleon_base_coupon: x0 * 0.006 + 0.085,
            diffusive_volatility_sigma: x1 * 0.015 + 0.16,
            downward_jump_intensity: x2 * 0.12 + 1.40,
            mean_downward_jump_severity: x3 * 0.004 + 0.045,
            subperiod_observation_frequency: x0 * 1.0 + 12.0,
        },
    );

    let mp = ql_portfolio::evaluate_mackinlay_pastor_missing_factor_portfolio(
        &ql_portfolio::MacKinlayPastorMissingFactorSpec {
            benchmark_factor_excess_return: x0 * 0.006 + 0.068,
            asset_mispricing_alpha: x1 * 0.003 + 0.022,
            missing_factor_squared_sharpe: x2 * 0.015 + 0.14,
            residual_idiosyncratic_variance: x3 * 0.004 + 0.036,
            sample_history_years: x0 * 1.5 + 15.0,
        },
    );

    let chi = ql_portfolio::evaluate_cuoco_he_issaenko_dynamic_var_limit(
        &ql_portfolio::CuocoHeIssaenkoDynamicVarSpec {
            unconstrained_merton_weight: x0 * 0.05 + 0.68,
            dynamic_var_wealth_limit: x1 * 0.008 + 0.085,
            risky_asset_volatility: x2 * 0.02 + 0.21,
            var_evaluation_horizon: x3 * 0.004 + 0.04,
            wealth_cushion_ratio: x0 * 0.03 + 0.28,
        },
    );

    let btl = ql_dml::evaluate_bollerslev_todorov_li_systemic_jump_tail_beta(
        &ql_dml::BollerslevTodorovLiJumpTailSpec {
            market_left_tail_decay_alpha: x0 * 0.3 + 4.2,
            co_jump_exceedance_intensity: x1 * 0.3 + 3.6,
            idiosyncratic_jump_intensity: x2 * 0.2 + 2.1,
            jump_truncation_threshold_kn: x3 * 0.002 + 0.015,
            tail_scale_ratio_kappa: x0 * 0.1 + 1.24,
        },
    );

    let fl = ql_models::evaluate_favilukis_lin_sticky_wage_operating_leverage_sdf(
        &ql_models::FavilukisLinStickyWageSdfConfig {
            wage_stickiness_fraction: x0 * 0.04 + 0.72,
            labor_cost_to_output_share: x1 * 0.03 + 0.64,
            capital_labor_complementarity: x2 * 0.12 + 1.45,
            aggregate_tfp_volatility: x3 * 0.003 + 0.032,
            sdf_market_price_of_risk: x0 * 0.04 + 0.48,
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

def_dual4_benchmark! { benchmark_chernov_mueller_hidden_survey_inflation_yield_boudoukh_whitelaw_richardson_stanton_mbs_pricing_blanco_brennan_marsh_cds_price_discovery_deuschel_friz_jacquier_violante_tail_smile_armenti_crepey_ccp_default_fund_mva_kva_aid_campi_nguyen_touzi_structural_electricity_bacchetta_van_wincoop_infrequent_fx_portfolio_cariboni_schoutens_levy_napoleon_cliquet_mackinlay_pastor_missing_factor_portfolio_cuoco_he_issaenko_dynamic_var_limit_bollerslev_todorov_li_systemic_jump_tail_beta_favilukis_lin_sticky_wage_operating_leverage_sdf => "109_chernov_mueller_hidden_survey_inflation_yield_boudoukh_whitelaw_richardson_stanton_mbs_pricing_blanco_brennan_marsh_cds_price_discovery_deuschel_friz_jacquier_violante_tail_smile_armenti_crepey_ccp_default_fund_mva_kva_aid_campi_nguyen_touzi_structural_electricity_bacchetta_van_wincoop_infrequent_fx_portfolio_cariboni_schoutens_levy_napoleon_cliquet_mackinlay_pastor_missing_factor_portfolio_cuoco_he_issaenko_dynamic_var_limit_bollerslev_todorov_li_systemic_jump_tail_beta_favilukis_lin_sticky_wage_operating_leverage_sdf", "Chernov-Mueller-Survey-Inflation / BWRS-Multifactor-MBS-Pricing / BBM-CDS-Bond-Price-Discovery / DFJV-Laplace-Tail-Smile / Armenti-Crepey-CCP-Default-Fund / ACNT-Structural-Electricity / BvW-Infrequent-FX-Portfolio / Cariboni-Schoutens-Levy-Napoleon / MacKinlay-Pastor-Missing-Factor / CHI-Dynamic-VaR-Trading-Limit / BTL-Systemic-Jump-Tail-Beta / Favilukis-Lin-Sticky-Wage-SDF AD", 1e-3, chernov_mueller_hidden_survey_inflation_yield_boudoukh_whitelaw_richardson_stanton_mbs_pricing_blanco_brennan_marsh_cds_price_discovery_deuschel_friz_jacquier_violante_tail_smile_armenti_crepey_ccp_default_fund_mva_kva_aid_campi_nguyen_touzi_structural_electricity_bacchetta_van_wincoop_infrequent_fx_portfolio_cariboni_schoutens_levy_napoleon_cliquet_mackinlay_pastor_missing_factor_portfolio_cuoco_he_issaenko_dynamic_var_limit_bollerslev_todorov_li_systemic_jump_tail_beta_favilukis_lin_sticky_wage_operating_leverage_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn taylor_williams_black_swan_libor_ois_basis_constantinides_warrant_convertible_dilution_brigo_pallavicini_torresetti_gpl_cdo_javaheri_wilmott_haug_garch_volswap_convexity_albanese_andersen_fva_shareholder_wealth_transfer_de_roon_nijman_veld_cross_hedging_futures_premium_andersen_bollerslev_diebold_vega_macro_fx_jump_ritchken_stretched_trinomial_barrier_novy_marx_velikov_anomaly_turnover_shrinkage_bouchaud_gefen_potters_wyart_propagator_impact_andersen_bollerslev_huang_continuous_jump_har_jermann_habit_capital_adjustment_cost_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let tw = ql_curves::evaluate_taylor_williams_black_swan_libor_ois_basis(
        &ql_curves::TaylorWilliamsLiborOisBasisSpec {
            bank_panel_cds_spread_bps: x0 * 12.0 + 142.0,
            libor_minus_repo_spread_bps: x1 * 8.0 + 88.0,
            taf_auction_liquidity_ratio: x2 * 0.04 + 0.35,
            ois_expectations_dispersion_bps: x3 * 2.0 + 18.0,
            term_maturity_years: x0 * 0.03 + 0.25,
        },
    );

    let con = ql_fixed_income::evaluate_constantinides_warrant_convertible_dilution(
        &ql_fixed_income::ConstantinidesConvertibleDilutionSpec {
            pre_conversion_firm_value_per_share: x0 * 3.0 + 112.0,
            conversion_strike_per_share: x1 * 2.0 + 95.0,
            equity_dilution_fraction_q: x2 * 0.02 + 0.24,
            common_dividend_yield: x3 * 0.004 + 0.035,
            competitive_holder_dispersion: x0 * 0.03 + 0.80,
        },
    );

    let bpt = ql_credit::evaluate_brigo_pallavicini_torresetti_gpl_cdo(
        &ql_credit::BrigoPallaviciniTorresettiGplCdoSpec {
            idiosyncratic_poisson_intensity: x0 * 0.001 + 0.012,
            sector_cluster_poisson_intensity: x1 * 0.0005 + 0.0045,
            systemic_armageddon_intensity: x2 * 0.0002 + 0.0012,
            portfolio_loss_given_default: x3 * 0.04 + 0.60,
            senior_tranche_attachment: x0 * 0.015 + 0.15,
        },
    );

    let jwh = ql_vol::evaluate_javaheri_wilmott_haug_garch_volswap_convexity(
        &ql_vol::JavaheriWilmottHaugGarchVolSwapSpec {
            spot_instantaneous_variance: x0 * 0.004 + 0.042,
            long_run_equilibrium_variance: x1 * 0.005 + 0.048,
            variance_reversion_speed_kappa: x2 * 0.2 + 2.4,
            garch_proportional_vol_of_var_xi: x3 * 0.08 + 0.85,
            swap_maturity_years: x0 * 0.1 + 1.0,
        },
    );

    let aa = ql_xva::evaluate_albanese_andersen_fva_shareholder_wealth_transfer(
        &ql_xva::AlbaneseAndersenFvaWealthTransferSpec {
            expected_funding_borrowing_exposure: x0 * 5.0 + 65.0,
            expected_funding_lending_exposure: x1 * 4.0 + 40.0,
            bank_unsecured_credit_spread_bps: x2 * 10.0 + 115.0,
            treasury_liquidity_buffer_spread_bps: x3 * 3.0 + 28.0,
            effective_portfolio_duration: x0 * 0.3 + 4.2,
        },
    );

    let drnv = ql_commodities::evaluate_de_roon_nijman_veld_cross_hedging_futures_premium(
        &ql_commodities::DeRoonNijmanVeldCrossHedgingSpec {
            own_commodity_hedging_pressure: x0 * 0.03 + 0.28,
            cross_commodity_hedging_pressure: x1 * 0.025 + 0.22,
            systematic_market_beta: x2 * 0.02 + 0.18,
            own_variance_risk_aversion_product: x3 * 0.015 + 0.16,
            cross_covariance_risk_aversion_product: x0 * 0.01 + 0.095,
        },
    );

    let abdv = ql_fx::evaluate_andersen_bollerslev_diebold_vega_macro_fx_jump(
        &ql_fx::AndersenBollerslevDieboldVegaFxSpec {
            standardized_macro_news_surprise: x0 * 0.15 + 1.65,
            conditional_mean_jump_beta_bps: x1 * 4.0 + 38.0,
            bad_times_uncertainty_regime: x2 * 0.05 + 0.45,
            pre_announcement_fx_vol_bps: x3 * 2.5 + 24.0,
            post_announcement_vol_decay: x0 * 0.04 + 0.68,
        },
    );

    let rit = ql_exotics::evaluate_ritchken_stretched_trinomial_barrier(
        &ql_exotics::RitchkenStretchedTrinomialBarrierSpec {
            log_distance_to_barrier: x0 * 0.015 + 0.16,
            underlying_volatility_sigma: x1 * 0.02 + 0.22,
            option_maturity_years: x2 * 0.05 + 0.50,
            trinomial_step_count: x3 * 6.0 + 80.0,
            vanilla_european_value: x0 * 0.7 + 8.60,
        },
    );

    let nmv = ql_portfolio::evaluate_novy_marx_velikov_anomaly_turnover_shrinkage(
        &ql_portfolio::NovyMarxVelikovAnomalyTurnoverSpec {
            gross_anomaly_alpha_bps: x0 * 6.0 + 68.0,
            monthly_one_way_turnover: x1 * 0.03 + 0.34,
            effective_trading_spread_bps: x2 * 8.0 + 95.0,
            banding_mitigation_width: x3 * 0.025 + 0.25,
            signal_persistence_rho: x0 * 0.03 + 0.78,
        },
    );

    let bgpw = ql_portfolio::evaluate_bouchaud_gefen_potters_wyart_propagator_impact(
        &ql_portfolio::BouchaudGefenPottersWyartPropagatorSpec {
            order_sign_correlation_gamma: x0 * 0.04 + 0.46,
            bare_single_trade_impact_bps: x1 * 0.4 + 4.2,
            metaorder_trade_count: x2 * 10.0 + 120.0,
            market_maker_relaxation_kappa: x3 * 0.02 + 0.18,
            market_maker_spread_bps: x0 * 0.3 + 3.5,
        },
    );

    let abh = ql_dml::evaluate_andersen_bollerslev_huang_continuous_jump_har(
        &ql_dml::AndersenBollerslevHuangHarCjSpec {
            daily_continuous_variation_ct: x0 * 0.003 + 0.032,
            weekly_continuous_variation_cw: x1 * 0.003 + 0.036,
            monthly_continuous_variation_cm: x2 * 0.004 + 0.041,
            daily_realized_jump_variation_jt: x3 * 0.001 + 0.0085,
            jump_hazard_persistence_theta: x0 * 0.03 + 0.28,
        },
    );

    let jer = ql_models::evaluate_jermann_habit_capital_adjustment_cost_sdf(
        &ql_models::JermannHabitCapitalAdjustmentSdfConfig {
            habit_persistence_parameter_b: x0 * 0.02 + 0.82,
            capital_adjustment_curvature: x1 * 0.35 + 4.35,
            productivity_shock_volatility: x2 * 0.002 + 0.018,
            utility_curvature_tau: x3 * 0.4 + 5.0,
            financial_leverage_multiplier: x0 * 0.12 + 1.65,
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

def_dual4_benchmark! { benchmark_taylor_williams_black_swan_libor_ois_basis_constantinides_warrant_convertible_dilution_brigo_pallavicini_torresetti_gpl_cdo_javaheri_wilmott_haug_garch_volswap_convexity_albanese_andersen_fva_shareholder_wealth_transfer_de_roon_nijman_veld_cross_hedging_futures_premium_andersen_bollerslev_diebold_vega_macro_fx_jump_ritchken_stretched_trinomial_barrier_novy_marx_velikov_anomaly_turnover_shrinkage_bouchaud_gefen_potters_wyart_propagator_impact_andersen_bollerslev_huang_continuous_jump_har_jermann_habit_capital_adjustment_cost_sdf => "110_taylor_williams_black_swan_libor_ois_basis_constantinides_warrant_convertible_dilution_brigo_pallavicini_torresetti_gpl_cdo_javaheri_wilmott_haug_garch_volswap_convexity_albanese_andersen_fva_shareholder_wealth_transfer_de_roon_nijman_veld_cross_hedging_futures_premium_andersen_bollerslev_diebold_vega_macro_fx_jump_ritchken_stretched_trinomial_barrier_novy_marx_velikov_anomaly_turnover_shrinkage_bouchaud_gefen_potters_wyart_propagator_impact_andersen_bollerslev_huang_continuous_jump_har_jermann_habit_capital_adjustment_cost_sdf", "Taylor-Williams-LIBOR-OIS-Basis / Constantinides-Convertible-Dilution / BPT-GPL-Multi-Cluster-CDO / JWH-GARCH-VolSwap-Convexity / Albanese-Andersen-FVA-Transfer / dRNV-Cross-Hedging-Futures / ABDV-Macro-Announcement-FX / Ritchken-Stretched-Barrier / NMV-Anomaly-Turnover-Banding / BGPW-Propagator-Price-Impact / ABH-Continuous-Jump-HAR-CJ / Jermann-Habit-Adjustment-SDF AD", 1e-3, taylor_williams_black_swan_libor_ois_basis_constantinides_warrant_convertible_dilution_brigo_pallavicini_torresetti_gpl_cdo_javaheri_wilmott_haug_garch_volswap_convexity_albanese_andersen_fva_shareholder_wealth_transfer_de_roon_nijman_veld_cross_hedging_futures_premium_andersen_bollerslev_diebold_vega_macro_fx_jump_ritchken_stretched_trinomial_barrier_novy_marx_velikov_anomaly_turnover_shrinkage_bouchaud_gefen_potters_wyart_propagator_impact_andersen_bollerslev_huang_continuous_jump_har_jermann_habit_capital_adjustment_cost_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn mcandrews_sarkar_wang_taf_interbank_basis_dunn_spatt_due_on_sale_prepayment_penalty_ericsson_reneby_barrier_corporate_security_friz_gerhold_gulisashvili_sturm_refined_wing_smile_bielecki_cialenco_iyigunler_collateralized_cds_wwr_pilipovic_two_factor_energy_forward_lustig_verdelhan_consumption_currency_carry_boyle_tian_equity_indexed_annuity_cliquet_frost_savarino_empirical_bayes_portfolio_hollifield_miller_sandas_limit_order_tradeoff_mancini_gobbi_threshold_cojump_covariation_tallarini_risk_sensitive_rbc_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let msw = ql_curves::evaluate_mcandrews_sarkar_wang_taf_interbank_basis(
        &ql_curves::McAndrewsSarkarWangTafBasisSpec {
            interbank_cds_spread_bps: x0 * 8.0 + 95.0,
            funding_hoarding_intensity: x1 * 0.06 + 0.65,
            taf_allotment_fraction: x2 * 0.04 + 0.42,
            auction_participation_elasticity: x3 * 0.05 + 0.78,
            ois_rate_volatility_bps: x0 * 3.5 + 38.0,
        },
    );

    let ds = ql_fixed_income::evaluate_dunn_spatt_due_on_sale_prepayment_penalty(
        &ql_fixed_income::DunnSpattMortgageContractingSpec {
            frictionless_par_coupon: x0 * 0.005 + 0.068,
            prepayment_penalty_fraction: x1 * 0.003 + 0.025,
            borrower_mobility_hazard: x2 * 0.01 + 0.11,
            due_on_sale_strictness: x3 * 0.03 + 0.85,
            rate_volatility: x0 * 0.0015 + 0.014,
        },
    );

    let er = ql_credit::evaluate_ericsson_reneby_barrier_corporate_security(
        &ql_credit::EricssonRenebyCorporateSecuritySpec {
            firm_asset_value: x0 * 4.0 + 100.0,
            default_barrier_value: x1 * 2.5 + 58.0,
            asset_volatility: x2 * 0.02 + 0.24,
            risk_free_rate: x3 * 0.004 + 0.042,
            debt_maturity_years: x0 * 0.3 + 5.0,
        },
    );

    let fggs = ql_vol::evaluate_friz_gerhold_gulisashvili_sturm_refined_wing_smile(
        &ql_vol::FrizGerholdGulisashviliSturmWingSpec {
            wing_log_moneyness: x0 * 0.04 + 0.45,
            critical_moment_exponent: x1 * 0.3 + 4.8,
            vol_of_vol: x2 * 0.04 + 0.52,
            spot_vol_correlation: x3 * 0.04 - 0.68,
            maturity_years: x0 * 0.08 + 1.0,
        },
    );

    let bci = ql_xva::evaluate_bielecki_cialenco_iyigunler_collateralized_cds_wwr(
        &ql_xva::BieleckiCialencoIyigunlerCdsWwrSpec {
            reference_default_intensity: x0 * 0.002 + 0.022,
            counterparty_default_intensity: x1 * 0.0015 + 0.015,
            contagion_intensity_multiplier: x2 * 0.3 + 3.4,
            collateralization_fraction: x3 * 0.03 + 0.75,
            cure_period_years: x0 * 0.004 + 0.04,
        },
    );

    let pil = ql_commodities::evaluate_pilipovic_two_factor_energy_forward(
        &ql_commodities::PilipovicTwoFactorEnergySpec {
            spot_price: x0 * 3.0 + 68.0,
            equilibrium_long_term_price: x1 * 2.5 + 62.0,
            spot_mean_reversion_speed: x2 * 0.2 + 2.6,
            risk_neutral_equilibrium_drift: x3 * 0.003 + 0.025,
            spot_volatility: x0 * 0.03 + 0.44,
        },
    );

    let lv = ql_fx::evaluate_lustig_verdelhan_consumption_currency_carry(
        &ql_fx::LustigVerdelhanConsumptionCarrySpec {
            nondurable_consumption_beta: x0 * 0.1 + 1.15,
            durable_consumption_beta: x1 * 0.12 + 1.65,
            market_return_beta: x2 * 0.04 + 0.42,
            consumption_growth_volatility: x3 * 0.0015 + 0.015,
            effective_risk_aversion: x0 * 4.0 + 52.0,
        },
    );

    let bt = ql_exotics::evaluate_boyle_tian_equity_indexed_annuity_cliquet(
        &ql_exotics::BoyleTianEquityIndexedAnnuitySpec {
            risk_free_rate: x0 * 0.004 + 0.045,
            guaranteed_floor_rate: x1 * 0.0015 + 0.015,
            index_volatility: x2 * 0.015 + 0.19,
            annual_cap_rate: x3 * 0.01 + 0.11,
            reset_periods_years: x0 * 0.4 + 7.0,
        },
    );

    let fs = ql_portfolio::evaluate_frost_savarino_empirical_bayes_portfolio(
        &ql_portfolio::FrostSavarinoEmpiricalBayesSpec {
            sample_asset_mean: x0 * 0.008 + 0.095,
            grand_mean_prior: x1 * 0.005 + 0.062,
            sample_pairwise_correlation: x2 * 0.04 + 0.58,
            average_correlation_prior: x3 * 0.03 + 0.36,
            sample_months: x0 * 5.0 + 60.0,
        },
    );

    let hms = ql_portfolio::evaluate_hollifield_miller_sandas_limit_order_tradeoff(
        &ql_portfolio::HollifieldMillerSandasLobSpec {
            quote_distance_ticks: x0 * 0.2 + 2.0,
            execution_probability: x1 * 0.04 + 0.48,
            conditional_pick_off_loss_ticks: x2 * 0.08 + 0.85,
            market_order_half_spread_ticks: x3 * 0.12 + 1.50,
            trader_private_valuation_ticks: x0 * 0.2 + 2.40,
        },
    );

    let mg = ql_dml::evaluate_mancini_gobbi_threshold_cojump_covariation(
        &ql_dml::ManciniGobbiThresholdCovSpec {
            raw_realized_covariation: x0 * 0.00003 + 0.00032,
            truncated_continuous_covariation: x1 * 0.00002 + 0.00021,
            truncated_variance_asset_1: x2 * 0.000025 + 0.00028,
            truncated_variance_asset_2: x3 * 0.00002 + 0.00025,
            threshold_power_exponent: x0 * 0.005 + 0.47,
        },
    );

    let tal = ql_models::evaluate_tallarini_risk_sensitive_rbc_sdf(
        &ql_models::TallariniRiskSensitiveRbcSdfConfig {
            risk_aversion_coefficient: x0 * 4.0 + 45.0,
            subjective_discount_factor: x1 * 0.001 + 0.992,
            productivity_volatility: x2 * 0.0015 + 0.014,
            capital_share: x3 * 0.025 + 0.34,
            productivity_persistence: x0 * 0.008 + 0.95,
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

def_dual4_benchmark! { benchmark_mcandrews_sarkar_wang_taf_interbank_basis_dunn_spatt_due_on_sale_prepayment_penalty_ericsson_reneby_barrier_corporate_security_friz_gerhold_gulisashvili_sturm_refined_wing_smile_bielecki_cialenco_iyigunler_collateralized_cds_wwr_pilipovic_two_factor_energy_forward_lustig_verdelhan_consumption_currency_carry_boyle_tian_equity_indexed_annuity_cliquet_frost_savarino_empirical_bayes_portfolio_hollifield_miller_sandas_limit_order_tradeoff_mancini_gobbi_threshold_cojump_covariation_tallarini_risk_sensitive_rbc_sdf => "111_mcandrews_sarkar_wang_taf_interbank_basis_dunn_spatt_due_on_sale_prepayment_penalty_ericsson_reneby_barrier_corporate_security_friz_gerhold_gulisashvili_sturm_refined_wing_smile_bielecki_cialenco_iyigunler_collateralized_cds_wwr_pilipovic_two_factor_energy_forward_lustig_verdelhan_consumption_currency_carry_boyle_tian_equity_indexed_annuity_cliquet_frost_savarino_empirical_bayes_portfolio_hollifield_miller_sandas_limit_order_tradeoff_mancini_gobbi_threshold_cojump_covariation_tallarini_risk_sensitive_rbc_sdf", "MSW-TAF-Interbank-Basis / Dunn-Spatt-Due-on-Sale-MBS / Ericsson-Reneby-Barrier-Debt / FGGS-Refined-Heston-Wing / BCI-Collateralized-CDS-WWR / Pilipovic-2Factor-Energy / Lustig-Verdelhan-Consumption-FX / Boyle-Tian-EIA-Cliquet-Cap / Frost-Savarino-Empirical-Bayes / HMS-Limit-Order-PickOff / Mancini-Gobbi-Threshold-CoJump / Tallarini-Risk-Sensitive-RBC AD", 1e-3, mcandrews_sarkar_wang_taf_interbank_basis_dunn_spatt_due_on_sale_prepayment_penalty_ericsson_reneby_barrier_corporate_security_friz_gerhold_gulisashvili_sturm_refined_wing_smile_bielecki_cialenco_iyigunler_collateralized_cds_wwr_pilipovic_two_factor_energy_forward_lustig_verdelhan_consumption_currency_carry_boyle_tian_equity_indexed_annuity_cliquet_frost_savarino_empirical_bayes_portfolio_hollifield_miller_sandas_limit_order_tradeoff_mancini_gobbi_threshold_cojump_covariation_tallarini_risk_sensitive_rbc_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn campbell_sunderam_viceira_nominal_bond_hedge_leland_agency_cost_risk_management_debt_buhler_trapp_bond_cds_liquidity_basis_sepp_svjj_realized_variance_option_gregory_german_close_out_convention_xva_cartea_figueroa_mean_reverting_jump_electricity_gourinchas_rey_external_valuation_fx_shepp_maximum_location_joint_density_claim_acerbi_szekely_expected_shortfall_backtest_biais_hillion_spatt_diagonal_order_flow_veraart_jump_quadratic_variation_inference_routledge_zin_generalized_disappointment_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let csv = ql_curves::evaluate_campbell_sunderam_viceira_nominal_bond_hedge(
        &ql_curves::CampbellSunderamViceiraBondRiskSpec {
            inflation_real_covariance_psi: x0 * 0.04 - 0.38,
            permanent_inflation_vol_bps: x1 * 6.0 + 65.0,
            real_sdf_volatility: x2 * 0.03 + 0.42,
            bond_maturity_years: x3 * 0.5 + 10.0,
            real_rate_persistence: x0 * 0.02 + 0.88,
        },
    );

    let lel = ql_fixed_income::evaluate_leland_agency_cost_risk_management_debt(
        &ql_fixed_income::LelandAgencyRiskManagementSpec {
            low_risk_asset_volatility: x0 * 0.015 + 0.20,
            high_risk_asset_volatility: x1 * 0.025 + 0.32,
            corporate_tax_rate: x2 * 0.02 + 0.28,
            bankruptcy_cost_fraction: x3 * 0.02 + 0.25,
            risk_management_efficiency: x0 * 0.04 + 0.65,
        },
    );

    let bt = ql_credit::evaluate_buhler_trapp_bond_cds_liquidity_basis(
        &ql_credit::BuhlerTrappBondCdsLiquidityBasisSpec {
            fundamental_default_intensity_bps: x0 * 12.0 + 145.0,
            bond_illiquidity_spread_bps: x1 * 5.0 + 58.0,
            cds_illiquidity_premium_bps: x2 * 2.0 + 19.0,
            ctd_recovery_dispersion: x3 * 0.015 + 0.14,
            counterparty_default_correlation: x0 * 0.03 + 0.28,
        },
    );

    let sepp = ql_vol::evaluate_sepp_svjj_realized_variance_option(
        &ql_vol::SeppSvjjRealizedVarianceOptionSpec {
            diffusive_expected_variance: x0 * 0.004 + 0.038,
            simultaneous_jump_intensity: x1 * 0.12 + 1.25,
            mean_squared_return_jump: x2 * 0.001 + 0.0085,
            mean_variance_jump_size: x3 * 0.0015 + 0.016,
            variance_option_strike: x0 * 0.004 + 0.052,
        },
    );

    let gg = ql_xva::evaluate_gregory_german_close_out_convention_xva(
        &ql_xva::GregoryGermanCloseOutXvaSpec {
            expected_positive_exposure: x0 * 1.2 + 14.5,
            expected_negative_exposure: x1 * 1.0 + 11.2,
            counterparty_default_prob: x2 * 0.006 + 0.065,
            institution_default_prob: x3 * 0.005 + 0.048,
            replacement_closeout_weight: x0 * 0.04 + 0.72,
        },
    );

    let cf = ql_commodities::evaluate_cartea_figueroa_mean_reverting_jump_electricity(
        &ql_commodities::CarteaFigueroaElectricityJumpSpec {
            deseasonalized_spot_price: x0 * 3.0 + 54.0,
            seasonal_forward_anchor: x1 * 3.0 + 58.0,
            mean_reversion_speed: x2 * 1.0 + 14.5,
            diffusive_volatility: x3 * 0.05 + 0.65,
            jump_compensator_intensity: x0 * 0.04 + 0.42,
        },
    );

    let gr = ql_fx::evaluate_gourinchas_rey_external_valuation_fx(
        &ql_fx::GourinchasReyExternalAdjustmentSpec {
            cyclical_external_imbalance_nxa: x0 * 0.005 - 0.045,
            gross_external_asset_weight: x1 * 0.2 + 2.85,
            fx_valuation_pass_through: x2 * 0.05 + 0.62,
            trade_channel_adjustment_speed: x3 * 0.02 + 0.24,
            exorbitant_privilege_return_wedge: x0 * 0.003 + 0.028,
        },
    );

    let sh = ql_exotics::evaluate_shepp_maximum_location_joint_density_claim(
        &ql_exotics::SheppMaximumLocationBarrierSpec {
            maximum_level_m: x0 * 0.02 + 0.22,
            attainment_time_years: x1 * 0.03 + 0.42,
            log_price_drift: x2 * 0.004 + 0.035,
            volatility_sigma: x3 * 0.02 + 0.24,
            horizon_years: x0 * 0.08 + 1.0,
        },
    );

    let asz = ql_portfolio::evaluate_acerbi_szekely_expected_shortfall_backtest(
        &ql_portfolio::AcerbiSzekelyEsBacktestSpec {
            predicted_es_loss_pct: x0 * 0.25 + 3.45,
            realized_exceedance_mean_loss_pct: x1 * 0.3 + 3.92,
            realized_exceedance_rate: x2 * 0.003 + 0.029,
            nominal_tail_alpha: x3 * 0.002 + 0.025,
            sample_days: x0 * 20.0 + 250.0,
        },
    );

    let bhs = ql_portfolio::evaluate_biais_hillion_spatt_diagonal_order_flow(
        &ql_portfolio::BiaisHillionSpattOrderFlowSpec {
            relative_bid_ask_spread: x0 * 0.2 + 2.2,
            relative_inside_depth: x1 * 0.06 + 0.75,
            diagonal_self_excitation: x2 * 0.04 + 0.44,
            prior_aggressive_trade_intensity: x3 * 0.03 + 0.80,
            baseline_arrival_rate: x0 * 0.3 + 3.5,
        },
    );

    let ver = ql_dml::evaluate_veraart_jump_quadratic_variation_inference(
        &ql_dml::VeraartJumpQuadraticVariationSpec {
            realized_variance_rv: x0 * 0.00004 + 0.00042,
            realized_bipower_variation_bv: x1 * 0.000025 + 0.00028,
            integrated_quarticity_iq: x2 * 0.00000002 + 0.00000018,
            jump_spot_variance_product_vj: x3 * 0.000000015 + 0.00000012,
            intraday_observations: x0 * 25.0 + 390.0,
        },
    );

    let rz = ql_models::evaluate_routledge_zin_generalized_disappointment_sdf(
        &ql_models::RoutledgeZinGeneralizedDisappointmentSdfConfig {
            baseline_curvature_risk_aversion: x0 * 0.2 + 2.5,
            disappointment_penalty_theta: x1 * 0.15 + 1.85,
            disappointment_threshold_delta: x2 * 0.004 + 0.965,
            consumption_growth_volatility: x3 * 0.002 + 0.022,
            recession_transition_probability: x0 * 0.015 + 0.18,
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

def_dual4_benchmark! { benchmark_campbell_sunderam_viceira_nominal_bond_hedge_leland_agency_cost_risk_management_debt_buhler_trapp_bond_cds_liquidity_basis_sepp_svjj_realized_variance_option_gregory_german_close_out_convention_xva_cartea_figueroa_mean_reverting_jump_electricity_gourinchas_rey_external_valuation_fx_shepp_maximum_location_joint_density_claim_acerbi_szekely_expected_shortfall_backtest_biais_hillion_spatt_diagonal_order_flow_veraart_jump_quadratic_variation_inference_routledge_zin_generalized_disappointment_sdf => "112_campbell_sunderam_viceira_nominal_bond_hedge_leland_agency_cost_risk_management_debt_buhler_trapp_bond_cds_liquidity_basis_sepp_svjj_realized_variance_option_gregory_german_close_out_convention_xva_cartea_figueroa_mean_reverting_jump_electricity_gourinchas_rey_external_valuation_fx_shepp_maximum_location_joint_density_claim_acerbi_szekely_expected_shortfall_backtest_biais_hillion_spatt_diagonal_order_flow_veraart_jump_quadratic_variation_inference_routledge_zin_generalized_disappointment_sdf", "CSV-Nominal-Bond-Hedge / Leland-Agency-Risk-Management / Buhler-Trapp-Bond-CDS-Basis / Sepp-SVJJ-Variance-Option / Gregory-German-CloseOut-XVA / Cartea-Figueroa-Jump-Power / Gourinchas-Rey-External-FX / Shepp-Maximum-Location-Claim / Acerbi-Szekely-ES-Backtest / BHS-Diagonal-Order-Flow / Veraart-Jump-QV-Inference / Routledge-Zin-GDA-SDF AD", 1e-3, campbell_sunderam_viceira_nominal_bond_hedge_leland_agency_cost_risk_management_debt_buhler_trapp_bond_cds_liquidity_basis_sepp_svjj_realized_variance_option_gregory_german_close_out_convention_xva_cartea_figueroa_mean_reverting_jump_electricity_gourinchas_rey_external_valuation_fx_shepp_maximum_location_joint_density_claim_acerbi_szekely_expected_shortfall_backtest_biais_hillion_spatt_diagonal_order_flow_veraart_jump_quadratic_variation_inference_routledge_zin_generalized_disappointment_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn gyntelberg_wooldridge_trimmed_interbank_fixing_lewis_convertible_forcing_call_dilution_okane_livesey_base_correlation_tranche_benaim_friz_regular_variation_smile_wing_fujii_takahashi_multi_currency_collateral_choice_cortazar_naranjo_multifactor_oil_futures_sarno_schneider_wagner_affine_fx_risk_premium_boyle_kolkiewicz_tan_segregated_fund_reset_kandel_stambaugh_bayesian_predictive_allocation_seppi_strategic_specialist_limit_order_book_bollerslev_law_tauchen_diversification_cojump_piazzesi_schneider_tuzel_housing_composition_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let gw = ql_curves::evaluate_gyntelberg_wooldridge_trimmed_interbank_fixing(
        &ql_curves::GyntelbergWooldridgeFixingBiasSpec {
            true_unsecured_funding_spread_bps: x0 * 10.0 + 112.0,
            contributor_quote_dispersion_bps: x1 * 3.0 + 28.0,
            stigma_underreporting_intensity: x2 * 0.03 + 0.36,
            tail_trimming_fraction: x3 * 0.02 + 0.25,
            fx_swap_implied_spread_bps: x0 * 12.0 + 134.0,
        },
    );

    let lew = ql_fixed_income::evaluate_lewis_convertible_forcing_call_dilution(
        &ql_fixed_income::LewisConvertibleForcingCallSpec {
            firm_value_per_par: x0 * 4.0 + 118.0,
            contractual_call_price: x1 * 3.0 + 104.0,
            conversion_dilution_share: x2 * 0.02 + 0.22,
            call_notice_volatility_buffer: x3 * 0.008 + 0.085,
            tax_shield_advantage_rate: x0 * 0.015 + 0.18,
        },
    );

    let okl = ql_credit::evaluate_okane_livesey_base_correlation_tranche(
        &ql_credit::OKaneLiveseyBaseCorrelationSpec {
            portfolio_expected_loss: x0 * 0.004 + 0.042,
            attachment_point_ka: x1 * 0.002 + 0.03,
            detachment_point_kd: x2 * 0.005 + 0.07,
            base_correlation_attachment: x3 * 0.02 + 0.21,
            base_correlation_detachment: x0 * 0.03 + 0.34,
        },
    );

    let bf = ql_vol::evaluate_benaim_friz_regular_variation_smile_wing(
        &ql_vol::BenaimFrizRegularVariationSmileSpec {
            extreme_log_moneyness_k: x0 * 0.04 + 0.52,
            tail_regular_variation_index_p: x1 * 0.3 + 3.6,
            regular_variation_prefactor_alpha: x2 * 0.05 - 0.50,
            maturity_years: x3 * 0.06 + 0.75,
            baseline_atm_total_variance: x0 * 0.003 + 0.032,
        },
    );

    let ft = ql_xva::evaluate_fujii_takahashi_multi_currency_collateral_choice(
        &ql_xva::FujiiTakahashiCollateralChoiceSpec {
            expected_collateral_balance: x0 * 4.0 + 42.0,
            foreign_csa_basis_spread_bps: x1 * 2.5 + 24.0,
            csa_basis_volatility_bps: x2 * 3.0 + 32.0,
            mtm_basis_correlation: x3 * 0.04 + 0.38,
            horizon_years: x0 * 0.3 + 5.0,
        },
    );

    let cn = ql_commodities::evaluate_cortazar_naranjo_multifactor_oil_futures(
        &ql_commodities::CortazarNaranjoGaussianOilSpec {
            long_term_log_price_xi1: x0 * 0.04 + 4.22,
            short_term_scarcity_factor_xi2: x1 * 0.01 + 0.085,
            medium_term_curvature_factor_xi3: x2 * 0.005 - 0.035,
            short_factor_reversion_kappa2: x3 * 0.15 + 1.85,
            long_factor_volatility_sigma1: x0 * 0.02 + 0.21,
        },
    );

    let ssw = ql_fx::evaluate_sarno_schneider_wagner_affine_fx_risk_premium(
        &ql_fx::SarnoSchneiderWagnerFxPremiumSpec {
            domestic_kernel_variance_state: x0 * 0.004 + 0.045,
            foreign_kernel_variance_state: x1 * 0.006 + 0.068,
            global_risk_loading_asymmetry: x2 * 0.025 + 0.26,
            interest_rate_differential: x3 * 0.0025 + 0.024,
            global_macro_uncertainty: x0 * 0.1 + 1.15,
        },
    );

    let bkt = ql_exotics::evaluate_boyle_kolkiewicz_tan_segregated_fund_reset(
        &ql_exotics::BoyleKolkiewiczTanResetOptionSpec {
            fund_account_value: x0 * 4.0 + 118.0,
            current_guarantee_floor: x1 * 2.5 + 100.0,
            fund_volatility: x2 * 0.02 + 0.21,
            remaining_maturity_years: x3 * 0.4 + 6.0,
            annual_management_fee: x0 * 0.002 + 0.022,
        },
    );

    let ks = ql_portfolio::evaluate_kandel_stambaugh_bayesian_predictive_allocation(
        &ql_portfolio::KandelStambaughPredictiveAllocationSpec {
            predictive_regression_r_squared: x0 * 0.0025 + 0.024,
            standardized_predictor_deviation: x1 * 0.12 + 1.35,
            unconditional_equity_premium: x2 * 0.005 + 0.064,
            no_predictability_prior_weight: x3 * 0.03 + 0.35,
            relative_risk_aversion: x0 * 0.3 + 4.0,
        },
    );

    let sep = ql_portfolio::evaluate_seppi_strategic_specialist_limit_order_book(
        &ql_portfolio::SeppiStrategicSpecialistLobSpec {
            minimum_tick_size: x0 * 0.004 + 0.05,
            market_order_size_lots: x1 * 0.7 + 8.5,
            public_book_cost_slope: x2 * 0.002 + 0.018,
            specialist_inventory_cost: x3 * 0.001 + 0.012,
            limit_order_submission_cost: x0 * 0.0008 + 0.008,
        },
    );

    let blt = ql_dml::evaluate_bollerslev_law_tauchen_diversification_cojump(
        &ql_dml::BollerslevLawTauchenCojumpSpec {
            index_realized_variance: x0 * 0.00002 + 0.00024,
            index_bipower_variation: x1 * 0.000015 + 0.00017,
            average_constituent_rv: x2 * 0.00005 + 0.00068,
            average_constituent_bv: x3 * 0.00004 + 0.00059,
            constituent_count: x0 * 3.0 + 40.0,
        },
    );

    let pst = ql_models::evaluate_piazzesi_schneider_tuzel_housing_composition_sdf(
        &ql_models::PiazzesiSchneiderTuzelHousingSdfConfig {
            non_housing_expenditure_share: x0 * 0.02 + 0.78,
            intratemporal_substitution_elasticity: x1 * 0.04 + 1.25,
            risk_aversion_gamma: x2 * 1.0 + 12.0,
            consumption_growth_volatility: x3 * 0.0015 + 0.016,
            expenditure_share_volatility: x0 * 0.002 + 0.024,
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

def_dual4_benchmark! { benchmark_gyntelberg_wooldridge_trimmed_interbank_fixing_lewis_convertible_forcing_call_dilution_okane_livesey_base_correlation_tranche_benaim_friz_regular_variation_smile_wing_fujii_takahashi_multi_currency_collateral_choice_cortazar_naranjo_multifactor_oil_futures_sarno_schneider_wagner_affine_fx_risk_premium_boyle_kolkiewicz_tan_segregated_fund_reset_kandel_stambaugh_bayesian_predictive_allocation_seppi_strategic_specialist_limit_order_book_bollerslev_law_tauchen_diversification_cojump_piazzesi_schneider_tuzel_housing_composition_sdf => "113_gyntelberg_wooldridge_trimmed_interbank_fixing_lewis_convertible_forcing_call_dilution_okane_livesey_base_correlation_tranche_benaim_friz_regular_variation_smile_wing_fujii_takahashi_multi_currency_collateral_choice_cortazar_naranjo_multifactor_oil_futures_sarno_schneider_wagner_affine_fx_risk_premium_boyle_kolkiewicz_tan_segregated_fund_reset_kandel_stambaugh_bayesian_predictive_allocation_seppi_strategic_specialist_limit_order_book_bollerslev_law_tauchen_diversification_cojump_piazzesi_schneider_tuzel_housing_composition_sdf", "GW-Trimmed-LIBOR-Fixing / Lewis-Forcing-Call-Convertible / OKane-Livesey-Base-Correlation / Benaim-Friz-Regular-Variation / Fujii-Takahashi-CSA-Choice / Cortazar-Naranjo-Oil-Futures / SSW-Affine-FX-Risk-Premium / BKT-Segregated-Fund-Reset / Kandel-Stambaugh-Predictive / Seppi-Specialist-Hybrid-LOB / BLT-CoJump-Diversification / PST-Housing-Composition-SDF AD", 1e-3, gyntelberg_wooldridge_trimmed_interbank_fixing_lewis_convertible_forcing_call_dilution_okane_livesey_base_correlation_tranche_benaim_friz_regular_variation_smile_wing_fujii_takahashi_multi_currency_collateral_choice_cortazar_naranjo_multifactor_oil_futures_sarno_schneider_wagner_affine_fx_risk_premium_boyle_kolkiewicz_tan_segregated_fund_reset_kandel_stambaugh_bayesian_predictive_allocation_seppi_strategic_specialist_limit_order_book_bollerslev_law_tauchen_diversification_cojump_piazzesi_schneider_tuzel_housing_composition_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn kozicki_tinsley_shifting_endpoint_term_structure_badoer_james_long_term_corporate_gap_filling_packer_zhu_cds_restructuring_clause_premium_kaeck_alexander_non_affine_variance_swap_elouerkhaoui_credit_trigger_csa_xva_paschke_prokopczuk_carma_commodity_spread_mueller_stathopoulos_vedolin_fx_correlation_risk_baldi_caramellino_iovino_sharp_bridge_barrier_bellini_bignozzi_elicitable_expectile_risk_buti_rindi_werner_dark_pool_lob_competition_bibinger_hautsch_malec_reiss_spectral_lmm_covariance_lochstoer_muir_slow_moving_volatility_expectations_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let kt = ql_curves::evaluate_kozicki_tinsley_shifting_endpoint_term_structure(
        &ql_curves::KozickiTinsleyShiftingEndpointSpec {
            perceived_inflation_endpoint: x0 * 0.002 + 0.026,
            cyclical_short_rate_gap: x1 * 0.001 - 0.008,
            cyclical_mean_reversion_speed: x2 * 0.02 + 0.34,
            endpoint_learning_gain: x3 * 0.02 + 0.18,
            recent_inflation_surprise: x0 * 0.001 + 0.011,
        },
    );

    let bj = ql_fixed_income::evaluate_badoer_james_long_term_corporate_gap_filling(
        &ql_fixed_income::BadoerJamesGapFillingBondSpec {
            long_term_treasury_supply_share: x1 * 0.01 + 0.16,
            institutional_duration_demand: x2 * 0.04 + 0.68,
            baseline_30y_credit_spread_bps: x3 * 10.0 + 145.0,
            issuer_asset_duration_years: x0 * 1.5 + 24.0,
            make_whole_call_spread_bps: x1 * 2.0 + 25.0,
        },
    );

    let pz = ql_credit::evaluate_packer_zhu_cds_restructuring_clause_premium(
        &ql_credit::PackerZhuCdsRestructuringSpec {
            xr_baseline_cds_spread_bps: x2 * 8.0 + 125.0,
            restructuring_to_default_hazard_ratio: x3 * 0.03 + 0.42,
            deliverable_bond_price_dispersion: x0 * 0.8 + 11.5,
            deliverable_maturity_cap_years: x1 * 0.4 + 5.0,
            hard_default_recovery_rate: x2 * 0.02 + 0.40,
        },
    );

    let ka = ql_vol::evaluate_kaeck_alexander_non_affine_variance_swap(
        &ql_vol::KaeckAlexanderNonAffineVarSwapSpec {
            initial_variance: x3 * 0.003 + 0.042,
            long_run_variance: x0 * 0.003 + 0.048,
            mean_reversion_speed: x1 * 0.15 + 2.10,
            vol_of_var_scale: x2 * 0.04 + 0.65,
            variance_cev_elasticity: x3 * 0.04 + 0.88,
        },
    );

    let el = ql_xva::evaluate_elouerkhaoui_credit_trigger_csa_xva(
        &ql_xva::ElouerkhaouiCreditTriggerCsaSpec {
            uncollateralized_epe_bps: x0 * 20.0 + 340.0,
            pre_downgrade_threshold_ratio: x1 * 0.04 + 0.65,
            downgrade_trigger_hazard: x2 * 0.01 + 0.14,
            counterparty_default_hazard: x3 * 0.002 + 0.028,
            unsecured_funding_spread: x0 * 0.001 + 0.0135,
        },
    );

    let pp = ql_commodities::evaluate_paschke_prokopczuk_carma_commodity_spread(
        &ql_commodities::PaschkeProkopczukCarmaSpreadSpec {
            front_futures_price: x1 * 4.0 + 76.0,
            fast_autoregressive_root: x2 * 0.12 + 1.85,
            slow_autoregressive_root: x3 * 0.03 + 0.42,
            moving_average_hump_param: x0 * 0.15 + 2.35,
            carma_innovation_volatility: x1 * 0.02 + 0.31,
        },
    );

    let msv = ql_fx::evaluate_mueller_stathopoulos_vedolin_fx_correlation_risk(
        &ql_fx::MuellerStathopoulosVedolinFxCorrSpec {
            pair1_implied_vol: x2 * 0.006 + 0.098,
            pair2_implied_vol: x3 * 0.007 + 0.112,
            cross_pair_implied_vol: x0 * 0.006 + 0.104,
            physical_realized_correlation: x1 * 0.03 + 0.36,
            global_sdf_crash_price: x2 * 0.03 + 0.45,
        },
    );

    let bci = ql_exotics::evaluate_baldi_caramellino_iovino_sharp_bridge_barrier(
        &ql_exotics::BaldiCaramellinoIovinoBarrierSpec {
            initial_log_barrier_distance: x3 * 0.01 + 0.14,
            terminal_log_barrier_distance: x0 * 0.01 + 0.11,
            barrier_curvature_sag: x1 * 0.003 + 0.035,
            diffusion_volatility: x2 * 0.015 + 0.22,
            bridge_horizon_years: x3 * 0.02 + 0.25,
        },
    );

    let bb = ql_portfolio::evaluate_bellini_bignozzi_elicitable_expectile_risk(
        &ql_portfolio::BelliniBignozziExpectileRiskSpec {
            portfolio_loss_mean_pct: x0 * 0.04 + 0.45,
            portfolio_loss_vol_pct: x1 * 0.15 + 2.15,
            loss_tail_skewness: x2 * 0.05 + 0.62,
            expectile_confidence_level: x3 * 0.01 + 0.95,
            candidate_risk_forecast_pct: x0 * 0.25 + 4.10,
        },
    );

    let brw = ql_portfolio::evaluate_buti_rindi_werner_dark_pool_lob_competition(
        &ql_portfolio::ButiRindiWernerDarkPoolSpec {
            lit_book_inside_depth: x1 * 0.12 + 1.65,
            baseline_lit_half_spread_bps: x2 * 0.3 + 4.2,
            fundamental_volatility_bps: x3 * 0.8 + 12.5,
            institutional_patient_share: x0 * 0.03 + 0.44,
            dark_pool_accessibility: x1 * 0.04 + 0.58,
        },
    );

    let bhmr = ql_dml::evaluate_bibinger_hautsch_malec_reiss_spectral_lmm_covariance(
        &ql_dml::BibingerHautschMalecReissLmmSpec {
            low_frequency_spectral_cov: x2 * 6.0 + 92.0,
            high_frequency_spectral_cov: x3 * 8.0 + 118.0,
            microstructure_noise_ratio: x0 * 0.02 + 0.24,
            asynchronous_refresh_gap: x1 * 0.02 + 0.19,
            spectral_block_count: x2 * 4.0 + 64.0,
        },
    );

    let lm = ql_models::evaluate_lochstoer_muir_slow_moving_volatility_expectations_sdf(
        &ql_models::LochstoerMuirVolatilityExpectationsSdfConfig {
            objective_conditional_variance: x3 * 0.003 + 0.036,
            lagged_subjective_variance: x0 * 0.002 + 0.025,
            sticky_updating_gain: x1 * 0.03 + 0.42,
            extrapolative_persistence_wedge: x2 * 0.01 + 0.14,
            effective_risk_aversion: x3 * 0.2 + 3.8,
        },
    );

    kt.distant_10y_forward_rate_bps * 0.02
        + bj.net_30y_corporate_issuance_spread_bps * 0.05
        + pz.restructuring_inclusive_cds_spread_bps * 0.05
        + ka.fair_volswap_vol_pct * 0.20
        + el.net_credit_trigger_xva_bps * 0.04
        + pp.atm_calendar_spread_call_value * 0.25
        + msv.fx_dispersion_strategy_return_pct * 0.25
        + bci.sharp_curved_exit_probability * 2.00
        + bb.coherent_expectile_risk_pct * 0.30
        + brw.equilibrium_lit_half_spread_bps * 0.50
        + bhmr.spectral_lmm_covariance * 0.05
        + lm.medium_horizon_expected_return_pct * 0.25
}

def_dual4_benchmark! { benchmark_kozicki_tinsley_shifting_endpoint_term_structure_badoer_james_long_term_corporate_gap_filling_packer_zhu_cds_restructuring_clause_premium_kaeck_alexander_non_affine_variance_swap_elouerkhaoui_credit_trigger_csa_xva_paschke_prokopczuk_carma_commodity_spread_mueller_stathopoulos_vedolin_fx_correlation_risk_baldi_caramellino_iovino_sharp_bridge_barrier_bellini_bignozzi_elicitable_expectile_risk_buti_rindi_werner_dark_pool_lob_competition_bibinger_hautsch_malec_reiss_spectral_lmm_covariance_lochstoer_muir_slow_moving_volatility_expectations_sdf => "114_kozicki_tinsley_shifting_endpoint_term_structure_badoer_james_long_term_corporate_gap_filling_packer_zhu_cds_restructuring_clause_premium_kaeck_alexander_non_affine_variance_swap_elouerkhaoui_credit_trigger_csa_xva_paschke_prokopczuk_carma_commodity_spread_mueller_stathopoulos_vedolin_fx_correlation_risk_baldi_caramellino_iovino_sharp_bridge_barrier_bellini_bignozzi_elicitable_expectile_risk_buti_rindi_werner_dark_pool_lob_competition_bibinger_hautsch_malec_reiss_spectral_lmm_covariance_lochstoer_muir_slow_moving_volatility_expectations_sdf", "KT-Shifting-Endpoint-Yield / Badoer-James-Gap-Filling-Bond / Packer-Zhu-CDS-Restructuring / Kaeck-Alexander-CEV-VarSwap / Elouerkhaoui-Trigger-CSA-XVA / Paschke-Prokopczuk-CARMA-Spread / MSV-FX-Correlation-Risk / BCI-Sharp-Bridge-Barrier / Bellini-Bignozzi-Expectile / BRW-Dark-Pool-Competition / BHMR-Spectral-LMM-Cov / Lochstoer-Muir-Sticky-Vol-SDF AD", 1e-5, kozicki_tinsley_shifting_endpoint_term_structure_badoer_james_long_term_corporate_gap_filling_packer_zhu_cds_restructuring_clause_premium_kaeck_alexander_non_affine_variance_swap_elouerkhaoui_credit_trigger_csa_xva_paschke_prokopczuk_carma_commodity_spread_mueller_stathopoulos_vedolin_fx_correlation_risk_baldi_caramellino_iovino_sharp_bridge_barrier_bellini_bignozzi_elicitable_expectile_risk_buti_rindi_werner_dark_pool_lob_competition_bibinger_hautsch_malec_reiss_spectral_lmm_covariance_lochstoer_muir_slow_moving_volatility_expectations_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn gefang_koop_potter_libor_ois_decomposition_fuster_lo_willen_intermediary_mortgage_spread_schonbucher_schubert_copula_intensity_jump_forde_jacquier_lee_small_time_heston_smile_bielecki_rutkowski_hedger_funding_collateral_bsde_sockin_xiong_informational_friction_commodity_futures_coffey_hrung_sarkar_capital_constraint_cip_hardy_regime_switching_gmmb_ratchet_pukthuanthong_roll_subrahmanyam_cca_factor_protocol_ohara_high_frequency_quote_to_trade_toxicity_boswijk_laeven_lalu_self_exciting_jump_test_constantinides_ghosh_household_skewness_lrr_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let gkp = ql_curves::evaluate_gefang_koop_potter_libor_ois_decomposition(
        &ql_curves::GefangKoopPotterLiborOisSpec {
            bank_cds_spread_bps: x0 * 10.0 + 135.0,
            repo_gc_liquidity_spread_bps: x1 * 4.0 + 48.0,
            liquidity_hoarding_factor: x2 * 0.08 + 1.25,
            tenor_years: x3 * 0.04 + 0.50,
            credit_liquidity_interaction: x0 * 0.03 + 0.34,
        },
    );

    let flw = ql_fixed_income::evaluate_fuster_lo_willen_intermediary_mortgage_spread(
        &ql_fixed_income::FusterLoWillenMortgageSpreadSpec {
            secondary_mbs_yield_bps: x1 * 25.0 + 485.0,
            application_pipeline_utilization: x2 * 0.10 + 1.35,
            contractual_servicing_fee_bps: x3 * 2.0 + 25.0,
            expected_msr_duration_years: x0 * 0.4 + 5.4,
            originator_capacity_elasticity: x1 * 0.03 + 0.44,
        },
    );

    let ss = ql_credit::evaluate_schonbucher_schubert_copula_intensity_jump(
        &ql_credit::SchonbucherSchubertCopulaJumpSpec {
            obligor_baseline_hazard: x2 * 0.002 + 0.022,
            defaulted_entity_survival_u: x3 * 0.02 + 0.88,
            surviving_obligor_survival_u: x0 * 0.02 + 0.91,
            clayton_tail_dependence_theta: x1 * 0.05 + 0.65,
            loss_given_default: x2 * 0.03 + 0.60,
        },
    );

    let fjl = ql_vol::evaluate_forde_jacquier_lee_small_time_heston_smile(
        &ql_vol::FordeJacquierLeeSmallTimeSmileSpec {
            spot_variance_v0: x3 * 0.003 + 0.040,
            long_run_variance_theta: x0 * 0.003 + 0.048,
            mean_reversion_kappa: x1 * 0.15 + 2.20,
            vol_of_var_sigma: x2 * 0.04 + 0.55,
            spot_vol_correlation_rho: x3 * 0.04 - 0.68,
        },
    );

    let br = ql_xva::evaluate_bielecki_rutkowski_hedger_funding_collateral_bsde(
        &ql_xva::BieleckiRutkowskiHedgerFundingSpec {
            clean_derivative_mtm: x0 * 6.0 + 100.0,
            collateralization_fraction: x1 * 0.04 + 0.72,
            treasury_borrowing_lending_spread_bps: x2 * 6.0 + 85.0,
            collateral_remuneration_basis_bps: x3 * 2.0 - 18.0,
            hedge_repo_basis_bps: x0 * 1.5 + 14.0,
        },
    );

    let sx = ql_commodities::evaluate_sockin_xiong_informational_friction_commodity_futures(
        &ql_commodities::SockinXiongCommodityInfoSpec {
            global_demand_signal: x1 * 0.006 + 0.085,
            speculator_flow_shock: x2 * 0.003 + 0.042,
            private_signal_precision: x3 * 1.0 + 14.0,
            futures_signal_precision: x0 * 0.6 + 9.5,
            producer_demand_complementarity: x1 * 0.04 + 0.54,
        },
    );

    let chs = ql_fx::evaluate_coffey_hrung_sarkar_capital_constraint_cip(
        &ql_fx::CoffeyHrungSarkarCipBasisSpec {
            dealer_shadow_capital_cost_bps: x2 * 5.0 + 68.0,
            counterparty_cds_differential_bps: x3 * 3.0 + 42.0,
            foreign_dollar_funding_gap: x0 * 0.2 + 2.4,
            central_bank_swap_allotment: x1 * 0.1 + 1.1,
            arbitrageur_balance_sheet_elasticity: x2 * 0.03 + 0.48,
        },
    );

    let hardy = ql_exotics::evaluate_hardy_regime_switching_gmmb_ratchet(
        &ql_exotics::HardyRegimeSwitchingGmmbSpec {
            bull_regime_volatility: x3 * 0.01 + 0.14,
            crisis_regime_volatility: x0 * 0.02 + 0.38,
            bull_to_crisis_transition_prob: x1 * 0.006 + 0.08,
            crisis_to_bull_transition_prob: x2 * 0.02 + 0.34,
            maturity_years: x3 * 0.6 + 10.0,
        },
    );

    let prs = ql_portfolio::evaluate_pukthuanthong_roll_subrahmanyam_cca_factor_protocol(
        &ql_portfolio::PukthuanthongRollSubrahmanyamCcaSpec {
            squared_canonical_correlation: x0 * 0.03 + 0.38,
            canonical_variate_fmb_t_stat: x1 * 0.2 + 3.15,
            principal_component_count: x2 * 0.5 + 10.0,
            sample_observations: x3 * 12.0 + 240.0,
            weak_factor_noise_ratio: x0 * 0.02 + 0.22,
        },
    );

    let ohara = ql_portfolio::evaluate_ohara_high_frequency_quote_to_trade_toxicity(
        &ql_portfolio::OHaraHighFrequencyToxicitySpec {
            quote_to_trade_ratio: x1 * 2.0 + 24.0,
            sub_millisecond_cancel_fraction: x2 * 0.03 + 0.78,
            volume_clock_imbalance: x3 * 0.03 + 0.34,
            cross_venue_latency_dispersion_us: x0 * 3.0 + 45.0,
            displayed_top_depth_lots: x1 * 0.8 + 12.0,
        },
    );

    let bll = ql_dml::evaluate_boswijk_laeven_lalu_self_exciting_jump_test(
        &ql_dml::BoswijkLaevenLaluSelfExcitingJumpSpec {
            baseline_jump_intensity: x2 * 0.4 + 6.5,
            self_excitation_alpha: x3 * 0.3 + 4.8,
            intensity_decay_beta: x0 * 0.6 + 11.2,
            realized_jump_autocovariation: x1 * 1.2 + 18.4,
            diffusive_continuation_variance: x2 * 0.3 + 5.2,
        },
    );

    let cg = ql_models::evaluate_constantinides_ghosh_household_skewness_lrr_sdf(
        &ql_models::ConstantinidesGhoshHouseholdSkewnessSdfConfig {
            aggregate_consumption_volatility: x3 * 0.001 + 0.018,
            household_dispersion_volatility: x0 * 0.01 + 0.14,
            negative_household_skewness_intensity: x1 * 0.04 + 0.65,
            relative_risk_aversion: x2 * 0.4 + 8.5,
            long_run_growth_persistence: x3 * 0.01 + 0.94,
        },
    );

    gkp.total_libor_ois_spread_bps * 0.04
        + flw.primary_secondary_spread_bps * 0.04
        + ss.cds_spread_jump_bps * 0.05
        + fjl.otm_3m_implied_vol * 2.00
        + br.hedger_replicated_price * 0.05
        + sx.speculator_inventory_contamination_bps * 0.04
        + chs.equilibrium_cip_deviation_bps * 0.05
        + hardy.regime_switching_gmmb_put_value * 0.10
        + prs.shrunk_canonical_sharpe_ratio * 0.50
        + ohara.institutional_sweep_slippage_bps * 0.20
        + bll.self_excitation_t_statistic * 0.20
        + cg.total_equity_risk_premium_bps * 0.01
}

def_dual4_benchmark! { benchmark_gefang_koop_potter_libor_ois_decomposition_fuster_lo_willen_intermediary_mortgage_spread_schonbucher_schubert_copula_intensity_jump_forde_jacquier_lee_small_time_heston_smile_bielecki_rutkowski_hedger_funding_collateral_bsde_sockin_xiong_informational_friction_commodity_futures_coffey_hrung_sarkar_capital_constraint_cip_hardy_regime_switching_gmmb_ratchet_pukthuanthong_roll_subrahmanyam_cca_factor_protocol_ohara_high_frequency_quote_to_trade_toxicity_boswijk_laeven_lalu_self_exciting_jump_test_constantinides_ghosh_household_skewness_lrr_sdf => "115_gefang_koop_potter_libor_ois_decomposition_fuster_lo_willen_intermediary_mortgage_spread_schonbucher_schubert_copula_intensity_jump_forde_jacquier_lee_small_time_heston_smile_bielecki_rutkowski_hedger_funding_collateral_bsde_sockin_xiong_informational_friction_commodity_futures_coffey_hrung_sarkar_capital_constraint_cip_hardy_regime_switching_gmmb_ratchet_pukthuanthong_roll_subrahmanyam_cca_factor_protocol_ohara_high_frequency_quote_to_trade_toxicity_boswijk_laeven_lalu_self_exciting_jump_test_constantinides_ghosh_household_skewness_lrr_sdf", "GKP-LIBOR-OIS-Decomp / Fuster-Lo-Willen-MBS-Spread / Schonbucher-Schubert-Copula-Jump / FJL-Small-Time-Heston-Smile / Bielecki-Rutkowski-Hedger-BSDE / Sockin-Xiong-Commodity-Info / CHS-Capital-Constraint-CIP / Hardy-Regime-Switching-GMMB / PRS-CCA-Factor-Protocol / OHara-HFT-Quote-Toxicity / BLL-Self-Exciting-Jump / Constantinides-Ghosh-Skewness-SDF AD", 1e-5, gefang_koop_potter_libor_ois_decomposition_fuster_lo_willen_intermediary_mortgage_spread_schonbucher_schubert_copula_intensity_jump_forde_jacquier_lee_small_time_heston_smile_bielecki_rutkowski_hedger_funding_collateral_bsde_sockin_xiong_informational_friction_commodity_futures_coffey_hrung_sarkar_capital_constraint_cip_hardy_regime_switching_gmmb_ratchet_pukthuanthong_roll_subrahmanyam_cca_factor_protocol_ohara_high_frequency_quote_to_trade_toxicity_boswijk_laeven_lalu_self_exciting_jump_test_constantinides_ghosh_household_skewness_lrr_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn orphanides_wei_evolving_macro_term_structure_mauer_lewellen_tax_timing_callable_bond_hilscher_pollet_wilson_equity_to_cds_lead_lag_kozhan_neuberger_schneider_skew_risk_premium_kenyon_green_simm_mva_replication_benth_saltyte_benth_temperature_energy_spread_farhi_fraiberger_gabaix_ranciere_verdelhan_fx_crash_buchen_image_operator_barrier_option_wang_proportional_hazard_distortion_risk_large_hawkes_order_book_resiliency_ait_sahalia_xiu_hausman_noise_test_lettau_wachter_cash_flow_duration_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let ow = ql_curves::evaluate_orphanides_wei_evolving_macro_term_structure(
        &ql_curves::OrphanidesWeiMacroLearningSpec {
            perceived_growth_trend: x0 * 0.001 + 0.021,
            perceived_inflation_persistence: x1 * 0.02 + 0.82,
            survey_forecast_dispersion: x2 * 0.0005 + 0.0065,
            constant_gain_parameter: x3 * 0.005 + 0.06,
            current_macro_shock: x0 * 0.001 + 0.008,
        },
    );

    let ml = ql_fixed_income::evaluate_mauer_lewellen_tax_timing_callable_bond(
        &ql_fixed_income::MauerLewellenTaxTimingBondSpec {
            straight_bond_price: x1 * 1.2 + 98.5,
            contractual_call_price: x2 * 0.5 + 103.0,
            bond_price_volatility: x3 * 0.6 + 8.4,
            corporate_tax_rate: x0 * 0.02 + 0.25,
            refunding_transaction_cost: x1 * 0.08 + 1.15,
        },
    );

    let hpw = ql_credit::evaluate_hilscher_pollet_wilson_equity_to_cds_lead_lag(
        &ql_credit::HilscherPolletWilsonLeadLagSpec {
            equity_return_shock: x2 * -0.004 - 0.045,
            structural_cds_equity_elasticity: x3 * -0.3 - 4.2,
            cds_bid_ask_cost_bps: x0 * 1.0 + 14.5,
            equity_bid_ask_cost_bps: x1 * 0.2 + 2.1,
            credit_event_news_intensity: x2 * 0.1 + 1.35,
        },
    );

    let kns = ql_vol::evaluate_kozhan_neuberger_schneider_skew_risk_premium(
        &ql_vol::KozhanNeubergerSchneiderSkewSpec {
            implied_log_variance_swap_q: x3 * 0.003 + 0.046,
            implied_entropy_variance_swap_q: x0 * 0.002 + 0.041,
            realized_log_variance_p: x1 * 0.002 + 0.032,
            realized_return_skewness_p: x2 * -0.06 - 0.85,
            leverage_correlation_rho: x3 * 0.04 - 0.72,
        },
    );

    let kg = ql_xva::evaluate_kenyon_green_simm_mva_replication(&ql_xva::KenyonGreenSimmMvaSpec {
        expected_initial_margin_bps: x0 * 18.0 + 280.0,
        hedger_funding_spread_bps: x1 * 6.0 + 95.0,
        im_custodian_haircut_bps: x2 * 1.5 + 15.0,
        joint_survival_probability: x3 * -0.02 + 0.84,
        effective_duration_years: x0 * 0.3 + 4.2,
    });

    let bsb = ql_commodities::evaluate_benth_saltyte_benth_temperature_energy_spread(
        &ql_commodities::BenthSaltyteBenthWeatherSpreadSpec {
            expected_degree_day_index: x1 * 30.0 + 620.0,
            temperature_reversion_speed: x2 * 0.02 + 0.24,
            seasonal_temperature_vol: x3 * 0.2 + 2.6,
            energy_forward_price: x0 * 0.25 + 4.15,
            temperature_energy_correlation: x1 * 0.04 + 0.56,
        },
    );

    let ffgrv = ql_fx::evaluate_farhi_fraiberger_gabaix_ranciere_verdelhan_fx_crash(
        &ql_fx::FarhiFraibergerGabaixFxCrashSpec {
            interest_rate_carry_differential: x2 * 0.003 + 0.042,
            risk_reversal_25d_skew: x3 * -0.002 - 0.028,
            atm_gaussian_volatility: x0 * 0.007 + 0.105,
            global_disaster_probability: x1 * 0.003 + 0.035,
            disaster_depreciation_exposure: x2 * 0.015 + 0.22,
        },
    );

    let buch = ql_exotics::evaluate_buchen_image_operator_barrier_option(
        &ql_exotics::BuchenImageOperatorBarrierSpec {
            spot_price: x3 * 4.0 + 105.0,
            lower_barrier: x0 * 2.0 + 88.0,
            strike_price: x1 * 2.5 + 100.0,
            risk_free_rate: x2 * 0.003 + 0.038,
            volatility: x3 * 0.015 + 0.24,
        },
    );

    let wang = ql_portfolio::evaluate_wang_proportional_hazard_distortion_risk(
        &ql_portfolio::WangDistortionRiskSpec {
            loss_mean_pct: x0 * 0.06 + 0.85,
            loss_volatility_pct: x1 * 0.15 + 2.40,
            wang_distortion_lambda: x2 * 0.03 + 0.45,
            proportional_hazard_gamma: x3 * 0.03 + 1.38,
            tail_heaviness_xi: x0 * 0.01 + 0.16,
        },
    );

    let large = ql_portfolio::evaluate_large_hawkes_order_book_resiliency(
        &ql_portfolio::LargeHawkesLobResiliencySpec {
            baseline_replenishment_rate: x1 * 0.10 + 1.45,
            depletion_replenishment_excitation: x2 * 0.20 + 3.20,
            replenishment_decay_rate: x3 * 0.30 + 5.80,
            aggressive_order_self_excitation: x0 * 0.10 + 1.35,
            depletion_spread_widening_bps: x1 * 0.4 + 6.4,
        },
    );

    let asx = ql_dml::evaluate_ait_sahalia_xiu_hausman_noise_test(
        &ql_dml::AitSahaliaXiuHausmanNoiseSpec {
            simple_realized_variance: x2 * 10.0 + 168.0,
            qmle_integrated_variance: x3 * 6.0 + 114.0,
            integrated_quarticity: x0 * 800.0 + 15_400.0,
            noise_fourth_moment: x1 * 1.5 + 24.0,
            sample_size_n: x2 * 120.0 + 2_340.0,
        },
    );

    let lw = ql_models::evaluate_lettau_wachter_cash_flow_duration_sdf(
        &ql_models::LettauWachterDurationSdfConfig {
            value_strip_duration_years: x3 * 0.4 + 6.5,
            growth_strip_duration_years: x0 * 1.2 + 22.0,
            dividend_growth_volatility: x1 * 0.008 + 0.115,
            risk_price_persistence: x2 * 0.015 + 0.87,
            discount_rate_cashflow_correlation: x3 * -0.03 - 0.58,
        },
    );

    ow.learning_implied_10y_yield_bps * 0.02
        + ml.total_debt_management_option_value * 0.25
        + hpw.delayed_lead_lag_cds_change_bps * 0.20
        + kns.skew_risk_premium_pct * 0.25
        + kg.replicated_simm_mva_bps * 0.20
        + bsb.cross_weather_energy_option_value * 0.25
        + ffgrv.disaster_crash_risk_premium_pct * 0.30
        + buch.down_and_out_call_value * 0.25
        + wang.distortion_safety_loading_pct * 0.40
        + large.resiliency_half_life_ms * 0.02
        + asx.hausman_noise_z_statistic * 0.30
        + lw.value_minus_growth_duration_spread_pct * 0.40
}

def_dual4_benchmark! { benchmark_orphanides_wei_evolving_macro_term_structure_mauer_lewellen_tax_timing_callable_bond_hilscher_pollet_wilson_equity_to_cds_lead_lag_kozhan_neuberger_schneider_skew_risk_premium_kenyon_green_simm_mva_replication_benth_saltyte_benth_temperature_energy_spread_farhi_fraiberger_gabaix_ranciere_verdelhan_fx_crash_buchen_image_operator_barrier_option_wang_proportional_hazard_distortion_risk_large_hawkes_order_book_resiliency_ait_sahalia_xiu_hausman_noise_test_lettau_wachter_cash_flow_duration_sdf => "116_orphanides_wei_evolving_macro_term_structure_mauer_lewellen_tax_timing_callable_bond_hilscher_pollet_wilson_equity_to_cds_lead_lag_kozhan_neuberger_schneider_skew_risk_premium_kenyon_green_simm_mva_replication_benth_saltyte_benth_temperature_energy_spread_farhi_fraiberger_gabaix_ranciere_verdelhan_fx_crash_buchen_image_operator_barrier_option_wang_proportional_hazard_distortion_risk_large_hawkes_order_book_resiliency_ait_sahalia_xiu_hausman_noise_test_lettau_wachter_cash_flow_duration_sdf", "Orphanides-Wei-Macro-Learning / Mauer-Lewellen-Tax-Timing-Bond / HPW-Equity-CDS-Lead-Lag / KNS-Skew-Risk-Premium / Kenyon-Green-SIMM-MVA / BSB-Temperature-Energy-Spread / FFGRV-FX-Crash-Risk / Buchen-Image-Barrier / Wang-Distortion-Risk / Large-Hawkes-LOB-Resiliency / ASX-Hausman-Noise-Test / Lettau-Wachter-Duration-SDF AD", 1e-5, orphanides_wei_evolving_macro_term_structure_mauer_lewellen_tax_timing_callable_bond_hilscher_pollet_wilson_equity_to_cds_lead_lag_kozhan_neuberger_schneider_skew_risk_premium_kenyon_green_simm_mva_replication_benth_saltyte_benth_temperature_energy_spread_farhi_fraiberger_gabaix_ranciere_verdelhan_fx_crash_buchen_image_operator_barrier_option_wang_proportional_hazard_distortion_risk_large_hawkes_order_book_resiliency_ait_sahalia_xiu_hausman_noise_test_lettau_wachter_cash_flow_duration_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn schwarz_mind_the_gap_liquidity_credit_spread_chakraborty_yilmaz_adverse_selection_convertible_frey_backhaus_interacting_intensity_cdo_de_marco_hillairet_jacquier_atom_zero_smile_castagna_asymmetric_funding_liquidity_value_baker_financialization_commodity_futures_cenedese_della_corte_wang_dealer_leverage_cip_milevsky_salisbury_gmwb_withdrawal_guarantee_koijen_rodriguez_sbuelz_momentum_mean_reversion_allocation_parlour_queue_depth_limit_order_game_patton_imperfect_proxy_robust_volatility_loss_koijen_lustig_van_nieuwerburgh_bond_stock_cyclical_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let sch = ql_curves::evaluate_schwarz_mind_the_gap_liquidity_credit_spread(
        &ql_curves::SchwarzMindTheGapSpreadSpec {
            agency_sovereign_liquidity_bps: x0 * 3.0 + 34.0,
            interbank_order_book_spread_bps: x1 * 1.5 + 18.0,
            bank_tier_credit_differential_bps: x2 * 4.0 + 52.0,
            tenor_years: x3 * 0.04 + 0.50,
            liquidity_amplification_beta: x0 * 0.08 + 1.28,
        },
    );

    let cy = ql_fixed_income::evaluate_chakraborty_yilmaz_adverse_selection_convertible(
        &ql_fixed_income::ChakrabortyYilmazConvertibleSpec {
            conversion_equity_value: x1 * 6.0 + 124.0,
            contractual_call_price: x2 * 2.0 + 104.0,
            information_asymmetry_dispersion: x3 * 0.02 + 0.28,
            financial_distress_cost: x0 * 1.5 + 18.0,
            call_protection_horizon_years: x1 * 0.1 + 1.5,
        },
    );

    let fb = ql_credit::evaluate_frey_backhaus_interacting_intensity_cdo(
        &ql_credit::FreyBackhausInteractingCdoSpec {
            baseline_default_intensity: x2 * 0.002 + 0.018,
            contagion_interaction_alpha: x3 * 0.02 + 0.24,
            current_default_fraction: x0 * 0.004 + 0.04,
            tranche_attachment_point: x1 * 0.004 + 0.07,
            loss_given_default: x2 * 0.03 + 0.60,
        },
    );

    let dmhj = ql_vol::evaluate_de_marco_hillairet_jacquier_atom_zero_smile(
        &ql_vol::DeMarcoHillairetJacquierAtomSmileSpec {
            atom_at_zero_probability: x3 * 0.002 + 0.025,
            negative_log_moneyness_depth: x0 * 0.04 + 0.55,
            continuous_tail_density_exponent: x1 * 0.15 + 2.4,
            maturity_years: x2 * 0.08 + 1.0,
            diffusive_atm_volatility: x3 * 0.015 + 0.22,
        },
    );

    let cast = ql_xva::evaluate_castagna_asymmetric_funding_liquidity_value(
        &ql_xva::CastagnaFundingLiquidityXvaSpec {
            expected_positive_funding_bps: x0 * 25.0 + 420.0,
            expected_negative_funding_bps: x1 * 18.0 + 310.0,
            bank_pure_funding_liquidity_bps: x2 * 3.0 + 46.0,
            bank_own_cds_spread_bps: x3 * 6.0 + 88.0,
            funding_horizon_years: x0 * 0.25 + 3.6,
        },
    );

    let bak = ql_commodities::evaluate_baker_financialization_commodity_futures(
        &ql_commodities::BakerCommodityFinancializationSpec {
            producer_hedging_supply: x1 * 0.02 + 0.34,
            financial_investor_participation: x2 * 0.03 + 0.46,
            commodity_spot_volatility: x3 * 0.02 + 0.26,
            baseline_equity_correlation: x0 * 0.01 + 0.12,
            storage_carry_elasticity: x1 * 0.04 + 0.58,
        },
    );

    let cdcw = ql_fx::evaluate_cenedese_della_corte_wang_dealer_leverage_cip(
        &ql_fx::CenedeseDellaCorteWangDealerCipSpec {
            dealer_leverage_buffer_pct: x2 * 0.08 + 1.15,
            client_dollar_demand_imbalance: x3 * 0.10 + 1.65,
            quarter_end_window_dressing_intensity: x0 * 0.06 + 0.85,
            forward_maturity_years: x1 * 0.02 + 0.25,
            dealer_funding_spread_bps: x2 * 3.0 + 38.0,
        },
    );

    let ms = ql_exotics::evaluate_milevsky_salisbury_gmwb_withdrawal_guarantee(
        &ql_exotics::MilevskySalisburyGmwbSpec {
            guaranteed_withdrawal_rate: x3 * 0.003 + 0.07,
            subaccount_volatility: x0 * 0.015 + 0.20,
            risk_free_rate: x1 * 0.003 + 0.042,
            contractual_rider_fee_bps: x2 * 3.0 + 65.0,
            dynamic_lapse_efficiency: x3 * 0.03 + 0.35,
        },
    );

    let krs = ql_portfolio::evaluate_koijen_rodriguez_sbuelz_momentum_mean_reversion_allocation(
        &ql_portfolio::KoijenRodriguezSbuelzAllocationSpec {
            momentum_state_signal: x0 * 0.003 + 0.032,
            mean_reversion_valuation_signal: x1 * 0.004 + 0.048,
            equity_volatility: x2 * 0.01 + 0.16,
            relative_risk_aversion: x3 * 0.3 + 5.0,
            investment_horizon_years: x0 * 0.6 + 10.0,
        },
    );

    let par = ql_portfolio::evaluate_parlour_queue_depth_limit_order_game(
        &ql_portfolio::ParlourQueueLimitOrderSpec {
            own_side_queue_depth_lots: x1 * 1.0 + 14.0,
            opposite_side_queue_depth_lots: x2 * 0.8 + 9.5,
            half_tick_spread_bps: x3 * 0.3 + 4.2,
            order_arrival_intensity: x0 * 0.4 + 6.8,
            impatience_waiting_cost_bps: x1 * 0.03 + 0.45,
        },
    );

    let pat = ql_dml::evaluate_patton_imperfect_proxy_robust_volatility_loss(
        &ql_dml::PattonRobustVolatilityLossSpec {
            realized_variance_proxy: x2 * 8.0 + 142.0,
            candidate_forecast_h1: x3 * 6.0 + 128.0,
            benchmark_forecast_h2: x0 * 9.0 + 165.0,
            patton_b_shape_parameter: x1 * 0.08 - 1.2,
            proxy_noise_variance_ratio: x2 * 0.03 + 0.35,
        },
    );

    let klvn = ql_models::evaluate_koijen_lustig_van_nieuwerburgh_bond_stock_cyclical_sdf(
        &ql_models::KoijenLustigVanNieuwerburghCyclicalSdfConfig {
            cochrane_piazzesi_bond_factor: x3 * 0.002 + 0.024,
            nominal_yield_level_factor: x0 * 0.003 + 0.038,
            value_cyclical_cashflow_beta: x1 * 0.15 + 2.15,
            macro_business_cycle_risk_price: x2 * 0.04 + 0.62,
            stock_bond_nominal_correlation: x3 * 0.03 - 0.34,
        },
    );

    sch.total_ibor_ois_spread_bps * 0.05
        + cy.equilibrium_convertible_value * 0.05
        + fb.interacting_tranche_spread_bps * 0.02
        + dmhj.atom_adjusted_otm_put_vol * 2.00
        + cast.net_shareholder_funding_cost_bps * 0.15
        + bak.financialization_hedging_cost_reduction_bps * 0.05
        + cdcw.dealer_quoted_cip_mispricing_bps * 0.05
        + ms.dynamic_bang_bang_fair_fee_bps * 0.03
        + krs.total_strategic_equity_weight * 1.00
        + par.optimal_order_choice_surplus_bps * 0.30
        + pat.qlike_over_mse_power_efficiency_ratio * 1.50
        + klvn.cyclical_value_premium_pct * 0.25
}

def_dual4_benchmark! { benchmark_schwarz_mind_the_gap_liquidity_credit_spread_chakraborty_yilmaz_adverse_selection_convertible_frey_backhaus_interacting_intensity_cdo_de_marco_hillairet_jacquier_atom_zero_smile_castagna_asymmetric_funding_liquidity_value_baker_financialization_commodity_futures_cenedese_della_corte_wang_dealer_leverage_cip_milevsky_salisbury_gmwb_withdrawal_guarantee_koijen_rodriguez_sbuelz_momentum_mean_reversion_allocation_parlour_queue_depth_limit_order_game_patton_imperfect_proxy_robust_volatility_loss_koijen_lustig_van_nieuwerburgh_bond_stock_cyclical_sdf => "117_schwarz_mind_the_gap_liquidity_credit_spread_chakraborty_yilmaz_adverse_selection_convertible_frey_backhaus_interacting_intensity_cdo_de_marco_hillairet_jacquier_atom_zero_smile_castagna_asymmetric_funding_liquidity_value_baker_financialization_commodity_futures_cenedese_della_corte_wang_dealer_leverage_cip_milevsky_salisbury_gmwb_withdrawal_guarantee_koijen_rodriguez_sbuelz_momentum_mean_reversion_allocation_parlour_queue_depth_limit_order_game_patton_imperfect_proxy_robust_volatility_loss_koijen_lustig_van_nieuwerburgh_bond_stock_cyclical_sdf", "Schwarz-Mind-The-Gap-Spread / Chakraborty-Yilmaz-Convertible / Frey-Backhaus-Interacting-CDO / DMHJ-Atom-Zero-Smile / Castagna-Funding-Liquidity-XVA / Baker-Commodity-Financialization / CDCW-Dealer-Leverage-CIP / Milevsky-Salisbury-GMWB / KRS-Momentum-Mean-Reversion / Parlour-Queue-Limit-Order / Patton-Robust-Vol-Loss / KLVN-Bond-Stock-Cyclical-SDF AD", 1e-5, schwarz_mind_the_gap_liquidity_credit_spread_chakraborty_yilmaz_adverse_selection_convertible_frey_backhaus_interacting_intensity_cdo_de_marco_hillairet_jacquier_atom_zero_smile_castagna_asymmetric_funding_liquidity_value_baker_financialization_commodity_futures_cenedese_della_corte_wang_dealer_leverage_cip_milevsky_salisbury_gmwb_withdrawal_guarantee_koijen_rodriguez_sbuelz_momentum_mean_reversion_allocation_parlour_queue_depth_limit_order_game_patton_imperfect_proxy_robust_volatility_loss_koijen_lustig_van_nieuwerburgh_bond_stock_cyclical_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn chun_survey_monetary_policy_term_structure_sarkar_callable_bond_refunding_probability_siriwardane_dealer_capital_cds_spread_demeterfi_derman_kamal_zou_varswap_strike_grid_brigo_buescu_morini_closeout_convention_cva_shimko_convenience_yield_spread_option_lettau_maggiori_weber_downside_risk_fx_carry_kwok_wu_yu_external_barrier_option_pflug_romisch_wasserstein_robust_risk_huberman_stanzl_no_price_manipulation_impact_meddahi_eigenfunction_realized_volatility_noise_van_binsbergen_brandt_koijen_short_dividend_strip_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let chun = ql_curves::evaluate_chun_survey_monetary_policy_term_structure(
        &ql_curves::ChunSurveyMonetaryYieldSpec {
            baseline_short_rate: x0 * 0.002 + 0.015,
            survey_inflation_forecast: x1 * 0.003 + 0.024,
            survey_output_gap_forecast: x2 * 0.001 + 0.006,
            survey_fed_funds_forecast: x3 * 0.003 + 0.038,
            taylor_inflation_weight: T::from_f64(1.50),
            taylor_output_gap_weight: T::from_f64(0.50),
            policy_smoothing_inertia: T::from_f64(0.72),
            inflation_mean_reversion: T::from_f64(0.28),
            output_gap_mean_reversion: T::from_f64(0.55),
            policy_mean_reversion: T::from_f64(0.85),
            inflation_risk_price: x0 * 0.12 + 1.85,
            inflation_forecast_vol: T::from_f64(0.012),
            maturity: T::from_f64(5.0),
        },
    );

    let sarkar = ql_fixed_income::evaluate_sarkar_callable_bond_refunding_probability(
        &ql_fixed_income::SarkarCallableRefundingSpec {
            spot_short_rate: x1 * 0.004 + 0.048,
            coupon_rate: x2 * 0.004 + 0.068,
            call_price: x3 * 0.01 + 1.02,
            refunding_cost_rate: x0 * 0.001 + 0.012,
            corporate_tax_rate: T::from_f64(0.25),
            rate_drift: T::from_f64(-0.015),
            rate_volatility: x1 * 0.015 + 0.18,
            bond_maturity: T::from_f64(12.0),
            refunding_horizon: T::from_f64(3.0),
        },
    );

    let siri = ql_credit::evaluate_siriwardane_dealer_capital_cds_spread(
        &ql_credit::SiriwardaneDealerCapitalCdsSpec {
            physical_hazard_rate: x2 * 0.002 + 0.018,
            recovery_rate: T::from_f64(0.40),
            net_protection_imbalance_ratio: x3 * 0.03 + 0.32,
            dealer_concentration_herfindahl: x0 * 0.02 + 0.22,
            dealer_capital_risk_aversion: T::from_f64(1.45),
            seller_capital_contraction_shock: x1 * 0.02 + 0.14,
            cds_spread_volatility: x2 * 0.03 + 0.42,
            option_strike_spread: T::from_f64(0.014),
            risk_free_rate: T::from_f64(0.035),
            option_expiry: T::from_f64(0.5),
            cds_tenor: T::from_f64(5.0),
        },
    );

    let ddkz = ql_vol::evaluate_demeterfi_derman_kamal_zou_varswap_strike_grid(
        &ql_vol::DemeterfiDermanVarswapGridSpec {
            forward_price: x3 * 4.0 + 100.0,
            atm_volatility: x0 * 0.015 + 0.20,
            linear_skew_slope: x1 * 0.04 + 0.45,
            relative_strike_spacing: x2 * 0.004 + 0.05,
            lower_cutoff_moneyness: x3 * 0.02 + 0.65,
            upper_cutoff_moneyness: T::from_f64(1.40),
            vol_of_vol: x0 * 0.04 + 0.55,
            maturity: T::from_f64(0.5),
        },
    );

    let bbm = ql_xva::evaluate_brigo_buescu_morini_closeout_convention_cva(
        &ql_xva::BrigoBuescuMoriniCloseoutSpec {
            risk_free_mtm_value: x1 * 0.003 + 0.025,
            exposure_volatility: x2 * 0.006 + 0.08,
            counterparty_hazard_rate: x3 * 0.003 + 0.028,
            institution_hazard_rate: x0 * 0.002 + 0.016,
            counterparty_recovery: x1 * 0.02 + 0.40,
            institution_recovery: T::from_f64(0.35),
            risk_free_rate: T::from_f64(0.03),
            maturity: T::from_f64(5.0),
        },
    );

    let shim = ql_commodities::evaluate_shimko_convenience_yield_spread_option(
        &ql_commodities::ShimkoConvenienceSpreadSpec {
            futures_leg1: x2 * 2.5 + 72.0,
            futures_leg2: x3 * 3.0 + 78.5,
            spread_strike: x0 * 0.3 + 4.0,
            spot_vol1: T::from_f64(0.28),
            spot_vol2: x1 * 0.02 + 0.31,
            convenience_vol1: T::from_f64(0.18),
            convenience_vol2: x2 * 0.015 + 0.22,
            convenience_mean_reversion: T::from_f64(1.40),
            cross_correlation: T::from_f64(0.82),
            spot_convenience_correlation: T::from_f64(0.45),
            risk_free_rate: T::from_f64(0.04),
            option_expiry: T::from_f64(0.5),
            remaining_futures_tenor: T::from_f64(0.5),
        },
    );

    let lmw = ql_fx::evaluate_lettau_maggiori_weber_downside_risk_fx_carry(
        &ql_fx::LettauMaggioriWeberDownsideFxSpec {
            interest_rate_differential: x3 * 0.004 + 0.052,
            expected_spot_change: T::from_f64(-0.008),
            unconditional_market_beta: x0 * 0.02 + 0.24,
            conditional_downside_beta: x1 * 0.05 + 0.68,
            market_risk_price: T::from_f64(0.045),
            downside_beta_risk_price: x2 * 0.005 + 0.072,
            downside_fx_volatility: x3 * 0.008 + 0.115,
        },
    );

    let kwy = ql_exotics::evaluate_kwok_wu_yu_external_barrier_option(
        &ql_exotics::KwokWuYuExternalBarrierSpec {
            payoff_spot: x0 * 4.0 + 100.0,
            payoff_strike: T::from_f64(100.0),
            barrier_asset_spot: x1 * 3.5 + 100.0,
            external_lower_barrier: x2 * 2.0 + 82.0,
            payoff_volatility: x3 * 0.015 + 0.22,
            barrier_asset_volatility: T::from_f64(0.25),
            cross_asset_correlation: x0 * 0.04 + 0.55,
            risk_free_rate: T::from_f64(0.04),
            payoff_dividend_yield: T::from_f64(0.015),
            barrier_dividend_yield: T::from_f64(0.01),
            maturity: T::from_f64(1.0),
        },
    );

    let pr = ql_portfolio::evaluate_pflug_romisch_wasserstein_robust_risk(
        &ql_portfolio::PflugRomischWassersteinRiskSpec {
            portfolio_weights: [x1 * 0.03 + 0.45, x2 * 0.02 + 0.35, T::from_f64(0.20)],
            asset_expected_returns: [T::from_f64(0.08), T::from_f64(0.06), T::from_f64(0.04)],
            asset_volatilities: [x3 * 0.015 + 0.18, T::from_f64(0.14), T::from_f64(0.09)],
            equicorrelation: x0 * 0.03 + 0.35,
            tail_confidence_alpha: T::from_f64(0.95),
            normal_quantile_z: T::from_f64(1.6448536),
            wasserstein_radius: x1 * 0.001 + 0.012,
            dual_norm_regularization: T::from_f64(0.015),
        },
    );

    let hs = ql_portfolio::evaluate_huberman_stanzl_no_price_manipulation_impact(
        &ql_portfolio::HubermanStanzlNoManipulationSpec {
            order_quantity: x2 * 0.8 + 10.0,
            permanent_buy_slope: x3 * 0.003 + 0.042,
            permanent_sell_slope: x0 * 0.003 + 0.040,
            temporary_impact_slope: x1 * 0.006 + 0.085,
            volatility: x2 * 0.02 + 0.24,
            risk_aversion: T::from_f64(0.65),
            num_slices: T::from_f64(20.0),
            execution_horizon: T::from_f64(1.0),
        },
    );

    let med = ql_dml::evaluate_meddahi_eigenfunction_realized_volatility_noise(
        &ql_dml::MeddahiEigenfunctionRvSpec {
            mean_variance_a0: x3 * 0.003 + 0.04,
            first_eigenfunction_loading_a1: x0 * 0.002 + 0.028,
            second_eigenfunction_loading_a2: x1 * 0.001 + 0.012,
            eigenfunction_persistence_kappa: x2 * 0.01 + 0.14,
            sampling_frequency_m: x3 * 4.0 + 78.0,
            horizon_length: T::from_f64(1.0),
        },
    );

    let vbbk = ql_models::evaluate_van_binsbergen_brandt_koijen_short_dividend_strip_sdf(
        &ql_models::VanBinsbergenBrandtKoijenStripSdfConfig {
            index_spot: x0 * 35.0 + 1400.0,
            call_option_price: x1 * 4.0 + 92.0,
            put_option_price: x2 * 3.5 + 78.5,
            option_strike: T::from_f64(1400.0),
            risk_free_rate: T::from_f64(0.032),
            short_horizon_risk_premium: x3 * 0.006 + 0.095,
            long_horizon_risk_premium: x0 * 0.004 + 0.055,
            risk_premium_mean_reversion: T::from_f64(0.45),
            expected_dividend_growth: T::from_f64(0.022),
            strip_maturity: T::from_f64(1.5),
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

def_dual4_benchmark! { benchmark_chun_survey_monetary_policy_term_structure_sarkar_callable_bond_refunding_probability_siriwardane_dealer_capital_cds_spread_demeterfi_derman_kamal_zou_varswap_strike_grid_brigo_buescu_morini_closeout_convention_cva_shimko_convenience_yield_spread_option_lettau_maggiori_weber_downside_risk_fx_carry_kwok_wu_yu_external_barrier_option_pflug_romisch_wasserstein_robust_risk_huberman_stanzl_no_price_manipulation_impact_meddahi_eigenfunction_realized_volatility_noise_van_binsbergen_brandt_koijen_short_dividend_strip_sdf => "118_chun_survey_monetary_policy_term_structure_sarkar_callable_bond_refunding_probability_siriwardane_dealer_capital_cds_spread_demeterfi_derman_kamal_zou_varswap_strike_grid_brigo_buescu_morini_closeout_convention_cva_shimko_convenience_yield_spread_option_lettau_maggiori_weber_downside_risk_fx_carry_kwok_wu_yu_external_barrier_option_pflug_romisch_wasserstein_robust_risk_huberman_stanzl_no_price_manipulation_impact_meddahi_eigenfunction_realized_volatility_noise_van_binsbergen_brandt_koijen_short_dividend_strip_sdf", "Chun-Survey-Monetary-Yield / Sarkar-Callable-Refunding / Siriwardane-Dealer-Capital-CDS / DDKZ-Varswap-Strike-Grid / BBM-Closeout-Convention-CVA / Shimko-Convenience-Spread-Option / LMW-Downside-Risk-FX-Carry / KWY-External-Barrier-Option / Pflug-Romisch-Wasserstein-Risk / Huberman-Stanzl-No-Manipulation / Meddahi-Eigenfunction-RV-Noise / VBBK-Short-Dividend-Strip-SDF AD", 1e-5, chun_survey_monetary_policy_term_structure_sarkar_callable_bond_refunding_probability_siriwardane_dealer_capital_cds_spread_demeterfi_derman_kamal_zou_varswap_strike_grid_brigo_buescu_morini_closeout_convention_cva_shimko_convenience_yield_spread_option_lettau_maggiori_weber_downside_risk_fx_carry_kwok_wu_yu_external_barrier_option_pflug_romisch_wasserstein_robust_risk_huberman_stanzl_no_price_manipulation_impact_meddahi_eigenfunction_realized_volatility_noise_van_binsbergen_brandt_koijen_short_dividend_strip_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn dubecq_monfort_renne_roussellet_quadratic_interbank_basis_mcconnell_schwartz_lyon_convertible_note_graziano_rogers_markov_cdo_tranche_figueroa_lopez_olafsson_short_time_levy_smile_bichuch_capponi_sturm_arbitrage_free_xva_band_miltersen_schwartz_convenience_futures_option_bahaj_reis_central_bank_swap_line_cip_ceiling_ballotta_participating_cliquet_surplus_option_shanken_errors_in_variables_beta_pricing_madhavan_smidt_specialist_inventory_quote_revision_kinnebrock_podolskij_bipower_clt_variance_santos_veronesi_labor_income_share_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let dmrr = ql_curves::evaluate_dubecq_monfort_renne_roussellet_quadratic_interbank_basis(
        &ql_curves::DubecqMonfortQuadraticBasisSpec {
            credit_latent_state: x0 * 0.004 + 0.045,
            liquidity_latent_state: x1 * 0.004 + 0.055,
            cross_quadratic_interaction: x2 * 0.03 + 0.42,
            credit_mean_reversion: T::from_f64(0.65),
            liquidity_mean_reversion: x3 * 0.08 + 1.15,
            credit_state_vol: T::from_f64(0.018),
            liquidity_state_vol: x0 * 0.002 + 0.024,
            tenor_years: T::from_f64(0.5),
        },
    );

    let lyon = ql_fixed_income::evaluate_mcconnell_schwartz_lyon_convertible_note(
        &ql_fixed_income::McConnellSchwartzLyonSpec {
            stock_price: x1 * 3.0 + 42.0,
            conversion_ratio: T::from_f64(7.5),
            issue_price: x2 * 10.0 + 250.0,
            accreted_yield_rate: x3 * 0.003 + 0.06,
            put_horizon_years: T::from_f64(3.0),
            call_schedule_markup: T::from_f64(0.08),
            risk_free_rate: T::from_f64(0.045),
            credit_spread: x0 * 0.002 + 0.025,
            equity_volatility: x1 * 0.02 + 0.32,
            maturity_years: T::from_f64(10.0),
        },
    );

    let gr = ql_credit::evaluate_graziano_rogers_markov_cdo_tranche(
        &ql_credit::GrazianoRogersMarkovCdoSpec {
            calm_regime_intensity: x2 * 0.001 + 0.012,
            stressed_regime_intensity: x3 * 0.006 + 0.085,
            transition_rate_to_stressed: x0 * 0.02 + 0.25,
            transition_rate_to_calm: T::from_f64(0.85),
            initial_stressed_regime_prob: x1 * 0.02 + 0.18,
            attachment_point: T::from_f64(0.03),
            detachment_point: T::from_f64(0.07),
            loss_given_default: x2 * 0.03 + 0.60,
            risk_free_rate: T::from_f64(0.035),
            maturity_years: T::from_f64(5.0),
        },
    );

    let flo = ql_vol::evaluate_figueroa_lopez_olafsson_short_time_levy_smile(
        &ql_vol::FigueroaLopezOlafssonLevySmileSpec {
            spot_diffusive_vol: x3 * 0.015 + 0.18,
            levy_activity_index_y: x0 * 0.04 + 1.45,
            jump_intensity_scale: x1 * 0.003 + 0.032,
            jump_skew_asymmetry: x2 * 0.002 - 0.015,
            leverage_vol_of_vol: T::from_f64(-0.28),
            log_moneyness: x3 * 0.005 - 0.06,
            maturity_years: T::from_f64(0.08),
        },
    );

    let bcs = ql_xva::evaluate_bichuch_capponi_sturm_arbitrage_free_xva_band(
        &ql_xva::BichuchCapponiSturmXvaBandSpec {
            clean_derivative_value: x0 * 0.004 + 0.04,
            exposure_volatility: x1 * 0.006 + 0.09,
            csa_collateral_fraction: x2 * 0.03 + 0.65,
            funding_borrowing_spread: x3 * 0.001 + 0.014,
            funding_lending_spread: T::from_f64(0.004),
            counterparty_lgd_hazard: x0 * 0.002 + 0.018,
            institution_lgd_hazard: T::from_f64(0.010),
            repo_hedge_spread: T::from_f64(0.003),
            maturity_years: T::from_f64(4.0),
        },
    );

    let ms_opt = ql_commodities::evaluate_miltersen_schwartz_convenience_futures_option(
        &ql_commodities::MiltersenSchwartzFuturesOptionSpec {
            futures_price: x1 * 3.0 + 82.0,
            option_strike: x2 * 2.0 + 80.0,
            spot_volatility: x3 * 0.02 + 0.30,
            convenience_yield_volatility: x0 * 0.015 + 0.22,
            interest_rate_volatility: T::from_f64(0.015),
            convenience_mean_reversion: x1 * 0.08 + 1.35,
            rate_mean_reversion: T::from_f64(0.45),
            corr_spot_convenience: T::from_f64(0.65),
            corr_spot_rate: T::from_f64(0.12),
            corr_convenience_rate: T::from_f64(0.18),
            discount_rate: T::from_f64(0.04),
            option_expiry: T::from_f64(0.5),
            futures_maturity: T::from_f64(1.0),
        },
    );

    let br = ql_fx::evaluate_bahaj_reis_central_bank_swap_line_cip_ceiling(
        &ql_fx::BahajReisSwapLineCipSpec {
            unconstrained_cip_deviation_bps: x2 * 5.0 + 85.0,
            swap_line_penalty_spread_bps: x3 * 2.0 + 25.0,
            collateral_stigma_cost_bps: x0 * 1.0 + 12.0,
            auction_settlement_friction_bps: x1 * 0.5 + 6.0,
            dealer_arbitrage_elasticity: x2 * 0.15 + 1.8,
        },
    );

    let bal = ql_exotics::evaluate_ballotta_participating_cliquet_surplus_option(
        &ql_exotics::BallottaParticipatingCliquetSpec {
            initial_policy_reserve: x3 * 4.0 + 100.0,
            guaranteed_minimum_rate: x0 * 0.002 + 0.03,
            participation_rate: x1 * 0.02 + 0.85,
            reserve_smoothing_weight: T::from_f64(0.75),
            asset_diffusive_volatility: x2 * 0.015 + 0.16,
            jump_volatility: x3 * 0.008 + 0.09,
            risk_free_rate: T::from_f64(0.038),
            contract_years: T::from_f64(10.0),
        },
    );

    let shk = ql_portfolio::evaluate_shanken_errors_in_variables_beta_pricing(
        &ql_portfolio::ShankenErrorsInVariablesSpec {
            estimated_factor_premia: [x0 * 0.0005 + 0.0065, x1 * 0.0004 + 0.0042],
            factor_variances: [x2 * 0.0002 + 0.0020, T::from_f64(0.0014)],
            factor_correlation: T::from_f64(0.22),
            cross_sectional_beta_dispersion: x3 * 0.015 + 0.18,
            idiosyncratic_residual_variance: x0 * 0.0003 + 0.0035,
            sample_size_t: T::from_f64(240.0),
        },
    );

    let ms_quote = ql_portfolio::evaluate_madhavan_smidt_specialist_inventory_quote_revision(
        &ql_portfolio::MadhavanSmidtInventoryQuoteSpec {
            signed_order_flow: x1 * 0.4 + 4.5,
            order_flow_surprise: T::from_f64(3.2),
            inventory_deviation: x2 * 0.5 + 6.0,
            fundamental_prior_variance: x3 * 0.006 + 0.08,
            signal_noise_variance: x0 * 0.008 + 0.12,
            inventory_risk_aversion: x1 * 0.03 + 0.35,
            order_processing_cost: T::from_f64(0.02),
        },
    );

    let kp = ql_dml::evaluate_kinnebrock_podolskij_bipower_clt_variance(
        &ql_dml::KinnebrockPodolskijBipowerCltSpec {
            first_power_exponent_r: x2 * 0.05 + 1.0,
            second_power_exponent_s: x3 * 0.05 + 1.0,
            realized_bipower_estimate: x0 * 0.003 + 0.038,
            integrated_quarticity: x1 * 0.0002 + 0.0022,
            sample_size_n: x2 * 15.0 + 390.0,
        },
    );

    let sv = ql_models::evaluate_santos_veronesi_labor_income_share_sdf(
        &ql_models::SantosVeronesiLaborShareSdfConfig {
            labor_income_share: x3 * 0.02 + 0.82,
            steady_state_labor_share: T::from_f64(0.85),
            share_mean_reversion: x0 * 0.01 + 0.16,
            consumption_volatility: x1 * 0.002 + 0.022,
            share_volatility: x2 * 0.004 + 0.065,
            risk_aversion_gamma: x3 * 0.4 + 6.0,
            corr_consumption_dividend_share: T::from_f64(0.45),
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

def_dual4_benchmark! { benchmark_dubecq_monfort_renne_roussellet_quadratic_interbank_basis_mcconnell_schwartz_lyon_convertible_note_graziano_rogers_markov_cdo_tranche_figueroa_lopez_olafsson_short_time_levy_smile_bichuch_capponi_sturm_arbitrage_free_xva_band_miltersen_schwartz_convenience_futures_option_bahaj_reis_central_bank_swap_line_cip_ceiling_ballotta_participating_cliquet_surplus_option_shanken_errors_in_variables_beta_pricing_madhavan_smidt_specialist_inventory_quote_revision_kinnebrock_podolskij_bipower_clt_variance_santos_veronesi_labor_income_share_sdf => "119_dubecq_monfort_renne_roussellet_quadratic_interbank_basis_mcconnell_schwartz_lyon_convertible_note_graziano_rogers_markov_cdo_tranche_figueroa_lopez_olafsson_short_time_levy_smile_bichuch_capponi_sturm_arbitrage_free_xva_band_miltersen_schwartz_convenience_futures_option_bahaj_reis_central_bank_swap_line_cip_ceiling_ballotta_participating_cliquet_surplus_option_shanken_errors_in_variables_beta_pricing_madhavan_smidt_specialist_inventory_quote_revision_kinnebrock_podolskij_bipower_clt_variance_santos_veronesi_labor_income_share_sdf", "DMRR-Quadratic-Interbank-Basis / McConnell-Schwartz-LYON / Graziano-Rogers-Markov-CDO / FLO-Short-Time-Levy-Smile / BCS-Arbitrage-Free-XVA-Band / Miltersen-Schwartz-Futures-Option / Bahaj-Reis-Swap-Line-CIP / Ballotta-Participating-Cliquet / Shanken-EIV-Beta-Pricing / Madhavan-Smidt-Inventory-Quote / KP-Bipower-CLT-Variance / Santos-Veronesi-Labor-Share-SDF AD", 1e-5, dubecq_monfort_renne_roussellet_quadratic_interbank_basis_mcconnell_schwartz_lyon_convertible_note_graziano_rogers_markov_cdo_tranche_figueroa_lopez_olafsson_short_time_levy_smile_bichuch_capponi_sturm_arbitrage_free_xva_band_miltersen_schwartz_convenience_futures_option_bahaj_reis_central_bank_swap_line_cip_ceiling_ballotta_participating_cliquet_surplus_option_shanken_errors_in_variables_beta_pricing_madhavan_smidt_specialist_inventory_quote_revision_kinnebrock_podolskij_bipower_clt_variance_santos_veronesi_labor_income_share_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn smith_taylor_policy_rule_term_structure_narayanan_lim_zero_coupon_call_provision_cao_yu_zhong_option_implied_cds_spread_little_pant_discrete_dividend_varswap_pde_pykhtin_zhu_mpor_threshold_exposure_cva_alexander_venkatramanan_compound_exchange_spread_campa_chang_target_zone_credibility_option_he_keirstead_rebholz_double_lookback_barrier_kusuoka_spectral_law_invariant_coherent_risk_glosten_harris_asymmetric_spread_decomposition_jacod_podolskij_vetter_noisy_quadratic_variation_veronesi_bayesian_regime_learning_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let st = ql_curves::evaluate_smith_taylor_policy_rule_term_structure(
        &ql_curves::SmithTaylorPolicyRuleYieldSpec {
            current_inflation: x0 * 0.002 + 0.028,
            current_output_gap: x1 * 0.001 + 0.008,
            policy_inflation_response: x2 * 0.05 + 1.65,
            policy_output_response: x3 * 0.03 + 0.55,
            macro_transmission_sensitivity: T::from_f64(0.35),
            baseline_inflation_persistence: T::from_f64(0.82),
            inflation_risk_price: x0 * 0.05 + 1.40,
            inflation_shock_vol: T::from_f64(0.014),
            maturity_years: T::from_f64(5.0),
        },
    );

    let nl = ql_fixed_income::evaluate_narayanan_lim_zero_coupon_call_provision(
        &ql_fixed_income::NarayananLimZeroCallableSpec {
            firm_asset_value: x1 * 4.0 + 145.0,
            bond_face_value: T::from_f64(100.0),
            call_redemption_price: x2 * 2.0 + 82.0,
            asset_volatility: x3 * 0.015 + 0.26,
            risk_free_rate: x0 * 0.002 + 0.045,
            rate_volatility: T::from_f64(0.018),
            agency_growth_benefit: x1 * 0.005 + 0.08,
            call_horizon_years: T::from_f64(3.0),
            maturity_years: T::from_f64(8.0),
        },
    );

    let cyz = ql_credit::evaluate_cao_yu_zhong_option_implied_cds_spread(
        &ql_credit::CaoYuZhongOptionImpliedCdsSpec {
            option_implied_atm_vol: x2 * 0.02 + 0.34,
            historical_realized_vol: x3 * 0.01 + 0.26,
            option_implied_put_skew: x0 * 0.005 + 0.08,
            firm_leverage_ratio: x1 * 0.02 + 0.48,
            loss_given_default: x2 * 0.02 + 0.60,
            cds_tenor_years: T::from_f64(5.0),
        },
    );

    let lp = ql_vol::evaluate_little_pant_discrete_dividend_varswap_pde(
        &ql_vol::LittlePantDiscreteDivVarswapSpec {
            spot_price: x3 * 3.0 + 100.0,
            diffusive_volatility: x0 * 0.015 + 0.20,
            discrete_cash_dividend: x1 * 0.2 + 3.5,
            ex_dividend_time: T::from_f64(0.25),
            risk_free_rate: x2 * 0.002 + 0.04,
            maturity_years: T::from_f64(0.5),
        },
    );

    let pz =
        ql_xva::evaluate_pykhtin_zhu_mpor_threshold_exposure_cva(&ql_xva::PykhtinZhuMporCvaSpec {
            portfolio_volatility: x0 * 0.01 + 0.12,
            collateral_threshold: x1 * 0.001 + 0.015,
            minimum_transfer_amount: x2 * 0.0002 + 0.003,
            margin_period_of_risk_years: x3 * 0.002 + 0.04,
            counterparty_hazard_rate: x0 * 0.002 + 0.025,
            loss_given_default: T::from_f64(0.60),
            maturity_years: T::from_f64(5.0),
        });

    let av = ql_commodities::evaluate_alexander_venkatramanan_compound_exchange_spread(
        &ql_commodities::AlexanderVenkatramananSpreadSpec {
            forward_asset1: x1 * 3.0 + 95.0,
            forward_asset2: x2 * 2.0 + 84.0,
            spread_strike: x3 * 0.4 + 8.0,
            volatility_asset1: x0 * 0.015 + 0.29,
            volatility_asset2: x1 * 0.012 + 0.25,
            correlation: T::from_f64(0.78),
            risk_free_rate: T::from_f64(0.04),
            maturity_years: T::from_f64(0.75),
        },
    );

    let cc = ql_fx::evaluate_campa_chang_target_zone_credibility_option(
        &ql_fx::CampaChangTargetZoneSpec {
            forward_exchange_rate: x2 * 0.005 + 1.12,
            upper_band_ceiling: x3 * 0.005 + 1.15,
            observed_outside_band_call: x0 * 0.001 + 0.018,
            outside_band_strike: x1 * 0.005 + 1.16,
            conditional_realignment_jump: x2 * 0.008 + 0.12,
            domestic_rate: T::from_f64(0.04),
            maturity_years: T::from_f64(0.5),
        },
    );

    let hkr = ql_exotics::evaluate_he_keirstead_rebholz_double_lookback_barrier(
        &ql_exotics::HeKeirsteadRebholzLookbackSpec {
            spot_price: x3 * 2.0 + 100.0,
            current_running_max: x0 * 2.5 + 106.0,
            current_running_min: x1 * -2.0 + 94.0,
            volatility: x2 * 0.015 + 0.24,
            risk_free_rate: x3 * 0.002 + 0.045,
            dividend_yield: T::from_f64(0.015),
            maturity_years: T::from_f64(1.0),
        },
    );

    let kus = ql_portfolio::evaluate_kusuoka_spectral_law_invariant_coherent_risk(
        &ql_portfolio::KusuokaSpectralRiskSpec {
            portfolio_expected_return: x0 * 0.004 + 0.065,
            portfolio_volatility: x1 * 0.012 + 0.16,
            portfolio_skewness: x2 * -0.04 - 0.45,
            weight_alpha_90: x3 * 0.02 + 0.25,
            weight_alpha_975: x0 * 0.02 + 0.45,
        },
    );

    let gh = ql_portfolio::evaluate_glosten_harris_asymmetric_spread_decomposition(
        &ql_portfolio::GlostenHarrisSpreadSpec {
            fixed_transitory_cost_c0: x1 * 0.002 + 0.035,
            size_transitory_slope_c1: x2 * 0.0002 + 0.002,
            fixed_adverse_selection_z0: x3 * 0.001 + 0.015,
            size_adverse_selection_slope_z1: x0 * 0.0005 + 0.006,
            trade_volume_lots: x1 * 0.8 + 10.0,
        },
    );

    let jpv = ql_dml::evaluate_jacod_podolskij_vetter_noisy_quadratic_variation(
        &ql_dml::JacodPodolskijVetterQvSpec {
            volatility_level: x2 * 0.015 + 0.20,
            noise_std_omega: x3 * 0.001 + 0.015,
            preaveraging_window_theta: x0 * 0.03 + 0.45,
            sample_size_n: x1 * 100.0 + 4000.0,
        },
    );

    let ver = ql_models::evaluate_veronesi_bayesian_regime_learning_sdf(
        &ql_models::VeronesiBayesianLearningSdfConfig {
            high_growth_posterior_prob: x2 * 0.02 + 0.78,
            high_state_growth_rate: x3 * 0.003 + 0.045,
            low_state_growth_rate: T::from_f64(-0.010),
            dividend_signal_volatility: x0 * 0.002 + 0.035,
            regime_switching_intensity: x1 * 0.01 + 0.20,
            investor_risk_aversion: x2 * 0.3 + 4.5,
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

def_dual4_benchmark! { benchmark_smith_taylor_policy_rule_term_structure_narayanan_lim_zero_coupon_call_provision_cao_yu_zhong_option_implied_cds_spread_little_pant_discrete_dividend_varswap_pde_pykhtin_zhu_mpor_threshold_exposure_cva_alexander_venkatramanan_compound_exchange_spread_campa_chang_target_zone_credibility_option_he_keirstead_rebholz_double_lookback_barrier_kusuoka_spectral_law_invariant_coherent_risk_glosten_harris_asymmetric_spread_decomposition_jacod_podolskij_vetter_noisy_quadratic_variation_veronesi_bayesian_regime_learning_sdf => "120_smith_taylor_policy_rule_term_structure_narayanan_lim_zero_coupon_call_provision_cao_yu_zhong_option_implied_cds_spread_little_pant_discrete_dividend_varswap_pde_pykhtin_zhu_mpor_threshold_exposure_cva_alexander_venkatramanan_compound_exchange_spread_campa_chang_target_zone_credibility_option_he_keirstead_rebholz_double_lookback_barrier_kusuoka_spectral_law_invariant_coherent_risk_glosten_harris_asymmetric_spread_decomposition_jacod_podolskij_vetter_noisy_quadratic_variation_veronesi_bayesian_regime_learning_sdf", "Smith-Taylor-Policy-Rule-Yield / Narayanan-Lim-Zero-Callable / Cao-Yu-Zhong-Implied-Vol-CDS / Little-Pant-Discrete-Div-Varswap / Pykhtin-Zhu-MPOR-Threshold-CVA / Alexander-Venkatramanan-Spread / Campa-Chang-Target-Zone-Option / He-Keirstead-Rebholz-Lookback / Kusuoka-Spectral-Coherent-Risk / Glosten-Harris-Spread-Decomp / JPV-Noisy-Quadratic-Variation / Veronesi-Bayesian-Learning-SDF AD", 1e-5, smith_taylor_policy_rule_term_structure_narayanan_lim_zero_coupon_call_provision_cao_yu_zhong_option_implied_cds_spread_little_pant_discrete_dividend_varswap_pde_pykhtin_zhu_mpor_threshold_exposure_cva_alexander_venkatramanan_compound_exchange_spread_campa_chang_target_zone_credibility_option_he_keirstead_rebholz_double_lookback_barrier_kusuoka_spectral_law_invariant_coherent_risk_glosten_harris_asymmetric_spread_decomposition_jacod_podolskij_vetter_noisy_quadratic_variation_veronesi_bayesian_regime_learning_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn jarrow_protter_liquidity_supply_term_structure_boudoukh_richardson_smith_whitelaw_mbs_convexity_density_glasserman_suchintabandid_correlation_copula_cdo_tranche_gobet_miri_asymptotic_time_dependent_heston_smile_capponi_frei_dynamic_collateral_optimization_xva_kaldor_working_storage_curve_convenience_yield_kouri_balance_of_payments_portfolio_exchange_rate_detemple_kitapbayev_american_step_double_barrier_detemple_zapatero_habit_formation_portfolio_hedging_stoll_dealer_inventory_holding_cost_spread_gloter_jacod_diffusions_with_measurement_errors_kogan_real_investment_irreversibility_production_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let jp = ql_curves::evaluate_jarrow_protter_liquidity_supply_term_structure(
        &ql_curves::JarrowProtterLiquidityCurveSpec {
            frictionless_zero_yield: x0 * 0.002 + 0.042,
            block_order_size: x1 * 0.2 + 2.5,
            linear_supply_slope: x2 * 0.0002 + 0.0018,
            quadratic_supply_curvature: x3 * 0.00005 + 0.0004,
            maturity_resiliency_decay: x0 * 0.02 + 0.25,
            maturity_years: T::from_f64(5.0),
        },
    );

    let brsw = ql_fixed_income::evaluate_boudoukh_richardson_smith_whitelaw_mbs_convexity_density(
        &ql_fixed_income::BoudoukhRichardsonMbsDensitySpec {
            mortgage_coupon_rate: x1 * 0.002 + 0.058,
            ten_year_yield_level: x2 * 0.002 + 0.048,
            yield_curve_slope: x3 * 0.001 + 0.012,
            level_volatility: x0 * 0.001 + 0.016,
            slope_volatility: T::from_f64(0.011),
            burnout_slope_sensitivity: x1 * 0.03 + 0.45,
            effective_maturity_years: T::from_f64(7.0),
        },
    );

    let gs = ql_credit::evaluate_glasserman_suchintabandid_correlation_copula_cdo_tranche(
        &ql_credit::GlassermanSuchintabandidCdoSpec {
            marginal_default_prob: x2 * 0.005 + 0.085,
            asset_correlation: x3 * 0.015 + 0.24,
            systemic_factor_skewness: x0 * 0.03 + 0.45,
            attachment_point: T::from_f64(0.03),
            detachment_point: T::from_f64(0.07),
            loss_given_default: x1 * 0.02 + 0.60,
            maturity_years: T::from_f64(5.0),
        },
    );

    let gm = ql_vol::evaluate_gobet_miri_asymptotic_time_dependent_heston_smile(
        &ql_vol::GobetMiriTimeDependentHestonSpec {
            initial_variance: x3 * 0.003 + 0.04,
            long_run_variance: T::from_f64(0.045),
            mean_reversion_speed: x0 * 0.1 + 1.8,
            initial_vol_of_vol: x1 * 0.02 + 0.35,
            vol_of_vol_time_slope: T::from_f64(0.08),
            spot_vol_correlation: x2 * 0.03 - 0.65,
            log_moneyness: x3 * 0.01 - 0.10,
            maturity_years: T::from_f64(1.0),
        },
    );

    let cf = ql_xva::evaluate_capponi_frei_dynamic_collateral_optimization_xva(
        &ql_xva::CapponiFreiCollateralXvaSpec {
            gross_notional_exposure: x0 * 0.01 + 0.14,
            compression_efficiency: x1 * 0.02 + 0.42,
            funding_spread_ois: x2 * 0.001 + 0.012,
            initial_margin_spread: x3 * 0.0004 + 0.004,
            counterparty_lgd_intensity: x0 * 0.0015 + 0.018,
            collateral_posting_convexity: T::from_f64(0.015),
            maturity_years: T::from_f64(4.0),
        },
    );

    let kw = ql_commodities::evaluate_kaldor_working_storage_curve_convenience_yield(
        &ql_commodities::KaldorWorkingStorageCurveSpec {
            spot_price: x1 * 2.5 + 78.0,
            normalized_inventory_ratio: x2 * 0.04 + 0.65,
            physical_storage_cost_rate: x3 * 0.002 + 0.035,
            scarcity_convenience_scale: x0 * 0.02 + 0.28,
            working_curve_steepness: x1 * 0.1 + 1.5,
            risk_free_rate: T::from_f64(0.04),
            maturity_years: T::from_f64(1.0),
        },
    );

    let kouri = ql_fx::evaluate_kouri_balance_of_payments_portfolio_exchange_rate(
        &ql_fx::KouriBalanceOfPaymentsFxSpec {
            net_foreign_asset_stock: x2 * 3.0 + 85.0,
            domestic_monetary_stock: x3 * 5.0 + 190.0,
            desired_foreign_portfolio_share: x0 * 0.02 + 0.35,
            trade_balance_elasticity: x1 * 0.03 + 0.65,
            current_account_shock: x2 * 0.004 + 0.04,
        },
    );

    let dk = ql_exotics::evaluate_detemple_kitapbayev_american_step_double_barrier(
        &ql_exotics::DetempleKitapbayevStepBarrierSpec {
            spot_price: x3 * 2.5 + 100.0,
            strike_price: x0 * 1.5 + 98.0,
            first_step_upper_barrier: x1 * 2.0 + 122.0,
            second_step_upper_barrier: x2 * 2.0 + 132.0,
            volatility: x3 * 0.015 + 0.22,
            risk_free_rate: T::from_f64(0.045),
            dividend_yield: T::from_f64(0.02),
            step_switch_time: T::from_f64(0.5),
            maturity_years: T::from_f64(1.0),
        },
    );

    let dz = ql_portfolio::evaluate_detemple_zapatero_habit_formation_portfolio_hedging(
        &ql_portfolio::DetempleZapateroHabitPortfolioSpec {
            current_consumption: x0 * 3.0 + 100.0,
            habit_stock_level: x1 * 2.0 + 72.0,
            utility_curvature_gamma: x2 * 0.1 + 2.0,
            habit_decay_rate: x3 * 0.02 + 0.35,
            habit_consumption_sensitivity: T::from_f64(0.15),
            market_sharpe_ratio: x0 * 0.03 + 0.42,
            market_volatility: T::from_f64(0.16),
        },
    );

    let stoll = ql_portfolio::evaluate_stoll_dealer_inventory_holding_cost_spread(
        &ql_portfolio::StollDealerInventorySpreadSpec {
            dealer_risk_aversion: x1 * 0.2 + 3.5,
            dealer_initial_wealth: x2 * 2.0 + 50.0,
            holding_period_return_variance: x3 * 0.0005 + 0.008,
            transaction_dollar_size: x0 * 0.3 + 4.0,
            current_dollar_inventory: x1 * 0.2 + 2.5,
            adverse_order_cost_ratio: T::from_f64(0.0012),
        },
    );

    let gj = ql_dml::evaluate_gloter_jacod_diffusions_with_measurement_errors(
        &ql_dml::GloterJacodMeasurementErrorSpec {
            diffusion_volatility: x2 * 0.015 + 0.22,
            measurement_error_scale: x3 * 0.001 + 0.012,
            sample_size_n: x0 * 200.0 + 5000.0,
            horizon_t: x1 * 0.05 + 1.0,
        },
    );

    let kog = ql_models::evaluate_kogan_real_investment_irreversibility_production_sdf(
        &ql_models::KoganIrreversibleInvestmentSdfConfig {
            tobins_q_ratio: x2 * 0.03 + 1.05,
            upper_investment_trigger_q: x3 * 0.04 + 1.45,
            lower_irreversibility_boundary_q: T::from_f64(0.85),
            productivity_shock_volatility: x0 * 0.01 + 0.14,
            max_investment_capacity_rate: x1 * 0.01 + 0.18,
            risk_aversion_gamma: x2 * 0.2 + 4.5,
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

def_dual4_benchmark! { benchmark_jarrow_protter_liquidity_supply_term_structure_boudoukh_richardson_smith_whitelaw_mbs_convexity_density_glasserman_suchintabandid_correlation_copula_cdo_tranche_gobet_miri_asymptotic_time_dependent_heston_smile_capponi_frei_dynamic_collateral_optimization_xva_kaldor_working_storage_curve_convenience_yield_kouri_balance_of_payments_portfolio_exchange_rate_detemple_kitapbayev_american_step_double_barrier_detemple_zapatero_habit_formation_portfolio_hedging_stoll_dealer_inventory_holding_cost_spread_gloter_jacod_diffusions_with_measurement_errors_kogan_real_investment_irreversibility_production_sdf => "121_jarrow_protter_liquidity_supply_term_structure_boudoukh_richardson_smith_whitelaw_mbs_convexity_density_glasserman_suchintabandid_correlation_copula_cdo_tranche_gobet_miri_asymptotic_time_dependent_heston_smile_capponi_frei_dynamic_collateral_optimization_xva_kaldor_working_storage_curve_convenience_yield_kouri_balance_of_payments_portfolio_exchange_rate_detemple_kitapbayev_american_step_double_barrier_detemple_zapatero_habit_formation_portfolio_hedging_stoll_dealer_inventory_holding_cost_spread_gloter_jacod_diffusions_with_measurement_errors_kogan_real_investment_irreversibility_production_sdf", "Jarrow-Protter-Liquidity-Curve / BRSW-MBS-Convexity-Density / Glasserman-Suchintabandid-CDO / Gobet-Miri-TD-Heston-Smile / Capponi-Frei-Collateral-XVA / Kaldor-Working-Storage-Curve / Kouri-BoP-Portfolio-FX / Detemple-Kitapbayev-Step-Barrier / Detemple-Zapatero-Habit-Portfolio / Stoll-Dealer-Inventory-Spread / Gloter-Jacod-LAN-Measurement / Kogan-Irreversible-Investment-SDF AD", 1e-5, jarrow_protter_liquidity_supply_term_structure_boudoukh_richardson_smith_whitelaw_mbs_convexity_density_glasserman_suchintabandid_correlation_copula_cdo_tranche_gobet_miri_asymptotic_time_dependent_heston_smile_capponi_frei_dynamic_collateral_optimization_xva_kaldor_working_storage_curve_convenience_yield_kouri_balance_of_payments_portfolio_exchange_rate_detemple_kitapbayev_american_step_double_barrier_detemple_zapatero_habit_formation_portfolio_hedging_stoll_dealer_inventory_holding_cost_spread_gloter_jacod_diffusions_with_measurement_errors_kogan_real_investment_irreversibility_production_sdf_workloads }

/// Evaluates the twelve domain models over generic `T: Real`.
#[inline(always)]
pub fn gallmeyer_hollifield_zin_taylor_rule_term_structure_ho_singer_sinking_fund_delivery_option_tang_yan_liquidity_characteristics_cds_spread_neuberger_log_contract_realized_variance_aggregation_hull_white_wrong_way_hazard_credit_cva_girma_paulson_soybean_crush_cointegrated_spread_brennan_xia_international_stochastic_discount_factor_fx_buchen_konstandatos_method_of_images_barrier_dowd_blake_cairns_exponential_spectral_risk_madhavan_richardson_roomans_structural_order_flow_spread_fan_wang_wavelet_jump_realized_volatility_menzly_santos_veronesi_cash_flow_share_predictability_sdf_workloads<
    T: Real,
>(
    x: [T; 4],
) -> T {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];

    let ghz = ql_curves::evaluate_gallmeyer_hollifield_zin_taylor_rule_term_structure(
        &ql_curves::GallmeyerHollifieldZinRuleSpec {
            real_short_rate: x0 * 0.002 + 0.018,
            expected_inflation: x1 * 0.002 + 0.025,
            interest_rate_smoothing: x2 * 0.02 + 0.72,
            inflation_reaction_coeff: x3 * 0.05 + 1.55,
            real_rate_risk_price: T::from_f64(0.35),
            inflation_risk_price: x0 * 0.05 + 1.25,
            inflation_volatility: T::from_f64(0.014),
            maturity_years: T::from_f64(5.0),
        },
    );

    let hs = ql_fixed_income::evaluate_ho_singer_sinking_fund_delivery_option(
        &ql_fixed_income::HoSingerSinkingFundSpec {
            straight_bond_market_price: x1 * 2.0 + 96.0,
            sinking_fund_call_price: T::from_f64(100.0),
            sinking_fund_retirement_fraction: x2 * 0.02 + 0.45,
            open_market_accumulation_premium: x3 * 0.001 + 0.015,
            bond_price_volatility: x0 * 0.01 + 0.14,
            risk_free_rate: x1 * 0.002 + 0.045,
            delivery_horizon_years: T::from_f64(3.0),
        },
    );

    let ty = ql_credit::evaluate_tang_yan_liquidity_characteristics_cds_spread(
        &ql_credit::TangYanCdsLiquiditySpec {
            baseline_default_intensity: x2 * 0.002 + 0.022,
            loss_given_default: x3 * 0.02 + 0.60,
            contract_bid_ask_ratio: x0 * 0.003 + 0.045,
            trade_to_quote_ratio: x1 * 0.02 + 0.35,
            market_volatility_index: x2 * 0.015 + 0.22,
            maturity_years: T::from_f64(5.0),
        },
    );

    let neu = ql_vol::evaluate_neuberger_log_contract_realized_variance_aggregation(
        &ql_vol::NeubergerLogContractSpec {
            forward_price: x3 * 2.5 + 102.0,
            reference_strike: T::from_f64(100.0),
            log_contract_volatility: x0 * 0.015 + 0.22,
            return_skewness: x1 * -0.04 - 0.65,
            rehedging_step_years: x2 * 0.0002 + 0.004,
            maturity_years: T::from_f64(1.0),
        },
    );

    let hw = ql_xva::evaluate_hull_white_wrong_way_hazard_credit_cva(
        &ql_xva::HullWhiteWrongWayCvaSpec {
            baseline_hazard_rate: x0 * 0.002 + 0.022,
            expected_portfolio_value: x1 * 0.002 + 0.02,
            portfolio_exposure_volatility: x2 * 0.005 + 0.08,
            wrong_way_sensitivity_b: x3 * 0.3 + 4.5,
            loss_given_default: T::from_f64(0.60),
            maturity_years: T::from_f64(4.0),
        },
    );

    let gp = ql_commodities::evaluate_girma_paulson_soybean_crush_cointegrated_spread(
        &ql_commodities::GirmaPaulsonCrushSpreadSpec {
            meal_futures_price: x1 * 8.0 + 380.0,
            oil_futures_price: x2 * 2.0 + 52.0,
            soybean_futures_price: x3 * 0.2 + 12.40,
            equilibrium_crush_margin: x0 * 0.05 + 1.55,
            crush_mean_reversion_speed: T::from_f64(1.8),
            crush_spread_volatility: x1 * 0.03 + 0.48,
            crush_option_strike: T::from_f64(1.50),
            maturity_years: T::from_f64(0.5),
        },
    );

    let bx = ql_fx::evaluate_brennan_xia_international_stochastic_discount_factor_fx(
        &ql_fx::BrennanXiaInternationalSdfSpec {
            domestic_sdf_volatility: x2 * 0.02 + 0.45,
            foreign_sdf_volatility: x3 * 0.02 + 0.38,
            exchange_rate_volatility: x0 * 0.008 + 0.11,
            corr_domestic_sdf_fx: x1 * -0.02 - 0.35,
            interest_rate_differential: x2 * 0.001 + 0.015,
        },
    );

    let bk = ql_exotics::evaluate_buchen_konstandatos_method_of_images_barrier(
        &ql_exotics::BuchenKonstandatosImagesSpec {
            spot_price: x3 * 2.0 + 100.0,
            strike_price: x0 * 1.5 + 96.0,
            lower_barrier: x1 * -1.5 + 80.0,
            upper_barrier: x2 * 2.0 + 135.0,
            volatility: x3 * 0.015 + 0.22,
            risk_free_rate: T::from_f64(0.04),
            maturity_years: T::from_f64(0.75),
        },
    );

    let dbc = ql_portfolio::evaluate_dowd_blake_cairns_exponential_spectral_risk(
        &ql_portfolio::DowdBlakeCairnsSpectralSpec {
            portfolio_expected_return: x0 * 0.003 + 0.06,
            portfolio_volatility: x1 * 0.01 + 0.16,
            portfolio_excess_kurtosis: x2 * 0.15 + 1.8,
            exponential_risk_aversion_k: x3 * 0.8 + 12.0,
            horizon_years: T::from_f64(1.0),
        },
    );

    let mrr = ql_portfolio::evaluate_madhavan_richardson_roomans_structural_order_flow_spread(
        &ql_portfolio::MadhavanRichardsonRoomansSpec {
            information_asymmetry_theta: x1 * 0.002 + 0.032,
            order_processing_cost_phi: x2 * 0.003 + 0.045,
            trade_sign_autocorrelation: x3 * 0.02 + 0.36,
            midquote_execution_prob: x0 * 0.015 + 0.24,
            public_news_variance: x1 * 0.0001 + 0.0015,
        },
    );

    let fw = ql_dml::evaluate_fan_wang_wavelet_jump_realized_volatility(
        &ql_dml::FanWangWaveletJumpRvSpec {
            total_multiscale_rv: x2 * 0.003 + 0.048,
            wavelet_jump_detail_energy: x3 * 0.001 + 0.011,
            microstructure_noise_variance: x0 * 0.00002 + 0.0002,
            sample_size_n: x1 * 150.0 + 4500.0,
        },
    );

    let msv = ql_models::evaluate_menzly_santos_veronesi_cash_flow_share_predictability_sdf(
        &ql_models::MenzlySantosVeronesiSdfConfig {
            asset_cash_flow_share: x2 * 0.003 + 0.045,
            long_run_cash_flow_share: x3 * 0.003 + 0.055,
            share_mean_reversion_speed: x0 * 0.01 + 0.18,
            inverse_surplus_consumption_y: x1 * 0.3 + 6.5,
            consumption_growth_volatility: x2 * 0.002 + 0.024,
            cash_flow_consumption_beta: T::from_f64(1.4),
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

def_dual4_benchmark! { benchmark_gallmeyer_hollifield_zin_taylor_rule_term_structure_ho_singer_sinking_fund_delivery_option_tang_yan_liquidity_characteristics_cds_spread_neuberger_log_contract_realized_variance_aggregation_hull_white_wrong_way_hazard_credit_cva_girma_paulson_soybean_crush_cointegrated_spread_brennan_xia_international_stochastic_discount_factor_fx_buchen_konstandatos_method_of_images_barrier_dowd_blake_cairns_exponential_spectral_risk_madhavan_richardson_roomans_structural_order_flow_spread_fan_wang_wavelet_jump_realized_volatility_menzly_santos_veronesi_cash_flow_share_predictability_sdf => "122_gallmeyer_hollifield_zin_taylor_rule_term_structure_ho_singer_sinking_fund_delivery_option_tang_yan_liquidity_characteristics_cds_spread_neuberger_log_contract_realized_variance_aggregation_hull_white_wrong_way_hazard_credit_cva_girma_paulson_soybean_crush_cointegrated_spread_brennan_xia_international_stochastic_discount_factor_fx_buchen_konstandatos_method_of_images_barrier_dowd_blake_cairns_exponential_spectral_risk_madhavan_richardson_roomans_structural_order_flow_spread_fan_wang_wavelet_jump_realized_volatility_menzly_santos_veronesi_cash_flow_share_predictability_sdf", "GHZ-Taylor-McCallum-Yield / Ho-Singer-Sinking-Fund-Option / Tang-Yan-Liquidity-CDS-Spread / Neuberger-Log-Contract-Variance / Hull-White-Wrong-Way-Hazard-CVA / Girma-Paulson-Soybean-Crush / Brennan-Xia-International-SDF / Buchen-Konstandatos-Images-Barrier / DBC-Exponential-Spectral-Risk / MRR-Structural-Order-Flow-Spread / Fan-Wang-Wavelet-Jump-RV / MSV-Cash-Flow-Share-SDF AD", 1e-5, gallmeyer_hollifield_zin_taylor_rule_term_structure_ho_singer_sinking_fund_delivery_option_tang_yan_liquidity_characteristics_cds_spread_neuberger_log_contract_realized_variance_aggregation_hull_white_wrong_way_hazard_credit_cva_girma_paulson_soybean_crush_cointegrated_spread_brennan_xia_international_stochastic_discount_factor_fx_buchen_konstandatos_method_of_images_barrier_dowd_blake_cairns_exponential_spectral_risk_madhavan_richardson_roomans_structural_order_flow_spread_fan_wang_wavelet_jump_realized_volatility_menzly_santos_veronesi_cash_flow_share_predictability_sdf_workloads }
