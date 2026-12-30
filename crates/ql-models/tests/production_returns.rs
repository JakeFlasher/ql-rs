use ql_ad::{Dual, Dual2};
use ql_models::*;

fn close(value: f64, expected: f64) {
    assert!(
        (value - expected).abs() <= 2e-12 * (1. + expected.abs()),
        "{value} vs {expected}"
    );
}

#[test]
fn jermann_quarterly_euler_solution_prices_annual_returns() {
    // Independent 88-digit solution of the consumption Euler coefficients
    // and the 3×3 stationary covariance. Inputs follow the Dynare replication.
    let a = evaluate_jermann_habit_capital_adjustment_cost_sdf(
        &JermannHabitCapitalAdjustmentSdfConfig {
            habit_persistence_parameter_b: 0.82,
            capital_adjustment_curvature: 1. / 0.23,
            productivity_shock_volatility: 0.02,
            utility_curvature_tau: 5.,
            financial_leverage_multiplier: 1.,
        },
    );
    close(a.marginal_tobins_q_volatility, 0.220_870_177_111_435_6);
    close(
        a.habit_sdf_pricing_kernel_volatility,
        0.283_596_698_212_914_8,
    );
    close(a.equilibrium_real_risk_free_rate_bps, 66.923_852_123_912_21);
    close(a.production_habit_equity_premium_bps, 630.560_658_328_323_3);
    let no_habit = evaluate_jermann_production_capital_adjustment_habit_sdf(
        &JermannProductionCapitalAdjustmentSdfSpec {
            habit_persistence_parameter: 0.,
            capital_adjustment_curvature: 0.,
            tfp_shock_volatility: 0.02,
            utility_curvature_tau: 5.,
            equity_leverage_multiplier: 1.,
        },
    );
    close(
        no_habit.equilibrium_real_risk_free_rate_pct,
        4.174_798_811_985_036,
    );
    close(
        no_habit.production_equity_risk_premium_pct,
        0.005_392_722_125_147_202,
    );
}

#[test]
fn common_shock_is_priced_identically_and_carries_no_capm_alpha() {
    let c = Dual2::<1>::from_value;
    let value = |vol| {
        evaluate_kogan_papanikolaou_investment_specific_technology_sdf(
            &KoganPapanikolaouIstShockSdfSpec {
                disembodied_tfp_price_of_risk_gamma_z: c(2.),
                ist_negative_price_of_risk_gamma_x: c(1.),
                tfp_shock_volatility_sigma_z: c(0.2),
                ist_shock_volatility_sigma_x: Dual2::variable(vol, 0),
                growth_firm_pvgo_share_fg: c(0.9),
                value_firm_pvgo_share_fv: c(0.1),
            },
        )
    };
    let flat = value(0.);
    close(flat.growth_firm_expected_excess_return.val, 0.08);
    close(flat.value_firm_expected_excess_return.val, 0.08);
    assert_eq!(flat.value_minus_growth_ist_premium.val, 0.);
    assert_eq!(flat.unconditional_capm_value_alpha.val, 0.);
    let a = value(0.1);
    let spread = a.value_firm_expected_excess_return - a.growth_firm_expected_excess_return;
    let market = (a.value_firm_expected_excess_return + a.growth_firm_expected_excess_return) * 0.5;
    let elasticity = 0.85_f64 / (1. - 0.85);
    let market_variance = 0.2f64.powi(2) + (0.5 * elasticity * 0.1_f64).powi(2);
    let covariance = -(0.8 * elasticity * 0.1) * (0.5 * elasticity * 0.1);
    close(
        a.unconditional_capm_value_alpha.val,
        spread.val - market.val * covariance / market_variance,
    );
    close(a.value_minus_growth_ist_premium.d2[0][0], spread.d2[0][0]);
}

#[test]
fn conditional_beta_and_covariance_are_applied_once() {
    let c = Dual::<2>::from_value;
    let r = evaluate_gomes_kogan_zhang_production_equilibrium_size_bm_sdf(
        &GomesKoganZhangProductionCrossSectionSpec {
            book_to_market_ratio_bm: c(2.),
            log_market_equity_size: c(6.5),
            assets_in_place_beta_slope_psi_bm: c(0.03),
            growth_option_size_slope_psi_size: c(0.01),
            aggregate_productivity_risk_price_lambda_m: Dual::variable(0.001, 0),
            cyclical_beta_premium_covariance_cov: Dual::variable(0.001, 1),
        },
    );
    let beta = 1. + 0.03 * 2f64.ln();
    close(r.conditional_capm_expected_return_bps.val, 10. * beta);
    close(r.unconditional_time_variation_alpha_bps.val, 10.);
    close(
        r.unconditional_expected_stock_excess_return_bps.val,
        10. * (1. + beta),
    );
    close(
        r.unconditional_expected_stock_excess_return_bps.d[0],
        10_000. * beta,
    );
    assert_eq!(
        r.unconditional_expected_stock_excess_return_bps.d[1],
        10_000.
    );
}

#[test]
fn intangible_premium_reconciles_the_reported_quartiles() {
    for tangible in [0.05, 0.62, 0.99] {
        let a = evaluate_ai_croce_li_intangible_capital_growth_option_sdf(
            &AiCroceLiIntangibleCapitalSdfConfig {
                tangible_assets_in_place_share: tangible,
                ..Default::default()
            },
        );
        let q = a.intangible_quartile_expected_returns;
        assert_eq!(a.value_firm_expected_excess_return, q[0]);
        assert_eq!(a.growth_firm_expected_excess_return, q[3]);
        close(a.value_minus_growth_risk_premium, q[0] - q[3]);
    }
}

#[test]
fn risk_neutral_sectors_do_not_generate_a_return_spread() {
    let risk = evaluate_ai_kiku_growth_to_value_option_exercise_sdf(
        &AiKikuGrowthToValueOptionExerciseSpec {
            long_run_growth_state: 0.02,
            assets_in_place_beta: 1.,
            growth_option_leverage_multiplier: 1.5,
            exercise_attenuation_sensitivity: 0.04,
            option_exercise_cost: 2.,
            aggregate_risk_premium_bps: 0.,
        },
    );
    assert_eq!(risk.value_expected_return_bps, 0.);
    assert_eq!(risk.growth_expected_return_bps, 0.);
    assert_eq!(risk.value_minus_growth_spread_bps, 0.);
    let a = evaluate_papanikolaou_two_sector_investment_specific_sdf(
        &PapanikolaouTwoSectorIstSdfSpec {
            ist_shock_volatility: 0.04,
            neutral_productivity_volatility: 0.,
            risk_aversion_gamma: 2.,
            eis_psi: 0.5,
            investment_growth_option_beta: 1.,
        },
    );
    assert_eq!(a.neutral_shock_risk_price, 0.);
    assert_eq!(a.ist_shock_risk_price, 0.);
    assert_eq!(a.value_minus_growth_ist_premium_bps, 0.);
    assert_eq!(a.investment_minus_consumption_spread_bps, 0.);
}

#[test]
fn production_risk_respects_small_productivity_shocks_and_separable_preferences() {
    let c = Dual2::<1>::from_value;
    let value = |sigma| {
        evaluate_kaltenbrunner_lochstoer_production_consumption_smoothing_lrr(
            &KaltenbrunnerLochstoerProductionLrrSpec {
                risk_aversion_gamma: c(5.),
                eis_psi: c(1.5),
                productivity_shock_vol: Dual2::variable(sigma, 0),
                capital_adjustment_cost: c(0.),
                capital_persistence_phi: c(0.999),
            },
        )
    };
    let no = value(0.);
    assert_eq!(no.pricing_kernel_sharpe_ratio.val, 0.);
    let erp = no.unlevered_equity_premium_bps;
    assert_eq!(erp.val, 0.);
    assert!(erp.d2[0][0] > 0.);
    close(
        erp.d2[0][0],
        2e8 * value(1e-4).unlevered_equity_premium_bps.val,
    );
    let croce = evaluate_croce_long_run_productivity_rd_q_theory_sdf(
        &CroceLongRunProductivityQTheorySpec {
            risk_aversion_gamma: 0.5,
            eis_psi: 2.,
            long_run_productivity_vol: 0.01,
            short_run_productivity_vol: 0.,
            capital_adjustment_curvature: 0.,
        },
    );
    assert_eq!(croce.long_run_productivity_risk_price, 0.);
    assert_eq!(croce.tobins_q_news_elasticity, 0.);
    assert_eq!(croce.production_equity_premium_bps, 0.);
}

#[test]
fn firms_without_fixed_costs_or_options_have_the_asset_beta() {
    let r = evaluate_carlson_fisher_giammarino_operating_leverage_growth_option_sdf(
        &CarlsonFisherGiammarinoLeverageConfig {
            unlevered_asset_beta: 0.7,
            operating_fixed_cost_ratio: 0.,
            growth_option_value_share: 0.,
            growth_option_elasticity: 1.9,
            aggregate_market_risk_premium: 1e-5,
        },
    );
    assert_eq!(r.operating_levered_aip_beta, 0.7);
    assert_eq!(r.conditional_equity_beta, 0.7);
    close(r.expected_equity_risk_premium, 7e-6);
}

#[test]
fn keynesian_response_satisfies_both_equations_with_a_small_determinant() {
    let mut spec = LjungqvistNewKeynesianReeSpec {
        risk_aversion_sigma: 1.,
        discount_factor_beta: 0.999999,
        calvo_phillips_kappa: 1e-4,
        taylor_inflation_phi_pi: 1.00001,
        taylor_output_phi_y: 0.,
        natural_rate_persistence_rho: 0.999999,
        natural_rate_shock_rn: 1e-6,
    };
    let a = evaluate_ljungqvist_new_keynesian_three_equation_ree(&spec);
    let rho = spec.natural_rate_persistence_rho;
    assert!(a.blanchard_kahn_determinacy_margin > 0.);
    close(
        (1. - rho) * a.equilibrium_output_gap + a.ex_ante_real_interest_rate,
        spec.natural_rate_shock_rn,
    );
    close(
        (1. - spec.discount_factor_beta * rho) * a.equilibrium_inflation,
        spec.calvo_phillips_kappa * a.equilibrium_output_gap,
    );
    assert!(a.ree_is_nkpc_conservation_error < 1e-15);
    spec.natural_rate_shock_rn = 0.;
    let flat = evaluate_ljungqvist_new_keynesian_three_equation_ree(&spec);
    assert_eq!(flat.ree_is_nkpc_conservation_error, 0.);
}

#[test]
fn calvo_impact_matches_the_habit_adjusted_output_contraction() {
    let p = ChristianoEichenbaumEvansNkSpec {
        calvo_price_stickiness_xi_p: 0.68,
        inflation_indexation_iota_p: 0.45,
        discount_factor_beta: 0.99,
        habit_persistence_h: 0.7,
        investment_adjustment_curvature_kappa_i: 4.5,
        steady_state_investment_share: 0.22,
        real_interest_rate_shock: 0.01,
    };
    let a = evaluate_christiano_eichenbaum_evans_calvo_investment_nk_impulse(&p);
    let contraction = 0.01 * (0.78 * 0.3 / 1.7 + 0.22 / (4.5 * 1.99));
    close(
        a.contractionary_inflation_impulse_response,
        contraction * 1.7 / 0.3 * a.hybrid_nkpc_marginal_cost_slope,
    );
}

#[test]
fn nominal_ten_year_yield_matches_the_geometric_inflation_path_to_unit_persistence() {
    type D = Dual2<1>;
    let c = D::from_value;
    let a = evaluate_piazzesi_schneider_stagflation_nominal_bond_term_premium(
        &PiazzesiSchneiderNominalBondSpec {
            real_short_rate_r_real: c(0.01),
            expected_inflation_pi0: c(0.03),
            relative_risk_aversion_gamma: c(3.),
            real_growth_persistence_phi_x: c(1.),
            inflation_persistence_phi_pi: D::variable(1., 0),
            real_growth_volatility_sigma_x: c(0.),
            inflation_volatility_sigma_pi: c(0.),
            growth_inflation_correlation_rho_x_pi: c(-1.),
        },
    );
    assert_eq!(a.nominal_bond_term_premium.val, 0.);
    let yield10 = a.equilibrium_long_nominal_bond_yield;
    close(yield10.val, 0.04);
    close(yield10.d1[0], 0.03 * 4.5);
    close(yield10.d2[0][0], 0.03 * 24.);
}

#[test]
fn intermediary_loading_prices_the_covariance_not_the_realization() {
    let c = Dual::<1>::from_value;
    for shock in [-0.001, 0., 0.001] {
        let r = evaluate_adrian_etula_muir_broker_dealer_leverage_sdf(
            &AdrianEtulaMuirBrokerDealerLeverageSpec {
                broker_dealer_leverage_ratio_l0: c(2.),
                seasonally_adjusted_leverage_growth_dl: Dual::variable(shock, 0),
                leverage_factor_price_of_risk_lambda_lev: c(0.002),
                leverage_shock_variance_sigma_l2: c(1e-6),
                asset_leverage_beta_loading_beta_i: c(1.4),
                shadow_var_constraint_tightness_phi: c(0.),
            },
        );
        close(r.intermediary_sdf_innovation.val, -2000. * shock);
        close(r.intermediary_sdf_innovation.d[0], -2000.);
        close(r.cross_sectional_expected_excess_return.val, 1.4 * 0.002);
        assert_eq!(r.cross_sectional_expected_excess_return.d[0], 0.);
    }
}

#[test]
fn enforced_borrowing_satisfies_debt_and_labor_first_order_conditions() {
    let c = Dual::<1>::from_value;
    let s = JermannQuadriniFinancialShockSpec {
        capital_stock_k: c(10.),
        working_capital_output_y: c(2.4),
        financial_enforcement_xi: c(0.42),
        risk_free_rate_r: c(0.032),
        corporate_tax_shield_tau: c(0.28),
        household_discount_factor_beta: c(0.975),
        equity_payout_cost_phi: c(0.18),
        equity_payout_gap_d: Dual::variable(-0.15, 0),
    };
    let a = evaluate_jermann_quadrini_financial_shocks_enforcement_constraint_credit_cycle(&s);
    close(
        (10. - a.binding_enforcement_debt_capacity.val / 1.032) * 0.42,
        2.4,
    );
    let payout_cost = 1. - 2. * 0.18 * 0.15;
    let debt_cost = 1. + 0.032 * 0.72;
    let mu = a.shadow_enforcement_multiplier_mu;
    close(
        debt_cost * payout_cost * (0.975 + 0.42 * mu.val / 1.032),
        1.,
    );
    let wedge = a.endogenous_financial_labor_wedge;
    close(wedge.val, payout_cost * mu.val);
    close(wedge.d[0], -2. * 0.18 * 1.032 * 0.975 / 0.42);
}

#[test]
fn independent_enforcement_and_productivity_risks_price_only_shared_exposures() {
    let c = Dual2::<2>::from_value;
    let eval = |sz, sx| {
        evaluate_jermann_quadrini_financial_shocks_enforcement_sdf(
            &JermannQuadriniFinancialShocksConfig {
                enforcement_capacity_xi: Dual2::variable(0.55, 1),
                equity_payout_adjustment_cost: c(0.),
                tfp_shock_volatility: sz,
                financial_shock_volatility: sx,
                risk_aversion_gamma: c(3.),
            },
        )
    };
    let a = eval(Dual2::variable(0.02, 0), c(0.04));
    let tfp = eval(Dual2::variable(0.02, 0), c(0.));
    let fin = eval(c(0.), c(0.04));
    let beta = 0.9825;
    let borrow = 0.65 / beta + 0.35;
    close(
        a.enforcement_shadow_multiplier.val,
        0.35 * (1. - beta) / (borrow * beta * 0.55),
    );
    let mu = a.enforcement_shadow_multiplier;
    assert_eq!(a.financial_labor_wedge.into_parts(), mu.into_parts());
    close(mu.d1[1], -mu.val / 0.55);
    close(mu.d2[1][1], 2. * mu.val / 0.55_f64.powi(2));
    close(a.amplified_equity_volatility.val, 0.004_688_912_596_665_325);
    close(
        a.amplified_equity_volatility.val.powi(2),
        tfp.amplified_equity_volatility.val.powi(2) + fin.amplified_equity_volatility.val.powi(2),
    );
    close(
        a.financial_shock_equity_premium_bps.val,
        0.671_942_660_487_299_9,
    );
    close(
        a.financial_shock_equity_premium_bps.val,
        tfp.financial_shock_equity_premium_bps.val + fin.financial_shock_equity_premium_bps.val,
    );
    close(
        a.financial_shock_equity_premium_bps.d1[0],
        tfp.financial_shock_equity_premium_bps.d1[0],
    );
    close(
        a.financial_shock_equity_premium_bps.d2[0][0],
        2. * tfp.financial_shock_equity_premium_bps.val / (0.02 * 0.02),
    );
}

#[test]
fn specialist_leverage_binds_only_below_required_capital() {
    let c = Dual::<1>::from_value;
    for (wealth, leverage, slope) in [(0.8, 1., 0.), (0.25, 1., 0.), (0.125, 4. / 3., -32. / 9.)] {
        let a = evaluate_he_krishnamurthy_intermediary_capital_constraint_sdf(
            &HeKrishnamurthyIntermediarySdfSpec {
                intermediary_wealth_share_wi: Dual::variable(wealth, 0),
                capital_constraint_threshold_w_star: c(0.25),
                equity_intermediation_pledgeability_m: c(0.5),
                specialist_risk_aversion_gamma: c(3.),
                fundamental_growth_rate_ga: c(0.02),
                asset_return_volatility_sigma_a: c(0.1),
                subjective_discount_rate_rho: c(0.01),
            },
        );
        close(a.effective_intermediary_leverage_multiplier.val, leverage);
        close(a.effective_intermediary_leverage_multiplier.d[0], slope);
        close(
            a.conditional_intermediary_equity_premium.val,
            0.03 * leverage,
        );
    }
}

#[test]
fn liquidity_spiral_satisfies_the_fixed_point_up_to_instability() {
    let c = Dual::<1>::from_value;
    let eval = |phi| {
        evaluate_brunnermeier_pedersen_margin_spiral_liquidity(
            &BrunnermeierPedersenMarginSpiralLiquiditySpec {
                customer_order_imbalance_z0: c(1.25),
                speculator_liquid_wealth_w: c(2.),
                baseline_margin_requirement_m0: c(0.125),
                margin_illiquidity_sensitivity_psi: c(0.5),
                funding_shadow_cost_phi: Dual::variable(phi, 0),
                fundamental_volatility_sigma_v: c(0.2),
            },
        )
    };
    let x = eval(0.95);
    let lambda = x.equilibrium_market_illiquidity_lambda;
    close(
        lambda.val,
        x.loss_spiral_illiquidity_wedge.val + 0.95 * (0.5 * lambda.val + lambda.val / 2.),
    );
    close(x.margin_spiral_amplification_multiplier.val, 20.);
    close(x.margin_spiral_amplification_multiplier.d[0], 400.);
    assert_eq!(eval(0.).margin_spiral_amplification_multiplier.val, 1.);
    assert!(
        eval(1.)
            .margin_spiral_amplification_multiplier
            .val
            .is_infinite()
    );
}

#[test]
fn fully_insured_households_have_the_complete_market_kernel() {
    let c = Dual::<1>::from_value;
    let x = evaluate_alvarez_jermann_endogenous_solvency_constraint_sdf(
        &AlvarezJermannEndogenousSolvencySdfSpec {
            aggregate_consumption_volatility: Dual::variable(1e-5, 0),
            recession_income_dispersion: c(0.),
            relative_risk_aversion: c(4.),
            solvency_punishment_tightness: c(0.2),
            subjective_discount_rate: c(0.01),
        },
    );
    assert_eq!(x.solvency_constrained_sdf_volatility.val, 4e-5);
    assert_eq!(x.solvency_constrained_sdf_volatility.d[0], 4.);
    assert_eq!(
        x.solvency_constrained_sdf_volatility.into_parts(),
        x.complete_market_sdf_volatility.into_parts()
    );
}

fn bank_run(s: [f64; 7]) -> DiamondDybvigGoldsteinPauznerBankRunAnalytics<Dual2<2>> {
    let [r, b, l, p, t, m, s] = s;
    let c = Dual2::<2>::from_value;
    evaluate_diamond_dybvig_goldstein_pauzner_bank_run_global_game(
        &DiamondDybvigGoldsteinPauznerBankRunSpec {
            short_term_deposit_payout_r1: c(r),
            long_term_asset_return_r_bar: c(b),
            liquid_reserve_ratio_l: Dual2::variable(l, 0),
            fire_sale_recovery_fraction_psi: c(p),
            impatient_depositor_fraction_lambda: c(t),
            fundamental_prior_mean_mu_theta: Dual2::variable(m, 1),
            fundamental_volatility_sigma_theta: c(s),
        },
    )
}

#[test]
fn mandatory_bank_liquidation_never_pays_unfunded_withdrawals() {
    for s in [
        [1.03, 1.25, 0.1, 0.4, 0.65, 4., 0.12],
        [1.25, 1.5, 0.5, 0.5, 0.6, 2., 0.12],
    ] {
        let x = bank_run(s);
        let cash = s[2] + s[3] * (1. - s[2]);
        close(x.early_liquidation_capacity_l_fire.val, cash);
        assert_eq!(
            x.critical_fundamental_run_threshold_theta_star.val,
            f64::INFINITY
        );
        assert_eq!(x.ex_ante_bank_run_probability.val, 1.);
        let welfare = x.expected_depositor_welfare_value;
        close(welfare.val, cash);
        assert_eq!(welfare.d1, [1. - s[3], 0.]);
        assert_eq!(welfare.d2, [[0.; 2]; 2]);
    }
}

#[test]
fn bank_run_threshold_and_welfare_match_integrated_payouts() {
    // Separate 70-digit quadratures over the withdrawal fraction n
    // (split at l/r1 and L/r1) and the Gaussian fundamental.
    let a = bank_run([1.06, 1.55, 0.22, 0.65, 0.3, 2.15, 0.18]);
    close(
        a.critical_fundamental_run_threshold_theta_star.val,
        2.014_669_461_508_349,
    );
    close(a.ex_ante_bank_run_probability.val, 0.226_074_747_129_813_7);
    let w = a.expected_depositor_welfare_value;
    close(w.val, 2.086_110_813_277_296);
    close(w.d1[0], 10.828_967_885_117_994);
    close(w.d2[1][1], -9.228_130_893_588_577);
    let b = bank_run([1.01, 1.2, 0.75, 0.5, 0.2, 1.05, 0.15]);
    close(
        b.critical_fundamental_run_threshold_theta_star.val,
        1.274_753_925_904_232_6,
    );
    close(
        b.expected_depositor_welfare_value.val,
        0.893_576_431_291_953_2,
    );
}

#[test]
fn reserve_surpluses_and_tiny_fundamental_volatility_conserve_bank_assets() {
    let liquid = bank_run([1.01, 1.5, 0.99, 0.88, 0.2, 1.8, 1e-300]);
    let w = liquid.expected_depositor_welfare_value;
    close(w.val, 0.99 + 0.01 * 1.5 * 1.8);
    close(w.d1[0], 1. - 1.5 * 1.8);
    close(w.d1[1], 0.015);
    close(w.d2[0][1], -1.5);
    let scarce = bank_run([1.25, 1.5, 0.5, 0.5, 0.599_999, 2., 0.12]);
    close(
        scarce.critical_fundamental_run_threshold_theta_star.val / 8.173_250_268_147_74e10,
        1.,
    );
    assert_eq!(scarce.expected_depositor_welfare_value.val, 0.75);
    assert_eq!(scarce.expected_depositor_welfare_value.d1, [0.5, 0.]);
}

#[test]
fn brandless_and_non_hiring_companies_have_no_related_spread() {
    let c = Dual::<1>::from_value;
    let brand = evaluate_belo_lin_vitorino_brand_capital_intangible_sdf(
        &BeloLinVitorinoBrandCapitalSdfConfig {
            advertising_to_brand_capital_rate: c(0.),
            brand_to_physical_capital_ratio: Dual::variable(0., 0),
            brand_depreciation_rate: c(0.1),
            brand_adjustment_convexity: c(0.),
            aggregate_productivity_beta: c(1.),
        },
    );
    assert_eq!(brand.marginal_q_brand_capital.val, 1.);
    assert_eq!(brand.brand_value_share_of_firm.val, 0.);
    assert_eq!(brand.brand_capital_risk_premium_bps.val, 0.);
    assert!(brand.total_expected_equity_return_bps.val.is_nan());
    close(brand.brand_value_share_of_firm.d[0], 1. / 1.06);
    let firm = evaluate_kuehn_simutin_wang_labor_search_tightness_sdf(
        &KuehnSimutinWangLaborSearchCapmConfig {
            vacancy_to_unemployment_tightness: 0.01,
            matching_efficiency_shock: 0.,
            firm_hiring_replacement_intensity: 0.,
            market_factor_beta: 1.2,
            vacancy_posting_cost_ratio: 0.01,
        },
    );
    close(
        firm.job_finding_rate,
        0.01 / (1. + 0.01_f64.powf(1.27)).powf(1. / 1.27),
    );
    assert_eq!(firm.labor_tightness_beta, 0.);
    assert_eq!(firm.matching_efficiency_risk_premium_bps, 0.);
    assert!(firm.expected_equity_excess_return_bps.is_nan());
}

#[test]
fn zero_pricing_risk_does_not_create_returns() {
    let no_kernel =
        evaluate_berk_green_naik_endogenous_growth_option_sdf(&BerkGreenNaikGrowthOptionSdfSpec {
            book_to_market_ratio: 0.8,
            interest_rate: 0.,
            active_project_systematic_beta: 1.1,
            project_obsolescence_hazard: 0.2,
            pricing_kernel_volatility: 0.,
        });
    assert_eq!(no_kernel.book_to_market_value_spread_bps, 0.);
    assert_eq!(no_kernel.expected_firm_excess_return_bps, 0.);
    let no_capital = evaluate_boldrin_christiano_fisher_habit_multisector_production_sdf(
        &BoldrinChristianoFisherHabitConfig {
            habit_persistence_b: 0.,
            intersectoral_immobility: 0.,
            productivity_shock_volatility: 0.,
            consumption_growth_rate: 0.02,
            time_discount_factor: 0.99,
        },
    );
    assert_eq!(no_capital.effective_habit_curvature, 1.);
    assert_eq!(no_capital.tobin_q_volatility, 0.);
    assert_eq!(no_capital.production_equity_risk_premium_bps, 0.);
    close(
        no_capital.equilibrium_risk_free_rate_bps,
        1e4 * (0.02 - 0.99_f64.ln()),
    );
}

#[test]
fn new_capital_has_unit_vintage_ratio_and_no_premium_from_absent_frontier_news() {
    let c = Dual::<1>::from_value;
    let cfg = LinPalazzoYangOldCapitalAgeSdfConfig {
        firm_capital_age_years: Dual::variable(0., 0),
        frontier_tech_volatility: c(0.),
        adoption_fixed_cost: c(0.),
        old_capital_operating_cost: c(0.),
        embodied_tech_risk_price: c(0.1),
    };
    let age = evaluate_lin_palazzo_yang_old_capital_mortality_sdf(&cfg);
    assert!(age.technology_adoption_hazard.val.is_nan());
    assert!(age.frontier_obsolescence_beta.val.is_nan());
    assert!(age.firm_expected_excess_return.val.is_nan());
    assert_eq!(age.old_minus_young_capital_spread_bps.val, 0.);
    let ratio = cfg.try_vintage_capital_ratio().unwrap();
    close(ratio.val, 1.);
    close(ratio.d[0], 4. * (-0.028_f64).ln_1p() - 0.02);
    let no_patents = evaluate_kogan_papanikolaou_seru_stoffman_patent_innovation_sdf(
        &KoganPapanikolaouSeruStoffmanPatentSdfConfig {
            own_patent_innovation_intensity: 0.,
            rival_patent_creative_destruction: 0.,
            creative_destruction_erosion_theta: 0.5,
            aggregate_innovation_volatility: 0.,
            displacement_sdf_risk_price: 2.,
        },
    );
    assert_eq!(no_patents.patent_monopoly_tobin_q, 1.);
    assert_eq!(no_patents.net_creative_destruction_growth_bps, 0.);
    assert_eq!(no_patents.creative_destruction_sdf_beta, 0.);
}

#[test]
fn knowledge_survives_obsolescence_once_and_risk_vanishes_without_new_research() {
    let c = Dual::<1>::from_value;
    let eval = |s| {
        evaluate_kung_schmid_endogenous_rd_long_run_risk_sdf(&KungSchmidEndogenousRdLrrSdfConfig {
            rd_investment_to_output_ratio: c(s),
            rd_innovation_elasticity_eta: c(0.5),
            patent_obsolescence_rate: Dual::variable(0.01, 0),
            epstein_zin_risk_aversion: c(4.),
            early_resolution_preference_wedge: c(0.),
        })
    };
    let flat = eval(0.);
    assert_eq!(flat.endogenous_long_run_risk_exposure.val, 0.);
    close(flat.endogenous_productivity_growth_bps.val, -100.);
    let stock = eval(0.04);
    close(
        stock.endogenous_productivity_growth_bps.val,
        1e4 * (0.28 * 0.2 - 0.01),
    );
    assert_eq!(stock.endogenous_productivity_growth_bps.d[0], -1e4);
    assert_eq!(stock.endogenous_rd_equity_risk_premium_bps.val, 0.);
}

#[test]
fn competition_and_zero_investment_variance_preserve_the_unpriced_limit() {
    let c = Dual2::<1>::from_value;
    let a = evaluate_garlappi_song_capital_utilization_monopoly_sdf(
        &GarlappiSongCapitalUtilizationSdfConfig {
            monopoly_markup_ratio: c(1.),
            utilization_elasticity_xi: c(0.8),
            ist_shock_volatility: Dual2::variable(0., 0),
            firm_investment_beta: c(0.7),
            household_risk_aversion_gamma: c(3.),
        },
    );
    close(a.output_ist_shock_elasticity.val, 0.45 * 0.8);
    assert_eq!(a.utilization_adjusted_equity_premium_bps.val, 0.);
    assert_eq!(a.sdf_variance.val, 0.);
    close(
        a.sdf_variance.d2[0][0],
        2. * a.ist_market_price_of_risk.d1[0].powi(2),
    );
}

#[test]
fn investment_respects_the_stated_capital_boundaries() {
    let eval = |q| {
        evaluate_kogan_real_investment_irreversibility_production_sdf(
            &KoganIrreversibleInvestmentSdfConfig {
                tobins_q_ratio: q,
                upper_investment_trigger_q: 1.02,
                lower_irreversibility_boundary_q: 0.98,
                productivity_shock_volatility: 0.2,
                max_investment_capacity_rate: 0.15,
                risk_aversion_gamma: 3.,
            },
        )
    };
    for q in [0.05, 0.98] {
        assert_eq!(eval(q).optimal_investment_rate, 0.);
    }
    for q in [1.02, 100.] {
        assert_eq!(eval(q).optimal_investment_rate, 0.15);
    }
    close(eval(1.).boundary_volatility_amplification, 1.);
    close(
        eval(0.98).conditional_return_volatility_pct,
        eval(1.02).conditional_return_volatility_pct,
    );
}

#[test]
fn technology_adoption_beta_is_feasible_and_prices_shared_news_only() {
    for (w, v, sigma) in [
        (0.42, 0.018, 0.15),
        (0., 0.018, 0.15),
        (0.5, 0., 0.15),
        (1., 0.018, 1e-6),
    ] {
        let q = evaluate_pastor_veronesi_technological_revolution_adoption_sdf(
            &PastorVeronesiTechnologicalConfig {
                posterior_productivity_mean: 0.032,
                learning_uncertainty_variance: v,
                economy_adoption_share: w,
                risk_aversion_gamma: 4.,
                fundamental_volatility: sigma,
            },
        );
        let old = sigma * sigma + w * w * v;
        let new = q.new_technology_return_volatility.powi(2);
        let cov = old * q.adoption_systematic_beta;
        assert!(cov * cov <= old * new * (1. + 1e-14));
        close(cov, sigma * sigma + 14_f64.sqrt() * w * w * v);
        close(q.adoption_equilibrium_risk_premium_bps, 4e4 * cov);
        close(
            q.new_economy_market_to_book.ln(),
            0.032 + new / 2. - 4. * cov,
        );
        if w == 0. || v == 0. {
            assert_eq!(q.adoption_systematic_beta, 1.);
        }
    }
}

#[test]
fn durable_amplification_reconciles_the_reported_end_of_period_stock() {
    // E_t=0.1 and D_t=1 imply D_(t-1)=0.9/0.8 and delta+g=E_t/D_(t-1).
    let c = Dual::<1>::from_value;
    let a = evaluate_gomes_kogan_yogo_durable_output_cyclicality_sdf(
        &GomesKoganYogoDurableGoodsOutputSdfConfig {
            durable_expenditure_to_stock_ratio: Dual::variable(0.1, 0),
            nondurable_consumption_growth: c(0.02),
            durable_depreciation_rate: c(0.2),
            durable_nondurable_substitution_elasticity: c(0.8),
            sector_output_durability_beta: c(1.),
        },
    );
    let ratio = a.durable_demand_amplification_multiplier;
    close(ratio.val, 0.9 / 0.8 / 0.1);
    close(ratio.d[0], -1. / 0.8 / 0.1_f64.powi(2));
}

#[test]
fn external_finance_premium_and_acceleration_vanish_without_agency_costs_or_debt() {
    let c = Dual::<1>::from_value;
    let eval = |assets, cost| {
        evaluate_bernanke_gertler_gilchrist_financial_accelerator(
            &BernankeGertlerGilchristAcceleratorSpec {
                capital_asset_value_qk: Dual::variable(assets, 0),
                entrepreneur_net_worth_n: c(100.),
                csv_auditing_cost_fraction_mu: c(cost),
                efp_leverage_elasticity_nu: c(0.2),
                risk_free_real_rate_r: c(0.02),
                unexpected_asset_price_shock_dq: c(0.03),
            },
        )
    };
    for a in [eval(100., 0.3), eval(400., 0.)] {
        assert_eq!(a.required_expected_return_on_capital.val, 0.02);
        assert_eq!(a.external_finance_premium_spread.val, 0.);
        assert_eq!(a.amplified_investment_impulse.val, 0.03);
    }
    let a = eval(400., 0.3);
    let price = a.external_finance_premium_spread;
    let elasticity = 400. * price.d[0] / (1. + price.val);
    close(
        a.bgg_investment_accelerator_multiplier.val,
        1. + 3. * elasticity,
    );
    close(
        a.required_expected_return_on_capital.val,
        1.02 * (1. + price.val) - 1.,
    );
}

fn credit_cycle<T: ql_ad::Real>(
    eta: T,
    debt: T,
    next_price: T,
) -> KiyotakiMooreCollateralCycleReport<T> {
    let c = T::from_f64;
    evaluate_kiyotaki_moore_collateral_credit_cycle_multiplier(&KiyotakiMooreCollateralCycleSpec {
        land_asset_price_q: c(100.),
        expected_next_land_price_q_next: next_price,
        gross_interest_rate_r_gross: c(1.25),
        farmer_productivity_a: c(20.),
        existing_land_holding_k_prev: c(1.),
        inherited_debt_b_prev: debt,
        intertemporal_price_elasticity_eta: eta,
    })
}

#[test]
fn credit_cycle_matches_the_steady_state_land_response() {
    let c = Dual::<1>::from_value;
    for eta in [0., 1e-8, 0.2, 2., 10.] {
        let a = credit_cycle(Dual::<1>::variable(eta, 0), c(80.), c(100.));
        close(a.static_net_worth_leverage_multiplier.val, 5.);
        let elasticity = a.dynamic_credit_cycle_amplification_multiplier;
        // Eq. (15a) and (17) after multiplying through by the supply elasticity.
        close((1. + eta) * elasticity.val, eta + 5.);
        close(elasticity.d[0], -4. / (1. + eta).powi(2));
    }
}

#[test]
fn credit_cycle_does_not_create_down_payments_for_insolvent_borrowers() {
    for debt in [96., 100.] {
        let a = credit_cycle(0.2, debt, 100.);
        assert_eq!(a.constrained_farmer_net_worth, 120. - 1.25 * debt);
        assert_eq!(a.collateral_constrained_land_demand, 0.);
        assert_eq!(a.maximum_pledgeable_debt_capacity, 0.);
        assert!(a.static_net_worth_leverage_multiplier.is_nan());
    }
    let a = credit_cycle(0.2, 80., 125.);
    assert_eq!(a.required_down_payment_user_cost, 0.);
    assert!(a.collateral_constrained_land_demand.is_nan());
    assert!(a.maximum_pledgeable_debt_capacity.is_nan());
    let b = credit_cycle(0.2, 80., 0.);
    assert_eq!(b.required_down_payment_user_cost, 100.);
    assert_eq!(b.maximum_pledgeable_debt_capacity, 0.);
}

#[test]
fn paid_down_loan_preserves_the_small_unencumbered_harvest() {
    let a = evaluate_kiyotaki_moore_collateral_credit_cycle_multiplier(
        &KiyotakiMooreCollateralCycleSpec {
            land_asset_price_q: 1e16,
            expected_next_land_price_q_next: 1e16,
            gross_interest_rate_r_gross: 1.25,
            farmer_productivity_a: 1.,
            existing_land_holding_k_prev: 1.,
            inherited_debt_b_prev: 8e15,
            intertemporal_price_elasticity_eta: 1.,
        },
    );
    assert_eq!(a.constrained_farmer_net_worth, 1.);
    close(a.maximum_pledgeable_debt_capacity, 4.);
}

#[test]
fn negative_production_loading_is_a_hedge_with_positive_volatility() {
    // At low curvature, capital hedges the internal-habit household.
    // Report the magnitude while retaining the signed covariance in pricing.
    let x = evaluate_jermann_habit_capital_adjustment_cost_sdf(
        &JermannHabitCapitalAdjustmentSdfConfig {
            habit_persistence_parameter_b: 0.8,
            capital_adjustment_curvature: 0.01,
            productivity_shock_volatility: 0.02,
            utility_curvature_tau: 0.1,
            financial_leverage_multiplier: 1.,
        },
    );
    close(
        x.habit_sdf_pricing_kernel_volatility,
        0.002_472_276_539_825_976_3,
    );
    close(
        x.production_habit_equity_premium_bps,
        -0.035_390_463_237_301,
    );
}

#[test]
fn almost_exhausted_deposits_preserve_the_last_sale_proceeds() {
    // Reference integrates exact binary inputs at 120 digits. The
    // withdrawal buffer is less than 10^-12 units per unit deposited.
    let a = bank_run([
        1.067_878_772_896_746_3,
        1.937_574_706_602_117_4,
        0.199_070_173_291_492_4,
        0.887_425_964_667_611_9,
        0.852_003_167_851_3,
        2.,
        0.1,
    ]);
    close(
        a.critical_fundamental_run_threshold_theta_star.val / 7.638_735_092_164_628e23,
        1.,
    );
    assert_eq!(
        a.expected_depositor_welfare_value.val,
        a.early_liquidation_capacity_l_fire.val
    );
    assert_eq!(a.expected_depositor_welfare_value.d1[1], 0.);
}

#[test]
fn priced_arrivals_generate_linear_premia_and_reconciling_endpoints() {
    let c = Dual::<1>::from_value;
    let eval = |rate, share| {
        evaluate_kogan_papanikolaou_stoffman_technological_innovation_inequality_sdf(
            &KoganPapanikolaouStoffmanTechConfig {
                frontier_innovation_arrival_rate: Dual::variable(rate, 0),
                incumbent_displacement_share: c(0.25),
                firm_growth_option_share: c(share),
                stockholder_risk_aversion: c(4.),
                aggregate_output_volatility: c(0.02),
            },
        )
    };
    let flat = eval(0., 0.5);
    assert_eq!(flat.value_minus_growth_displacement_bps.val, 0.);
    close(
        flat.firm_equilibrium_risk_premium_bps.val,
        4e4 * 0.02_f64.powi(2),
    );
    let value = eval(0.12, 0.);
    let growth = eval(0.12, 1.);
    let spread = value.firm_equilibrium_risk_premium_bps - growth.firm_equilibrium_risk_premium_bps;
    close(spread.val, value.value_minus_growth_displacement_bps.val);
    close(
        spread.val,
        0.12 * flat.value_minus_growth_displacement_bps.d[0],
    );
    close(
        eval(0.24, 0.5).value_minus_growth_displacement_bps.val,
        2. * spread.val,
    );

    let epoch = |intensity| {
        evaluate_garleanu_panageas_yu_embodied_technology_displacement_sdf(
            &GarleanuPanageasYuDisplacementSdfSpec {
                frontier_innovation_intensity: intensity,
                displacement_erosion_rate: 0.25,
                cohort_turnover_rate: 0.06,
                risk_aversion_gamma: 4.,
                growth_option_firm_share: 0.6,
            },
        )
    };
    assert_eq!(epoch(0.).displacement_value_spread_bps, 0.);
    close(
        epoch(0.2).displacement_value_spread_bps,
        2. * epoch(0.1).displacement_value_spread_bps,
    );
}

#[test]
fn displacement_profiles_and_long_short_returns_price_one_innovation_loading() {
    let a = evaluate_garleanu_kogan_panageas_displacement_risk_sdf(
        &GarleanuKoganPanageasDisplacementRiskSdfConfig {
            relative_risk_aversion: 5.,
            cohort_arrival_rate_nu: 0.1,
            embodied_innovation_volatility: 0.12,
            neutral_productivity_volatility: 0.04,
            growth_option_share: 0.6,
        },
    );
    let price = 0.12 * a.displacement_risk_negative_market_price;
    close(a.displacement_value_minus_growth_spread, -0.6 * price);
    for p in a.cohort_profile {
        close(
            p.cohort_expected_excess_return,
            5. * 0.04 * 0.04 + p.displacement_innovation_loading * price,
        );
    }
    let small = evaluate_eisfeldt_papanikolaou_organization_capital_sdf(
        &EisfeldtPapanikolaouOrgCapitalSdfConfig {
            frontier_shock_risk_price: 1e-18,
            ..Default::default()
        },
    );
    let baseline = evaluate_eisfeldt_papanikolaou_organization_capital_sdf(
        &EisfeldtPapanikolaouOrgCapitalSdfConfig {
            frontier_shock_risk_price: 1.,
            ..Default::default()
        },
    );
    close(
        small.omk_organization_capital_spread * 1e18,
        baseline.omk_organization_capital_spread,
    );
}

#[test]
fn reserve_exhaustion_uses_the_one_sided_sale_sensitivity_at_zero_noise() {
    // At lambda*r1 = 0.5 the left derivative of retained assets is
    // (1-recovery)/recovery = 1. Excess reserves on the right earn cash.
    let mut s = [1.25, 1.5, 0.5, 0.5, 0.4, 6., 0.];
    let a = bank_run(s);
    let payout = a.expected_depositor_welfare_value;
    close(payout.val, 5.);
    close(payout.d1[0], 9.);
    close(payout.d1[1], 0.75);
    close(payout.d2[0][1], 1.5);
    s[5] = a.critical_fundamental_run_threshold_theta_star.val;
    assert_eq!(bank_run(s).ex_ante_bank_run_probability.val, 0.);
    s[5] = s[5].next_down();
    assert_eq!(bank_run(s).ex_ante_bank_run_probability.val, 1.);
    s[5] = 6.;
    s[2] = 0.500_001;
    close(bank_run(s).expected_depositor_welfare_value.d1[0], -8.);
}
