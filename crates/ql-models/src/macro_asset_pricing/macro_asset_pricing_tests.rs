#![allow(dead_code, unused_imports)]
use super::*;

#[cfg(test)]
mod gabaix_rare_disaster_suite64_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gabaix_variable_rare_disaster_invariants_and_ad_parity() {
        let base = GabaixVariableRareDisasterSpec {
            risk_aversion_gamma: 4.0_f64,
            time_preference_rho: 0.035,
            normal_consumption_growth_gc: 0.020,
            consumption_volatility_sigma_c: 0.018,
            current_disaster_probability_pt: 0.022,
            baseline_disaster_probability_p_star: 0.017,
            consumption_disaster_recovery_bc: 0.72,
            dividend_disaster_recovery_fd: 0.55,
            resilience_mean_reversion_phi_h: 0.18,
        };
        let r0 = evaluate_gabaix_variable_rare_disaster_resilience_equity_puzzle(&base);
        assert!(
            r0.equilibrium_price_dividend_ratio > 8.0 && r0.equilibrium_price_dividend_ratio < 40.0
        );
        assert!(r0.real_risk_free_rate > -0.02 && r0.real_risk_free_rate < 0.08);
        assert!(r0.conditional_equity_risk_premium > 0.02);

        let inputs = [
            base.risk_aversion_gamma,
            base.time_preference_rho,
            base.normal_consumption_growth_gc,
            base.consumption_volatility_sigma_c,
            base.current_disaster_probability_pt,
            base.baseline_disaster_probability_p_star,
            base.consumption_disaster_recovery_bc,
            base.dividend_disaster_recovery_fd,
            base.resilience_mean_reversion_phi_h,
        ];
        let mut dual_in = [Dual::<9>::from_f64(0.0); 9];
        for i in 0..9 {
            dual_in[i] = Dual::variable(inputs[i], i);
        }
        let spec_ad = GabaixVariableRareDisasterSpec {
            risk_aversion_gamma: dual_in[0],
            time_preference_rho: dual_in[1],
            normal_consumption_growth_gc: dual_in[2],
            consumption_volatility_sigma_c: dual_in[3],
            current_disaster_probability_pt: dual_in[4],
            baseline_disaster_probability_p_star: dual_in[5],
            consumption_disaster_recovery_bc: dual_in[6],
            dividend_disaster_recovery_fd: dual_in[7],
            resilience_mean_reversion_phi_h: dual_in[8],
        };
        let r_ad = evaluate_gabaix_variable_rare_disaster_resilience_equity_puzzle(&spec_ad);
        let eps = 1e-6;
        for i in 0..9 {
            let mut p = inputs;
            let mut m = inputs;
            p[i] += eps;
            m[i] -= eps;
            let mk = |v: [f64; 9]| GabaixVariableRareDisasterSpec {
                risk_aversion_gamma: v[0],
                time_preference_rho: v[1],
                normal_consumption_growth_gc: v[2],
                consumption_volatility_sigma_c: v[3],
                current_disaster_probability_pt: v[4],
                baseline_disaster_probability_p_star: v[5],
                consumption_disaster_recovery_bc: v[6],
                dividend_disaster_recovery_fd: v[7],
                resilience_mean_reversion_phi_h: v[8],
            };
            let rp = evaluate_gabaix_variable_rare_disaster_resilience_equity_puzzle(&mk(p));
            let rm = evaluate_gabaix_variable_rare_disaster_resilience_equity_puzzle(&mk(m));
            let fd = (rp.equilibrium_price_dividend_ratio - rm.equilibrium_price_dividend_ratio)
                / (2.0 * eps);
            assert!(
                r_ad.equilibrium_price_dividend_ratio.d[i].abs() > 1e-6,
                "zero derivative at {i}"
            );
            assert!((r_ad.equilibrium_price_dividend_ratio.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod campbell_vuolteenaho_bad_good_beta_icapm_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn campbell_vuolteenaho_bad_good_beta_icapm_invariants_and_ad_parity() {
        let base = CampbellVuolteenahoBadGoodBetaIcapmSpec {
            cash_flow_news_covariance_cov_cf: 0.0115_f64,
            discount_rate_news_covariance_cov_dr: 0.0145_f64,
            market_return_variance_var_m: 0.0250_f64,
            investor_relative_risk_aversion_gamma: 7.5_f64,
            log_linearization_discount_rho: 0.95_f64,
            return_forecasting_var_persistence_phi: 0.88_f64,
            idiosyncratic_alpha_adjustment_xi: 0.015_f64,
        };
        let r0 = evaluate_campbell_vuolteenaho_bad_beta_good_beta_icapm(&base);
        assert!(
            (r0.total_capm_beta_m - (r0.bad_cash_flow_beta_cf + r0.good_discount_rate_beta_dr))
                .abs()
                < 1e-12
        );
        assert!(r0.icapm_two_beta_required_risk_premium > 0.0);
        assert!(r0.single_beta_capm_value_alpha > 0.0);

        let x0 = [
            base.cash_flow_news_covariance_cov_cf,
            base.discount_rate_news_covariance_cov_dr,
            base.market_return_variance_var_m,
            base.investor_relative_risk_aversion_gamma,
            base.log_linearization_discount_rho,
            base.return_forecasting_var_persistence_phi,
            base.idiosyncratic_alpha_adjustment_xi,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_campbell_vuolteenaho_bad_beta_good_beta_icapm(
            &CampbellVuolteenahoBadGoodBetaIcapmSpec {
                cash_flow_news_covariance_cov_cf: xd[0],
                discount_rate_news_covariance_cov_dr: xd[1],
                market_return_variance_var_m: xd[2],
                investor_relative_risk_aversion_gamma: xd[3],
                log_linearization_discount_rho: xd[4],
                return_forecasting_var_persistence_phi: xd[5],
                idiosyncratic_alpha_adjustment_xi: xd[6],
            },
        );
        let h = 1e-6;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_campbell_vuolteenaho_bad_beta_good_beta_icapm(
                &CampbellVuolteenahoBadGoodBetaIcapmSpec {
                    cash_flow_news_covariance_cov_cf: xp[0],
                    discount_rate_news_covariance_cov_dr: xp[1],
                    market_return_variance_var_m: xp[2],
                    investor_relative_risk_aversion_gamma: xp[3],
                    log_linearization_discount_rho: xp[4],
                    return_forecasting_var_persistence_phi: xp[5],
                    idiosyncratic_alpha_adjustment_xi: xp[6],
                },
            );
            let rm = evaluate_campbell_vuolteenaho_bad_beta_good_beta_icapm(
                &CampbellVuolteenahoBadGoodBetaIcapmSpec {
                    cash_flow_news_covariance_cov_cf: xm[0],
                    discount_rate_news_covariance_cov_dr: xm[1],
                    market_return_variance_var_m: xm[2],
                    investor_relative_risk_aversion_gamma: xm[3],
                    log_linearization_discount_rho: xm[4],
                    return_forecasting_var_persistence_phi: xm[5],
                    idiosyncratic_alpha_adjustment_xi: xm[6],
                },
            );
            let fd = (rp.icapm_two_beta_required_risk_premium
                - rm.icapm_two_beta_required_risk_premium)
                / (2.0 * h);
            assert!(rad.icapm_two_beta_required_risk_premium.d[i].abs() > 1e-9);
            assert!((rad.icapm_two_beta_required_risk_premium.d[i] - fd).abs() < 1e-6);
        }
    }
}

#[cfg(test)]
mod drechsler_savov_schnabl_deposit_channel_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn drechsler_savov_schnabl_deposit_channel_invariants_and_ad_parity() {
        let base = DrechslerSavovSchnablDepositChannelSpec {
            fed_funds_policy_rate_f: 0.0525_f64,
            bank_branch_herfindahl_hhi: 0.24_f64,
            household_cash_substitution_elasticity_eps: 0.55_f64,
            bank_liquidity_management_cost_c: 0.0045_f64,
            wholesale_funding_sensitivity_delta: 0.35_f64,
            loan_illiquidity_spread_alpha: 1.80_f64,
            aggregate_liquidity_demand_kappa: 1.25_f64,
            policy_rate_hike_shock_df: 0.010_f64,
        };
        let r0 = evaluate_drechsler_savov_schnabl_deposit_channel_liquidity_premium(&base);
        assert!(
            r0.deposit_spread_passthrough_beta > 0.0 && r0.deposit_spread_passthrough_beta < 1.0
        );
        assert!(r0.bank_lending_contraction_rate < 0.0);
        assert!(r0.equilibrium_liquidity_premium_wedge > 0.0);

        let x0 = [
            base.fed_funds_policy_rate_f,
            base.bank_branch_herfindahl_hhi,
            base.household_cash_substitution_elasticity_eps,
            base.bank_liquidity_management_cost_c,
            base.wholesale_funding_sensitivity_delta,
            base.loan_illiquidity_spread_alpha,
            base.aggregate_liquidity_demand_kappa,
            base.policy_rate_hike_shock_df,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_drechsler_savov_schnabl_deposit_channel_liquidity_premium(
            &DrechslerSavovSchnablDepositChannelSpec {
                fed_funds_policy_rate_f: xd[0],
                bank_branch_herfindahl_hhi: xd[1],
                household_cash_substitution_elasticity_eps: xd[2],
                bank_liquidity_management_cost_c: xd[3],
                wholesale_funding_sensitivity_delta: xd[4],
                loan_illiquidity_spread_alpha: xd[5],
                aggregate_liquidity_demand_kappa: xd[6],
                policy_rate_hike_shock_df: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_drechsler_savov_schnabl_deposit_channel_liquidity_premium(
                &DrechslerSavovSchnablDepositChannelSpec {
                    fed_funds_policy_rate_f: xp[0],
                    bank_branch_herfindahl_hhi: xp[1],
                    household_cash_substitution_elasticity_eps: xp[2],
                    bank_liquidity_management_cost_c: xp[3],
                    wholesale_funding_sensitivity_delta: xp[4],
                    loan_illiquidity_spread_alpha: xp[5],
                    aggregate_liquidity_demand_kappa: xp[6],
                    policy_rate_hike_shock_df: xp[7],
                },
            );
            let rm = evaluate_drechsler_savov_schnabl_deposit_channel_liquidity_premium(
                &DrechslerSavovSchnablDepositChannelSpec {
                    fed_funds_policy_rate_f: xm[0],
                    bank_branch_herfindahl_hhi: xm[1],
                    household_cash_substitution_elasticity_eps: xm[2],
                    bank_liquidity_management_cost_c: xm[3],
                    wholesale_funding_sensitivity_delta: xm[4],
                    loan_illiquidity_spread_alpha: xm[5],
                    aggregate_liquidity_demand_kappa: xm[6],
                    policy_rate_hike_shock_df: xm[7],
                },
            );
            let fd = (rp.equilibrium_liquidity_premium_wedge
                - rm.equilibrium_liquidity_premium_wedge)
                / (2.0 * h);
            assert!(rad.equilibrium_liquidity_premium_wedge.d[i].abs() > 1e-9);
            assert!((rad.equilibrium_liquidity_premium_wedge.d[i] - fd).abs() < 1e-6);
        }
    }
}

#[cfg(test)]
mod farhi_gabaix_rare_disaster_exchange_rate_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn farhi_gabaix_rare_disaster_exchange_rate_invariants_and_ad_parity() {
        let base = FarhiGabaixRareDisasterExchangeRatePuzzleSpec {
            global_disaster_probability_p: 0.036_f64,
            world_disaster_recovery_b_star: 2.40_f64,
            home_country_resilience_h: 0.15_f64,
            foreign_country_resilience_h_star: 0.45_f64,
            resilience_mean_reversion_phi_h: 0.18_f64,
            domestic_productivity_growth_g: 0.018_f64,
            real_discount_rate_r_bar: 0.040_f64,
        };
        let r0 = evaluate_farhi_gabaix_rare_disaster_exchange_rate_uip(&base);
        // Home country has lower disaster resilience (0.15 < 0.45), so higher interest rate and positive carry premium
        assert!(r0.domestic_real_interest_rate > r0.foreign_real_interest_rate);
        assert!(r0.expected_disaster_fx_carry_excess_return > 0.0);
        assert!(r0.implied_fama_uip_regression_slope < 0.0);

        let x0 = [
            base.global_disaster_probability_p,
            base.world_disaster_recovery_b_star,
            base.home_country_resilience_h,
            base.foreign_country_resilience_h_star,
            base.resilience_mean_reversion_phi_h,
            base.domestic_productivity_growth_g,
            base.real_discount_rate_r_bar,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_farhi_gabaix_rare_disaster_exchange_rate_uip(
            &FarhiGabaixRareDisasterExchangeRatePuzzleSpec {
                global_disaster_probability_p: xd[0],
                world_disaster_recovery_b_star: xd[1],
                home_country_resilience_h: xd[2],
                foreign_country_resilience_h_star: xd[3],
                resilience_mean_reversion_phi_h: xd[4],
                domestic_productivity_growth_g: xd[5],
                real_discount_rate_r_bar: xd[6],
            },
        );
        let h = 1e-6;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_farhi_gabaix_rare_disaster_exchange_rate_uip(
                &FarhiGabaixRareDisasterExchangeRatePuzzleSpec {
                    global_disaster_probability_p: xp[0],
                    world_disaster_recovery_b_star: xp[1],
                    home_country_resilience_h: xp[2],
                    foreign_country_resilience_h_star: xp[3],
                    resilience_mean_reversion_phi_h: xp[4],
                    domestic_productivity_growth_g: xp[5],
                    real_discount_rate_r_bar: xp[6],
                },
            );
            let rm = evaluate_farhi_gabaix_rare_disaster_exchange_rate_uip(
                &FarhiGabaixRareDisasterExchangeRatePuzzleSpec {
                    global_disaster_probability_p: xm[0],
                    world_disaster_recovery_b_star: xm[1],
                    home_country_resilience_h: xm[2],
                    foreign_country_resilience_h_star: xm[3],
                    resilience_mean_reversion_phi_h: xm[4],
                    domestic_productivity_growth_g: xm[5],
                    real_discount_rate_r_bar: xm[6],
                },
            );
            let fd = (rp.expected_disaster_fx_carry_excess_return
                - rm.expected_disaster_fx_carry_excess_return)
                / (2.0 * h);
            assert!(rad.expected_disaster_fx_carry_excess_return.d[i].abs() > 1e-9);
            assert!((rad.expected_disaster_fx_carry_excess_return.d[i] - fd).abs() < 1e-6);
        }
    }
}

#[cfg(test)]
mod gertler_karadi_unconventional_monetary_policy_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gertler_karadi_unconventional_monetary_policy_invariants_and_ad_parity() {
        let base = GertlerKaradiUnconventionalMonetaryPolicySpec {
            risk_free_deposit_rate_r: 0.035_f64,
            moral_hazard_divertible_fraction_lambda: 0.38_f64,
            franchise_net_worth_multiplier_nu: 1.55_f64,
            excess_return_shadow_value_mu: 0.042_f64,
            central_bank_intermediation_share_psi: 0.18_f64,
            central_bank_efficiency_cost_tau: 0.0015_f64,
            capital_quality_shock_xi: 0.25_f64,
        };
        let r0 = evaluate_gertler_karadi_intermediary_credit_policy(&base);
        assert!(r0.total_intermediation_leverage_phi_c > r0.endogenous_private_leverage_ratio_phi);
        assert!(r0.equilibrium_credit_spread_bps > 0.0);
        assert!(r0.unconventional_policy_spread_relief_bps > 0.0);

        let x0 = [
            base.risk_free_deposit_rate_r,
            base.moral_hazard_divertible_fraction_lambda,
            base.franchise_net_worth_multiplier_nu,
            base.excess_return_shadow_value_mu,
            base.central_bank_intermediation_share_psi,
            base.central_bank_efficiency_cost_tau,
            base.capital_quality_shock_xi,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_gertler_karadi_intermediary_credit_policy(
            &GertlerKaradiUnconventionalMonetaryPolicySpec {
                risk_free_deposit_rate_r: xd[0],
                moral_hazard_divertible_fraction_lambda: xd[1],
                franchise_net_worth_multiplier_nu: xd[2],
                excess_return_shadow_value_mu: xd[3],
                central_bank_intermediation_share_psi: xd[4],
                central_bank_efficiency_cost_tau: xd[5],
                capital_quality_shock_xi: xd[6],
            },
        );
        let h = 1e-6;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_gertler_karadi_intermediary_credit_policy(
                &GertlerKaradiUnconventionalMonetaryPolicySpec {
                    risk_free_deposit_rate_r: xp[0],
                    moral_hazard_divertible_fraction_lambda: xp[1],
                    franchise_net_worth_multiplier_nu: xp[2],
                    excess_return_shadow_value_mu: xp[3],
                    central_bank_intermediation_share_psi: xp[4],
                    central_bank_efficiency_cost_tau: xp[5],
                    capital_quality_shock_xi: xp[6],
                },
            );
            let rm = evaluate_gertler_karadi_intermediary_credit_policy(
                &GertlerKaradiUnconventionalMonetaryPolicySpec {
                    risk_free_deposit_rate_r: xm[0],
                    moral_hazard_divertible_fraction_lambda: xm[1],
                    franchise_net_worth_multiplier_nu: xm[2],
                    excess_return_shadow_value_mu: xm[3],
                    central_bank_intermediation_share_psi: xm[4],
                    central_bank_efficiency_cost_tau: xm[5],
                    capital_quality_shock_xi: xm[6],
                },
            );
            let fd =
                (rp.equilibrium_credit_spread_bps - rm.equilibrium_credit_spread_bps) / (2.0 * h);
            assert!(rad.equilibrium_credit_spread_bps.d[i].abs() > 1e-9);
            assert!((rad.equilibrium_credit_spread_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod brunnermeier_pedersen_margin_spiral_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn brunnermeier_pedersen_margin_spiral_invariants_and_ad_parity() {
        let base = BrunnermeierPedersenMarginSpiralLiquiditySpec {
            customer_order_imbalance_z0: 1.50_f64,
            speculator_liquid_wealth_w: 4.20_f64,
            baseline_margin_requirement_m0: 0.12_f64,
            margin_illiquidity_sensitivity_psi: 0.35_f64,
            funding_shadow_cost_phi: 0.85_f64,
            fundamental_volatility_sigma_v: 0.18_f64,
        };
        let r0 = evaluate_brunnermeier_pedersen_margin_spiral_liquidity(&base);
        assert!(r0.margin_spiral_amplification_multiplier > 1.0);
        assert!(r0.equilibrium_market_illiquidity_lambda > r0.loss_spiral_illiquidity_wedge);
        assert!(r0.equilibrium_destabilizing_margin > base.baseline_margin_requirement_m0);

        let x0 = [
            base.customer_order_imbalance_z0,
            base.speculator_liquid_wealth_w,
            base.baseline_margin_requirement_m0,
            base.margin_illiquidity_sensitivity_psi,
            base.funding_shadow_cost_phi,
            base.fundamental_volatility_sigma_v,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_brunnermeier_pedersen_margin_spiral_liquidity(
            &BrunnermeierPedersenMarginSpiralLiquiditySpec {
                customer_order_imbalance_z0: xd[0],
                speculator_liquid_wealth_w: xd[1],
                baseline_margin_requirement_m0: xd[2],
                margin_illiquidity_sensitivity_psi: xd[3],
                funding_shadow_cost_phi: xd[4],
                fundamental_volatility_sigma_v: xd[5],
            },
        );
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_brunnermeier_pedersen_margin_spiral_liquidity(
                &BrunnermeierPedersenMarginSpiralLiquiditySpec {
                    customer_order_imbalance_z0: xp[0],
                    speculator_liquid_wealth_w: xp[1],
                    baseline_margin_requirement_m0: xp[2],
                    margin_illiquidity_sensitivity_psi: xp[3],
                    funding_shadow_cost_phi: xp[4],
                    fundamental_volatility_sigma_v: xp[5],
                },
            );
            let rm = evaluate_brunnermeier_pedersen_margin_spiral_liquidity(
                &BrunnermeierPedersenMarginSpiralLiquiditySpec {
                    customer_order_imbalance_z0: xm[0],
                    speculator_liquid_wealth_w: xm[1],
                    baseline_margin_requirement_m0: xm[2],
                    margin_illiquidity_sensitivity_psi: xm[3],
                    funding_shadow_cost_phi: xm[4],
                    fundamental_volatility_sigma_v: xm[5],
                },
            );
            let fd = (rp.equilibrium_market_illiquidity_lambda
                - rm.equilibrium_market_illiquidity_lambda)
                / (2.0 * h);
            assert!(rad.equilibrium_market_illiquidity_lambda.d[i].abs() > 1e-9);
            assert!((rad.equilibrium_market_illiquidity_lambda.d[i] - fd).abs() < 1e-6);
        }
    }
}

#[cfg(test)]
mod gabaix_granular_origins_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gabaix_granular_origins_invariants_and_ad_parity() {
        let base = GabaixGranularOriginsMacroVolatilitySpec {
            economy_firm_count_n: 1_000_000.0_f64,
            firm_idiosyncratic_volatility_sigma_f: 0.12_f64,
            pareto_size_tail_exponent_zeta: 1.08_f64,
            domar_input_output_multiplier_mu: 2.10_f64,
            realized_granular_residual_gamma: 0.0085_f64,
        };
        let r0 = evaluate_gabaix_granular_residual_macro_volatility(&base);
        // Gabaix (2011): granular GDP volatility is an order of magnitude larger than 1/sqrt(N) diversification
        assert!(
            r0.granular_aggregate_gdp_volatility > 10.0 * r0.thin_tailed_diversified_volatility
        );
        assert!(r0.granular_gdp_growth_impulse > base.realized_granular_residual_gamma);

        let x0 = [
            base.economy_firm_count_n,
            base.firm_idiosyncratic_volatility_sigma_f,
            base.pareto_size_tail_exponent_zeta,
            base.domar_input_output_multiplier_mu,
            base.realized_granular_residual_gamma,
        ];
        let mut xd = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_gabaix_granular_residual_macro_volatility(
            &GabaixGranularOriginsMacroVolatilitySpec {
                economy_firm_count_n: xd[0],
                firm_idiosyncratic_volatility_sigma_f: xd[1],
                pareto_size_tail_exponent_zeta: xd[2],
                domar_input_output_multiplier_mu: xd[3],
                realized_granular_residual_gamma: xd[4],
            },
        );
        let h = 1e-5;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_gabaix_granular_residual_macro_volatility(
                &GabaixGranularOriginsMacroVolatilitySpec {
                    economy_firm_count_n: xp[0],
                    firm_idiosyncratic_volatility_sigma_f: xp[1],
                    pareto_size_tail_exponent_zeta: xp[2],
                    domar_input_output_multiplier_mu: xp[3],
                    realized_granular_residual_gamma: xp[4],
                },
            );
            let rm = evaluate_gabaix_granular_residual_macro_volatility(
                &GabaixGranularOriginsMacroVolatilitySpec {
                    economy_firm_count_n: xm[0],
                    firm_idiosyncratic_volatility_sigma_f: xm[1],
                    pareto_size_tail_exponent_zeta: xm[2],
                    domar_input_output_multiplier_mu: xm[3],
                    realized_granular_residual_gamma: xm[4],
                },
            );
            let fd = (rp.granular_aggregate_gdp_volatility - rm.granular_aggregate_gdp_volatility)
                / (2.0 * h);
            assert!(rad.granular_aggregate_gdp_volatility.d[i].abs() > 1e-12);
            assert!((rad.granular_aggregate_gdp_volatility.d[i] - fd).abs() < 1e-6);
        }
    }
}

#[cfg(test)]
mod adrian_etula_muir_broker_dealer_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn adrian_etula_muir_broker_dealer_invariants_and_ad_parity() {
        let base = AdrianEtulaMuirBrokerDealerLeverageSpec {
            broker_dealer_leverage_ratio_l0: 22.0_f64,
            seasonally_adjusted_leverage_growth_dl: 0.045_f64,
            leverage_factor_price_of_risk_lambda_lev: 0.068_f64,
            leverage_shock_variance_sigma_l2: 0.012_f64,
            asset_leverage_beta_loading_beta_i: 1.25_f64,
            shadow_var_constraint_tightness_phi: 0.18_f64,
        };
        let r0 = evaluate_adrian_etula_muir_broker_dealer_leverage_sdf(&base);
        // Procyclical leverage expansion (dl > 0) corresponds to negative marginal-utility SDF innovation
        assert!(
            r0.effective_price_of_leverage_risk > base.leverage_factor_price_of_risk_lambda_lev
        );
        assert!(r0.intermediary_sdf_innovation < 0.0);
        assert!(r0.cross_sectional_expected_excess_return > 0.0);

        let x0 = [
            base.broker_dealer_leverage_ratio_l0,
            base.seasonally_adjusted_leverage_growth_dl,
            base.leverage_factor_price_of_risk_lambda_lev,
            base.leverage_shock_variance_sigma_l2,
            base.asset_leverage_beta_loading_beta_i,
            base.shadow_var_constraint_tightness_phi,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_adrian_etula_muir_broker_dealer_leverage_sdf(
            &AdrianEtulaMuirBrokerDealerLeverageSpec {
                broker_dealer_leverage_ratio_l0: xd[0],
                seasonally_adjusted_leverage_growth_dl: xd[1],
                leverage_factor_price_of_risk_lambda_lev: xd[2],
                leverage_shock_variance_sigma_l2: xd[3],
                asset_leverage_beta_loading_beta_i: xd[4],
                shadow_var_constraint_tightness_phi: xd[5],
            },
        );
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_adrian_etula_muir_broker_dealer_leverage_sdf(
                &AdrianEtulaMuirBrokerDealerLeverageSpec {
                    broker_dealer_leverage_ratio_l0: xp[0],
                    seasonally_adjusted_leverage_growth_dl: xp[1],
                    leverage_factor_price_of_risk_lambda_lev: xp[2],
                    leverage_shock_variance_sigma_l2: xp[3],
                    asset_leverage_beta_loading_beta_i: xp[4],
                    shadow_var_constraint_tightness_phi: xp[5],
                },
            );
            let rm = evaluate_adrian_etula_muir_broker_dealer_leverage_sdf(
                &AdrianEtulaMuirBrokerDealerLeverageSpec {
                    broker_dealer_leverage_ratio_l0: xm[0],
                    seasonally_adjusted_leverage_growth_dl: xm[1],
                    leverage_factor_price_of_risk_lambda_lev: xm[2],
                    leverage_shock_variance_sigma_l2: xm[3],
                    asset_leverage_beta_loading_beta_i: xm[4],
                    shadow_var_constraint_tightness_phi: xm[5],
                },
            );
            let fd = (rp.cross_sectional_expected_excess_return
                - rm.cross_sectional_expected_excess_return)
                / (2.0 * h);
            assert!(rad.cross_sectional_expected_excess_return.d[i].abs() > 1e-9);
            assert!((rad.cross_sectional_expected_excess_return.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod bansal_kiku_shaliastovich_yaron_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bansal_kiku_shaliastovich_yaron_invariants_and_ad_parity() {
        let base = BansalKikuShaliastovichYaronVolatilityLrrSpec {
            relative_risk_aversion_gamma: 7.5_f64,
            intertemporal_elasticity_psi: 1.5_f64,
            growth_news_persistence_rho_x: 0.975_f64,
            volatility_persistence_nu_sigma: 0.985_f64,
            spot_macro_variance_sigma2: 0.000064_f64,
            volatility_of_variance_sigma_w: 0.00025_f64,
            dividend_leverage_phi_d: 3.2_f64,
        };
        let r0 = evaluate_bansal_kiku_shaliastovich_yaron_macro_volatility_lrr(&base);
        assert!(r0.market_price_of_growth_news_lambda_x > 0.0);
        assert!(r0.market_price_of_volatility_news_lambda_sigma < 0.0);
        assert!(r0.volatility_channel_equity_risk_premium > 0.0);
        assert!(r0.total_bksy_equity_risk_premium > r0.volatility_channel_equity_risk_premium);

        let x0 = [
            base.relative_risk_aversion_gamma,
            base.intertemporal_elasticity_psi,
            base.growth_news_persistence_rho_x,
            base.volatility_persistence_nu_sigma,
            base.spot_macro_variance_sigma2,
            base.volatility_of_variance_sigma_w,
            base.dividend_leverage_phi_d,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_bansal_kiku_shaliastovich_yaron_macro_volatility_lrr(
            &BansalKikuShaliastovichYaronVolatilityLrrSpec {
                relative_risk_aversion_gamma: xd[0],
                intertemporal_elasticity_psi: xd[1],
                growth_news_persistence_rho_x: xd[2],
                volatility_persistence_nu_sigma: xd[3],
                spot_macro_variance_sigma2: xd[4],
                volatility_of_variance_sigma_w: xd[5],
                dividend_leverage_phi_d: xd[6],
            },
        );
        let h = 1e-7;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_bansal_kiku_shaliastovich_yaron_macro_volatility_lrr(
                &BansalKikuShaliastovichYaronVolatilityLrrSpec {
                    relative_risk_aversion_gamma: xp[0],
                    intertemporal_elasticity_psi: xp[1],
                    growth_news_persistence_rho_x: xp[2],
                    volatility_persistence_nu_sigma: xp[3],
                    spot_macro_variance_sigma2: xp[4],
                    volatility_of_variance_sigma_w: xp[5],
                    dividend_leverage_phi_d: xp[6],
                },
            );
            let rm = evaluate_bansal_kiku_shaliastovich_yaron_macro_volatility_lrr(
                &BansalKikuShaliastovichYaronVolatilityLrrSpec {
                    relative_risk_aversion_gamma: xm[0],
                    intertemporal_elasticity_psi: xm[1],
                    growth_news_persistence_rho_x: xm[2],
                    volatility_persistence_nu_sigma: xm[3],
                    spot_macro_variance_sigma2: xm[4],
                    volatility_of_variance_sigma_w: xm[5],
                    dividend_leverage_phi_d: xm[6],
                },
            );
            let fd =
                (rp.total_bksy_equity_risk_premium - rm.total_bksy_equity_risk_premium) / (2.0 * h);
            assert!(rad.total_bksy_equity_risk_premium.d[i].abs() > 1e-9);
            assert!((rad.total_bksy_equity_risk_premium.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod constantinides_duffie_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn constantinides_duffie_sdf_invariants_and_ad_parity() {
        let base = ConstantinidesDuffieHeterogeneousSdfSpec {
            subjective_discount_factor_beta: 0.985_f64,
            relative_risk_aversion_gamma: 4.5_f64,
            aggregate_consumption_growth_dc: -0.012_f64,
            baseline_idiosyncratic_variance_y02: 0.0085_f64,
            countercyclical_variance_slope_b: 0.65_f64,
            aggregate_consumption_volatility_sigma_c: 0.022_f64,
        };
        let r0 = evaluate_constantinides_duffie_heterogeneous_idiosyncratic_sdf(&base);
        assert!(r0.realized_idiosyncratic_variance_y2 > base.baseline_idiosyncratic_variance_y02);
        assert!(r0.constantinides_duffie_sdf > 1.0);
        assert!(r0.implied_heterogeneous_equity_premium > 0.0);

        let x0 = [
            base.subjective_discount_factor_beta,
            base.relative_risk_aversion_gamma,
            base.aggregate_consumption_growth_dc,
            base.baseline_idiosyncratic_variance_y02,
            base.countercyclical_variance_slope_b,
            base.aggregate_consumption_volatility_sigma_c,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_constantinides_duffie_heterogeneous_idiosyncratic_sdf(
            &ConstantinidesDuffieHeterogeneousSdfSpec {
                subjective_discount_factor_beta: xd[0],
                relative_risk_aversion_gamma: xd[1],
                aggregate_consumption_growth_dc: xd[2],
                baseline_idiosyncratic_variance_y02: xd[3],
                countercyclical_variance_slope_b: xd[4],
                aggregate_consumption_volatility_sigma_c: xd[5],
            },
        );
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_constantinides_duffie_heterogeneous_idiosyncratic_sdf(
                &ConstantinidesDuffieHeterogeneousSdfSpec {
                    subjective_discount_factor_beta: xp[0],
                    relative_risk_aversion_gamma: xp[1],
                    aggregate_consumption_growth_dc: xp[2],
                    baseline_idiosyncratic_variance_y02: xp[3],
                    countercyclical_variance_slope_b: xp[4],
                    aggregate_consumption_volatility_sigma_c: xp[5],
                },
            );
            let rm = evaluate_constantinides_duffie_heterogeneous_idiosyncratic_sdf(
                &ConstantinidesDuffieHeterogeneousSdfSpec {
                    subjective_discount_factor_beta: xm[0],
                    relative_risk_aversion_gamma: xm[1],
                    aggregate_consumption_growth_dc: xm[2],
                    baseline_idiosyncratic_variance_y02: xm[3],
                    countercyclical_variance_slope_b: xm[4],
                    aggregate_consumption_volatility_sigma_c: xm[5],
                },
            );
            let fd = (rp.constantinides_duffie_sdf - rm.constantinides_duffie_sdf) / (2.0 * h);
            assert!(rad.constantinides_duffie_sdf.d[i].abs() > 1e-9);
            assert!((rad.constantinides_duffie_sdf.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod kogan_papanikolaou_ist_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kogan_papanikolaou_ist_sdf_invariants_and_ad_parity() {
        let base = KoganPapanikolaouIstShockSdfSpec {
            disembodied_tfp_price_of_risk_gamma_z: 3.20_f64,
            ist_negative_price_of_risk_gamma_x: 2.60_f64,
            tfp_shock_volatility_sigma_z: 0.14_f64,
            ist_shock_volatility_sigma_x: 0.16_f64,
            growth_firm_pvgo_share_fg: 0.68_f64,
            value_firm_pvgo_share_fv: 0.18_f64,
        };
        let r0 = evaluate_kogan_papanikolaou_investment_specific_technology_sdf(&base);
        assert!(r0.value_firm_expected_excess_return > r0.growth_firm_expected_excess_return);
        assert!(r0.value_minus_growth_ist_premium > 0.02);
        assert!(r0.unconditional_capm_value_alpha > r0.value_minus_growth_ist_premium);

        let x0 = [
            base.disembodied_tfp_price_of_risk_gamma_z,
            base.ist_negative_price_of_risk_gamma_x,
            base.tfp_shock_volatility_sigma_z,
            base.ist_shock_volatility_sigma_x,
            base.growth_firm_pvgo_share_fg,
            base.value_firm_pvgo_share_fv,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_kogan_papanikolaou_investment_specific_technology_sdf(
            &KoganPapanikolaouIstShockSdfSpec {
                disembodied_tfp_price_of_risk_gamma_z: xd[0],
                ist_negative_price_of_risk_gamma_x: xd[1],
                tfp_shock_volatility_sigma_z: xd[2],
                ist_shock_volatility_sigma_x: xd[3],
                growth_firm_pvgo_share_fg: xd[4],
                value_firm_pvgo_share_fv: xd[5],
            },
        );
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_kogan_papanikolaou_investment_specific_technology_sdf(
                &KoganPapanikolaouIstShockSdfSpec {
                    disembodied_tfp_price_of_risk_gamma_z: xp[0],
                    ist_negative_price_of_risk_gamma_x: xp[1],
                    tfp_shock_volatility_sigma_z: xp[2],
                    ist_shock_volatility_sigma_x: xp[3],
                    growth_firm_pvgo_share_fg: xp[4],
                    value_firm_pvgo_share_fv: xp[5],
                },
            );
            let rm = evaluate_kogan_papanikolaou_investment_specific_technology_sdf(
                &KoganPapanikolaouIstShockSdfSpec {
                    disembodied_tfp_price_of_risk_gamma_z: xm[0],
                    ist_negative_price_of_risk_gamma_x: xm[1],
                    tfp_shock_volatility_sigma_z: xm[2],
                    ist_shock_volatility_sigma_x: xm[3],
                    growth_firm_pvgo_share_fg: xm[4],
                    value_firm_pvgo_share_fv: xm[5],
                },
            );
            let fd =
                (rp.unconditional_capm_value_alpha - rm.unconditional_capm_value_alpha) / (2.0 * h);
            assert!(rad.unconditional_capm_value_alpha.d[i].abs() > 1e-9);
            assert!((rad.unconditional_capm_value_alpha.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod barro_rietz_rare_disaster_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn barro_rietz_rare_disaster_invariants_and_ad_parity() {
        let base = BarroRietzRareDisasterSdfSpec {
            disaster_probability_p: 0.017_f64,
            disaster_contraction_fraction_b: 0.29_f64,
            sovereign_partial_default_loss_qd: 0.06_f64,
            relative_risk_aversion_gamma: 4.0_f64,
            normal_consumption_volatility_sigma_c: 0.02_f64,
            corporate_leverage_ratio_l: 0.50_f64,
        };
        let r0 = evaluate_barro_rietz_rare_macro_disaster_partial_default_sdf(&base);
        assert!(r0.disaster_marginal_utility_multiplier > 3.5);
        assert!(r0.unlevered_barro_equity_risk_premium > 0.01);
        assert!(r0.levered_barro_equity_risk_premium > r0.unlevered_barro_equity_risk_premium);
        assert!(r0.disaster_safe_rate_precautionary_depression_bps > 200.0);

        let x0 = [
            base.disaster_probability_p,
            base.disaster_contraction_fraction_b,
            base.sovereign_partial_default_loss_qd,
            base.relative_risk_aversion_gamma,
            base.normal_consumption_volatility_sigma_c,
            base.corporate_leverage_ratio_l,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_barro_rietz_rare_macro_disaster_partial_default_sdf(
            &BarroRietzRareDisasterSdfSpec {
                disaster_probability_p: xd[0],
                disaster_contraction_fraction_b: xd[1],
                sovereign_partial_default_loss_qd: xd[2],
                relative_risk_aversion_gamma: xd[3],
                normal_consumption_volatility_sigma_c: xd[4],
                corporate_leverage_ratio_l: xd[5],
            },
        );
        let h = 1e-7;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_barro_rietz_rare_macro_disaster_partial_default_sdf(
                &BarroRietzRareDisasterSdfSpec {
                    disaster_probability_p: xp[0],
                    disaster_contraction_fraction_b: xp[1],
                    sovereign_partial_default_loss_qd: xp[2],
                    relative_risk_aversion_gamma: xp[3],
                    normal_consumption_volatility_sigma_c: xp[4],
                    corporate_leverage_ratio_l: xp[5],
                },
            );
            let rm = evaluate_barro_rietz_rare_macro_disaster_partial_default_sdf(
                &BarroRietzRareDisasterSdfSpec {
                    disaster_probability_p: xm[0],
                    disaster_contraction_fraction_b: xm[1],
                    sovereign_partial_default_loss_qd: xm[2],
                    relative_risk_aversion_gamma: xm[3],
                    normal_consumption_volatility_sigma_c: xm[4],
                    corporate_leverage_ratio_l: xm[5],
                },
            );
            let fd = (rp.levered_barro_equity_risk_premium - rm.levered_barro_equity_risk_premium)
                / (2.0 * h);
            assert!(rad.levered_barro_equity_risk_premium.d[i].abs() > 1e-9);
            assert!((rad.levered_barro_equity_risk_premium.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod gomes_kogan_zhang_production_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gkz_production_sdf_invariants_and_ad_parity() {
        let base = GomesKoganZhangProductionCrossSectionSpec {
            book_to_market_ratio_bm: 1.38_f64,
            log_market_equity_size: 5.40_f64,
            assets_in_place_beta_slope_psi_bm: 0.34_f64,
            growth_option_size_slope_psi_size: 0.12_f64,
            aggregate_productivity_risk_price_lambda_m: 0.064_f64,
            cyclical_beta_premium_covariance_cov: 0.0085_f64,
        };
        let r0 = evaluate_gomes_kogan_zhang_production_equilibrium_size_bm_sdf(&base);
        // Small value firm (BM > 1, log size < 6.5) has conditional beta > 1
        assert!(r0.endogenous_conditional_market_beta > 1.15);
        assert!(r0.conditional_capm_expected_return_bps > 700.0);
        assert!(r0.unconditional_expected_stock_excess_return_bps > 800.0);

        let x0 = [
            base.book_to_market_ratio_bm,
            base.log_market_equity_size,
            base.assets_in_place_beta_slope_psi_bm,
            base.growth_option_size_slope_psi_size,
            base.aggregate_productivity_risk_price_lambda_m,
            base.cyclical_beta_premium_covariance_cov,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_gomes_kogan_zhang_production_equilibrium_size_bm_sdf(
            &GomesKoganZhangProductionCrossSectionSpec {
                book_to_market_ratio_bm: xd[0],
                log_market_equity_size: xd[1],
                assets_in_place_beta_slope_psi_bm: xd[2],
                growth_option_size_slope_psi_size: xd[3],
                aggregate_productivity_risk_price_lambda_m: xd[4],
                cyclical_beta_premium_covariance_cov: xd[5],
            },
        );
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_gomes_kogan_zhang_production_equilibrium_size_bm_sdf(
                &GomesKoganZhangProductionCrossSectionSpec {
                    book_to_market_ratio_bm: xp[0],
                    log_market_equity_size: xp[1],
                    assets_in_place_beta_slope_psi_bm: xp[2],
                    growth_option_size_slope_psi_size: xp[3],
                    aggregate_productivity_risk_price_lambda_m: xp[4],
                    cyclical_beta_premium_covariance_cov: xp[5],
                },
            );
            let rm = evaluate_gomes_kogan_zhang_production_equilibrium_size_bm_sdf(
                &GomesKoganZhangProductionCrossSectionSpec {
                    book_to_market_ratio_bm: xm[0],
                    log_market_equity_size: xm[1],
                    assets_in_place_beta_slope_psi_bm: xm[2],
                    growth_option_size_slope_psi_size: xm[3],
                    aggregate_productivity_risk_price_lambda_m: xm[4],
                    cyclical_beta_premium_covariance_cov: xm[5],
                },
            );
            let fd = (rp.unconditional_expected_stock_excess_return_bps
                - rm.unconditional_expected_stock_excess_return_bps)
                / (2.0 * h);
            assert!(rad.unconditional_expected_stock_excess_return_bps.d[i].abs() > 1e-9);
            assert!((rad.unconditional_expected_stock_excess_return_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod garleanu_kogan_panageas_displacement_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn garleanu_kogan_panageas_displacement_invariants_and_ad_parity() {
        let base = GarleanuKoganPanageasDisplacementRiskSdfConfig {
            relative_risk_aversion: 4.5,
            cohort_arrival_rate_nu: 0.045,
            embodied_innovation_volatility: 0.16,
            neutral_productivity_volatility: 0.035,
            growth_option_share: 0.55,
        };
        let r0 = evaluate_garleanu_kogan_panageas_displacement_risk_sdf(&base);
        assert!(r0.neutral_productivity_market_price > 0.0);
        assert!(r0.displacement_risk_negative_market_price < 0.0);
        assert!(r0.displacement_value_minus_growth_spread > 0.0);
        // Mature vintage cohort (age 20) earns higher expected return than young frontier cohort (age 1)
        assert!(
            r0.cohort_profile[3].cohort_expected_excess_return
                > r0.cohort_profile[0].cohort_expected_excess_return
        );

        let inputs = [
            base.relative_risk_aversion,
            base.cohort_arrival_rate_nu,
            base.embodied_innovation_volatility,
            base.neutral_productivity_volatility,
            base.growth_option_share,
        ];
        let rad = evaluate_garleanu_kogan_panageas_displacement_risk_sdf(
            &GarleanuKoganPanageasDisplacementRiskSdfConfig {
                relative_risk_aversion: Dual::<5>::variable(inputs[0], 0),
                cohort_arrival_rate_nu: Dual::<5>::variable(inputs[1], 1),
                embodied_innovation_volatility: Dual::<5>::variable(inputs[2], 2),
                neutral_productivity_volatility: Dual::<5>::variable(inputs[3], 3),
                growth_option_share: Dual::<5>::variable(inputs[4], 4),
            },
        );
        let eps = 1e-6;
        for j in 0..5 {
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_garleanu_kogan_panageas_displacement_risk_sdf(
                &GarleanuKoganPanageasDisplacementRiskSdfConfig {
                    relative_risk_aversion: p[0],
                    cohort_arrival_rate_nu: p[1],
                    embodied_innovation_volatility: p[2],
                    neutral_productivity_volatility: p[3],
                    growth_option_share: p[4],
                },
            );
            let rm = evaluate_garleanu_kogan_panageas_displacement_risk_sdf(
                &GarleanuKoganPanageasDisplacementRiskSdfConfig {
                    relative_risk_aversion: m[0],
                    cohort_arrival_rate_nu: m[1],
                    embodied_innovation_volatility: m[2],
                    neutral_productivity_volatility: m[3],
                    growth_option_share: m[4],
                },
            );
            let obj_p = rp.displacement_value_minus_growth_spread
                + rp.cohort_profile[3].cohort_expected_excess_return;
            let obj_m = rm.displacement_value_minus_growth_spread
                + rm.cohort_profile[3].cohort_expected_excess_return;
            let ad_obj = rad.displacement_value_minus_growth_spread
                + rad.cohort_profile[3].cohort_expected_excess_return;
            let fd = (obj_p - obj_m) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod belo_lin_bazdresch_hiring_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn belo_lin_bazdresch_invariants_and_ad_parity() {
        let base = BeloLinBazdreschLaborHiringInvestmentSdfConfig {
            net_labor_hiring_rate: 0.08,
            capital_investment_rate: 0.12,
            labor_adjustment_convexity: 2.8,
            capital_adjustment_convexity: 3.4,
            labor_operating_leverage: 0.45,
            productivity_risk_price: 0.095,
        };
        let r0 = evaluate_belo_lin_bazdresch_labor_hiring_investment_sdf(&base);
        assert!(r0.marginal_labor_tobin_q > 1.0);
        assert!(r0.marginal_capital_tobin_q > 1.0);
        // Low-hiring firms earn strictly higher expected returns than high-hiring firms
        assert!(r0.low_minus_high_hiring_return_spread > 0.0);

        let inputs = [
            base.net_labor_hiring_rate,
            base.capital_investment_rate,
            base.labor_adjustment_convexity,
            base.capital_adjustment_convexity,
            base.labor_operating_leverage,
            base.productivity_risk_price,
        ];
        let rad = evaluate_belo_lin_bazdresch_labor_hiring_investment_sdf(
            &BeloLinBazdreschLaborHiringInvestmentSdfConfig {
                net_labor_hiring_rate: Dual::<6>::variable(inputs[0], 0),
                capital_investment_rate: Dual::<6>::variable(inputs[1], 1),
                labor_adjustment_convexity: Dual::<6>::variable(inputs[2], 2),
                capital_adjustment_convexity: Dual::<6>::variable(inputs[3], 3),
                labor_operating_leverage: Dual::<6>::variable(inputs[4], 4),
                productivity_risk_price: Dual::<6>::variable(inputs[5], 5),
            },
        );
        let ad_obj = rad.expected_equity_return + rad.low_minus_high_hiring_return_spread;
        let eps = 1e-6;
        for j in 0..6 {
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_belo_lin_bazdresch_labor_hiring_investment_sdf(
                &BeloLinBazdreschLaborHiringInvestmentSdfConfig {
                    net_labor_hiring_rate: p[0],
                    capital_investment_rate: p[1],
                    labor_adjustment_convexity: p[2],
                    capital_adjustment_convexity: p[3],
                    labor_operating_leverage: p[4],
                    productivity_risk_price: p[5],
                },
            );
            let rm = evaluate_belo_lin_bazdresch_labor_hiring_investment_sdf(
                &BeloLinBazdreschLaborHiringInvestmentSdfConfig {
                    net_labor_hiring_rate: m[0],
                    capital_investment_rate: m[1],
                    labor_adjustment_convexity: m[2],
                    capital_adjustment_convexity: m[3],
                    labor_operating_leverage: m[4],
                    productivity_risk_price: m[5],
                },
            );
            let obj_p = rp.expected_equity_return + rp.low_minus_high_hiring_return_spread;
            let obj_m = rm.expected_equity_return + rm.low_minus_high_hiring_return_spread;
            let fd = (obj_p - obj_m) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod ai_croce_li_intangible_capital_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ai_croce_li_invariants_and_ad_parity() {
        let cfg = AiCroceLiIntangibleCapitalSdfConfig::default();
        let rep = evaluate_ai_croce_li_intangible_capital_growth_option_sdf(&cfg);
        assert!(rep.tangible_assets_in_place_beta > rep.intangible_growth_option_beta);
        assert!(rep.value_firm_expected_excess_return > rep.growth_firm_expected_excess_return);
        assert!(rep.value_minus_growth_risk_premium > 0.0);
        assert!(
            rep.intangible_quartile_expected_returns[0]
                > rep.intangible_quartile_expected_returns[3]
        );

        let inputs = [
            cfg.tangible_assets_in_place_share,
            cfg.long_run_productivity_volatility,
            cfg.long_run_risk_market_price,
            cfg.tangible_adjustment_convexity,
            cfg.intangible_growth_option_hedge_elasticity,
            cfg.short_run_productivity_risk_price,
        ];
        let dual_cfg = AiCroceLiIntangibleCapitalSdfConfig {
            tangible_assets_in_place_share: Dual::<6>::variable(inputs[0], 0),
            long_run_productivity_volatility: Dual::<6>::variable(inputs[1], 1),
            long_run_risk_market_price: Dual::<6>::variable(inputs[2], 2),
            tangible_adjustment_convexity: Dual::<6>::variable(inputs[3], 3),
            intangible_growth_option_hedge_elasticity: Dual::<6>::variable(inputs[4], 4),
            short_run_productivity_risk_price: Dual::<6>::variable(inputs[5], 5),
        };
        let ad_rep = evaluate_ai_croce_li_intangible_capital_growth_option_sdf(&dual_cfg);
        let ad_obj = ad_rep.value_firm_expected_excess_return
            + ad_rep.growth_firm_expected_excess_return
            + ad_rep.value_minus_growth_risk_premium;

        for j in 0..6 {
            let eps = (inputs[j].abs() * 1e-6).max(1e-12);
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_ai_croce_li_intangible_capital_growth_option_sdf(
                &AiCroceLiIntangibleCapitalSdfConfig {
                    tangible_assets_in_place_share: p[0],
                    long_run_productivity_volatility: p[1],
                    long_run_risk_market_price: p[2],
                    tangible_adjustment_convexity: p[3],
                    intangible_growth_option_hedge_elasticity: p[4],
                    short_run_productivity_risk_price: p[5],
                },
            );
            let rm = evaluate_ai_croce_li_intangible_capital_growth_option_sdf(
                &AiCroceLiIntangibleCapitalSdfConfig {
                    tangible_assets_in_place_share: m[0],
                    long_run_productivity_volatility: m[1],
                    long_run_risk_market_price: m[2],
                    tangible_adjustment_convexity: m[3],
                    intangible_growth_option_hedge_elasticity: m[4],
                    short_run_productivity_risk_price: m[5],
                },
            );
            let fp = rp.value_firm_expected_excess_return
                + rp.growth_firm_expected_excess_return
                + rp.value_minus_growth_risk_premium;
            let fm = rm.value_firm_expected_excess_return
                + rm.growth_firm_expected_excess_return
                + rm.value_minus_growth_risk_premium;
            let fd = (fp - fm) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}

#[cfg(test)]
mod eisfeldt_papanikolaou_org_capital_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn eisfeldt_papanikolaou_invariants_and_ad_parity() {
        let cfg = EisfeldtPapanikolaouOrgCapitalSdfConfig::default();
        let rep = evaluate_eisfeldt_papanikolaou_organization_capital_sdf(&cfg);
        assert!(rep.frontier_shock_exposure_beta > 0.0);
        assert!(rep.high_org_capital_expected_return > rep.low_org_capital_expected_return);
        assert!(rep.omk_organization_capital_spread > 0.01);
        assert!(rep.org_capital_quartile_returns[3] > rep.org_capital_quartile_returns[0]);

        let inputs = [
            cfg.organization_to_physical_capital_ratio,
            cfg.key_talent_outside_option_sensitivity,
            cfg.frontier_technology_shock_volatility,
            cfg.frontier_shock_risk_price,
            cfg.aggregate_productivity_risk_price,
        ];
        let dual_cfg = EisfeldtPapanikolaouOrgCapitalSdfConfig {
            organization_to_physical_capital_ratio: Dual::<5>::variable(inputs[0], 0),
            key_talent_outside_option_sensitivity: Dual::<5>::variable(inputs[1], 1),
            frontier_technology_shock_volatility: Dual::<5>::variable(inputs[2], 2),
            frontier_shock_risk_price: Dual::<5>::variable(inputs[3], 3),
            aggregate_productivity_risk_price: Dual::<5>::variable(inputs[4], 4),
        };
        let ad_rep = evaluate_eisfeldt_papanikolaou_organization_capital_sdf(&dual_cfg);
        let ad_obj = ad_rep.high_org_capital_expected_return
            + ad_rep.omk_organization_capital_spread
            + ad_rep.frontier_shock_exposure_beta;

        for j in 0..5 {
            let eps = (inputs[j].abs() * 1e-6).max(1e-12);
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_eisfeldt_papanikolaou_organization_capital_sdf(
                &EisfeldtPapanikolaouOrgCapitalSdfConfig {
                    organization_to_physical_capital_ratio: p[0],
                    key_talent_outside_option_sensitivity: p[1],
                    frontier_technology_shock_volatility: p[2],
                    frontier_shock_risk_price: p[3],
                    aggregate_productivity_risk_price: p[4],
                },
            );
            let rm = evaluate_eisfeldt_papanikolaou_organization_capital_sdf(
                &EisfeldtPapanikolaouOrgCapitalSdfConfig {
                    organization_to_physical_capital_ratio: m[0],
                    key_talent_outside_option_sensitivity: m[1],
                    frontier_technology_shock_volatility: m[2],
                    frontier_shock_risk_price: m[3],
                    aggregate_productivity_risk_price: m[4],
                },
            );
            let fp = rp.high_org_capital_expected_return
                + rp.omk_organization_capital_spread
                + rp.frontier_shock_exposure_beta;
            let fm = rm.high_org_capital_expected_return
                + rm.omk_organization_capital_spread
                + rm.frontier_shock_exposure_beta;
            let fd = (fp - fm) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}

#[cfg(test)]
mod lin_palazzo_yang_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn lin_palazzo_yang_invariants_and_ad_parity() {
        let cfg = LinPalazzoYangOldCapitalAgeSdfConfig {
            firm_capital_age_years: 11.5,
            frontier_tech_volatility: 0.16,
            adoption_fixed_cost: 0.28,
            old_capital_operating_cost: 0.18,
            embodied_tech_risk_price: 0.42,
        };
        let rep = evaluate_lin_palazzo_yang_old_capital_mortality_sdf(&cfg);
        assert!(rep.technology_adoption_hazard > 0.15 && rep.technology_adoption_hazard < 0.90);
        assert!(rep.frontier_obsolescence_beta > 1.2);
        assert!(rep.firm_expected_excess_return > 0.10);
        assert!(rep.old_minus_young_capital_spread_bps > 400.0);
        assert!(rep.capital_age_quartile_returns[3] > rep.capital_age_quartile_returns[2]);
        assert!(rep.capital_age_quartile_returns[2] > rep.capital_age_quartile_returns[1]);
        assert!(rep.capital_age_quartile_returns[1] > rep.capital_age_quartile_returns[0]);

        let base = [
            cfg.firm_capital_age_years,
            cfg.frontier_tech_volatility,
            cfg.adoption_fixed_cost,
            cfg.old_capital_operating_cost,
            cfg.embodied_tech_risk_price,
        ];
        let mut dual_in = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            let mut d = [0.0; 5];
            d[i] = 1.0;
            dual_in[i] = Dual { val: base[i], d };
        }
        let d_rep = evaluate_lin_palazzo_yang_old_capital_mortality_sdf(
            &LinPalazzoYangOldCapitalAgeSdfConfig {
                firm_capital_age_years: dual_in[0],
                frontier_tech_volatility: dual_in[1],
                adoption_fixed_cost: dual_in[2],
                old_capital_operating_cost: dual_in[3],
                embodied_tech_risk_price: dual_in[4],
            },
        );
        let ad_obj = d_rep.technology_adoption_hazard * Dual::from_f64(2.0)
            + d_rep.frontier_obsolescence_beta * Dual::from_f64(1.5)
            + d_rep.firm_expected_excess_return * Dual::from_f64(5.0)
            + d_rep.old_minus_young_capital_spread_bps * Dual::from_f64(0.01);

        let h = 1e-6;
        for j in 0..5 {
            let mut p = base;
            let mut m = base;
            p[j] += h;
            m[j] -= h;
            let rp = evaluate_lin_palazzo_yang_old_capital_mortality_sdf(
                &LinPalazzoYangOldCapitalAgeSdfConfig {
                    firm_capital_age_years: p[0],
                    frontier_tech_volatility: p[1],
                    adoption_fixed_cost: p[2],
                    old_capital_operating_cost: p[3],
                    embodied_tech_risk_price: p[4],
                },
            );
            let rm = evaluate_lin_palazzo_yang_old_capital_mortality_sdf(
                &LinPalazzoYangOldCapitalAgeSdfConfig {
                    firm_capital_age_years: m[0],
                    frontier_tech_volatility: m[1],
                    adoption_fixed_cost: m[2],
                    old_capital_operating_cost: m[3],
                    embodied_tech_risk_price: m[4],
                },
            );
            let fp = rp.technology_adoption_hazard * 2.0
                + rp.frontier_obsolescence_beta * 1.5
                + rp.firm_expected_excess_return * 5.0
                + rp.old_minus_young_capital_spread_bps * 0.01;
            let fm = rm.technology_adoption_hazard * 2.0
                + rm.frontier_obsolescence_beta * 1.5
                + rm.firm_expected_excess_return * 5.0
                + rm.old_minus_young_capital_spread_bps * 0.01;
            let fd = (fp - fm) / (2.0 * h);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            assert!(ad_obj.d[j].abs() > 1e-9);
        }
    }
}

#[cfg(test)]
mod croce_kung_nguyen_schmid_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn croce_kung_nguyen_schmid_invariants_and_ad_parity() {
        let cfg = CroceKungNguyenSchmidFiscalSdfConfig {
            public_debt_to_gdp: 0.88,
            distortionary_tax_rate: 0.32,
            fiscal_smoothing_persistence: 0.84,
            fiscal_policy_shock_volatility: 0.024,
            early_resolution_preference_wedge: 8.5,
        };
        let rep = evaluate_croce_kung_nguyen_schmid_fiscal_uncertainty_sdf(&cfg);
        assert!(rep.long_run_fiscal_risk_amplification > 1.25);
        assert!(rep.tax_adjusted_tobins_q > 1.0 && rep.tax_adjusted_tobins_q < 1.38);
        assert!(rep.fiscal_augmented_equity_premium_bps > 500.0);
        assert!(rep.fiscal_precautionary_rate_wedge_bps < -2.0);
        assert!(rep.tax_smoothing_horizon_erp_bps[3] > rep.tax_smoothing_horizon_erp_bps[2]);
        assert!(rep.tax_smoothing_horizon_erp_bps[2] > rep.tax_smoothing_horizon_erp_bps[1]);
        assert!(rep.tax_smoothing_horizon_erp_bps[1] > rep.tax_smoothing_horizon_erp_bps[0]);

        let base = [
            cfg.public_debt_to_gdp,
            cfg.distortionary_tax_rate,
            cfg.fiscal_smoothing_persistence,
            cfg.fiscal_policy_shock_volatility,
            cfg.early_resolution_preference_wedge,
        ];
        let mut dual_in = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            let mut d = [0.0; 5];
            d[i] = 1.0;
            dual_in[i] = Dual { val: base[i], d };
        }
        let d_rep = evaluate_croce_kung_nguyen_schmid_fiscal_uncertainty_sdf(
            &CroceKungNguyenSchmidFiscalSdfConfig {
                public_debt_to_gdp: dual_in[0],
                distortionary_tax_rate: dual_in[1],
                fiscal_smoothing_persistence: dual_in[2],
                fiscal_policy_shock_volatility: dual_in[3],
                early_resolution_preference_wedge: dual_in[4],
            },
        );
        let ad_obj = d_rep.long_run_fiscal_risk_amplification * Dual::from_f64(2.0)
            + d_rep.tax_adjusted_tobins_q * Dual::from_f64(3.0)
            + d_rep.fiscal_augmented_equity_premium_bps * Dual::from_f64(0.01)
            - d_rep.fiscal_precautionary_rate_wedge_bps * Dual::from_f64(0.05);

        let h = 1e-6;
        for j in 0..5 {
            let mut p = base;
            let mut m = base;
            p[j] += h;
            m[j] -= h;
            let rp = evaluate_croce_kung_nguyen_schmid_fiscal_uncertainty_sdf(
                &CroceKungNguyenSchmidFiscalSdfConfig {
                    public_debt_to_gdp: p[0],
                    distortionary_tax_rate: p[1],
                    fiscal_smoothing_persistence: p[2],
                    fiscal_policy_shock_volatility: p[3],
                    early_resolution_preference_wedge: p[4],
                },
            );
            let rm = evaluate_croce_kung_nguyen_schmid_fiscal_uncertainty_sdf(
                &CroceKungNguyenSchmidFiscalSdfConfig {
                    public_debt_to_gdp: m[0],
                    distortionary_tax_rate: m[1],
                    fiscal_smoothing_persistence: m[2],
                    fiscal_policy_shock_volatility: m[3],
                    early_resolution_preference_wedge: m[4],
                },
            );
            let fp = rp.long_run_fiscal_risk_amplification * 2.0
                + rp.tax_adjusted_tobins_q * 3.0
                + rp.fiscal_augmented_equity_premium_bps * 0.01
                - rp.fiscal_precautionary_rate_wedge_bps * 0.05;
            let fm = rm.long_run_fiscal_risk_amplification * 2.0
                + rm.tax_adjusted_tobins_q * 3.0
                + rm.fiscal_augmented_equity_premium_bps * 0.01
                - rm.fiscal_precautionary_rate_wedge_bps * 0.05;
            let fd = (fp - fm) / (2.0 * h);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            assert!(ad_obj.d[j].abs() > 1e-9);
        }
    }
}

#[cfg(test)]
mod kuehn_simutin_wang_labor_capm_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kuehn_simutin_wang_labor_capm_invariants_and_ad() {
        let base = [0.78_f64, 0.035, 0.62, 1.05, 0.18];
        let cfg = KuehnSimutinWangLaborSearchCapmConfig {
            vacancy_to_unemployment_tightness: base[0],
            matching_efficiency_shock: base[1],
            firm_hiring_replacement_intensity: base[2],
            market_factor_beta: base[3],
            vacancy_posting_cost_ratio: base[4],
        };
        let r0 = evaluate_kuehn_simutin_wang_labor_search_tightness_sdf(&cfg);
        assert!(r0.job_finding_rate > 0.0);
        assert!(r0.labor_tightness_beta < 0.0);
        assert!(r0.expected_equity_excess_return_bps > 500.0);

        let tighter_labor = evaluate_kuehn_simutin_wang_labor_search_tightness_sdf(
            &KuehnSimutinWangLaborSearchCapmConfig {
                vacancy_to_unemployment_tightness: 1.25,
                ..cfg
            },
        );
        assert!(tighter_labor.labor_tightness_beta < r0.labor_tightness_beta);
        assert!(
            tighter_labor.expected_equity_excess_return_bps > r0.expected_equity_excess_return_bps
        );

        let dual_cfg = KuehnSimutinWangLaborSearchCapmConfig {
            vacancy_to_unemployment_tightness: Dual::<5>::variable(base[0], 0),
            matching_efficiency_shock: Dual::<5>::variable(base[1], 1),
            firm_hiring_replacement_intensity: Dual::<5>::variable(base[2], 2),
            market_factor_beta: Dual::<5>::variable(base[3], 3),
            vacancy_posting_cost_ratio: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_kuehn_simutin_wang_labor_search_tightness_sdf(&dual_cfg);
        let y = rd.job_finding_rate
            + rd.labor_tightness_beta
            + rd.matching_efficiency_risk_premium_bps * Dual::from_f64(0.01)
            + rd.expected_equity_excess_return_bps * Dual::from_f64(0.01);
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_kuehn_simutin_wang_labor_search_tightness_sdf(
                &KuehnSimutinWangLaborSearchCapmConfig {
                    vacancy_to_unemployment_tightness: bp[0],
                    matching_efficiency_shock: bp[1],
                    firm_hiring_replacement_intensity: bp[2],
                    market_factor_beta: bp[3],
                    vacancy_posting_cost_ratio: bp[4],
                },
            );
            let rm = evaluate_kuehn_simutin_wang_labor_search_tightness_sdf(
                &KuehnSimutinWangLaborSearchCapmConfig {
                    vacancy_to_unemployment_tightness: bm[0],
                    matching_efficiency_shock: bm[1],
                    firm_hiring_replacement_intensity: bm[2],
                    market_factor_beta: bm[3],
                    vacancy_posting_cost_ratio: bm[4],
                },
            );
            let fp = rp.job_finding_rate
                + rp.labor_tightness_beta
                + rp.matching_efficiency_risk_premium_bps * 0.01
                + rp.expected_equity_excess_return_bps * 0.01;
            let fm = rm.job_finding_rate
                + rm.labor_tightness_beta
                + rm.matching_efficiency_risk_premium_bps * 0.01
                + rm.expected_equity_excess_return_bps * 0.01;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod gomes_kogan_yogo_durable_output_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gomes_kogan_yogo_durable_output_sdf_invariants_and_ad() {
        let base = [0.18_f64, 0.018, 0.15, 0.85, 0.90];
        let cfg = GomesKoganYogoDurableGoodsOutputSdfConfig {
            durable_expenditure_to_stock_ratio: base[0],
            nondurable_consumption_growth: base[1],
            durable_depreciation_rate: base[2],
            durable_nondurable_substitution_elasticity: base[3],
            sector_output_durability_beta: base[4],
        };
        let r0 = evaluate_gomes_kogan_yogo_durable_output_cyclicality_sdf(&cfg);
        assert!(r0.durable_demand_amplification_multiplier > 2.0);
        assert!(r0.durable_minus_nondurable_spread_bps > 0.0);
        assert!(r0.sector_expected_excess_return_bps > 400.0);

        let recession_slack = evaluate_gomes_kogan_yogo_durable_output_cyclicality_sdf(
            &GomesKoganYogoDurableGoodsOutputSdfConfig {
                durable_expenditure_to_stock_ratio: 0.11,
                nondurable_consumption_growth: -0.015,
                ..cfg
            },
        );
        assert!(
            recession_slack.durable_minus_nondurable_spread_bps
                > r0.durable_minus_nondurable_spread_bps
        );

        let dual_cfg = GomesKoganYogoDurableGoodsOutputSdfConfig {
            durable_expenditure_to_stock_ratio: Dual::<5>::variable(base[0], 0),
            nondurable_consumption_growth: Dual::<5>::variable(base[1], 1),
            durable_depreciation_rate: Dual::<5>::variable(base[2], 2),
            durable_nondurable_substitution_elasticity: Dual::<5>::variable(base[3], 3),
            sector_output_durability_beta: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_gomes_kogan_yogo_durable_output_cyclicality_sdf(&dual_cfg);
        let y = rd.durable_demand_amplification_multiplier
            + rd.durable_sdf_kernel_volatility
            + rd.durable_minus_nondurable_spread_bps * Dual::<5>::from_f64(0.01)
            + rd.sector_expected_excess_return_bps * Dual::<5>::from_f64(0.01);
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_gomes_kogan_yogo_durable_output_cyclicality_sdf(
                &GomesKoganYogoDurableGoodsOutputSdfConfig {
                    durable_expenditure_to_stock_ratio: bp[0],
                    nondurable_consumption_growth: bp[1],
                    durable_depreciation_rate: bp[2],
                    durable_nondurable_substitution_elasticity: bp[3],
                    sector_output_durability_beta: bp[4],
                },
            );
            let rm = evaluate_gomes_kogan_yogo_durable_output_cyclicality_sdf(
                &GomesKoganYogoDurableGoodsOutputSdfConfig {
                    durable_expenditure_to_stock_ratio: bm[0],
                    nondurable_consumption_growth: bm[1],
                    durable_depreciation_rate: bm[2],
                    durable_nondurable_substitution_elasticity: bm[3],
                    sector_output_durability_beta: bm[4],
                },
            );
            let fp = rp.durable_demand_amplification_multiplier
                + rp.durable_sdf_kernel_volatility
                + rp.durable_minus_nondurable_spread_bps * 0.01
                + rp.sector_expected_excess_return_bps * 0.01;
            let fm = rm.durable_demand_amplification_multiplier
                + rm.durable_sdf_kernel_volatility
                + rm.durable_minus_nondurable_spread_bps * 0.01
                + rm.sector_expected_excess_return_bps * 0.01;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod belo_lin_vitorino_brand_capital_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn belo_lin_vitorino_brand_capital_sdf_invariants_and_ad() {
        let base = [0.22_f64, 0.38, 0.20, 2.5, 1.05];
        let cfg = BeloLinVitorinoBrandCapitalSdfConfig {
            advertising_to_brand_capital_rate: base[0],
            brand_to_physical_capital_ratio: base[1],
            brand_depreciation_rate: base[2],
            brand_adjustment_convexity: base[3],
            aggregate_productivity_beta: base[4],
        };
        let r0 = evaluate_belo_lin_vitorino_brand_capital_intangible_sdf(&cfg);
        assert!(r0.marginal_q_brand_capital > 1.0);
        assert!(r0.brand_value_share_of_firm > 0.0 && r0.brand_value_share_of_firm < 1.0);
        assert!(r0.brand_capital_risk_premium_bps > 0.0);

        let higher_brand = evaluate_belo_lin_vitorino_brand_capital_intangible_sdf(
            &BeloLinVitorinoBrandCapitalSdfConfig {
                brand_to_physical_capital_ratio: 0.65,
                ..cfg
            },
        );
        assert!(
            higher_brand.total_expected_equity_return_bps > r0.total_expected_equity_return_bps
        );

        let dual_cfg = BeloLinVitorinoBrandCapitalSdfConfig {
            advertising_to_brand_capital_rate: Dual::<5>::variable(base[0], 0),
            brand_to_physical_capital_ratio: Dual::<5>::variable(base[1], 1),
            brand_depreciation_rate: Dual::<5>::variable(base[2], 2),
            brand_adjustment_convexity: Dual::<5>::variable(base[3], 3),
            aggregate_productivity_beta: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_belo_lin_vitorino_brand_capital_intangible_sdf(&dual_cfg);
        let y = rd.marginal_q_brand_capital
            + rd.brand_value_share_of_firm
            + rd.brand_capital_risk_premium_bps * Dual::<5>::from_f64(0.01)
            + rd.total_expected_equity_return_bps * Dual::<5>::from_f64(0.01);
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_belo_lin_vitorino_brand_capital_intangible_sdf(
                &BeloLinVitorinoBrandCapitalSdfConfig {
                    advertising_to_brand_capital_rate: bp[0],
                    brand_to_physical_capital_ratio: bp[1],
                    brand_depreciation_rate: bp[2],
                    brand_adjustment_convexity: bp[3],
                    aggregate_productivity_beta: bp[4],
                },
            );
            let rm = evaluate_belo_lin_vitorino_brand_capital_intangible_sdf(
                &BeloLinVitorinoBrandCapitalSdfConfig {
                    advertising_to_brand_capital_rate: bm[0],
                    brand_to_physical_capital_ratio: bm[1],
                    brand_depreciation_rate: bm[2],
                    brand_adjustment_convexity: bm[3],
                    aggregate_productivity_beta: bm[4],
                },
            );
            let fp = rp.marginal_q_brand_capital
                + rp.brand_value_share_of_firm
                + rp.brand_capital_risk_premium_bps * 0.01
                + rp.total_expected_equity_return_bps * 0.01;
            let fm = rm.marginal_q_brand_capital
                + rm.brand_value_share_of_firm
                + rm.brand_capital_risk_premium_bps * 0.01
                + rm.total_expected_equity_return_bps * 0.01;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod garlappi_song_capital_utilization_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn garlappi_song_capital_utilization_sdf_invariants_and_ad() {
        let base = [1.25_f64, 0.65, 0.085, 1.15, 4.5];
        let mk = |v: [f64; 5]| GarlappiSongCapitalUtilizationSdfConfig {
            monopoly_markup_ratio: v[0],
            utilization_elasticity_xi: v[1],
            ist_shock_volatility: v[2],
            firm_investment_beta: v[3],
            household_risk_aversion_gamma: v[4],
        };
        let r0 = evaluate_garlappi_song_capital_utilization_monopoly_sdf(&mk(base));
        assert!(r0.output_ist_shock_elasticity > 0.18);
        assert!(r0.ist_market_price_of_risk > 0.0);
        assert!(r0.utilization_adjusted_equity_premium_bps > 0.0);
        assert!(r0.sdf_variance > 0.0);

        // Higher utilization elasticity increases output response and IST price of risk
        let mut hi_u = base;
        hi_u[1] += 0.15;
        let r_hi = evaluate_garlappi_song_capital_utilization_monopoly_sdf(&mk(hi_u));
        assert!(r_hi.output_ist_shock_elasticity > r0.output_ist_shock_elasticity);
        assert!(r_hi.ist_market_price_of_risk > r0.ist_market_price_of_risk);

        let d_cfg = GarlappiSongCapitalUtilizationSdfConfig {
            monopoly_markup_ratio: Dual::<5>::variable(base[0], 0),
            utilization_elasticity_xi: Dual::<5>::variable(base[1], 1),
            ist_shock_volatility: Dual::<5>::variable(base[2], 2),
            firm_investment_beta: Dual::<5>::variable(base[3], 3),
            household_risk_aversion_gamma: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_garlappi_song_capital_utilization_monopoly_sdf(&d_cfg)
            .utilization_adjusted_equity_premium_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_garlappi_song_capital_utilization_monopoly_sdf(&mk(vp))
                .utilization_adjusted_equity_premium_bps;
            let fm = evaluate_garlappi_song_capital_utilization_monopoly_sdf(&mk(vm))
                .utilization_adjusted_equity_premium_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod kogan_papanikolaou_seru_stoffman_patent_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kogan_papanikolaou_seru_stoffman_patent_sdf_invariants_and_ad() {
        let base = [0.14_f64, 0.19, 0.58, 0.12, 2.8];
        let mk = |v: [f64; 5]| KoganPapanikolaouSeruStoffmanPatentSdfConfig {
            own_patent_innovation_intensity: v[0],
            rival_patent_creative_destruction: v[1],
            creative_destruction_erosion_theta: v[2],
            aggregate_innovation_volatility: v[3],
            displacement_sdf_risk_price: v[4],
        };
        let r0 = evaluate_kogan_papanikolaou_seru_stoffman_patent_innovation_sdf(&mk(base));
        assert!(r0.patent_monopoly_tobin_q > 1.0);
        assert!(r0.patent_innovation_equity_premium_bps > 0.0);

        // Higher rival patent creative destruction reduces net firm growth and Tobin's Q
        let mut hi_riv = base;
        hi_riv[1] += 0.08;
        let r_riv = evaluate_kogan_papanikolaou_seru_stoffman_patent_innovation_sdf(&mk(hi_riv));
        assert!(r_riv.net_creative_destruction_growth_bps < r0.net_creative_destruction_growth_bps);
        assert!(r_riv.patent_monopoly_tobin_q < r0.patent_monopoly_tobin_q);

        let d_cfg = KoganPapanikolaouSeruStoffmanPatentSdfConfig {
            own_patent_innovation_intensity: Dual::<5>::variable(base[0], 0),
            rival_patent_creative_destruction: Dual::<5>::variable(base[1], 1),
            creative_destruction_erosion_theta: Dual::<5>::variable(base[2], 2),
            aggregate_innovation_volatility: Dual::<5>::variable(base[3], 3),
            displacement_sdf_risk_price: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_kogan_papanikolaou_seru_stoffman_patent_innovation_sdf(&d_cfg)
            .patent_innovation_equity_premium_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_kogan_papanikolaou_seru_stoffman_patent_innovation_sdf(&mk(vp))
                .patent_innovation_equity_premium_bps;
            let fm = evaluate_kogan_papanikolaou_seru_stoffman_patent_innovation_sdf(&mk(vm))
                .patent_innovation_equity_premium_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod kung_schmid_endogenous_rd_lrr_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kung_schmid_endogenous_rd_lrr_sdf_invariants_and_ad() {
        let base = [0.036_f64, 0.82, 0.14, 8.5, 7.8];
        let mk = |v: [f64; 5]| KungSchmidEndogenousRdLrrSdfConfig {
            rd_investment_to_output_ratio: v[0],
            rd_innovation_elasticity_eta: v[1],
            patent_obsolescence_rate: v[2],
            epstein_zin_risk_aversion: v[3],
            early_resolution_preference_wedge: v[4],
        };
        let r0 = evaluate_kung_schmid_endogenous_rd_long_run_risk_sdf(&mk(base));
        assert!(r0.endogenous_productivity_growth_bps > 0.0);
        assert!(r0.endogenous_long_run_risk_exposure > 0.0);
        assert!(r0.endogenous_lrr_market_price_of_risk > 0.0);
        assert!(r0.endogenous_rd_equity_risk_premium_bps > 200.0);

        // Higher R&D investment intensity increases endogenous growth and long-run risk premium
        let mut hi_rd = base;
        hi_rd[0] += 0.010;
        let r_hi = evaluate_kung_schmid_endogenous_rd_long_run_risk_sdf(&mk(hi_rd));
        assert!(r_hi.endogenous_productivity_growth_bps > r0.endogenous_productivity_growth_bps);
        assert!(
            r_hi.endogenous_rd_equity_risk_premium_bps > r0.endogenous_rd_equity_risk_premium_bps
        );

        let d_cfg = KungSchmidEndogenousRdLrrSdfConfig {
            rd_investment_to_output_ratio: Dual::<5>::variable(base[0], 0),
            rd_innovation_elasticity_eta: Dual::<5>::variable(base[1], 1),
            patent_obsolescence_rate: Dual::<5>::variable(base[2], 2),
            epstein_zin_risk_aversion: Dual::<5>::variable(base[3], 3),
            early_resolution_preference_wedge: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_kung_schmid_endogenous_rd_long_run_risk_sdf(&d_cfg)
            .endogenous_rd_equity_risk_premium_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_kung_schmid_endogenous_rd_long_run_risk_sdf(&mk(vp))
                .endogenous_rd_equity_risk_premium_bps;
            let fm = evaluate_kung_schmid_endogenous_rd_long_run_risk_sdf(&mk(vm))
                .endogenous_rd_equity_risk_premium_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod lustig_van_nieuwerburgh_housing_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn lustig_van_nieuwerburgh_housing_sdf_invariants_and_ad() {
        let base = [0.34_f64, 0.018, 0.14, 7.5, 0.22];
        let mk = |v: [f64; 5]| LustigVanNieuwerburghHousingSdfConfig {
            housing_collateral_ratio_my: v[0],
            aggregate_consumption_volatility: v[1],
            idiosyncratic_income_dispersion: v[2],
            household_risk_aversion: v[3],
            housing_expenditure_share: v[4],
        };
        let r0 = evaluate_lustig_van_nieuwerburgh_housing_collateral_sdf(&mk(base));
        assert!(r0.collateral_scarcity_multiplier > 1.0);
        assert!(r0.conditional_market_price_of_risk > base[3] * base[1]);
        assert!(r0.conditional_equity_risk_premium_bps > 200.0);

        // Lower housing collateral ratio my_t tightens solvency constraints and raises conditional equity premium
        let mut lo_my = base;
        lo_my[0] = 0.20;
        let r_lo = evaluate_lustig_van_nieuwerburgh_housing_collateral_sdf(&mk(lo_my));
        assert!(r_lo.conditional_market_price_of_risk > r0.conditional_market_price_of_risk);
        assert!(r_lo.conditional_equity_risk_premium_bps > r0.conditional_equity_risk_premium_bps);

        let d_cfg = LustigVanNieuwerburghHousingSdfConfig {
            housing_collateral_ratio_my: Dual::<5>::variable(base[0], 0),
            aggregate_consumption_volatility: Dual::<5>::variable(base[1], 1),
            idiosyncratic_income_dispersion: Dual::<5>::variable(base[2], 2),
            household_risk_aversion: Dual::<5>::variable(base[3], 3),
            housing_expenditure_share: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_lustig_van_nieuwerburgh_housing_collateral_sdf(&d_cfg)
            .conditional_equity_risk_premium_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_lustig_van_nieuwerburgh_housing_collateral_sdf(&mk(vp))
                .conditional_equity_risk_premium_bps;
            let fm = evaluate_lustig_van_nieuwerburgh_housing_collateral_sdf(&mk(vm))
                .conditional_equity_risk_premium_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod gourio_disaster_business_cycle_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gourio_disaster_business_cycle_sdf_invariants_and_ad() {
        let base = [0.018_f64, 0.32, 6.5, 1.8, 0.42];
        let mk = |v: [f64; 5]| GourioDisasterBusinessCycleSdfConfig {
            disaster_arrival_probability: v[0],
            disaster_capital_destruction_fraction: v[1],
            epstein_zin_risk_aversion: v[2],
            intertemporal_elasticity_psi: v[3],
            corporate_leverage_ratio: v[4],
        };
        let r0 = evaluate_gourio_time_varying_disaster_business_cycle_sdf(&mk(base));
        assert!(r0.risk_neutral_disaster_intensity > base[0]);
        assert!(r0.rbc_investment_contraction_bps > 0.0);
        assert!(r0.countercyclical_equity_premium_bps > 300.0);
        assert!(r0.corporate_disaster_credit_spread_bps > 50.0);

        // Higher disaster probability p_t increases investment contraction, equity risk premium, and credit spreads
        let mut hi_p = base;
        hi_p[0] += 0.008;
        let r_hi = evaluate_gourio_time_varying_disaster_business_cycle_sdf(&mk(hi_p));
        assert!(r_hi.rbc_investment_contraction_bps > r0.rbc_investment_contraction_bps);
        assert!(r_hi.countercyclical_equity_premium_bps > r0.countercyclical_equity_premium_bps);
        assert!(
            r_hi.corporate_disaster_credit_spread_bps > r0.corporate_disaster_credit_spread_bps
        );

        let d_cfg = GourioDisasterBusinessCycleSdfConfig {
            disaster_arrival_probability: Dual::<5>::variable(base[0], 0),
            disaster_capital_destruction_fraction: Dual::<5>::variable(base[1], 1),
            epstein_zin_risk_aversion: Dual::<5>::variable(base[2], 2),
            intertemporal_elasticity_psi: Dual::<5>::variable(base[3], 3),
            corporate_leverage_ratio: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_gourio_time_varying_disaster_business_cycle_sdf(&d_cfg)
            .countercyclical_equity_premium_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_gourio_time_varying_disaster_business_cycle_sdf(&mk(vp))
                .countercyclical_equity_premium_bps;
            let fm = evaluate_gourio_time_varying_disaster_business_cycle_sdf(&mk(vm))
                .countercyclical_equity_premium_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-2);
        }
    }
}

#[cfg(test)]
mod gomes_jermann_schmid_sticky_leverage_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gomes_jermann_schmid_sticky_leverage_sdf_invariants_and_ad() {
        let base = [0.46_f64, 0.018, 0.82, 0.38, 0.44];
        let mk = |v: [f64; 5]| GomesJermannSchmidStickyLeverageSdfConfig {
            nominal_debt_to_output_ratio: v[0],
            unanticipated_deflation_shock: v[1],
            debt_maturity_stickiness: v[2],
            default_overhang_sensitivity: v[3],
            sdf_real_kernel_volatility: v[4],
        };
        let r0 = evaluate_gomes_jermann_schmid_sticky_nominal_debt_leverage_sdf(&mk(base));
        assert!(r0.real_debt_burden_surge_bps > 0.0);
        assert!(r0.debt_overhang_investment_wedge_bps > 0.0);
        assert!(r0.sticky_debt_credit_spread_bps > 0.0);
        assert!(r0.sticky_leverage_equity_premium_bps > 400.0);

        // Larger deflation shock increases real debt burden surge and investment overhang wedge
        let mut hi_d = base;
        hi_d[1] += 0.010;
        let r_hi = evaluate_gomes_jermann_schmid_sticky_nominal_debt_leverage_sdf(&mk(hi_d));
        assert!(r_hi.real_debt_burden_surge_bps > r0.real_debt_burden_surge_bps);
        assert!(r_hi.debt_overhang_investment_wedge_bps > r0.debt_overhang_investment_wedge_bps);

        let d_cfg = GomesJermannSchmidStickyLeverageSdfConfig {
            nominal_debt_to_output_ratio: Dual::<5>::variable(base[0], 0),
            unanticipated_deflation_shock: Dual::<5>::variable(base[1], 1),
            debt_maturity_stickiness: Dual::<5>::variable(base[2], 2),
            default_overhang_sensitivity: Dual::<5>::variable(base[3], 3),
            sdf_real_kernel_volatility: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_gomes_jermann_schmid_sticky_nominal_debt_leverage_sdf(&d_cfg)
            .sticky_leverage_equity_premium_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_gomes_jermann_schmid_sticky_nominal_debt_leverage_sdf(&mk(vp))
                .sticky_leverage_equity_premium_bps;
            let fm = evaluate_gomes_jermann_schmid_sticky_nominal_debt_leverage_sdf(&mk(vm))
                .sticky_leverage_equity_premium_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod favilukis_lin_sticky_wage_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn favilukis_lin_sticky_wage_sdf_invariants_and_ad() {
        let base = [0.72_f64, 0.64, 1.45, 0.032, 0.48];
        let mk = |v: [f64; 5]| FavilukisLinStickyWageSdfConfig {
            wage_stickiness_fraction: v[0],
            labor_cost_to_output_share: v[1],
            capital_labor_complementarity: v[2],
            aggregate_tfp_volatility: v[3],
            sdf_market_price_of_risk: v[4],
        };
        let r0 = evaluate_favilukis_lin_sticky_wage_operating_leverage_sdf(&mk(base));
        assert!(r0.sticky_wage_operating_leverage_multiplier > 1.5);
        assert!(r0.amplified_profit_volatility > base[3]);
        assert!(r0.value_minus_growth_wage_spread_bps > 0.0);
        assert!(r0.sticky_wage_equity_premium_bps > 300.0);

        // Higher wage stickiness mu_w increases operating leverage, profit volatility, and equity risk premium
        let mut hi_w = base;
        hi_w[0] += 0.15;
        let r_hi = evaluate_favilukis_lin_sticky_wage_operating_leverage_sdf(&mk(hi_w));
        assert!(
            r_hi.sticky_wage_operating_leverage_multiplier
                > r0.sticky_wage_operating_leverage_multiplier
        );
        assert!(r_hi.sticky_wage_equity_premium_bps > r0.sticky_wage_equity_premium_bps);

        let d_cfg = FavilukisLinStickyWageSdfConfig {
            wage_stickiness_fraction: Dual::<5>::variable(base[0], 0),
            labor_cost_to_output_share: Dual::<5>::variable(base[1], 1),
            capital_labor_complementarity: Dual::<5>::variable(base[2], 2),
            aggregate_tfp_volatility: Dual::<5>::variable(base[3], 3),
            sdf_market_price_of_risk: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_favilukis_lin_sticky_wage_operating_leverage_sdf(&d_cfg)
            .sticky_wage_equity_premium_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_favilukis_lin_sticky_wage_operating_leverage_sdf(&mk(vp))
                .sticky_wage_equity_premium_bps;
            let fm = evaluate_favilukis_lin_sticky_wage_operating_leverage_sdf(&mk(vm))
                .sticky_wage_equity_premium_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod jermann_habit_capital_adjustment_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn jermann_habit_capital_adjustment_sdf_invariants_and_ad() {
        let base = [0.82_f64, 4.35, 0.018, 5.0, 1.65];
        let mk = |v: [f64; 5]| JermannHabitCapitalAdjustmentSdfConfig {
            habit_persistence_parameter_b: v[0],
            capital_adjustment_curvature: v[1],
            productivity_shock_volatility: v[2],
            utility_curvature_tau: v[3],
            financial_leverage_multiplier: v[4],
        };
        let r0 = evaluate_jermann_habit_capital_adjustment_cost_sdf(&mk(base));
        assert!(r0.marginal_tobins_q_volatility > 0.0);
        assert!(r0.habit_sdf_pricing_kernel_volatility > 0.15);
        assert!(r0.production_habit_equity_premium_bps > 350.0);

        // Higher capital adjustment cost curvature increases Tobin's q volatility and equity risk premium
        let mut hi_x = base;
        hi_x[1] += 1.5;
        let r_hi = evaluate_jermann_habit_capital_adjustment_cost_sdf(&mk(hi_x));
        assert!(r_hi.marginal_tobins_q_volatility > r0.marginal_tobins_q_volatility);
        assert!(r_hi.production_habit_equity_premium_bps > r0.production_habit_equity_premium_bps);

        let d_cfg = JermannHabitCapitalAdjustmentSdfConfig {
            habit_persistence_parameter_b: Dual::<5>::variable(base[0], 0),
            capital_adjustment_curvature: Dual::<5>::variable(base[1], 1),
            productivity_shock_volatility: Dual::<5>::variable(base[2], 2),
            utility_curvature_tau: Dual::<5>::variable(base[3], 3),
            financial_leverage_multiplier: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_jermann_habit_capital_adjustment_cost_sdf(&d_cfg)
            .production_habit_equity_premium_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_jermann_habit_capital_adjustment_cost_sdf(&mk(vp))
                .production_habit_equity_premium_bps;
            let fm = evaluate_jermann_habit_capital_adjustment_cost_sdf(&mk(vm))
                .production_habit_equity_premium_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod tallarini_risk_sensitive_rbc_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn tallarini_risk_sensitive_rbc_sdf_invariants_and_ad() {
        let mk = |v: [f64; 5]| TallariniRiskSensitiveRbcSdfConfig {
            risk_aversion_coefficient: v[0],
            subjective_discount_factor: v[1],
            productivity_volatility: v[2],
            capital_share: v[3],
            productivity_persistence: v[4],
        };
        let base = [45.0, 0.992, 0.014, 0.34, 0.95];
        let r0 = evaluate_tallarini_risk_sensitive_rbc_sdf(&mk(base));
        assert!(r0.hansen_jagannathan_sharpe_ratio > 0.30);
        assert!(r0.investment_to_output_vol_ratio > 2.5);

        let mut hi_gamma = base;
        hi_gamma[0] = 75.0;
        let r_hi = evaluate_tallarini_risk_sensitive_rbc_sdf(&mk(hi_gamma));
        assert!(r_hi.hansen_jagannathan_sharpe_ratio > r0.hansen_jagannathan_sharpe_ratio);
        assert!(r_hi.precautionary_rate_shift_bps > r0.precautionary_rate_shift_bps);

        let d_cfg = TallariniRiskSensitiveRbcSdfConfig {
            risk_aversion_coefficient: Dual::<5>::variable(base[0], 0),
            subjective_discount_factor: Dual::<5>::variable(base[1], 1),
            productivity_volatility: Dual::<5>::variable(base[2], 2),
            capital_share: Dual::<5>::variable(base[3], 3),
            productivity_persistence: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_tallarini_risk_sensitive_rbc_sdf(&d_cfg);
        let y = dr.hansen_jagannathan_sharpe_ratio
            + dr.equilibrium_real_rate_pct
            + dr.investment_to_output_vol_ratio;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_tallarini_risk_sensitive_rbc_sdf(&mk(vp));
            let rm = evaluate_tallarini_risk_sensitive_rbc_sdf(&mk(vm));
            let fp = rp.hansen_jagannathan_sharpe_ratio
                + rp.equilibrium_real_rate_pct
                + rp.investment_to_output_vol_ratio;
            let fm = rm.hansen_jagannathan_sharpe_ratio
                + rm.equilibrium_real_rate_pct
                + rm.investment_to_output_vol_ratio;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod routledge_zin_generalized_disappointment_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn routledge_zin_generalized_disappointment_sdf_invariants_and_ad() {
        let mk = |v: [f64; 5]| RoutledgeZinGeneralizedDisappointmentSdfConfig {
            baseline_curvature_risk_aversion: v[0],
            disappointment_penalty_theta: v[1],
            disappointment_threshold_delta: v[2],
            consumption_growth_volatility: v[3],
            recession_transition_probability: v[4],
        };
        let base = [2.5, 1.85, 0.965, 0.022, 0.18];
        let r0 = evaluate_routledge_zin_generalized_disappointment_sdf(&mk(base));
        assert!(r0.gda_equity_risk_premium_bps > 400.0);
        assert!(r0.disappointment_premium_share > 0.50);

        let mut hi_theta = base;
        hi_theta[1] = 2.60;
        let r_hi = evaluate_routledge_zin_generalized_disappointment_sdf(&mk(hi_theta));
        assert!(r_hi.gda_equity_risk_premium_bps > r0.gda_equity_risk_premium_bps);

        let d_cfg = RoutledgeZinGeneralizedDisappointmentSdfConfig {
            baseline_curvature_risk_aversion: Dual::<5>::variable(base[0], 0),
            disappointment_penalty_theta: Dual::<5>::variable(base[1], 1),
            disappointment_threshold_delta: Dual::<5>::variable(base[2], 2),
            consumption_growth_volatility: Dual::<5>::variable(base[3], 3),
            recession_transition_probability: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_routledge_zin_generalized_disappointment_sdf(&d_cfg);
        let y = dr.gda_equity_risk_premium_bps
            + dr.gda_sdf_volatility
            + dr.disappointment_premium_share;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_routledge_zin_generalized_disappointment_sdf(&mk(vp));
            let rm = evaluate_routledge_zin_generalized_disappointment_sdf(&mk(vm));
            let fp = rp.gda_equity_risk_premium_bps
                + rp.gda_sdf_volatility
                + rp.disappointment_premium_share;
            let fm = rm.gda_equity_risk_premium_bps
                + rm.gda_sdf_volatility
                + rm.disappointment_premium_share;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod piazzesi_schneider_tuzel_housing_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn piazzesi_schneider_tuzel_housing_sdf_invariants_and_ad() {
        let mk = |v: [f64; 5]| PiazzesiSchneiderTuzelHousingSdfConfig {
            non_housing_expenditure_share: v[0],
            intratemporal_substitution_elasticity: v[1],
            risk_aversion_gamma: v[2],
            consumption_growth_volatility: v[3],
            expenditure_share_volatility: v[4],
        };
        let base = [0.78, 1.25, 12.0, 0.016, 0.024];
        let r0 = evaluate_piazzesi_schneider_tuzel_housing_composition_sdf(&mk(base));
        assert!(r0.composition_risk_sdf_exponent > base[2]);
        assert!(r0.composition_risk_premium_bps > 100.0);

        let mut recession_share = base;
        recession_share[0] = 0.70; // lower non-housing share (higher housing share) -> higher equity premium
        let r_rec = evaluate_piazzesi_schneider_tuzel_housing_composition_sdf(&mk(recession_share));
        assert!(r_rec.equilibrium_equity_risk_premium_bps > r0.equilibrium_equity_risk_premium_bps);

        let d_cfg = PiazzesiSchneiderTuzelHousingSdfConfig {
            non_housing_expenditure_share: Dual::<5>::variable(base[0], 0),
            intratemporal_substitution_elasticity: Dual::<5>::variable(base[1], 1),
            risk_aversion_gamma: Dual::<5>::variable(base[2], 2),
            consumption_growth_volatility: Dual::<5>::variable(base[3], 3),
            expenditure_share_volatility: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_piazzesi_schneider_tuzel_housing_composition_sdf(&d_cfg);
        let y = dr.equilibrium_equity_risk_premium_bps
            + dr.housing_adjusted_sdf_volatility
            + dr.composition_risk_sdf_exponent;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_piazzesi_schneider_tuzel_housing_composition_sdf(&mk(vp));
            let rm = evaluate_piazzesi_schneider_tuzel_housing_composition_sdf(&mk(vm));
            let fp = rp.equilibrium_equity_risk_premium_bps
                + rp.housing_adjusted_sdf_volatility
                + rp.composition_risk_sdf_exponent;
            let fm = rm.equilibrium_equity_risk_premium_bps
                + rm.housing_adjusted_sdf_volatility
                + rm.composition_risk_sdf_exponent;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod lochstoer_muir_volatility_expectations_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn lochstoer_muir_volatility_expectations_invariants_and_ad() {
        let base = [0.036, 0.025, 0.42, 0.14, 3.8];
        let mk = |v: [f64; 5]| LochstoerMuirVolatilityExpectationsSdfConfig {
            objective_conditional_variance: v[0],
            lagged_subjective_variance: v[1],
            sticky_updating_gain: v[2],
            extrapolative_persistence_wedge: v[3],
            effective_risk_aversion: v[4],
        };
        let r0 = evaluate_lochstoer_muir_slow_moving_volatility_expectations_sdf(&mk(base));
        // Upon a volatility spike (v_obj > v_lag), sticky beliefs underreact initially (hat_sigma^2 < sigma^2)
        assert!(r0.variance_belief_wedge < 0.0);
        // Short-horizon return predictability slope on variance is negative under strong stickiness
        assert!(r0.short_horizon_return_slope < 0.0);
        assert!(r0.medium_horizon_expected_return_pct > 4.0);

        let dual_cfg = LochstoerMuirVolatilityExpectationsSdfConfig {
            objective_conditional_variance: Dual::<5>::variable(base[0], 0),
            lagged_subjective_variance: Dual::<5>::variable(base[1], 1),
            sticky_updating_gain: Dual::<5>::variable(base[2], 2),
            extrapolative_persistence_wedge: Dual::<5>::variable(base[3], 3),
            effective_risk_aversion: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_lochstoer_muir_slow_moving_volatility_expectations_sdf(&dual_cfg);
        let target = |r: &LochstoerMuirVolatilityExpectationsSdfReport<f64>| {
            100.0 * r.subjective_variance_belief
                + 100.0 * r.variance_belief_wedge
                + r.short_horizon_return_slope
                + r.medium_horizon_expected_return_pct
        };
        let ad_val = Dual::<5>::from_f64(100.0) * rd.subjective_variance_belief
            + Dual::<5>::from_f64(100.0) * rd.variance_belief_wedge
            + rd.short_horizon_return_slope
            + rd.medium_horizon_expected_return_pct;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd =
                (target(&evaluate_lochstoer_muir_slow_moving_volatility_expectations_sdf(&mk(vp)))
                    - target(
                        &evaluate_lochstoer_muir_slow_moving_volatility_expectations_sdf(&mk(vm)),
                    ))
                    / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod constantinides_ghosh_household_skewness_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn constantinides_ghosh_household_skewness_invariants_and_ad() {
        let base = [0.018, 0.14, 0.65, 8.5, 0.94];
        let mk = |v: [f64; 5]| ConstantinidesGhoshHouseholdSkewnessSdfConfig {
            aggregate_consumption_volatility: v[0],
            household_dispersion_volatility: v[1],
            negative_household_skewness_intensity: v[2],
            relative_risk_aversion: v[3],
            long_run_growth_persistence: v[4],
        };
        let r0 = evaluate_constantinides_ghosh_household_skewness_lrr_sdf(&mk(base));
        assert!(r0.pricing_kernel_volatility > 0.30);
        assert!(r0.household_skewness_premium_bps > 150.0);
        assert!(r0.total_equity_risk_premium_bps > r0.household_skewness_premium_bps);
        assert!(r0.precautionary_rf_compression_bps > 100.0);

        let dual_cfg = ConstantinidesGhoshHouseholdSkewnessSdfConfig {
            aggregate_consumption_volatility: Dual::<5>::variable(base[0], 0),
            household_dispersion_volatility: Dual::<5>::variable(base[1], 1),
            negative_household_skewness_intensity: Dual::<5>::variable(base[2], 2),
            relative_risk_aversion: Dual::<5>::variable(base[3], 3),
            long_run_growth_persistence: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_constantinides_ghosh_household_skewness_lrr_sdf(&dual_cfg);
        let target = |r: &ConstantinidesGhoshHouseholdSkewnessSdfReport<f64>| {
            100.0 * r.pricing_kernel_volatility
                + r.household_skewness_premium_bps
                + r.total_equity_risk_premium_bps
                + r.precautionary_rf_compression_bps
        };
        let ad_val = Dual::<5>::from_f64(100.0) * rd.pricing_kernel_volatility
            + rd.household_skewness_premium_bps
            + rd.total_equity_risk_premium_bps
            + rd.precautionary_rf_compression_bps;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_constantinides_ghosh_household_skewness_lrr_sdf(
                &mk(vp),
            )) - target(&evaluate_constantinides_ghosh_household_skewness_lrr_sdf(
                &mk(vm),
            ))) / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod lettau_wachter_duration_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn lettau_wachter_duration_sdf_invariants_and_ad() {
        let base = [6.5, 22.0, 0.115, 0.87, -0.58];
        let mk = |v: [f64; 5]| LettauWachterDurationSdfConfig {
            value_strip_duration_years: v[0],
            growth_strip_duration_years: v[1],
            dividend_growth_volatility: v[2],
            risk_price_persistence: v[3],
            discount_rate_cashflow_correlation: v[4],
        };
        let r0 = evaluate_lettau_wachter_cash_flow_duration_sdf(&mk(base));
        assert!(r0.short_duration_value_return_pct > r0.long_duration_growth_return_pct);
        assert!(r0.value_minus_growth_duration_spread_pct > 1.5);
        assert!(r0.growth_capm_beta_exaggeration > 1.2);

        let dual_cfg = LettauWachterDurationSdfConfig {
            value_strip_duration_years: Dual::<5>::variable(base[0], 0),
            growth_strip_duration_years: Dual::<5>::variable(base[1], 1),
            dividend_growth_volatility: Dual::<5>::variable(base[2], 2),
            risk_price_persistence: Dual::<5>::variable(base[3], 3),
            discount_rate_cashflow_correlation: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_lettau_wachter_cash_flow_duration_sdf(&dual_cfg);
        let target = |r: &LettauWachterDurationSdfReport<f64>| {
            r.short_duration_value_return_pct
                + r.long_duration_growth_return_pct
                + r.value_minus_growth_duration_spread_pct
                + 10.0 * r.growth_capm_beta_exaggeration
        };
        let ad_val = rd.short_duration_value_return_pct
            + rd.long_duration_growth_return_pct
            + rd.value_minus_growth_duration_spread_pct
            + Dual::<5>::from_f64(10.0) * rd.growth_capm_beta_exaggeration;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_lettau_wachter_cash_flow_duration_sdf(&mk(vp)))
                - target(&evaluate_lettau_wachter_cash_flow_duration_sdf(&mk(vm))))
                / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod koijen_lustig_van_nieuwerburgh_cyclical_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn koijen_lustig_van_nieuwerburgh_cyclical_sdf_invariants_and_ad() {
        let base = [0.024, 0.038, 2.15, 0.62, -0.34];
        let mk = |v: [f64; 5]| KoijenLustigVanNieuwerburghCyclicalSdfConfig {
            cochrane_piazzesi_bond_factor: v[0],
            nominal_yield_level_factor: v[1],
            value_cyclical_cashflow_beta: v[2],
            macro_business_cycle_risk_price: v[3],
            stock_bond_nominal_correlation: v[4],
        };
        let r0 = evaluate_koijen_lustig_van_nieuwerburgh_bond_stock_cyclical_sdf(&mk(base));
        assert!(r0.cyclical_value_premium_pct > 5.0);
        assert!(r0.long_bond_term_premium_pct > 2.0);
        assert!(r0.joint_sdf_maximum_sharpe_ratio > 0.8);
        assert!(r0.cross_market_timing_sharpe_uplift_pct > 20.0);

        let dual_cfg = KoijenLustigVanNieuwerburghCyclicalSdfConfig {
            cochrane_piazzesi_bond_factor: Dual::<5>::variable(base[0], 0),
            nominal_yield_level_factor: Dual::<5>::variable(base[1], 1),
            value_cyclical_cashflow_beta: Dual::<5>::variable(base[2], 2),
            macro_business_cycle_risk_price: Dual::<5>::variable(base[3], 3),
            stock_bond_nominal_correlation: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_koijen_lustig_van_nieuwerburgh_bond_stock_cyclical_sdf(&dual_cfg);
        let target = |r: &KoijenLustigVanNieuwerburghCyclicalSdfReport<f64>| {
            r.cyclical_value_premium_pct
                + r.long_bond_term_premium_pct
                + 10.0 * r.joint_sdf_maximum_sharpe_ratio
                + r.cross_market_timing_sharpe_uplift_pct
        };
        let ad_val = rd.cyclical_value_premium_pct
            + rd.long_bond_term_premium_pct
            + Dual::<5>::from_f64(10.0) * rd.joint_sdf_maximum_sharpe_ratio
            + rd.cross_market_timing_sharpe_uplift_pct;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd =
                (target(&evaluate_koijen_lustig_van_nieuwerburgh_bond_stock_cyclical_sdf(&mk(vp)))
                    - target(
                        &evaluate_koijen_lustig_van_nieuwerburgh_bond_stock_cyclical_sdf(&mk(vm)),
                    ))
                    / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }

    #[test]
    fn test_van_binsbergen_brandt_koijen_short_dividend_strip_sdf_ad_and_invariants() {
        let cfg = VanBinsbergenBrandtKoijenStripSdfConfig {
            index_spot: 1400.0,
            call_option_price: 92.0,
            put_option_price: 78.5,
            option_strike: 1400.0,
            risk_free_rate: 0.032,
            short_horizon_risk_premium: 0.095,
            long_horizon_risk_premium: 0.055,
            risk_premium_mean_reversion: 0.45,
            expected_dividend_growth: 0.022,
            strip_maturity: 1.5,
        };
        let r = evaluate_van_binsbergen_brandt_koijen_short_dividend_strip_sdf(&cfg);
        assert!(r.synthetic_dividend_strip_price > 40.0);
        assert!(r.strip_expected_excess_return_bps > 600.0);
        assert!(r.equity_term_structure_slope_bps < 0.0);
        assert!(r.implied_strip_yield_bps > 500.0);

        use ql_ad::Dual;
        let cfg_d = VanBinsbergenBrandtKoijenStripSdfConfig {
            index_spot: Dual::<5>::variable(1400.0, 0),
            call_option_price: Dual::<5>::variable(92.0, 1),
            put_option_price: Dual::<5>::variable(78.5, 2),
            option_strike: Dual::<5>::from_value(1400.0),
            risk_free_rate: Dual::<5>::from_value(0.032),
            short_horizon_risk_premium: Dual::<5>::variable(0.095, 3),
            long_horizon_risk_premium: Dual::<5>::variable(0.055, 4),
            risk_premium_mean_reversion: Dual::<5>::from_value(0.45),
            expected_dividend_growth: Dual::<5>::from_value(0.022),
            strip_maturity: Dual::<5>::from_value(1.5),
        };
        let rd = evaluate_van_binsbergen_brandt_koijen_short_dividend_strip_sdf(&cfg_d);
        assert!((rd.implied_strip_yield_bps.val - r.implied_strip_yield_bps).abs() < 1e-12);
        assert!(rd.implied_strip_yield_bps.d.iter().all(|v| v.abs() > 1e-6));
    }
}

#[cfg(test)]
mod evaluate_santos_veronesi_labor_income_share_sdf_tests {
    use super::*;

    #[test]
    fn test_santos_veronesi_labor_income_share_sdf_ad_and_invariants() {
        let cfg = SantosVeronesiLaborShareSdfConfig {
            labor_income_share: 0.82,
            steady_state_labor_share: 0.85,
            share_mean_reversion: 0.16,
            consumption_volatility: 0.022,
            share_volatility: 0.065,
            risk_aversion_gamma: 6.0,
            corr_consumption_dividend_share: 0.45,
        };
        let r = evaluate_santos_veronesi_labor_income_share_sdf(&cfg);
        assert!((r.dividend_consumption_share - 0.18).abs() < 1e-12);
        assert!(r.cash_flow_duration_multiplier > 0.8);
        assert!(r.conditional_equity_volatility_pct > 10.0);
        assert!(r.conditional_equity_premium_bps > 200.0);

        let cfg_high_w = SantosVeronesiLaborShareSdfConfig {
            labor_income_share: 0.88,
            ..cfg
        };
        let r_high_w = evaluate_santos_veronesi_labor_income_share_sdf(&cfg_high_w);
        assert!(r_high_w.conditional_equity_premium_bps != r.conditional_equity_premium_bps);

        use ql_ad::Dual;
        let cfg_d = SantosVeronesiLaborShareSdfConfig {
            labor_income_share: Dual::<5>::variable(0.82, 0),
            steady_state_labor_share: Dual::<5>::from_value(0.85),
            share_mean_reversion: Dual::<5>::variable(0.16, 1),
            consumption_volatility: Dual::<5>::variable(0.022, 2),
            share_volatility: Dual::<5>::variable(0.065, 3),
            risk_aversion_gamma: Dual::<5>::variable(6.0, 4),
            corr_consumption_dividend_share: Dual::<5>::from_value(0.45),
        };
        let rd = evaluate_santos_veronesi_labor_income_share_sdf(&cfg_d);
        assert!(
            (rd.conditional_equity_premium_bps.val - r.conditional_equity_premium_bps).abs()
                < 1e-12
        );
        assert!(
            rd.conditional_equity_premium_bps
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

#[cfg(test)]
mod evaluate_veronesi_bayesian_regime_learning_sdf_tests {
    use super::*;

    #[test]
    fn test_veronesi_bayesian_regime_learning_sdf_ad_and_invariants() {
        let cfg = VeronesiBayesianLearningSdfConfig {
            high_growth_posterior_prob: 0.78,
            high_state_growth_rate: 0.045,
            low_state_growth_rate: -0.010,
            dividend_signal_volatility: 0.035,
            regime_switching_intensity: 0.20,
            investor_risk_aversion: 4.5,
        };
        let r = evaluate_veronesi_bayesian_regime_learning_sdf(&cfg);
        assert!(r.filtered_expected_growth > 0.02);
        assert!(r.posterior_belief_volatility > 0.1);
        assert!(r.bad_news_in_good_times_amplification > 1.2);
        assert!(r.learning_induced_equity_premium_bps > 100.0);

        use ql_ad::Dual;
        let cfg_d = VeronesiBayesianLearningSdfConfig {
            high_growth_posterior_prob: Dual::<5>::variable(0.78, 0),
            high_state_growth_rate: Dual::<5>::variable(0.045, 1),
            low_state_growth_rate: Dual::<5>::from_value(-0.010),
            dividend_signal_volatility: Dual::<5>::variable(0.035, 2),
            regime_switching_intensity: Dual::<5>::variable(0.20, 3),
            investor_risk_aversion: Dual::<5>::variable(4.5, 4),
        };
        let rd = evaluate_veronesi_bayesian_regime_learning_sdf(&cfg_d);
        assert!(
            (rd.learning_induced_equity_premium_bps.val - r.learning_induced_equity_premium_bps)
                .abs()
                < 1e-12
        );
        assert!(
            rd.learning_induced_equity_premium_bps
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

#[cfg(test)]
mod evaluate_kogan_real_investment_irreversibility_production_sdf_tests {
    use super::*;

    #[test]
    fn test_kogan_real_investment_irreversibility_production_sdf_ad_and_invariants() {
        let cfg = KoganIrreversibleInvestmentSdfConfig {
            tobins_q_ratio: 1.05,
            upper_investment_trigger_q: 1.45,
            lower_irreversibility_boundary_q: 0.85,
            productivity_shock_volatility: 0.14,
            max_investment_capacity_rate: 0.18,
            risk_aversion_gamma: 4.5,
        };
        let r = evaluate_kogan_real_investment_irreversibility_production_sdf(&cfg);
        assert!(r.optimal_investment_rate > 0.02 && r.optimal_investment_rate < 0.18);
        assert!(r.boundary_volatility_amplification > 1.0);
        assert!(r.conditional_return_volatility_pct > 14.0);
        assert!(r.conditional_equity_premium_bps > 800.0);

        use ql_ad::Dual;
        let cfg_d = KoganIrreversibleInvestmentSdfConfig {
            tobins_q_ratio: Dual::<5>::variable(1.05, 0),
            upper_investment_trigger_q: Dual::<5>::variable(1.45, 1),
            lower_irreversibility_boundary_q: Dual::<5>::from_value(0.85),
            productivity_shock_volatility: Dual::<5>::variable(0.14, 2),
            max_investment_capacity_rate: Dual::<5>::variable(0.18, 3),
            risk_aversion_gamma: Dual::<5>::variable(4.5, 4),
        };
        let rd = evaluate_kogan_real_investment_irreversibility_production_sdf(&cfg_d);
        assert!(
            (rd.conditional_equity_premium_bps.val - r.conditional_equity_premium_bps).abs()
                < 1e-12
        );
        // The equity premium does not depend on the capacity-rate parameter
        // directly, so its corresponding AD lane is correctly zero.  Check
        // the four parameters that enter the premium while preserving that
        // structural zero.
        for &lane in &[0usize, 1, 2, 4] {
            assert!(rd.conditional_equity_premium_bps.d[lane].abs() > 1e-6);
        }
        assert!(rd.conditional_equity_premium_bps.d[3].abs() < 1e-12);
    }
}

#[cfg(test)]
mod evaluate_menzly_santos_veronesi_cash_flow_share_predictability_sdf_tests {
    use super::*;

    #[test]
    fn test_menzly_santos_veronesi_cash_flow_share_predictability_sdf_ad_and_invariants() {
        let cfg = MenzlySantosVeronesiSdfConfig {
            asset_cash_flow_share: 0.045,
            long_run_cash_flow_share: 0.055,
            share_mean_reversion_speed: 0.18,
            inverse_surplus_consumption_y: 6.5,
            consumption_growth_volatility: 0.024,
            cash_flow_consumption_beta: 1.4,
        };
        let r = evaluate_menzly_santos_veronesi_cash_flow_share_predictability_sdf(&cfg);
        assert!(r.equilibrium_price_dividend_ratio > 20.0);
        assert!(r.share_mean_reversion_multiplier > 1.0);
        assert!(r.conditional_sdf_beta > 1.5);
        assert!(r.conditional_expected_return_bps > 50.0);

        use ql_ad::Dual;
        let cfg_d = MenzlySantosVeronesiSdfConfig {
            asset_cash_flow_share: Dual::<5>::variable(0.045, 0),
            long_run_cash_flow_share: Dual::<5>::variable(0.055, 1),
            share_mean_reversion_speed: Dual::<5>::variable(0.18, 2),
            inverse_surplus_consumption_y: Dual::<5>::variable(6.5, 3),
            consumption_growth_volatility: Dual::<5>::variable(0.024, 4),
            cash_flow_consumption_beta: Dual::<5>::from_value(1.4),
        };
        let rd = evaluate_menzly_santos_veronesi_cash_flow_share_predictability_sdf(&cfg_d);
        assert!(
            (rd.conditional_expected_return_bps.val - r.conditional_expected_return_bps).abs()
                < 1e-12
        );
        assert!(
            rd.conditional_expected_return_bps
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

#[cfg(test)]
mod evaluate_boldrin_christiano_fisher_habit_multisector_production_sdf_tests {
    use super::*;

    #[test]
    fn test_boldrin_christiano_fisher_habit_multisector_production_sdf_ad_and_invariants() {
        let cfg = BoldrinChristianoFisherHabitConfig {
            habit_persistence_b: 0.78,
            intersectoral_immobility: 1.40,
            productivity_shock_volatility: 0.032,
            consumption_growth_rate: 0.018,
            time_discount_factor: 0.985,
        };
        let r = evaluate_boldrin_christiano_fisher_habit_multisector_production_sdf(&cfg);
        assert!(r.effective_habit_curvature > 5.0);
        assert!(r.tobin_q_volatility > 0.015);
        assert!(r.production_equity_risk_premium_bps > 50.0);

        use ql_ad::Dual;
        let cfg_d = BoldrinChristianoFisherHabitConfig {
            habit_persistence_b: Dual::<5>::variable(0.78, 0),
            intersectoral_immobility: Dual::<5>::variable(1.40, 1),
            productivity_shock_volatility: Dual::<5>::variable(0.032, 2),
            consumption_growth_rate: Dual::<5>::variable(0.018, 3),
            time_discount_factor: Dual::<5>::variable(0.985, 4),
        };
        let rd = evaluate_boldrin_christiano_fisher_habit_multisector_production_sdf(&cfg_d);
        assert!(
            (rd.production_equity_risk_premium_bps.val - r.production_equity_risk_premium_bps)
                .abs()
                < 1e-12
        );
        assert!(
            rd.production_equity_risk_premium_bps
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

#[cfg(test)]
mod evaluate_guvenen_limited_stock_market_participation_sdf_tests {
    use super::*;

    #[test]
    fn test_guvenen_limited_stock_market_participation_sdf_ad_and_invariants() {
        let cfg = GuvenenLimitedParticipationConfig {
            stockholder_consumption_share: 0.32,
            stockholder_eis: 0.50,
            non_stockholder_eis: 0.12,
            stockholder_risk_aversion: 6.0,
            aggregate_output_volatility: 0.022,
        };
        let r = evaluate_guvenen_limited_stock_market_participation_sdf(&cfg);
        assert!(r.stockholder_consumption_volatility > cfg.aggregate_output_volatility * 2.0);
        assert!(r.stockholder_sdf_volatility > 0.30);
        assert!(r.limited_participation_equity_premium_bps > 200.0);

        use ql_ad::Dual;
        let cfg_d = GuvenenLimitedParticipationConfig {
            stockholder_consumption_share: Dual::<5>::variable(0.32, 0),
            stockholder_eis: Dual::<5>::variable(0.50, 1),
            non_stockholder_eis: Dual::<5>::variable(0.12, 2),
            stockholder_risk_aversion: Dual::<5>::variable(6.0, 3),
            aggregate_output_volatility: Dual::<5>::variable(0.022, 4),
        };
        let rd = evaluate_guvenen_limited_stock_market_participation_sdf(&cfg_d);
        assert!(
            (rd.limited_participation_equity_premium_bps.val
                - r.limited_participation_equity_premium_bps)
                .abs()
                < 1e-12
        );
        assert!(
            rd.limited_participation_equity_premium_bps
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

#[cfg(test)]
mod evaluate_jermann_quadrini_financial_shocks_enforcement_sdf_tests {
    use super::*;

    #[test]
    fn test_jermann_quadrini_financial_shocks_enforcement_sdf_ad_and_invariants() {
        let cfg = JermannQuadriniFinancialShocksConfig {
            enforcement_capacity_xi: 0.42,
            equity_payout_adjustment_cost: 1.85,
            tfp_shock_volatility: 0.018,
            financial_shock_volatility: 0.045,
            risk_aversion_gamma: 8.5,
        };
        let r = evaluate_jermann_quadrini_financial_shocks_enforcement_sdf(&cfg);
        assert!(r.enforcement_shadow_multiplier > 0.30);
        assert!(r.financial_labor_wedge > 0.20 && r.financial_labor_wedge < 0.80);
        assert!(r.amplified_equity_volatility > 0.15);
        assert!(r.financial_shock_equity_premium_bps > 25.0);

        use ql_ad::Dual;
        let cfg_d = JermannQuadriniFinancialShocksConfig {
            enforcement_capacity_xi: Dual::<5>::variable(0.42, 0),
            equity_payout_adjustment_cost: Dual::<5>::variable(1.85, 1),
            tfp_shock_volatility: Dual::<5>::variable(0.018, 2),
            financial_shock_volatility: Dual::<5>::variable(0.045, 3),
            risk_aversion_gamma: Dual::<5>::variable(8.5, 4),
        };
        let rd = evaluate_jermann_quadrini_financial_shocks_enforcement_sdf(&cfg_d);
        assert!(
            (rd.financial_shock_equity_premium_bps.val - r.financial_shock_equity_premium_bps)
                .abs()
                < 1e-12
        );
        assert!(
            rd.financial_shock_equity_premium_bps
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

#[cfg(test)]
mod evaluate_bekaert_engstrom_xing_uncertainty_risk_aversion_sdf_tests {
    use super::*;

    #[test]
    fn test_bekaert_engstrom_xing_uncertainty_risk_aversion_sdf_ad_and_invariants() {
        let cfg = BekaertEngstromXingUncertaintyConfig {
            macro_uncertainty_variance: 0.0004,
            local_risk_aversion_q: 3.8,
            uncertainty_persistence: 0.92,
            risk_aversion_persistence: 0.88,
            dividend_leverage_phi: 3.2,
        };
        let r = evaluate_bekaert_engstrom_xing_uncertainty_risk_aversion_sdf(&cfg);
        assert!(r.uncertainty_equity_premium_bps > 100.0);
        assert!(r.risk_aversion_equity_premium_bps > 50.0);
        assert!(r.equilibrium_log_price_dividend > 2.0);
        assert!(r.conditional_equity_volatility > 0.05);

        use ql_ad::Dual;
        let cfg_d = BekaertEngstromXingUncertaintyConfig {
            macro_uncertainty_variance: Dual::<5>::variable(0.0004, 0),
            local_risk_aversion_q: Dual::<5>::variable(3.8, 1),
            uncertainty_persistence: Dual::<5>::variable(0.92, 2),
            risk_aversion_persistence: Dual::<5>::variable(0.88, 3),
            dividend_leverage_phi: Dual::<5>::variable(3.2, 4),
        };
        let rd = evaluate_bekaert_engstrom_xing_uncertainty_risk_aversion_sdf(&cfg_d);
        assert!(
            (rd.uncertainty_equity_premium_bps.val - r.uncertainty_equity_premium_bps).abs()
                < 1e-12
        );
        assert!(
            rd.uncertainty_equity_premium_bps
                .d
                .iter()
                .take(3)
                .all(|v| v.abs() > 1e-6)
        );
    }
}

#[cfg(test)]
mod evaluate_krusell_smith_wealth_heterogeneity_precautionary_sdf_tests {
    use super::*;

    #[test]
    fn test_krusell_smith_wealth_heterogeneity_precautionary_sdf_ad_and_invariants() {
        let cfg = KrusellSmithHeterogeneityConfig {
            aggregate_capital_output_ratio: 3.10,
            constrained_household_share: 0.22,
            idiosyncratic_income_volatility: 0.14,
            aggregate_tfp_volatility: 0.018,
            risk_aversion_gamma: 4.5,
        };
        let r = evaluate_krusell_smith_wealth_heterogeneity_precautionary_sdf(&cfg);
        assert!(r.precautionary_rate_depression_bps > 20.0);
        assert!(r.equilibrium_real_rate_bps > 100.0 && r.equilibrium_real_rate_bps < 400.0);
        assert!(r.mpc_heterogeneity_multiplier > 1.2);
        assert!(r.heterogeneous_wealth_equity_premium_bps > 10.0);

        use ql_ad::Dual;
        let cfg_d = KrusellSmithHeterogeneityConfig {
            aggregate_capital_output_ratio: Dual::<5>::variable(3.10, 0),
            constrained_household_share: Dual::<5>::variable(0.22, 1),
            idiosyncratic_income_volatility: Dual::<5>::variable(0.14, 2),
            aggregate_tfp_volatility: Dual::<5>::variable(0.018, 3),
            risk_aversion_gamma: Dual::<5>::variable(4.5, 4),
        };
        let rd = evaluate_krusell_smith_wealth_heterogeneity_precautionary_sdf(&cfg_d);
        assert!((rd.equilibrium_real_rate_bps.val - r.equilibrium_real_rate_bps).abs() < 1e-12);
        assert!(
            rd.heterogeneous_wealth_equity_premium_bps
                .d
                .iter()
                .skip(1)
                .all(|v| v.abs() > 1e-6)
        );
    }
}

#[cfg(test)]
mod carlson_fisher_giammarino_leverage_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn carlson_fisher_giammarino_leverage_invariants_and_ad_parity() {
        let x0 = [0.85_f64, 0.34, 0.24, 1.85, 0.062];
        let mk = |v: [f64; 5]| CarlsonFisherGiammarinoLeverageConfig {
            unlevered_asset_beta: v[0],
            operating_fixed_cost_ratio: v[1],
            growth_option_value_share: v[2],
            growth_option_elasticity: v[3],
            aggregate_market_risk_premium: v[4],
        };
        let base = evaluate_carlson_fisher_giammarino_operating_leverage_growth_option_sdf(&mk(x0));
        assert!(base.operating_levered_aip_beta > x0[0]);
        assert!(base.conditional_equity_beta > x0[0]);
        assert!(base.expected_equity_risk_premium > 0.0);

        let mut hi_op_lev = x0;
        hi_op_lev[1] = 0.52;
        let r_val =
            evaluate_carlson_fisher_giammarino_operating_leverage_growth_option_sdf(&mk(hi_op_lev));
        assert!(r_val.implied_book_to_market_ratio > base.implied_book_to_market_ratio);
        assert!(r_val.expected_equity_risk_premium > base.expected_equity_risk_premium);

        let dual_cfg = CarlsonFisherGiammarinoLeverageConfig {
            unlevered_asset_beta: Dual::<5>::variable(x0[0], 0),
            operating_fixed_cost_ratio: Dual::<5>::variable(x0[1], 1),
            growth_option_value_share: Dual::<5>::variable(x0[2], 2),
            growth_option_elasticity: Dual::<5>::variable(x0[3], 3),
            aggregate_market_risk_premium: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_carlson_fisher_giammarino_operating_leverage_growth_option_sdf(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp =
                evaluate_carlson_fisher_giammarino_operating_leverage_growth_option_sdf(&mk(xp))
                    .expected_equity_risk_premium;
            let ym =
                evaluate_carlson_fisher_giammarino_operating_leverage_growth_option_sdf(&mk(xm))
                    .expected_equity_risk_premium;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.expected_equity_risk_premium.d[i].abs() > 1e-9);
            assert!((ad.expected_equity_risk_premium.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod yogo_nonseparable_durable_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn yogo_nonseparable_durable_sdf_invariants_and_ad_parity() {
        let x0 = [0.0022_f64, 0.0038, 0.028, 18.0, 0.78];
        let mk = |v: [f64; 5]| YogoNonseparableDurableConfig {
            nondurable_consumption_cov: v[0],
            durable_consumption_cov: v[1],
            wealth_portfolio_cov: v[2],
            risk_aversion_gamma: v[3],
            durable_nondurable_complementarity: v[4],
        };
        let base = evaluate_yogo_nonseparable_durable_consumption_sdf(&mk(x0));
        assert!(base.nondurable_consumption_premium > 0.0);
        assert!(base.durable_nonseparability_premium > 0.0);
        assert!(base.total_durable_sdf_excess_return > 0.05);

        let mut hi_dur = x0;
        hi_dur[1] = 0.0055;
        let r_dur = evaluate_yogo_nonseparable_durable_consumption_sdf(&mk(hi_dur));
        assert!(r_dur.total_durable_sdf_excess_return > base.total_durable_sdf_excess_return);

        let dual_cfg = YogoNonseparableDurableConfig {
            nondurable_consumption_cov: Dual::<5>::variable(x0[0], 0),
            durable_consumption_cov: Dual::<5>::variable(x0[1], 1),
            wealth_portfolio_cov: Dual::<5>::variable(x0[2], 2),
            risk_aversion_gamma: Dual::<5>::variable(x0[3], 3),
            durable_nondurable_complementarity: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_yogo_nonseparable_durable_consumption_sdf(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_yogo_nonseparable_durable_consumption_sdf(&mk(xp))
                .total_durable_sdf_excess_return;
            let ym = evaluate_yogo_nonseparable_durable_consumption_sdf(&mk(xm))
                .total_durable_sdf_excess_return;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.total_durable_sdf_excess_return.d[i].abs() > 1e-9);
            assert!((ad.total_durable_sdf_excess_return.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod pastor_veronesi_technological_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn pastor_veronesi_technological_sdf_invariants_and_ad_parity() {
        let x0 = [0.032_f64, 0.018, 0.42, 4.0, 0.15];
        let mk = |v: [f64; 5]| PastorVeronesiTechnologicalConfig {
            posterior_productivity_mean: v[0],
            learning_uncertainty_variance: v[1],
            economy_adoption_share: v[2],
            risk_aversion_gamma: v[3],
            fundamental_volatility: v[4],
        };
        let base = evaluate_pastor_veronesi_technological_revolution_adoption_sdf(&mk(x0));
        assert!(base.new_economy_market_to_book > 1.0);
        assert!(base.adoption_systematic_beta > 1.0);
        assert!(base.adoption_equilibrium_risk_premium_bps > 100.0);

        let mut full_adopt = x0;
        full_adopt[2] = 0.85;
        let r_ad = evaluate_pastor_veronesi_technological_revolution_adoption_sdf(&mk(full_adopt));
        assert!(r_ad.adoption_systematic_beta > base.adoption_systematic_beta);
        assert!(r_ad.new_economy_market_to_book < base.new_economy_market_to_book);

        let dual_cfg = PastorVeronesiTechnologicalConfig {
            posterior_productivity_mean: Dual::<5>::variable(x0[0], 0),
            learning_uncertainty_variance: Dual::<5>::variable(x0[1], 1),
            economy_adoption_share: Dual::<5>::variable(x0[2], 2),
            risk_aversion_gamma: Dual::<5>::variable(x0[3], 3),
            fundamental_volatility: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_pastor_veronesi_technological_revolution_adoption_sdf(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_pastor_veronesi_technological_revolution_adoption_sdf(&mk(xp))
                .adoption_equilibrium_risk_premium_bps
                + evaluate_pastor_veronesi_technological_revolution_adoption_sdf(&mk(xp))
                    .new_economy_market_to_book
                    * 100.0;
            let ym = evaluate_pastor_veronesi_technological_revolution_adoption_sdf(&mk(xm))
                .adoption_equilibrium_risk_premium_bps
                + evaluate_pastor_veronesi_technological_revolution_adoption_sdf(&mk(xm))
                    .new_economy_market_to_book
                    * 100.0;
            let fd = (yp - ym) / (2.0 * h);
            let ad_val = ad.adoption_equilibrium_risk_premium_bps.d[i]
                + ad.new_economy_market_to_book.d[i] * 100.0;
            assert!(ad_val.abs() > 1e-9);
            assert!((ad_val - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod kogan_papanikolaou_stoffman_tech_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kogan_papanikolaou_stoffman_tech_sdf_invariants_and_ad_parity() {
        let x0 = [0.18_f64, 0.26, 0.62, 6.5, 0.032];
        let mk = |v: [f64; 5]| KoganPapanikolaouStoffmanTechConfig {
            frontier_innovation_arrival_rate: v[0],
            incumbent_displacement_share: v[1],
            firm_growth_option_share: v[2],
            stockholder_risk_aversion: v[3],
            aggregate_output_volatility: v[4],
        };
        let base =
            evaluate_kogan_papanikolaou_stoffman_technological_innovation_inequality_sdf(&mk(x0));
        assert!(base.negative_innovation_risk_price < 0.0);
        assert!(base.value_minus_growth_displacement_bps > 50.0);
        assert!(base.implied_sdf_volatility > 0.20);

        let mut value_firm = x0;
        value_firm[2] = 0.20;
        let r_val = evaluate_kogan_papanikolaou_stoffman_technological_innovation_inequality_sdf(
            &mk(value_firm),
        );
        assert!(r_val.firm_equilibrium_risk_premium_bps > base.firm_equilibrium_risk_premium_bps);

        let dual_cfg = KoganPapanikolaouStoffmanTechConfig {
            frontier_innovation_arrival_rate: Dual::<5>::variable(x0[0], 0),
            incumbent_displacement_share: Dual::<5>::variable(x0[1], 1),
            firm_growth_option_share: Dual::<5>::variable(x0[2], 2),
            stockholder_risk_aversion: Dual::<5>::variable(x0[3], 3),
            aggregate_output_volatility: Dual::<5>::variable(x0[4], 4),
        };
        let ad =
            evaluate_kogan_papanikolaou_stoffman_technological_innovation_inequality_sdf(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_kogan_papanikolaou_stoffman_technological_innovation_inequality_sdf(
                &mk(xp),
            )
            .firm_equilibrium_risk_premium_bps;
            let ym = evaluate_kogan_papanikolaou_stoffman_technological_innovation_inequality_sdf(
                &mk(xm),
            )
            .firm_equilibrium_risk_premium_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.firm_equilibrium_risk_premium_bps.d[i].abs() > 1e-9);
            assert!((ad.firm_equilibrium_risk_premium_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod bansal_kiku_yaron_lrr_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bansal_kiku_yaron_lrr_sdf_invariants_and_ad_parity() {
        let x0 = [0.975_f64, 0.988, 7.5, 1.5, 3.2];
        let mk = |v: [f64; 5]| BansalKikuYaronLrrConfig {
            expected_growth_persistence_rho: v[0],
            stochastic_volatility_persistence_nu: v[1],
            risk_aversion_gamma: v[2],
            intertemporal_substitution_psi: v[3],
            dividend_leverage_phi: v[4],
        };
        let base = evaluate_bansal_kiku_yaron_cash_flow_volatility_lrr_sdf(&mk(x0));
        assert!(base.wealth_consumption_growth_loading > 1.0);
        assert!(base.long_run_growth_premium_bps > 100.0);
        assert!(base.volatility_of_consumption_premium_bps > 50.0);

        let mut hi_gam = x0;
        hi_gam[2] = 10.0;
        let r_gam = evaluate_bansal_kiku_yaron_cash_flow_volatility_lrr_sdf(&mk(hi_gam));
        assert!(r_gam.total_lrr_equity_premium_bps > base.total_lrr_equity_premium_bps);

        let dual_cfg = BansalKikuYaronLrrConfig {
            expected_growth_persistence_rho: Dual::<5>::variable(x0[0], 0),
            stochastic_volatility_persistence_nu: Dual::<5>::variable(x0[1], 1),
            risk_aversion_gamma: Dual::<5>::variable(x0[2], 2),
            intertemporal_substitution_psi: Dual::<5>::variable(x0[3], 3),
            dividend_leverage_phi: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_bansal_kiku_yaron_cash_flow_volatility_lrr_sdf(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_bansal_kiku_yaron_cash_flow_volatility_lrr_sdf(&mk(xp))
                .total_lrr_equity_premium_bps;
            let ym = evaluate_bansal_kiku_yaron_cash_flow_volatility_lrr_sdf(&mk(xm))
                .total_lrr_equity_premium_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.total_lrr_equity_premium_bps.d[i].abs() > 1e-9);
            assert!((ad.total_lrr_equity_premium_bps.d[i] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod ai_information_quality_lrr_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ai_information_quality_lrr_invariants_and_ad_parity() {
        let x0 = [0.14_f64, 0.016, 1.85, 8.0, 1.5];
        let mk = |v: [f64; 5]| AiInformationQualityLrrConfig {
            growth_mean_reversion_kappa: v[0],
            latent_growth_volatility: v[1],
            signal_information_precision: v[2],
            risk_aversion_gamma: v[3],
            intertemporal_substitution_psi: v[4],
        };
        let base = evaluate_ai_information_quality_long_run_risk_sdf(&mk(x0));
        assert!(base.kalman_posterior_growth_variance > 0.0);
        assert!(base.information_uncertainty_premium_bps > 0.0);
        assert!(base.ai_equilibrium_equity_premium_bps > base.information_uncertainty_premium_bps);

        let mut noisy = x0;
        noisy[2] = 0.85;
        let r_noisy = evaluate_ai_information_quality_long_run_risk_sdf(&mk(noisy));
        assert!(r_noisy.kalman_posterior_growth_variance > base.kalman_posterior_growth_variance);
        assert!(r_noisy.ai_equilibrium_equity_premium_bps > base.ai_equilibrium_equity_premium_bps);

        let dual_cfg = AiInformationQualityLrrConfig {
            growth_mean_reversion_kappa: Dual::<5>::variable(x0[0], 0),
            latent_growth_volatility: Dual::<5>::variable(x0[1], 1),
            signal_information_precision: Dual::<5>::variable(x0[2], 2),
            risk_aversion_gamma: Dual::<5>::variable(x0[3], 3),
            intertemporal_substitution_psi: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_ai_information_quality_long_run_risk_sdf(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_ai_information_quality_long_run_risk_sdf(&mk(xp))
                .ai_equilibrium_equity_premium_bps;
            let ym = evaluate_ai_information_quality_long_run_risk_sdf(&mk(xm))
                .ai_equilibrium_equity_premium_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.ai_equilibrium_equity_premium_bps.d[i].abs() > 1e-9);
            assert!((ad.ai_equilibrium_equity_premium_bps.d[i] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod hall_capital_accumulation_intangible_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn hall_capital_accumulation_intangible_invariants_and_ad_parity() {
        let x0 = [0.045_f64, 8.5, 0.58, 0.15, 0.35];
        let mk = |v: [f64; 5]| HallCapitalAccumulationIntangibleConfig {
            net_physical_investment_rate: v[0],
            physical_adjustment_cost_alpha: v[1],
            intangible_capital_ratio: v[2],
            intangible_obsolescence_rate: v[3],
            sdf_pricing_kernel_volatility: v[4],
        };
        let base = evaluate_hall_capital_accumulation_intangible_tobin_q_sdf(&mk(x0));
        assert!(base.physical_marginal_tobin_q > 1.0);
        assert!(base.intangible_augmented_average_q > base.physical_marginal_tobin_q);
        assert!(base.intangible_market_value_share > 0.3);

        let mut hi_int = x0;
        hi_int[2] = 0.90;
        let r_int = evaluate_hall_capital_accumulation_intangible_tobin_q_sdf(&mk(hi_int));
        assert!(r_int.intangible_augmented_average_q > base.intangible_augmented_average_q);

        let dual_cfg = HallCapitalAccumulationIntangibleConfig {
            net_physical_investment_rate: Dual::<5>::variable(x0[0], 0),
            physical_adjustment_cost_alpha: Dual::<5>::variable(x0[1], 1),
            intangible_capital_ratio: Dual::<5>::variable(x0[2], 2),
            intangible_obsolescence_rate: Dual::<5>::variable(x0[3], 3),
            sdf_pricing_kernel_volatility: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_hall_capital_accumulation_intangible_tobin_q_sdf(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_hall_capital_accumulation_intangible_tobin_q_sdf(&mk(xp))
                .hall_equilibrium_equity_premium_bps;
            let ym = evaluate_hall_capital_accumulation_intangible_tobin_q_sdf(&mk(xm))
                .hall_equilibrium_equity_premium_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.hall_equilibrium_equity_premium_bps.d[i].abs() > 1e-9);
            assert!((ad.hall_equilibrium_equity_premium_bps.d[i] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod storesletten_telmer_yaron_olg_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn storesletten_telmer_yaron_olg_invariants_and_ad_parity() {
        let x0 = [0.022_f64, 0.12, 0.21, 0.94, 7.5];
        let mk = |v: [f64; 5]| StoreslettenTelmerYaronOlgConfig {
            aggregate_consumption_volatility: v[0],
            expansion_idiosyncratic_volatility: v[1],
            recession_idiosyncratic_volatility: v[2],
            income_shock_persistence_rho: v[3],
            risk_aversion_gamma: v[4],
        };
        let base =
            evaluate_storesletten_telmer_yaron_countercyclical_idiosyncratic_olg_sdf(&mk(x0));
        assert!(base.countercyclical_idiosyncratic_variance_wedge > 0.0);
        assert!(
            base.olg_idiosyncratic_risk_amplification_bps > base.representative_agent_premium_bps
        );
        assert!(base.sty_equilibrium_equity_premium_bps > 200.0);

        let mut hi_rec = x0;
        hi_rec[2] = 0.26;
        let r_rc =
            evaluate_storesletten_telmer_yaron_countercyclical_idiosyncratic_olg_sdf(&mk(hi_rec));
        assert!(r_rc.sty_equilibrium_equity_premium_bps > base.sty_equilibrium_equity_premium_bps);

        let dual_cfg = StoreslettenTelmerYaronOlgConfig {
            aggregate_consumption_volatility: Dual::<5>::variable(x0[0], 0),
            expansion_idiosyncratic_volatility: Dual::<5>::variable(x0[1], 1),
            recession_idiosyncratic_volatility: Dual::<5>::variable(x0[2], 2),
            income_shock_persistence_rho: Dual::<5>::variable(x0[3], 3),
            risk_aversion_gamma: Dual::<5>::variable(x0[4], 4),
        };
        let ad =
            evaluate_storesletten_telmer_yaron_countercyclical_idiosyncratic_olg_sdf(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp =
                evaluate_storesletten_telmer_yaron_countercyclical_idiosyncratic_olg_sdf(&mk(xp))
                    .sty_equilibrium_equity_premium_bps;
            let ym =
                evaluate_storesletten_telmer_yaron_countercyclical_idiosyncratic_olg_sdf(&mk(xm))
                    .sty_equilibrium_equity_premium_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.sty_equilibrium_equity_premium_bps.d[i].abs() > 1e-9);
            assert!((ad.sty_equilibrium_equity_premium_bps.d[i] - fd).abs() < 1e-2);
        }
    }
}

#[cfg(test)]
mod mankiw_zeldes_stockholder_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn mankiw_zeldes_stockholder_invariants_and_ad_parity() {
        let x0 = [0.018_f64, 1.85, 0.68, 0.17, 9.5];
        let mk = |v: [f64; 5]| MankiwZeldesStockholderConfig {
            aggregate_consumption_volatility: v[0],
            stockholder_volatility_multiplier: v[1],
            stockholder_return_correlation: v[2],
            equity_market_volatility: v[3],
            stockholder_risk_aversion: v[4],
        };
        let base = evaluate_mankiw_zeldes_stockholder_consumption_segmentation_sdf(&mk(x0));
        assert!(base.segmentation_amplification_ratio > 3.0);
        assert!(base.mankiw_zeldes_equity_premium_bps > base.aggregate_ccapm_equity_premium_bps);

        let mut hi_mult = x0;
        hi_mult[1] = 2.25;
        let r_m = evaluate_mankiw_zeldes_stockholder_consumption_segmentation_sdf(&mk(hi_mult));
        assert!(r_m.mankiw_zeldes_equity_premium_bps > base.mankiw_zeldes_equity_premium_bps);

        let dual_cfg = MankiwZeldesStockholderConfig {
            aggregate_consumption_volatility: Dual::<5>::variable(x0[0], 0),
            stockholder_volatility_multiplier: Dual::<5>::variable(x0[1], 1),
            stockholder_return_correlation: Dual::<5>::variable(x0[2], 2),
            equity_market_volatility: Dual::<5>::variable(x0[3], 3),
            stockholder_risk_aversion: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_mankiw_zeldes_stockholder_consumption_segmentation_sdf(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_mankiw_zeldes_stockholder_consumption_segmentation_sdf(&mk(xp))
                .mankiw_zeldes_equity_premium_bps;
            let ym = evaluate_mankiw_zeldes_stockholder_consumption_segmentation_sdf(&mk(xm))
                .mankiw_zeldes_equity_premium_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.mankiw_zeldes_equity_premium_bps.d[i].abs() > 1e-9);
            assert!((ad.mankiw_zeldes_equity_premium_bps.d[i] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod campbell_mankiw_rule_of_thumb_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn campbell_mankiw_rule_of_thumb_invariants_and_ad_parity() {
        let x0 = [0.48_f64, 0.022, 0.45, 0.026, 6.5];
        let mk = |v: [f64; 5]| CampbellMankiwRuleOfThumbConfig {
            rule_of_thumb_income_share_lambda: v[0],
            expected_income_growth: v[1],
            optimizer_intertemporal_elasticity: v[2],
            disposable_income_volatility: v[3],
            optimizer_risk_aversion_gamma: v[4],
        };
        let base = evaluate_campbell_mankiw_rule_of_thumb_consumption_sdf(&mk(x0));
        assert!(base.optimizer_consumption_volatility > x0[3]);
        assert!(base.campbell_mankiw_equity_premium_bps > 0.0);

        let mut hi_lam = x0;
        hi_lam[0] = 0.62;
        let r_lam = evaluate_campbell_mankiw_rule_of_thumb_consumption_sdf(&mk(hi_lam));
        assert!(r_lam.campbell_mankiw_equity_premium_bps > base.campbell_mankiw_equity_premium_bps);

        let dual_cfg = CampbellMankiwRuleOfThumbConfig {
            rule_of_thumb_income_share_lambda: Dual::<5>::variable(x0[0], 0),
            expected_income_growth: Dual::<5>::variable(x0[1], 1),
            optimizer_intertemporal_elasticity: Dual::<5>::variable(x0[2], 2),
            disposable_income_volatility: Dual::<5>::variable(x0[3], 3),
            optimizer_risk_aversion_gamma: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_campbell_mankiw_rule_of_thumb_consumption_sdf(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_campbell_mankiw_rule_of_thumb_consumption_sdf(&mk(xp))
                .campbell_mankiw_equity_premium_bps;
            let ym = evaluate_campbell_mankiw_rule_of_thumb_consumption_sdf(&mk(xm))
                .campbell_mankiw_equity_premium_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.campbell_mankiw_equity_premium_bps.d[i] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod abel_catching_up_with_the_joneses_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn abel_catching_up_with_the_joneses_invariants_and_ad_parity() {
        let x0 = [6.0_f64, 0.85, 0.018, 0.024, 0.985];
        let mk = |v: [f64; 5]| AbelCatchingUpWithTheJonesesConfig {
            relative_risk_aversion_alpha: v[0],
            external_habit_benchmark_gamma: v[1],
            mean_consumption_growth: v[2],
            consumption_growth_volatility: v[3],
            subjective_discount_beta: v[4],
        };
        let base = evaluate_abel_catching_up_with_the_joneses_habit_sdf(&mk(x0));
        assert!(base.catching_up_habit_rate_wedge_bps > 0.0);
        assert!(base.risk_free_rate_volatility_bps > 0.0);
        assert!(base.abel_habit_equity_premium_bps > 0.0);

        let mut hi_gam = x0;
        hi_gam[1] = 0.98;
        let r_gam = evaluate_abel_catching_up_with_the_joneses_habit_sdf(&mk(hi_gam));
        assert!(r_gam.expected_risk_free_rate_bps < base.expected_risk_free_rate_bps);
        assert!(r_gam.catching_up_habit_rate_wedge_bps > base.catching_up_habit_rate_wedge_bps);

        let dual_cfg = AbelCatchingUpWithTheJonesesConfig {
            relative_risk_aversion_alpha: Dual::<5>::variable(x0[0], 0),
            external_habit_benchmark_gamma: Dual::<5>::variable(x0[1], 1),
            mean_consumption_growth: Dual::<5>::variable(x0[2], 2),
            consumption_growth_volatility: Dual::<5>::variable(x0[3], 3),
            subjective_discount_beta: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_abel_catching_up_with_the_joneses_habit_sdf(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_abel_catching_up_with_the_joneses_habit_sdf(&mk(xp))
                .expected_risk_free_rate_bps;
            let ym = evaluate_abel_catching_up_with_the_joneses_habit_sdf(&mk(xm))
                .expected_risk_free_rate_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.expected_risk_free_rate_bps.d[i] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod gali_keeping_up_with_the_joneses_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gali_keeping_up_with_the_joneses_invariants_and_ad_parity() {
        let x0 = [5.5_f64, 0.45, 0.019, 0.022, 0.14];
        let mk = |v: [f64; 5]| GaliKeepingUpWithTheJonesesConfig {
            individual_risk_aversion_sigma: v[0],
            consumption_externality_gamma: v[1],
            mean_consumption_growth: v[2],
            consumption_growth_volatility: v[3],
            equity_dividend_volatility: v[4],
        };
        let base = evaluate_gali_keeping_up_with_the_joneses_consumption_externalities_sdf(&mk(x0));
        assert!(base.social_effective_risk_aversion < x0[0]);
        assert!(base.externality_risk_free_compression_bps > 0.0);
        assert!(base.gali_externality_equity_premium_bps > 0.0);

        let mut jealousy = x0;
        jealousy[1] = -0.35;
        let r_j =
            evaluate_gali_keeping_up_with_the_joneses_consumption_externalities_sdf(&mk(jealousy));
        assert!(r_j.gali_externality_equity_premium_bps > base.gali_externality_equity_premium_bps);

        let dual_cfg = GaliKeepingUpWithTheJonesesConfig {
            individual_risk_aversion_sigma: Dual::<5>::variable(x0[0], 0),
            consumption_externality_gamma: Dual::<5>::variable(x0[1], 1),
            mean_consumption_growth: Dual::<5>::variable(x0[2], 2),
            consumption_growth_volatility: Dual::<5>::variable(x0[3], 3),
            equity_dividend_volatility: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_gali_keeping_up_with_the_joneses_consumption_externalities_sdf(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp =
                evaluate_gali_keeping_up_with_the_joneses_consumption_externalities_sdf(&mk(xp))
                    .equilibrium_risk_free_rate_bps;
            let ym =
                evaluate_gali_keeping_up_with_the_joneses_consumption_externalities_sdf(&mk(xm))
                    .equilibrium_risk_free_rate_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.equilibrium_risk_free_rate_bps.d[i] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod cecchetti_lam_mark_markov_switching_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn cecchetti_lam_mark_markov_switching_invariants_and_ad_parity() {
        let x0 = [0.028_f64, -0.035, 0.92, 0.68, 4.2];
        let mk = |v: [f64; 5]| CecchettiLamMarkMarkovSwitchingConfig {
            expansion_growth_rate: v[0],
            contraction_growth_rate: v[1],
            expansion_persistence_prob: v[2],
            contraction_persistence_prob: v[3],
            relative_risk_aversion_gamma: v[4],
        };
        let base = evaluate_cecchetti_lam_mark_markov_switching_dividend_sdf(&mk(x0));
        assert!(base.expansion_price_dividend_ratio > 0.0);
        assert!(base.contraction_price_dividend_ratio > 0.0);
        assert!(base.equilibrium_return_autocorrelation < 0.0);
        assert!(base.markov_regime_equity_premium_bps > 0.0);

        let mut hi_gam = x0;
        hi_gam[4] = 6.0;
        let r_gam = evaluate_cecchetti_lam_mark_markov_switching_dividend_sdf(&mk(hi_gam));
        assert!(r_gam.markov_regime_equity_premium_bps > base.markov_regime_equity_premium_bps);

        let dual_cfg = CecchettiLamMarkMarkovSwitchingConfig {
            expansion_growth_rate: Dual::<5>::variable(x0[0], 0),
            contraction_growth_rate: Dual::<5>::variable(x0[1], 1),
            expansion_persistence_prob: Dual::<5>::variable(x0[2], 2),
            contraction_persistence_prob: Dual::<5>::variable(x0[3], 3),
            relative_risk_aversion_gamma: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_cecchetti_lam_mark_markov_switching_dividend_sdf(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_cecchetti_lam_mark_markov_switching_dividend_sdf(&mk(xp))
                .markov_regime_equity_premium_bps;
            let ym = evaluate_cecchetti_lam_mark_markov_switching_dividend_sdf(&mk(xm))
                .markov_regime_equity_premium_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.markov_regime_equity_premium_bps.d[i] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod backus_routledge_zin_exotic_preferences_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn backus_routledge_zin_exotic_preferences_invariants_and_ad_parity() {
        let x0 = [4.0_f64, 16.0, 0.020, 0.015, 0.75];
        let mk = |v: [f64; 5]| BackusRoutledgeZinExoticPreferencesConfig {
            risk_aversion_alpha: v[0],
            ambiguity_aversion_theta: v[1],
            known_consumption_shock_vol: v[2],
            ambiguous_state_volatility: v[3],
            inverse_eis_rho: v[4],
        };
        let base = evaluate_backus_routledge_zin_exotic_preferences_ambiguity_sdf(&mk(x0));
        assert!(base.pricing_kernel_entropy_sharpe_bound > 0.0);
        assert!(base.ambiguity_aversion_premium_bps > 0.0);
        assert!(
            (base.risk_aversion_premium_bps + base.ambiguity_aversion_premium_bps
                - base.total_exotic_preference_equity_premium_bps)
                .abs()
                < 1e-10
        );

        let mut hi_amb = x0;
        hi_amb[1] = 24.0;
        let r_amb = evaluate_backus_routledge_zin_exotic_preferences_ambiguity_sdf(&mk(hi_amb));
        assert!(
            r_amb.total_exotic_preference_equity_premium_bps
                > base.total_exotic_preference_equity_premium_bps
        );

        let dual_cfg = BackusRoutledgeZinExoticPreferencesConfig {
            risk_aversion_alpha: Dual::<5>::variable(x0[0], 0),
            ambiguity_aversion_theta: Dual::<5>::variable(x0[1], 1),
            known_consumption_shock_vol: Dual::<5>::variable(x0[2], 2),
            ambiguous_state_volatility: Dual::<5>::variable(x0[3], 3),
            inverse_eis_rho: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_backus_routledge_zin_exotic_preferences_ambiguity_sdf(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_backus_routledge_zin_exotic_preferences_ambiguity_sdf(&mk(xp))
                .total_exotic_preference_equity_premium_bps;
            let ym = evaluate_backus_routledge_zin_exotic_preferences_ambiguity_sdf(&mk(xm))
                .total_exotic_preference_equity_premium_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.total_exotic_preference_equity_premium_bps.d[i] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod weil_kreps_porteus_risk_free_puzzle_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn weil_kreps_porteus_risk_free_puzzle_sdf_invariants_and_ad_parity() {
        let base = [12.0_f64, 0.85, 0.015, 0.020, 0.018];
        let mk = |v: [f64; 5]| WeilKrepsPorteusPuzzleSdfSpec {
            relative_risk_aversion_gamma: v[0],
            intertemporal_substitution_psi: v[1],
            time_discount_rate_rho: v[2],
            consumption_growth_mean: v[3],
            consumption_growth_volatility: v[4],
        };
        let r0 = evaluate_weil_kreps_porteus_nonexpected_utility_risk_free_puzzle_sdf(&mk(base));
        // When psi > 1/gamma, Weil risk-free rate is much lower than counterfactual CRRA risk-free rate
        assert!(r0.risk_free_rate_puzzle_relief > 0.0);
        assert!(r0.weil_equity_risk_premium > 0.0);

        let mut hi_psi = base;
        hi_psi[1] = 1.40;
        let r_psi =
            evaluate_weil_kreps_porteus_nonexpected_utility_risk_free_puzzle_sdf(&mk(hi_psi));
        assert!(r_psi.weil_equilibrium_risk_free_rate < r0.weil_equilibrium_risk_free_rate);

        let dual_spec = WeilKrepsPorteusPuzzleSdfSpec {
            relative_risk_aversion_gamma: Dual::<5>::variable(base[0], 0),
            intertemporal_substitution_psi: Dual::<5>::variable(base[1], 1),
            time_discount_rate_rho: Dual::<5>::variable(base[2], 2),
            consumption_growth_mean: Dual::<5>::variable(base[3], 3),
            consumption_growth_volatility: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_weil_kreps_porteus_nonexpected_utility_risk_free_puzzle_sdf(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_weil_kreps_porteus_nonexpected_utility_risk_free_puzzle_sdf(&mk(vp))
                .risk_free_rate_puzzle_relief;
            let fm = evaluate_weil_kreps_porteus_nonexpected_utility_risk_free_puzzle_sdf(&mk(vm))
                .risk_free_rate_puzzle_relief;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.risk_free_rate_puzzle_relief.d[i].abs() > 1e-6);
            assert!((rd.risk_free_rate_puzzle_relief.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod constantinides_internal_habit_persistence_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn constantinides_internal_habit_persistence_sdf_invariants_and_ad_parity() {
        let base = [2.20_f64, 0.72, 0.45, 0.32, 0.018];
        let mk = |v: [f64; 5]| ConstantinidesInternalHabitSdfSpec {
            utility_curvature_gamma: v[0],
            habit_to_consumption_ratio: v[1],
            habit_decay_rate_a: v[2],
            habit_formation_parameter_b: v[3],
            consumption_growth_volatility: v[4],
        };
        let r0 = evaluate_constantinides_internal_habit_persistence_equity_puzzle_sdf(&mk(base));
        assert!(r0.effective_relative_risk_aversion > base[0]);
        assert!(r0.internal_habit_equity_risk_premium > 0.0);

        let mut hi_h = base;
        hi_h[1] = 0.80;
        let r_hi = evaluate_constantinides_internal_habit_persistence_equity_puzzle_sdf(&mk(hi_h));
        assert!(r_hi.effective_relative_risk_aversion > r0.effective_relative_risk_aversion);
        assert!(r_hi.internal_habit_equity_risk_premium > r0.internal_habit_equity_risk_premium);

        let dual_spec = ConstantinidesInternalHabitSdfSpec {
            utility_curvature_gamma: Dual::<5>::variable(base[0], 0),
            habit_to_consumption_ratio: Dual::<5>::variable(base[1], 1),
            habit_decay_rate_a: Dual::<5>::variable(base[2], 2),
            habit_formation_parameter_b: Dual::<5>::variable(base[3], 3),
            consumption_growth_volatility: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_constantinides_internal_habit_persistence_equity_puzzle_sdf(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_constantinides_internal_habit_persistence_equity_puzzle_sdf(&mk(vp))
                .internal_habit_equity_risk_premium;
            let fm = evaluate_constantinides_internal_habit_persistence_equity_puzzle_sdf(&mk(vm))
                .internal_habit_equity_risk_premium;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.internal_habit_equity_risk_premium.d[i].abs() > 1e-9);
            assert!((rd.internal_habit_equity_risk_premium.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod labadie_stochastic_inflation_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn labadie_stochastic_inflation_sdf_invariants_and_ad_parity() {
        let base = [4.5_f64, 0.020, 0.018, -0.45, 0.025];
        let mk = |v: [f64; 5]| LabadieStochasticInflationSdfSpec {
            relative_risk_aversion_gamma: v[0],
            real_consumption_volatility: v[1],
            inflation_volatility: v[2],
            real_inflation_correlation: v[3],
            expected_inflation_rate: v[4],
        };
        let r0 =
            evaluate_labadie_stochastic_inflation_cash_in_advance_equity_premium_sdf(&mk(base));
        // Under stagflationary correlation (rho_{c,pi} = -0.45 < 0), inflation risk premium and CIA equity wedge are positive
        assert!(r0.inflation_risk_premium_bps > 0.0);
        assert!(r0.nominal_real_equity_premium_wedge_bps > 0.0);

        let dual_spec = LabadieStochasticInflationSdfSpec {
            relative_risk_aversion_gamma: Dual::<5>::variable(base[0], 0),
            real_consumption_volatility: Dual::<5>::variable(base[1], 1),
            inflation_volatility: Dual::<5>::variable(base[2], 2),
            real_inflation_correlation: Dual::<5>::variable(base[3], 3),
            expected_inflation_rate: Dual::<5>::variable(base[4], 4),
        };
        let rd =
            evaluate_labadie_stochastic_inflation_cash_in_advance_equity_premium_sdf(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp =
                evaluate_labadie_stochastic_inflation_cash_in_advance_equity_premium_sdf(&mk(vp))
                    .equilibrium_nominal_bond_yield;
            let fm =
                evaluate_labadie_stochastic_inflation_cash_in_advance_equity_premium_sdf(&mk(vm))
                    .equilibrium_nominal_bond_yield;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.equilibrium_nominal_bond_yield.d[i].abs() > 1e-9);
            assert!((rd.equilibrium_nominal_bond_yield.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod jermann_production_capital_adjustment_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn jermann_production_capital_adjustment_sdf_invariants_and_ad_parity() {
        let base = [4.30_f64, 0.82, 5.0, 0.015, 1.65];
        let mk = |v: [f64; 5]| JermannProductionCapitalAdjustmentSdfSpec {
            capital_adjustment_curvature: v[0],
            habit_persistence_parameter: v[1],
            utility_curvature_tau: v[2],
            tfp_shock_volatility: v[3],
            equity_leverage_multiplier: v[4],
        };
        let r0 = evaluate_jermann_production_capital_adjustment_habit_sdf(&mk(base));
        assert!(r0.production_equity_risk_premium_pct > 1.0);
        assert!(r0.marginal_tobin_q_volatility > 0.0);

        // Jermann (1998) central result: removing capital adjustment costs collapses Tobin's q volatility and ERP
        let mut low_adj = base;
        low_adj[0] = 0.25;
        let r_low = evaluate_jermann_production_capital_adjustment_habit_sdf(&mk(low_adj));
        assert!(r_low.production_equity_risk_premium_pct < r0.production_equity_risk_premium_pct);

        let dual_spec = JermannProductionCapitalAdjustmentSdfSpec {
            capital_adjustment_curvature: Dual::<5>::variable(base[0], 0),
            habit_persistence_parameter: Dual::<5>::variable(base[1], 1),
            utility_curvature_tau: Dual::<5>::variable(base[2], 2),
            tfp_shock_volatility: Dual::<5>::variable(base[3], 3),
            equity_leverage_multiplier: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_jermann_production_capital_adjustment_habit_sdf(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_jermann_production_capital_adjustment_habit_sdf(&mk(vp))
                .production_equity_risk_premium_pct;
            let fm = evaluate_jermann_production_capital_adjustment_habit_sdf(&mk(vm))
                .production_equity_risk_premium_pct;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.production_equity_risk_premium_pct.d[i].abs() > 1e-9);
            assert!((rd.production_equity_risk_premium_pct.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod hansen_sargent_tallarini_robust_pricing_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn hansen_sargent_tallarini_robust_pricing_sdf_invariants_and_ad_parity() {
        let x0 = [0.018, 2.0, 12.0, 0.025, 50.0];
        let mk = |x: [f64; 5]| HansenSargentTallariniRobustPricingSdfSpec {
            consumption_growth_volatility: x[0],
            baseline_risk_aversion: x[1],
            robustness_sensitivity_inverse_theta: x[2],
            subjective_discount_rate: x[3],
            detection_sample_years: x[4],
        };
        let base = evaluate_hansen_sargent_tallarini_robust_permanent_income_pricing_sdf(&mk(x0));
        assert!(base.worst_case_drift_distortion < 0.0);
        assert!(base.detection_error_probability > 0.05 && base.detection_error_probability < 0.5);

        let mut more_robust = x0;
        more_robust[2] = 18.0;
        let r_rob =
            evaluate_hansen_sargent_tallarini_robust_permanent_income_pricing_sdf(&mk(more_robust));
        assert!(r_rob.robust_market_price_of_risk > base.robust_market_price_of_risk);
        assert!(r_rob.detection_error_probability < base.detection_error_probability);

        let dual_spec = HansenSargentTallariniRobustPricingSdfSpec {
            consumption_growth_volatility: Dual::<5>::variable(x0[0], 0),
            baseline_risk_aversion: Dual::<5>::variable(x0[1], 1),
            robustness_sensitivity_inverse_theta: Dual::<5>::variable(x0[2], 2),
            subjective_discount_rate: Dual::<5>::variable(x0[3], 3),
            detection_sample_years: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_hansen_sargent_tallarini_robust_permanent_income_pricing_sdf(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_hansen_sargent_tallarini_robust_permanent_income_pricing_sdf(&mk(xp))
                .robust_real_risk_free_rate;
            let ym = evaluate_hansen_sargent_tallarini_robust_permanent_income_pricing_sdf(&mk(xm))
                .robust_real_risk_free_rate;
            let fd = (yp - ym) / (2.0 * h);
            // The equilibrium real risk-free rate does not use the detection
            // sample length (index 4), so both AD and finite differences are
            // zero for that input.
            if i == 4 {
                assert!(ad.robust_real_risk_free_rate.d[i].abs() < 1e-12);
                assert!(fd.abs() < 1e-8);
            } else {
                assert!(ad.robust_real_risk_free_rate.d[i].abs() > 1e-9);
            }
            assert!((ad.robust_real_risk_free_rate.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod alvarez_jermann_endogenous_solvency_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn alvarez_jermann_endogenous_solvency_sdf_invariants_and_ad_parity() {
        let x0 = [0.018, 0.045, 3.5, 0.65, 0.025];
        let mk = |x: [f64; 5]| AlvarezJermannEndogenousSolvencySdfSpec {
            aggregate_consumption_volatility: x[0],
            recession_income_dispersion: x[1],
            relative_risk_aversion: x[2],
            solvency_punishment_tightness: x[3],
            subjective_discount_rate: x[4],
        };
        let base = evaluate_alvarez_jermann_endogenous_solvency_constraint_sdf(&mk(x0));
        assert!(base.solvency_constrained_sdf_volatility > base.complete_market_sdf_volatility);
        assert!(base.constrained_equity_premium_pct > 0.0);

        let mut tighter_punishment = x0;
        tighter_punishment[3] = 2.0;
        let r_tight =
            evaluate_alvarez_jermann_endogenous_solvency_constraint_sdf(&mk(tighter_punishment));
        assert!(
            r_tight.solvency_constrained_sdf_volatility < base.solvency_constrained_sdf_volatility
        );

        let dual_spec = AlvarezJermannEndogenousSolvencySdfSpec {
            aggregate_consumption_volatility: Dual::<5>::variable(x0[0], 0),
            recession_income_dispersion: Dual::<5>::variable(x0[1], 1),
            relative_risk_aversion: Dual::<5>::variable(x0[2], 2),
            solvency_punishment_tightness: Dual::<5>::variable(x0[3], 3),
            subjective_discount_rate: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_alvarez_jermann_endogenous_solvency_constraint_sdf(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_alvarez_jermann_endogenous_solvency_constraint_sdf(&mk(xp))
                .constrained_risk_free_rate_pct;
            let ym = evaluate_alvarez_jermann_endogenous_solvency_constraint_sdf(&mk(xm))
                .constrained_risk_free_rate_pct;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.constrained_risk_free_rate_pct.d[i].abs() > 1e-9);
            assert!((ad.constrained_risk_free_rate_pct.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod sundaresan_intertemporal_habit_smoothness_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn sundaresan_intertemporal_habit_smoothness_sdf_invariants_and_ad_parity() {
        let x0 = [0.16, 0.58, 2.2, 0.35, 0.03];
        let mk = |x: [f64; 5]| SundaresanIntertemporalHabitSmoothnessSdfSpec {
            wealth_return_volatility: x[0],
            habit_to_consumption_ratio: x[1],
            utility_curvature_gamma: x[2],
            habit_memory_decay_speed: x[3],
            subjective_discount_rate: x[4],
        };
        let base =
            evaluate_sundaresan_intertemporal_habit_formation_consumption_smoothness_sdf(&mk(x0));
        assert!(base.smoothed_consumption_volatility < x0[0]);
        assert!(base.effective_wealth_risk_aversion > x0[2]);

        let mut stronger_habit = x0;
        stronger_habit[1] = 0.72;
        let r_hab = evaluate_sundaresan_intertemporal_habit_formation_consumption_smoothness_sdf(
            &mk(stronger_habit),
        );
        assert!(r_hab.smoothed_consumption_volatility < base.smoothed_consumption_volatility);
        assert!(r_hab.habit_equity_premium_pct > base.habit_equity_premium_pct);

        let dual_spec = SundaresanIntertemporalHabitSmoothnessSdfSpec {
            wealth_return_volatility: Dual::<5>::variable(x0[0], 0),
            habit_to_consumption_ratio: Dual::<5>::variable(x0[1], 1),
            utility_curvature_gamma: Dual::<5>::variable(x0[2], 2),
            habit_memory_decay_speed: Dual::<5>::variable(x0[3], 3),
            subjective_discount_rate: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_sundaresan_intertemporal_habit_formation_consumption_smoothness_sdf(
            &dual_spec,
        );
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_sundaresan_intertemporal_habit_formation_consumption_smoothness_sdf(
                &mk(xp),
            )
            .habit_equity_premium_pct;
            let ym = evaluate_sundaresan_intertemporal_habit_formation_consumption_smoothness_sdf(
                &mk(xm),
            )
            .habit_equity_premium_pct;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.habit_equity_premium_pct.d[i].abs() > 1e-9);
            assert!((ad.habit_equity_premium_pct.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod mankiw_shock_concentration_equity_premium_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn mankiw_shock_concentration_equity_premium_sdf_invariants_and_ad_parity() {
        let x0 = [0.02, 0.035, 0.12, 3.0, 2.5];
        let mk = |x: [f64; 5]| MankiwShockConcentrationEquityPremiumSdfSpec {
            aggregate_consumption_volatility: x[0],
            aggregate_recession_drop: x[1],
            affected_population_fraction: x[2],
            relative_risk_aversion: x[3],
            recession_equity_sensitivity: x[4],
        };
        let base = evaluate_mankiw_idiosyncratic_shock_concentration_equity_premium_sdf(&mk(x0));
        assert!(base.concentration_prudence_surcharge_pct > 0.0);
        assert!(
            base.concentrated_shock_equity_premium_pct > base.complete_market_equity_premium_pct
        );

        let mut more_concentrated = x0;
        more_concentrated[2] = 0.06;
        let r_conc = evaluate_mankiw_idiosyncratic_shock_concentration_equity_premium_sdf(&mk(
            more_concentrated,
        ));
        assert!(
            r_conc.concentrated_shock_equity_premium_pct
                > base.concentrated_shock_equity_premium_pct
        );

        let dual_spec = MankiwShockConcentrationEquityPremiumSdfSpec {
            aggregate_consumption_volatility: Dual::<5>::variable(x0[0], 0),
            aggregate_recession_drop: Dual::<5>::variable(x0[1], 1),
            affected_population_fraction: Dual::<5>::variable(x0[2], 2),
            relative_risk_aversion: Dual::<5>::variable(x0[3], 3),
            recession_equity_sensitivity: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_mankiw_idiosyncratic_shock_concentration_equity_premium_sdf(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_mankiw_idiosyncratic_shock_concentration_equity_premium_sdf(&mk(xp))
                .concentrated_shock_equity_premium_pct;
            let ym = evaluate_mankiw_idiosyncratic_shock_concentration_equity_premium_sdf(&mk(xm))
                .concentrated_shock_equity_premium_pct;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.concentrated_shock_equity_premium_pct.d[i].abs() > 1e-9);
            assert!((ad.concentrated_shock_equity_premium_pct.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod merton_consumption_capm_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn merton_consumption_capm_invariants_and_ad_parity() {
        let x0 = [0.02, 0.018, 0.006, 3.0, 0.03, 1.5];
        let mk = |x: [f64; 6]| MertonConsumptionCapmSpec {
            consumption_growth: x[0],
            consumption_volatility: x[1],
            covariance_with_market: x[2],
            relative_risk_aversion: x[3],
            risk_free_rate: x[4],
            horizon: x[5],
        };
        let base = evaluate_merton_consumption_capm_equity_premium(&mk(x0));
        assert!(base.equity_premium > 0.0 && base.terminal_discount_factor > 0.0);
        assert!(mk(x0).validate().is_ok());
        let mut bad = mk(x0);
        bad.horizon = -1.0;
        assert!(bad.validate().is_err());
        let dual_spec = MertonConsumptionCapmSpec {
            consumption_growth: Dual::<6>::variable(x0[0], 0),
            consumption_volatility: Dual::<6>::variable(x0[1], 1),
            covariance_with_market: Dual::<6>::variable(x0[2], 2),
            relative_risk_aversion: Dual::<6>::variable(x0[3], 3),
            risk_free_rate: Dual::<6>::variable(x0[4], 4),
            horizon: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_merton_consumption_capm_equity_premium(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (evaluate_merton_consumption_capm_equity_premium(&mk(xp)).equity_premium
                - evaluate_merton_consumption_capm_equity_premium(&mk(xm)).equity_premium)
                / (2.0 * h);
            assert!(ad.equity_premium.d[i].abs() > 1e-9);
            assert!((ad.equity_premium.d[i] - fd).abs() < 1e-4);
        }
    }
}
