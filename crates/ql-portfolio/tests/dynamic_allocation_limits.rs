use ql_ad::{Dual2, Real, TapeScope};
use ql_portfolio::*;

type D = Dual2<2>;

fn near(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 5e-12 * (1. + expected.abs()),
        "{actual} vs {expected}"
    );
}

fn constrained<T: Real>(mu: T, cap: T) -> CvitanicKaratzasConstrainedPortfolioMetrics<T> {
    evaluate_cvitanic_karatzas_convex_duality_constrained_portfolio(
        &CvitanicKaratzasConstrainedPortfolioSpec {
            risky_excess_return: mu,
            risky_volatility: T::from_f64(0.25),
            risk_aversion_gamma: T::from_f64(2.),
            upper_weight_constraint_cap: cap,
        },
    )
}

#[test]
fn weight_cap_satisfies_complementarity_without_a_smoothing_bias() {
    for mu in [-0.01, 0., 1e-5, 0.0625, 0.125] {
        let cap = 0.5;
        let r = constrained(mu, cap);
        let x = r.constrained_optimal_weight;
        let shadow = r.dual_auxiliary_drift_adjustment;
        let ce = |w: f64| mu * w - 0.0625 * w * w;
        near(r.unconstrained_merton_weight, 8. * mu);
        assert!(x <= cap && shadow <= 0.);
        near(mu + shadow, x / 8.);
        assert_eq!(shadow * (x - cap), 0.);
        near(r.constraint_welfare_loss_bps, 1e4 * (ce(8. * mu) - ce(x)));
        if mu <= 0.0625 {
            assert_eq!(shadow, 0.);
            assert_eq!(r.constraint_welfare_loss_bps, 0.);
        }
    }
}

#[test]
fn binding_cap_gradients_equal_the_excess_position_and_shadow_cost() {
    let v = constrained(D::variable(0.125, 0), D::variable(0.5, 1));
    let loss = v.constraint_welfare_loss_bps;
    assert_eq!(v.constrained_optimal_weight.d1, [0., 1.]);
    near(loss.d1[0], 5000.);
    near(loss.d1[1], 1e4 * v.dual_auxiliary_drift_adjustment.val);
    near(loss.d2[0][1], -1e4);
    let (_, gradient) = TapeScope::value_and_gradient(&[0.125, 0.5], |x| {
        constrained(x[0], x[1]).constraint_welfare_loss_bps
    });
    near(gradient[0], loss.d1[0]);
    near(gradient[1], loss.d1[1]);
}

fn predictable<T: Real>(
    state: T,
    cost: T,
) -> (
    BalduzziLynchPredictabilityTransactionCostAllocationReport<T>,
    BalduzziLynchTransactionAllocationMetrics<T>,
) {
    let f = T::from_f64;
    let a = evaluate_balduzzi_lynch_predictability_transaction_cost_allocation(
        &BalduzziLynchPredictabilityTransactionCostAllocationConfig {
            unconditional_excess_return: f(0.04),
            dividend_yield_predictor_state: state,
            predictor_return_loading: f(0.05),
            return_volatility: f(0.2),
            proportional_transaction_cost: cost,
            relative_risk_aversion: f(2.),
        },
    );
    let b = evaluate_balduzzi_lynch_transaction_cost_predictability_allocation(
        &BalduzziLynchTransactionAllocationSpec {
            baseline_excess_return: f(0.04),
            predictor_return_slope: f(0.05),
            current_predictor_z: state,
            return_volatility: f(0.2),
            proportional_transaction_cost: cost,
            risk_aversion_gamma: f(2.),
        },
    );
    (a, b)
}

#[test]
fn both_predictability_reports_solve_the_same_kinked_objective() {
    for cost in [0., 0.01, 0.06] {
        for z in [-2., -0.8, -0.1, 0., 0.1, 0.6, 1.] {
            let (a, b) = predictable(z, cost);
            let payoff = |w: f64| (0.04 + 0.05 * z) * w - 0.04 * w * w - cost * (w - 0.5).abs();
            let x = b.transaction_adjusted_weight;
            let target = b.frictionless_target_weight;
            near(target, a.conditional_target_risky_weight);
            near(target, (0.04 + 0.05 * z) / 0.08);
            near(
                a.state_dependent_no_trade_width,
                2. * b.no_trade_band_half_width,
            );
            near(b.no_trade_band_half_width, cost / 0.08);
            for w in [x - 1e-4, x + 1e-4, 0.5, target] {
                assert!(payoff(x) + 1e-15 >= payoff(w));
            }
            near(
                b.predictability_utility_gain_bps,
                1e4 * (payoff(x) - payoff(0.5)),
            );
            near(
                a.ignoring_predictability_utility_cost_bps,
                b.predictability_utility_gain_bps,
            );
            near(
                a.ignoring_transaction_costs_utility_loss_bps,
                1e4 * (payoff(x) - payoff(target)),
            );
            if 0.05 * z.abs() <= cost {
                near(x, 0.5);
                assert_eq!(b.predictability_utility_gain_bps, 0.);
            }
            for point in a.state_profile {
                near(
                    point.target_center_weight,
                    (0.04 + 0.05 * point.predictor_value) / 0.08,
                );
                near(point.no_trade_band_width, a.state_dependent_no_trade_width);
            }
        }
    }
}

#[test]
fn proportional_cost_envelope_derivative_is_negative_turnover() {
    for z in [-1., 0.1, 0.6] {
        let (_, v) = predictable(D::variable(z, 0), D::variable(0.01, 1));
        let tilt = v.transaction_adjusted_weight.val - 0.5;
        let gain = v.predictability_utility_gain_bps;
        near(gain.d1[0], 1e4 * 0.05 * tilt);
        near(gain.d1[1], -1e4 * tilt.abs());
        near(
            gain.d2[0][1],
            1e4 * 0.05 * v.transaction_adjusted_weight.d1[1],
        );
    }
}

#[test]
fn two_country_regime_moments_and_cost_match_explicit_return_outcomes() {
    for p in [0., 0.25, 1.] {
        let r = evaluate_ang_bekaert_international_regime_switching_allocation(
            &AngBekaertInternationalRegimeSpec {
                normal_regime_excess_return: 0.075,
                normal_regime_correlation: 0.42,
                bear_regime_correlation: 0.82,
                bear_regime_probability: p,
                relative_risk_aversion: 5.,
            },
        );
        // Independent equiprobable signs span two shocks within each regime.
        let mut outcomes = Vec::new();
        for (prob, mu, sigma, rho) in [
            (1. - p, 0.075, 0.16, 0.42_f64),
            (p, 0.075 * 0.35, 0.28, 0.82),
        ] {
            for x in [-1., 1.] {
                for y in [-1., 1.] {
                    outcomes.push((
                        prob / 4.,
                        mu + sigma * x,
                        mu + sigma * (rho * x + (1. - rho * rho).sqrt() * y),
                    ));
                }
            }
        }
        let mean = outcomes.iter().map(|(p, x, _)| p * x).sum::<f64>();
        let var = outcomes
            .iter()
            .map(|(p, x, _)| p * (x - mean).powi(2))
            .sum::<f64>();
        let cov = outcomes
            .iter()
            .map(|(p, x, y)| p * (x - mean) * (y - mean))
            .sum::<f64>();
        let utility = |w: f64| {
            2. * w * mean
                - 2.5
                    * outcomes
                        .iter()
                        .map(|(p, x, y)| p * (w * (x + y - 2. * mean)).powi(2))
                        .sum::<f64>()
        };
        let w = r.regime_switching_international_weight;
        let normal = 0.075 / (5. * 0.16 * 0.16 * 1.42);
        near(r.effective_regime_correlation, cov / var);
        near(w, mean / (5. * (var + cov)));
        near(r.asymmetric_correlation_weight_reduction, normal - w);
        near(
            r.ignoring_regime_shift_cost_bps,
            1e4 * (utility(w) - utility(normal)),
        );
    }
}

#[test]
fn offsetting_current_alphas_can_raise_turnover_relative_to_markowitz() {
    let solve = |phi| {
        solve_garleanu_pedersen_dynamic_aim_portfolio(&GarleanuPedersenDynamicAimPortfolioSpec {
            covariance: vec![vec![0.04]],
            current_weights: vec![0.],
            slow_alpha_vector: vec![0.03],
            fast_alpha_vector: vec![-0.03],
            slow_mean_reversion_phi: phi,
            fast_mean_reversion_phi: 0.5,
            risk_aversion_gamma: 2.,
            transaction_cost_kappa: 1.,
            discount_rate_r: 0.03,
        })
    };
    let r = solve(0.1);
    assert_eq!(r.markowitz_target_weights, [0.]);
    assert!(r.next_period_optimal_weights[0] > 0.);
    near(
        r.turnover_l1_saved_vs_markowitz,
        -r.next_period_optimal_weights[0],
    );
    for phi in [-0.1, 2.1] {
        assert!(solve(phi).optimal_trading_rate_a.is_nan());
    }
}

#[test]
fn positive_horizon_hedges_cannot_be_inferred_from_equity_premia_alone() {
    let k = evaluate_koijen_rodriguez_sbuelz_momentum_mean_reversion_allocation(
        &KoijenRodriguezSbuelzAllocationSpec {
            momentum_state_signal: 0.02,
            mean_reversion_valuation_signal: 0.04,
            equity_volatility: 0.20,
            relative_risk_aversion: 3.,
            investment_horizon_years: 10.,
        },
    );
    near(k.myopic_equity_weight, 0.5);
    assert!(k.momentum_intertemporal_hedge_weight.is_nan());
    assert!(k.mean_reversion_intertemporal_hedge_weight.is_nan());
    assert!(k.total_strategic_equity_weight.is_nan());

    let c = evaluate_campbell_chan_viceira_multivariate_strategic_allocation(
        &CampbellChanViceiraStrategicSpec {
            expected_excess_return: 0.06,
            return_volatility: 0.20,
            relative_risk_aversion: 3.,
            discount_rate_mean_reversion_cov: 0.5,
            predictor_persistence_phi: 0.8,
        },
    );
    near(c.myopic_equity_weight, 0.5);
    assert!(c.intertemporal_hedging_demand.is_nan());
    assert!(c.total_strategic_equity_weight.is_nan());
    assert!(c.hedging_share_of_total_demand.is_nan());

    let b = evaluate_brennan_schwartz_lagnado_strategic_asset_allocation(
        &BrennanSchwartzLagnadoStrategicAllocationSpec {
            equity_risk_premium: 0.06,
            equity_volatility: 0.2,
            dividend_yield_mean_reversion: 0.2,
            short_rate_mean_reversion: 0.1,
            relative_risk_aversion: 3.,
            horizon_years: 10.,
        },
    );
    near(b.myopic_equity_weight, 0.5);
    assert!(b.intertemporal_state_hedging_weight.is_nan());
    assert!(b.strategic_equity_weight.is_nan());
    assert!(b.strategic_bond_hedge_weight.is_nan());
}

#[test]
fn habit_surplus_is_an_instantaneous_consumption_measure() {
    let report = |habit, feedback| {
        evaluate_detemple_zapatero_habit_formation_portfolio_hedging(
            &DetempleZapateroHabitPortfolioSpec {
                current_consumption: 4.,
                habit_stock_level: habit,
                utility_curvature_gamma: 2.,
                habit_decay_rate: 0.1,
                habit_consumption_sensitivity: feedback,
                market_sharpe_ratio: 0.4,
                market_volatility: 0.2,
            },
        )
    };
    let r = report(3., 0.02);
    near(r.surplus_consumption_ratio, 0.25);
    near(r.effective_relative_risk_aversion, 8.);
    near(r.myopic_habit_equity_weight, 0.25);
    assert!(r.total_optimal_equity_weight.is_nan());
    near(report(0., 0.).total_optimal_equity_weight, 1.);
    assert!(report(4., 0.02).effective_relative_risk_aversion.is_nan());
}

#[test]
fn certain_retirement_eliminates_employment_risk_and_future_wage_wealth() {
    let report = |hazard| {
        evaluate_viceira_labor_income_retirement_portfolio_choice(
            &ViceiraLaborIncomeRetirementConfig {
                equity_risk_premium: 0.06,
                equity_volatility: 0.2,
                labor_income_shock_volatility: 0.1,
                labor_stock_correlation: 0.5,
                retirement_hazard_probability: hazard,
            },
        )
    };
    let now = report(1.);
    near(now.retired_investor_equity_weight, 0.375);
    near(now.human_capital_wealth_multiplier, 1.);
    near(now.labor_correlation_hedging_adjustment, 0.);
    near(
        now.employed_investor_optimal_equity_weight,
        now.retired_investor_equity_weight,
    );
    let future = report(0.1);
    near(future.retired_investor_equity_weight, 0.375);
    assert!(future.human_capital_wealth_multiplier.is_nan());
    assert!(future.labor_correlation_hedging_adjustment.is_nan());
    assert!(future.employed_investor_optimal_equity_weight.is_nan());
}

#[test]
fn income_beta_does_not_determine_the_wage_level_or_wealth_ratio() {
    let c = D::from_value;
    let r = evaluate_benzoni_collin_dufresne_goldstein_cointegrated_labor_income_portfolio(
        &BenzoniCollinDufresneGoldsteinLaborConfig {
            remaining_career_horizon_years: D::variable(10., 0),
            labor_dividend_cointegration_kappa: D::variable(0.1, 1),
            equity_risk_premium: c(0.06),
            equity_volatility: c(0.2),
            relative_risk_aversion_gamma: c(3.),
        },
    );
    let beta = r.human_capital_equity_beta;
    near(beta.val, (-1_f64).exp());
    near(beta.d1[0], 0.1 * (1. - 2. * (-1_f64).exp()));
    near(beta.d1[1], 100. * beta.d1[0]);
    assert!(r.human_to_financial_wealth_ratio.val.is_nan());
    assert!(r.cointegration_equity_crowd_out.val.is_nan());
    assert!(r.optimal_financial_equity_weight.val.is_nan());
}

#[test]
fn background_income_hedge_offsets_the_stock_exposure_of_human_wealth() {
    let report = |income, share, rho| {
        evaluate_heaton_lucas_background_income_risk_portfolio_choice(
            &HeatonLucasBackgroundRiskConfig {
                equity_excess_return: 0.07,
                equity_volatility: 0.2,
                background_income_volatility: income,
                income_equity_correlation: rho,
                background_income_wealth_share: share,
            },
        )
    };
    for (income, share, rho) in [
        (0., 0.5, 0.),
        (0.1, 0.5, 1.),
        (0.1, 0.7, -1.),
        (0.5, 0., 0.4),
    ] {
        let r = report(income, share, rho);
        let financial = r.optimal_heaton_lucas_equity_weight;
        near(r.frictionless_merton_equity_weight, 0.5);
        near((1. - share) * financial + share * rho * income / 0.2, 0.5);
        near(r.background_variance_temperance_crowd_out, 0.);
    }
    assert!(
        report(0.1, 1., 1.)
            .optimal_heaton_lucas_equity_weight
            .is_nan()
    );
}

#[test]
fn viceira_matched_exposures_need_no_income_wealth_guess() {
    let c = D::from_value;
    let solve = |premium, loading, hazard| {
        evaluate_viceira_labor_income_retirement_portfolio_choice(
            &ViceiraLaborIncomeRetirementConfig {
                equity_risk_premium: premium,
                equity_volatility: c(0.25),
                labor_income_shock_volatility: c(0.25),
                labor_stock_correlation: loading,
                retirement_hazard_probability: hazard,
            },
        )
    };
    // With beta = retired exposure, the unknown employment elasticity cancels.
    let x = D::variable(0.5, 0);
    let common = solve(x * 0.25, x, c(0.1));
    assert_eq!(common.employed_investor_optimal_equity_weight, x);
    assert_eq!(common.employed_investor_optimal_equity_weight.d1, x.d1);
    let varying = solve(x * 0.25, c(0.5), c(0.1));
    assert!(varying.employed_investor_optimal_equity_weight.val.is_nan());
    let endpoint = solve(c(0.125), c(0.25), D::variable(1., 0));
    assert!(
        endpoint
            .employed_investor_optimal_equity_weight
            .val
            .is_nan()
    );
}
#[test]
fn isolated_hedge_limits_do_not_identify_derivatives_across_the_limit() {
    let c = D::from_value;
    let solve = |gamma, t| {
        evaluate_koijen_rodriguez_sbuelz_momentum_mean_reversion_allocation(
            &KoijenRodriguezSbuelzAllocationSpec {
                momentum_state_signal: c(0.02),
                mean_reversion_valuation_signal: c(0.04),
                equity_volatility: c(0.2),
                relative_risk_aversion: gamma,
                investment_horizon_years: t,
            },
        )
    };
    let zero = solve(c(1.), D::variable(1., 0));
    assert_eq!(zero.momentum_intertemporal_hedge_weight.val, 0.);
    let crossed = solve(D::variable(1., 0), c(1.));
    assert!(crossed.total_strategic_equity_weight.val.is_nan());
    assert!(crossed.myopic_equity_weight.all_lanes_finite());
}
#[test]
fn deep_friction_keeps_the_representable_square_root_trading_rate() {
    // At zero discount and a constant signal the root is asymptotic to sqrt(gamma/k).
    let v =
        solve_garleanu_pedersen_dynamic_aim_portfolio(&GarleanuPedersenDynamicAimPortfolioSpec {
            covariance: vec![vec![1.]],
            current_weights: vec![0.],
            slow_alpha_vector: vec![1e-100],
            fast_alpha_vector: vec![0.],
            slow_mean_reversion_phi: 0.,
            fast_mean_reversion_phi: 0.5,
            risk_aversion_gamma: 1e-100,
            transaction_cost_kappa: 1e300,
            discount_rate_r: 0.,
        });
    assert!(
        (v.optimal_trading_rate_a * 1e200 - 1.).abs() < 1e-12,
        "{v:?}"
    );
    assert!((v.quadratic_transaction_cost * 2e100 - 1.).abs() < 1e-12);
}
#[test]
fn scalar_and_two_asset_execution_keep_deep_friction_risk() {
    let c = D::from_value;
    let gamma = D::variable(1., 0) * 1e-100;
    let k = D::variable(1., 1) * 1e300;
    let scalar = evaluate_garleanu_pedersen_dynamic_aim_portfolio_execution(
        &GarleanuPedersenAimPortfolioSpec {
            current_position_x_prev: c(0.),
            expected_alpha_return_f: gamma,
            alpha_mean_reversion_speed_phi: c(0.),
            return_variance_sigma2: c(1.),
            risk_aversion_gamma: gamma,
            proportional_tcost_lambda: k,
            discount_rate_rho_d: c(0.),
        },
    );
    let pair = evaluate_garleanu_pedersen_dynamic_aim_portfolio(&GarleanuPedersenDynamicAimSpec {
        current_weights: [c(0.); 2],
        fast_alpha_signal: [c(0.); 2],
        slow_alpha_signal: [gamma, c(0.)],
        fast_decay_phi: c(0.5),
        slow_decay_phi: c(0.),
        covariance_2x2: [[c(1.), c(0.)], [c(0.), c(1.)]],
        risk_aversion_gamma: gamma,
        transaction_cost_lambda: k,
        discount_rate_rho: c(0.),
    });
    for a in [scalar.riccati_trading_rate_a, pair.optimal_trading_speed_a] {
        let q = a * 1e200;
        assert!(q.all_lanes_finite(), "{q:?}");
        assert!((q.val - 1.).abs() < 1e-12);
        assert!((q.d1[0] - 0.5).abs() < 1e-12);
        assert!((q.d1[1] + 0.5).abs() < 1e-12);
        assert!((q.d2[0][1] + 0.25).abs() < 1e-12);
    }
    assert!((pair.single_step_transaction_cost.val * 2e100 - 1.).abs() < 1e-12);
}

#[test]
fn log_utility_has_no_hedging_demand_even_under_arbitrarily_slow_reversion() {
    let c = D::from_value;
    let v = evaluate_kim_omberg_dynamic_nonmyopic_mean_reverting_allocation(
        &KimOmbergNonmyopicAllocationSpec {
            current_sharpe_ratio: D::variable(0.3, 0),
            long_run_sharpe_ratio: c(0.34),
            sharpe_mean_reversion_speed: c(1e-200),
            sharpe_volatility: D::variable(0.15, 1),
            asset_return_volatility: c(0.2),
            relative_risk_aversion: c(1.),
        },
    );
    near(v.total_nonmyopic_weight.val, 1.5);
    near(v.total_nonmyopic_weight.d1[0], 5.);
    near(v.total_nonmyopic_weight.d1[1], 0.);
    near(v.intertemporal_hedging_demand.val, 0.);
}

#[test]
fn rare_bear_regimes_retain_the_first_order_position_and_second_order_welfare_change() {
    let c = D::from_value;
    let p = 1e-20;
    let r = evaluate_ang_bekaert_international_regime_switching_allocation(
        &AngBekaertInternationalRegimeSpec {
            normal_regime_excess_return: c(0.075),
            normal_regime_correlation: c(0.42),
            bear_regime_correlation: c(0.82),
            bear_regime_probability: D::variable(p, 0),
            relative_risk_aversion: c(5.),
        },
    );
    let tilt = r.asymmetric_correlation_weight_reduction;
    let loss = r.ignoring_regime_shift_cost_bps;
    assert!(tilt.val > 0. && loss.val > 0.);
    near(tilt.val / p, tilt.d1[0]);
    near(loss.val / p / p, 0.5 * loss.d2[0][0]);
}
