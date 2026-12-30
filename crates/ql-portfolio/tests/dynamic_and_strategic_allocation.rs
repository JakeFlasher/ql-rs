use ql_ad::{Dual2, Real, TapeScope};
use ql_portfolio::*;

fn close(x: f64, y: f64) {
    assert!(
        (x - y).abs() <= 5e-12 * (1. + x.abs().max(y.abs())),
        "{x} vs {y}"
    );
}

fn gp<T: Real>(k: T, r: T) -> GarleanuPedersenDynamicAimPortfolioReport<T> {
    let f = T::from_f64;
    solve_garleanu_pedersen_dynamic_aim_portfolio(&GarleanuPedersenDynamicAimPortfolioSpec {
        covariance: vec![vec![f(0.04)]],
        current_weights: vec![f(0.4)],
        slow_alpha_vector: vec![f(0.03)],
        fast_alpha_vector: vec![f(0.02)],
        slow_mean_reversion_phi: f(0.1),
        fast_mean_reversion_phi: f(0.5),
        risk_aversion_gamma: f(2.),
        transaction_cost_kappa: k,
        discount_rate_r: r,
    })
}

#[test]
fn dynamic_aim_matches_discounted_bellman_recursion() {
    for (k, r) in [(0., 0.03), (0.1, 0.03), (10., 0.2), (1., 0.)] {
        let v = gp(k, r);
        let d = 1. / (1. + r);
        let (mut value_risk, mut slow, mut fast) = (0., 0., 0.);
        let (mut keep, mut next) = (0., 0.);
        // Bellman recurrence with current trading costs and discounted
        // next-period excess return, risk and continuation utility.
        for _ in 0..400 {
            let den = k + d * (2. + value_risk);
            let u = d * (1. + 0.9 * slow);
            let v = d * (1. + 0.5 * fast);
            keep = k / den;
            next = (k * 0.4 + (u * 0.03 + v * 0.02) / 0.04) / den;
            value_risk = k * (1. - keep);
            slow = keep * u;
            fast = keep * v;
        }
        close(v.optimal_trading_rate_a, 1. - keep);
        close(v.next_period_optimal_weights[0], next);
        close(
            v.quadratic_transaction_cost,
            0.5 * k * 0.04 * (next - 0.4).powi(2),
        );
        if k == 0. {
            assert_eq!(v.quadratic_transaction_cost, 0.);
            assert_eq!(v.optimal_trading_rate_a, 1.);
            assert_eq!(v.aim_portfolio_weights, v.markowitz_target_weights);
        }
    }
    let v = gp(1e15, 3.);
    close(v.optimal_trading_rate_a * 1e15, 2. / 3.);
    let k = Dual2::<1>::variable(0., 0);
    let z = gp(k, Dual2::from_value(0.03));
    close(z.optimal_trading_rate_a.d1[0], -1.03 / 2.);
}

fn wachter<T: Real>(gamma: T, time: T) -> WachterMeanRevertingAllocationMetrics<T> {
    let f = T::from_f64;
    evaluate_wachter_exact_complete_market_mean_reverting_allocation(
        &WachterMeanRevertingAllocationSpec {
            current_sharpe_ratio_state: f(0.36),
            long_run_sharpe_ratio: f(0.34),
            sharpe_mean_reversion_speed: f(0.25),
            return_volatility: f(0.16),
            risk_aversion_gamma: gamma,
            remaining_horizon_years: time,
        },
    )
}

fn kim(gamma: f64, eta: f64) -> KimOmbergNonmyopicAllocationMetrics<f64> {
    evaluate_kim_omberg_dynamic_nonmyopic_mean_reverting_allocation(
        &KimOmbergNonmyopicAllocationSpec {
            current_sharpe_ratio: 0.35,
            long_run_sharpe_ratio: 0.32,
            sharpe_mean_reversion_speed: 0.28,
            sharpe_volatility: eta,
            asset_return_volatility: 0.16,
            relative_risk_aversion: gamma,
        },
    )
}

// Integrate the CRRA HJB's quadratic and linear terms from the terminal
// boundary, in instantaneous Sharpe units. Eq. (3.22) of arXiv:1311.1715.
fn hjb(t: f64, k: f64, mu: f64, x: f64, eta: f64, rho: f64, gamma: f64) -> f64 {
    let slope = |(b, c): (f64, f64)| {
        let d = (1. - gamma) / gamma;
        (
            k * (mu * c - b) + eta * eta * b * c + d * rho * eta * b * (1. + rho * eta * c),
            -2. * k * c + eta * eta * c * c + d * (1. + rho * eta * c).powi(2),
        )
    };
    let dt = t / 10000.;
    let mut y = (0., 0.);
    for _ in 0..10000 {
        let stage = |z: (f64, f64), s: f64| (y.0 + dt * s * z.0, y.1 + dt * s * z.1);
        let p = slope(y);
        let q = slope(stage(p, 0.5));
        let r = slope(stage(q, 0.5));
        let s = slope(stage(r, 1.));
        y.0 += dt * (p.0 + 2. * q.0 + 2. * r.0 + s.0) / 6.;
        y.1 += dt * (p.1 + 2. * q.1 + 2. * r.1 + s.1) / 6.;
    }
    (x + rho * eta * (y.0 + x * y.1)) / (gamma * 0.16)
}

#[test]
fn terminal_and_long_run_hedges_solve_the_crra_equations() {
    close(wachter(1., 10.).intertemporal_hedging_demand_weight, 0.);
    close(wachter(4.5, 0.).intertemporal_hedging_demand_weight, 0.);
    close(kim(1., 0.14).intertemporal_hedging_demand, 0.);
    close(kim(4., 0.).intertemporal_hedging_demand, 0.);
    for t in [1e-8, 0.03, 1., 10., 30.] {
        let p = wachter(4.5, t);
        close(
            p.total_optimal_equity_weight,
            hjb(t, 0.25, 0.34, 0.36, 0.42, -1., 4.5),
        );
    }
    close(
        kim(4., 0.14).total_nonmyopic_weight,
        hjb(250., 0.28, 0.32, 0.35, 0.14, -0.75, 4.),
    );
}

#[test]
fn hedge_slope_and_cross_derivatives_are_live() {
    for t in [0., 1e-12, 10., 35.] {
        let w = wachter(Dual2::<2>::variable(4.5, 0), Dual2::variable(t, 1));
        close(
            w.total_optimal_equity_weight.d1[1],
            w.horizon_allocation_slope.val,
        );
        close(
            w.total_optimal_equity_weight.d2[0][1],
            w.horizon_allocation_slope.d1[0],
        );
        close(
            w.total_optimal_equity_weight.d2[1][1],
            w.horizon_allocation_slope.d1[1],
        );
        let _guard = TapeScope::guard();
        let t = TapeScope::with_active(|tape| tape.input(t));
        let u = wachter(ql_ad::TapeVar::from_f64(4.5), t);
        close(
            TapeScope::gradient_from(u.total_optimal_equity_weight).gradient(t),
            w.horizon_allocation_slope.val,
        );
    }
}

#[test]
fn matched_human_capital_beta_keeps_the_merton_share_at_any_wealth_ratio() {
    let v = evaluate_bodie_merton_samuelson_labor_flexibility_allocation(
        &BodieMertonSamuelsonLaborSpec {
            financial_wealth: 0.001,
            human_capital_pv: 1e308,
            equity_risk_premium: 0.375,
            equity_volatility: 0.5,
            human_capital_equity_beta: 0.5,
            labor_flexibility_elasticity: 0.3,
        },
    );
    close(v.fixed_labor_equity_share, 0.5);
    close(v.optimal_bms_equity_share, 0.65);
}

#[test]
fn wealth_currency_and_zero_state_limits() {
    for w in [1., 0.001, 1e308] {
        let v = evaluate_bodie_merton_samuelson_labor_flexibility_allocation(
            &BodieMertonSamuelsonLaborSpec {
                financial_wealth: w,
                human_capital_pv: w,
                equity_risk_premium: 0.06,
                equity_volatility: 0.18,
                human_capital_equity_beta: 0.2,
                labor_flexibility_elasticity: 0.3,
            },
        );
        close(
            v.fixed_labor_equity_share,
            2. * 0.06 / (3. * 0.18 * 0.18) - 0.2,
        );
        close(v.labor_flexibility_amplification, 1.15);
    }
    let b = evaluate_benzoni_collin_dufresne_goldstein_cointegrated_labor_income_portfolio(
        &BenzoniCollinDufresneGoldsteinLaborConfig {
            remaining_career_horizon_years: 0.,
            labor_dividend_cointegration_kappa: 0.16,
            equity_risk_premium: 0.06,
            equity_volatility: 0.17,
            relative_risk_aversion_gamma: 5.,
        },
    );
    close(b.human_capital_equity_beta, 0.);
    close(b.optimal_financial_equity_weight, 0.06 / (5. * 0.17 * 0.17));
    let a = evaluate_ang_bekaert_international_regime_switching_allocation(
        &AngBekaertInternationalRegimeSpec {
            normal_regime_excess_return: 0.07,
            normal_regime_correlation: 0.4,
            bear_regime_correlation: 0.8,
            bear_regime_probability: 0.,
            relative_risk_aversion: 4.,
        },
    );
    close(a.asymmetric_correlation_weight_reduction, 0.);
    close(a.ignoring_regime_shift_cost_bps, 0.);
}

fn no_trade<T: Real>(mu: T, k: T, t: T) -> LiuLoewensteinTransactionCostNoTradeAnalytics<T> {
    evaluate_liu_loewenstein_transaction_cost_no_trade_zone_allocation(
        &LiuLoewensteinTransactionCostNoTradeSpec {
            equity_excess_return: mu,
            return_volatility: T::from_f64(0.25),
            risk_aversion_gamma: T::from_f64(2.),
            proportional_transaction_cost: k,
            expected_horizon_years: t,
        },
    )
}

#[test]
fn symmetric_no_trade_band_has_exact_frictionless_and_deterministic_limits() {
    for mu in [-0.025, 0., 0.0625, 0.125, 0.20] {
        let v = no_trade(mu, 0., 1.);
        assert_eq!(v.frictionless_merton_weight, mu / 0.125);
        assert_eq!(v.no_trade_zone_width, 0.);
        assert_eq!(v.lower_no_trade_buy_boundary, v.frictionless_merton_weight);
        assert_eq!(v.upper_no_trade_sell_boundary, v.frictionless_merton_weight);
        for t in [0.01, 0.5, 5., 100.] {
            let v = no_trade(mu, 0.011, t);
            let pi = v.frictionless_merton_weight;
            let h = (0.25 * pi * (1. - pi)).abs() * (t / 2.).sqrt();
            let b = v.no_trade_zone_width / 2.;
            let delta = 0.011 / (0.25 * t);
            close(v.lower_no_trade_buy_boundary, pi - b);
            close(v.upper_no_trade_sell_boundary, pi + b);
            assert!(b >= delta && b <= delta + h + 1e-14);
            if h == 0. {
                close(b, delta);
            } else {
                close(b - h * (b / h).tanh(), delta);
            }
        }
    }
}

#[test]
fn no_trade_band_retains_small_width_and_cube_root_limits() {
    for k in [1e-300, 1e-30, 0.015] {
        let limit = (3.0_f64 * k / (4. * 2.) * 0.25 * 0.25).cbrt();
        for t in [1e25, 1e280] {
            let v = no_trade(0.0625, k, t);
            close(v.no_trade_zone_width / (2. * limit), 1.);
        }
    }
    let short = no_trade(0.0625, 0.011, 0.5);
    let long = no_trade(0.0625, 0.011, 5.);
    assert!(short.no_trade_zone_width > long.no_trade_zone_width);
}

#[test]
fn no_trade_band_implicit_first_second_and_mixed_risk() {
    type D = Dual2<2>;
    // Construct the spread from the desired scaled boundary z = q b.
    // Here T = 2, sigma = 1/4 and pi = 1/2, so q = 16 and k = (z - tanh z)/32.
    // Round k once from a 95-digit calculation. At small z, subtracting
    // tanh(z) in binary64 contaminates the cancelling mixed derivative.
    for (z, k) in [
        (0.05_f64, 1.3007825662508689e-6),
        (0.4, 0.0006265949295242223),
        (1., 0.0074501826263823475),
        (5., 0.1250028373667939),
    ] {
        let v = z.tanh();
        let out = no_trade(D::from_f64(0.0625), D::variable(k, 0), D::variable(2., 1));
        let width = out.no_trade_zone_width;
        close(width.val, z / 8.);
        let first = 4. / (v * v);
        let second = -256. * (1. - v * v) / v.powi(5);
        close(width.d1[0], first);
        close(width.d2[0][0], second);
        close(width.d1[1], (width.val - 3. * k * first) / 4.);
        close(width.d2[0][1], -(2. * first + 3. * k * second) / 4.);
        let _guard = TapeScope::guard();
        let input = TapeScope::with_active(|tape| tape.input(k));
        let taped = no_trade(
            ql_ad::TapeVar::from_f64(0.0625),
            input,
            ql_ad::TapeVar::from_f64(2.),
        );
        close(
            TapeScope::gradient_from(taped.no_trade_zone_width).gradient(input),
            first,
        );
    }
}

#[test]
fn frictionless_execution_preserves_the_signal_to_variance_ratio() {
    for (variance, gamma) in [(1e250, 1e100), (1e-250, 1e-100)] {
        let a = evaluate_garleanu_pedersen_dynamic_aim_portfolio_execution(
            &GarleanuPedersenAimPortfolioSpec {
                current_position_x_prev: 0.4,
                expected_alpha_return_f: variance * 0.75,
                alpha_mean_reversion_speed_phi: 0.,
                return_variance_sigma2: variance,
                risk_aversion_gamma: gamma,
                proportional_tcost_lambda: 0.,
                discount_rate_rho_d: 0.,
            },
        );
        close(a.optimal_next_period_holding_x * gamma, 0.75);
    }
}

#[test]
fn dynamic_aim_execution_and_two_asset_discount_conventions_agree() {
    for (k, rho) in [(0., 0.2), (0.3, 0.), (0.3, 0.2), (1e15, 0.75)] {
        let r = rho / (1. - rho);
        let v = gp(k, r);
        let a = evaluate_garleanu_pedersen_dynamic_aim_portfolio_execution(
            &GarleanuPedersenAimPortfolioSpec {
                current_position_x_prev: 0.4,
                expected_alpha_return_f: 0.03,
                alpha_mean_reversion_speed_phi: 0.1,
                return_variance_sigma2: 0.04,
                risk_aversion_gamma: 2.,
                proportional_tcost_lambda: k,
                discount_rate_rho_d: r,
            },
        );
        close(a.riccati_trading_rate_a / v.optimal_trading_rate_a, 1.);
        close(a.alpha_decay_aim_multiplier, v.slow_alpha_aim_attenuation);
        for scale in [1., 1e-25, 1e250] {
            let c = [[0.04, 0.01], [0.01, 0.05]].map(|r| r.map(|x| x * scale));
            let (fast, slow) = (
                [0.04, 0.02].map(|x| x * scale),
                [0.03, 0.025].map(|x| x * scale),
            );
            let two =
                evaluate_garleanu_pedersen_dynamic_aim_portfolio(&GarleanuPedersenDynamicAimSpec {
                    current_weights: [0.2, 0.1],
                    fast_alpha_signal: fast,
                    slow_alpha_signal: slow,
                    fast_decay_phi: 0.5,
                    slow_decay_phi: 0.1,
                    covariance_2x2: c,
                    risk_aversion_gamma: 2.,
                    transaction_cost_lambda: k,
                    discount_rate_rho: rho,
                });
            let many = solve_garleanu_pedersen_dynamic_aim_portfolio(
                &GarleanuPedersenDynamicAimPortfolioSpec {
                    covariance: c.map(|r| r.to_vec()).to_vec(),
                    current_weights: vec![0.2, 0.1],
                    slow_alpha_vector: slow.to_vec(),
                    fast_alpha_vector: fast.to_vec(),
                    slow_mean_reversion_phi: 0.1,
                    fast_mean_reversion_phi: 0.5,
                    risk_aversion_gamma: 2.,
                    transaction_cost_kappa: k,
                    discount_rate_r: r,
                },
            );
            close(two.optimal_trading_speed_a / v.optimal_trading_rate_a, 1.);
            close(
                two.fast_signal_attenuation_weight,
                v.fast_alpha_aim_attenuation,
            );
            close(
                two.slow_signal_attenuation_weight,
                v.slow_alpha_aim_attenuation,
            );
            let [x, y] = two.markowitz_unconstrained_target;
            close(2. * (0.04 * x + 0.01 * y), 0.07);
            close(2. * (0.01 * x + 0.05 * y), 0.045);
            let [u, w] = two.aim_portfolio_weights;
            let dx = v.optimal_trading_rate_a * (u - 0.2);
            let dy = v.optimal_trading_rate_a * (w - 0.1);
            let cost = k * (0.04 * dx * dx + 0.02 * dx * dy + 0.05 * dy * dy) / 2.;
            close(many.next_period_optimal_weights[0], 0.2 + dx);
            close(many.next_period_optimal_weights[1], 0.1 + dy);
            close(two.optimal_next_weights[0], 0.2 + dx);
            close(two.optimal_next_weights[1], 0.1 + dy);
            close(
                many.quadratic_transaction_cost / scale / (cost + 1e-30),
                cost / (cost + 1e-30),
            );
            close(
                two.single_step_transaction_cost / scale / (cost + 1e-30),
                cost / (cost + 1e-30),
            );
        }
    }
}

#[test]
fn dynamic_aim_covariance_risk_and_invalid_matrix_tape() {
    fn solve<T: Real>(var: T, fast: T) -> GarleanuPedersenDynamicAimPortfolioReport<T> {
        let f = T::from_f64;
        solve_garleanu_pedersen_dynamic_aim_portfolio(&GarleanuPedersenDynamicAimPortfolioSpec {
            covariance: vec![vec![var]],
            current_weights: vec![f(0.4)],
            slow_alpha_vector: vec![f(0.03)],
            fast_alpha_vector: vec![fast],
            slow_mean_reversion_phi: f(0.1),
            fast_mean_reversion_phi: f(0.5),
            risk_aversion_gamma: f(2.),
            transaction_cost_kappa: f(0.3),
            discount_rate_r: f(0.1),
        })
    }
    let v = solve(Dual2::<2>::variable(0.04, 0), Dual2::variable(0.02, 1));
    let a = v.optimal_trading_rate_a.val;
    let aim = v.aim_portfolio_weights[0].val;
    let risk = 0.15 * a * a * (0.4 * 0.4 - aim * aim);
    close(v.quadratic_transaction_cost.d1[0], risk);
    close(
        v.quadratic_transaction_cost.d2[0][1],
        -0.3 * a * a * aim * v.fast_alpha_aim_attenuation.val / 0.08,
    );
    let _guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(0.04));
    let fast = x * 0.5;
    let bad = -x;
    TapeScope::set_mark();
    let state = || TapeScope::with_active(|t| (t.len(), t.mark()));
    let before = state();
    assert!(solve(bad, fast).quadratic_transaction_cost.val().is_nan());
    assert_eq!(before, state());
    let out = solve(x, ql_ad::TapeVar::from_f64(0.02));
    close(
        TapeScope::gradient_from(out.quadratic_transaction_cost).gradient(x),
        risk,
    );
}

#[test]
fn log_utility_curvature_survives_slow_sharpe_reversion() {
    type D = Dual2<1>;
    let d = D::from_value;
    let v = evaluate_wachter_exact_complete_market_mean_reverting_allocation(
        &WachterMeanRevertingAllocationSpec {
            current_sharpe_ratio_state: d(-0.15),
            long_run_sharpe_ratio: d(0.32),
            sharpe_mean_reversion_speed: d(1e-12),
            return_volatility: d(0.2),
            risk_aversion_gamma: D::variable(1., 0),
            remaining_horizon_years: d(0.5),
        },
    );
    // The limit at kappa = 0 follows by expanding the Riccati solution at γ = 1.
    let u = 0.42 * 0.5;
    close(
        v.total_optimal_equity_weight.d2[0][0],
        -1.5 * (1. - 2. * u + u * u - u * u * u / 3.),
    );
}

#[test]
fn small_spread_mixed_risk_retains_the_finite_horizon_correction() {
    type D = Dual2<2>;
    let w = no_trade(
        D::from_value(0.0625),
        D::variable(1e-15, 0),
        D::variable(1e-3, 1),
    );
    // Implicit derivatives evaluated with 145-decimal-digit arithmetic.
    close(w.no_trade_zone_width.d2[0][1], -3200005.750659153);
}

#[test]
fn strategic_hedges_vanish_at_the_terminal_date_and_log_utility() {
    for (gamma, t) in [(1., 10.), (3., 0.)] {
        let k = evaluate_koijen_rodriguez_sbuelz_momentum_mean_reversion_allocation(
            &KoijenRodriguezSbuelzAllocationSpec {
                momentum_state_signal: 0.02,
                mean_reversion_valuation_signal: 0.04,
                equity_volatility: 0.16,
                relative_risk_aversion: gamma,
                investment_horizon_years: t,
            },
        );
        close(k.momentum_intertemporal_hedge_weight, 0.);
        close(k.mean_reversion_intertemporal_hedge_weight, 0.);
        close(
            k.total_strategic_equity_weight,
            0.06 / (gamma * 0.16 * 0.16),
        );
        let b = evaluate_brennan_schwartz_lagnado_strategic_asset_allocation(
            &BrennanSchwartzLagnadoStrategicAllocationSpec {
                equity_risk_premium: 0.06,
                equity_volatility: 0.16,
                dividend_yield_mean_reversion: 0.2,
                short_rate_mean_reversion: 0.1,
                relative_risk_aversion: gamma,
                horizon_years: t,
            },
        );
        close(b.intertemporal_state_hedging_weight, 0.);
        close(b.strategic_bond_hedge_weight, 0.);
        close(b.strategic_equity_weight, 0.06 / (gamma * 0.16 * 0.16));
    }
    for (gamma, phi) in [(1., 0.8), (3., 0.)] {
        let r = evaluate_campbell_chan_viceira_multivariate_strategic_allocation(
            &CampbellChanViceiraStrategicSpec {
                expected_excess_return: -0.02,
                return_volatility: 0.16,
                relative_risk_aversion: gamma,
                discount_rate_mean_reversion_cov: 0.04,
                predictor_persistence_phi: phi,
            },
        );
        close(r.intertemporal_hedging_demand, 0.);
        close(
            r.total_strategic_equity_weight,
            -0.02 / (gamma * 0.16 * 0.16),
        );
    }
}

#[test]
fn habit_and_labor_risk_are_independent_of_units_and_absent_shocks() {
    for s in [1., 1e-80, 1e200] {
        let h = evaluate_detemple_zapatero_habit_formation_portfolio_hedging(
            &DetempleZapateroHabitPortfolioSpec {
                current_consumption: 4. * s,
                habit_stock_level: 3. * s,
                utility_curvature_gamma: 3.,
                habit_decay_rate: 0.1,
                habit_consumption_sensitivity: 0.02,
                market_sharpe_ratio: 0.4,
                market_volatility: 0.2,
            },
        );
        close(h.surplus_consumption_ratio, 0.25);
        close(h.effective_relative_risk_aversion, 12.);
    }
    for (income, share, rho) in [(0., 0.5, 0.5), (0.1, 0., 0.5), (0.1, 0.2, 1.)] {
        let h = evaluate_heaton_lucas_background_income_risk_portfolio_choice(
            &HeatonLucasBackgroundRiskConfig {
                equity_excess_return: 0.04,
                equity_volatility: 0.2,
                background_income_volatility: income,
                income_equity_correlation: rho,
                background_income_wealth_share: share,
            },
        );
        close(h.background_variance_temperance_crowd_out, 0.);
        close(
            h.correlation_hedging_crowd_out,
            share / (1. - share) * rho * income / 0.2,
        );
    }
    let h = evaluate_viceira_labor_income_retirement_portfolio_choice(
        &ViceiraLaborIncomeRetirementConfig {
            equity_risk_premium: 0.04,
            equity_volatility: 0.2,
            labor_income_shock_volatility: 0.,
            labor_stock_correlation: 0.5,
            retirement_hazard_probability: 0.1,
        },
    );
    close(h.labor_correlation_hedging_adjustment, 0.);
}

#[test]
fn predictable_trading_costs_vanish_without_friction_and_are_nonnegative_on_short_targets() {
    let v = evaluate_balduzzi_lynch_transaction_cost_predictability_allocation(
        &BalduzziLynchTransactionAllocationSpec {
            baseline_excess_return: 0.04,
            predictor_return_slope: 0.05,
            current_predictor_z: -1.,
            return_volatility: 0.2,
            proportional_transaction_cost: 0.,
            risk_aversion_gamma: 2.,
        },
    );
    close(v.no_trade_band_half_width, 0.);
    close(v.transaction_adjusted_weight, v.frictionless_target_weight);
    let r = evaluate_balduzzi_lynch_predictability_transaction_cost_allocation(
        &BalduzziLynchPredictabilityTransactionCostAllocationConfig {
            unconditional_excess_return: 0.04,
            dividend_yield_predictor_state: -1.,
            predictor_return_loading: 0.05,
            return_volatility: 0.2,
            proportional_transaction_cost: 0.01,
            relative_risk_aversion: 2.,
        },
    );
    assert!(r.conditional_target_risky_weight < 0.);
    assert!(r.ignoring_transaction_costs_utility_loss_bps > 0.);
}
