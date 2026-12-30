use ql_ad::{Dual2, Real};
use ql_portfolio::{
    AlmgrenChrissCaraExecutionSpec, CarteaJaimungalAlphaExecutionSpec,
    CarteaJaimungalOrderFlowLiquidationSpec, GueantAlmgrenChrissHyperbolicSpec,
    SchiedSchonebornCaraLiquidationSpec, evaluate_almgren_chriss_cara_optimal_execution as cara,
    evaluate_cartea_jaimungal_order_flow_alpha_optimal_liquidation as initial_flow,
    evaluate_gueant_almgren_chriss_hyperbolic_liquidation as hyperbolic,
    evaluate_schied_schoneborn_cara_illiquid_liquidation as schied,
    solve_cartea_jaimungal_alpha_execution as trajectory,
};

fn close(value: f64, expected: f64) {
    assert!(
        (value - expected).abs() <= 2e-11 * (1. + expected.abs()),
        "{value} vs {expected}"
    );
}

fn integrate(t: f64, f: impl Fn(f64) -> f64) -> f64 {
    let rule = ql_math::quadrature::gauss_legendre(32);
    rule.nodes()
        .iter()
        .zip(rule.weights())
        .map(|(&x, &w)| w * f(t * (x + 1.) * 0.5))
        .sum::<f64>()
        * t
        * 0.5
}

#[test]
fn continuous_cara_reports_minimize_the_same_half_variance_objective() {
    for urgency in [0_f64, 1e-6, 1., 1000.] {
        let lambda = 4. * urgency * urgency;
        let x = 0.4;
        let t = 1.;
        let ac = cara(&AlmgrenChrissCaraExecutionSpec {
            initial_shares_x0: x,
            liquidation_horizon_t: t,
            asset_price_volatility_sigma: 1.,
            temporary_impact_eta: 2.,
            permanent_impact_gamma: 0.,
            cara_risk_aversion_lambda: lambda,
        });
        let g = hyperbolic(&GueantAlmgrenChrissHyperbolicSpec {
            initial_inventory_x0: x,
            horizon_years_t: t,
            temporary_impact_eta: 2.,
            permanent_impact_gamma: 0.,
            asset_volatility_sigma: 1.,
            risk_aversion_lambda: lambda,
        });
        let ss = schied(&SchiedSchonebornCaraLiquidationSpec {
            initial_inventory: x,
            cara_risk_aversion: lambda,
            asset_volatility: 1.,
            temporary_impact_eta: 2.,
            permanent_impact_gamma: 0.,
            horizon_time: t,
        });
        for k in [
            ac.urgency_parameter_kappa,
            g.urgency_parameter_kappa,
            ss.cara_urgency_rate_kappa,
        ] {
            close(k, urgency);
        }
        let (cost, var, speed, mid) = if urgency == 0. {
            (2. * x * x, x * x / 3., -x, 0.5)
        } else if urgency > 500. {
            (x * x * urgency, x * x / (2. * urgency), -x * urgency, 0.)
        } else {
            let path = |u: f64| x * (urgency * (t - u)).sinh() / (urgency * t).sinh();
            let velocity =
                |u: f64| -x * urgency * (urgency * (t - u)).cosh() / (urgency * t).sinh();
            (
                integrate(t, |u| 2. * velocity(u).powi(2)),
                integrate(t, |u| path(u).powi(2)),
                velocity(0.),
                path(t * 0.5) / x,
            )
        };
        close(ss.initial_liquidation_speed, speed);
        close(ss.mid_horizon_inventory_fraction, mid);
        close(ac.mid_horizon_remaining_inventory_ratio, mid);
        close(g.inventory_quartiles_q1_q2_q3[1], x * mid);
        close(ac.implementation_shortfall_variance, var);
        close(g.optimal_shortfall_variance, var);
        close(ac.temporary_impact_expected_cost, cost);
        close(g.optimal_expected_shortfall, cost);
        for value in [
            ac.cara_certainty_equivalent_cost,
            g.optimal_mean_variance_objective,
            ss.certainty_equivalent_shortfall,
        ] {
            close(value, cost + lambda * var * 0.5);
        }
        let twap = x * x * (2. + lambda / 6.);
        close(g.twap_mean_variance_objective, twap);
        close(
            g.ac_utility_gain_over_twap,
            twap - g.optimal_mean_variance_objective,
        );
        assert!(g.ac_utility_gain_over_twap >= 0.);
    }
}

#[test]
fn zero_risk_inventory_and_objective_retain_both_derivative_orders() {
    type D = Dual2<1>;
    let r = hyperbolic(&GueantAlmgrenChrissHyperbolicSpec {
        initial_inventory_x0: D::one(),
        horizon_years_t: D::one(),
        temporary_impact_eta: D::one(),
        permanent_impact_gamma: D::zero(),
        asset_volatility_sigma: D::one(),
        risk_aversion_lambda: D::variable(0., 0),
    });
    let midpoint = r.inventory_quartiles_q1_q2_q3[1];
    close(midpoint.d1[0], -1. / 32.);
    close(midpoint.d2[0][0], 5. / 1536.);
    close(r.optimal_mean_variance_objective.d1[0], 1. / 6.);
    close(r.optimal_mean_variance_objective.d2[0][0], -1. / 90.);
    close(r.ac_utility_gain_over_twap.d2[0][0], 1. / 90.);
}

fn flow() -> CarteaJaimungalAlphaExecutionSpec {
    CarteaJaimungalAlphaExecutionSpec {
        initial_inventory: 2.,
        horizon: 2.,
        num_steps: 8,
        temporary_impact_k: 1.,
        permanent_impact_b: 0.1,
        inventory_penalty_phi: 0.,
        terminal_penalty_a: 0.,
        initial_alpha_signal: 0.3,
        alpha_mean_reversion_kappa: 0.,
        alpha_volatility: 0.4,
    }
}

#[test]
fn zero_terminal_penalty_allows_inventory_to_remain_and_values_brownian_alpha() {
    let mut s = flow();
    for steps in [4, 23] {
        s.num_steps = steps;
        let r = trajectory(&s);
        let t = s.horizon;
        let x = s.initial_inventory;
        let a = s.initial_alpha_signal;
        // I(t) = T-t and Var[alpha(t)] = sigma^2 t.
        let bonus = s.alpha_volatility.powi(2) * t.powi(4) / 48.;
        let deterministic = a * a * t.powi(3) / 12.;
        close(r.value_function_h0_alpha_variance_bonus, bonus);
        close(
            r.expected_execution_cost_net_of_alpha,
            0.2 - x * a * t - deterministic - bonus,
        );
        close(
            r.expected_alpha_capture_pnl,
            x * a * t + 2. * (deterministic + bonus),
        );
        for (i, &u) in r.times.iter().enumerate() {
            close(r.baseline_ac_inventory_trajectory[i], x);
            close(r.inventory_trajectory[i], x + a * u * (2. * t - u) / 4.);
        }
        close(
            r.optimal_trading_rates.iter().sum::<f64>() * t / steps as f64,
            x - r.inventory_trajectory[steps],
        );
    }
}

#[test]
fn envelope_derivative_of_effective_terminal_cost_is_remaining_inventory_squared() {
    type D = Dual2<1>;
    for a in [0., 0.4] {
        let r = trajectory(&CarteaJaimungalAlphaExecutionSpec {
            initial_inventory: D::from_value(2.),
            horizon: D::from_value(2.),
            num_steps: 8,
            temporary_impact_k: D::one(),
            permanent_impact_b: D::from_value(0.1),
            inventory_penalty_phi: D::zero(),
            terminal_penalty_a: D::variable(a, 0),
            initial_alpha_signal: D::zero(),
            alpha_mean_reversion_kappa: D::zero(),
            alpha_volatility: D::zero(),
        });
        let remaining = 2. / (1. + 2. * a);
        let cost = r.expected_execution_cost_net_of_alpha;
        close(r.inventory_trajectory[8].val, remaining);
        close(cost.val, 0.2 + 4. * a / (1. + 2. * a));
        close(cost.d1[0], remaining * remaining);
        close(cost.d2[0][0], -16. / (1. + 2. * a).powi(3));
    }
}

#[test]
fn resonant_order_flow_matches_forced_ode_and_integrated_objective() {
    let mut s = flow();
    s.terminal_penalty_a = 2.;
    s.inventory_penalty_phi = 1.;
    s.alpha_mean_reversion_kappa = 1.;
    let t = s.horizon;
    let x = s.initial_inventory;
    let a = s.initial_alpha_signal;
    // Q''-Q = -alpha_0 exp(-u)/2, Q(0)=x, Q'(T)=-2 Q(T).
    let denom = |u: f64| u.cosh() + 2. * u.sinh();
    let c = -(x * (t.sinh() + 2. * t.cosh()) + a * 0.25 * (1. + t) * (-t).exp()) / denom(t);
    let path = |u: f64| x * u.cosh() + c * u.sinh() + a * 0.25 * u * (-u).exp();
    let speed = |u: f64| -(x * u.sinh() + c * u.cosh() + a * 0.25 * (1. - u) * (-u).exp());
    let signal = initial_flow(&CarteaJaimungalOrderFlowLiquidationSpec {
        initial_inventory_q0: x,
        order_flow_signal_mu0: a,
        signal_mean_reversion_kappa: 1.,
        temporary_impact_k: 1.,
        running_inventory_penalty_phi: 1.,
        terminal_liquidation_penalty_a: 2.,
        horizon_t: t,
    });
    close(signal.optimal_initial_trading_speed, speed(0.));
    let r = trajectory(&s);
    let bonus = integrate(t, |u| {
        let response = integrate(t - u, |v| denom(t - u - v) * (-v).exp()) / denom(t - u);
        response.powi(2) * s.alpha_volatility.powi(2) * (1. - (-2. * u).exp()) / 8.
    });
    close(r.value_function_h0_alpha_variance_bonus, bonus);
    let direct = integrate(t, |u| {
        speed(u).powi(2) + path(u).powi(2) - a * (-u).exp() * path(u)
    });
    close(
        r.expected_execution_cost_net_of_alpha,
        direct + 0.2 + 2. * path(t).powi(2) - bonus,
    );
    close(
        r.expected_alpha_capture_pnl,
        integrate(t, |u| a * (-u).exp() * path(u)) + 2. * bonus,
    );
    for (&u, &q) in r.times.iter().zip(&r.inventory_trajectory) {
        close(q, path(u));
    }
}

#[test]
fn rapid_exponential_impact_keeps_the_first_two_cell_averages() {
    use ql_portfolio::{PropagatorKernelSpec, build_nystrom_propagator_blocks};
    // dt=1, G(t)=b exp(-bt). The diagonal tends to 1, the next cell
    // has weight (1-exp(-b))²/b even when b² itself overflows.
    let b = 1e200;
    let kernel = PropagatorKernelSpec::ExponentialMatrix {
        cross_impact: vec![vec![b]],
        resilience_rate: b,
    };
    let blocks = build_nystrom_propagator_blocks(&kernel, 2., 2).unwrap();
    close(blocks[0][0][0], 1.);
    close(blocks[1][0][0] * b, 1.);
}

#[test]
fn equal_signal_and_inventory_decay_gives_finite_value_at_large_urgency() {
    let mut s = flow();
    s.initial_alpha_signal = 0.;
    s.terminal_penalty_a = 1000.;
    s.alpha_mean_reversion_kappa = 1000.;
    s.inventory_penalty_phi = 1e6;
    let r = trajectory(&s);
    let response = (2. * s.alpha_mean_reversion_kappa).recip();
    // Here D(t)=exp(1000 t) and I(t)=(1-exp(-2000 t))/2000.
    let bonus = s.alpha_volatility.powi(2) * response.powi(3) * (s.horizon - 2.5 * response) / 4.;
    close(r.value_function_h0_alpha_variance_bonus / bonus, 1.);
    close(r.expected_execution_cost_net_of_alpha, 4000.2 - bonus);
    for (&t, &q) in r.times.iter().zip(&r.inventory_trajectory) {
        close(q, 2. * (-1000. * t).exp());
    }
}

fn power_book<T: Real>(q: f64, rho: T, alpha: T) -> ql_portfolio::AlfonsiFruthSchiedLobReport<T> {
    ql_portfolio::solve_alfonsi_fruth_schied_lob_execution(
        &ql_portfolio::AlfonsiFruthSchiedLobSpec {
            total_order_size: T::one(),
            horizon: T::one(),
            num_intervals: 8,
            lob_density_q: T::from_f64(q),
            shape_exponent_alpha: alpha,
            resilience_rho: rho,
        },
    )
}

#[test]
fn flat_books_recover_the_exponential_kernel_for_both_resilience_models() {
    for rho in [0_f64, 1e-14, 1.5, 500.] {
        let q = 1e9;
        let r = power_book(q, rho, 0.);
        let m = -(-rho / 8.).exp_m1();
        let first = 1. / (2. + 7. * m);
        for trades in [&r.volume_resilience_trades, &r.spread_resilience_trades] {
            close(trades[0], first);
            close(trades[8], first);
            close(trades[1], m * first);
            close(trades.iter().sum(), 1.);
        }
        let cost = first * (1. - 0.5 * m);
        close(r.initial_extra_spread_d0 * q, first);
        close(r.spread_resilience_cost * q, cost);
        close(r.volume_resilience_cost * q, cost);
        let twap = (0..9)
            .map(|i: i32| {
                (0..9)
                    .map(|j: i32| (-rho * (i - j).abs() as f64 / 8.).exp())
                    .sum::<f64>()
            })
            .sum::<f64>()
            / 162.;
        close(r.twap_cost_volume_model * q, twap);
        assert!(r.cost_savings_vs_twap >= 0.);
        if rho == 0. {
            assert_eq!(r.cost_savings_vs_twap, 0.);
        } else if rho < 1e-10 {
            // Difference of the first decay moments at zero recovery.
            close(r.cost_savings_vs_twap * q / rho, 0.25 - 5. / 27.);
        }
    }
}

#[test]
fn nested_resilience_risk_matches_the_block_book_solution() {
    use ql_ad::Jet1;
    type J = Jet1<Jet1<Dual2<1>>>;
    // Alfonsi, Fruth and Schied, Corollary 6.1, with eight intervals.
    let b = J::variable(Jet1::variable(Dual2::variable(1., 0)));
    let block = J::one() / (J::from_f64(2.) - (-b).exp_m1() * 7.);
    let report = power_book(1., b * 8., J::zero());
    for trades in [
        report.volume_resilience_trades,
        report.spread_resilience_trades,
    ] {
        let diff = trades[0] - block;
        close(diff.v.dv.d2[0][0], 0.);
        close(diff.dv.dv.d2[0][0], 0.);
    }
}

#[test]
fn nonlinear_books_preserve_liquidation_and_mixed_shape_derivatives() {
    use ql_ad::TapeScope;

    // 100-digit solutions of (15), (21) using the original shape integrals.
    let steep = power_book(1e-8, 1.5, 0.95);
    for trades in [
        &steep.volume_resilience_trades,
        &steep.spread_resilience_trades,
    ] {
        assert!(trades.iter().all(|x| *x > 0.));
        close(trades.iter().sum(), 1.);
    }
    let rho = Dual2::<2>::variable(1.5, 0);
    let alpha = Dual2::variable(0.4, 1);
    let r = power_book(2., rho, alpha);
    close(r.volume_resilience_cost.val, 0.14784837070677284);
    close(r.volume_resilience_cost.d2[0][1], -0.00782647187800886);
    close(r.spread_resilience_cost.val, 0.14962358645378845);
    close(r.spread_resilience_cost.d2[0][1], -0.008951043396237854);
    let guard = TapeScope::guard_with_hessian();
    let (a, b) = TapeScope::with_active(|t| (t.input(1.5), t.input(0.4)));
    let out = power_book(2., a, b).spread_resilience_trades[0];
    let tape = guard.stop().unwrap();
    let (value, gradient, hessian) = tape.value_grad_and_hessian(&out, &[a, b]);
    close(value, 0.315706715812884);
    close(gradient[0], -0.07150058811660866);
    close(hessian[0][1], -0.0013420066212690065);
}

#[test]
fn continuous_impulses_price_the_reported_schedules_and_optimized_risk() {
    use ql_portfolio::{
        GatheralSchiedSlynkoTransientImpactSpec, ObizhaevaWangImpulseExecutionSpec,
        ObizhaevaWangTransientLobExecutionSpec,
        evaluate_gatheral_schied_slynko_transient_impact_execution as gss,
        evaluate_obizhaeva_wang_transient_lob_execution as ow,
        evaluate_obizhaeva_wang_transient_resilience_impulse_block_execution as fixed,
    };
    let c = Dual2::<1>::from_value;
    for (rho, lambda) in [
        (0., 0.),
        (0., 2.),
        (1., 0.),
        (1., 2. / 3.),
        (2., 5.),
        (500., 0.),
    ] {
        let r = ow(&ObizhaevaWangTransientLobExecutionSpec {
            total_order_size_x0: c(1.),
            execution_horizon_t: c(1.),
            lob_depth_density_q0: c(1.),
            permanent_impact_gamma: c(0.),
            lob_resilience_speed_rho: c(rho),
            asset_volatility_sigma: c(1.),
            risk_aversion_lambda: Dual2::variable(lambda, 0),
        });
        let f = fixed(&ObizhaevaWangImpulseExecutionSpec {
            order_size_shares_x0: 1.,
            execution_horizon_t: 1.,
            permanent_price_impact_lambda: 0.,
            transient_lob_impact_kappa: 1.,
            lob_resilience_speed_rho: rho,
            asset_volatility_sigma: 1.,
            inventory_risk_aversion_gamma: lambda,
        });
        let g = gss(&GatheralSchiedSlynkoTransientImpactSpec {
            order_size_shares_x0: 1.,
            execution_horizon_hours_t: 1.,
            transient_impact_coeff_eta: 1.,
            resilience_decay_rate_rho: rho,
            permanent_impact_coeff_gamma: 0.,
            price_volatility_sigma: 1.,
            risk_aversion_lambda: lambda,
        });
        let block = 1. / (rho + 2.);
        let var = integrate(1., |u| (block * (1. + rho * (1. - u))).powi(2));
        close(r.transient_resilience_expected_cost.val, block);
        close(r.resilience_cost_savings.val, 0.5 - block);
        close(f.expected_lob_impact_cost, block);
        close(
            f.risk_adjusted_total_execution_cost,
            block + lambda * var / 2.,
        );
        close(
            g.expected_implementation_shortfall_cost,
            block + lambda * var / 2.,
        );
        let q0 = r.risk_averse_initial_block_trade.val;
        let qt = r.risk_averse_terminal_block_trade.val;
        let objective = r.risk_adjusted_total_cost;
        if rho == 0. && lambda > 0. {
            close(q0, 1.);
            close(qt, 0.);
            close(objective.val, 0.5);
        } else if lambda == 0. {
            close(q0, block);
            close(qt, block);
            close(objective.val, block);
            if rho > 0. {
                close(objective.d1[0], var / 2.);
            }
        } else {
            // Recover the flow from terminal inventory. The marginal cost
            // of a trade at t=0 equals twice the unit-order objective.
            let k = rho * (lambda / (2. * rho + lambda)).sqrt();
            let flow = |u: f64| qt * (k * (k * (1. - u)).sinh() + rho * (k * (1. - u)).cosh());
            close(q0 + qt + integrate(1., flow), 1.);
            let marginal = q0 + qt * (-rho).exp() + integrate(1., |u| flow(u) * (-rho * u).exp());
            close(objective.val * 2., marginal);
            close(
                objective.d1[0] * 2.,
                integrate(1., |u| (qt + integrate(1. - u, |s| flow(s + u))).powi(2)),
            );
            assert!(objective.val < f.risk_adjusted_total_execution_cost);
        }
    }
}

#[test]
fn signed_neutral_execution_accounts_for_both_impulses_and_impact_components() {
    use ql_portfolio::{
        ObizhaevaWangTransientImpactSpec,
        try_evaluate_obizhaeva_wang_transient_impact_v16 as checked,
    };

    for size in [-10., 0., 10.] {
        for rho in [0., 2., 8.] {
            let spec = ObizhaevaWangTransientImpactSpec {
                order_size: size,
                volatility: 0.22,
                liquidity: 0.015,
                resilience: rho,
                horizon: 0.5,
                permanent_impact: 0.00008,
            };
            let r = checked(&spec).unwrap();
            let block = size / (2. + rho * spec.horizon);
            close(2. * block + r.optimal_rate * spec.horizon, size);
            // After the opening block, the flow exactly replaces the
            // decaying displacement. Each block also pays its half impact.
            let flow = r.optimal_rate * spec.horizon;
            let temporary = spec.liquidity * (block * block * 2. + block * flow);
            close(r.temporary_impact, temporary);
            close(
                r.permanent_impact_cost,
                spec.permanent_impact * size * size / 2.,
            );
            close(r.execution_cost, r.permanent_impact_cost + temporary);
            assert!(r.execution_cost >= 0.);
            let opposite = checked(&ObizhaevaWangTransientImpactSpec {
                order_size: -size,
                volatility: 0.,
                ..spec
            })
            .unwrap();
            assert_eq!(r.execution_cost, opposite.execution_cost);
            assert_eq!(r.optimal_rate, -opposite.optimal_rate);
        }
    }
}

#[test]
fn neutral_impact_retains_resilience_risk_and_large_book_units() {
    use ql_portfolio::{
        ObizhaevaWangImpulseExecutionSpec, ObizhaevaWangTransientImpactSpec,
        evaluate_obizhaeva_wang_transient_resilience_impulse_block_execution as impulse,
        try_evaluate_obizhaeva_wang_transient_impact_v16 as checked,
    };

    let c = Dual2::<1>::from_value;
    for rho in [0., 1., 1e17] {
        let r = checked(&ObizhaevaWangTransientImpactSpec {
            order_size: c(1.),
            volatility: c(0.),
            liquidity: c(1.),
            resilience: Dual2::variable(rho, 0),
            horizon: c(1.),
            permanent_impact: c(1.),
        })
        .unwrap();
        let d = 2. + rho;
        close(r.optimal_rate.d1[0] * d.powi(2), 2.);
        close(r.optimal_rate.d2[0][0] * d.powi(3), -4.);
        close(r.temporary_impact.d1[0] * d.powi(2), -1.);
        close(r.temporary_impact.d2[0][0] * d.powi(3), 2.);
        assert_eq!(r.permanent_impact_cost.d1, [0.]);
    }

    // The cash factor rescales a curvature larger than f64::MAX.
    let r = checked(&ObizhaevaWangTransientImpactSpec {
        order_size: c(1e-100),
        volatility: c(0.),
        liquidity: c(1e-200),
        resilience: Dual2::variable(0., 0),
        horizon: c(1e200),
        permanent_impact: c(0.),
    })
    .unwrap();
    close(r.temporary_impact.d2[0][0], 0.25);

    // ρT and Q² exceed the floating-point range. All outputs are finite.
    let large = 2f64.powi(700);
    let r = checked(&ObizhaevaWangTransientImpactSpec {
        order_size: large,
        volatility: 0.,
        liquidity: 1.,
        resilience: large,
        horizon: large,
        permanent_impact: 0.,
    })
    .unwrap();
    close(r.execution_cost, 1.);
    close(r.optimal_rate, 1.);
    let blocks = impulse(&ObizhaevaWangImpulseExecutionSpec {
        order_size_shares_x0: large,
        permanent_price_impact_lambda: 0.,
        transient_lob_impact_kappa: 1.,
        lob_resilience_speed_rho: large,
        execution_horizon_t: large,
        asset_volatility_sigma: 0.,
        inventory_risk_aversion_gamma: 0.,
    });
    close(blocks.endpoint_impulse_block_trade * large, 1.);
    close(blocks.risk_adjusted_total_execution_cost, r.execution_cost);
}

#[test]
fn neutral_validation_and_unrepresentable_results_leave_the_tape_unchanged() {
    use ql_ad::{TapeScope, TapeVar};
    use ql_portfolio::{
        ObizhaevaWangTransientImpactSpec,
        try_evaluate_obizhaeva_wang_transient_impact_v16 as checked,
    };

    let guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| t.input(1.));
    let mut spec = ObizhaevaWangTransientImpactSpec {
        order_size: x,
        volatility: x,
        liquidity: x,
        resilience: x,
        horizon: x,
        permanent_impact: x,
    };
    let before = TapeScope::with_active(|t| t.len());
    spec.validate().unwrap();
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    spec.order_size = TapeVar::from_f64(f64::MAX);
    assert_eq!(
        checked(&spec).unwrap_err(),
        "non-finite transient impact output"
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    spec.order_size = x;
    let cost = checked(&spec).unwrap().execution_cost;
    let (_, d, h) = guard.stop().unwrap().value_grad_and_hessian(&cost, &[x]);
    // The common move gives x³/2 + x³/(2+x²).
    close(d[0], 1.5 + 7. / 9.);
    close(h[0][0], 3. + 20. / 27.);
}

#[test]
fn scaled_recovery_and_risk_select_the_same_endpoint_schedules() {
    use ql_portfolio::{
        GatheralSchiedSlynkoTransientImpactSpec, ObizhaevaWangTransientLobExecutionSpec,
        PredoiuShaikhetShreveOrderBookExecutionSpec,
        evaluate_gatheral_schied_slynko_transient_impact_execution as gss,
        evaluate_obizhaeva_wang_transient_lob_execution as ow,
        evaluate_predoiu_shaikhet_shreve_general_lob_execution as harmonic,
    };

    for (fast, slow, weight) in [(1e180, 1e-180, 1.), (1e-180, 1e180, 0.)] {
        let r = harmonic(&PredoiuShaikhetShreveOrderBookExecutionSpec {
            order_size: 1.,
            horizon: 1.,
            lob_depth_slope: 1.,
            fast_resilience_rate: fast,
            slow_resilience_rate: slow,
            fast_resilience_weight: weight,
        });
        close(r.effective_resilience_rate / 1e180, 1.);
        close(r.minimum_execution_cost * 1e180, 1.);
    }

    // λ/(2κρ+λ) underflows, but z = ρT√(λ/(2κρ+λ)) tends to 1/√2.
    let r = ow(&ObizhaevaWangTransientLobExecutionSpec {
        total_order_size_x0: 1e100,
        execution_horizon_t: 1.,
        lob_depth_density_q0: 1.,
        permanent_impact_gamma: 0.,
        lob_resilience_speed_rho: 1e200,
        asset_volatility_sigma: 1.,
        risk_aversion_lambda: 1e-200,
    });
    let z = std::f64::consts::FRAC_1_SQRT_2;
    close(r.risk_averse_initial_block_trade * 1e100, z / z.tanh());
    close(r.risk_averse_terminal_block_trade * 1e100, z / z.sinh());
    close(r.risk_adjusted_total_cost, z / z.tanh());

    // Price volatility and position units cancel before squaring.
    let g = gss(&GatheralSchiedSlynkoTransientImpactSpec {
        order_size_shares_x0: 1e-200,
        execution_horizon_hours_t: 1.,
        transient_impact_coeff_eta: 1.,
        resilience_decay_rate_rho: 1.,
        permanent_impact_coeff_gamma: 0.,
        price_volatility_sigma: 1e200,
        risk_aversion_lambda: 1.,
    });
    close(g.urgency_hyperbolic_parameter_kappa / 1e200, 1.);
    close(g.expected_implementation_shortfall_cost, 7. / 54.);
}

#[test]
fn equal_interior_buckets_satisfy_discrete_stationarity_and_twap_cost() {
    use ql_portfolio::{
        AlfonsiFruthSchiedExecutionSpec,
        evaluate_alfonsi_fruth_schied_bucket_transient_impact_execution as buckets,
    };
    let c = Dual2::<1>::from_value;
    for n in [1, 2, 8] {
        for (rho, lambda) in [
            (0., 0.),
            (1e-14, 0.),
            (0.1, 0.2),
            (1., 0.),
            (2.5, 0.05),
            (500., 100.),
        ] {
            let r = buckets(&AlfonsiFruthSchiedExecutionSpec {
                parent_order_size_x0: c(1.),
                discrete_intervals_n: c(n as f64),
                lob_resilience_speed_rho: c(rho),
                transient_impact_coeff_eta: c(1.),
                permanent_impact_coeff_gamma: c(0.),
                asset_volatility_sigma: c(1.),
                inventory_risk_aversion_lambda: Dual2::variable(lambda, 0),
                horizon_t: c(1.),
            });
            let mut q = vec![r.optimal_interior_trade_xk.val; n + 1];
            q[0] = r.optimal_initial_bucket_trade_x0.val;
            q[n] = 1. - q[..n].iter().sum::<f64>();
            assert!(q.iter().all(|v| *v >= -1e-14));
            let times: Vec<_> = (0..=n).map(|i| i as f64 / n as f64).collect();
            let mut grad = vec![0.; n + 1];
            let mut twap = 0.;
            let mut variance = 0.;
            for (i, &t) in times.iter().enumerate() {
                for (j, &u) in times.iter().enumerate() {
                    let k = (-rho * (t - u).abs()).exp() + lambda * t.min(u);
                    grad[i] += k * q[j];
                    twap += k;
                    variance += q[i] * t.min(u) * q[j];
                }
            }
            if n > 1 {
                close(grad[1..n].iter().sum::<f64>() / (n - 1) as f64, grad[0]);
            }
            if q[n] > 1e-12 {
                close(grad[n], grad[0]);
            } else {
                assert!(grad[n] >= grad[0] - 1e-12);
            }
            close(r.optimal_afs_execution_cost.val, grad[0] * 0.5);
            close(
                r.optimal_afs_execution_cost.val + r.cost_savings_vs_uniform_twap.val,
                twap / 2. / ((n + 1) as f64).powi(2),
            );
            if rho > 0. {
                close(r.optimal_afs_execution_cost.d1[0], variance * 0.5);
            }
        }
    }
}

#[test]
fn recovered_buckets_keep_the_small_endpoint_fraction() {
    use ql_portfolio::{
        AlfonsiFruthSchiedExecutionSpec,
        evaluate_alfonsi_fruth_schied_bucket_transient_impact_execution as buckets,
    };
    let c = Dual2::<1>::from_value;
    let r = buckets(&AlfonsiFruthSchiedExecutionSpec {
        parent_order_size_x0: Dual2::variable(1e18, 0),
        discrete_intervals_n: c(1e18),
        lob_resilience_speed_rho: c(1e22),
        transient_impact_coeff_eta: c(1.),
        permanent_impact_coeff_gamma: c(0.),
        asset_volatility_sigma: c(1.),
        inventory_risk_aversion_lambda: c(0.),
        horizon_t: c(1.),
    });
    // Full recovery gives X/(N+1) at every date, including the endpoints.
    for q in [
        r.optimal_initial_bucket_trade_x0,
        r.optimal_interior_trade_xk,
    ] {
        close(q.val, 1.);
        close(q.d1[0] * 1e18, 1.);
    }
}

#[test]
fn power_impact_integrates_the_constant_rate_and_preserves_volume_units() {
    use ql_portfolio::{
        BouchaudGatheralSquareRootImpactSpec, GatheralPowerLawImpactSpec,
        evaluate_bouchaud_gatheral_square_root_metaorder_impact as empirical,
        evaluate_gatheral_power_law_no_dynamic_arbitrage_impact as kernel,
    };
    let c = Dual2::<1>::from_value;
    let t = 0.02;
    let q = 1e-4;
    for gamma in [0.5, 0.98] {
        let r = kernel(&GatheralPowerLawImpactSpec {
            metaorder_volume_fraction: c(q),
            impact_concavity_delta: c(0.7),
            resilience_decay_gamma: c(gamma),
            daily_volatility: c(0.02),
            execution_horizon_fraction: Dual2::variable(t, 0),
        });
        let average = r.expected_implementation_shortfall_bps;
        assert!(average.val < r.peak_metaorder_impact_bps.val);
        close(r.no_dynamic_arbitrage_slack.val, gamma - 0.3);
        close(t * average.d1[0] / average.val, 0.3 - gamma);
        if gamma == 0.5 {
            // At time s the integral of the square-root kernel is 2√s.
            let expected = integrate(1., |u| 2. * u * 2. * (u * u * t).sqrt());
            close(average.val, 7500. * 0.02 * (q / t).powf(0.7) * expected);
        }
    }
    for units in [1., 1e-8] {
        let r = empirical(&BouchaudGatheralSquareRootImpactSpec {
            metaorder_shares_q: c(250_000. * units),
            average_daily_volume_adv: c(5_000_000. * units),
            daily_return_volatility_sigma_d: c(0.018),
            y_prefactor_constant: c(0.65),
            impact_concavity_exponent_delta: c(0.5),
            propagator_decay_exponent_beta: c(0.55),
            post_trade_elapsed_ratio_tau_over_t: Dual2::variable(0., 0),
        });
        close(r.volume_participation_fraction.val, 0.05);
        close(r.post_trade_decayed_impact_bps.val, 117. * 0.05_f64.sqrt());
        close(r.permanent_to_peak_retention_ratio.d1[0], -0.55);
    }
}

#[test]
fn harmonic_book_respects_the_order_size_and_nearly_pure_fast_slow_mixtures() {
    use ql_portfolio::{
        PredoiuShaikhetShreveOrderBookExecutionSpec,
        evaluate_predoiu_shaikhet_shreve_general_lob_execution as harmonic,
    };
    for w in [0.001, 0.999] {
        let r = harmonic(&PredoiuShaikhetShreveOrderBookExecutionSpec {
            order_size: 0.0001,
            horizon: 1.,
            lob_depth_slope: 0.42,
            fast_resilience_rate: 4.,
            slow_resilience_rate: 0.8,
            fast_resilience_weight: w,
        });
        let rho = 1. / (w / 4. + (1. - w) / 0.8);
        close(r.effective_resilience_rate, rho);
        close(
            r.optimal_boundary_impulse_trade * 2. + r.optimal_interior_trading_rate,
            0.0001,
        );
        close(r.minimum_execution_cost / 1e-8, 0.42 / (2. + rho));
    }
}

#[test]
fn bucket_penalty_ties_and_tiny_gains_do_not_need_a_twap_fallback() {
    use ql_portfolio::{
        BouchaudWebsterPropagatorImpactSpec, try_solve_bouchaud_webster_execution_v16 as solve,
    };
    let c = Dual2::<1>::from_value;
    let mut s = BouchaudWebsterPropagatorImpactSpec {
        metaorder_size_q: c(0.1),
        daily_volume_vd: c(100.),
        daily_volatility_sigma: c(0.2),
        y_prefactor: c(1.),
        propagator_exponent_beta: c(0.),
        propagator_scale_g0: c(0.1),
        regularization_tau0: c(1.),
        temporary_impact_eta: c(1.),
        risk_aversion_lambda: c(0.02),
        horizon: c(2.),
        num_slices: 2,
    };
    let tie = solve(&s).unwrap();
    close(tie.optimal_u_shaped_trades[0].val, 0.05);
    assert_eq!(
        tie.optimal_propagator_cost.val,
        tie.twap_propagator_cost.val
    );
    s.num_slices = 3;
    s.horizon = c(3.);
    // The only nonconstant risk term is λ q_middle²/2. Total size fixes both edge trades.
    for rate in [0., 1e-20, 1e-10, 0.2] {
        let lambda = Dual2::<1>::variable(rate, 0);
        s.risk_aversion_lambda = lambda;
        let r = solve(&s).unwrap();
        let gain = r.propagator_cost_savings_vs_twap;
        let expected = lambda * lambda * 0.01 / (lambda * 2. + 6.) / 9.;
        if rate > 0. {
            assert!((gain.val / expected.val - 1.).abs() < 1e-13);
        }
        close(gain.d1[0], expected.d1[0]);
        close(gain.d2[0][0], expected.d2[0][0]);
    }
}

#[test]
fn signed_execution_costs_and_risk_are_independent_of_share_units() {
    use ql_portfolio::{
        AlmgrenChrissSpec, MultiAssetAlmgrenChrissSpec, try_almgren_chriss_execution as scalar,
        try_multi_asset_almgren_chriss_execution as multi,
    };
    type D = Dual2<1>;
    let c = D::from_value;
    let x = D::variable(-2., 0);
    let eval = |unit: f64| {
        let eta = c(1. / unit / unit);
        let sigma = c(1. / unit);
        let gamma = eta * 0.25;
        let g = hyperbolic(&GueantAlmgrenChrissHyperbolicSpec {
            initial_inventory_x0: x * unit,
            horizon_years_t: c(1.),
            asset_volatility_sigma: sigma,
            temporary_impact_eta: eta,
            permanent_impact_gamma: gamma,
            risk_aversion_lambda: c(2.),
        });
        let a = scalar(&AlmgrenChrissSpec {
            initial_inventory: x * unit,
            horizon: c(1.),
            num_steps: 4,
            volatility: sigma,
            temporary_impact: eta,
            permanent_impact: gamma,
            risk_aversion: c(2.),
        })
        .unwrap();
        let b = multi(&MultiAssetAlmgrenChrissSpec {
            initial_inventory: vec![x * unit, c(1.)],
            horizon: c(1.),
            num_steps: 4,
            covariance: vec![vec![eta, sigma * 0.25], vec![sigma * 0.25, c(1.)]],
            temporary_impact: vec![vec![eta, sigma * 0.1], vec![sigma * 0.1, c(1.)]],
            permanent_impact: vec![vec![gamma, c(0.)], vec![c(0.), c(0.25)]],
            risk_aversion: c(2.),
        })
        .unwrap();
        [
            g.optimal_mean_variance_objective,
            g.optimal_shortfall_variance,
            a.mean_variance_utility,
            a.cost_variance,
            a.trade_schedule[0] / unit,
            b.mean_variance_utility,
            b.cost_variance,
            b.trade_schedule[0][0] / unit,
            b.trade_schedule[0][1],
        ]
    };
    let base = eval(1.);
    for unit in [1e-154, 1e130, 1e155] {
        for (r, expected) in eval(unit).into_iter().zip(base) {
            close(r.val, expected.val);
            close(r.d1[0], expected.d1[0]);
            close(r.d2[0][0], expected.d2[0][0]);
        }
    }
}

#[test]
fn permanent_cross_impact_depresses_the_later_execution_price_in_the_affected_row() {
    use ql_portfolio::{
        MultiAssetAlmgrenChrissSpec, try_multi_asset_almgren_chriss_execution as solve,
    };
    let c = Dual2::<1>::from_value;
    let identity = vec![vec![c(1.), c(0.)], vec![c(0.), c(1.)]];
    let g = Dual2::variable(1., 0);
    let mut s = MultiAssetAlmgrenChrissSpec {
        initial_inventory: vec![c(1.), c(1.)],
        horizon: c(2.),
        num_steps: 2,
        covariance: identity.clone(),
        temporary_impact: identity,
        permanent_impact: vec![vec![c(0.), g], vec![c(0.), c(0.)]],
        risk_aversion: c(0.),
    };
    let r = solve(&s).unwrap();
    let [a, b] = [&r.trade_schedule[0], &r.trade_schedule[1]];
    // If the first trade is (u,v), the only permanent charge is g v (1−u).
    // Minimizing this and the four squared trades gives u=(2+g)/(4+g), v=1−u.
    close(a[0].val, 0.6);
    close(a[0].d1[0], 0.08);
    close(a[0].d2[0][0], -0.032);
    close(a[1].val, 0.4);
    let cash = a[0] * a[0] + a[1] * a[1] + b[0] * b[0] + b[1] * b[1] + g * a[1] * b[0];
    close(cash.val, 1.2);
    close(r.expected_cost.val, cash.val);
    close(r.expected_cost.d1[0], cash.d1[0]);
    close(r.expected_cost.d2[0][0], cash.d2[0][0]);
    s.num_steps = 1;
    s.permanent_impact[0][0] = g * 8.;
    let one = solve(&s).unwrap();
    assert_eq!(one.expected_cost.into_parts(), c(1.).into_parts());
}

#[test]
fn a_small_inventory_still_carries_price_risk_in_the_second_period() {
    use ql_portfolio::{AlmgrenChrissSpec, try_almgren_chriss_execution};
    let s = AlmgrenChrissSpec {
        initial_inventory: 1.,
        horizon: 2.,
        num_steps: 2,
        volatility: 1e90,
        temporary_impact: 1.,
        permanent_impact: 0.,
        risk_aversion: 1.,
    };
    let r = try_almgren_chriss_execution(&s).unwrap();
    close(r.inventory_schedule[1] / 1e-180, 1.);
    close(r.cost_variance / 1e-180, 1.);
    for (quantity, volatility, time, impact, risk, variance) in [
        (1., 1e100, 2e-100, 1., 1e200, 1e-300),
        (1e150, 1e10, 2e-30, 1e-40, 0., 2.5e289),
        (1e-150, 1e-10, 2e30, 1e40, 0., 2.5e-291),
    ] {
        let r = try_almgren_chriss_execution(&AlmgrenChrissSpec {
            initial_inventory: quantity,
            horizon: time,
            volatility,
            temporary_impact: impact,
            risk_aversion: risk,
            ..s
        })
        .unwrap();
        close(r.cost_variance / variance, 1.);
    }
}

fn dark<T: Real>(
    x: T,
    eta: f64,
    intensity: f64,
    risk: T,
    fee: T,
) -> ql_portfolio::MitchellPedersenKratzDarkPoolSpiralReport<T> {
    use ql_portfolio::{
        MitchellPedersenKratzDarkPoolSpiralSpec,
        evaluate_mitchell_pedersen_slow_capital_and_kratz_dark_pool as route,
    };
    let c = T::from_f64;
    route(&MitchellPedersenKratzDarkPoolSpiralSpec {
        initial_inventory_shares: x,
        reference_price: c(1.),
        execution_horizon_days: c(1.),
        daily_volatility: c(1.),
        lit_temporary_impact_eta: c(eta),
        lit_permanent_impact_gamma: c(0.),
        risk_aversion_lambda: risk,
        dark_pool_poisson_intensity: c(intensity),
        dark_pool_adverse_selection_bps: fee * 1e4,
        specialist_immediate_capital: c(1.),
        slow_moving_external_capital: c(1.),
        capital_arrival_speed_beta: c(1.),
    })
}

#[test]
fn dark_arrival_probability_and_expected_executed_share_differ() {
    use ql_portfolio::{DarkLitRoutingSpec, try_optimal_dark_lit_execution};
    let checked = try_optimal_dark_lit_execution(&DarkLitRoutingSpec {
        initial_inventory: 1.,
        horizon: 1.,
        num_steps: 8,
        volatility: 1.,
        lit_temporary_impact: 1.,
        lit_permanent_impact: 0.,
        risk_aversion: 0.,
        dark_fill_intensity: 1.,
    })
    .unwrap();
    let speed = 1. / 1_f64.exp_m1();
    close(checked.expected_total_cost, speed);
    let base = dark(1., 1., 1., 0., 0.);
    close(base.initial_dark_pool_submission_size, 1.);
    close(
        base.initial_lit_trading_rate,
        checked.lit_trading_rate_schedule[0],
    );
    close(
        base.kratz_schoneborn_dark_lit_cost,
        checked.expected_total_cost,
    );
    close(base.expected_dark_pool_fill_fraction, 1. - speed);
    let none = dark(3., 0.1, 0., 0., 0.);
    assert_eq!(none.dark_pool_cost_reduction_pct, 0.);
    let large = dark(1e160, 1e-30, 1., 0., 0.);
    close(large.kratz_schoneborn_dark_lit_cost / 1e290, speed);
    for side in [-1., 1.] {
        // Kratz (71)–(72). The charge 0.2 leaves 0.1 in the lit venue.
        let r = dark(side, 1., 1., 0., 0.2);
        close(r.initial_dark_pool_submission_size, side * 0.9);
        close(r.initial_lit_trading_rate, side * (0.1 + 0.9 * speed));
        close(r.expected_dark_pool_fill_fraction, 0.9 * (1. - speed));
        close(r.kratz_schoneborn_dark_lit_cost, 1. - 0.81 * (1. - speed));
    }
    let c = Dual2::<1>::from_value;
    let lit = dark(c(1.), 1., 0., Dual2::variable(0., 0), c(0.));
    close(lit.almgren_chriss_lit_only_cost.d1[0], 1. / 3.);
    close(lit.almgren_chriss_lit_only_cost.d2[0][0], -2. / 45.);
    let rapid = dark(c(1.), 1., 3., c(1e6), Dual2::variable(0., 0));
    let expected = 3. / ((1e6_f64 + 2.25).sqrt() + 1.5);
    close(rapid.expected_dark_pool_fill_fraction.val, expected);
    close(rapid.kratz_schoneborn_dark_lit_cost.d1[0], expected);
}

#[test]
fn adverse_selection_cost_and_fill_risk_over_the_three_routing_regions() {
    use ql_ad::{TapeScope, TapeVar};
    // Kratz Figure 2 parameters. Integrate (69) directly at 75 decimal digits,
    // including the lit cost of the residual inventory after a dark fill.
    for (q, cost, rate, fraction) in [
        (0.2, 0.14839191367030803, 0.29678382734061606, 0.),
        (
            0.3,
            0.3335710938450885,
            0.43932608089429476,
            0.013588443914558025,
        ),
        (
            1.2,
            3.554981191594126,
            0.9612384230511868,
            0.5593882687004713,
        ),
    ] {
        type D = Dual2<2>;
        let r = dark(
            D::variable(q, 0),
            2.5,
            3.,
            D::from_value(4.),
            D::variable(2., 1),
        );
        let v = r.kratz_schoneborn_dark_lit_cost;
        close(v.val, cost);
        close(r.initial_lit_trading_rate.val, rate);
        close(r.expected_dark_pool_fill_fraction.val, fraction);
        close(v.d1[0], 5. * rate);
        close(v.d1[1], q * fraction);
        close(v.d2[0][1], 5. * r.initial_lit_trading_rate.d1[1]);
        let guard = TapeScope::guard_with_hessian();
        let [x, fee] = TapeScope::with_active(|g| [g.input(q), g.input(2.)]);
        let w = dark(x, 2.5, 3., TapeVar::from_f64(4.), fee).kratz_schoneborn_dark_lit_cost;
        let (_, g, h) = guard.stop().unwrap().value_grad_and_hessian(&w, &[x, fee]);
        for i in 0..2 {
            close(g[i], v.d1[i]);
            for j in 0..2 {
                close(h[i][j], v.d2[i][j]);
            }
        }
    }
    // Just inside the no-order boundary, the period of dark submission
    // is short. Both mixed derivatives still follow the envelope identities.
    type D = Dual2<2>;
    for (theta, risk, fee, order) in [
        (1200., 1., 2. * 0.9999 / 1_f64.tanh(), 1e-4),
        (0.001, 0.0001, 2.0000666662222266, 0.),
    ] {
        let r = dark(
            D::variable(1., 0),
            1.,
            theta,
            D::from_value(risk),
            D::variable(fee, 1),
        );
        let v = r.kratz_schoneborn_dark_lit_cost;
        close(r.initial_dark_pool_submission_size.val, order);
        close(v.d2[0][1], 2. * r.initial_lit_trading_rate.d1[1]);
        close(v.d2[1][1], r.expected_dark_pool_fill_fraction.d1[1]);
    }
}

#[test]
fn interval_rates_keep_tiny_signals_and_the_zero_time_limit() {
    let mut s = flow();
    s.initial_inventory = 1e10;
    s.initial_alpha_signal = 1e-8;
    for t in [1., 1e-16] {
        s.horizon = t;
        let r = trajectory(&s);
        // Q'' = −α/(2k), Q'(T) = 0 for zero running and terminal costs.
        for (i, &tilt) in r.alpha_speculative_tilt_rates.iter().enumerate() {
            let frac = 1. - (i as f64 + 0.5) / s.num_steps as f64;
            close(tilt / (t * s.initial_alpha_signal), -0.5 * frac);
            close(
                r.optimal_trading_rates[i] / (t * s.initial_alpha_signal),
                -0.5 * frac,
            );
        }
    }
    type D = Dual2<1>;
    let c = D::from_value;
    let r = trajectory(&CarteaJaimungalAlphaExecutionSpec {
        initial_inventory: c(2.),
        horizon: D::variable(0., 0),
        num_steps: 4,
        temporary_impact_k: c(1.),
        permanent_impact_b: c(0.),
        inventory_penalty_phi: c(0.),
        terminal_penalty_a: c(0.5),
        initial_alpha_signal: c(0.8),
        alpha_mean_reversion_kappa: c(0.),
        alpha_volatility: c(0.),
    });
    for (i, &rate) in r.optimal_trading_rates.iter().enumerate() {
        let frac = 1. - (i as f64 + 0.5) / 4.;
        // The baseline is 1/(1+T/2). The tilted rate adds
        // −0.4 T (frac − T/4/(1+T/2)).
        close(rate.val, 1.);
        close(rate.d1[0], -0.5 - 0.4 * frac);
        close(rate.d2[0][0], 0.7);
    }
}

#[test]
fn schedule_independent_impact_cannot_hide_a_unique_trade_list() {
    use ql_portfolio::{
        BouchaudWebsterPropagatorImpactSpec, try_solve_bouchaud_webster_execution_v16 as solve,
    };
    let mut s = BouchaudWebsterPropagatorImpactSpec {
        metaorder_size_q: 7.,
        daily_volume_vd: 100.,
        daily_volatility_sigma: 0.2,
        y_prefactor: 1.,
        propagator_exponent_beta: 0.,
        propagator_scale_g0: 1e20,
        regularization_tau0: 1.,
        temporary_impact_eta: 1.,
        risk_aversion_lambda: 0.,
        horizon: 3.,
        num_slices: 3,
    };
    let flat = solve(&s).unwrap();
    close(flat.optimal_propagator_cost / 1e20, 24.5);
    for trade in flat.optimal_u_shaped_trades {
        close(trade, 7. / 3.);
    }
    // G(lag) = 1e20 − lag/2 to working precision, so only the centered
    // kernel with diagonal 3 and adjacent entries 1/2 affects the optimizer.
    s.propagator_exponent_beta = 0.5;
    s.propagator_scale_g0 = 1e30;
    s.regularization_tau0 = 1e20;
    let r = solve(&s).unwrap();
    for (x, y) in r.optimal_u_shaped_trades.iter().zip([2.5, 2., 2.5]) {
        close(*x, y);
    }
    close(r.propagator_cost_savings_vs_twap, 7. / 36.);
}

#[test]
fn linear_permanent_impact_round_trip_and_one_way_cost_use_currency_units() {
    use ql_portfolio::{
        HubermanStanzlNoManipulationSpec,
        evaluate_huberman_stanzl_no_price_manipulation_impact as assess,
    };
    for (buy, sell) in [(0.8, 0.2), (0.2, 0.8), (0.5, 0.5)] {
        for n in [2, 17] {
            for risk in [0., 0.4] {
                let s = HubermanStanzlNoManipulationSpec {
                    order_quantity: 3.,
                    permanent_buy_slope: buy,
                    permanent_sell_slope: sell,
                    temporary_impact_slope: 0.2,
                    volatility: 0.5,
                    risk_aversion: risk,
                    num_slices: n as f64,
                    execution_horizon: 2.,
                };
                let r = assess(&s);
                let trip = |sign: f64| {
                    let mut cash = 0.;
                    let mut price = 100.;
                    for direction in [sign, -sign] {
                        for _ in 0..n {
                            let size = 3. * direction / n as f64;
                            let impact = size * if size > 0. { buy } else { sell };
                            cash -= size * (price + impact * 0.5 + 0.2 * size * n as f64 / 2.);
                            price += impact;
                        }
                    }
                    cash
                };
                close(r.round_trip_manipulation_bound, trip(1.).max(trip(-1.)));
                let k = (risk * 0.25 / 0.2).sqrt();
                let temp = if risk == 0. {
                    0.9
                } else {
                    integrate(2., |u| {
                        0.2 * (3. * k * (k * (2. - u)).cosh() / (k * 2.).sinh()).powi(2)
                    })
                };
                close(r.urgency_decay_rate, k);
                close(r.manipulation_free_execution_cost, 0.5 * 0.5 * 9. + temp);
            }
        }
    }
}

#[test]
fn the_bare_propagator_reconstructs_completion_and_recovery_from_discrete_trades() {
    use ql_portfolio::{
        BouchaudGefenPottersWyartPropagatorSpec,
        evaluate_bouchaud_gefen_potters_wyart_propagator_impact as assess,
    };

    for n in [1, 2, 13, 120, 10_000] {
        let count = f64::from(n);
        for gamma in [0_f64, 0.46, 1_f64.next_down(), 1.] {
            let beta = (1. - gamma) / 2.;
            let kernel = |j| 4.2 * f64::from(j).powf(-beta);
            let sum = (1..=n).map(kernel).sum::<f64>();
            let drop = (1..=n)
                .map(|j| -kernel(j) * (-beta * (count / f64::from(j)).ln_1p()).exp_m1())
                .sum::<f64>();
            for (spread, rate) in [(0., 0.), (3.5, 0.18), (3.5, 9.)] {
                let r = assess(&BouchaudGefenPottersWyartPropagatorSpec {
                    order_sign_correlation_gamma: gamma,
                    bare_single_trade_impact_bps: 4.2,
                    metaorder_trade_count: count,
                    market_maker_relaxation_kappa: rate,
                    market_maker_spread_bps: spread,
                });
                close(r.terminal_lag_propagator_bps, kernel(n));
                close(r.cumulative_metaorder_impact_bps, sum + 0.5 * spread);
                let relief = drop - 0.5 * spread * (-rate * count).exp_m1();
                if relief > 0. {
                    close(r.post_metaorder_relaxation_bps / relief, 1.);
                } else {
                    assert_eq!(r.post_metaorder_relaxation_bps, 0.);
                }
            }
        }
    }

    // Differentiate the Hurwitz-zeta extension through fractional N.
    let c = Dual2::<1>::from_value;
    let r = assess(&BouchaudGefenPottersWyartPropagatorSpec {
        order_sign_correlation_gamma: c(0.46),
        bare_single_trade_impact_bps: c(4.2),
        metaorder_trade_count: Dual2::variable(120.25, 0),
        market_maker_relaxation_kappa: c(0.),
        market_maker_spread_bps: c(0.),
    });
    let y = r.cumulative_metaorder_impact_bps;
    close(y.val, 186.85383587084533);
    close(y.d1[0], 1.1511696660817397);
    close(y.d2[0][0], -0.0025740252906291308);
    close(r.post_metaorder_relaxation_bps.d1[0], 0.3918941628982248);
}

#[test]
fn information_surprise_changes_permanent_cost_only_and_preserves_quote_units() {
    use ql_portfolio::{
        SadkaIlliquidityImpactSpec, evaluate_sadka_illiquidity_permanent_variable_impact as impact,
    };
    let c = Dual2::<1>::from_value;
    for scale in [1., 1e-12, 1e-200, 1e200] {
        let r = impact(&SadkaIlliquidityImpactSpec {
            order_size_thousands: c(0.0002),
            unexpected_order_flow_share: Dual2::variable(0.999, 0),
            permanent_variable_slope: c(scale * 0.01),
            transitory_variable_slope: c(scale * 0.02),
            fixed_half_spread_cost: c(scale * 1e-6),
            reference_price: c(scale * 0.25),
        });
        close(r.permanent_variable_impact_bps.val, 0.07992);
        close(r.permanent_variable_impact_bps.d1[0], 0.08);
        close(r.transitory_liquidity_impact_bps.val, 0.2);
        assert_eq!(r.transitory_liquidity_impact_bps.d1, [0.]);
        close(r.permanent_variable_impact_share.val, 0.07992 / 0.27992);
    }
}

#[test]
fn the_block_discount_preserves_fractional_shares_and_sub_dollar_prices() {
    use ql_portfolio::{
        SubramanianJarrowLiquidityDiscountSpec,
        evaluate_subramanian_jarrow_liquidity_discount_block_execution_horizon as value,
    };
    let c = Dual2::<1>::from_value;
    let s = SubramanianJarrowLiquidityDiscountSpec {
        block_shares: Dual2::variable(0.5, 0),
        execution_impact_coefficient: c(1e-8),
        asset_volatility: c(0.01),
        trader_risk_aversion: c(0.05),
        mark_to_market_price: c(0.5),
    };
    let r = value(&s);
    let mark = r.liquidation_adjusted_block_value / r.liquidity_discount_factor;
    close(mark.val, 0.25);
    close(mark.d1[0], 0.5);
    let tiny = value(&SubramanianJarrowLiquidityDiscountSpec {
        block_shares: c(1e-8),
        ..s
    });
    assert!(tiny.liquidity_haircut_pct.val > 0.);
    close(
        tiny.liquidity_haircut_pct.val / (2e-8 * r.liquidity_haircut_pct.val),
        1.,
    );
}

#[test]
fn block_scenarios_preserve_small_sizes_and_leave_unidentified_statistics_unavailable() {
    use ql_portfolio::{
        ChakravartyStealthTradingSpec, ChanLakonishokTradePackageConfig,
        SaarBlockImpactAsymmetryConfig,
        evaluate_chakravarty_medium_size_stealth_trading_price_impact as stealth,
        evaluate_chan_lakonishok_institutional_trade_package_price_impact as package,
        evaluate_saar_institutional_order_flow_search_price_impact as asymmetry,
    };
    for q in [0., 1e-6, 0.005] {
        let a = stealth(&ChakravartyStealthTradingSpec {
            order_size_k_shares: q,
            institutional_flow_share: 0.6,
            information_asymmetry_volatility: 0.01,
            retail_noise_liquidity_depth: 0.05,
        });
        close(
            a.permanent_stealth_impact_bps,
            28. * 0.2 * 0.6 * (1. + 1.4 * a.stealth_medium_size_weight) * q.sqrt(),
        );
        assert!(a.cumulative_stealth_price_impact_share.is_nan());
        assert!(a.optimal_stealth_slice_k_shares.is_nan());
        let b = package(&ChanLakonishokTradePackageConfig {
            package_to_daily_volume_ratio: q,
            package_duration_days: 1.,
            manager_urgency_turnover_score: 0.,
            market_cap_liquidity_depth: 0.1,
        });
        close(b.open_to_close_package_impact_bps, 640. * q.sqrt());
        close(
            b.permanent_package_impact_bps + b.post_package_liquidity_reversal_bps,
            b.open_to_close_package_impact_bps,
        );
        assert!(b.buy_minus_sell_package_asymmetry_bps.is_nan());
        let r = asymmetry(&SaarBlockImpactAsymmetryConfig {
            block_trade_size: q,
            favorable_signal_prior_prob: 0.9,
            institutional_holding_fraction: 0.9,
            prior_price_run_up_index: 0.,
        });
        close(
            r.block_buy_permanent_impact_bps,
            18. * q.sqrt() * 0.9 * 1.08,
        );
        close(r.buy_to_sell_impact_ratio, 1.08 / 1.125);
    }
}

#[test]
fn block_routing_keeps_small_cost_differences_and_normalizes_extreme_weights() {
    use ql_portfolio::{
        BarclayWarnerStealthTradingConfig, MadhavanChengBlockExecutionSpec,
        SeppiUpstairsBlockEquilibriumConfig,
        evaluate_barclay_warner_stealth_trading_medium_lot_concentration as classify,
        evaluate_madhavan_cheng_upstairs_downstairs_block_liquidity as route,
        evaluate_seppi_upstairs_block_market_equilibrium_price_impact as screened,
    };
    let r = route(&MadhavanChengBlockExecutionSpec {
        normalized_block_size: 1e-18,
        liquidity_reputation_credibility: 0.5,
        downstairs_adverse_selection_slope: 2.,
        upstairs_search_commission_bps: 4.,
    });
    close(r.upstairs_information_savings_bps / 1e-18, 0.68);
    let s = screened(&SeppiUpstairsBlockEquilibriumConfig {
        block_order_size_lots: 0.025,
        fundamental_volatility_bps: 0.1,
        upstairs_reputation_penalty_bps: 0.,
        dealer_inventory_cost_bps_per_lot: 0.,
        downstairs_kyle_lambda_bps_per_lot: 0.01,
    });
    close(s.upstairs_temporary_inventory_discount_bps, 0.);
    close(
        s.upstairs_permanent_information_impact_bps,
        0.35 * 0.025 * 0.01,
    );
    for intensity in [0., 2000.] {
        let b = classify(&BarclayWarnerStealthTradingConfig {
            private_information_intensity: intensity,
            small_lot_fixed_ticket_cost_bps: 0.,
            large_block_detection_penalty_bps: 0.,
            medium_size_trade_count_share: 0.001,
        });
        let med = b.medium_lot_cumulative_price_change_share;
        close(med, if intensity == 0. { 0.001 } else { 1. });
        close(
            med + b.small_lot_price_change_share + b.large_block_price_change_share,
            1.,
        );
        close(b.medium_lot_disproportionate_impact_ratio, med / 0.001);
    }
}

#[test]
fn search_and_recovery_clocks_start_at_zero() {
    use ql_portfolio::{
        HolthausenLeftwichMayersBlockSpeedSpec, KeimMadhavanUpstairsBlockLeakageSpec,
        evaluate_holthausen_leftwich_mayers_block_speed_permanent_temporary as recovery,
        evaluate_keim_madhavan_upstairs_block_information_leakage_impact as leakage,
    };
    let c = Dual2::<1>::from_value;
    for t in [0., 1e-18, 2.] {
        let a = leakage(&KeimMadhavanUpstairsBlockLeakageSpec {
            block_fraction_shares_outstanding: c(1e-4),
            upstairs_search_days: Dual2::variable(t, 0),
            information_leakage_intensity: c(0.01),
            stock_return_volatility: c(0.02),
            dealer_inventory_risk_aversion: c(0.),
        });
        let y = a.pre_trade_information_leakage_bps;
        close(y.d1[0], 0.00096 * (-0.01 * t).exp());
        close(y.val, -0.096 * (-0.01 * t).exp_m1());
        if t == 1e-18 {
            assert!(y.val > 0.);
        }
        assert_eq!(a.temporary_liquidity_compensation_bps.val, 0.);
        let b = recovery(&HolthausenLeftwichMayersBlockSpeedSpec {
            block_to_adv_ratio: 1e-4,
            post_block_elapsed_trades: t,
            specialist_recovery_speed: 0.01,
            seller_initiated_asymmetry_weight: 1.,
            information_signal_ratio: 0.,
        });
        close(b.initial_block_print_impact_bps, 0.54);
        close(b.total_remaining_impact_at_k_bps, 0.54 * (-0.01 * t).exp());
    }
}

#[test]
fn imbalance_fit_and_price_ladder_are_invariant_to_flow_units() {
    use ql_portfolio::{
        ContKukanovStoikovOrderFlowImbalanceConfig,
        evaluate_cont_kukanov_stoikov_limit_order_book_impact as assess,
    };
    let spec = ContKukanovStoikovOrderFlowImbalanceConfig {
        bid_net_order_flow: 1e200,
        ask_net_order_flow: 0.,
        average_queue_depth: 1.,
        impact_proportionality_coeff: 1.,
        depth_scaling_exponent: 1.,
    };
    let r = assess(&spec);
    close(r.ofi_linear_r_squared, 1. / 1.02);
    for unit in [1e-300, 1., 1e308] {
        let v = assess(&ContKukanovStoikovOrderFlowImbalanceConfig {
            bid_net_order_flow: unit,
            average_queue_depth: unit,
            ..spec
        });
        close(v.ofi_linear_r_squared, 1. / 1.2);
        for (price, expected) in v
            .depth_ladder_price_changes_ticks
            .into_iter()
            .zip([2., 1., 0.5, 0.25])
        {
            close(price, expected);
        }
    }
    let v = assess(&ContKukanovStoikovOrderFlowImbalanceConfig {
        bid_net_order_flow: 1e300,
        average_queue_depth: 1e300,
        depth_scaling_exponent: 1.5,
        ..spec
    });
    close(v.predicted_mid_price_change_ticks * 1e150, 1.);

    let v = assess(&ContKukanovStoikovOrderFlowImbalanceConfig {
        bid_net_order_flow: 3.,
        ask_net_order_flow: 1.,
        average_queue_depth: 2.,
        depth_scaling_exponent: 1100.,
        ..spec
    });
    // The full-depth price underflows while (D/2)^(-λ) is exactly one.
    assert_eq!(v.depth_ladder_price_changes_ticks, [2., 0., 0., 0.]);

    // The unscaled OFI itself need not fit for every price to be finite.
    let v = assess(&ContKukanovStoikovOrderFlowImbalanceConfig {
        bid_net_order_flow: 1e308,
        ask_net_order_flow: -1e308,
        average_queue_depth: 1e308,
        ..spec
    });
    close(v.ofi_linear_r_squared, 4. / 4.22);
    close(v.predicted_mid_price_change_ticks, 2.);
    close(v.depth_ladder_price_changes_ticks[3], 0.5);
}

#[test]
fn block_costs_keep_size_and_rate_factors_together_at_extreme_scales() {
    use ql_portfolio::{
        ChanLakonishokTradePackageConfig, HolthausenLeftwichMayersBlockSpeedSpec,
        KeimMadhavanUpstairsBlockLeakageSpec, SaarBlockImpactAsymmetryConfig,
        SeppiUpstairsBlockEquilibriumConfig,
        evaluate_chan_lakonishok_institutional_trade_package_price_impact as package,
        evaluate_holthausen_leftwich_mayers_block_speed_permanent_temporary as recovery,
        evaluate_keim_madhavan_upstairs_block_information_leakage_impact as leakage,
        evaluate_saar_institutional_order_flow_search_price_impact as asymmetry,
        evaluate_seppi_upstairs_block_market_equilibrium_price_impact as screened,
    };
    for q in [0_f64, 1e-300] {
        let r = leakage(&KeimMadhavanUpstairsBlockLeakageSpec {
            block_fraction_shares_outstanding: q,
            upstairs_search_days: 1e300,
            information_leakage_intensity: 0.,
            stock_return_volatility: 1e200,
            dealer_inventory_risk_aversion: 1.,
        });
        close(
            r.temporary_liquidity_compensation_bps * 1e47,
            1.6 * (q * 1e300).sqrt(),
        );
        let s = asymmetry(&SaarBlockImpactAsymmetryConfig {
            block_trade_size: q,
            favorable_signal_prior_prob: 0.5,
            institutional_holding_fraction: 0.5,
            prior_price_run_up_index: 515.,
        });
        let sell = if q == 0. {
            0.
        } else {
            (721. + 0.5 * q.ln()).exp() * 9. * 0.825
        };
        close(s.block_sell_permanent_impact_bps, sell);
    }
    let p = package(&ChanLakonishokTradePackageConfig {
        package_to_daily_volume_ratio: 1e300,
        package_duration_days: 1.,
        manager_urgency_turnover_score: 1e200,
        market_cap_liquidity_depth: 1e300,
    });
    close(p.open_to_close_package_impact_bps, 2.88e51);

    // exp(−750) rounds to zero before multiplication.
    let s = screened(&SeppiUpstairsBlockEquilibriumConfig {
        block_order_size_lots: 1e300,
        fundamental_volatility_bps: 1.,
        upstairs_reputation_penalty_bps: 750.,
        dealer_inventory_cost_bps_per_lot: 0.,
        downstairs_kyle_lambda_bps_per_lot: 1e8,
    });
    let r = recovery(&HolthausenLeftwichMayersBlockSpeedSpec {
        block_to_adv_ratio: 1e300,
        post_block_elapsed_trades: 750.,
        specialist_recovery_speed: 1.,
        seller_initiated_asymmetry_weight: 0.5,
        information_signal_ratio: 0.,
    });
    close(
        s.upstairs_permanent_information_impact_bps / (3.5e307_f64.ln() - 750.).exp(),
        1.,
    );
    close(
        r.residual_temporary_effect_at_k_bps / (3.6e151_f64.ln() - 750.).exp(),
        1.,
    );
}
