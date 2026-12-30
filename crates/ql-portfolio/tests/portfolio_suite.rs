mod common;

mod allocation_suite {
    use ql_portfolio::{
        AllocationError, BoxConstrainedMarkowitzSpec, box_constrained_markowitz_weights,
        equal_risk_contribution_weights, euler_risk_contributions, risk_budgeting_weights,
        try_box_constrained_markowitz_weights,
    };

    #[test]
    fn concentration_caps_accept_zero_risk_and_reject_invalid_hedges() {
        use ql_ad::Dual;
        use ql_portfolio::KalkbrenerAxiomaticAllocationSpec;
        let c = Dual::<1>::from_value;
        let mut s = KalkbrenerAxiomaticAllocationSpec {
            expected_return: c(-0.03),
            volatility: c(0.),
            correlation: c(-1.),
            risk_aversion: c(0.),
            capital: c(1e6),
            concentration_limit: c(0.5),
        };
        assert!(s.validate().is_ok());
        s.correlation.d[0] = f64::NAN;
        assert!(s.validate().is_err());
        s.correlation = c(1.01);
        assert!(s.validate().is_err());
        s.correlation = c(0.2);
        s.concentration_limit = c(-0.1);
        assert!(s.validate().is_err());
    }

    #[test]
    fn cash_allocations_and_diversification_survive_extreme_weight_scales() {
        use ql_ad::Dual;
        use ql_portfolio::{
            KalkbrenerAxiomaticAllocationSpec, evaluate_kalkbrener_axiomatic_allocation,
        };
        let c = Dual::<1>::from_value;
        let close = |got: f64, expected: f64| {
            assert!((got / expected - 1.).abs() < 1e-14, "{got} vs {expected}")
        };
        for (mu, vol, gamma, capital, amount) in [
            (1e-300, 1e-100, 1e200, 1e300, 1.),
            (-1e-300, 1e100, 1e-300, 1e200, -1.),
            (1e-100, 1e130, 1., 1e200, 1e-160),
            (100., 0.07, 1., 100., 50.),
        ] {
            let rho = 1_f64.next_down() * f64::signum(amount);
            let r = evaluate_kalkbrener_axiomatic_allocation(&KalkbrenerAxiomaticAllocationSpec {
                expected_return: c(mu),
                volatility: c(vol),
                correlation: c(rho),
                risk_aversion: c(gamma),
                capital: Dual::variable(1., 0) * capital,
                concentration_limit: c(0.5),
            });
            for (cash, expected) in [
                (r.optimal_allocation, amount),
                (r.risk_contribution, amount * vol * rho),
                (r.return_contribution, amount * mu),
                (
                    r.diversification_benefit,
                    amount.abs() * vol * (1. - rho.abs()),
                ),
            ] {
                close(cash.val, expected);
                close(cash.d[0], expected);
            }
        }
        // A volatility exposure can still be payable when its amount rounds to zero.
        let r = evaluate_kalkbrener_axiomatic_allocation(&KalkbrenerAxiomaticAllocationSpec {
            expected_return: c(1e-50),
            volatility: c(1e90),
            correlation: c(0.5),
            risk_aversion: c(1.),
            capital: Dual::variable(1., 0) * 1e-110,
            concentration_limit: c(0.5),
        });
        assert_eq!(r.optimal_allocation.val, 0.);
        close(r.risk_contribution.val, 5e-251);
        close(r.diversification_benefit.d[0], 5e-251);
    }

    #[test]
    fn risk_parity_matches_budget_contributions() {
        let cov = vec![vec![0.04, 0.01], vec![0.01, 0.09]];
        let w = equal_risk_contribution_weights(&cov);
        let (sigma, rc) = euler_risk_contributions(&cov, &w);
        assert!(sigma > 0.0);
        assert!((rc[0] - rc[1]).abs() < 1e-12);
        let custom = risk_budgeting_weights(&cov, &[0.25, 0.75]);
        let (_, rc2) = euler_risk_contributions(&cov, &custom);
        assert!((rc2[0] / (rc2[0] + rc2[1]) - 0.25).abs() < 1e-10);
    }

    #[test]
    fn common_covariance_preserves_binding_weights_and_their_risk() {
        use ql_ad::Dual2;
        let c = Dual2::<2>::from_value;
        let covariance = [[21., 4., 0.], [4., 3., 1.], [0., 1., 2.]];
        for offset in [0., 2_f64.powi(36)] {
            let shift = Dual2::variable(offset, 0);
            let result = try_box_constrained_markowitz_weights(&BoxConstrainedMarkowitzSpec {
                covariance: covariance.map(|r| r.map(|x| shift + x).to_vec()).to_vec(),
                expected_returns: vec![c(-4.), c(-15.), c(-4.)],
                risk_aversion: c(1.),
                lower_bounds: vec![c(0.); 3],
                upper_bounds: vec![c(0.375), c(0.875), Dual2::variable(0.875, 1)],
            })
            .unwrap();
            for (w, (weight, slope)) in result.iter().zip([(0.125, -1.), (0., 0.), (0.875, 1.)]) {
                assert!((w.val - weight).abs() < 1e-12, "{result:?}");
                assert_eq!(w.d1, [0., slope]);
                assert_eq!(w.d2, [[0.; 2]; 2]);
            }
        }
    }

    #[test]
    fn robust_markowitz_prices_a_nearly_hedged_rank_one_factor() {
        use ql_ad::Dual2;
        use ql_portfolio::{RobustMarkowitzSpec, try_robust_markowitz_weights};
        let fixed = Dual2::<1>::from_value;
        for (a, b, mu) in [
            (2_f64, 3., 0.9),
            (2., 3., 4.75),
            (10., 20., 29.73333333333333),
        ] {
            let v = a + b;
            // Solve directly for factor exposure u = (a+b)*x-b without squaring the book.
            let (mut lo, mut hi) = (-b, a);
            for _ in 0..100 {
                let u = (lo + hi) * 0.5;
                let slope = 2. * (u + b) / v - 1. - mu + v * u / u.hypot(1e-8);
                if slope > 0. {
                    hi = u;
                } else {
                    lo = u;
                }
            }
            let u = (lo + hi) * 0.5;
            let norm = u.hypot(1e-8);
            let d1 = 1. / (2. + v * v * 1e-16 / norm.powi(3));
            let d2 = 3. * v.powi(3) * 1e-16 * u * d1.powi(3) / norm.powi(5);
            let x = try_robust_markowitz_weights(&RobustMarkowitzSpec {
                covariance: vec![vec![fixed(1.), fixed(0.)], vec![fixed(0.), fixed(1.)]],
                return_uncertainty_cov: vec![
                    vec![fixed(a * a), fixed(-a * b)],
                    vec![fixed(-a * b), fixed(b * b)],
                ],
                expected_returns: vec![Dual2::variable(mu, 0), fixed(0.)],
                risk_aversion: fixed(1.),
                uncertainty_radius: fixed(1.),
                lower_bounds: vec![fixed(0.); 2],
                upper_bounds: vec![fixed(1.); 2],
            })
            .unwrap()[0];
            assert!((x.val - (u + b) / v).abs() < 1e-13, "{x:?}");
            assert!((x.d1[0] / d1 - 1.).abs() < 1e-5, "{x:?} versus {d1}");
            assert!((x.d2[0][0] / d2 - 1.).abs() < 1e-5, "{x:?} versus {d2}");
        }
        // Move the factor itself. A 60-digit implicit solve of the same
        // reduced derivative gives the sensitivities with respect to a.
        let a = Dual2::variable(2., 0);
        let x = try_robust_markowitz_weights(&RobustMarkowitzSpec {
            covariance: vec![vec![fixed(1.), fixed(0.)], vec![fixed(0.), fixed(1.)]],
            return_uncertainty_cov: vec![vec![a * a, -a * 3.], vec![-a * 3., fixed(9.)]],
            expected_returns: vec![fixed(4.75), fixed(0.)],
            risk_aversion: fixed(1.),
            uncertainty_radius: fixed(1.),
            lower_bounds: vec![fixed(0.); 2],
            upper_bounds: vec![fixed(1.); 2],
        })
        .unwrap()[0];
        assert!((x.d1[0] + 0.120000004638224).abs() < 1e-8);
        assert!((x.d2[0][0] - 0.048000010822874).abs() < 1e-7);
    }

    #[test]
    fn risk_parity_with_two_assets_is_independent_of_correlation() {
        use ql_ad::Dual2;
        let c = Dual2::<1>::from_value;
        for rho in [-0.9999999999, -0.9999999, 0., 0.9] {
            let cross = Dual2::variable(rho, 0) * 0.06;
            let cov = [vec![c(0.04), cross], vec![cross, c(0.09)]];
            let w = ql_portfolio::try_risk_budgeting_weights(&cov, &[c(0.5); 2]).unwrap();
            assert!((w[0].val - 0.6).abs() < 1e-14);
            assert_eq!(w[0].d1, [0.]);
            assert_eq!(w[0].d2, [[0.]]);
        }
    }

    #[test]
    fn cvar_cash_translation_keeps_threshold_risk_and_asset_allocation() {
        use ql_ad::Dual2;
        use ql_portfolio::{MeanCvarSpec, try_mean_cvar_weights};
        let c = Dual2::<2>::from_value;
        let solve = |loss: f64| {
            let shift = Dual2::variable(loss, 0);
            try_mean_cvar_weights(&MeanCvarSpec {
                scenario_returns: vec![vec![-shift - 1., -shift], vec![-shift, -shift - 2.]],
                expected_returns: vec![Dual2::variable(0.1, 1), c(0.)],
                risk_aversion: c(1.),
                confidence: 0.96,
                smoothing_eps: 1e-5,
                lower_bounds: vec![c(0.); 2],
                upper_bounds: vec![c(1.); 2],
            })
            .unwrap()
        };
        let base = solve(0.);
        for shift in [-1e12, 1e8, 1e11, 1e12] {
            let result = solve(shift);
            assert_eq!(result.weights.len(), base.weights.len());
            for (a, b) in result.weights.iter().zip(&base.weights) {
                assert_eq!(a.into_parts(), b.into_parts());
            }
            for (x, y) in [
                (result.cvar, base.cvar),
                (result.var_threshold, base.var_threshold),
            ] {
                assert_eq!(x.val, y.val + shift);
                assert_eq!(x.d1, [1., y.d1[1]]);
                assert_eq!(x.d2, [[0., 0.], [0., y.d2[1][1]]]);
            }
        }
    }

    #[test]
    fn checked_allocations_reject_invalid_covariances_in_any_units() {
        use ql_portfolio::*;
        for scale in [1.0, 1e-16] {
            for cov in [
                vec![vec![scale, 2. * scale], vec![2. * scale, scale]],
                vec![vec![scale, 0.5 * scale], vec![0., scale]],
            ] {
                assert!(try_markowitz_minimum_variance_weights(&cov).is_err());
                assert!(try_markowitz_tangency_weights(&cov, &[1., 1.]).is_err());
                assert!(try_risk_budgeting_weights(&cov, &[0.5, 0.5]).is_err());
                assert!(
                    try_robust_markowitz_weights(&RobustMarkowitzSpec {
                        covariance: vec![vec![1., 0.], vec![0., 1.]],
                        return_uncertainty_cov: cov.clone(),
                        expected_returns: vec![0., 0.],
                        risk_aversion: 1.,
                        uncertainty_radius: 0.1,
                        lower_bounds: vec![0., 0.],
                        upper_bounds: vec![1., 1.],
                    })
                    .is_err()
                );
                assert!(
                    try_kelly_fractional_allocation(&KellyAllocationSpec {
                        expected_returns: vec![0.06, 0.06],
                        covariance: cov,
                        risk_free_rate: 0.02,
                        max_kelly_fraction: 1.,
                        max_drawdown_limit: 0.2,
                        drawdown_tail_prob: 0.05,
                    })
                    .is_err()
                );
            }
        }
    }

    #[test]
    fn unconstrained_weights_are_invariant_to_units_and_keep_curvature() {
        use ql_ad::Dual2;
        use ql_portfolio::{
            try_markowitz_minimum_variance_weights, try_markowitz_tangency_weights,
        };
        for scale in [1e-200, 1., 1e16, 1e200] {
            let fixed = Dual2::<1>::from_value;
            let var = Dual2::variable(4., 0);
            let cov = [vec![var * scale, fixed(0.)], vec![fixed(0.), fixed(scale)]];
            // First weight for a diagonal covariance is c / (variance + c).
            for (c, weights) in [
                (1., try_markowitz_minimum_variance_weights(&cov).unwrap()),
                (
                    2.,
                    try_markowitz_tangency_weights(&cov, &[fixed(2.), fixed(1.)]).unwrap(),
                ),
            ] {
                let d: f64 = 4. + c;
                assert!((weights[0].val - c / d).abs() < 1e-13);
                assert!((weights[0].d1[0] + c / d.powi(2)).abs() < 1e-13);
                assert!((weights[0].d2[0][0] - 2. * c / d.powi(3)).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn risk_parity_keeps_a_nearly_offsetting_pair_and_its_correlation_risk() {
        use ql_ad::{Dual2, Real, TapeScope};
        use ql_portfolio::try_risk_budgeting_weights;
        let c = Dual2::<1>::from_value;
        for scale in [1., 1e-240, 1e240] {
            for gap in [1e-8, 1e-10, 1e-12] {
                let rho = Dual2::variable(gap - 1., 0);
                let x = rho * scale;
                let v = c(scale);
                let z = c(0.);
                let cov = [vec![v, x, z], vec![x, v, z], vec![z, z, v]];
                let w = try_risk_budgeting_weights(&cov, &[c(1.); 3]).unwrap();
                // Equal risk implies w0 = w1 and v*w2² = (v+x)*w0².
                let s = ((v + x) / scale).sqrt();
                let expected = s / (s + 2.);
                assert!((w[0].val - w[1].val).abs() < 1e-14);
                assert!((w[2].val / expected.val - 1.).abs() < 1e-10);
                assert!((w[2].d1[0] / expected.d1[0] - 1.).abs() < 1e-10);
                assert!((w[2].d2[0][0] / expected.d2[0][0] - 1.).abs() < 1e-10);
            }
        }
        let _scope = TapeScope::guard();
        let [v, x, z] = TapeScope::with_active(|t| [t.input(1.), t.input(-1.), t.input(0.)]);
        let before = TapeScope::with_active(|t| t.len());
        let singular = [vec![v, x, z], vec![x, v, z], vec![z, z, v]];
        assert_eq!(
            try_risk_budgeting_weights(&singular, &[v; 3]),
            Err(AllocationError::SingularCovariance)
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
        let rho = TapeScope::with_active(|t| t.input(1e-10 - 1.));
        let cov = [vec![v, rho, z], vec![rho, v, z], vec![z, z, v]];
        let w = try_risk_budgeting_weights(&cov, &[v; 3]).unwrap();
        let s = (1. + rho.val()).sqrt();
        let slope = TapeScope::gradient_from(w[2]).gradient(rho);
        assert!((slope * s * (2. + s).powi(2) - 1.).abs() < 1e-10);
    }

    #[test]
    fn two_asset_risk_parity_handles_disparate_volatilities() {
        for rho in [-0.3, 0.0, 0.8] {
            let cov = [vec![1e-20, rho * 1e-10], vec![rho * 1e-10, 1.]];
            for budget in [1., 1e308] {
                let w = ql_portfolio::try_risk_budgeting_weights(&cov, &[budget; 2]).unwrap();
                assert!((w[0] + w[1] - 1.).abs() < 1e-14);
                assert!((w[1] / w[0] - 1e-10).abs() < 1e-22);
            }
        }
    }

    #[test]
    fn risk_parity_keeps_a_small_positive_budget() {
        let cov = [vec![1., 0.5], vec![0.5, 1.]];
        let w = ql_portfolio::try_risk_budgeting_weights(&cov, &[1e-20, 1.]).unwrap();
        let (sigma, rc) = euler_risk_contributions(&cov, &w);
        assert!((rc[0] / sigma / 1e-20 - 1.).abs() < 1e-12);
    }

    #[test]
    fn robust_markowitz_solves_the_ellipsoidal_penalty_and_its_risk() {
        use ql_ad::{Dual2, Real};
        use ql_portfolio::{RobustMarkowitzSpec, try_robust_markowitz_weights};
        let fixed = Dual2::<1>::from_value;
        let one = fixed(1.);
        let zero = fixed(0.);
        let d = fixed(1e-8);
        for r in [0., 0.9, 1., 1.1] {
            let radius = Dual2::variable(r, 0);
            let w = try_robust_markowitz_weights(&RobustMarkowitzSpec {
                covariance: vec![vec![one, zero], vec![zero, one]],
                return_uncertainty_cov: vec![vec![one, zero], vec![zero, d]],
                expected_returns: vec![zero, zero],
                risk_aversion: one,
                uncertainty_radius: radius,
                lower_bounds: vec![zero, zero],
                upper_bounds: vec![one, one],
            })
            .unwrap();
            // Dollar neutrality of a swap between the two assets leaves the budget fixed.
            let (x, y) = (w[0], w[1]);
            assert!(x.val > 0. && y.val > 0.);
            assert!((x.val + y.val - 1.).abs() < 1e-13);
            let norm = (x * x + d * y * y + 1e-16).sqrt();
            let g = x - y + radius * (x - d * y) / norm;
            assert!(g.val.abs() < 1e-11, "radius={r}, residual={g:?}");
            assert!(g.d1[0].abs() < 1e-9, "radius={r}, residual={g:?}");
            assert!(g.d2[0][0].abs() < 1e-6, "radius={r}, residual={g:?}");
        }
    }

    #[test]
    fn robust_markowitz_brackets_on_the_penalized_problem() {
        use ql_portfolio::{RobustMarkowitzSpec, try_robust_markowitz_weights};
        let identity = vec![vec![1., 0.], vec![0., 1.]];
        // Either term can be constant on the budget plane. The other
        // still selects the equal split uniquely.
        for (covariance, return_uncertainty_cov) in [
            (vec![vec![1.; 2]; 2], identity.clone()),
            (identity, vec![vec![1e6; 2]; 2]),
        ] {
            let w = try_robust_markowitz_weights(&RobustMarkowitzSpec {
                covariance,
                return_uncertainty_cov,
                expected_returns: vec![0.; 2],
                risk_aversion: 1.,
                uncertainty_radius: 1.,
                lower_bounds: vec![0.; 2],
                upper_bounds: vec![1.; 2],
            })
            .unwrap();
            assert!((w[0] - 0.5).abs() < 1e-12);
        }
    }

    #[test]
    fn kelly_weights_track_cash_and_disparate_risky_assets() {
        use ql_portfolio::{KellyAllocationSpec, try_kelly_fractional_allocation};
        let spec = KellyAllocationSpec {
            expected_returns: vec![0.02],
            covariance: vec![vec![0.04]],
            risk_free_rate: 0.02,
            max_kelly_fraction: 1.,
            max_drawdown_limit: 0.2,
            drawdown_tail_prob: 0.05,
        };
        let cash = try_kelly_fractional_allocation(&spec).unwrap();
        assert_eq!(cash.cash_weight, 1.);
        assert_eq!(cash.portfolio_volatility, 0.);
        assert_eq!(cash.expected_log_growth_rate, 0.02);
        let risky = try_kelly_fractional_allocation(&KellyAllocationSpec {
            expected_returns: vec![1e-20, 1.],
            covariance: vec![vec![1e-20, 0.], vec![0., 1.]],
            risk_free_rate: 0.,
            ..spec
        })
        .unwrap();
        for w in risky.weights {
            assert!((w - risky.effective_kelly_fraction).abs() < 1e-14);
        }
    }

    #[test]
    fn kelly_drawdown_limits_bind_without_clipping_valid_tail_inputs() {
        use ql_ad::Dual2;
        use ql_portfolio::{KellyAllocationSpec, try_kelly_fractional_allocation};
        let c = Dual2::<2>::from_value;
        let solve = |d, beta| {
            try_kelly_fractional_allocation(&KellyAllocationSpec {
                expected_returns: vec![c(0.04)],
                covariance: vec![vec![c(0.04)]],
                risk_free_rate: c(0.),
                max_kelly_fraction: c(1.5),
                max_drawdown_limit: Dual2::variable(d, 0),
                drawdown_tail_prob: Dual2::variable(beta, 1),
            })
        };
        for (d, beta) in [(0.001, 1e-6), (1e-20, 0.05), (0.25, 1e-18)] {
            let f = solve(d, beta).unwrap().effective_kelly_fraction;
            // At a binding cap, the implied tail probability is (1 - d)^(2/f - 1).
            let log_floor = -(-d).ln_1p();
            let denominator = log_floor - beta.ln();
            assert!(((2. / f.val - 1.) * log_floor + beta.ln()).abs() < 1e-13);
            let slope_d = -2. * beta.ln() / ((1. - d) * denominator.powi(2));
            let slope_beta = f.val / (beta * denominator);
            assert!((f.d1[0] / slope_d - 1.).abs() < 1e-13);
            assert!((f.d1[1] / slope_beta - 1.).abs() < 1e-13);
        }
        // A loose cap leaves the unconstrained growth optimum unchanged.
        assert_eq!(
            solve(0.9, 0.5)
                .unwrap()
                .effective_kelly_fraction
                .into_parts(),
            c(1.).into_parts()
        );
        for x in [-0.1, 0., 1., 1.1] {
            assert!(solve(x, 0.05).is_err());
            assert!(solve(0.2, x).is_err());
        }
    }

    #[test]
    fn kelly_capital_arrival_uses_calendar_days_and_preserves_initial_discount() {
        use ql_ad::Dual2;
        use ql_portfolio::{
            BussetiBoydRiskConstrainedKellySpec, solve_busseti_boyd_risk_constrained_kelly as solve,
        };
        let fixed = Dual2::<1>::from_value;
        let mut s = BussetiBoydRiskConstrainedKellySpec {
            excess_return_means: vec![fixed(0.04)],
            covariance: vec![vec![fixed(0.04)]],
            risk_free_rate: fixed(0.02),
            drawdown_floor_alpha: fixed(0.8),
            max_drawdown_prob_beta: fixed(0.5),
            specialist_immediate_capital: fixed(100.),
            slow_moving_external_capital: fixed(200.),
            capital_arrival_rate: fixed(2_f64.ln()),
            dislocation_horizon_years: fixed(0.),
            forced_liquidation_notional: fixed(10.),
        };
        let now = solve(&s);
        let initial = now.initial_fire_sale_dislocation_bps.val;
        assert!(initial > 0.);
        assert_eq!(now.horizon_fire_sale_discount_bps.val, initial);
        assert!((now.half_life_capital_recovery_days.val - 365.).abs() < 1e-12);

        for scale in [1e-12, 1e-240, 8e305] {
            let unit = Dual2::variable(1., 0) * scale;
            let changed_units = solve(&BussetiBoydRiskConstrainedKellySpec {
                specialist_immediate_capital: unit * 100.,
                slow_moving_external_capital: unit * 200.,
                forced_liquidation_notional: unit * 10.,
                dislocation_horizon_years: fixed(2.),
                ..s.clone()
            });
            // After two half-lives 25% remains against 250 of available capital.
            for (bps, expected) in [
                (changed_units.initial_fire_sale_dislocation_bps, initial),
                (changed_units.horizon_fire_sale_discount_bps, initial / 10.),
            ] {
                assert!((bps.val / expected - 1.).abs() < 1e-13);
                assert!(bps.d1[0].abs() < 1e-12 && bps.d2[0][0].abs() < 1e-12);
            }
        }

        s.dislocation_horizon_years = fixed(1.);
        let later = solve(&s);
        assert_eq!(later.initial_fire_sale_dislocation_bps.val, initial);
        // Half of the dislocation remains, and specialist capital has doubled.
        assert!((later.horizon_fire_sale_discount_bps.val - initial / 4.).abs() < 1e-12);
        s.capital_arrival_rate = fixed(0.);
        let stalled = solve(&s);
        assert_eq!(stalled.horizon_fire_sale_discount_bps.val, initial);
        assert_eq!(stalled.half_life_capital_recovery_days.val, f64::INFINITY);

        s.capital_arrival_rate = fixed(1e-20);
        s.slow_moving_external_capital = fixed(1e22);
        let thin = solve(&s);
        assert!((thin.horizon_fire_sale_discount_bps.val / initial - 0.5).abs() < 1e-14);
        s.max_drawdown_prob_beta = fixed(1e-20);
        let lambda = solve(&s).drawdown_risk_aversion_lambda.val;
        assert!((lambda * 0.8_f64.ln() - 1e-20_f64.ln()).abs() < 1e-13);

        s.excess_return_means[0] = Dual2::variable(0., 0);
        let cash = solve(&s);
        assert_eq!(cash.constrained_portfolio_volatility.val, 0.);
        assert_eq!(cash.initial_fire_sale_dislocation_bps.val, 0.);
        let curvature = 2. * 1e4 * 10. / 100. * cash.kelly_fraction_kappa.val.powi(2) / 0.04;
        assert!((cash.initial_fire_sale_dislocation_bps.d2[0][0] - curvature).abs() < 1e-10);
        assert_eq!(
            cash.full_kelly_expected_log_growth.val,
            s.risk_free_rate.val
        );
        assert_eq!(
            cash.constrained_kelly_expected_log_growth.val,
            s.risk_free_rate.val
        );
    }

    #[test]
    fn smoothed_cvar_solves_the_threshold_even_in_small_tails() {
        use ql_ad::Dual2;
        use ql_portfolio::{MeanCvarSpec, try_mean_cvar_weights};
        let fixed = Dual2::<1>::from_value;
        let loss = Dual2::variable(0.03, 0);
        for confidence in [0.9, 0.999, 0.99999] {
            let eps = 0.01;
            let result = try_mean_cvar_weights(&MeanCvarSpec {
                scenario_returns: vec![vec![-loss]],
                expected_returns: vec![fixed(0.)],
                risk_aversion: fixed(1.),
                confidence,
                smoothing_eps: eps,
                lower_bounds: vec![fixed(0.)],
                upper_bounds: vec![fixed(1.)],
            })
            .unwrap();
            // For a constant loss the smooth hinge stationarity equation inverts directly.
            let tail = 1. - confidence;
            let threshold =
                loss.val + eps * (confidence - tail) / (2. * (confidence * tail).sqrt());
            let cvar = loss.val + eps * (confidence / tail).sqrt();
            assert!((result.var_threshold.val - threshold).abs() < 1e-11);
            assert!((result.cvar.val - cvar).abs() < 1e-11);
            assert!((result.cvar.d1[0] - 1.).abs() < 1e-12);
            assert!(result.cvar.d2[0][0].abs() < 1e-12);
        }
    }

    #[test]
    fn mean_cvar_respects_the_budget_and_solves_the_two_asset_tradeoff() {
        use ql_ad::{Dual2, Real};
        use ql_portfolio::{MeanCvarSpec, try_mean_cvar_weights};
        let fixed = Dual2::<1>::from_value;
        let premium = Dual2::variable(0.1, 0);
        let mut s = MeanCvarSpec {
            scenario_returns: vec![vec![fixed(-1.), fixed(0.)], vec![fixed(0.), fixed(-2.)]],
            expected_returns: vec![premium, fixed(0.)],
            risk_aversion: fixed(1.),
            confidence: 0.6,
            smoothing_eps: 1e-5,
            lower_bounds: vec![fixed(0.); 2],
            upper_bounds: vec![fixed(1.); 2],
        };
        // The two hinge slopes sum to 0.8 and satisfy p1 - 2 p2 = 0.8 * premium.
        let inverse = |p: Dual2<1>| (p - 0.5) * 1e-5 / (p * (fixed(1.) - p)).sqrt();
        let p1 = (premium + 2.) * (0.8 / 3.);
        let expected = (inverse(p1) - inverse(fixed(0.8) - p1) + 2.) / 3.;
        let x = try_mean_cvar_weights(&s).unwrap().weights[0];
        assert!((x.val - expected.val).abs() < 1e-12);
        assert!((x.d1[0] - expected.d1[0]).abs() < 1e-11);
        assert!((x.d2[0][0] - expected.d2[0][0]).abs() < 1e-10);

        s.scenario_returns = vec![vec![fixed(0.); 2]];
        for cash in [0., 0.02] {
            s.expected_returns = vec![fixed(cash), fixed(cash + 1e-6)];
            let w = try_mean_cvar_weights(&s).unwrap().weights;
            assert!((w[1].val - 1.).abs() < 1e-13);
        }
    }

    #[test]
    fn mean_cvar_solves_all_three_free_asset_marginals() {
        let losses = [1., 2., 3.];
        let s = ql_portfolio::MeanCvarSpec {
            scenario_returns: vec![vec![-1., 0., 0.], vec![0., -2., 0.], vec![0., 0., -3.]],
            expected_returns: vec![0.01; 3],
            risk_aversion: 1.,
            confidence: 2. / 3.,
            smoothing_eps: 1e-5,
            lower_bounds: vec![0.; 3],
            upper_bounds: vec![1.; 3],
        };
        let result = ql_portfolio::try_mean_cvar_weights(&s).unwrap();
        assert!((result.weights.iter().sum::<f64>() - 1.).abs() < 1e-12);
        // The hinge slopes total one and loss_i * slope_i is constant.
        for (&w, loss) in result.weights.iter().zip(losses) {
            let u = w * loss - result.var_threshold;
            let slope = (1. + u / u.hypot(s.smoothing_eps)) * 0.5;
            assert!((loss * slope - 6. / 11.).abs() < 1e-9);
        }
    }

    #[test]
    fn box_markowitz_budget_bounds_and_errors() {
        let spec = BoxConstrainedMarkowitzSpec {
            covariance: vec![vec![0.04, 0.01], vec![0.01, 0.09]],
            expected_returns: vec![0.08, 0.04],
            risk_aversion: 3.0,
            lower_bounds: vec![0.1, 0.1],
            upper_bounds: vec![0.8, 0.8],
        };
        let w = box_constrained_markowitz_weights(&spec);
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(
            w.iter()
                .zip(&spec.lower_bounds)
                .all(|(x, l)| *x >= *l - 1e-12)
        );
        assert!(
            w.iter()
                .zip(&spec.upper_bounds)
                .all(|(x, u)| *x <= *u + 1e-12)
        );
        let bad = BoxConstrainedMarkowitzSpec {
            lower_bounds: vec![0.8, 0.8],
            upper_bounds: vec![1.0, 1.0],
            ..spec
        };
        assert_eq!(
            try_box_constrained_markowitz_weights(&bad),
            Err(AllocationError::InfeasibleBounds)
        );
        // These caps sum to one up to a rounding error and determine the entire allocation.
        let capped = BoxConstrainedMarkowitzSpec {
            covariance: vec![vec![1., 0., 0.], vec![0., 1., 0.], vec![0., 0., 1.]],
            expected_returns: vec![1., 0.1, 0.],
            risk_aversion: 1.,
            lower_bounds: vec![0.; 3],
            upper_bounds: vec![0.1, 0.7, 0.2],
        };
        let w = try_box_constrained_markowitz_weights(&capped).unwrap();
        assert!((w.iter().sum::<f64>() - 1.).abs() < 1e-14);
        for (weight, cap) in w.iter().zip(capped.upper_bounds) {
            assert!((weight - cap).abs() < 1e-14);
        }
    }

    #[test]
    fn box_markowitz_correlated_assets_satisfy_kkt() {
        // A positive definite one-factor covariance where clamping the largest violation cycles.
        let exposures = [0.5, 0.5, 0.3, -0.3, -0.5];
        let residuals = [0.01, 0.001, 0.001, 0.001, 0.01];
        let mut covariance: Vec<Vec<f64>> = exposures
            .iter()
            .map(|x| exposures.iter().map(|y| x * y).collect())
            .collect();
        for (i, row) in covariance.iter_mut().enumerate() {
            row[i] += residuals[i];
        }
        let spec = BoxConstrainedMarkowitzSpec {
            covariance,
            expected_returns: vec![0.1, 0.03, 0.03, 0.03, 0.05],
            risk_aversion: 1.0,
            lower_bounds: vec![0.; 5],
            upper_bounds: vec![0.2, 0.4, 0.1, 0.2, 0.5],
        };
        let w = try_box_constrained_markowitz_weights(&spec).unwrap();
        let expected = [0.2, 41. / 140., 1. / 140., 0., 0.5];
        for (i, &weight) in expected.iter().enumerate() {
            assert!((w[i] - weight).abs() < 1e-12, "{w:?}");
            let grad = spec.covariance[i]
                .iter()
                .zip(&w)
                .map(|(c, x)| c * x)
                .sum::<f64>()
                - spec.expected_returns[i]
                + 0.03042142857142857;
            if weight == spec.lower_bounds[i] {
                assert!(grad >= -1e-12);
            } else if weight == spec.upper_bounds[i] {
                assert!(grad <= 1e-12);
            } else {
                assert!(grad.abs() < 1e-12);
            }
        }
    }

    #[test]
    fn box_markowitz_active_bounds_preserve_free_asset_derivatives() {
        use ql_ad::Dual2;
        let c = Dual2::<2>::from_value;
        let fixed = Dual2::variable(0.4, 0);
        let mut spec = BoxConstrainedMarkowitzSpec {
            covariance: vec![
                vec![c(1.), c(0.), c(0.)],
                vec![c(0.), c(1.), c(0.)],
                vec![c(0.), c(0.), c(1.)],
            ],
            expected_returns: vec![c(0.), Dual2::variable(0.1, 1), c(0.)],
            risk_aversion: c(1.),
            lower_bounds: vec![fixed, c(0.), c(0.)],
            upper_bounds: vec![fixed, c(1.), c(1.)],
        };
        let expected = [(0.4, [1., 0.]), (0.35, [-0.5, 0.5]), (0.25, [-0.5, -0.5])];
        for (lo, hi, mu) in [(fixed, fixed, 0.), (fixed, c(1.), 0.), (c(0.), fixed, 1.)] {
            spec.lower_bounds[0] = lo;
            spec.upper_bounds[0] = hi;
            spec.expected_returns[0] = c(mu);
            let w = try_box_constrained_markowitz_weights(&spec).unwrap();
            for (i, (weight, gradient)) in expected.into_iter().enumerate() {
                assert!((w[i].val - weight).abs() < 1e-12);
                assert_eq!(w[i].d1, gradient);
                assert_eq!(w[i].d2, [[0.; 2]; 2]);
            }
        }
        spec.upper_bounds = vec![fixed, c(0.1), c(0.9) - fixed];
        spec.lower_bounds.clone_from(&spec.upper_bounds);
        let weights = try_box_constrained_markowitz_weights(&spec).unwrap();
        assert_eq!(weights.len(), spec.lower_bounds.len());
        for (x, y) in weights.iter().zip(&spec.lower_bounds) {
            assert_eq!(x.into_parts(), y.into_parts());
        }
    }

    #[test]
    fn box_markowitz_scales_the_objective_and_active_set_together() {
        use ql_ad::Dual2;
        for scale in [f64::from_bits(1), f64::MAX] {
            let spec = BoxConstrainedMarkowitzSpec {
                covariance: vec![vec![scale, 0.], vec![0., scale]],
                expected_returns: vec![0.; 2],
                risk_aversion: 1.,
                lower_bounds: vec![0.; 2],
                upper_bounds: vec![1.; 2],
            };
            assert_eq!(
                try_box_constrained_markowitz_weights(&spec).unwrap(),
                [0.5; 2]
            );
        }
        let c = Dual2::<1>::from_value;
        for (scale, offset) in [
            (1., 0.),
            (1e-11, 0.),
            (1e-16, 0.),
            (1e8, 0.),
            (1e200, 0.),
            (1e-200, 0.),
            (1., 1e10),
            (1e-12, 0.01),
            (1e-12, -0.01),
        ] {
            let a = |x| c(x * scale);
            let spec = BoxConstrainedMarkowitzSpec {
                covariance: vec![
                    vec![a(4.1), a(-2.), c(0.)],
                    vec![a(-2.), a(1.1), c(0.)],
                    vec![c(0.), c(0.), a(0.1)],
                ],
                expected_returns: vec![
                    c(offset),
                    Dual2::variable(0.5, 0) * scale + offset,
                    a(0.5) + offset,
                ],
                risk_aversion: c(1.),
                lower_bounds: vec![c(0.); 3],
                upper_bounds: vec![c(1.); 3],
            };
            let w = try_box_constrained_markowitz_weights(&spec).unwrap();
            // At the first asset's floor, 1.2 w_1 = 0.1 + mu_1 - mu_2 in unscaled units.
            for (i, (weight, slope)) in [(0., 0.), (1. / 12., 5. / 6.), (11. / 12., -5. / 6.)]
                .into_iter()
                .enumerate()
            {
                assert!((w[i].val - weight).abs() < 1e-12, "{scale:e} {w:?}");
                assert!((w[i].d1[0] - slope).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn box_markowitz_checks_each_bound_on_its_own_scale() {
        use ql_ad::Dual2;
        let c = Dual2::<1>::from_value;
        for variance in [1e10, 1e11, 1e16] {
            for (lo, hi, mu, held) in [
                (0., 0., 0., 0.),
                (0., 1., 0., 0.),
                (0.2, 0.2, 0., 0.2),
                (0.2, 1., 0., 0.2),
                (0., 0.2, 0.3 * variance, 0.2),
            ] {
                let cross = if held == 0. { 0. } else { 0.1 };
                let spec = BoxConstrainedMarkowitzSpec {
                    covariance: vec![
                        vec![c(4.1), c(-2.), c(0.), c(0.)],
                        vec![c(-2.), c(1.1), c(0.), c(cross)],
                        vec![c(0.), c(0.), c(0.1), c(0.)],
                        vec![c(0.), c(cross), c(0.), c(variance)],
                    ],
                    expected_returns: vec![c(0.), Dual2::variable(0.5, 0), c(0.5), c(mu)],
                    risk_aversion: c(1.),
                    lower_bounds: vec![c(0.), c(0.), c(0.), c(lo)],
                    upper_bounds: vec![c(1.), c(1.), c(1.), c(hi)],
                };
                let w = try_box_constrained_markowitz_weights(&spec).unwrap();
                // Once the last asset binds, only its cross-covariance affects the free weights.
                let first = (0.1 * (1. - held) - cross * held) / 1.2;
                let expected = [0., first, 1. - held - first, held];
                for (i, slope) in [0., 5. / 6., -5. / 6., 0.].into_iter().enumerate() {
                    assert!(
                        (w[i].val - expected[i]).abs() < 1e-12,
                        "{variance:e} {lo} {hi} {w:?}"
                    );
                    assert!((w[i].d1[0] - slope).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn box_markowitz_accepts_cash_and_rejects_negative_curvature() {
        let mut spec = BoxConstrainedMarkowitzSpec {
            covariance: vec![vec![0., 0.], vec![0., 1.]],
            expected_returns: vec![0., 0.25],
            risk_aversion: 1.,
            lower_bounds: vec![0., 0.],
            upper_bounds: vec![1., 1.],
        };
        assert_eq!(
            try_box_constrained_markowitz_weights(&spec).unwrap(),
            [0.75, 0.25]
        );
        let forced = BoxConstrainedMarkowitzSpec {
            covariance: vec![vec![1.; 2]; 2],
            upper_bounds: vec![0.4, 0.6],
            ..spec.clone()
        };
        assert_eq!(
            try_box_constrained_markowitz_weights(&forced).unwrap(),
            forced.upper_bounds
        );
        // Factor exposures (1,0), (1,d), (0,1) make the first two assets nearly identical.
        let d = 1e-4;
        let factors = BoxConstrainedMarkowitzSpec {
            covariance: vec![vec![1., 1., 0.], vec![1., 1. + d * d, d], vec![0., d, 1.]],
            expected_returns: vec![0.; 3],
            risk_aversion: 1.,
            lower_bounds: vec![0.; 3],
            upper_bounds: vec![1.; 3],
        };
        let w = try_box_constrained_markowitz_weights(&factors).unwrap();
        for (weight, expected) in w.iter().zip([0.5, 0., 0.5]) {
            assert!((weight - expected).abs() < 1e-12);
        }
        spec.covariance = vec![vec![1., 2.], vec![2., 1.]];
        // Negative curvature can give either an interior maximum or a cycling partition.
        for mu in [0., 2.] {
            spec.expected_returns = vec![mu, 0.];
            assert!(try_box_constrained_markowitz_weights(&spec).is_err());
        }
        let masked = BoxConstrainedMarkowitzSpec {
            covariance: vec![vec![1., 2., 0.], vec![2., 1., 0.], vec![0., 0., 1e16]],
            expected_returns: vec![0.; 3],
            upper_bounds: vec![1., 1., 0.],
            ..factors
        };
        assert!(try_box_constrained_markowitz_weights(&masked).is_err());
        spec.covariance = vec![vec![1., 0.5], vec![0., 1.]];
        assert!(try_box_constrained_markowitz_weights(&spec).is_err());
    }

    #[test]
    fn long_only_markowitz_wrapper_is_budgeted() {
        let cov = vec![vec![0.04, 0.01], vec![0.01, 0.09]];
        let w = ql_portfolio::long_only_markowitz_weights(&cov, &[0.06, 0.03], 3.0);
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(w.iter().all(|x| *x >= -1e-12));
    }

    #[test]
    fn mean_cvar_and_execution_invariants() {
        let cvar_spec = ql_portfolio::MeanCvarSpec {
            scenario_returns: vec![
                vec![-0.08, -0.01],
                vec![-0.06, -0.02],
                vec![0.02, 0.01],
                vec![0.05, 0.02],
                vec![0.06, 0.03],
            ],
            expected_returns: vec![0.07, 0.04],
            risk_aversion: 4.0,
            confidence: 0.6,
            smoothing_eps: 1e-3,
            lower_bounds: vec![0.0, 0.0],
            upper_bounds: vec![1.0, 1.0],
        };
        let res1 = ql_portfolio::mean_cvar_weights(&cvar_spec);
        let mut cvar_spec2 = cvar_spec.clone();
        cvar_spec2.smoothing_eps = 5e-2;
        let res2 = ql_portfolio::mean_cvar_weights(&cvar_spec2);
        assert!((res1.weights.iter().sum::<f64>() - 1.0).abs() < 1e-10);
        assert!((res1.cvar - res2.cvar).abs() > 1e-4);

        let ow = ql_portfolio::obizhaeva_wang_execution(&ql_portfolio::ObizhaevaWangSpec {
            initial_inventory: 100.0,
            trade_times: vec![0.0, 0.25, 0.5, 0.75, 1.0],
            volatility: 0.2,
            transient_impact: 0.02,
            resilience_speed: 1.5,
            temporary_impact: 0.001,
            risk_aversion: 0.0,
        });
        assert!((ow.trade_schedule.iter().sum::<f64>() - 100.0).abs() < 1e-10);
        assert!(ow.inventory_schedule.last().unwrap().abs() < 1e-10);
        assert!(ow.trade_schedule[0] > ow.trade_schedule[1]);
        assert!(ow.trade_schedule[3] > ow.trade_schedule[1]);
    }

    #[test]
    fn hrp_is_scale_invariant_down_to_tiny_covariances() {
        use ql_portfolio::try_hierarchical_risk_parity;

        let sigma = vec![
            vec![0.04, 0.018, -0.004, 0.002],
            vec![0.018, 0.09, -0.006, 0.005],
            vec![-0.004, -0.006, 0.0225, 0.012],
            vec![0.002, 0.005, 0.012, 0.0625],
        ];
        let base = try_hierarchical_risk_parity(&sigma).unwrap();
        assert!((base.weights.iter().sum::<f64>() - 1.0).abs() < 1e-14);

        for scale in [1e-40_f64, 1e-250_f64] {
            let scaled_sigma: Vec<Vec<f64>> = sigma
                .iter()
                .map(|row| row.iter().map(|&v| scale * v).collect())
                .collect();
            let scaled = try_hierarchical_risk_parity(&scaled_sigma).unwrap();
            assert_eq!(scaled.seriated_order, base.seriated_order);
            for (w_s, w_b) in scaled.weights.iter().zip(&base.weights) {
                assert!(
                    (w_s - w_b).abs() < 1e-14,
                    "scale={scale:e}: got {w_s}, want {w_b}"
                );
            }
        }
    }
}

mod portfolio_suite {
    use ql_ad::TapeScope;
    use ql_portfolio::{MarketSnapshot, PortfolioDag, PortfolioTrade};
    use ql_scripting::{BytecodeProgram, ScriptedProduct};

    fn snapshot() -> MarketSnapshot {
        MarketSnapshot {
            inflation_quotes: vec![("CPI".to_string(), 0.023)],
            eq_spot: 100.0,
            ..super::common::default_convertible_market()
        }
    }

    fn trades() -> Vec<PortfolioTrade> {
        let note =
            BytecodeProgram::compile(&ScriptedProduct::asian_call(vec![0.5, 1.0], 100.0, 1.0));
        vec![
            PortfolioTrade::IrsSwap {
                id: 1,
                notional: 1e6,
                fixed_rate: 0.02,
                maturity_years: 5,
            },
            PortfolioTrade::IrsSwap {
                id: 2,
                notional: 2e6,
                fixed_rate: 0.025,
                maturity_years: 2,
            },
            PortfolioTrade::HestonEuropeanOption {
                id: 3,
                strike: 100.0,
                expiry: 1.0,
                is_call: true,
                notional: 1.0,
            },
            PortfolioTrade::HestonEuropeanOption {
                id: 4,
                strike: 110.0,
                expiry: 2.0,
                is_call: false,
                notional: 1.0,
            },
            PortfolioTrade::ScriptedNote {
                id: 5,
                program: note,
                expiry: 1.0,
            },
        ]
    }

    #[test]
    fn incremental_cache_skips_clean_subgraphs_and_aggregates_risk() {
        let mut s = snapshot();
        let ts = trades();
        let mut dag = PortfolioDag::new();

        let first = dag.evaluate_portfolio(&s, &ts);
        assert_eq!(first.curve_recomputes, 1);
        assert_eq!(first.trade_recomputes, 5);
        assert_eq!(first.total_par_dv01.len(), 6);
        assert!(first.total_eq_delta > 0.0);

        let second = dag.evaluate_portfolio(&s, &ts);
        assert_eq!(second.curve_recomputes, 0);
        assert_eq!(second.trade_recomputes, 0);

        s.eq_spot = 102.0;
        let third = dag.evaluate_portfolio(&s, &ts);
        assert_eq!(third.curve_recomputes, 0);
        assert_eq!(third.trade_recomputes, 3);

        s.fwd_quotes[2] += 1e-4;
        let fourth = dag.evaluate_portfolio(&s, &ts);
        assert_eq!(fourth.curve_recomputes, 1);
        assert_eq!(fourth.trade_recomputes, 5);
        let predicted = third.total_par_dv01[5] * 1e-4;
        let observed = fourth.total_npv - third.total_npv;
        assert!((observed - predicted).abs() < 1e-2);
    }

    #[test]
    fn failed_repricing_keeps_the_last_successful_curves_and_marks() {
        let market = snapshot();
        let trades = trades();
        let mut dag = PortfolioDag::new();
        let first = dag.try_evaluate_portfolio_typed(&trades, &market).unwrap();
        let mut shifted = market.clone();
        shifted.ois_quotes[0] += 0.001;
        let mut bad = trades.clone();
        if let PortfolioTrade::ScriptedNote { expiry, .. } = &mut bad[4] {
            *expiry = f64::NAN;
        }
        for uncached in [false, true] {
            let result = if uncached {
                dag.try_evaluate_portfolio_uncached_typed(&bad, &shifted)
            } else {
                dag.try_evaluate_portfolio_typed(&bad, &shifted)
            };
            assert!(result.is_err());
            assert_eq!(dag.cached_trade_count(), trades.len());
            let repeat = dag.try_evaluate_portfolio_typed(&trades, &market).unwrap();
            assert_eq!(repeat.total_npv, first.total_npv);
            assert_eq!((repeat.curve_recomputes, repeat.trade_recomputes), (0, 0));
        }
    }

    #[test]
    fn skewed_heston_marks_and_delta_agree_with_a_resolved_cos_series() {
        use ql_curves::YieldTermStructure;

        let mut m = super::common::default_convertible_market();
        m.heston_params.rho = -0.95;
        let curve = ql_portfolio::try_build_curve_system_typed(&m).unwrap();
        for (strike, expiry, kappa, sigma) in [
            (125., 1., 1.5, 0.7),
            (150., 5., 0.5, 1.),
            // A short COS series can also give plausible prices and deltas.
            (120., 5., 0.5, 1.),
            (200., 20., 0.5, 1.),
        ] {
            m.heston_params.kappa = kappa;
            m.heston_params.sigma_v = sigma;
            let rate = curve.curves[0].zero_rate(expiry);
            for is_call in [true, false] {
                let trade = PortfolioTrade::HestonEuropeanOption {
                    id: 1,
                    strike,
                    expiry,
                    is_call,
                    notional: 1.,
                };
                let mut dag = PortfolioDag::new();
                let value = dag.try_evaluate_portfolio_typed(&[trade], &m).unwrap();
                let price = |spot, initial_vol: f64| {
                    let mut params = m.heston_params;
                    params.v0 = initial_vol * initial_vol;
                    // The vega bump also moves the COS truncation boundary.
                    // A wider series resolves its tail in the high-skew cases.
                    ql_models::heston_cos_price(
                        spot, strike, expiry, rate, 0., &params, 8192, 14., is_call,
                    )
                };
                let vol = m.heston_params.v0.sqrt();
                let reference = price(m.eq_spot, vol);
                let h = 1e-4;
                let delta = (price(m.eq_spot + h, vol) - price(m.eq_spot - h, vol)) / (2. * h);
                let k = 1e-5;
                let vega = (price(m.eq_spot, vol + k) - price(m.eq_spot, vol - k)) / (2. * k);
                let cached = dag.cached_heston_vega(1).unwrap();
                assert!((cached - vega).abs() < 1e-7, "vega {cached} vs {vega}");
                assert!(
                    (value.total_npv - reference).abs() < 1e-7,
                    "{} vs {reference}",
                    value.total_npv
                );
                assert!(
                    (value.total_eq_delta - delta).abs() < 1e-7,
                    "{} vs {delta}",
                    value.total_eq_delta
                );
            }
        }
    }

    #[test]
    fn equity_quote_risk_matches_independent_spot_and_curve_bumps() {
        let market = snapshot();
        for trade in trades().into_iter().skip(2) {
            let price = |s: &MarketSnapshot| {
                PortfolioDag::new()
                    .try_evaluate_portfolio_typed(std::slice::from_ref(&trade), s)
                    .unwrap()
            };
            let risk = price(&market);
            for i in 0..=3 {
                let bump = |size| {
                    let mut m = market.clone();
                    if i == 3 {
                        m.eq_spot += size;
                    } else {
                        m.ois_quotes[i] += size;
                    }
                    price(&m).total_npv
                };
                let (h, delta) = if i == 3 {
                    (1e-4, risk.total_eq_delta)
                } else {
                    (1e-6, risk.total_par_dv01[i])
                };
                let fd = (bump(h) - bump(-h)) / (2. * h);
                assert!(
                    (delta - fd).abs() < 1e-6 * (1. + fd.abs()),
                    "{} {i}: {delta} vs {fd}",
                    trade.id()
                );
            }
        }
    }

    #[test]
    fn lifetime_counter_overflow_cannot_publish_new_marks() {
        let market = snapshot();
        let mut next = market.clone();
        next.ois_quotes[0] += 1e-4;
        let trades = &trades()[..1];
        for curves in [false, true] {
            let mut dag = PortfolioDag::new();
            dag.try_evaluate_portfolio_typed(trades, &market).unwrap();
            let old = dag.cached_trade_valuation(trades[0].id()).unwrap().clone();
            if curves {
                dag.total_curve_recomputes = usize::MAX;
            } else {
                dag.total_trade_recomputes = usize::MAX;
            }
            assert!(matches!(
                dag.try_evaluate_portfolio_typed(trades, &next),
                Err(ql_portfolio::PortfolioError::Numerical(_))
            ));
            assert!(dag.cached_curve_system(&market).is_some());
            assert_eq!(dag.cached_trade_valuation(trades[0].id()), Some(&old));
            let hit = dag.try_evaluate_portfolio_typed(trades, &market).unwrap();
            assert_eq!((hit.curve_recomputes, hit.trade_recomputes), (0, 0));
        }
    }

    #[test]
    fn offsetting_option_marks_retain_the_remaining_trade_and_its_risk() {
        let market = snapshot();
        let option = |id, notional| PortfolioTrade::HestonEuropeanOption {
            id,
            notional,
            strike: 100.,
            expiry: 1.,
            is_call: true,
        };
        let mut book = [option(9, 1e20), option(3, 1.), option(8, -1e20)];
        let mut dag = PortfolioDag::new();
        let live = dag
            .try_evaluate_portfolio_typed(&book[1..2], &market)
            .unwrap();
        assert!(live.total_npv > 0.);
        for _ in 0..3 {
            let actual = dag.try_evaluate_portfolio_typed(&book, &market).unwrap();
            assert_eq!(actual.total_npv, live.total_npv);
            assert_eq!(actual.total_eq_delta, live.total_eq_delta);
            assert_eq!(actual.total_par_dv01, live.total_par_dv01);
            book.rotate_left(1);
        }
    }

    #[test]
    fn cache_state_transitions_match_uncached_caller_order() {
        let mut market = snapshot();
        let mut ts = trades();
        let mut dag = PortfolioDag::new();
        let mut total_trades = 0;
        let mut total_curves = 0;
        for (case, expected_trades, expected_curves) in [
            (0, 0, 1),
            (1, 5, 0),
            (2, 0, 0),
            (3, 1, 0),
            (4, 0, 0),
            (5, 1, 0),
            (6, 3, 0),
            (7, 5, 1),
            (8, 2, 0),
            (9, 1, 0),
            (10, 0, 0),
        ] {
            match case {
                0 => {}
                1 => {}
                2 => ts.reverse(),
                3 => {
                    if let PortfolioTrade::IrsSwap { notional, .. } = &mut ts[4] {
                        *notional += 1.0;
                    }
                }
                4 => {
                    ts.pop();
                }
                5 => ts.push(trades()[0].clone()),
                6 => market.eq_spot += 1.0,
                7 => market.ois_quotes[0] += 1e-4,
                8 => market.heston_params.v0 += 0.001,
                9 => {
                    if let PortfolioTrade::ScriptedNote { program, .. } = &mut ts[0] {
                        *program = BytecodeProgram::compile(&ScriptedProduct::asian_call(
                            vec![0.5, 1.0],
                            101.0,
                            1.0,
                        ));
                    }
                }
                _ => {}
            }
            let active = if case == 0 { &[][..] } else { &ts[..] };
            let actual = dag.try_evaluate_portfolio_typed(active, &market).unwrap();
            let mut fresh = PortfolioDag::new();
            let oracle = fresh
                .try_evaluate_portfolio_uncached_typed(active, &market)
                .unwrap();
            assert_eq!(actual.total_npv.to_bits(), oracle.total_npv.to_bits());
            assert_eq!(
                actual.total_eq_delta.to_bits(),
                oracle.total_eq_delta.to_bits()
            );
            assert_eq!(actual.total_par_dv01, oracle.total_par_dv01);
            assert_eq!(
                (actual.trade_recomputes, actual.curve_recomputes),
                (expected_trades, expected_curves),
                "case {case}"
            );
            assert_eq!(
                (actual.last_trade_recomputes, actual.last_curve_recomputes),
                (expected_trades, expected_curves)
            );
            total_trades += expected_trades;
            total_curves += expected_curves;
            assert_eq!(
                (actual.total_trade_recomputes, actual.total_curve_recomputes),
                (total_trades, total_curves)
            );
            assert_eq!(dag.cached_trade_count(), active.len());
        }
        let before = (
            dag.total_trade_recomputes,
            dag.total_curve_recomputes,
            dag.cached_trade_count(),
        );
        let duplicate = [ts[0].clone(), ts[1].clone(), ts[1].clone(), ts[0].clone()];
        assert_eq!(
            dag.try_evaluate_portfolio_typed(&duplicate, &market)
                .unwrap_err(),
            ql_portfolio::PortfolioError::DuplicateTradeId(4)
        );
        assert_eq!(
            (
                dag.total_trade_recomputes,
                dag.total_curve_recomputes,
                dag.cached_trade_count()
            ),
            before
        );
        assert_eq!(
            dag.try_evaluate_portfolio_typed(&ts, &market)
                .unwrap()
                .trade_recomputes,
            0
        );
        // Unused model inputs do not dirty swaps; canonical values remain stable.
        let swaps = vec![trades()[0].clone()];
        market.eq_vol = -0.0;
        dag.try_evaluate_portfolio_typed(&swaps, &market).unwrap();
        market.eq_vol = 0.0;
        assert_eq!(
            dag.try_evaluate_portfolio_typed(&swaps, &market)
                .unwrap()
                .trade_recomputes,
            0
        );
        assert_eq!(
            ql_portfolio::canonical_f64_bits(-0.0),
            ql_portfolio::canonical_f64_bits(0.0)
        );
        assert_eq!(
            ql_portfolio::canonical_f64_bits(f64::NAN),
            ql_portfolio::canonical_f64_bits(f64::from_bits(0x7ff8000000000001))
        );
        market.eq_vol = f64::NAN;
        dag.try_evaluate_portfolio_typed(&swaps, &market).unwrap();
        market.eq_vol = f64::from_bits(0x7ff8000000000001);
        assert_eq!(
            dag.try_evaluate_portfolio_typed(&swaps, &market)
                .unwrap()
                .trade_recomputes,
            0
        );
        // Signed zero and NaN payload canonicalization also applies to an active
        // scripted-note volatility dependency, not just unused swap inputs.
        let notes = vec![trades()[4].clone()];
        market.eq_vol = 0.0;
        let first = dag.try_evaluate_portfolio_typed(&notes, &market).unwrap();
        assert_eq!(first.trade_recomputes, 1);
        market.eq_vol = -0.0;
        assert_eq!(
            dag.try_evaluate_portfolio_typed(&notes, &market)
                .unwrap()
                .trade_recomputes,
            0
        );
        market.eq_vol = f64::NAN;
        let nan = dag.try_evaluate_portfolio_typed(&notes, &market).unwrap();
        assert_eq!(nan.trade_recomputes, 1);
        market.eq_vol = f64::from_bits(0x7ff8000000000001);
        let cached = dag.try_evaluate_portfolio_typed(&notes, &market).unwrap();
        assert_eq!(cached.trade_recomputes, 0);
        assert_eq!(
            cached.total_trade_recomputes,
            first.total_trade_recomputes + 1
        );
        assert_eq!(cached.total_curve_recomputes, first.total_curve_recomputes);
        assert_eq!(dag.cached_trade_count(), 1);
        let fresh = PortfolioDag::new()
            .try_evaluate_portfolio_uncached_typed(&notes, &market)
            .unwrap();
        for (a, b) in [cached.total_npv, cached.total_eq_delta]
            .into_iter()
            .chain(cached.total_par_dv01)
            .zip(
                [fresh.total_npv, fresh.total_eq_delta]
                    .into_iter()
                    .chain(fresh.total_par_dv01),
            )
        {
            assert!(a == b || (a.is_nan() && b.is_nan()));
        }
    }
    #[test]
    fn equity_trades_use_the_curve_clock_even_for_short_expiries() {
        let mut m = snapshot();
        m.heston_params.v0 = 0.;
        m.heston_params.theta = 0.;
        m.eq_vol = 0.;
        let expiry = 5e-8;
        let strike = 80.;
        let trades = [
            PortfolioTrade::HestonEuropeanOption {
                id: 1,
                strike,
                expiry,
                is_call: true,
                notional: 1.,
            },
            PortfolioTrade::ScriptedNote {
                id: 2,
                program: BytecodeProgram::compile(&ScriptedProduct::asian_call(
                    vec![expiry],
                    strike,
                    1.,
                )),
                expiry,
            },
        ];
        let pv = |m: &MarketSnapshot| {
            use ql_curves::YieldTermStructure;
            let curve = ql_portfolio::try_build_curve_system_typed(m).unwrap();
            m.eq_spot - strike * curve.curves[0].discount_factor(expiry)
        };
        let expected = pv(&m);
        let mut dag = PortfolioDag::new();
        dag.try_evaluate_portfolio_typed(&trades, &m).unwrap();
        let bump = 1e-4;
        let mut shifted = m.clone();
        shifted.ois_quotes[0] += bump;
        let up = pv(&shifted);
        shifted.ois_quotes[0] -= 2. * bump;
        let risk = (up - pv(&shifted)) / (2. * bump);
        for id in [1, 2] {
            let v = dag.cached_trade_valuation(id).unwrap();
            assert!((v.npv - expected).abs() < 1e-10, "{v:?} vs {expected}");
            assert!((v.eq_delta - 1.).abs() < 1e-12);
            assert!((v.par_dv01[0] - risk).abs() < 1e-9);
        }
    }

    #[test]
    fn market_context_typed_named_and_ad_views_share_curves() {
        let ctx = snapshot().to_market_context();
        let discount = ctx.discount("UsdSofr").expect("discount alias");
        let forward = ctx.forward("UsdSofr").expect("forward alias");
        assert!((discount.discount_factor(1.0) - forward.discount_factor(1.0)).abs() > 1e-8);
        let guard = TapeScope::guard();
        let ad = ctx.to_ad();
        let out = ad.discount("UsdSofr").unwrap().discount_factor(1.0);
        let adj = TapeScope::gradient_from(out);
        assert!(adj.adjoints.iter().any(|x| x.abs() > 0.0));
        let _ = guard.stop();
    }

    #[test]
    fn bermudan_swaption_is_curve_dirty_and_has_par_dv01() {
        let m = snapshot();
        let trade = PortfolioTrade::BermudanSwaption {
            id: 99,
            notional: 1_000_000.0,
            fixed_rate: 0.02,
            exercise_years: vec![1, 2],
            maturity_years: 5,
            is_payer: true,
            hw_a: 0.05,
            hw_sigma: 0.01,
        };
        let mut dag = PortfolioDag::new();
        let first = dag.evaluate_portfolio(&m, std::slice::from_ref(&trade));
        assert!(first.total_par_dv01.iter().any(|x| x.abs() > 0.0));
        let mut eq = m.clone();
        eq.eq_spot += 1.0;
        let second = dag.evaluate_portfolio(&eq, std::slice::from_ref(&trade));
        assert_eq!(second.last_trade_recomputes, 0);
        let mut curve = m;
        curve.ois_quotes[0] += 1e-4;
        let third = dag.evaluate_portfolio(&curve, std::slice::from_ref(&trade));
        assert!(third.last_trade_recomputes > 0);
        let mut short = trade.clone();
        if let PortfolioTrade::BermudanSwaption { id, notional, .. } = &mut short {
            *id += 1;
            *notional = -*notional;
        }
        let net = dag.evaluate_portfolio(&curve, &[trade, short]);
        assert_eq!(net.total_npv, 0.0);
        assert!(net.total_par_dv01.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn bermudan_exercise_replicates_the_remaining_dated_swap_across_leap_days() {
        let mut m = snapshot();
        let mut dag = PortfolioDag::new();
        let notional = 1e8;
        let fixed_rate = 0.02;
        for (year, month, day, exercise, maturity_years) in [
            (2024, 1, 1, 0, 1),
            (2024, 1, 1, 0, 5),
            (2024, 1, 1, 1, 5),
            (2024, 2, 29, 0, 5),
            (2024, 2, 29, 4, 5),
            (2026, 2, 28, 0, 2),
        ] {
            m.ref_date = ql_time::Date::from_ymd(year, month, day).unwrap();
            let option = |id, is_payer| PortfolioTrade::BermudanSwaption {
                id,
                notional: if is_payer { notional } else { -notional },
                fixed_rate,
                exercise_years: vec![exercise],
                maturity_years,
                is_payer,
                hw_a: 0.03,
                hw_sigma: if exercise == 0 { 0.01 } else { 0.0 },
            };
            let mut trades = vec![
                option(1, true),
                option(2, false),
                PortfolioTrade::IrsSwap {
                    id: 3,
                    notional: -notional,
                    fixed_rate,
                    maturity_years,
                },
            ];
            // Payer less receiver equals the forward swap, replicated by
            // the full swap less the coupons through the exercise date.
            if exercise > 0 {
                trades.push(PortfolioTrade::IrsSwap {
                    id: 4,
                    notional,
                    fixed_rate,
                    maturity_years: exercise,
                });
            }
            for rates in [[0.025, 0.026, 0.027], [0.015, 0.016, 0.017]] {
                m.fwd_quotes = rates;
                let mark = dag.try_evaluate_portfolio_typed(&trades, &m).unwrap();
                assert!(mark.total_npv.abs() < 1e-6, "{mark:?}");
                assert!(
                    mark.total_par_dv01.iter().all(|d| d.abs() < 1e-5),
                    "{mark:?}"
                );
                let hit = dag.try_evaluate_portfolio_typed(&trades, &m).unwrap();
                assert_eq!(hit.last_trade_recomputes, 0);
                let fresh = PortfolioDag::new()
                    .try_evaluate_portfolio_uncached_typed(&trades, &m)
                    .unwrap();
                assert_eq!(hit.total_npv, fresh.total_npv);
                assert_eq!(hit.total_par_dv01, fresh.total_par_dv01);
            }
        }
    }

    #[test]
    fn portfolio_curves_require_every_quoted_maturity_to_fit() {
        let mut m = snapshot();
        m.ref_date = ql_time::Date::MAX.add_days(-3 * 365);
        assert!(matches!(
            m.try_to_market_context_typed(),
            Err(ql_portfolio::PortfolioError::CurveCalibration(_))
        ));
    }

    #[test]
    fn checked_trades_validate_the_model_they_use() {
        let trades = trades();
        let mut dag = PortfolioDag::new();
        for (i, update) in [
            (
                2,
                (|s: &mut MarketSnapshot| s.heston_params.rho = 1.2) as fn(&mut MarketSnapshot),
            ),
            (2, |s| s.heston_params.theta = -0.02),
            (2, |s| s.heston_params.v0 = -0.1),
            (2, |s| s.heston_params.sigma_v = -0.1),
            (2, |s| s.heston_params.kappa = f64::NAN),
            (4, |s| s.eq_vol = -0.2),
            (4, |s| s.eq_spot = -100.),
        ] {
            let mut s = snapshot();
            update(&mut s);
            dag.try_evaluate_portfolio_typed(&trades[..1], &s).unwrap();
            assert!(
                dag.try_evaluate_portfolio_typed(&trades[i..=i], &s)
                    .is_err()
            );
        }
    }

    #[test]
    fn checked_trades_reject_invalid_maturities_and_masked_script_errors() {
        use ql_scripting::OpCode::*;
        let m = snapshot();
        let mut bad = trades();
        for trade in &mut bad {
            match trade {
                PortfolioTrade::IrsSwap { maturity_years, .. } => *maturity_years = 0,
                PortfolioTrade::HestonEuropeanOption { expiry, .. }
                | PortfolioTrade::ScriptedNote { expiry, .. } => *expiry = -1.,
                _ => unreachable!(),
            }
        }
        bad.push(PortfolioTrade::ScriptedNote {
            id: 6,
            expiry: 1.,
            program: BytecodeProgram {
                num_vars: 0,
                times: vec![1.],
                ops: vec![
                    BeginStep { step_idx: 0 },
                    LoadConst(1.),
                    LoadConst(0.),
                    Div,
                    LoadConst(10.),
                    Min,
                    Pay { discount_time: 1. },
                ],
            },
        });
        for (exercise_years, hw_sigma) in [(vec![], 0.01), (vec![5], 0.01), (vec![1], -0.01)] {
            bad.push(PortfolioTrade::BermudanSwaption {
                id: 7,
                notional: 1.,
                fixed_rate: 0.02,
                exercise_years,
                maturity_years: 5,
                is_payer: true,
                hw_a: 0.03,
                hw_sigma,
            });
        }
        for trade in bad {
            let id = trade.id();
            let result = PortfolioDag::new().try_evaluate_portfolio_typed(&[trade], &m);
            assert!(result.is_err(), "trade {id} returned {result:?}");
        }
    }

    #[test]
    fn strict_typed_errors_are_matchable() {
        use ql_portfolio::PortfolioError;

        let duplicate = vec![
            PortfolioTrade::IrsSwap {
                id: 7,
                notional: 1.0,
                fixed_rate: 0.02,
                maturity_years: 1,
            },
            PortfolioTrade::IrsSwap {
                id: 7,
                notional: 2.0,
                fixed_rate: 0.021,
                maturity_years: 2,
            },
        ];
        let mut dag = PortfolioDag::new();
        assert!(matches!(
            dag.try_evaluate_portfolio_typed(&duplicate, &snapshot()),
            Err(PortfolioError::DuplicateTradeId(7))
        ));
        assert!(snapshot().try_to_market_context_typed().is_ok());
    }

    #[test]
    fn scripted_note_retains_a_payable_survival_tail_after_a_spot_update() {
        use ql_scripting::OpCode;
        let note = PortfolioTrade::ScriptedNote {
            id: 11,
            expiry: 1.,
            program: BytecodeProgram {
                num_vars: 0,
                times: vec![0.],
                ops: vec![
                    OpCode::BeginStep { step_idx: 0 },
                    OpCode::LoadSpot,
                    OpCode::LoadConst(0.),
                    OpCode::Autocall {
                        barrier: 100.,
                        half_width: 1.,
                        discount_time: 0.,
                    },
                    OpCode::LoadConst(1e20),
                    OpCode::Pay { discount_time: 0. },
                ],
            },
        };
        let trades = [note];
        let mut m = snapshot();
        let mut dag = PortfolioDag::new();
        m.eq_spot = 101.;
        let base = dag.try_evaluate_portfolio_typed(&trades, &m).unwrap();
        assert_eq!(base.total_npv, 0.);
        m.eq_spot = m.eq_spot.next_down();
        let t = (101. - m.eq_spot) * 0.5;
        let mark = dag.try_evaluate_portfolio_typed(&trades, &m).unwrap();
        assert_eq!(mark.trade_recomputes, 1);
        assert!((mark.total_npv / (1e20 * t * t * (3. - 2. * t)) - 1.).abs() < 1e-12);
        assert!((mark.total_eq_delta / (-3e20 * t * (1. - t)) - 1.).abs() < 1e-12);
        let fresh = PortfolioDag::new()
            .try_evaluate_portfolio_typed(&trades, &m)
            .unwrap();
        assert_eq!(mark.total_npv, fresh.total_npv);
        assert_eq!(mark.total_eq_delta, fresh.total_eq_delta);
        assert_eq!(mark.total_par_dv01, fresh.total_par_dv01);
    }

    #[test]
    fn malformed_trades_fail_in_input_order_without_replacing_cached_values() {
        use ql_portfolio::PortfolioError;
        use ql_scripting::OpCode;

        let market = snapshot();
        let mut dag = PortfolioDag::new();
        let swap = |id, fixed_rate, maturity_years| PortfolioTrade::IrsSwap {
            id,
            notional: 1.0,
            fixed_rate,
            maturity_years,
        };
        let note = |id, ops, num_vars| PortfolioTrade::ScriptedNote {
            id,
            program: BytecodeProgram {
                ops,
                times: vec![1.0],
                num_vars,
            },
            expiry: 1.0,
        };
        dag.try_evaluate_portfolio_typed(&[swap(1, 0.0, 5)], &market)
            .unwrap();
        let hit = dag
            .try_evaluate_portfolio_typed(&[swap(1, -0.0, 5)], &market)
            .unwrap();
        assert_eq!(hit.trade_recomputes, 0);
        let cached = dag.cached_trade_valuation(1).unwrap().clone();
        let malformed = [
            note(8, vec![OpCode::Add], 0),
            swap(6, 0.02, usize::MAX),
            PortfolioTrade::BermudanSwaption {
                id: 3,
                notional: 1.0,
                fixed_rate: 0.02,
                exercise_years: vec![1],
                maturity_years: usize::MAX,
                is_payer: true,
                hw_a: 0.05,
                hw_sigma: 0.01,
            },
            note(5, vec![], usize::MAX),
            swap(4, 0.02, 1_000_001),
            swap(1, f64::NAN, 5),
        ];
        for (i, id) in [8, 6, 3, 5, 4, 1].into_iter().enumerate() {
            let err = dag
                .try_evaluate_portfolio_typed(&malformed[i..], &market)
                .unwrap_err();
            assert!(
                matches!(err, PortfolioError::Numerical(msg) if msg.starts_with(&format!("trade {id}:")))
            );
            assert_eq!(dag.cached_trade_count(), 1);
            assert_eq!(dag.cached_trade_valuation(1), Some(&cached));
            assert_eq!(dag.total_trade_recomputes, 1);
        }
    }
}

mod risk_measures_suite {
    use ql_portfolio::*;

    fn quadratic(
        a: f64,
        b: f64,
        sigma: f64,
        x: f64,
        c: f64,
    ) -> GlassermanImportanceSamplingVaRSpec<f64> {
        GlassermanImportanceSamplingVaRSpec {
            portfolio_linear_delta_exposure_a: a,
            portfolio_quadratic_gamma_exposure_b: b,
            idiosyncratic_noise_volatility_sigma_e: sigma,
            tail_loss_threshold_x: x,
            constant_loss_drift_c0: c,
            confidence_level_alpha: 0.99,
            effective_sample_paths_n: 1000.,
        }
    }

    #[test]
    fn quadratic_tilt_matches_normal_density_ratios_at_any_cash_scale() {
        // At unit scale θ=1 gives Z ~ N(-4, 2), ε ~ N(1, 1) and E[L]=14.
        for k in [1., 1e-200, 1e200] {
            let t = quadratic(-2. * k, 0.25 * k, k, 14. * k, 0.5 * k)
                .try_quadratic_tilt()
                .unwrap();
            assert!((t.theta() * k - 1.).abs() < 1e-14);
            assert!((t.factor_mean() + 4.).abs() < 1e-14);
            assert!((t.factor_std_dev() - 2_f64.sqrt()).abs() < 1e-14);
            assert!((t.noise_mean() - 1.).abs() < 1e-14);
            for (z, e) in [(-2., -1.), (0., 2.), (1., 1.), (0., 0.)] {
                let factor = 2_f64.sqrt() * z - 4.;
                let noise = e + 1.;
                let loss = -2. * factor + 0.25 * factor * factor + noise + 0.5;
                let draw = t.try_repricing_draw(z, e).unwrap();
                let log_ratio =
                    0.5 * (2_f64.ln() + z * z + e * e - factor * factor - noise * noise);
                assert!((draw.factor - factor).abs() < 1e-14);
                assert!((draw.noise - noise).abs() < 1e-14);
                assert!((draw.log_likelihood_ratio - log_ratio).abs() < 2e-14);
                let weight = t.try_contribution(z, e).unwrap();
                assert!(weight <= t.log_weight_bound().exp());
                if loss > 14. {
                    assert!((weight.ln() - log_ratio).abs() < 2e-14);
                } else {
                    assert_eq!(weight, 0.);
                }
            }
        }
    }

    #[test]
    fn quadratic_repricing_keeps_unconditional_likelihood_at_extreme_scales() {
        // The proxy misses at z=0, yet another loss can exceed its threshold.
        // Here the proposal variance is 2^1024 and its SD is representable.
        let pole = quadratic(0., 0.25, 0., 2_f64.powi(1022), 0.)
            .try_quadratic_tilt()
            .unwrap();
        let draw = pole.try_repricing_draw(0., -2.).unwrap();
        assert_eq!(pole.try_contribution(0., -2.), Ok(0.));
        assert_eq!(draw.log_likelihood_ratio, 512. * std::f64::consts::LN_2);
        assert!(draw.log_likelihood_ratio > pole.log_weight_bound());
        assert_eq!(
            pole.try_repricing_draw(1., 0.).unwrap().factor,
            2_f64.powi(512)
        );
        assert_eq!(
            pole.try_repricing_draw(2., 0.),
            Err(QuadraticTiltError::NumericalFailure)
        );
        assert_eq!(
            pole.try_repricing_draw(0., f64::NAN),
            Err(QuadraticTiltError::InvalidDraw)
        );

        // The transformed coordinate rounds to the input. Its log ratio is nonzero.
        for (a, sigma, z, e) in [
            (1., 0., 2_f64.powi(1023), 0.),
            (0., 1., 0., 2_f64.powi(1023)),
        ] {
            let t = quadratic(a, 0., sigma, f64::from_bits(1), 0.)
                .try_quadratic_tilt()
                .unwrap();
            let draw = t.try_repricing_draw(z, e).unwrap();
            assert_eq!(draw.log_likelihood_ratio, -2_f64.powi(-51));
        }
        let t = quadratic(0., 1., 0., 1., -2_f64.powi(-200))
            .try_quadratic_tilt()
            .unwrap();
        assert_eq!(
            t.try_repricing_draw(1., 0.).unwrap().log_likelihood_ratio,
            -2_f64.powi(-402)
        );
        let t = quadratic(0., 1e-200, 1e128, 1e128, 0.)
            .try_quadratic_tilt()
            .unwrap();
        assert!(
            (t.try_repricing_draw(1e164, -0.5)
                .unwrap()
                .log_likelihood_ratio
                + 1.)
                .abs()
                < 1e-14
        );
    }

    #[test]
    fn quadratic_tilt_linear_central_and_strict_threshold_limits() {
        let t = quadratic(3., 0., 4., 25., 0.).try_quadratic_tilt().unwrap();
        assert_eq!(
            (t.theta(), t.factor_std_dev(), t.log_weight_bound()),
            (1., 1., -12.5)
        );
        assert_eq!(t.try_log_contribution(4., -3.), Ok(f64::NEG_INFINITY));
        assert_eq!(t.try_log_contribution(1., 0.), Ok(-15.5));
        let tie = quadratic(3., 0., 1., 1., 0.).try_quadratic_tilt().unwrap();
        assert_eq!(tie.try_contribution(-1., 3.), Ok(0.));
        // The linear excess is ε, but separately rounded products tie.
        let eps = f64::EPSILON;
        assert!(tie.try_contribution(1. + 3. * eps, -3. - 8. * eps).unwrap() > 0.);
        let spread = quadratic(1e300, 0., 1e-100, 1e300, 0.)
            .try_quadratic_tilt()
            .unwrap();
        assert_eq!(spread.try_log_contribution(0., 1.), Ok(-0.5));
        // b/σ underflows but b z² and σ ε have the same order of magnitude.
        let disparate = quadratic(0., 1e-200, 1e128, 1e128, 0.)
            .try_quadratic_tilt()
            .unwrap();
        assert!((disparate.try_log_contribution(1e164, -0.5).unwrap() + 1.).abs() < 1e-14);
        let tiny = quadratic(1., 0., 0., f64::from_bits(1), 0.)
            .try_quadratic_tilt()
            .unwrap();
        assert_eq!(tiny.try_contribution(0.25, 0.), Ok(1.));
        let small = quadratic(0.75, 0., 0.75, f64::from_bits(1), 0.)
            .try_quadratic_tilt()
            .unwrap();
        assert_eq!(
            small.try_log_contribution(2_f64.powi(1023), 0.),
            Ok(-2_f64.powi(-50) / 3.)
        );
        // Here L−x = 8z + 2(z²−1) + ε. The two large products round
        // differently if computed independently in binary64.
        let mixed = quadratic(1., 0.5, 1., 10.25, 0.)
            .try_quadratic_tilt()
            .unwrap();
        let delta = 2_f64.powi(-25);
        let e = -8. + 12. * delta - 2. * delta * delta;
        assert_eq!(mixed.try_contribution(-5. + delta, e), Ok(0.));
        assert!(mixed.try_contribution(-5. + delta, e.next_up()).unwrap() > 0.);
        // A dyadic root has v=1.5². At z=−2 the two factor terms cancel.
        let dyadic = quadratic(0.5, 0.5, 1.5, 2.8828125, 0.)
            .try_quadratic_tilt()
            .unwrap();
        assert_eq!(dyadic.try_contribution(-2., 0.), Ok(0.));
        assert!(dyadic.try_contribution(-2., f64::from_bits(1)).unwrap() > 0.);
    }

    #[test]
    fn quadratic_tilt_near_the_mean_and_the_pole() {
        let central = quadratic(0., 2., 0., 8., 0.).try_quadratic_tilt().unwrap();
        assert_eq!(central.theta(), 0.1875);
        assert_eq!(central.factor_std_dev(), 2.);
        assert_eq!(central.try_contribution(-1., 1.), Ok(0.));
        assert_eq!(
            central.try_contribution(2., 0.),
            central.try_contribution(-2., 0.)
        );
        let drift = quadratic(0., 1., 0., 1., -2_f64.powi(-200))
            .try_quadratic_tilt()
            .unwrap();
        assert_eq!(drift.theta(), 2_f64.powi(-201));
        let big = quadratic(0., 2_f64.powi(1022), 0., 2_f64.powi(1023), 0.)
            .try_quadratic_tilt()
            .unwrap();
        assert_eq!(big.theta(), f64::MIN_POSITIVE / 4.);
        assert!((big.log_weight_bound() - 0.5 * (2_f64.ln() - 1.)).abs() < 1e-15);
        let near = quadratic(0., 1., 0., 1. + 2_f64.powi(-30), 0.)
            .try_quadratic_tilt()
            .unwrap();
        assert!((near.log_weight_bound() / (-2_f64.powi(-62)) - 1.).abs() < 1e-9);
        let pole = quadratic(0., 2_f64.powi(-150), 1., 2_f64.powi(149), 0.)
            .try_quadratic_tilt()
            .unwrap();
        assert!((pole.factor_std_dev() / 2_f64.powf(74.75) - 1.).abs() < 1e-14);
        let rare = quadratic(1., 0., 0., 40., 0.).try_quadratic_tilt().unwrap();
        assert_eq!(rare.try_log_contribution(0.25, 0.), Ok(-810.));
        assert_eq!(rare.try_contribution(0.25, 0.), Ok(0.));
        assert!(rare.try_contribution(f64::NAN, 0.).is_err());
        for s in [
            quadratic(0., 0., 0., 1., 0.),
            quadratic(1., -0.1, 0., 1., 0.),
            quadratic(1., 0., -0.1, 1., 0.),
            quadratic(1., 0.25, 1., 1., 0.75),
            quadratic(1., 0., 0., f64::INFINITY, 0.),
        ] {
            assert!(s.try_quadratic_tilt().is_err());
        }
    }

    #[test]
    fn quadratic_tilt_small_t_contour_retains_full_relative_accuracy() {
        // Exact t = 2^-32, z = 1 - 2^-33, eps = 0 sits right on log(dP/dQ) ~ 0,
        // where -trace and -(t z^2 - t) cancel the leading t^2 term.
        let t = 2_f64.powi(-32);
        let tilt = quadratic(0., 1., 0., 1., -2. * t)
            .try_quadratic_tilt()
            .unwrap();
        let draw = tilt.try_repricing_draw(1. - 0.5 * t, 0.).unwrap();
        let exact = (13. / 12. - 2. * t + 3.2 * t * t) * t * t * t;
        assert!(
            ((draw.log_likelihood_ratio - exact) / exact).abs() < 1e-15,
            "got {:e}, exact {:e}",
            draw.log_likelihood_ratio,
            exact
        );
        let mix =
            GaussianQuadraticMixture::from_components(&[(0.5, None), (0.5, Some(tilt))]).unwrap();
        let mix_draw = mix.try_component_draw(1, 1. - 0.5 * t, 0.).unwrap();
        let expected_mix = 0.5 * exact;
        assert!(
            ((mix_draw.log_likelihood_ratio - expected_mix) / expected_mix).abs() < 1e-14,
            "mix got {:e}, expected {:e}",
            mix_draw.log_likelihood_ratio,
            expected_mix
        );
    }

    #[test]
    fn quadratic_mixture_integrates_two_tail_and_smooth_payoff_in_2d() {
        use ql_math::{norm_cdf, norm_pdf, quadrature::gauss_legendre};

        let upside = quadratic(0.8, 0.25, 0.6, 3.2, 0.)
            .try_quadratic_tilt()
            .unwrap();
        let downside = quadratic(-0.9, 0.2, 0.4, 2.8, 0.)
            .try_quadratic_tilt()
            .unwrap();
        assert!(upside.factor_std_dev() > 1. && upside.factor_mean() > 0.);
        assert!(downside.factor_std_dev() > 1. && downside.factor_mean() < 0.);

        let weights = [0.2, 0.5, 0.3];
        let mix = GaussianQuadraticMixture::from_components(&[
            (weights[0], None),
            (weights[1], Some(upside)),
            (weights[2], Some(downside)),
        ])
        .unwrap();
        assert_eq!(mix.len(), 3);
        assert!(!mix.is_empty());

        let (u_hi, u_lo) = (1.75, -1.35);
        let payoff = |z: f64, e: f64| {
            let mut y = 0.3 * (0.15 * z - 0.2 * e).exp() * (1. + 0.5 * z * e);
            if z > u_hi {
                y += 1.5 * (0.2 * z + 0.15 * e).exp();
            }
            if z < u_lo {
                y += (2. - 0.4 * z) * (-0.25 * e).exp();
            }
            y
        };
        let exact = 1.5 * (0.5 * (0.2_f64.powi(2) + 0.15_f64.powi(2))).exp() * norm_cdf(0.2 - u_hi)
            + (2. * norm_cdf(u_lo) + 0.4 * norm_pdf(u_lo)) * (0.5 * 0.25_f64.powi(2)).exp()
            + 0.3 * (1. + 0.5 * 0.15 * -0.2) * (0.5 * (0.15_f64.powi(2) + 0.2_f64.powi(2))).exp();

        let gl = gauss_legendre(32);
        let panel_nodes = |splits: &[f64]| -> Vec<(f64, f64)> {
            let mut pts = Vec::new();
            for win in splits.windows(2) {
                let (a, b) = (win[0], win[1]);
                if b - a < 1e-12 {
                    continue;
                }
                let mid = 0.5 * (a + b);
                let half = 0.5 * (b - a);
                for (&x, &w) in gl.nodes().iter().zip(gl.weights()) {
                    let t = mid + half * x;
                    pts.push((t, half * w * norm_pdf(t)));
                }
            }
            pts
        };
        let eps_pts = panel_nodes(&[-10., -4., 0., 4., 10.]);
        let component_params = [
            (0., 1.),
            (upside.factor_mean(), upside.factor_std_dev()),
            (downside.factor_mean(), downside.factor_std_dev()),
        ];

        // 1. Weighted component draws match E_P[payoff].
        let mut by_component = 0.;
        let total_w: f64 = weights.iter().sum();
        for (i, &(m, sd)) in component_params.iter().enumerate() {
            let mut splits = vec![-10., -5., -2., 0., 2., 5., 10.];
            for u in [u_lo, u_hi] {
                let z_cut = (u - m) / sd;
                if z_cut > -10. && z_cut < 10. {
                    splits.push(z_cut);
                }
            }
            splits.sort_by(f64::total_cmp);
            let z_pts = panel_nodes(&splits);
            let mut comp_int = 0.;
            for &(z, wz) in &z_pts {
                for &(e, we) in &eps_pts {
                    let draw = mix.try_component_draw(i, z, e).unwrap();
                    comp_int +=
                        wz * we * draw.log_likelihood_ratio.exp() * payoff(draw.factor, draw.noise);
                }
            }
            by_component += (weights[i] / total_w) * comp_int;
        }
        assert!(
            (by_component - exact).abs() < 1e-13,
            "component integral {by_component:.16} vs exact {exact:.16}"
        );

        // 2. Shared-shock try_evaluate matches E_P[payoff].
        let mut all_splits = vec![-10., -5., -2., 0., 2., 5., 10.];
        for &(m, sd) in &component_params {
            for u in [u_lo, u_hi] {
                let z_cut = (u - m) / sd;
                if z_cut > -10. && z_cut < 10. {
                    all_splits.push(z_cut);
                }
            }
        }
        all_splits.sort_by(f64::total_cmp);
        let z_pts = panel_nodes(&all_splits);
        let mut evaluated = 0.;
        for &(z, wz) in &z_pts {
            for &(e, we) in &eps_pts {
                let val = mix
                    .try_evaluate(z, e, |f, n| Ok::<f64, QuadraticTiltError>(payoff(f, n)))
                    .unwrap();
                evaluated += wz * we * val;
            }
        }
        assert!(
            (evaluated - exact).abs() < 1e-13,
            "try_evaluate integral {evaluated:.16} vs exact {exact:.16}"
        );
    }

    #[test]
    fn quadratic_mixture_defensive_bound_and_multi_none_aggregation() {
        let up = quadratic(1.5, 0.2, 0.5, 6., 0.)
            .try_quadratic_tilt()
            .unwrap();
        let down = quadratic(-1.2, 0., 0.3, 4., 0.)
            .try_quadratic_tilt()
            .unwrap();

        let no_def =
            GaussianQuadraticMixture::from_components(&[(0.6, Some(up)), (0.4, Some(down))])
                .unwrap();
        assert_eq!(no_def.defensive_log_weight_bound(), None);

        // Multiple None components aggregate into a single original-law mass.
        let def = GaussianQuadraticMixture::from_components(&[
            (0.10, None),
            (0.65, Some(up)),
            (0.25, None),
        ])
        .unwrap();
        let bound = def.defensive_log_weight_bound().unwrap();
        assert!((bound - (1. / 0.35_f64).ln()).abs() < 1e-15);

        for i in 0..def.len() {
            for (z, e) in [
                (-100., -50.),
                (-10., 0.),
                (0., 0.),
                (5., -8.),
                (50., 50.),
                (-1e6, 1e6),
            ] {
                let draw = def.try_component_draw(i, z, e).unwrap();
                assert!(
                    draw.log_likelihood_ratio <= bound + 1e-15,
                    "i={i} z={z} e={e}: {} > {bound}",
                    draw.log_likelihood_ratio
                );
            }
        }
        // Deep in the opposite noise tail (unit variance, n > 0), q_up/p -> 0 so log(dP/dQ_mix) -> bound.
        let deep = def.try_component_draw(0, 0., -100.).unwrap();
        assert!((deep.log_likelihood_ratio - bound).abs() < 1e-15);
    }

    #[test]
    fn quadratic_mixture_extreme_scales_poles_subnormals_and_errors() {
        let tilt = quadratic(-2., 0.25, 1., 14., 0.5)
            .try_quadratic_tilt()
            .unwrap();
        let unit_mix =
            GaussianQuadraticMixture::from_components(&[(1., None), (1., Some(tilt))]).unwrap();
        let huge_mix =
            GaussianQuadraticMixture::from_components(&[(f64::MAX, None), (f64::MAX, Some(tilt))])
                .unwrap();
        assert_eq!(
            huge_mix.defensive_log_weight_bound(),
            Some(std::f64::consts::LN_2)
        );
        for i in 0..2 {
            let d1 = unit_mix.try_component_draw(i, 0.75, -0.5).unwrap();
            let d2 = huge_mix.try_component_draw(i, 0.75, -0.5).unwrap();
            assert_eq!(d1.factor, d2.factor);
            assert_eq!(d1.noise, d2.noise);
            assert!((d1.log_likelihood_ratio - d2.log_likelihood_ratio).abs() < 1e-15);
        }
        let e1 = unit_mix
            .try_evaluate(0.75, -0.5, |f, n| Ok::<f64, QuadraticTiltError>(f * f + n))
            .unwrap();
        let e2 = huge_mix
            .try_evaluate(0.75, -0.5, |f, n| Ok::<f64, QuadraticTiltError>(f * f + n))
            .unwrap();
        assert!((e1 - e2).abs() < 1e-15);

        // Near-pole variance 2^1024 (sd = 2^512) mixed with None, evaluated from both components.
        let pole = quadratic(0., 0.25, 0., 2_f64.powi(1022), 0.)
            .try_quadratic_tilt()
            .unwrap();
        let pole_mix =
            GaussianQuadraticMixture::from_components(&[(0.5, None), (0.5, Some(pole))]).unwrap();
        let d_none_0 = pole_mix.try_component_draw(0, 0., 0.).unwrap();
        assert!((d_none_0.log_likelihood_ratio - std::f64::consts::LN_2).abs() < 1e-15);
        let d_pole_0 = pole_mix.try_component_draw(1, 0., -2.).unwrap();
        assert!((d_pole_0.log_likelihood_ratio - std::f64::consts::LN_2).abs() < 1e-15);
        // Same physical point Z = 2^512 reached from component 0 (z = 2^512) and component 1 (z = 1).
        let d_none_far = pole_mix.try_component_draw(0, 2_f64.powi(512), 0.).unwrap();
        let d_pole_one = pole_mix.try_component_draw(1, 1., 0.).unwrap();
        assert_eq!(d_none_far.factor, 2_f64.powi(512));
        assert_eq!(d_pole_one.factor, 2_f64.powi(512));
        assert_eq!(
            d_none_far.log_likelihood_ratio,
            d_pole_one.log_likelihood_ratio
        );
        assert_eq!(
            pole_mix.try_component_draw(1, 2., 0.),
            Err(QuadraticTiltError::NumericalFailure)
        );
        let pole_eval = pole_mix
            .try_evaluate(1., 0., |_, _| Ok::<f64, QuadraticTiltError>(1.))
            .unwrap();
        assert!((pole_eval - 1.).abs() < 1e-15);

        // Subnormal shift mixed with None at z = 2^1023 retains exact log ratio from both components.
        for (a, sigma, z, e) in [
            (1., 0., 2_f64.powi(1023), 0.),
            (0., 1., 0., 2_f64.powi(1023)),
        ] {
            let sub = quadratic(a, 0., sigma, f64::from_bits(1), 0.)
                .try_quadratic_tilt()
                .unwrap();
            let sub_mix =
                GaussianQuadraticMixture::from_components(&[(0.5, None), (0.5, Some(sub))])
                    .unwrap();
            for i in 0..2 {
                let d = sub_mix.try_component_draw(i, z, e).unwrap();
                assert_eq!(d.log_likelihood_ratio, -2_f64.powi(-52));
            }
        }

        // Callback ordering, zero short-circuit, custom error propagation, and input validation.
        #[derive(Debug, PartialEq)]
        enum CustomErr {
            Tilt(QuadraticTiltError),
            Boom(usize),
        }
        impl From<QuadraticTiltError> for CustomErr {
            fn from(err: QuadraticTiltError) -> Self {
                Self::Tilt(err)
            }
        }
        let mut seen = Vec::new();
        let val = unit_mix
            .try_evaluate(1., 2., |f, n| {
                seen.push((f, n));
                Ok::<f64, CustomErr>(if seen.len() == 1 { 0. } else { 1. })
            })
            .unwrap();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0], (1., 2.));
        let d1 = unit_mix.try_component_draw(1, 1., 2.).unwrap();
        assert_eq!(seen[1], (d1.factor, d1.noise));
        assert!((val - 0.5 * d1.log_likelihood_ratio.exp()).abs() < 1e-15);

        let mut calls = 0;
        let err = unit_mix.try_evaluate(0., 0., |_, _| {
            calls += 1;
            if calls == 1 {
                Err(CustomErr::Boom(calls))
            } else {
                Ok(1.)
            }
        });
        assert_eq!(err, Err(CustomErr::Boom(1)));
        assert_eq!(calls, 1);

        assert_eq!(
            unit_mix.try_evaluate(0., 0., |_, _| Ok::<f64, CustomErr>(f64::NAN)),
            Err(CustomErr::Tilt(QuadraticTiltError::NumericalFailure))
        );
        assert_eq!(
            unit_mix.try_evaluate(f64::NAN, 0., |_, _| {
                panic!("invalid draw must not invoke payoff")
            }),
            Err(CustomErr::Tilt(QuadraticTiltError::InvalidDraw))
        );

        assert_eq!(
            GaussianQuadraticMixture::from_components(&[]),
            Err(QuadraticTiltError::InvalidLoss)
        );
        for bad_mass in [0., -0., -1., f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                GaussianQuadraticMixture::from_components(&[(bad_mass, None)]),
                Err(QuadraticTiltError::InvalidLoss)
            );
        }
        assert_eq!(
            unit_mix.try_component_draw(2, 0., 0.),
            Err(QuadraticTiltError::InvalidDraw)
        );
        assert_eq!(
            unit_mix.try_component_draw(0, f64::INFINITY, 0.),
            Err(QuadraticTiltError::InvalidDraw)
        );
        assert_eq!(
            unit_mix.try_component_draw(0, 0., f64::NAN),
            Err(QuadraticTiltError::InvalidDraw)
        );
    }

    fn assert_within_ulps(actual: f64, expected: f64, max_ulps: u64, label: &str) {
        if actual == expected {
            return;
        }
        assert!(
            actual.is_finite()
                && expected.is_finite()
                && actual.is_sign_positive() == expected.is_sign_positive(),
            "{label}: actual={actual:e} expected={expected:e}"
        );
        let ulps = actual.to_bits().abs_diff(expected.to_bits());
        assert!(
            ulps <= max_ulps,
            "{label}: actual={actual:.17e} expected={expected:.17e} ulps={ulps} > {max_ulps}"
        );
    }

    #[test]
    fn multifactor_1d_parity_matches_scalar_tilt_and_mixture_within_one_ulp() {
        // 1. Normal and extreme cash scales.
        for k in [1., 1e-200, 1e200] {
            let scalar = quadratic(-2. * k, 0.25 * k, k, 14. * k, 0.5 * k)
                .try_quadratic_tilt()
                .unwrap();
            let multi = MultiFactorQuadraticLossSpec::from_diagonal(
                0.5 * k,
                vec![-2. * k],
                vec![0.25 * k],
                k,
                14. * k,
            )
            .unwrap()
            .try_quadratic_tilt()
            .unwrap();
            assert_eq!(multi.dimension(), 1);
            assert_within_ulps(multi.theta(), scalar.theta(), 1, "theta");
            assert_within_ulps(multi.eigen_means()[0], scalar.factor_mean(), 1, "mean");
            assert_within_ulps(multi.eigen_std_devs()[0], scalar.factor_std_dev(), 1, "sd");
            assert_within_ulps(multi.noise_mean(), scalar.noise_mean(), 1, "noise_mean");
            assert_within_ulps(
                multi.log_weight_bound(),
                scalar.log_weight_bound(),
                1,
                "bound",
            );

            let s_mix =
                GaussianQuadraticMixture::from_components(&[(0.3, None), (0.7, Some(scalar))])
                    .unwrap();
            let m_mix = MultiFactorQuadraticMixture::from_components(
                1,
                &[(0.3, None), (0.7, Some(multi.clone()))],
            )
            .unwrap();
            assert_within_ulps(
                m_mix.defensive_log_weight_bound().unwrap(),
                s_mix.defensive_log_weight_bound().unwrap(),
                1,
                "defensive_bound",
            );
            for (z, e) in [(-2., -1.), (0., 2.), (1., 1.), (0., 0.)] {
                assert_within_ulps(
                    multi.try_log_contribution(&[z], e).unwrap(),
                    scalar.try_log_contribution(z, e).unwrap(),
                    1,
                    "log_contrib",
                );
                assert_within_ulps(
                    multi.try_contribution(&[z], e).unwrap(),
                    scalar.try_contribution(z, e).unwrap(),
                    1,
                    "contrib",
                );
                let sd = scalar.try_repricing_draw(z, e).unwrap();
                let md = multi.try_repricing_draw(&[z], e).unwrap();
                assert_within_ulps(md.factors[0], sd.factor, 1, "repricing.factor");
                assert_within_ulps(md.noise, sd.noise, 1, "repricing.noise");
                assert_within_ulps(
                    md.log_likelihood_ratio,
                    sd.log_likelihood_ratio,
                    1,
                    "repricing.llr",
                );
                for idx in 0..2 {
                    let smd = s_mix.try_component_draw(idx, z, e).unwrap();
                    let mmd = m_mix.try_component_draw(idx, &[z], e).unwrap();
                    assert_within_ulps(mmd.factors[0], smd.factor, 1, "mix.factor");
                    assert_within_ulps(mmd.noise, smd.noise, 1, "mix.noise");
                    assert_within_ulps(
                        mmd.log_likelihood_ratio,
                        smd.log_likelihood_ratio,
                        1,
                        "mix.llr",
                    );
                }
                let se = s_mix
                    .try_evaluate(z, e, |f, n| Ok::<f64, QuadraticTiltError>(f * f + n + 2.))
                    .unwrap();
                let me = m_mix
                    .try_evaluate(&[z], e, |f, n| {
                        Ok::<f64, QuadraticTiltError>(f[0] * f[0] + n + 2.)
                    })
                    .unwrap();
                assert_within_ulps(me, se, 1, "mix.eval");
            }
        }

        // 2. Small-t zero contour (t = 2^-32 < 2^-16).
        let t = 2_f64.powi(-32);
        let s_small = quadratic(0., 1., 0., 1., -2. * t)
            .try_quadratic_tilt()
            .unwrap();
        let m_small =
            MultiFactorQuadraticLossSpec::from_diagonal(-2. * t, vec![0.], vec![1.], 0., 1.)
                .unwrap()
                .try_quadratic_tilt()
                .unwrap();
        let z_c = 1. - 0.5 * t;
        assert_within_ulps(
            m_small
                .try_repricing_draw(&[z_c], 0.)
                .unwrap()
                .log_likelihood_ratio,
            s_small
                .try_repricing_draw(z_c, 0.)
                .unwrap()
                .log_likelihood_ratio,
            1,
            "small_t_llr",
        );
        let s_smix =
            GaussianQuadraticMixture::from_components(&[(0.5, None), (0.5, Some(s_small))])
                .unwrap();
        let m_smix =
            MultiFactorQuadraticMixture::from_components(1, &[(0.5, None), (0.5, Some(m_small))])
                .unwrap();
        assert_within_ulps(
            m_smix
                .try_component_draw(1, &[z_c], 0.)
                .unwrap()
                .log_likelihood_ratio,
            s_smix
                .try_component_draw(1, z_c, 0.)
                .unwrap()
                .log_likelihood_ratio,
            1,
            "small_t_mix_llr",
        );

        // 3. Near-pole (v = 2^1024 and noise-asymptote pole).
        let s_pole = quadratic(0., 0.25, 0., 2_f64.powi(1022), 0.)
            .try_quadratic_tilt()
            .unwrap();
        let m_pole = MultiFactorQuadraticLossSpec::from_diagonal(
            0.,
            vec![0.],
            vec![0.25],
            0.,
            2_f64.powi(1022),
        )
        .unwrap()
        .try_quadratic_tilt()
        .unwrap();
        assert_within_ulps(m_pole.theta(), s_pole.theta(), 1, "pole.theta");
        assert_within_ulps(
            m_pole.eigen_std_devs()[0],
            s_pole.factor_std_dev(),
            1,
            "pole.sd",
        );
        assert_within_ulps(
            m_pole.log_weight_bound(),
            s_pole.log_weight_bound(),
            1,
            "pole.bound",
        );
        assert_within_ulps(
            m_pole
                .try_repricing_draw(&[0.], -2.)
                .unwrap()
                .log_likelihood_ratio,
            s_pole
                .try_repricing_draw(0., -2.)
                .unwrap()
                .log_likelihood_ratio,
            1,
            "pole.llr0",
        );
        assert_eq!(
            m_pole.try_repricing_draw(&[2.], 0.),
            Err(QuadraticTiltError::NumericalFailure)
        );
        let s_pmix =
            GaussianQuadraticMixture::from_components(&[(0.5, None), (0.5, Some(s_pole))]).unwrap();
        let m_pmix =
            MultiFactorQuadraticMixture::from_components(1, &[(0.5, None), (0.5, Some(m_pole))])
                .unwrap();
        for (idx, z) in [(0, 2_f64.powi(512)), (1, 1.), (1, 0.)] {
            assert_within_ulps(
                m_pmix
                    .try_component_draw(idx, &[z], 0.)
                    .unwrap()
                    .log_likelihood_ratio,
                s_pmix
                    .try_component_draw(idx, z, 0.)
                    .unwrap()
                    .log_likelihood_ratio,
                1,
                "pole.mix_llr",
            );
        }
        let s_asym = quadratic(0., 2_f64.powi(-150), 1., 2_f64.powi(149), 0.)
            .try_quadratic_tilt()
            .unwrap();
        let m_asym = MultiFactorQuadraticLossSpec::from_diagonal(
            0.,
            vec![0.],
            vec![2_f64.powi(-150)],
            1.,
            2_f64.powi(149),
        )
        .unwrap()
        .try_quadratic_tilt()
        .unwrap();
        assert_within_ulps(
            m_asym.eigen_std_devs()[0],
            s_asym.factor_std_dev(),
            1,
            "asym.sd",
        );
        assert_within_ulps(m_asym.theta(), s_asym.theta(), 1, "asym.theta");

        // 4. Subnormal shifts.
        for (a, sigma, z, e) in [
            (1., 0., 2_f64.powi(1023), 0.),
            (0., 1., 0., 2_f64.powi(1023)),
        ] {
            let s_sub = quadratic(a, 0., sigma, f64::from_bits(1), 0.)
                .try_quadratic_tilt()
                .unwrap();
            let m_sub = MultiFactorQuadraticLossSpec::from_diagonal(
                0.,
                vec![a],
                vec![0.],
                sigma,
                f64::from_bits(1),
            )
            .unwrap()
            .try_quadratic_tilt()
            .unwrap();
            assert_within_ulps(
                m_sub
                    .try_repricing_draw(&[z], e)
                    .unwrap()
                    .log_likelihood_ratio,
                s_sub.try_repricing_draw(z, e).unwrap().log_likelihood_ratio,
                1,
                "sub.llr",
            );
            let s_submix =
                GaussianQuadraticMixture::from_components(&[(0.5, None), (0.5, Some(s_sub))])
                    .unwrap();
            let m_submix =
                MultiFactorQuadraticMixture::from_components(1, &[(0.5, None), (0.5, Some(m_sub))])
                    .unwrap();
            for idx in 0..2 {
                assert_within_ulps(
                    m_submix
                        .try_component_draw(idx, &[z], e)
                        .unwrap()
                        .log_likelihood_ratio,
                    s_submix
                        .try_component_draw(idx, z, e)
                        .unwrap()
                        .log_likelihood_ratio,
                    1,
                    "sub.mix_llr",
                );
            }
        }
    }

    #[test]
    fn multifactor_indefinite_and_pure_concave_spectra_obey_bounds_and_support() {
        // Indefinite d = 2: lambda = [0.12, -0.09].
        let a = vec![0.45, -0.35];
        let lam = vec![0.12, -0.09];
        let sigma = 0.25;
        let c0 = -0.05;
        let threshold = 1.6;
        let indef = MultiFactorQuadraticLossSpec::from_diagonal(
            c0,
            a.clone(),
            lam.clone(),
            sigma,
            threshold,
        )
        .unwrap()
        .try_quadratic_tilt()
        .unwrap();
        let means = indef.eigen_means();
        let sds = indef.eigen_std_devs();
        assert!(sds[0] > 1.0 && sds[1] < 1.0, "sds={sds:?}");
        // Verify saddlepoint mean E_Q[Q] == threshold.
        let tilted_mean = c0
            + (0..2)
                .map(|k| a[k] * means[k] + lam[k] * (means[k] * means[k] + sds[k] * sds[k]))
                .sum::<f64>()
            + sigma * indef.noise_mean();
        assert!(
            (tilted_mean - threshold).abs() < 1e-13,
            "tilted_mean={tilted_mean} vs {threshold}"
        );
        for (z, e) in [
            ([0., 0.], 0.),
            ([1.8, 0.2], 0.5),
            ([-1.2, 2.5], -0.4),
            ([0.4, -0.3], 1.7),
        ] {
            let draw = indef.try_repricing_draw(&z, e).unwrap();
            let loss = c0
                + (0..2)
                    .map(|k| a[k] * draw.factors[k] + lam[k] * draw.factors[k] * draw.factors[k])
                    .sum::<f64>()
                + sigma * draw.noise;
            let exact_llr = 0.5
                * ((0..2)
                    .map(|k| 2. * sds[k].ln() + z[k] * z[k] - draw.factors[k] * draw.factors[k])
                    .sum::<f64>()
                    + e * e
                    - draw.noise * draw.noise);
            assert!((draw.log_likelihood_ratio - exact_llr).abs() < 1e-13);
            let contrib = indef.try_contribution(&z, e).unwrap();
            assert!(contrib <= indef.log_weight_bound().exp() * (1. + 1e-15));
            if loss > threshold {
                assert!((contrib.ln() - exact_llr).abs() < 1e-13);
            } else {
                assert_eq!(contrib, 0.);
            }
        }

        // Pure concave d = 2: lambda = [-0.25, -0.10], sigma = 0.
        // Q_max = sum_k a_k^2 / (4 |lam_k|) = 0.36/1.0 + 0.16/0.4 = 0.76, E[Q] = -0.35.
        let ac = vec![0.6, -0.4];
        let lc = vec![-0.25, -0.10];
        let q_max = 0.76;
        for &x in &[0.50, q_max - 1e-12] {
            let concave =
                MultiFactorQuadraticLossSpec::from_diagonal(0., ac.clone(), lc.clone(), 0., x)
                    .unwrap()
                    .try_quadratic_tilt()
                    .unwrap();
            let csds = concave.eigen_std_devs();
            let cmeans = concave.eigen_means();
            assert!(csds[0] < 1.0 && csds[1] < 1.0, "csds={csds:?}");
            let eq = (0..2)
                .map(|k| ac[k] * cmeans[k] + lc[k] * (cmeans[k] * cmeans[k] + csds[k] * csds[k]))
                .sum::<f64>();
            assert!((eq - x).abs() < 1e-12, "eq={eq} vs x={x}");
            for z in [[0., 0.], [0.3, -0.4], [2.0, -1.5]] {
                let draw = concave.try_repricing_draw(&z, 0.).unwrap();
                let loss: f64 = (0..2)
                    .map(|k| ac[k] * draw.factors[k] + lc[k] * draw.factors[k] * draw.factors[k])
                    .sum();
                let contrib = concave.try_contribution(&z, 0.).unwrap();
                assert!(contrib <= concave.log_weight_bound().exp() * (1. + 1e-15));
                if loss > x {
                    assert!((contrib.ln() - draw.log_likelihood_ratio).abs() < 1e-12);
                } else {
                    assert_eq!(contrib, 0.);
                }
            }
        }
        // Threshold at or above Q_max (or at/below exact E[Q]) -> InvalidLoss.
        for &x_bad in &[q_max, q_max + 0.05, (-0.35_f64).next_down(), -0.50] {
            let res =
                MultiFactorQuadraticLossSpec::from_diagonal(0., ac.clone(), lc.clone(), 0., x_bad)
                    .unwrap()
                    .try_quadratic_tilt();
            assert_eq!(res, Err(QuadraticTiltError::InvalidLoss), "x={x_bad}");
        }
        // Exact dyadic concave boundaries: E[Q] = -0.375, Q_max = 0.75.
        for &x_tie in &[-0.375, 0.75] {
            let res = MultiFactorQuadraticLossSpec::from_diagonal(
                0.,
                vec![0.5, -0.5],
                vec![-0.25, -0.125],
                0.,
                x_tie,
            )
            .unwrap()
            .try_quadratic_tilt();
            assert_eq!(res, Err(QuadraticTiltError::InvalidLoss), "tie x={x_tie}");
        }
        assert!(
            MultiFactorQuadraticLossSpec::from_diagonal(
                0.,
                vec![0.5, -0.5],
                vec![-0.25, -0.125],
                0.,
                0.75_f64.next_down(),
            )
            .unwrap()
            .try_quadratic_tilt()
            .is_ok()
        );
        // Positive idiosyncratic noise removes the finite upper support bound.
        let noisy_concave =
            MultiFactorQuadraticLossSpec::from_diagonal(0., ac, lc, 0.2, q_max + 1.0)
                .unwrap()
                .try_quadratic_tilt()
                .unwrap();
        assert!(noisy_concave.theta() > 0. && noisy_concave.noise_mean() > 0.);

        // Small negative-t branch (t ~ -2^-32) retains relative accuracy.
        let eps_t = 2_f64.powi(-32);
        let neg_small = MultiFactorQuadraticLossSpec::from_diagonal(
            0.,
            vec![0., 0.],
            vec![0., -1.],
            0.,
            -1. + 2. * eps_t,
        )
        .unwrap()
        .try_quadratic_tilt()
        .unwrap();
        let ns_draw = neg_small.try_repricing_draw(&[0., 1.], 0.).unwrap();
        assert!(ns_draw.log_likelihood_ratio < 0. && ns_draw.log_likelihood_ratio.abs() > 1e-20);
    }

    #[test]
    fn multifactor_orthogonal_rotation_invariance_in_3d() {
        // Build an exact 3x3 orthogonal rotation R = G(0,1,0.7) * G(1,2,-0.5) * G(0,2,1.1).
        let givens = |i: usize, j: usize, angle: f64| {
            let mut m = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            let (s, c) = angle.sin_cos();
            m[i][i] = c;
            m[j][j] = c;
            m[i][j] = -s;
            m[j][i] = s;
            m
        };
        let matmul = |x: [[f64; 3]; 3], y: [[f64; 3]; 3]| {
            let mut out = [[0.0; 3]; 3];
            for r in 0..3 {
                for c in 0..3 {
                    out[r][c] = (0..3).map(|k| x[r][k] * y[k][c]).sum();
                }
            }
            out
        };
        let r_mat = matmul(
            matmul(givens(0, 1, 0.7), givens(1, 2, -0.5)),
            givens(0, 2, 1.1),
        );

        let lam = vec![0.35, 0.0, -0.22];
        let a_tilde = vec![0.7, -0.5, 0.4];
        let sigma = 0.3;
        let c0 = -0.1;
        let threshold = 2.5;

        let diag = MultiFactorQuadraticLossSpec::from_diagonal(
            c0,
            a_tilde.clone(),
            lam.clone(),
            sigma,
            threshold,
        )
        .unwrap()
        .try_quadratic_tilt()
        .unwrap();

        let mut a_rot = vec![0.0; 3];
        let mut b_rot = vec![vec![0.0; 3]; 3];
        for i in 0..3 {
            a_rot[i] = (0..3).map(|k| r_mat[i][k] * a_tilde[k]).sum();
            for j in i..3 {
                let val: f64 = (0..3).map(|k| r_mat[i][k] * lam[k] * r_mat[j][k]).sum();
                b_rot[i][j] = val;
                b_rot[j][i] = val;
            }
        }
        let rot = MultiFactorQuadraticLossSpec {
            constant_drift_c0: c0,
            linear_delta: a_rot.clone(),
            quadratic_gamma: b_rot.clone(),
            noise_volatility: sigma,
            threshold,
        }
        .try_quadratic_tilt()
        .unwrap();

        let diag_theta = diag.theta();
        assert!((rot.theta() - diag_theta).abs() < 1e-13);
        assert!((rot.log_weight_bound() - diag.log_weight_bound()).abs() < 1e-13);
        assert!((rot.noise_mean() - diag.noise_mean()).abs() < 1e-13);
        for (s_r, s_d) in rot.eigen_std_devs().iter().zip(diag.eigen_std_devs()) {
            assert!((s_r - s_d).abs() < 1e-13, "sd {s_r} vs {s_d}");
        }

        // Physical density ratio invariance: pushforward of diagonal law under R equals rotated law.
        let mix_diag =
            MultiFactorQuadraticMixture::from_components(3, &[(0.5, None), (0.5, Some(diag))])
                .unwrap();
        let mix_rot =
            MultiFactorQuadraticMixture::from_components(3, &[(0.5, None), (0.5, Some(rot))])
                .unwrap();
        for (z_phys, e) in [
            ([0.4, -0.7, 1.1], 0.2),
            ([-1.5, 0.9, -0.6], -0.8),
            ([2.1, 0.3, -1.4], 1.0),
        ] {
            let mut z_rot = [0.0; 3];
            for i in 0..3 {
                z_rot[i] = (0..3).map(|k| r_mat[i][k] * z_phys[k]).sum();
            }
            let d_diag = mix_diag.try_component_draw(0, &z_phys, e).unwrap();
            let d_rot = mix_rot.try_component_draw(0, &z_rot, e).unwrap();
            assert!(
                (d_diag.log_likelihood_ratio - d_rot.log_likelihood_ratio).abs() < 1e-13,
                "diag={} rot={}",
                d_diag.log_likelihood_ratio,
                d_rot.log_likelihood_ratio
            );
        }

        // Extreme cash scale invariance on rotated indefinite Hessian (Jacobi binary-exponent scaling).
        for scale in [1e-150_f64, 1e150_f64] {
            let scaled = MultiFactorQuadraticLossSpec {
                constant_drift_c0: c0 * scale,
                linear_delta: a_rot.iter().map(|&v| v * scale).collect(),
                quadratic_gamma: b_rot
                    .iter()
                    .map(|row| row.iter().map(|&v| v * scale).collect())
                    .collect(),
                noise_volatility: sigma * scale,
                threshold: threshold * scale,
            }
            .try_quadratic_tilt()
            .unwrap();
            assert!(
                (scaled.theta() * scale - diag_theta).abs() < 1e-12,
                "scale={scale:e}: got {} vs {diag_theta}",
                scaled.theta() * scale
            );
        }
    }

    #[test]
    fn multifactor_cross_basis_mixture_identities_quadrature_and_errors() {
        use ql_math::{norm_pdf, quadrature::gauss_legendre};

        // Two distinct rotated indefinite 2D tilts with different eigenbases.
        let tilt_a = MultiFactorQuadraticLossSpec {
            constant_drift_c0: 0.0,
            linear_delta: vec![0.7, 0.3],
            quadratic_gamma: vec![vec![0.18, 0.14], vec![0.14, -0.10]],
            noise_volatility: 0.4,
            threshold: 2.2,
        }
        .try_quadratic_tilt()
        .unwrap();
        let tilt_b = MultiFactorQuadraticLossSpec {
            constant_drift_c0: 0.0,
            linear_delta: vec![-0.8, 0.5],
            quadratic_gamma: vec![vec![-0.12, -0.11], vec![-0.11, 0.08]],
            noise_volatility: 0.3,
            threshold: 2.0,
        }
        .try_quadratic_tilt()
        .unwrap();

        let no_def = MultiFactorQuadraticMixture::from_components(
            2,
            &[(0.55, Some(tilt_a.clone())), (0.45, Some(tilt_b.clone()))],
        )
        .unwrap();
        assert_eq!(no_def.defensive_log_weight_bound(), None);

        let mix = MultiFactorQuadraticMixture::from_components(
            2,
            &[
                (0.20, None),
                (0.45, Some(tilt_a.clone())),
                (0.35, Some(tilt_b.clone())),
            ],
        )
        .unwrap();
        assert_eq!(mix.dimension(), 2);
        assert_eq!(mix.len(), 3);
        assert!(!mix.is_empty());
        let bound = mix.defensive_log_weight_bound().unwrap();
        assert!((bound - (1.0 / 0.20_f64).ln()).abs() < 1e-15);

        // Defensive bound holds across extreme draws from every component.
        for idx in 0..mix.len() {
            for (z, e) in [
                ([-20., 15.], -10.),
                ([0., 0.], 0.),
                ([12., -18.], 8.),
                ([-50., -50.], 20.),
            ] {
                let d = mix.try_component_draw(idx, &z, e).unwrap();
                assert!(d.log_likelihood_ratio <= bound + 1e-15);
            }
        }

        // Reaching the exact same physical point via component 1 and component 0 yields identical llr.
        let d_from_a = mix.try_component_draw(1, &[0.6, -0.8], 0.4).unwrap();
        let d_from_none = mix
            .try_component_draw(0, &d_from_a.factors, d_from_a.noise)
            .unwrap();
        assert!(
            (d_from_a.log_likelihood_ratio - d_from_none.log_likelihood_ratio).abs() < 1e-13,
            "from_a={} from_none={}",
            d_from_a.log_likelihood_ratio,
            d_from_none.log_likelihood_ratio
        );

        // Pointwise constant-1 identity on multi-None mixture.
        let none_mix =
            MultiFactorQuadraticMixture::from_components(2, &[(0.3, None), (0.7, None)]).unwrap();
        for (z, e) in [([0., 0.], 0.), ([-1.5, 2.3], -0.7), ([4., -3.], 1.2)] {
            let val = none_mix
                .try_evaluate(&z, e, |_, _| Ok::<f64, QuadraticTiltError>(1.0))
                .unwrap();
            assert!((val - 1.0).abs() < 1e-15);
        }

        // Exact 3D Gauss-Legendre quadrature verifies E[try_evaluate(1)] == 1.0 and E[payoff].
        let build_pts = |order: usize, splits: &[f64]| -> Vec<(f64, f64)> {
            let gl = gauss_legendre(order);
            let mut out = Vec::new();
            for win in splits.windows(2) {
                let mid = 0.5 * (win[0] + win[1]);
                let half = 0.5 * (win[1] - win[0]);
                for (&x, &w) in gl.nodes().iter().zip(gl.weights()) {
                    let t = mid + half * x;
                    out.push((t, half * w * norm_pdf(t)));
                }
            }
            out
        };
        let z_pts = build_pts(18, &[-9.0, -3.0, 0.0, 3.0, 9.0]);
        let e_pts = build_pts(14, &[-9.0, -3.0, 0.0, 3.0, 9.0]);
        // Smooth payoff f(x0, x1, e) = exp(0.15*x0 - 0.1*x1 + 0.12*e) * (1 + 0.3*x0*x1).
        // Exact E_P[f] = (1 + 0.3 * 0.15 * (-0.1)) * exp(0.5*(0.15^2 + 0.1^2 + 0.12^2)).
        let exact_payoff = (1.0 + 0.3 * 0.15 * -0.1)
            * (0.5 * (0.15_f64.powi(2) + 0.1_f64.powi(2) + 0.12_f64.powi(2))).exp();
        let (mut int_one, mut int_payoff) = (0.0, 0.0);
        for &(z0, w0) in &z_pts {
            for &(z1, w1) in &z_pts {
                for &(e, we) in &e_pts {
                    let w = w0 * w1 * we;
                    if w < 1e-18 {
                        continue;
                    }
                    let v1 = mix
                        .try_evaluate(&[z0, z1], e, |_, _| Ok::<f64, QuadraticTiltError>(1.0))
                        .unwrap();
                    let vp = mix
                        .try_evaluate(&[z0, z1], e, |f, n| {
                            Ok::<f64, QuadraticTiltError>(
                                (0.15 * f[0] - 0.1 * f[1] + 0.12 * n).exp()
                                    * (1.0 + 0.3 * f[0] * f[1]),
                            )
                        })
                        .unwrap();
                    int_one += w * v1;
                    int_payoff += w * vp;
                }
            }
        }
        assert!((int_one - 1.0).abs() < 1e-11, "int_one={int_one:.15}");
        assert!(
            (int_payoff - exact_payoff).abs() < 1e-11,
            "int_payoff={int_payoff:.15} vs {exact_payoff:.15}"
        );

        // Callback ordering, zero short-circuit, error propagation, and invalid inputs.
        #[derive(Debug, PartialEq)]
        enum CustomErr {
            Tilt(QuadraticTiltError),
            Payoff(usize),
        }
        impl From<QuadraticTiltError> for CustomErr {
            fn from(err: QuadraticTiltError) -> Self {
                Self::Tilt(err)
            }
        }
        let mut calls = 0usize;
        let err = mix.try_evaluate(&[0., 0.], 0., |_, _| {
            calls += 1;
            if calls == 2 {
                Err(CustomErr::Payoff(calls))
            } else {
                Ok(0.0)
            }
        });
        assert_eq!(err, Err(CustomErr::Payoff(2)));
        assert_eq!(calls, 2);

        assert_eq!(
            mix.try_evaluate(&[0., 0.], 0., |_, _| Ok::<f64, CustomErr>(f64::INFINITY)),
            Err(CustomErr::Tilt(QuadraticTiltError::NumericalFailure))
        );
        assert_eq!(
            mix.try_evaluate(&[0.], 0., |_, _| panic!("wrong dim must not call payoff")),
            Err(CustomErr::Tilt(QuadraticTiltError::InvalidDraw))
        );
        assert_eq!(
            mix.try_component_draw(3, &[0., 0.], 0.),
            Err(QuadraticTiltError::InvalidDraw)
        );
        assert_eq!(
            mix.try_component_draw(0, &[0.], 0.),
            Err(QuadraticTiltError::InvalidDraw)
        );
        assert_eq!(
            mix.try_component_draw(0, &[f64::NAN, 0.], 0.),
            Err(QuadraticTiltError::InvalidDraw)
        );

        // Invalid specs and mixture constructions.
        assert_eq!(
            MultiFactorQuadraticLossSpec::from_diagonal(0., vec![], vec![], 0., 1.),
            Err(QuadraticTiltError::InvalidLoss)
        );
        assert_eq!(
            MultiFactorQuadraticLossSpec::from_diagonal(0., vec![1.], vec![1., 2.], 0., 1.),
            Err(QuadraticTiltError::InvalidLoss)
        );
        // Asymmetric Hessian rejected.
        let asym_spec = MultiFactorQuadraticLossSpec {
            constant_drift_c0: 0.,
            linear_delta: vec![1., 0.],
            quadratic_gamma: vec![vec![0.1, 0.2], vec![-0.2, 0.1]],
            noise_volatility: 0.,
            threshold: 2.,
        };
        assert_eq!(
            asym_spec.try_quadratic_tilt(),
            Err(QuadraticTiltError::InvalidLoss)
        );
        // Constant loss rejected.
        assert_eq!(
            MultiFactorQuadraticLossSpec::from_diagonal(0., vec![0., 0.], vec![0., 0.], 0., 1.)
                .unwrap()
                .try_quadratic_tilt(),
            Err(QuadraticTiltError::InvalidLoss)
        );
        // Mixture dimension mismatch / empty / bad mass rejected.
        assert_eq!(
            MultiFactorQuadraticMixture::from_components(0, &[(1.0, None)]),
            Err(QuadraticTiltError::InvalidLoss)
        );
        assert_eq!(
            MultiFactorQuadraticMixture::from_components(2, &[]),
            Err(QuadraticTiltError::InvalidLoss)
        );
        assert_eq!(
            MultiFactorQuadraticMixture::from_components(3, &[(1.0, Some(tilt_a))]),
            Err(QuadraticTiltError::InvalidLoss)
        );
        assert_eq!(
            MultiFactorQuadraticMixture::from_components(2, &[(-0.5, None)]),
            Err(QuadraticTiltError::InvalidLoss)
        );
    }

    #[test]
    fn lugannani_rice_tail_probability_accuracy_and_invariants() {
        use ql_math::norm_cdf;

        // 1. Scalar vs 1D MultiFactorQuadraticTilt parity across scales, regimes, and pole.
        for k in [1., 1e-200, 1e200] {
            for &(a, b, sigma, x, c) in &[
                (-2., 0.25, 1., 14., 0.5),
                (1., 0.1, 0.5, 1.2, 0.),
                (0., 1., 0., 1. + 2_f64.powi(-30), 0.),
                (1., 0.2, 0.3, 4.2, 0.),
            ] {
                let s = quadratic(a * k, b * k, sigma * k, x * k, c * k)
                    .try_quadratic_tilt()
                    .unwrap();
                let m = MultiFactorQuadraticLossSpec::from_diagonal(
                    c * k,
                    vec![a * k],
                    vec![b * k],
                    sigma * k,
                    x * k,
                )
                .unwrap()
                .try_quadratic_tilt()
                .unwrap();
                assert_within_ulps(
                    m.lugannani_rice_tail_probability().unwrap(),
                    s.lugannani_rice_tail_probability().unwrap(),
                    1,
                    "lr_1d_parity",
                );
            }
        }

        // 2. Pure linear Gaussian Q = a Z reduces identically to Phi(-w) from w=1e-8 to subnormal w=38.
        let exact_tail_refs: &[(f64, f64)] = &[
            (1e-8, 4.999_999_960_105_772e-1),
            (1e-4, 4.999_601_057_720_263e-1),
            (0.5, 3.085_375_387_259_869e-1),
            (2.0, 2.275_013_194_817_921e-2),
            (3.999, 3.180_534_005_420_203e-5),
            (4.0, 3.167_124_183_311_992_4e-5),
            (4.001, 3.153_767_893_352_074e-5),
            (6.0, 9.865_876_450_376_98e-10),
            (8.0, 6.220_960_574_271_784e-16),
            // Subnormal Phi(-38) ~= 2.885e-316.
            (38.0, 2.885_428_35e-316),
        ];
        for &(w, exact) in exact_tail_refs {
            let s = quadratic(1., 0., 0., w, 0.).try_quadratic_tilt().unwrap();
            let m = MultiFactorQuadraticLossSpec::from_diagonal(0., vec![1.], vec![0.], 0., w)
                .unwrap()
                .try_quadratic_tilt()
                .unwrap();
            let ps = s.lugannani_rice_tail_probability().unwrap();
            let pm = m.lugannani_rice_tail_probability().unwrap();
            assert_within_ulps(pm, ps, 1, "linear_parity");
            assert_within_ulps(ps, exact, 1, "linear_exact_phi");
            if w <= 6.0 {
                assert!((ps - norm_cdf(-w)).abs() <= 1e-14 * ps.max(1e-16));
            }
        }
        // Extreme underflow and subnormal threshold guard.
        let far = quadratic(1., 0., 0., 1000., 0.)
            .try_quadratic_tilt()
            .unwrap();
        assert_eq!(far.lugannani_rice_tail_probability(), Ok(0.0));
        let tiny = quadratic(1., 0., 0., f64::from_bits(1), 0.)
            .try_quadratic_tilt()
            .unwrap();
        assert_eq!(tiny.lugannani_rice_tail_probability(), Ok(0.5));

        // 3. Chi-square_2 / 2 ~ Exp(1) (exact P(Q > x) = exp(-x)) including tiny w near mean x = 1.
        // Analytic LR has w = sqrt(2*(x - 1 - ln(x))), u = x - 1, approaching the Stirling ratio
        // e / sqrt(2*pi) ~= 1.08444 in the far tail.
        for &x in &[1.0 + 1e-8, 1.0 + 1e-4, 2.0, 5.0, 10.0, 25.0] {
            let chi2 = MultiFactorQuadraticLossSpec::from_diagonal(
                0.,
                vec![0., 0.],
                vec![0.5, 0.5],
                0.,
                x,
            )
            .unwrap()
            .try_quadratic_tilt()
            .unwrap();
            let p_lr = chi2.lugannani_rice_tail_probability().unwrap();
            let exact = (-x).exp();
            let rel_err = (p_lr - exact).abs() / exact;
            assert!(
                rel_err < 0.09,
                "chi2 x={x}: p_lr={p_lr:.12e} exact={exact:.12e} rel_err={rel_err:.4e}"
            );
            if (2.0..=10.0).contains(&x) {
                let w = (2.0 * (x - 1.0 - x.ln())).sqrt();
                let u = x - 1.0;
                let ref_lr = norm_cdf(-w) + ql_math::norm_pdf(w) * (1.0 / u - 1.0 / w);
                assert!(
                    (p_lr - ref_lr).abs() <= 1e-12 * ref_lr,
                    "chi2 x={x}: p_lr={p_lr:.15e} ref_lr={ref_lr:.15e}"
                );
            }
        }
        let chi2_far = MultiFactorQuadraticLossSpec::from_diagonal(
            0.,
            vec![0., 0.],
            vec![0.5, 0.5],
            0.,
            200.0,
        )
        .unwrap()
        .try_quadratic_tilt()
        .unwrap();
        let stirling = std::f64::consts::E / std::f64::consts::TAU.sqrt();
        let w_far = (2.0 * (200.0 - 1.0 - 200.0_f64.ln())).sqrt();
        let expected_far_ratio = stirling * (200.0 / 199.0) * (1.0 - 199.0 / w_far.powi(3));
        let far_ratio = chi2_far.lugannani_rice_tail_probability().unwrap() / (-200.0_f64).exp();
        assert!(
            (far_ratio - expected_far_ratio).abs() < 1e-3,
            "chi2 far_ratio={far_ratio:.6} vs expected={expected_far_ratio:.6}"
        );
        // Near-mean limit at x -> 1+ approaches 0.5 - 1 / (3 * sqrt(2*pi)) without 1/u - 1/w blowup.
        let chi2_mean = MultiFactorQuadraticLossSpec::from_diagonal(
            0.,
            vec![0., 0.],
            vec![0.5, 0.5],
            0.,
            1.0 + 1e-12,
        )
        .unwrap()
        .try_quadratic_tilt()
        .unwrap();
        let edgeworth_limit = 0.5 - 1.0 / (3.0 * std::f64::consts::TAU.sqrt());
        assert!(
            (chi2_mean.lugannani_rice_tail_probability().unwrap() - edgeworth_limit).abs() < 1e-10
        );

        // 4. Chi-square_4 / 2 ~ Gamma(2, 1) (mean 2, exact P(Q > x) = (1 + x) * exp(-x)).
        // Analytic LR has w = sqrt(2*(x - 2 - 2*ln(x/2))), u = (x - 2) / sqrt(2).
        for &x in &[2.0 + 1e-8, 4.0, 8.0, 20.0] {
            let chi4 =
                MultiFactorQuadraticLossSpec::from_diagonal(0., vec![0.; 4], vec![0.5; 4], 0., x)
                    .unwrap()
                    .try_quadratic_tilt()
                    .unwrap();
            let p_lr = chi4.lugannani_rice_tail_probability().unwrap();
            let exact = (1.0 + x) * (-x).exp();
            let rel_err = (p_lr - exact).abs() / exact;
            assert!(
                rel_err < 0.045,
                "chi4 x={x}: p_lr={p_lr:.12e} exact={exact:.12e} rel_err={rel_err:.4e}"
            );
            if (4.0..=8.0).contains(&x) {
                let w = (2.0 * (x - 2.0 - 2.0 * (x * 0.5).ln())).sqrt();
                let u = (x - 2.0) * std::f64::consts::FRAC_1_SQRT_2;
                let ref_lr = norm_cdf(-w) + ql_math::norm_pdf(w) * (1.0 / u - 1.0 / w);
                assert!(
                    (p_lr - ref_lr).abs() <= 1e-12 * ref_lr,
                    "chi4 x={x}: p_lr={p_lr:.15e} ref_lr={ref_lr:.15e}"
                );
            }
        }

        // 5. Indefinite 3D rotational invariance, scale invariance, and concave monotonicity.
        let givens = |i: usize, j: usize, angle: f64| {
            let mut m = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            let (s, c) = angle.sin_cos();
            m[i][i] = c;
            m[j][j] = c;
            m[i][j] = -s;
            m[j][i] = s;
            m
        };
        let matmul = |x: [[f64; 3]; 3], y: [[f64; 3]; 3]| {
            let mut out = [[0.0; 3]; 3];
            for r in 0..3 {
                for c in 0..3 {
                    out[r][c] = (0..3).map(|k| x[r][k] * y[k][c]).sum();
                }
            }
            out
        };
        let r_mat = matmul(
            matmul(givens(0, 1, 0.7), givens(1, 2, -0.5)),
            givens(0, 2, 1.1),
        );
        let lam = vec![0.35, 0.0, -0.22];
        let a_tilde = vec![0.7, -0.5, 0.4];
        let mut a_rot = vec![0.0; 3];
        let mut b_rot = vec![vec![0.0; 3]; 3];
        for i in 0..3 {
            a_rot[i] = (0..3).map(|k| r_mat[i][k] * a_tilde[k]).sum();
            for j in i..3 {
                let val: f64 = (0..3).map(|k| r_mat[i][k] * lam[k] * r_mat[j][k]).sum();
                b_rot[i][j] = val;
                b_rot[j][i] = val;
            }
        }
        for &threshold in &[0.03 + 1e-6, 2.5, 12.0] {
            let diag = MultiFactorQuadraticLossSpec::from_diagonal(
                -0.1,
                a_tilde.clone(),
                lam.clone(),
                0.3,
                threshold,
            )
            .unwrap()
            .try_quadratic_tilt()
            .unwrap();
            let rot = MultiFactorQuadraticLossSpec {
                constant_drift_c0: -0.1,
                linear_delta: a_rot.clone(),
                quadratic_gamma: b_rot.clone(),
                noise_volatility: 0.3,
                threshold,
            }
            .try_quadratic_tilt()
            .unwrap();
            let p_diag = diag.lugannani_rice_tail_probability().unwrap();
            let p_rot = rot.lugannani_rice_tail_probability().unwrap();
            assert!(
                (p_rot - p_diag).abs() <= 1e-12 * p_diag,
                "3d rot x={threshold}: p_rot={p_rot:e} p_diag={p_diag:e}"
            );
            // Extreme cash scaling invariance.
            for scale in [1e-150_f64, 1e150_f64] {
                let scaled = MultiFactorQuadraticLossSpec {
                    constant_drift_c0: -0.1 * scale,
                    linear_delta: a_rot.iter().map(|&v| v * scale).collect(),
                    quadratic_gamma: b_rot
                        .iter()
                        .map(|row| row.iter().map(|&v| v * scale).collect())
                        .collect(),
                    noise_volatility: 0.3 * scale,
                    threshold: threshold * scale,
                }
                .try_quadratic_tilt()
                .unwrap();
                let p_s = scaled.lugannani_rice_tail_probability().unwrap();
                assert!(
                    (p_s - p_diag).abs() <= 1e-11 * p_diag,
                    "scale={scale:e}: p_s={p_s:e} p_diag={p_diag:e}"
                );
            }
        }
        // Pure concave 2D: monotone decreasing probability in (0, 1) across support.
        let mut prev_p = 1.0;
        for &x in &[-0.35 + 1e-6, 0.0, 0.4, 0.72, 0.759] {
            let conc = MultiFactorQuadraticLossSpec::from_diagonal(
                0.,
                vec![0.6, -0.4],
                vec![-0.25, -0.10],
                0.,
                x,
            )
            .unwrap()
            .try_quadratic_tilt()
            .unwrap();
            let p = conc.lugannani_rice_tail_probability().unwrap();
            assert!(p > 0.0 && p < prev_p, "x={x}: p={p} prev={prev_p}");
            prev_p = p;
        }
    }

    #[test]
    fn importance_var_es_exact_quantiles_parity_convergence_and_errors() {
        use ql_math::{PhiloxRng, norm_pdf};

        // 1. Exact unweighted Rockafellar-Uryasev quantiles, ES, and replicate SEs on [10, 20, 30, 40].
        let unit_1d = GaussianQuadraticMixture::from_components(&[(1.0, None)]).unwrap();
        let shocks_4 = [(10., 0.), (20., 0.), (30., 0.), (40., 0.)];
        let est75 = unit_1d
            .try_estimate_shared_var_es(0.75, 1.96, &shocks_4, |f, _| {
                Ok::<f64, QuadraticTiltError>(f)
            })
            .unwrap();
        assert_eq!(est75.var, 30.0);
        assert_eq!(est75.expected_shortfall, 40.0);
        assert!((est75.es_standard_error - 10.0).abs() < 1e-14);
        assert_eq!(est75.tail_probability_at_var, 0.25);
        assert!((est75.tail_probability_standard_error - 0.25).abs() < 1e-14);

        let est80 = unit_1d
            .try_estimate_shared_var_es(0.80, 1.96, &shocks_4, |f, _| {
                Ok::<f64, QuadraticTiltError>(f)
            })
            .unwrap();
        assert_eq!(est80.var, 40.0);
        assert_eq!(est80.expected_shortfall, 40.0);
        assert_eq!(est80.es_standard_error, 0.0);
        assert_eq!(est80.tail_probability_at_var, 0.0);

        let est50 = unit_1d
            .try_estimate_shared_var_es(0.50, 1.96, &shocks_4, |f, _| {
                Ok::<f64, QuadraticTiltError>(f)
            })
            .unwrap();
        assert_eq!(est50.var, 20.0);
        assert_eq!(est50.expected_shortfall, 35.0);

        // 2. Boundary-atom partial splitting, ties, zero/negative losses, and identical losses.
        let est_split = unit_1d
            .try_estimate_shared_var_es(0.25, 1.96, &[(10., 0.), (40., 0.)], |f, _| {
                Ok::<f64, QuadraticTiltError>(f)
            })
            .unwrap();
        assert_eq!(est_split.var, 10.0);
        assert_eq!(est_split.expected_shortfall, 30.0);
        assert!((est_split.es_standard_error - 20.0).abs() < 1e-14);

        // Ties + negative/zero losses (-0.0 merged with +0.0, zero not short-circuited).
        let est_zero = unit_1d
            .try_estimate_shared_var_es(
                0.50,
                1.96,
                &[(-2.0, 0.), (-0.0, 0.), (0.0, 0.), (3.0, 0.)],
                |f, _| Ok::<f64, QuadraticTiltError>(f),
            )
            .unwrap();
        assert_eq!(est_zero.var, 0.0);
        assert_eq!(est_zero.expected_shortfall, 1.5);
        assert!(est_zero.expected_shortfall >= est_zero.var);

        let est_const = unit_1d
            .try_estimate_shared_var_es(
                0.75,
                1.96,
                &[(5., 0.), (5., 0.), (5., 0.), (5., 0.)],
                |f, _| Ok::<f64, QuadraticTiltError>(f),
            )
            .unwrap();
        assert_eq!(est_const.var, 5.0);
        assert_eq!(est_const.expected_shortfall, 5.0);
        assert_eq!(est_const.es_standard_error, 0.0);
        assert_eq!(est_const.var_confidence_interval, Some((5.0, 5.0)));

        // 3. 1D GaussianQuadraticMixture vs d = 1 MultiFactorQuadraticMixture ULP parity.
        let s_tilt = quadratic(1.0, 0.15, 0.3, 3.0, 0.)
            .try_quadratic_tilt()
            .unwrap();
        let m_tilt =
            MultiFactorQuadraticLossSpec::from_diagonal(0., vec![1.0], vec![0.15], 0.3, 3.0)
                .unwrap()
                .try_quadratic_tilt()
                .unwrap();
        let s_mix =
            GaussianQuadraticMixture::from_components(&[(0.7, Some(s_tilt)), (0.3, None)]).unwrap();
        let m_mix =
            MultiFactorQuadraticMixture::from_components(1, &[(0.7, Some(m_tilt)), (0.3, None)])
                .unwrap();
        let rng = PhiloxRng::new(41);
        let shocks_1d: Vec<(f64, f64)> = (0..256)
            .map(|i| {
                let [z, e, _, _] = rng.normal4(0, i);
                (z, e)
            })
            .collect();
        let z_vecs: Vec<[f64; 1]> = shocks_1d.iter().map(|&(z, _)| [z]).collect();
        let shocks_md: Vec<(&[f64], f64)> = z_vecs
            .iter()
            .zip(&shocks_1d)
            .map(|(zv, &(_, e))| (zv.as_slice(), e))
            .collect();
        let draws_1d: Vec<(usize, f64, f64)> = shocks_1d
            .iter()
            .enumerate()
            .map(|(i, &(z, e))| (i % 2, z, e))
            .collect();
        let draws_md: Vec<(usize, &[f64], f64)> = z_vecs
            .iter()
            .zip(&draws_1d)
            .map(|(zv, &(idx, _, e))| (idx, zv.as_slice(), e))
            .collect();

        let s_shared = s_mix
            .try_estimate_shared_var_es(0.95, 1.96, &shocks_1d, |f, n| {
                Ok::<f64, QuadraticTiltError>(f + 0.15 * f * f + 0.3 * n)
            })
            .unwrap();
        let m_shared = m_mix
            .try_estimate_shared_var_es(0.95, 1.96, &shocks_md, |f, n| {
                Ok::<f64, QuadraticTiltError>(f[0] + 0.15 * f[0] * f[0] + 0.3 * n)
            })
            .unwrap();
        let s_comp = s_mix
            .try_estimate_component_var_es(0.95, 1.96, &draws_1d, |f, n| {
                Ok::<f64, QuadraticTiltError>(f + 0.15 * f * f + 0.3 * n)
            })
            .unwrap();
        let m_comp = m_mix
            .try_estimate_component_var_es(0.95, 1.96, &draws_md, |f, n| {
                Ok::<f64, QuadraticTiltError>(f[0] + 0.15 * f[0] * f[0] + 0.3 * n)
            })
            .unwrap();
        for (a, b, tag) in [
            (m_shared, s_shared, "shared"),
            (m_comp, s_comp, "component"),
        ] {
            assert_within_ulps(a.var, b.var, 1, tag);
            assert_within_ulps(a.expected_shortfall, b.expected_shortfall, 1, tag);
            assert_within_ulps(a.es_standard_error, b.es_standard_error, 1, tag);
            assert_within_ulps(a.tail_probability_at_var, b.tail_probability_at_var, 1, tag);
            assert_within_ulps(
                a.tail_probability_standard_error,
                b.tail_probability_standard_error,
                1,
                tag,
            );
            assert_eq!(
                a.var_confidence_interval.is_some(),
                b.var_confidence_interval.is_some()
            );
            if let (Some((al, ah)), Some((bl, bh))) =
                (a.var_confidence_interval, b.var_confidence_interval)
            {
                assert_within_ulps(al, bl, 1, "ci_lo");
                assert_within_ulps(ah, bh, 1, "ci_hi");
            }
        }

        // 4. Exact Gaussian linear loss L = Z ~ N(0, 1) convergence at alpha = 0.999
        // and Sun-Hong ES SE + Glasserman VaR CI calibration.
        let alpha = 0.999;
        let exact_var = 3.090_232_306_167_813;
        let exact_es = norm_pdf(exact_var) / (1.0 - alpha);
        let lin_tilt = quadratic(1.0, 0.0, 0.0, exact_var, 0.0)
            .try_quadratic_tilt()
            .unwrap();
        let lin_mix =
            GaussianQuadraticMixture::from_components(&[(0.85, Some(lin_tilt)), (0.15, None)])
                .unwrap();

        let n_main = 8192_u32;
        let main_shocks: Vec<(f64, f64)> = (0..n_main)
            .map(|i| {
                let [z, e, _, _] = rng.normal4(1, i);
                (z, e)
            })
            .collect();
        let main_est = lin_mix
            .try_estimate_shared_var_es(alpha, 2.575_829_303_548_900_4, &main_shocks, |f, _| {
                Ok::<f64, QuadraticTiltError>(f)
            })
            .unwrap();
        assert!(main_est.expected_shortfall >= main_est.var);
        assert!(
            main_est.es_standard_error < 0.015,
            "es_se={}",
            main_est.es_standard_error
        );
        assert!(
            (main_est.expected_shortfall - exact_es).abs() < 3.5 * main_est.es_standard_error,
            "es={} exact={} se={}",
            main_est.expected_shortfall,
            exact_es,
            main_est.es_standard_error
        );
        let (ci_lo, ci_hi) = main_est.var_confidence_interval.unwrap();
        assert!(ci_lo <= main_est.var && main_est.var <= ci_hi);
        assert!(
            ci_lo <= exact_var && exact_var <= ci_hi,
            "exact_var={exact_var} not in [{ci_lo}, {ci_hi}]"
        );
        assert!(
            (main_est.tail_probability_at_var - (1.0 - alpha)).abs()
                < 3.5 * main_est.tail_probability_standard_error
        );

        // Component-draw estimator convergence on the same Gaussian linear loss.
        let comp_draws: Vec<(usize, f64, f64)> = (0..n_main)
            .map(|i| {
                let [z, e, _, _] = rng.normal4(2, i);
                let idx = if (i % 20) < 17 { 0 } else { 1 };
                (idx, z, e)
            })
            .collect();
        let comp_est = lin_mix
            .try_estimate_component_var_es(alpha, 2.575_829_303_548_900_4, &comp_draws, |f, _| {
                Ok::<f64, QuadraticTiltError>(f)
            })
            .unwrap();
        assert!(comp_est.expected_shortfall >= comp_est.var);
        assert!(
            (comp_est.expected_shortfall - exact_es).abs() < 3.5 * comp_est.es_standard_error,
            "comp es={} exact={} se={}",
            comp_est.expected_shortfall,
            exact_es,
            comp_est.es_standard_error
        );
        let (c_lo, c_hi) = comp_est.var_confidence_interval.unwrap();
        assert!(c_lo <= comp_est.var && comp_est.var <= c_hi);

        // Empirical Sun-Hong SE calibration across 32 independent batches.
        let mut batch_es = Vec::with_capacity(32);
        let mut batch_se = Vec::with_capacity(32);
        for b in 0..32_u32 {
            let batch_shocks: Vec<(f64, f64)> = (0..1024_u32)
                .map(|i| {
                    let [z, e, _, _] = rng.normal4(10 + u64::from(b), i);
                    (z, e)
                })
                .collect();
            let est = lin_mix
                .try_estimate_shared_var_es(alpha, 1.96, &batch_shocks, |f, _| {
                    Ok::<f64, QuadraticTiltError>(f)
                })
                .unwrap();
            batch_es.push(est.expected_shortfall);
            batch_se.push(est.es_standard_error);
        }
        let mean_es = batch_es.iter().sum::<f64>() / batch_es.len() as f64;
        let emp_std = (batch_es.iter().map(|&v| (v - mean_es).powi(2)).sum::<f64>()
            / (batch_es.len() - 1) as f64)
            .sqrt();
        let mean_reported_se = batch_se.iter().sum::<f64>() / batch_se.len() as f64;
        let ratio = emp_std / mean_reported_se;
        assert!(
            (0.60..=1.50).contains(&ratio),
            "Sun-Hong SE calibration ratio={ratio:.3} (emp={emp_std:.5}, rep={mean_reported_se:.5})"
        );

        // 5. Error contracts.
        for bad_alpha in [0.0, 1.0, -0.05, 1.05, f64::NAN, f64::INFINITY] {
            assert_eq!(
                unit_1d.try_estimate_shared_var_es(bad_alpha, 1.96, &shocks_4, |_, _| {
                    panic!("invalid alpha must not call loss_fn")
                }),
                Err(QuadraticTiltError::InvalidLoss)
            );
            assert_eq!(
                m_mix.try_estimate_shared_var_es(bad_alpha, 1.96, &shocks_md, |_, _| {
                    panic!("invalid alpha must not call loss_fn")
                }),
                Err(QuadraticTiltError::InvalidLoss)
            );
        }
        for bad_z in [0.0, -1.96, f64::NAN, f64::INFINITY] {
            assert_eq!(
                unit_1d.try_estimate_shared_var_es(0.95, bad_z, &shocks_4, |_, _| {
                    panic!("invalid ci_z_score must not call loss_fn")
                }),
                Err(QuadraticTiltError::InvalidLoss)
            );
        }
        assert_eq!(
            unit_1d.try_estimate_shared_var_es(0.95, 1.96, &[(1.0, 0.0)], |_, _| {
                panic!("< 2 replicates must not call loss_fn")
            }),
            Err(QuadraticTiltError::InvalidDraw)
        );
        assert_eq!(
            unit_1d.try_estimate_component_var_es(0.95, 1.96, &[(0, 1.0, 0.0)], |_, _| {
                panic!("< 2 replicates must not call loss_fn")
            }),
            Err(QuadraticTiltError::InvalidDraw)
        );
        assert_eq!(
            unit_1d.try_estimate_component_var_es(
                0.95,
                1.96,
                &[(1, 0.0, 0.0), (0, 1.0, 0.0)],
                |f, _| Ok::<f64, QuadraticTiltError>(f)
            ),
            Err(QuadraticTiltError::InvalidDraw)
        );
        assert_eq!(
            m_mix.try_estimate_shared_var_es(
                0.95,
                1.96,
                &[(&[0.0, 1.0][..], 0.0), (&[0.0][..], 0.0)],
                |f, _| Ok::<f64, QuadraticTiltError>(f[0])
            ),
            Err(QuadraticTiltError::InvalidDraw)
        );
        assert_eq!(
            unit_1d.try_estimate_shared_var_es(0.95, 1.96, &shocks_4, |f, _| {
                Ok::<f64, QuadraticTiltError>(if f > 25. { f64::NAN } else { f })
            }),
            Err(QuadraticTiltError::NumericalFailure)
        );
        // Total sampled importance weight <= (1 - alpha) * N -> NumericalFailure.
        let deep_tilt = quadratic(1.0, 0.0, 0.0, 6.0, 0.0)
            .try_quadratic_tilt()
            .unwrap();
        let single_deep =
            GaussianQuadraticMixture::from_components(&[(1.0, Some(deep_tilt))]).unwrap();
        assert_eq!(
            single_deep.try_estimate_shared_var_es(
                0.50,
                1.96,
                &[(0.0, 0.0), (0.5, 0.0)],
                |f, _| Ok::<f64, QuadraticTiltError>(f)
            ),
            Err(QuadraticTiltError::NumericalFailure)
        );
    }

    #[test]
    fn lugannani_rice_quantile_inversion_and_confidence_pitched_tilts() {
        use ql_math::inv_norm_cdf_f64;

        // 1. Scalar 1D vs MultiFactor d=1 ULP parity and exact round-trip across cash scales.
        for scale in [1.0, 1e-150, 1e150] {
            let s_spec = quadratic(1.2 * scale, 0.18 * scale, 0.35 * scale, 0.0, -0.4 * scale);
            let m_spec = MultiFactorQuadraticLossSpec::from_diagonal(
                -0.4 * scale,
                vec![1.2 * scale],
                vec![0.18 * scale],
                0.35 * scale,
                0.0,
            )
            .unwrap();
            for alpha in [0.75, 0.95, 0.99, 0.999, 0.999_999, 1.0 - 1e-12] {
                let p_target = 1.0 - alpha;
                let xs = s_spec.try_lugannani_rice_quantile(alpha).unwrap();
                let xm = m_spec.try_lugannani_rice_quantile(alpha).unwrap();
                assert_within_ulps(xm, xs, 4, "quantile_1d_parity");

                let ts = s_spec.try_quadratic_tilt_for_confidence(alpha).unwrap();
                let tm = m_spec.try_quadratic_tilt_for_confidence(alpha).unwrap();
                let ps = ts.lugannani_rice_tail_probability().unwrap();
                let pm = tm.lugannani_rice_tail_probability().unwrap();
                assert!(
                    (ps - p_target).abs() / p_target < 1e-12,
                    "scale={scale} alpha={alpha}: ps={ps:.16e} target={p_target:.16e}"
                );
                assert!((pm - p_target).abs() / p_target < 1e-12);
            }
        }

        // 2. Pure linear Gaussian recovers exact c0 + sigma_Q * Phi^{-1}(alpha).
        let lin_1d = quadratic(0.8, 0.0, 0.6, -999.0, 2.5); // sigma_Q = 1.0, threshold ignored
        for alpha in [0.55, 0.90, 0.99, 0.9999, 1.0 - 1e-14] {
            let x = lin_1d.try_lugannani_rice_quantile(alpha).unwrap();
            let exact = 2.5 - inv_norm_cdf_f64(1.0 - alpha);
            assert!(
                (x - exact).abs() < 1e-9,
                "alpha={alpha}: x={x:.15} exact={exact:.15}"
            );
            let t = lin_1d.try_quadratic_tilt_for_confidence(alpha).unwrap();
            assert!(
                (t.lugannani_rice_tail_probability().unwrap() / (1.0 - alpha) - 1.0).abs() < 1e-13
            );
        }

        // 3. 3D rotated symmetric-indefinite multi-factor form and 2D purely-concave bounded form.
        let rot_indef = MultiFactorQuadraticLossSpec {
            constant_drift_c0: 0.25,
            linear_delta: vec![0.9, -0.4, 0.3],
            quadratic_gamma: vec![
                vec![0.20, 0.08, -0.05],
                vec![0.08, -0.14, 0.06],
                vec![-0.05, 0.06, 0.05],
            ],
            noise_volatility: 0.25,
            threshold: 0.0, // uncalibrated placeholder ignored by confidence solver
        };
        for alpha in [0.80, 0.99, 0.9999, 1.0 - 1e-11] {
            let x = rot_indef.try_lugannani_rice_quantile(alpha).unwrap();
            let tilt = rot_indef.try_quadratic_tilt_for_confidence(alpha).unwrap();
            let p_lr = tilt.lugannani_rice_tail_probability().unwrap();
            assert!(
                (p_lr / (1.0 - alpha) - 1.0).abs() < 1e-12,
                "rot_indef alpha={alpha}: x={x:.12} p_lr={p_lr:.16e}"
            );
        }

        // Purely-concave bounded upper support: Q(Z) = 1.0 + 1.2*Z0 - 0.3*Z0^2 + 0.8*Z1 - 0.2*Z1^2.
        // Mean mu_Q = 1.0 - 0.5 = 0.5; maximum Q_max = 1.0 + 1.44/1.2 + 0.64/0.8 = 3.0.
        let bounded_concave = MultiFactorQuadraticLossSpec::from_diagonal(
            1.0,
            vec![1.2, 0.8],
            vec![-0.3, -0.2],
            0.0,
            0.0,
        )
        .unwrap();
        for alpha in [0.60, 0.95, 0.999, 0.999_999, 1.0 - 1e-12] {
            let p_target = 1.0 - alpha;
            let x = bounded_concave.try_lugannani_rice_quantile(alpha).unwrap();
            assert!(x > 0.5 && x < 3.0, "bounded x={x} must lie in (0.5, 3.0)");
            let tilt = bounded_concave
                .try_quadratic_tilt_for_confidence(alpha)
                .unwrap();
            let p_lr = tilt.lugannani_rice_tail_probability().unwrap();
            if alpha <= 0.999_999 {
                assert!(
                    (p_lr / p_target - 1.0).abs() < 1e-11,
                    "bounded alpha={alpha}: x={x:.14} p_lr={p_lr:.16e}"
                );
            }
            // Exact 1-ULP root bracketing in x (at 1 - 1e-12, 3.0 - x ~ 2.5e-11 leaves 18 bits).
            let mut s_lo = bounded_concave.clone();
            s_lo.threshold = x.next_down();
            let p_lo = s_lo
                .try_quadratic_tilt()
                .unwrap()
                .lugannani_rice_tail_probability()
                .unwrap();
            let mut s_hi = bounded_concave.clone();
            s_hi.threshold = x.next_up();
            let p_hi = s_hi
                .try_quadratic_tilt()
                .unwrap()
                .lugannani_rice_tail_probability()
                .unwrap();
            assert!(
                p_lo >= p_target && p_target >= p_hi,
                "1-ULP bracket failed at alpha={alpha}: p_lo={p_lo:.16e} target={p_target:.16e} p_hi={p_hi:.16e}"
            );
        }

        // 4. Error contracts: invalid alpha, quantile below mean (1 - alpha >= P_LR(mu_Q^+)), bad spec.
        for bad_alpha in [0.0, 1.0, -0.1, 1.1, f64::NAN, f64::INFINITY] {
            assert_eq!(
                lin_1d.try_lugannani_rice_quantile(bad_alpha),
                Err(QuadraticTiltError::InvalidLoss)
            );
            assert_eq!(
                rot_indef.try_quadratic_tilt_for_confidence(bad_alpha),
                Err(QuadraticTiltError::InvalidLoss)
            );
        }
        // Pure chi^2_1 (a = 0, b = 1, sigma = 0) has skewness sqrt(8) -> P_LR(1^+) = 0.31194 < 0.40,
        // so alpha = 0.60 (p_target = 0.40) lies below the mean and is rejected cleanly.
        let pure_chi2 = quadratic(0.0, 1.0, 0.0, 0.0, 0.0);
        assert_eq!(
            pure_chi2.try_lugannani_rice_quantile(0.60),
            Err(QuadraticTiltError::InvalidLoss)
        );
        assert!(pure_chi2.try_lugannani_rice_quantile(0.95).is_ok());
    }

    #[test]
    fn pilot_mixture_mass_optimization_kkt_and_variance_reduction() {
        use ql_math::PhiloxRng;
        let rng = PhiloxRng::new(909);

        // 1. 1D GaussianQuadraticMixture vs d=1 MultiFactorQuadraticMixture parity & KKT optimality.
        let s_tilt_hi = quadratic(1.0, 0.15, 0.25, 0.0, 0.0)
            .try_quadratic_tilt_for_confidence(0.999)
            .unwrap();
        let s_tilt_mid = quadratic(1.0, 0.15, 0.25, 0.0, 0.0)
            .try_quadratic_tilt_for_confidence(0.97)
            .unwrap();
        let m_tilt_hi =
            MultiFactorQuadraticLossSpec::from_diagonal(0.0, vec![1.0], vec![0.15], 0.25, 0.0)
                .unwrap()
                .try_quadratic_tilt_for_confidence(0.999)
                .unwrap();
        let m_tilt_mid =
            MultiFactorQuadraticLossSpec::from_diagonal(0.0, vec![1.0], vec![0.15], 0.25, 0.0)
                .unwrap()
                .try_quadratic_tilt_for_confidence(0.97)
                .unwrap();

        let s_cands = [None, Some(s_tilt_mid), Some(s_tilt_hi)];
        let m_cands = [None, Some(m_tilt_mid), Some(m_tilt_hi)];

        let pilot_1d: Vec<(usize, f64, f64)> = (0..768_u32)
            .map(|i| {
                let [z, e, _, _] = rng.normal4(0, i);
                ((i as usize) % 3, z, e)
            })
            .collect();
        let z_1d: Vec<[f64; 1]> = pilot_1d.iter().map(|&(_, z, _)| [z]).collect();
        let pilot_md: Vec<(usize, &[f64], f64)> = z_1d
            .iter()
            .zip(&pilot_1d)
            .map(|(zv, &(idx, _, e))| (idx, zv.as_slice(), e))
            .collect();

        let x_tail = quadratic(1.0, 0.15, 0.25, 0.0, 0.0)
            .try_lugannani_rice_quantile(0.999)
            .unwrap();
        let payoff_1d = |f: f64, n: f64| -> Result<f64, QuadraticTiltError> {
            Ok((f + 0.15 * f * f + 0.25 * n - x_tail).max(0.0))
        };

        let floor = 0.05;
        let (s_opt, s_masses) = GaussianQuadraticMixture::try_optimize_component_masses(
            &s_cands, floor, &pilot_1d, payoff_1d,
        )
        .unwrap();
        let (m_opt, m_masses) = MultiFactorQuadraticMixture::try_optimize_component_masses(
            1,
            &m_cands,
            floor,
            &pilot_md,
            |f, n| payoff_1d(f[0], n),
        )
        .unwrap();

        assert_eq!(s_masses.len(), 3);
        assert!((s_masses.iter().sum::<f64>() - 1.0).abs() <= 4.0 * f64::EPSILON);
        for j in 0..3 {
            assert!(s_masses[j] >= floor - 1e-16);
            assert!(
                (s_masses[j] - m_masses[j]).abs() < 1e-11,
                "j={j}: s={} vs m={}",
                s_masses[j],
                m_masses[j]
            );
        }
        assert!(
            (s_opt.defensive_log_weight_bound().unwrap() - (1.0 / s_masses[0]).ln()).abs() < 1e-14
        );
        assert!(
            (m_opt.defensive_log_weight_bound().unwrap()
                - s_opt.defensive_log_weight_bound().unwrap())
            .abs()
                < 1e-11
        );
        // Deep tail excess payoff puts dominant weight on the 99.9%-pitched proposal (index 2).
        assert!(
            s_masses[2] > 0.60,
            "expected 99.9% tilt to dominate: {:?}",
            s_masses
        );

        // Out-of-sample variance reduction vs uniform [1/3, 1/3, 1/3] mixture on 3,000 fresh draws.
        let s_unif = GaussianQuadraticMixture::from_components(&[
            (1.0 / 3.0, None),
            (1.0 / 3.0, Some(s_tilt_mid)),
            (1.0 / 3.0, Some(s_tilt_hi)),
        ])
        .unwrap();
        let sample_m2 = |mix: &GaussianQuadraticMixture, masses: &[f64]| -> f64 {
            let cdf = [masses[0], masses[0] + masses[1]];
            let n_test = 3000_u32;
            let mut sum_sq = 0.0;
            for i in 0..n_test {
                let u = ((i as f64) + 0.5) / (n_test as f64);
                let idx = if u < cdf[0] {
                    0
                } else if u < cdf[1] {
                    1
                } else {
                    2
                };
                let [z, e, _, _] = rng.normal4(77, i);
                let d = mix.try_component_draw(idx, z, e).unwrap();
                let y = payoff_1d(d.factor, d.noise).unwrap();
                if y != 0.0 {
                    let est = y * d.log_likelihood_ratio.exp();
                    sum_sq += est * est;
                }
            }
            sum_sq / (n_test as f64)
        };
        let m2_opt = sample_m2(&s_opt, &s_masses);
        let m2_unif = sample_m2(&s_unif, &[1.0 / 3.0; 3]);
        assert!(
            m2_opt < 0.65 * m2_unif,
            "expected out-of-sample M2 reduction: opt={m2_opt:.6e} vs unif={m2_unif:.6e}"
        );

        // 2. 2D multi-factor asymmetric two-wing dispersion payoff + exact KKT check.
        let wing_a = MultiFactorQuadraticLossSpec {
            constant_drift_c0: 0.0,
            linear_delta: vec![1.1, 0.2],
            quadratic_gamma: vec![vec![0.15, 0.05], vec![0.05, -0.05]],
            noise_volatility: 0.2,
            threshold: 0.0,
        }
        .try_quadratic_tilt_for_confidence(0.995)
        .unwrap();
        let wing_b = MultiFactorQuadraticLossSpec {
            constant_drift_c0: 0.0,
            linear_delta: vec![-0.2, -1.0],
            quadratic_gamma: vec![vec![-0.04, 0.03], vec![0.03, 0.12]],
            noise_volatility: 0.2,
            threshold: 0.0,
        }
        .try_quadratic_tilt_for_confidence(0.995)
        .unwrap();
        let cands_2d = [None, Some(wing_a), Some(wing_b)];
        let z_2d: Vec<[f64; 2]> = (0..600_u32)
            .map(|i| {
                let [z0, z1, _, _] = rng.normal4(5, i);
                [z0, z1]
            })
            .collect();
        let pilot_2d: Vec<(usize, &[f64], f64)> = z_2d
            .iter()
            .enumerate()
            .map(|(i, zv)| {
                let [e, _, _, _] = rng.normal4(6, i as u32);
                (i % 3, zv.as_slice(), e)
            })
            .collect();
        // Asymmetric payoff: wing A weighted 4x stronger than wing B.
        let (_, masses_2d) = MultiFactorQuadraticMixture::try_optimize_component_masses(
            2,
            &cands_2d,
            0.05,
            &pilot_2d,
            |f, n| {
                let la = (1.1 * f[0] + 0.2 * f[1] + 0.15 * f[0] * f[0] + 0.2 * n - 3.2).max(0.0);
                let lb = (-0.2 * f[0] - 1.0 * f[1] + 0.12 * f[1] * f[1] + 0.2 * n - 3.2).max(0.0);
                Ok::<f64, QuadraticTiltError>(4.0 * la + lb)
            },
        )
        .unwrap();
        assert!((masses_2d.iter().sum::<f64>() - 1.0).abs() <= 4.0 * f64::EPSILON);
        assert!(masses_2d.iter().all(|&m| m >= 0.05 - 1e-16));
        assert!(
            masses_2d[1] > masses_2d[2] && masses_2d[2] > 0.05,
            "expected interior asymmetric allocation: {:?}",
            masses_2d
        );

        // 3. Rare-event ~1e-220 underflow immunity (x = 32 -> u_max ~ 512, exp(-2*u_max) == 0 in f64):
        // Wide rescaling still allocates mass to the deep tilt rather than collapsing to uniform!
        let ultra_tilt = quadratic(1.0, 0.0, 0.0, 32.0, 0.0)
            .try_quadratic_tilt()
            .unwrap();
        let ultra_pilot = [
            (0_usize, 0.0, 0.0),
            (1_usize, 0.5, 0.0),
            (1_usize, 1.0, 0.0),
        ];
        let (_, ultra_masses) = GaussianQuadraticMixture::try_optimize_component_masses(
            &[None, Some(ultra_tilt)],
            0.05,
            &ultra_pilot,
            |f, _| Ok::<f64, QuadraticTiltError>(if f > 32.0 { 1.0 } else { 0.0 }),
        )
        .unwrap();
        assert!(
            (ultra_masses[1] - 0.95).abs() < 1e-12,
            "Wide rescaling must prevent 1e-445 underflow to uniform: {:?}",
            ultra_masses
        );

        // 4. All-zero payoff fallback, floor == 1/K boundary, and error contracts.
        let (_, zero_masses) = GaussianQuadraticMixture::try_optimize_component_masses(
            &s_cands,
            0.05,
            &pilot_1d[..6],
            |_, _| Ok::<f64, QuadraticTiltError>(0.0),
        )
        .unwrap();
        for m in zero_masses {
            assert!((m - 1.0 / 3.0).abs() < 1e-15);
        }
        let (_, tight_floor_masses) = GaussianQuadraticMixture::try_optimize_component_masses(
            &s_cands,
            1.0 / 3.0,
            &pilot_1d[..6],
            payoff_1d,
        )
        .unwrap();
        for m in tight_floor_masses {
            assert!((m - 1.0 / 3.0).abs() < 1e-15);
        }

        // Missing None defensive candidate -> InvalidLoss.
        assert_eq!(
            GaussianQuadraticMixture::try_optimize_component_masses(
                &[Some(s_tilt_hi)],
                0.1,
                &[(0, 0.0, 0.0)],
                payoff_1d,
            ),
            Err(QuadraticTiltError::InvalidLoss)
        );
        // Bad min_component_mass -> InvalidLoss.
        for bad_floor in [0.0, -0.1, 0.4, f64::NAN, f64::INFINITY] {
            assert_eq!(
                GaussianQuadraticMixture::try_optimize_component_masses(
                    &s_cands,
                    bad_floor,
                    &pilot_1d[..3],
                    payoff_1d,
                ),
                Err(QuadraticTiltError::InvalidLoss)
            );
        }
        // Empty / invalid pilot draws -> InvalidDraw.
        assert_eq!(
            GaussianQuadraticMixture::try_optimize_component_masses(&s_cands, 0.1, &[], payoff_1d),
            Err(QuadraticTiltError::InvalidDraw)
        );
        assert_eq!(
            GaussianQuadraticMixture::try_optimize_component_masses(
                &s_cands,
                0.1,
                &[(3, 0.0, 0.0)],
                payoff_1d,
            ),
            Err(QuadraticTiltError::InvalidDraw)
        );
        assert_eq!(
            MultiFactorQuadraticMixture::try_optimize_component_masses(
                2,
                &cands_2d,
                0.1,
                &[(0, &[0.0][..], 0.0)],
                |_, _| Ok::<f64, QuadraticTiltError>(1.0),
            ),
            Err(QuadraticTiltError::InvalidDraw)
        );
        // Non-finite payoff -> NumericalFailure.
        assert_eq!(
            GaussianQuadraticMixture::try_optimize_component_masses(
                &s_cands,
                0.1,
                &pilot_1d[..3],
                |_, _| Ok::<f64, QuadraticTiltError>(f64::NAN),
            ),
            Err(QuadraticTiltError::NumericalFailure)
        );
    }

    #[test]
    fn nested_var_allocation_matches_the_constrained_error_minimum() {
        let spec = GordyJunejaNestedRiskSpec {
            total_compute_budget_k: 24.576,
            inner_repricing_noise_std: 1.,
            quantile_loss_density: 0.25,
            tail_density_steepness: 1.,
        };
        // The stationary point is N=16 with 1024 outer draws, each costing 24.
        // Changing the variance slope from 0 to 2 reverses only the bias.
        for scale in [1., 1e-200, 1e200] {
            let scaled = GordyJunejaNestedRiskSpec {
                inner_repricing_noise_std: scale,
                quantile_loss_density: 0.25 / scale,
                tail_density_steepness: 1. / scale,
                ..spec
            };
            for sign in [1., -1.] {
                let r = scaled
                    .try_var_allocation(0.75, 8., (1. - sign) * scale)
                    .unwrap();
                assert!((r.optimal_inner_sample_size / 16. - 1.).abs() < 1e-13);
                assert!((r.optimal_outer_scenarios_k - 1.024).abs() < 1e-13);
                assert!((r.asymptotic_nested_var_bias / scale - sign / 32.).abs() < 1e-14);
                assert!((r.optimal_nested_rmse / scale - 1. / 16.).abs() < 1e-14);
            }
        }
        let flat = spec.try_var_allocation(0.75, 0., 1.).unwrap();
        assert_eq!(flat.optimal_inner_sample_size, 1.);
        assert_eq!(flat.asymptotic_nested_var_bias, 0.);
        // The residual in (1+d)² - (1+2d) vanishes if the square rounds first.
        let d = 2_f64.powi(-27);
        let near = GordyJunejaNestedRiskSpec {
            inner_repricing_noise_std: 1. + d,
            quantile_loss_density: 0.5 / (d * d),
            ..spec
        }
        .try_var_allocation(0.75, 0., 1. + 2. * d)
        .unwrap();
        assert!(near.optimal_inner_sample_size > 1.);
        assert_eq!(
            near.asymptotic_nested_var_bias * near.optimal_inner_sample_size,
            0.5 * d * d
        );
        let capped = spec.try_var_allocation(0.75, 24574., 0.).unwrap();
        assert_eq!(capped.optimal_inner_sample_size, 2.);
        assert_eq!(capped.optimal_outer_scenarios_k, 0.001);
        for (c, overhead, slope) in [
            (0.5, 0., 0.),
            (1., 0., 0.),
            (0.75, -1., 0.),
            (0.75, 24576., 0.),
            (0.75, 0., f64::NAN),
        ] {
            assert!(spec.try_var_allocation(c, overhead, slope).is_err());
        }
    }

    #[test]
    fn nested_var_risk_derivative_includes_the_variance_slope() {
        use ql_ad::Dual;
        let fixed = Dual::<1>::from_value;
        let spec = GordyJunejaNestedRiskSpec {
            total_compute_budget_k: fixed(24.576),
            inner_repricing_noise_std: fixed(1.),
            quantile_loss_density: fixed(0.25),
            tail_density_steepness: fixed(1.),
        };
        let r = spec
            .try_var_allocation(0.75, fixed(8.), Dual::variable(0., 0))
            .unwrap();
        assert!((r.optimal_inner_sample_size.d[0] + 32. / 3.).abs() < 1e-13);
        assert!((r.optimal_nested_rmse.d[0] + 1. / 64.).abs() < 1e-15);
        let invalid = Dual {
            val: 8.,
            d: [f64::NAN],
        };
        assert!(spec.try_var_allocation(0.75, invalid, fixed(0.)).is_err());
    }

    #[test]
    fn acerbi_tasche_properties() {
        let x = vec![-5.0, -2.0, -1.0, 1.0, 2.0, 3.0];
        let y = vec![-3.0, -1.0, 0.0, 1.0, 2.0, 4.0];
        let xy: Vec<f64> = x.iter().zip(&y).map(|(a, b)| a + b).collect();
        let confidence = 0.75;
        let es_x = empirical_expected_shortfall(&x, confidence);
        let es_y = empirical_expected_shortfall(&y, confidence);
        let es_xy = empirical_expected_shortfall(&xy, confidence);
        assert!(es_xy <= es_x + es_y + 1e-12);
        let scaled: Vec<f64> = x.iter().map(|v| 2.0 * v).collect();
        assert!((empirical_expected_shortfall(&scaled, confidence) - 2.0 * es_x).abs() < 1e-12);
        let shifted: Vec<f64> = x.iter().map(|v| v + 3.0).collect();
        assert!((empirical_expected_shortfall(&shifted, confidence) - (es_x - 3.0)).abs() < 1e-12);
        assert!(es_x >= empirical_var(&x, confidence));
    }

    #[test]
    fn euler_allocations_distinguish_a_one_unit_hedge_residual_from_zero() {
        let cov = [vec![1., -1.], vec![-1., 1.]];
        let size = 2_f64.powi(27);
        let weights = [size + 1., size];
        let (vol, rc) = euler_risk_contributions(&cov, &weights);
        assert_eq!(vol, 1.);
        assert_eq!(rc, [size + 1., -size]);
        let report = try_euler_gaussian_es_allocation_v16(&[0.; 2], &cov, &weights, 0.975).unwrap();
        assert!(!report.non_differentiable);
        assert_eq!(
            euler_gaussian_es_allocation_aad(&[0.; 2], &cov, &weights, 0.975),
            report.allocation
        );
        let es = gaussian_expected_shortfall(0., 1., 0.975);
        assert_eq!(report.allocation.es, es);
        assert_eq!(report.allocation.marginal_es, [es, -es]);
        let rho = 1. - f64::EPSILON;
        let near = [vec![1., -rho], vec![-rho, 1.]];
        let (vol, _) = euler_risk_contributions(&near, &[1.; 2]);
        assert!((vol / (2. * (1. - rho)).sqrt() - 1.).abs() < 1e-13);

        // Adding the two symmetric entries first would overflow.
        let large = [vec![1e308; 2], vec![1e308; 2]];
        let allocation = euler_gaussian_es_allocation_aad(&[0.; 2], &large, &[0.1, 0.2], 0.975);
        assert!((allocation.es / (es * 3e153) - 1.).abs() < 1e-14);
        assert!((allocation.marginal_es[0] / (es * 1e154) - 1.).abs() < 1e-14);
    }

    #[test]
    fn foster_hart_preserves_the_nearly_fair_positive_root_and_its_risk() {
        use ql_ad::Dual2;
        let c = Dual2::<1>::from_value;
        for (gain, p, loss, moment) in [(22_f64, 0.125, 4., 283.), (2., 0.5, 3., 4.5)] {
            let h = gain.next_up() - gain;
            let r = evaluate_foster_hart_operational_no_bankruptcy_riskiness(
                &FosterHartOperationalNoBankruptcyRiskinessConfig {
                    upside_gain_amount: Dual2::variable(gain + h, 0),
                    upside_probability: c(p),
                    moderate_loss_amount: c(1.),
                    moderate_loss_probability: c(0.25),
                    maximum_loss_amount: c(loss),
                },
            )
            .foster_hart_critical_wealth_riskiness;
            // R tends to E[g²] / (2 p h) at the fair gamble.
            assert!((r.val * h / moment - 1.).abs() < 1e-13);
            assert!((r.d1[0] * h * h / moment + 1.).abs() < 1e-13);
            assert!((r.d2[0][0] * h.powi(3) / moment - 2.).abs() < 1e-13);
        }
    }

    #[test]
    fn euler_scenario_tail_agrees_with_empirical_es_at_extreme_scales() {
        for pnl in [-1.2e308, -f64::from_bits(1)] {
            let scenarios = vec![vec![pnl]; 8];
            for confidence in [0.75, 0.97] {
                let report = euler_scenario_es_allocation(&scenarios, &[1.], confidence);
                assert_eq!(
                    report.es,
                    empirical_expected_shortfall(&[pnl; 8], confidence)
                );
                assert_eq!(report.es, -pnl);
                assert_eq!(report.component_es, vec![-pnl]);
            }
        }
    }

    #[test]
    fn euler_volatility_scales_to_a_zero_book() {
        use ql_ad::{Dual2, Real};
        let fixed = Dual2::<1>::from_value;
        for scale in [0., 1e-12, 1.] {
            let w = Dual2::variable(scale, 0);
            let (total, contributions) = euler_risk_contributions(&[vec![fixed(25.)]], &[w]);
            let report = factor_risk_attribution(
                &[w],
                &[vec![fixed(1.)]],
                &[vec![fixed(9.)]],
                &[fixed(16.)],
            );
            for volatility in [
                total,
                contributions[0],
                report.total_volatility,
                report.factor_risk_contributions[0] + report.idiosyncratic_risk_contribution,
            ] {
                assert!(volatility.all_lanes_finite());
                assert!((volatility.val - 5. * scale).abs() <= 1e-14 * scale);
                if scale > 0. {
                    assert!((volatility.d1[0] - 5.).abs() < 1e-13);
                }
            }
            assert!(report.systematic_volatility.all_lanes_finite());
            assert!(report.idiosyncratic_volatility.all_lanes_finite());
            let expected_r2 = if scale > 0. { 0.36 } else { 0. };
            assert!((report.r_squared.val - expected_r2).abs() < 1e-14);
        }
    }

    #[test]
    fn aumann_serrano_positive_root_is_independent_of_currency_units() {
        use ql_ad::{Dual2, Real};
        for (mu, sigma, intensity, loss) in [
            (15., 1., 0.05, 30.),
            (0.1, 10., 0.5, 1e5),
            (4., 3., 0.0004, 100.),
            (0.2, 1.5, 0.75, 2.),
        ] {
            for scale in [0.01, 1., 1e5] {
                let unit = Dual2::<1>::variable(1., 0) * scale;
                let result = evaluate_aumann_serrano_economic_riskiness_index(
                    &AumannSerranoEconomicRiskinessSpec {
                        expected_payoff_mu: unit * mu,
                        gaussian_payoff_volatility: unit * sigma,
                        tail_loss_probability: Dual2::from_value(intensity),
                        tail_loss_severity: unit * loss,
                    },
                );
                let alpha = result.critical_cara_acceptance_alpha.val * scale;
                let x = alpha * loss;
                let residual =
                    -mu * alpha + 0.5 * (sigma * alpha).powi(2) + intensity * (x.exp_m1() - x);
                assert!(
                    alpha > 0. && residual.abs() < 1e-9 * mu * alpha,
                    "{residual}"
                );
                let r = result.aumann_serrano_riskiness_index;
                assert!(r.all_lanes_finite());
                assert!((r.val * alpha / scale - 1.).abs() < 1e-13);
                assert!((r.d1[0] - r.val).abs() < 1e-12 * r.val);
                assert!(r.d2[0][0].abs() < 1e-12 * r.val);
                let gaussian = scale * sigma * sigma / (2. * mu);
                assert!((result.gaussian_benchmark_riskiness.val / gaussian - 1.).abs() < 1e-13);
            }
        }
        // A 60-digit implicit solve of the compensated cumulant. Near the
        // Gaussian limit the curvature is small compared with the delta.
        let fixed = Dual2::<1>::from_value;
        let result =
            evaluate_aumann_serrano_economic_riskiness_index(&AumannSerranoEconomicRiskinessSpec {
                expected_payoff_mu: Dual2::variable(0.001, 0),
                gaussian_payoff_volatility: fixed(0.005),
                tail_loss_probability: fixed(1e-8),
                tail_loss_severity: fixed(1e-4),
            });
        let alpha = result.critical_cara_acceptance_alpha;
        assert!((alpha.d2[0][0] + 1.716939507588695e-6).abs() < 1e-16);
    }

    #[test]
    fn foster_hart_wealth_stays_above_the_maximum_loss_and_reports_actual_residuals() {
        use ql_ad::Dual2;
        let fixed = Dual2::<1>::from_value;
        let unit = Dual2::variable(1., 0);
        let result = evaluate_foster_hart_operational_no_bankruptcy_riskiness(
            &FosterHartOperationalNoBankruptcyRiskinessConfig {
                upside_gain_amount: unit * 2.,
                upside_probability: fixed(0.7),
                moderate_loss_amount: unit * 0.5,
                moderate_loss_probability: fixed(0.2),
                maximum_loss_amount: unit,
            },
        );
        for step in result.newton_profile {
            let wealth = step.critical_wealth_iterate.val;
            assert!(wealth > 1.);
            let residual = 0.7 * (2. / wealth).ln_1p()
                + 0.2 * (-0.5 / wealth).ln_1p()
                + 0.1 * (-1. / wealth).ln_1p();
            assert!((step.log_wealth_residual.val - residual).abs() < 2e-14);
        }
        let wealth = result.foster_hart_critical_wealth_riskiness;
        assert!(result.newton_profile[3].log_wealth_residual.val.abs() < 2e-14);
        assert!((wealth.val - 1.0018413762376).abs() < 1e-13);
        assert!((wealth.d1[0] - wealth.val).abs() < 1e-12);
        assert!(wealth.d2[0][0].abs() < 1e-12);
    }

    #[test]
    fn gaussian_and_euler_allocations_match_fd() {
        let means = vec![0.01, 0.02, -0.005];
        let covariance = vec![
            vec![0.04, 0.01, 0.0],
            vec![0.01, 0.09, 0.005],
            vec![0.0, 0.005, 0.025],
        ];
        let weights = vec![0.4, 0.35, 0.25];
        let report = euler_gaussian_es_allocation_aad(&means, &covariance, &weights, 0.975);
        assert!((report.component_es.iter().sum::<f64>() - report.es).abs() < 1e-12);
        let h = 1e-6;
        for i in 0..weights.len() {
            let mut up = weights.clone();
            let mut down = weights.clone();
            up[i] += h;
            down[i] -= h;
            let fd = euler_gaussian_es_allocation_aad(&means, &covariance, &up, 0.975).es;
            let fm = euler_gaussian_es_allocation_aad(&means, &covariance, &down, 0.975).es;
            assert!((report.marginal_es[i] - (fd - fm) / (2.0 * h)).abs() < 1e-8);
        }
        let scenarios = vec![
            vec![-0.10, -0.05, 0.01],
            vec![-0.04, 0.02, -0.02],
            vec![0.01, -0.03, 0.02],
            vec![0.03, 0.04, -0.01],
            vec![0.06, 0.01, 0.03],
        ];
        let scenario = euler_scenario_es_allocation(&scenarios, &weights, 0.8);
        assert!((scenario.component_es.iter().sum::<f64>() - scenario.es).abs() < 1e-12);
        assert!(gaussian_expected_shortfall(0.0, 1.0, 0.975) > gaussian_var(0.0, 1.0, 0.975));
    }
}

#[test]
fn w13_quote_ift_block_pairs_units_boundaries_and_order_barrier() {
    use ql_ad::{Dual2, Real};
    use ql_portfolio::*;
    let payments = |n: usize| (1..=n * 4).map(|i| (i as f64 * 0.25, 0.25)).collect();
    let calibration = ConvertibleMarketQuoteCalibration {
        as_of: ql_time::Date::from_ymd(2024, 1, 2).unwrap(),
        currency: ccb::Currency::Cny,
        equity_ids: vec!["e".into()],
        discount_times: vec![1.0, 2.0],
        credit_curves: vec![ConvertibleQuoteCreditCurve {
            issuer_id: "i".into(),
            times: vec![1.0, 2.0],
            recovery: 0.4,
        }],
        quote_ids: ["spot", "deposit", "irs", "cds1", "cds2"]
            .map(String::from)
            .to_vec(),
        instruments: vec![
            ConvertibleMarketQuoteInstrument::EquitySpot { equity: 0 },
            ConvertibleMarketQuoteInstrument::Deposit {
                maturity: 1.0,
                accrual: 1.0,
            },
            ConvertibleMarketQuoteInstrument::ParIrs {
                payments: vec![(1.0, 1.0), (2.0, 1.0)],
            },
            ConvertibleMarketQuoteInstrument::ParCds {
                credit_curve: 0,
                payments: payments(1),
            },
            ConvertibleMarketQuoteInstrument::ParCds {
                credit_curve: 0,
                payments: payments(2),
            },
        ],
    };
    let k = [100.0, (-0.02_f64).exp(), (-0.05_f64).exp(), 0.015, 0.025];
    let q = calibration.quotes(&k).unwrap();
    let block = calibration
        .pullback::<4>(&k, &q, |k, q| {
            Ok(vec![k[0], -k[1].ln(), k[3].ln(), k[4].ln() + q[1] * q[2]])
        })
        .unwrap();
    let full = calibration
        .pullback::<16>(&k, &q, |k, q| {
            Ok(vec![k[0], -k[1].ln(), k[3].ln(), k[4].ln() + q[1] * q[2]])
        })
        .unwrap();
    for (a, b) in block
        .states
        .iter()
        .chain(&block.calibration)
        .zip(full.states.iter().chain(&full.calibration))
    {
        for (a, b) in std::iter::once(&a.value)
            .chain(&a.gradient)
            .chain(a.hessian.iter().flatten())
            .zip(
                std::iter::once(&b.value)
                    .chain(&b.gradient)
                    .chain(b.hessian.iter().flatten()),
            )
        {
            assert!((a - b).abs() < 2e-11, "{a} != {b}");
        }
    }
    assert!(block.calibration[4].hessian[1][4].abs() > 1e-4);
    // Independent rebootstrap ladder, including IR -> CDS mixed curvature.
    let bootstrap = |quotes: &[f64]| {
        let d1 = 1.0 / (1.0 + quotes[1]);
        let d2 = (1.0 - quotes[2] * d1) / (1.0 + quotes[2]);
        let mut x = [quotes[0], d1, d2, 0.015, 0.025];
        for i in [3, 4] {
            x[i] = ql_math::brent_solve(
                |h| {
                    let mut a = x;
                    a[i] = h;
                    calibration.quotes(&a).unwrap()[i] - quotes[i]
                },
                0.0,
                0.3,
                1e-14,
                150,
            )
            .unwrap();
        }
        x
    };
    let exact = block.calibration[4].hessian[1][4];
    let mut errors = Vec::new();
    for h in [0.003, 0.001, 0.0003] {
        let mut sum = 0.0;
        for a in [-1.0, 1.0] {
            for b in [-1.0, 1.0] {
                let mut q = q.clone();
                q[1] += a * h;
                q[4] += b * h;
                sum += a * b * bootstrap(&q)[4];
            }
        }
        errors.push((sum / (4.0 * h * h) - exact).abs());
    }
    assert!(errors[2] < errors[0] && errors[2] < 1e-5, "{errors:?}");
    let p = Dual2::<4> {
        val: 3.0,
        d1: [1.0; 4],
        d2: [[2.0; 4]; 4],
    };
    let risk = block.pullback(p).unwrap();
    let desk = risk.desk_units(&block.quote_units).unwrap();
    assert_eq!(desk.hessian[0][1], risk.hessian[0][1] * 1e-4);
    assert_eq!(desk.hessian[1][2], risk.hessian[1][2] * 1e-8);
    assert_eq!(desk.hessian[0][0], risk.hessian[0][0]);
    for rate in [-0.03_f64, 0.0, 0.03] {
        let x = [100.0, (-rate).exp(), (-2.0 * rate).exp(), 0.0, 0.0];
        let q = calibration.quotes(&x).unwrap();
        assert_eq!((q[3], q[4]), (0.0, 0.0));
        let b = calibration
            .pullback::<2>(&x, &q, |x, _| Ok(x.to_vec()))
            .unwrap();
        assert!(b.calibration[3].hessian[1][3].abs() > 1e-4);
    }
    let ids = vec!["q".into()];
    assert!(
        implicit_convertible_quote_pullback::<2>(
            &[1.0],
            &ids,
            &[1.0],
            &[1.0],
            |_, q| Ok(vec![q[0] - 1.0]),
            |k, _| Ok(k.to_vec())
        )
        .is_err()
    );
    assert!(
        convertible_quote_jets::<2>(&[1.0], |_| Ok(vec![Dual2 {
            val: 1.0,
            d1: [f64::NAN, 0.0],
            d2: [[0.0; 2]; 2]
        }]))
        .is_err()
    );
    // Independent rational oracle exercises R_kq and direct phi(q) across blocks.
    let rational = implicit_convertible_quote_pullback::<2>(
        &[2.0],
        &["a".into(), "b".into()],
        &[2.0, 3.0],
        &[1.0, 1.0],
        |k, q| Ok(vec![k[0] * q[0] - q[1] - 1.0]),
        |k, q| Ok(vec![k[0] + q[0] * q[1]]),
    )
    .unwrap();
    assert_eq!(rational.states[0].gradient, vec![2.0, 2.5]);
    assert_eq!(
        rational.states[0].hessian,
        vec![vec![1.0, 0.75], vec![0.75, 0.0]]
    );
    // Equal theta/T/U cannot determine the quote-delta margin Hessian.
    let q = Dual2::<1>::variable(0.0, 0);
    let a = q;
    let b = q + q * q * q;
    assert_eq!(a.into_parts(), b.into_parts());
    assert_ne!(
        Dual2::<1>::from_value(1.0).d2[0][0],
        (q * q * 3.0 + 1.0).d2[0][0]
    );
}

#[test]
fn w13_interval_arithmetic_is_outward_and_never_certifies_undefined_nodes() {
    use ql_portfolio::ConvertibleCertifiedInterval as I;
    let xs = [
        -1e308,
        -1.0,
        -f64::from_bits(1),
        -0.0,
        0.0,
        f64::from_bits(1),
        1.0,
        1e308,
    ];
    for a in xs {
        for b in xs {
            for (interval, v) in [
                (I::point(a).plus(I::point(b)), a + b),
                (I::point(a).minus(I::point(b)), a - b),
                (I::point(a).times(I::point(b)), a * b),
            ] {
                if let I::Enclosure { lower, upper } = interval {
                    assert!(v.is_finite() && lower <= v && v <= upper);
                }
            }
        }
    }
    for x in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        assert_eq!(I::point(0.0).times(I::point(x)), I::Uncertified);
        assert_eq!(I::point(x).plus(I::point(-x)), I::Uncertified);
    }
    assert_eq!(I::point(1e308).times(I::point(2.0)), I::Uncertified);
    assert_eq!(I::new(2.0, 1.0), I::Uncertified);
}

mod checked_numerical_repairs_v16 {
    use ql_ad::{Dual2, Real};
    use ql_portfolio::*;
    #[test]
    fn dense_solve_preserves_small_scale_and_live_inverse_jet() {
        let a = vec![vec![Dual2::<1>::variable(1e-16, 0)]];
        let x = try_solve_dense_allocation_v16(&a, &[Dual2::from_value(1.0)]).unwrap()[0];
        assert!((x.val / 1e16 - 1.0).abs() < 1e-14);
        assert!((x.d1[0] / -1e32 - 1.0).abs() < 1e-14);
        assert!((x.d2[0][0] / 2e48 - 1.0).abs() < 1e-14);
        assert_eq!(
            try_solve_dense_allocation_v16(&[vec![1.0]], &[1e16]).unwrap(),
            vec![1e16]
        );
        assert!(try_solve_dense_allocation_v16(&[vec![]], &[1.0]).is_err());
        assert!(try_solve_dense_allocation_v16(&[vec![0.0]], &[1.0]).is_err());
    }
    #[test]
    fn es_origin_retains_mean_marginals_and_rejects_indefinite_covariance() {
        let report = try_euler_gaussian_es_allocation_v16(
            &[0.1, -0.2],
            &[vec![1.0, 0.0], vec![0.0, 1.0]],
            &[0.0, 0.0],
            0.975,
        )
        .unwrap();
        assert!(report.non_differentiable);
        assert_eq!(report.allocation.marginal_es, vec![-0.1, 0.2]);
        assert_eq!(report.allocation.component_es, vec![0.0, 0.0]);
        // The factor exposure -0.8 + 0.2 + 3 * 0.2 is exactly zero in real arithmetic.
        let hedge = try_euler_gaussian_es_allocation_v16(
            &[0.; 3],
            &[vec![1., 1., 3.], vec![1., 1., 3.], vec![3., 3., 9.]],
            &[-0.8, 0.2, 0.2],
            0.975,
        )
        .unwrap();
        assert_eq!(hedge.allocation.es, 0.);
        assert!(hedge.non_differentiable);
        // A large independent asset must not mask a negative variance elsewhere.
        assert!(
            try_euler_gaussian_es_allocation_v16(
                &[0., 0.],
                &[vec![1e20, 0.], vec![0., -1.]],
                &[1., 0.],
                0.975,
            )
            .is_err()
        );
        assert!(
            try_euler_gaussian_es_allocation_v16(
                &[0.0, 0.0],
                &[vec![1.0, 2.0], vec![2.0, 1.0]],
                &[1.0, 1.0],
                0.975
            )
            .is_err()
        );
    }
    #[test]
    fn evar_optimizer_curvature_cancels_for_scaled_losses() {
        for scale in [1.0, 1e7] {
            let theta = Dual2::<1>::variable(scale, 0);
            let out =
                try_entropic_value_at_risk_v16(&[theta * 0.0, -theta, -theta * 3.0], 0.6).unwrap();
            assert!(out.all_lanes_finite());
            assert!((out.val / scale - out.d1[0]).abs() < 1e-11);
            assert!(out.d2[0][0].abs() * scale < 1e-10);
        }
        assert_eq!(
            try_entropic_value_at_risk_v16(&[-3.0, -3.0, 0.0], 0.9).unwrap(),
            3.0
        );
        // A small gap between the worst two losses requires a large tilt.
        let gap = Dual2::<1>::variable(1e-20, 0);
        let c = Dual2::from_value;
        let close = try_entropic_value_at_risk_v16(&[c(0.), gap, c(1.), c(1.)], 0.7).unwrap();
        assert!((close.val / gap.val - close.d1[0]).abs() < 1e-13);
        assert!((close.d2[0][0] * gap.val).abs() < 1e-13);
    }

    #[test]
    fn evar_keeps_root_finding_trials_off_the_reverse_tape() {
        use ql_ad::TapeScope;
        let _scope = TapeScope::guard_with_capacity(128);
        let returns: Vec<_> = (0..32)
            .map(|i| TapeScope::with_active(|t| t.input(i as f64)))
            .collect();
        let output = try_entropic_value_at_risk_v16(&returns, 0.8).unwrap();
        let nodes = TapeScope::with_active(|t| t.len());
        let adjoints = TapeScope::gradient_from(output);
        let shift = returns.iter().map(|&r| adjoints.gradient(r)).sum::<f64>();
        assert!((shift + 1.).abs() < 1e-12);
        assert!(
            nodes < 128 * returns.len(),
            "{nodes} nodes for {} scenarios",
            returns.len()
        );
    }
    #[test]
    fn checked_acd_gamma_domain_and_live_derivatives() {
        for (shape, gamma) in [
            (1.0, 1.0),
            (2.0, std::f64::consts::PI.sqrt() / 2.0),
            (0.1, 3628800.0),
        ] {
            let s = EngleRussellAcdTradeDurationSpec {
                inter_trade_durations: vec![1.0],
                omega: 1.0,
                alpha: 0.0,
                beta: 0.0,
                weibull_shape_gamma: shape,
                initial_expected_duration: 1.0,
                elapsed_time_since_last_trade: 1.0,
                base_price_impact_bps: 1.0,
                duration_impact_elasticity: 1.0,
            };
            let out = try_evaluate_engle_russell_acd_v16(&s).unwrap();
            let expected = shape * gamma.powf(shape);
            assert!((out.wacd_instantaneous_hazard_rate / expected - 1.0).abs() < 2e-13);
        }
        let s = EngleRussellAcdTradeDurationSpec {
            inter_trade_durations: vec![Dual2::from_value(1.0)],
            omega: Dual2::from_value(1.0),
            alpha: Dual2::from_value(0.0),
            beta: Dual2::from_value(0.0),
            weibull_shape_gamma: Dual2::<1>::variable(1.0, 0),
            initial_expected_duration: Dual2::from_value(1.0),
            elapsed_time_since_last_trade: Dual2::from_value(1.0),
            base_price_impact_bps: Dual2::from_value(1.0),
            duration_impact_elasticity: Dual2::from_value(1.0),
        };
        let out = try_evaluate_engle_russell_acd_v16(&s).unwrap();
        assert!(
            (out.wacd_instantaneous_hazard_rate.d1[0] - std::f64::consts::EULER_GAMMA).abs()
                < 1e-12
        );
    }
    #[test]
    fn transient_impact_checked_domain_includes_hidden_lanes() {
        let mut s = ObizhaevaWangTransientImpactSpec {
            order_size: Dual2::<1>::from_value(-1.0),
            volatility: Dual2::from_value(0.1),
            liquidity: Dual2::from_value(1.0),
            resilience: Dual2::from_value(1.0),
            horizon: Dual2::from_value(1.0),
            permanent_impact: Dual2::from_value(0.1),
        };
        assert!(try_evaluate_obizhaeva_wang_transient_impact_v16(&s).is_ok());
        s.horizon = Dual2::from_value(0.0);
        assert!(s.validate().is_err());
        s.horizon = Dual2::from_value(1.0);
        s.liquidity.d2[0][0] = f64::NAN;
        assert!(s.validate().is_err());
    }
    #[test]
    fn checked_propagator_reconstructs_hessian_cost_and_rejects_singular() {
        let mut s = BouchaudWebsterPropagatorImpactSpec {
            metaorder_size_q: 2.0,
            daily_volume_vd: 100.0,
            daily_volatility_sigma: 0.2,
            y_prefactor: 1.0,
            propagator_exponent_beta: 0.5,
            propagator_scale_g0: 1.0,
            regularization_tau0: 1.0,
            temporary_impact_eta: 0.1,
            risk_aversion_lambda: 0.0,
            horizon: 2.0,
            num_slices: 2,
        };
        let out = try_solve_bouchaud_webster_execution_v16(&s).unwrap();
        let q = &out.optimal_u_shaped_trades;
        assert!(
            (out.optimal_propagator_cost
                - 0.5 * (1.2 * (q[0] * q[0] + q[1] * q[1]) + 2.0 / 2f64.sqrt() * q[0] * q[1]))
                .abs()
                < 1e-13
        );
        s.propagator_scale_g0 = 0.0;
        s.temporary_impact_eta = 0.0;
        assert!(try_solve_bouchaud_webster_execution_v16(&s).is_err());
    }

    #[test]
    fn propagator_respects_volume_units_decay_and_allocation_limits() {
        let c = Dual2::<1>::from_value;
        let mut s = BouchaudWebsterPropagatorImpactSpec {
            metaorder_size_q: c(1e-16),
            daily_volume_vd: Dual2::variable(1e-14, 0),
            daily_volatility_sigma: c(0.2),
            y_prefactor: c(1.),
            propagator_exponent_beta: c(0.5),
            propagator_scale_g0: c(1.),
            regularization_tau0: c(1.),
            temporary_impact_eta: c(0.1),
            risk_aversion_lambda: c(0.),
            horizon: c(2.),
            num_slices: 8,
        };
        let report = try_solve_bouchaud_webster_execution_v16(&s).unwrap();
        let peak = report.square_root_peak_impact;
        assert!((peak.val - 0.02).abs() < 1e-16);
        assert!((peak.d1[0] * 1e-14 + 0.01).abs() < 1e-16);
        assert!((peak.d2[0][0] * 1e-28 - 0.015).abs() < 1e-16);
        let legacy = solve_bouchaud_webster_square_root_and_propagator_execution(&s);
        assert_eq!(
            report.optimal_u_shaped_trades.len(),
            legacy.optimal_u_shaped_trades.len()
        );
        for (x, y) in report
            .optimal_u_shaped_trades
            .iter()
            .zip(&legacy.optimal_u_shaped_trades)
        {
            assert_eq!(x.into_parts(), y.into_parts());
        }
        assert_eq!(
            (report.optimal_propagator_cost * 2.).into_parts(),
            legacy.optimal_propagator_cost.into_parts()
        );
        s.propagator_exponent_beta = c(1_f64.next_down());
        let decay = try_solve_bouchaud_webster_execution_v16(&s)
            .unwrap()
            .post_trade_decay_ratio_at_2t;
        assert!(
            (decay.val / (1. - s.propagator_exponent_beta.val) - std::f64::consts::LN_2).abs()
                < 1e-15
        );
        // β=0 is linear and retains the slope at zero size.
        s.propagator_exponent_beta = c(0.);
        s.daily_volume_vd = c(100.);
        s.metaorder_size_q = Dual2::variable(0., 0);
        let linear = try_solve_bouchaud_webster_execution_v16(&s).unwrap();
        assert_eq!(linear.square_root_peak_impact.d1[0], 0.002);
        s.num_slices = usize::MAX;
        assert!(try_solve_bouchaud_webster_execution_v16(&s).is_err());
    }
}

mod dag_convertible_suite {
    use super::common::{default_convertible_market as market, default_convertible_trade};
    use ql_ad::Real;
    use ql_curves::YieldTermStructure;
    use ql_fixed_income::{
        ConvertibleBondSpec, NoticePeriodConvertibleSpec, price_convertible_bond_with_notice,
    };
    use ql_portfolio::{PortfolioDag, PortfolioTrade, build_curve_system};

    fn convertible() -> PortfolioTrade {
        default_convertible_trade(6)
    }

    fn notice_spec<T: Real>(spot: T, rate: T) -> NoticePeriodConvertibleSpec<T> {
        NoticePeriodConvertibleSpec {
            bond: ConvertibleBondSpec {
                spot,
                conversion_ratio: T::one(),
                face_value: T::from_f64(100.0),
                coupon_rate: T::from_f64(0.02),
                coupon_times: (1..=5).map(|year| T::from_f64(year as f64)).collect(),
                maturity: T::from_f64(5.0),
                rate,
                div_yield: T::zero(),
                credit_spread: T::from_f64(0.015),
                vol: T::from_f64(0.2),
                call_price: Some(T::from_f64(130.0)),
                put_price: Some(T::from_f64(95.0)),
            },
            notice_period: T::from_f64(30.0 / 365.0),
            soft_call_trigger_spot: T::from_f64(130.0),
            dividend_time: None,
            dividend_amount: T::zero(),
        }
    }

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance * expected.abs().max(1.0),
            "{actual} != {expected} (relative tolerance {tolerance})"
        );
    }

    #[test]
    fn convertible_value_and_risk_match_full_ad_and_repricing() {
        let market = market();
        let trade = convertible();

        // 1. On an identically flat zero OIS curve (all P(0, t) = 1), per-step curve
        // discounting must match the constant-rate notice-period convertible pricer
        // to machine precision.
        let mut flat_market = market.clone();
        flat_market.ois_quotes = [0.0, 0.0, 0.0];
        let flat_curves = build_curve_system(&flat_market);
        let mut flat_dag = PortfolioDag::new();
        flat_dag
            .try_evaluate_portfolio_typed(std::slice::from_ref(&trade), &flat_market)
            .unwrap();
        let flat_value = flat_dag.cached_trade_valuation(6).unwrap().clone();
        let flat_rate = -flat_curves.curves[0].discount_factor(5.0).ln() / 5.0;
        let spot_bump = 1e-3;
        let flat_price = |spot| {
            price_convertible_bond_with_notice(&notice_spec(spot, flat_rate), 24, 24).0 * 50_000.0
        };
        assert_close(flat_value.npv, flat_price(flat_market.eq_spot), 1e-12);
        assert_close(
            flat_value.eq_delta,
            (flat_price(flat_market.eq_spot + spot_bump)
                - flat_price(flat_market.eq_spot - spot_bump))
                / (2.0 * spot_bump),
            1e-7,
        );

        // 2. On sloped and inverted OIS curves, every intermediate OIS pillar (1Y, 2Y, 5Y)
        // must carry non-zero exact bucketed DV01 matching bump-and-reprice central FD,
        // and the PV must differ from the flat terminal-rate collapse.
        let mut inverted_market = market.clone();
        inverted_market.ois_quotes = [0.055, 0.042, 0.025];
        for case_market in [&market, &inverted_market] {
            let mut dag = PortfolioDag::new();
            dag.try_evaluate_portfolio_typed(std::slice::from_ref(&trade), case_market)
                .unwrap();
            let value = dag.cached_trade_valuation(6).unwrap().clone();
            assert_eq!(value.id, 6);
            assert!(value.npv > 4_000_000.0);
            assert!(value.eq_delta > 0.0);
            assert_eq!(value.par_dv01.len(), 6);
            for (pillar, &dv01) in value.par_dv01.iter().enumerate().take(3) {
                assert!(
                    dv01.abs() > 1.0,
                    "expected non-zero OIS pillar {pillar} DV01 on sloped/inverted curve, got {dv01}"
                );
            }
            assert!(value.par_dv01[3..].iter().all(|x| x.abs() < 1e-8));

            let curves = build_curve_system(case_market);
            let collapsed_rate = -curves.curves[0].discount_factor(5.0).ln() / 5.0;
            let collapsed_pv = price_convertible_bond_with_notice(
                &notice_spec(case_market.eq_spot, collapsed_rate),
                24,
                24,
            )
            .0 * 50_000.0;
            assert!(
                (value.npv - collapsed_pv).abs() > 100.0,
                "term-structure convertible PV {} should differ from collapsed terminal-rate PV {}",
                value.npv,
                collapsed_pv
            );

            let mut up_spot = case_market.clone();
            let mut dn_spot = case_market.clone();
            up_spot.eq_spot += spot_bump;
            dn_spot.eq_spot -= spot_bump;
            let spot_up = PortfolioDag::new()
                .try_evaluate_portfolio_typed(std::slice::from_ref(&trade), &up_spot)
                .unwrap()
                .total_npv;
            let spot_dn = PortfolioDag::new()
                .try_evaluate_portfolio_typed(std::slice::from_ref(&trade), &dn_spot)
                .unwrap()
                .total_npv;
            assert_close(
                value.eq_delta,
                (spot_up - spot_dn) / (2.0 * spot_bump),
                1e-7,
            );

            for pillar in 0..6 {
                let mut up = case_market.clone();
                let mut down = case_market.clone();
                let bump = 1e-6;
                if pillar < 3 {
                    up.ois_quotes[pillar] += bump;
                    down.ois_quotes[pillar] -= bump;
                } else {
                    up.fwd_quotes[pillar - 3] += bump;
                    down.fwd_quotes[pillar - 3] -= bump;
                }
                let up_pv = PortfolioDag::new()
                    .try_evaluate_portfolio_typed(std::slice::from_ref(&trade), &up)
                    .unwrap()
                    .total_npv;
                let down_pv = PortfolioDag::new()
                    .try_evaluate_portfolio_typed(std::slice::from_ref(&trade), &down)
                    .unwrap()
                    .total_npv;
                assert_close(
                    value.par_dv01[pillar],
                    (up_pv - down_pv) / (2.0 * bump),
                    1e-4,
                );
            }
        }
    }

    #[test]
    fn scripted_note_sloped_and_inverted_curve_bucketed_dv01_matches_fd() {
        let mut inverted = market();
        inverted.ois_quotes = [0.055, 0.042, 0.022];
        let program =
            ql_scripting::BytecodeProgram::compile(&ql_scripting::ScriptedProduct::autocallable(
                vec![0.5, 1.0, 2.0, 3.5, 5.0],
                115.0,
                85.0,
                0.05,
                100.0,
                75.0,
                100_000.0,
            ));
        let trade = PortfolioTrade::ScriptedNote {
            id: 77,
            program,
            expiry: 5.0,
        };
        let mut dag = PortfolioDag::new();
        dag.try_evaluate_portfolio_typed(std::slice::from_ref(&trade), &inverted)
            .unwrap();
        let val = dag.cached_trade_valuation(77).unwrap().clone();
        assert_eq!(val.par_dv01.len(), 6);
        for (pillar, &dv01) in val.par_dv01.iter().enumerate().take(3) {
            assert!(
                dv01.abs() > 1.0,
                "expected non-zero OIS pillar {pillar} DV01 on inverted curve for ScriptedNote, got {dv01}"
            );
        }
        assert!(val.par_dv01[3..].iter().all(|x| x.abs() < 1e-8));
        let bump = 1e-6;
        for pillar in 0..3 {
            let mut up = inverted.clone();
            let mut dn = inverted.clone();
            up.ois_quotes[pillar] += bump;
            dn.ois_quotes[pillar] -= bump;
            let pv_up = PortfolioDag::new()
                .try_evaluate_portfolio_typed(std::slice::from_ref(&trade), &up)
                .unwrap()
                .total_npv;
            let pv_dn = PortfolioDag::new()
                .try_evaluate_portfolio_typed(std::slice::from_ref(&trade), &dn)
                .unwrap()
                .total_npv;
            assert_close(val.par_dv01[pillar], (pv_up - pv_dn) / (2.0 * bump), 1e-5);
        }
    }

    #[test]
    fn convertible_cache_tracks_only_live_market_dependencies() {
        let mut market = market();
        let mut trade = convertible();
        if let PortfolioTrade::ConvertibleBond {
            maturity_tenor_idx, ..
        } = &mut trade
        {
            *maturity_tenor_idx = 0;
        }
        let trades = [trade];
        let mut dag = PortfolioDag::new();
        assert!(dag.cached_trade_valuation(6).is_none());
        for (case, dirty, curves) in [
            (0, 1, 1),
            (1, 0, 0),
            (2, 1, 0),
            (3, 1, 0),
            (4, 1, 1),
            (5, 0, 1),
            (6, 0, 1),
            (7, 0, 0),
            (8, 1, 1),
        ] {
            match case {
                2 => market.eq_spot += 1.0,
                3 => market.eq_vol += 0.01,
                4 => market.ois_quotes[0] += 1e-4,
                5 => market.ois_quotes[2] += 1e-4,
                6 => market.fwd_quotes[0] += 1e-4,
                7 => market.heston_params.v0 += 0.01,
                8 => market.ref_date = market.ref_date.add_days(1),
                _ => {}
            }
            let actual = dag.try_evaluate_portfolio_typed(&trades, &market).unwrap();
            assert_eq!(
                (actual.trade_recomputes, actual.curve_recomputes),
                (dirty, curves)
            );
            let expected = PortfolioDag::new().evaluate_portfolio(&market, &trades);
            assert_close(actual.total_npv, expected.total_npv, 1e-12);
            assert_close(actual.total_eq_delta, expected.total_eq_delta, 1e-12);
            for (a, b) in actual.total_par_dv01.iter().zip(expected.total_par_dv01) {
                assert_close(*a, b, 1e-10);
            }
            assert_eq!(dag.cached_trade_valuation(6).unwrap().npv, actual.total_npv);
        }
        dag.evaluate_portfolio(&market, &[]);
        assert!(dag.cached_trade_valuation(6).is_none());
    }

    #[test]
    fn convertible_term_changes_invalidate_cache_and_reject_invalid_maturity() {
        let market = market();
        let original = convertible();
        let mut dag = PortfolioDag::new();
        for field in 0..9 {
            let base = dag.evaluate_portfolio(&market, std::slice::from_ref(&original));
            let mut changed = original.clone();
            if let PortfolioTrade::ConvertibleBond {
                id,
                notional,
                maturity_tenor_idx,
                conversion_ratio,
                coupon_rate,
                credit_spread,
                call_price,
                put_price,
                steps,
            } = &mut changed
            {
                match field {
                    0 => *id += 1,
                    1 => *notional *= -2.0,
                    2 => *maturity_tenor_idx = 1,
                    3 => *conversion_ratio += 0.01,
                    4 => *coupon_rate += 0.001,
                    5 => *credit_spread += 0.001,
                    6 => *call_price = None,
                    7 => *put_price = None,
                    8 => *steps += 1,
                    _ => unreachable!(),
                }
            }
            let trades = [changed];
            let result = dag.evaluate_portfolio(&market, &trades);
            assert_eq!(result.trade_recomputes, 1, "field {field}");
            assert_eq!(result.curve_recomputes, 0);
            if field == 1 {
                assert_eq!(result.total_npv, -2.0 * base.total_npv);
                assert_eq!(result.total_eq_delta, -2.0 * base.total_eq_delta);
                for (a, b) in result.total_par_dv01.iter().zip(base.total_par_dv01) {
                    assert_eq!(*a, -2.0 * b);
                }
            }
            let fresh = PortfolioDag::new().evaluate_portfolio(&market, &trades);
            assert_eq!(result.total_npv, fresh.total_npv);
            assert_eq!(result.total_eq_delta, fresh.total_eq_delta);
            assert_eq!(result.total_par_dv01, fresh.total_par_dv01);
            assert_eq!(dag.evaluate_portfolio(&market, &trades).trade_recomputes, 0);
            assert_eq!(
                dag.evaluate_portfolio(&market, std::slice::from_ref(&original))
                    .trade_recomputes,
                1,
                "reverse invalidation for field {field}"
            );
        }
        let mut out_of_range = original.clone();
        if let PortfolioTrade::ConvertibleBond {
            maturity_tenor_idx, ..
        } = &mut out_of_range
        {
            *maturity_tenor_idx = usize::MAX;
        }
        let mut fresh_dag = PortfolioDag::new();
        fresh_dag
            .try_evaluate_portfolio_typed(std::slice::from_ref(&original), &market)
            .unwrap();
        let mut expected_dag = PortfolioDag::new();
        expected_dag
            .try_evaluate_portfolio_typed(&[original], &market)
            .unwrap();
        assert!(matches!(
            fresh_dag.try_evaluate_portfolio_typed(&[out_of_range], &market),
            Err(ql_portfolio::PortfolioError::InvalidConvertibleInput(_))
        ));
        assert!(fresh_dag == expected_dag);
    }

    #[test]
    fn convertible_rejects_nonpositive_and_nonfinite_market_spots() {
        let mut snapshot = market();
        let trade = convertible();
        for spot in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            snapshot.eq_spot = spot;
            assert!(
                PortfolioDag::new()
                    .try_evaluate_portfolio_typed(std::slice::from_ref(&trade), &snapshot)
                    .is_err()
            );
        }
    }
}

mod risk_and_execution_hardening_suite {
    use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
    use ql_portfolio::{
        AlmgrenChrissSpec, ClosedFormMultiAssetOwSpec, GlassermanImportanceSamplingVaRSpec,
        GlftSpectralSpec, HierarchicalMinimumVarianceSpec, MultiAssetAlmgrenChrissSpec,
        MultiAssetPropagatorSpec, MultiFactorQuadraticLossSpec, MultiPeriodConvexAllocationSpec,
        ObizhaevaWangSpec, PropagatorKernelSpec, QuadraticTiltError, ShrinkageMethod,
        SpectralShrinkageSpec, TerminalExecutionTarget, VecchiaKnotNcoSpec,
        shrink_covariance_matrix, shrink_sample_covariance, solve_closed_form_multi_asset_ow,
        solve_glft_spectral_market_making, solve_hierarchical_minimum_variance,
        solve_multi_asset_propagator_execution, solve_multi_period_convex_allocation,
        solve_vecchia_knot_nco, try_almgren_chriss_execution,
        try_multi_asset_almgren_chriss_execution, try_obizhaeva_wang_execution,
        verify_no_price_manipulation_spd,
    };

    #[test]
    fn avellaneda_stoikov_quotes_have_the_exponential_intensity_limit() {
        use ql_portfolio::{AvellanedaStoikovMmSpec, solve_avellaneda_stoikov_market_making};
        let c = Dual2::<1>::from_value;
        for (gamma, k) in [(0.1_f64, 1.5_f64), (0., 1.5), (0., 0.01)] {
            let r = solve_avellaneda_stoikov_market_making(&AvellanedaStoikovMmSpec {
                mid_price: c(100.),
                initial_inventory: c(0.),
                horizon: c(1.),
                num_steps: 1,
                volatility: c(0.),
                risk_aversion: Dual2::variable(gamma, 0),
                order_book_kappa: c(k),
                base_arrival_intensity: c(1.),
                alpha_drift: c(0.),
            });
            let half = if gamma == 0. {
                1. / k
            } else {
                (gamma / k).ln_1p() / gamma
            };
            let rate = (-k * half).exp();
            let spread = r.optimal_bid_ask_spread;
            assert!((spread.val - 2. * half).abs() < 1e-12);
            assert!((r.bid_fill_intensity.val - rate).abs() < 1e-12);
            assert!((r.expected_spread_capture_pnl.val - 2. * half * rate).abs() < 1e-12);
            if gamma == 0. {
                assert!((spread.d1[0] * k * k + 1.).abs() < 1e-12);
                assert!((spread.d2[0][0] * k.powi(3) - 4. / 3.).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn dark_lit_liquidation_preserves_cost_limits_and_curvature() {
        use ql_portfolio::{DarkLitRoutingSpec, try_optimal_dark_lit_execution};
        let c = Dual2::<1>::from_value;
        for (theta, lambda) in [(0., 0.), (1000., 0.), (1., 1e6)] {
            let spec = DarkLitRoutingSpec {
                initial_inventory: c(1.),
                horizon: c(1.),
                num_steps: 8,
                volatility: c(1.),
                lit_temporary_impact: c(1.),
                lit_permanent_impact: c(0.),
                dark_fill_intensity: c(theta),
                risk_aversion: Dual2::variable(lambda, 0),
            };
            let r = try_optimal_dark_lit_execution(&spec).unwrap();
            assert_eq!(r.pre_fill_inventory_schedule[0].val, 1.);
            assert_eq!(r.pre_fill_inventory_schedule[8].val, 0.);
            for (i, &x) in r.pre_fill_inventory_schedule.iter().enumerate() {
                let expected = x.val * (-theta * i as f64 / 8.).exp();
                assert!((r.expected_inventory_schedule[i].val - expected).abs() < 1e-13);
                assert!(r.lit_trading_rate_schedule[i].all_lanes_finite());
                assert!(r.lit_trading_rate_schedule[i].val >= 0.);
            }
            let cost = r.expected_total_cost;
            assert!(cost.all_lanes_finite() && cost.val >= 0.);
            assert!((cost.val - r.lit_trading_rate_schedule[0].val).abs() < 1e-12);
            if theta == 0. {
                // sqrt(lambda) coth(sqrt(lambda)) = 1 + lambda/3 - lambda²/45 + ...
                assert_eq!(cost.val, 1.);
                assert!((cost.d1[0] - 1. / 3.).abs() < 1e-14);
                assert!((cost.d2[0][0] + 2. / 45.).abs() < 1e-14);
            } else {
                let speed = (0.25 * theta * theta + lambda).sqrt();
                assert!((cost.val - (speed / speed.tanh() - theta * 0.5)).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn scalar_ac_resolves_the_full_horizon_and_zero_risk_derivatives() {
        let c = Dual2::<1>::from_value;
        let jet = try_almgren_chriss_execution(&AlmgrenChrissSpec {
            initial_inventory: c(1.),
            horizon: c(1.),
            num_steps: 2,
            volatility: c(1.),
            temporary_impact: c(1.),
            permanent_impact: c(0.),
            risk_aversion: Dual2::variable(0., 0),
        })
        .unwrap();
        // Two slices give x_1 = 1 / (2 + lambda / 4).
        assert_eq!(jet.inventory_schedule[1].val, 0.5);
        assert_eq!(jet.inventory_schedule[1].d1, [-1. / 16.]);
        assert_eq!(jet.inventory_schedule[1].d2, [[1. / 64.]]);
        for (n, lambda, eta) in [(200_000, 1., 1.), (2000, 1e6, 1.), (2, 1e-16, 1e-16)] {
            let report = try_almgren_chriss_execution(&AlmgrenChrissSpec {
                initial_inventory: 1.,
                horizon: 1.,
                num_steps: n,
                volatility: 1.,
                temporary_impact: eta,
                permanent_impact: 0.,
                risk_aversion: lambda,
            })
            .unwrap();
            let half = n as f64 * (0.5 * (lambda / eta).sqrt() / n as f64).asinh();
            let target = 0.5 / half.cosh();
            assert!((report.inventory_schedule[n / 2] / target - 1.).abs() < 5e-10);
            assert_eq!(report.inventory_schedule[0], 1.);
            assert_eq!(report.inventory_schedule[n], 0.);
            assert!(report.mean_variance_utility.is_finite());
        }
    }

    #[test]
    fn ow_liquidation_conserves_shares_across_cost_units() {
        for scale in [1e-16, 1., 1e15] {
            let report = try_obizhaeva_wang_execution(&ObizhaevaWangSpec {
                initial_inventory: 100.,
                trade_times: vec![0., 0.5, 1.],
                volatility: 1.,
                transient_impact: 0.,
                resilience_speed: 1.,
                temporary_impact: scale,
                risk_aversion: scale,
            })
            .unwrap();
            // The objective per cost unit is q0² + 1.5 q1², with q0 + q1 = 100.
            assert_eq!(report.trade_schedule.len(), 2);
            assert!((report.trade_schedule[0] - 60.).abs() < 1e-12);
            assert!((report.trade_schedule[1] - 40.).abs() < 1e-12);
            assert_eq!(report.inventory_schedule[2], 0.);
            assert!((report.mean_variance_utility / scale - 6000.).abs() < 1e-10);
        }
        // For three equally spaced trades the exponential kernel has a symmetric
        // inverse row-sum vector proportional to [1, 1-exp(-rho dt), 1].
        let d = Dual2::<1>::from_value;
        let rho = Dual2::variable(1e-12, 0);
        let report = try_obizhaeva_wang_execution(&ObizhaevaWangSpec {
            initial_inventory: d(1.),
            trade_times: vec![0., 1., 2., 3.],
            volatility: d(0.),
            transient_impact: d(1.),
            resilience_speed: rho,
            temporary_impact: d(0.),
            risk_aversion: d(0.),
        })
        .unwrap();
        let decay = -(-rho).exp_m1();
        let expected = decay / (d(2.) + decay);
        let middle = report.trade_schedule[1];
        assert!((middle.val - expected.val).abs() < 5e-16);
        assert!((middle.d1[0] - expected.d1[0]).abs() < 1e-12);
        assert!((middle.d2[0][0] - expected.d2[0][0]).abs() < 1e-11);

        let no_transient = try_obizhaeva_wang_execution(&ObizhaevaWangSpec {
            initial_inventory: d(100.),
            trade_times: vec![0., 0.03, 0.2, 0.9, 1.],
            volatility: d(1.),
            transient_impact: d(0.),
            resilience_speed: rho,
            temporary_impact: d(1.),
            risk_aversion: d(1.),
        })
        .unwrap();
        assert_eq!(no_transient.trade_schedule[1].d1, [0.]);
        assert_eq!(no_transient.trade_schedule[1].d2, [[0.]]);
    }

    #[test]
    fn checked_execution_rejects_nonfinite_inputs_and_nonconvex_schedules() {
        let mut ac = AlmgrenChrissSpec {
            initial_inventory: 1.,
            horizon: 1.,
            num_steps: 2,
            volatility: 1.,
            temporary_impact: 1.,
            permanent_impact: 0.,
            risk_aversion: f64::NAN,
        };
        assert!(try_almgren_chriss_execution(&ac).is_err());
        ac.risk_aversion = 0.;
        ac.permanent_impact = 5.;
        assert!(try_almgren_chriss_execution(&ac).is_err());
        ac.permanent_impact = 0.;
        ac.num_steps = usize::MAX;
        assert!(try_almgren_chriss_execution(&ac).is_err());
        let ow = ObizhaevaWangSpec {
            initial_inventory: 1.,
            trade_times: vec![0., f64::NAN],
            volatility: 1.,
            transient_impact: 1.,
            resilience_speed: 1.,
            temporary_impact: 0.,
            risk_aversion: 0.,
        };
        assert!(try_obizhaeva_wang_execution(&ow).is_err());
        let identity = vec![vec![1., 0.], vec![0., 1.]];
        let mut multi = MultiAssetAlmgrenChrissSpec {
            initial_inventory: vec![1., -1.],
            horizon: 1.,
            num_steps: 3,
            covariance: identity.clone(),
            temporary_impact: vec![vec![1., 2.], vec![2., 1.]],
            permanent_impact: vec![vec![0.; 2]; 2],
            risk_aversion: 0.,
        };
        assert!(try_multi_asset_almgren_chriss_execution(&multi).is_err());
        multi.temporary_impact = identity;
        multi.permanent_impact = vec![vec![0., 18.], vec![-18., 0.]];
        assert!(try_multi_asset_almgren_chriss_execution(&multi).is_err());
        multi.permanent_impact = vec![vec![0.; 2]; 2];
        multi.covariance = vec![vec![1., -2.], vec![-2., 1.]];
        assert!(try_multi_asset_almgren_chriss_execution(&multi).is_err());
    }

    #[test]
    fn lugannani_rice_wide_probe_and_ordered_bit_bisection_counterexamples() {
        // 1. Intermediate rate_i > f64::MAX must never abort bracketing on -1e160 * Z^2 + eps.
        let spec_160 =
            MultiFactorQuadraticLossSpec::from_diagonal(0.0, vec![0.0], vec![-1e160], 1.0, 0.0)
                .unwrap();
        let tilt_160 = spec_160.try_quadratic_tilt_for_confidence(0.99).expect(
            "Wide probe should converge without aborting on intermediate rate_i > f64::MAX",
        );
        assert!(tilt_160.theta().is_finite() && tilt_160.theta() > 0.0);
        assert!(tilt_160.log_weight_bound().is_finite());
        let p_160 = tilt_160.lugannani_rice_tail_probability().unwrap();
        assert!((p_160 - 0.01).abs() < 1e-10, "p_160={p_160}");

        // 2. Ordered integer bit-space bisection converges to true quantile ~ +1.01 (NOT 3219.46).
        let alpha_28 = 1.0 - 1e-15;
        let p_target_28 = 1.0 - alpha_28;
        let spec_28 =
            MultiFactorQuadraticLossSpec::from_diagonal(0.0, vec![0.0], vec![-1e28], 1.0, 0.0)
                .unwrap();
        let q_28 = spec_28
            .try_lugannani_rice_quantile(alpha_28)
            .expect("ordered bit-space bisection should locate true quantile");
        assert!(
            q_28 > 0.9 && q_28 < 1.5,
            "expected quantile near +1.01, got {q_28}"
        );
        let tilt_28 =
            MultiFactorQuadraticLossSpec::from_diagonal(0.0, vec![0.0], vec![-1e28], 1.0, q_28)
                .unwrap()
                .try_quadratic_tilt()
                .unwrap();
        let p_28 = tilt_28.lugannani_rice_tail_probability().unwrap();
        assert!(
            ((p_28 - p_target_28) / p_target_28).abs() < 2e-4,
            "q_28={q_28}, p_28={p_28}, p_target={p_target_28}"
        );

        let spec_10 =
            MultiFactorQuadraticLossSpec::from_diagonal(0.0, vec![0.0], vec![-1e10], 1.0, 0.0)
                .unwrap();
        let q_10 = spec_10.try_lugannani_rice_quantile(alpha_28).unwrap();
        let p_10 =
            MultiFactorQuadraticLossSpec::from_diagonal(0.0, vec![0.0], vec![-1e10], 1.0, q_10)
                .unwrap()
                .try_quadratic_tilt()
                .unwrap()
                .lugannani_rice_tail_probability()
                .unwrap();
        assert!(
            ((p_10 - p_target_28) / p_target_28).abs() < 1e-12,
            "q_10={q_10}, p_10={p_10}, p_target={p_target_28}"
        );

        // 3. Q = -1 + Z^2 near p_limit returns InvalidLoss rather than NumericalFailure on subnormal theta.
        let gamma1 = 8.0 / (2.0 * 2.0_f64.sqrt());
        let p_limit = 0.5 - gamma1 / (6.0 * std::f64::consts::TAU.sqrt());
        let spec_1d = GlassermanImportanceSamplingVaRSpec {
            portfolio_linear_delta_exposure_a: 0.0,
            portfolio_quadratic_gamma_exposure_b: 1.0,
            idiosyncratic_noise_volatility_sigma_e: 0.0,
            tail_loss_threshold_x: 1.0,
            constant_loss_drift_c0: -1.0,
            confidence_level_alpha: 0.99,
            effective_sample_paths_n: 1000.0,
        };
        let spec_mf =
            MultiFactorQuadraticLossSpec::from_diagonal(-1.0, vec![0.0], vec![1.0], 0.0, 1.0)
                .unwrap();
        assert_eq!(
            spec_1d.try_lugannani_rice_quantile(1.0 - p_limit),
            Err(QuadraticTiltError::InvalidLoss)
        );
        assert_eq!(
            spec_mf.try_lugannani_rice_quantile(1.0 - p_limit),
            Err(QuadraticTiltError::InvalidLoss)
        );
        let mut alpha_probe = 1.0 - p_limit;
        for _ in 0..8 {
            alpha_probe = alpha_probe.next_up();
            for res in [
                spec_1d.try_lugannani_rice_quantile(alpha_probe),
                spec_mf.try_lugannani_rice_quantile(alpha_probe),
            ] {
                if let Err(err) = res {
                    assert_eq!(
                        err,
                        QuadraticTiltError::InvalidLoss,
                        "near p_limit must never fail with NumericalFailure on subnormal theta"
                    );
                }
            }
        }
    }

    #[test]
    fn glft_spectral_10min_horizon_no_overflow_and_exact_ad() {
        let spec = GlftSpectralSpec {
            max_inventory_q: 10,
            risk_aversion_gamma: 0.01_f64,
            volatility_sigma: 0.3,
            arrival_baseline_a: 5.0,
            fill_decay_k: 1.5,
            horizon: 600.0,
        };
        let rep = solve_glft_spectral_market_making(&spec)
            .expect("10-minute GLFT horizon must not overflow Cole-Hopf exponentials");
        assert!(rep.cole_hopf_v0.iter().all(|x| x.is_finite() && *x > 0.0));
        assert!(rep.reservation_values.iter().all(|x| x.is_finite()));
        assert!(
            rep.ask_half_spreads
                .iter()
                .all(|x| x.is_finite() && *x > 0.0)
        );
        assert!(
            rep.bid_half_spreads
                .iter()
                .all(|x| x.is_finite() && *x > 0.0)
        );
        for (a_fin, a_inf) in rep
            .ask_half_spreads
            .iter()
            .zip(&rep.infinite_horizon_ask_half_spreads)
        {
            assert!(
                (a_fin - a_inf).abs() < 1e-6,
                "10-min horizon should be close to stationary ask: {a_fin} vs {a_inf}"
            );
        }

        // First- and second-order AD (`Dual<1>`, `Dual2<1>`) on the same 10-minute horizon.
        let spec_d1 = GlftSpectralSpec {
            max_inventory_q: 10,
            risk_aversion_gamma: Dual::<1>::variable(0.01, 0),
            volatility_sigma: Dual::from_value(0.3),
            arrival_baseline_a: Dual::from_value(5.0),
            fill_decay_k: Dual::from_value(1.5),
            horizon: Dual::from_value(600.0),
        };
        let rep_d1 = solve_glft_spectral_market_making(&spec_d1).unwrap();
        assert!(rep_d1.ask_half_spreads.iter().all(|x| x.all_lanes_finite()));
        assert!(rep_d1.cole_hopf_v0.iter().all(|x| x.all_lanes_finite()));
        let eps = 1e-6;
        let rep_up = solve_glft_spectral_market_making(&GlftSpectralSpec {
            risk_aversion_gamma: 0.01 + eps,
            ..spec
        })
        .unwrap();
        let rep_dn = solve_glft_spectral_market_making(&GlftSpectralSpec {
            risk_aversion_gamma: 0.01 - eps,
            ..spec
        })
        .unwrap();
        let fd = (rep_up.ask_half_spread_at(0).unwrap() - rep_dn.ask_half_spread_at(0).unwrap())
            / (2.0 * eps);
        assert!(
            (rep_d1.ask_half_spread_at(0).unwrap().d[0] - fd).abs() < 1e-6,
            "d(ask)/d(gamma): ad={} vs fd={fd}",
            rep_d1.ask_half_spread_at(0).unwrap().d[0]
        );

        let spec_d2 = GlftSpectralSpec {
            max_inventory_q: 10,
            risk_aversion_gamma: Dual2::<1>::variable(0.01, 0),
            volatility_sigma: Dual2::from_value(0.3),
            arrival_baseline_a: Dual2::from_value(5.0),
            fill_decay_k: Dual2::from_value(1.5),
            horizon: Dual2::from_value(600.0),
        };
        let rep_d2 = solve_glft_spectral_market_making(&spec_d2).unwrap();
        assert!(rep_d2.ask_half_spreads.iter().all(|x| x.all_lanes_finite()));
        assert!(rep_d2.cole_hopf_v0.iter().all(|x| x.all_lanes_finite()));
    }

    #[test]
    fn propagator_schur_and_shrinkage_tape_rollback_and_asymmetric_cov_ad() {
        // 1. Multi-period convex allocation: asymmetric Dual seed on cov[0][1] matches 0.5x symmetric seed.
        let base_cov = [[0.04_f64, 0.01], [0.01, 0.09]];
        let make_mp_spec = |c01: Dual<1>, c10: Dual<1>| MultiPeriodConvexAllocationSpec {
            expected_returns: vec![vec![Dual::from_value(0.08), Dual::from_value(0.05)]],
            covariances: vec![vec![
                vec![Dual::from_value(base_cov[0][0]), c01],
                vec![c10, Dual::from_value(base_cov[1][1])],
            ]],
            initial_weights: vec![Dual::from_value(0.5), Dual::from_value(0.5)],
            risk_aversion: Dual::from_value(4.0),
            turnover_penalties: vec![Dual::from_value(0.2)],
            transaction_cost_matrix: None,
            smooth_tc_rates: None,
            smooth_tc_eps: 1e-4,
            lower_bounds: vec![Dual::from_value(0.0), Dual::from_value(0.0)],
            upper_bounds: vec![Dual::from_value(1.0), Dual::from_value(1.0)],
            factor_exposure_matrix: Vec::new(),
        };
        let rep_asym = solve_multi_period_convex_allocation(&make_mp_spec(
            Dual::variable(0.01, 0),
            Dual::from_value(0.01),
        ))
        .unwrap();
        let rep_sym = solve_multi_period_convex_allocation(&make_mp_spec(
            Dual::variable(0.01, 0),
            Dual::variable(0.01, 0),
        ))
        .unwrap();
        assert!(
            (rep_asym.weights_trajectory[0][0].d[0] - 0.5 * rep_sym.weights_trajectory[0][0].d[0])
                .abs()
                < 1e-12
        );

        // 2. TapeScope::rollback_on_err invariance across propagator, GLFT, Schur, and shrinkage error paths.
        let _guard = TapeScope::guard();
        let tv_pos = TapeScope::with_active(|t| t.input(1.0));
        let tv_neg = TapeScope::with_active(|t| t.input(-1.0));
        let tv_zero = TapeScope::with_active(|t| t.input(0.0));

        // verify_no_price_manipulation_spd & solve_multi_asset_propagator_execution error rollback
        let bad_kernel = PropagatorKernelSpec::ExponentialMatrix {
            cross_impact: vec![vec![tv_neg]],
            resilience_rate: tv_pos,
        };
        let before = TapeScope::with_active(|t| t.len());
        assert!(
            verify_no_price_manipulation_spd(&bad_kernel, &[vec![tv_zero]], tv_pos, 4).is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        let bad_exec = MultiAssetPropagatorSpec {
            initial_inventory: vec![tv_pos],
            horizon: tv_pos,
            num_steps: 4,
            kernel: bad_kernel,
            temporary_impact: vec![vec![tv_zero]],
            covariance: vec![vec![tv_pos]],
            risk_aversion_phi: tv_zero,
            terminal_target: TerminalExecutionTarget::ExactFullLiquidation,
            alpha_signal: None,
        };
        let before = TapeScope::with_active(|t| t.len());
        assert!(solve_multi_asset_propagator_execution(&bad_exec).is_err());
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        // solve_closed_form_multi_asset_ow error rollback (non-dissipative)
        let bad_ow = ClosedFormMultiAssetOwSpec {
            initial_inventory: vec![tv_pos],
            horizon: tv_pos,
            cross_impact_gamma: vec![vec![tv_pos]],
            resilience_theta: vec![vec![tv_neg]],
        };
        let before = TapeScope::with_active(|t| t.len());
        assert!(solve_closed_form_multi_asset_ow(&bad_ow).is_err());
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        // solve_glft_spectral_market_making error rollback
        let bad_glft = GlftSpectralSpec {
            max_inventory_q: 2,
            risk_aversion_gamma: tv_pos,
            volatility_sigma: tv_pos,
            arrival_baseline_a: tv_neg,
            fill_decay_k: tv_pos,
            horizon: tv_pos,
        };
        let before = TapeScope::with_active(|t| t.len());
        assert!(solve_glft_spectral_market_making(&bad_glft).is_err());
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        // Schur allocation solvers rollback on error (infeasible zero-sum signal / bounds)
        let cov_tv = vec![
            vec![tv_pos, TapeVar::from_f64(0.0)],
            vec![TapeVar::from_f64(0.0), tv_pos],
        ];
        let mut hmv_spec = HierarchicalMinimumVarianceSpec::min_variance(cov_tv.clone(), tv_pos);
        hmv_spec.signal = Some(vec![tv_pos, tv_neg]);
        let before = TapeScope::with_active(|t| t.len());
        assert!(solve_hierarchical_minimum_variance(&hmv_spec).is_err());
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        let mut nco_spec = VecchiaKnotNcoSpec::new(cov_tv.clone(), 2, 1);
        nco_spec.expected_returns = Some(vec![tv_pos, tv_neg]);
        let before = TapeScope::with_active(|t| t.len());
        assert!(solve_vecchia_knot_nco(&nco_spec).is_err());
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        let bad_mp = MultiPeriodConvexAllocationSpec {
            expected_returns: vec![vec![tv_pos, tv_pos]],
            covariances: vec![cov_tv.clone()],
            initial_weights: vec![tv_pos, tv_zero],
            risk_aversion: tv_pos,
            turnover_penalties: vec![tv_zero],
            transaction_cost_matrix: None,
            smooth_tc_rates: None,
            smooth_tc_eps: 1e-4,
            lower_bounds: vec![tv_pos, tv_pos],
            upper_bounds: vec![tv_pos, tv_pos],
            factor_exposure_matrix: Vec::new(),
        };
        let before = TapeScope::with_active(|t| t.len());
        assert!(solve_multi_period_convex_allocation(&bad_mp).is_err());
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        // Spectral shrinkage rollback on error (singular / zero covariance built from TapeVar returns)
        let zero_returns = vec![vec![tv_pos, tv_pos], vec![tv_pos, tv_pos]];
        let before = TapeScope::with_active(|t| t.len());
        assert!(
            shrink_sample_covariance(
                &zero_returns,
                &SpectralShrinkageSpec::new(ShrinkageMethod::Qis)
            )
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        let before = TapeScope::with_active(|t| t.len());
        assert!(shrink_covariance_matrix(&cov_tv, 0, ShrinkageMethod::Lis).is_err());
        assert!(
            shrink_sample_covariance(
                &zero_returns,
                &SpectralShrinkageSpec::new(ShrinkageMethod::Lis)
            )
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
        assert!(shrink_covariance_matrix(&cov_tv, 1, ShrinkageMethod::Lis).is_ok());
    }

    #[test]
    fn entropic_risk_risk_budgeting_entropy_pooling_and_tape_rollbacks() {
        use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
        use ql_portfolio::{
            AllocationError, BlackLittermanSpec, BoxConstrainedMarkowitzSpec, EntropyPoolingSpec,
            FollmerSchiedEntropicSpectralRiskSpec, IdzorekBlackLittermanSpec, KellyAllocationSpec,
            MeanCvarSpec, RobustMarkowitzSpec, evaluate_follmer_schied_entropic_and_spectral_risk,
            solve_linear_generic, try_black_litterman_posterior,
            try_box_constrained_markowitz_weights, try_entropic_value_at_risk_v16,
            try_entropy_pooling_posterior, try_idzorek_black_litterman_posterior,
            try_kelly_fractional_allocation, try_markowitz_minimum_variance_weights,
            try_markowitz_tangency_weights, try_mean_cvar_weights, try_risk_budgeting_weights,
            try_robust_markowitz_weights,
        };

        // 1. Follmer-Schied entropic/spectral risk: empty guard + log-sum-exp shift at 1000.0.
        let empty = evaluate_follmer_schied_entropic_and_spectral_risk(
            &FollmerSchiedEntropicSpectralRiskSpec {
                ordered_losses: Vec::<f64>::new(),
                entropic_theta: 1.0,
                spectral_power_gamma: 2.0,
            },
        );
        assert_eq!(empty.expected_loss, 0.0);
        assert_eq!(empty.entropic_convex_risk_measure, 0.0);
        let large = evaluate_follmer_schied_entropic_and_spectral_risk(
            &FollmerSchiedEntropicSpectralRiskSpec {
                ordered_losses: vec![0.0_f64, 1000.0],
                entropic_theta: 1.0,
                spectral_power_gamma: 2.0,
            },
        );
        assert!(large.entropic_convex_risk_measure.is_finite());
        assert!(large.worst_case_esscher_expected_loss.is_finite());
        assert!((large.entropic_convex_risk_measure - (1000.0 - 2.0_f64.ln())).abs() < 1e-12);
        assert!((large.worst_case_esscher_expected_loss - 1000.0).abs() < 1e-12);
        assert!((large.relative_entropy_kl_penalty - 2.0_f64.ln()).abs() < 1e-12);
        assert!(large.fenchel_duality_conservation_error < 1e-12);

        // 2. Risk budgeting: exact Dual2 Hessian (+0.125), indefinite rejection, NaN tangent rejection.
        let v0 = Dual2::<1>::variable(1.0, 0);
        let w_erc = try_risk_budgeting_weights(
            &[
                vec![v0, Dual2::from_f64(0.0)],
                vec![Dual2::from_f64(0.0), Dual2::from_f64(1.0)],
            ],
            &[Dual2::from_f64(0.5), Dual2::from_f64(0.5)],
        )
        .unwrap();
        assert!((w_erc[0].val - 0.5).abs() < 1e-13);
        assert!((w_erc[0].d1[0] - (-0.125)).abs() < 1e-12);
        assert!(
            (w_erc[0].d2[0][0] - 0.125).abs() < 1e-11,
            "got d2={}",
            w_erc[0].d2[0][0]
        );
        assert_eq!(
            try_risk_budgeting_weights(&[vec![1.0, 2.0], vec![2.0, 1.0]], &[0.5, 0.5]),
            Err(AllocationError::SingularCovariance)
        );
        // Dollar-covariance scale (1e26) and extreme scales (1e-300, 1e300) stay O(1) internally.
        for scale in [1e-300_f64, 1e26_f64, 1e300_f64] {
            let w_scaled =
                try_risk_budgeting_weights(&[vec![scale, 0.0], vec![0.0, scale]], &[0.5, 0.5])
                    .unwrap();
            assert!((w_scaled[0] - 0.5).abs() < 1e-13 && (w_scaled[1] - 0.5).abs() < 1e-13);
        }
        let s26 = 1e26_f64;
        let v0_s26 = Dual2::<1>::variable(s26, 0);
        let w_s26_d2 = try_risk_budgeting_weights(
            &[
                vec![v0_s26, Dual2::from_f64(0.0)],
                vec![Dual2::from_f64(0.0), Dual2::from_f64(s26)],
            ],
            &[Dual2::from_f64(0.5), Dual2::from_f64(0.5)],
        )
        .unwrap();
        assert!((w_s26_d2[0].val - 0.5).abs() < 1e-13);
        assert!((w_s26_d2[0].d1[0] * s26 - (-0.125)).abs() < 1e-12);
        assert!((w_s26_d2[0].d2[0][0] * s26 * s26 - 0.125).abs() < 1e-11);
        let bad_dual = Dual {
            val: 1.0,
            d: [f64::NAN],
        };
        assert_eq!(
            try_risk_budgeting_weights(
                &[
                    vec![bad_dual, Dual::from_f64(0.0)],
                    vec![Dual::from_f64(0.0), Dual::from_f64(1.0)],
                ],
                &[Dual::from_f64(0.5), Dual::from_f64(0.5)],
            ),
            Err(AllocationError::InvalidDimensions)
        );

        // 3. Entropy pooling: infeasible view error, sharp view accuracy, exact Dual2 Hessian.
        let ep_infeasible = EntropyPoolingSpec {
            scenario_returns: vec![vec![0.01], vec![0.05]],
            prior_probs: vec![0.5, 0.5],
            view_matrix: vec![vec![0.0, 1.0]],
            view_targets: vec![2.0],
            risk_aversion: 2.0,
        };
        assert_eq!(
            try_entropy_pooling_posterior(&ep_infeasible),
            Err(AllocationError::InfeasibleBounds)
        );
        let ep_sharp = EntropyPoolingSpec {
            view_targets: vec![0.99999999],
            ..ep_infeasible.clone()
        };
        let res_sharp = try_entropy_pooling_posterior(&ep_sharp).unwrap();
        assert!(
            (res_sharp.posterior_probs[1] - 0.99999999).abs() < 1e-12,
            "p1={}",
            res_sharp.posterior_probs[1]
        );

        let t_var = Dual2::<1>::variable(0.7, 0);
        let ep_ad = EntropyPoolingSpec {
            scenario_returns: vec![vec![Dual2::from_f64(0.01)], vec![Dual2::from_f64(0.05)]],
            prior_probs: vec![Dual2::from_f64(0.5), Dual2::from_f64(0.5)],
            view_matrix: vec![vec![Dual2::from_f64(0.0), Dual2::from_f64(1.0)]],
            view_targets: vec![t_var],
            risk_aversion: Dual2::from_f64(2.0),
        };
        let res_ad = try_entropy_pooling_posterior(&ep_ad).unwrap();
        let t0 = 0.7_f64;
        let kl_d1 = (t0 / (1.0 - t0)).ln();
        let kl_d2 = 1.0 / (t0 * (1.0 - t0));
        assert!((res_ad.posterior_probs[1].d1[0] - 1.0).abs() < 1e-11);
        assert!(res_ad.posterior_probs[1].d2[0][0].abs() < 1e-10);
        assert!((res_ad.kl_divergence.d1[0] - kl_d1).abs() < 1e-11);
        assert!((res_ad.kl_divergence.d2[0][0] - kl_d2).abs() < 1e-10);

        // 4. TapeScope rollback on Err across fallible portfolio/allocation/EVaR entry points.
        let _guard = TapeScope::guard();
        let tv1 = TapeScope::with_active(|t| t.input(1.0));
        let tv_big = TapeScope::with_active(|t| t.input(f64::MAX));
        let tv_neg_big = -tv_big;
        let tv2 = tv1 * 2.0;
        let tv_neg1 = -tv1;
        // The worst atom alone covers the tail. Its range need not fit.
        let boundary = try_entropic_value_at_risk_v16(&[tv_big, tv_neg_big], 0.95).unwrap();
        assert_eq!(boundary.val, f64::MAX);
        assert_eq!(TapeScope::gradient_from(boundary).gradient(tv_big), 1.);
        // Reject the last observation after recording the preceding losses.
        let before = TapeScope::with_active(|t| t.len());
        assert!(
            try_entropic_value_at_risk_v16(
                &[tv_big, tv_neg_big, TapeVar::from_f64(f64::NAN)],
                0.95
            )
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        let sing_cov = vec![vec![tv1, tv1], vec![tv1, tv1]];
        let before = TapeScope::with_active(|t| t.len());
        assert!(solve_linear_generic(&sing_cov, &[tv1, tv1]).is_err());
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        let before = TapeScope::with_active(|t| t.len());
        assert!(try_markowitz_minimum_variance_weights(&sing_cov).is_err());
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        let before = TapeScope::with_active(|t| t.len());
        assert!(try_markowitz_tangency_weights(&sing_cov, &[tv1, tv1]).is_err());
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        let before = TapeScope::with_active(|t| t.len());
        assert!(
            try_box_constrained_markowitz_weights(&BoxConstrainedMarkowitzSpec {
                covariance: sing_cov.clone(),
                expected_returns: vec![tv1, tv1],
                risk_aversion: tv1,
                lower_bounds: vec![TapeVar::from_f64(0.0); 2],
                upper_bounds: vec![TapeVar::from_f64(1.0); 2],
            })
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        let before = TapeScope::with_active(|t| t.len());
        assert!(
            try_robust_markowitz_weights(&RobustMarkowitzSpec {
                covariance: sing_cov.clone(),
                return_uncertainty_cov: sing_cov.clone(),
                expected_returns: vec![tv1, tv1],
                risk_aversion: tv1,
                uncertainty_radius: tv1,
                lower_bounds: vec![TapeVar::from_f64(0.0); 2],
                upper_bounds: vec![TapeVar::from_f64(1.0); 2],
            })
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        let before = TapeScope::with_active(|t| t.len());
        assert!(
            try_risk_budgeting_weights(&[vec![tv1, tv2], vec![tv2, tv1]], &[tv1, tv1]).is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        let before = TapeScope::with_active(|t| t.len());
        assert!(
            try_mean_cvar_weights(&MeanCvarSpec {
                scenario_returns: vec![vec![tv1, tv1]],
                expected_returns: vec![tv1, tv1],
                risk_aversion: tv1,
                confidence: 0.9,
                smoothing_eps: 1e-3,
                lower_bounds: vec![TapeVar::from_f64(0.8); 2],
                upper_bounds: vec![TapeVar::from_f64(1.0); 2],
            })
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        let before = TapeScope::with_active(|t| t.len());
        assert!(
            try_kelly_fractional_allocation(&KellyAllocationSpec {
                expected_returns: vec![tv1, tv1],
                covariance: sing_cov.clone(),
                risk_free_rate: TapeVar::from_f64(0.02),
                max_kelly_fraction: tv1,
                max_drawdown_limit: TapeVar::from_f64(0.2),
                drawdown_tail_prob: TapeVar::from_f64(0.05),
            })
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        let before = TapeScope::with_active(|t| t.len());
        assert!(
            try_black_litterman_posterior(&BlackLittermanSpec {
                covariance: sing_cov.clone(),
                market_weights: vec![TapeVar::from_f64(0.5); 2],
                risk_aversion: tv1,
                tau: TapeVar::from_f64(0.05),
                view_matrix: vec![vec![tv1, tv_neg1]],
                view_returns: vec![tv1],
                omega: vec![vec![TapeVar::from_f64(0.0)]],
            })
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        let before = TapeScope::with_active(|t| t.len());
        assert!(
            try_idzorek_black_litterman_posterior(&IdzorekBlackLittermanSpec {
                covariance: sing_cov,
                market_weights: vec![TapeVar::from_f64(0.5); 2],
                risk_aversion: tv1,
                tau: TapeVar::from_f64(0.05),
                view_matrix: vec![vec![tv1, tv_neg1]],
                view_returns: vec![tv1],
                view_confidences: vec![tv1],
            })
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        let before = TapeScope::with_active(|t| t.len());
        assert!(
            try_entropy_pooling_posterior(&EntropyPoolingSpec {
                scenario_returns: vec![vec![tv1], vec![tv2]],
                prior_probs: vec![TapeVar::from_f64(0.5), TapeVar::from_f64(0.5)],
                view_matrix: vec![vec![TapeVar::from_f64(0.0), tv1]],
                view_targets: vec![TapeVar::from_f64(2.0)],
                risk_aversion: tv1,
            })
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
    }

    #[test]
    fn jacobi_diagonal_ad_and_rie_scale_equivariance() {
        use ql_ad::{Dual, Dual2, Real, TapeScope};
        use ql_portfolio::{
            FactorEigenRiskParitySpec, PottersBouchaudRieCovarianceSpec,
            marchenko_pastur_denoise_covariance, solve_potters_bouchaud_rie_nonlinear_shrinkage,
            try_solve_principal_component_risk_parity,
        };

        // 1. Jacobi off-diagonal sensitivities on a diagonal covariance matrix (Dual, Dual2, TapeVar).
        fn eval_pcrp<T: Real>(theta: T) -> (T, T) {
            let spec = FactorEigenRiskParitySpec {
                covariance: vec![
                    vec![T::from_f64(0.09), theta],
                    vec![theta, T::from_f64(0.01)],
                ],
                factor_risk_budgets: vec![T::from_f64(0.5), T::from_f64(0.5)],
            };
            let rep = try_solve_principal_component_risk_parity(&spec).unwrap();
            (rep.weights[0], rep.eigenvalues[0])
        }

        let (w0_d2, lam0_d2) = eval_pcrp(Dual2::<1>::variable(0.0, 0));
        assert!(
            (w0_d2.d1[0] - (-7.8125)).abs() < 1e-10,
            "got dw0/dtheta = {}",
            w0_d2.d1[0]
        );
        assert!(
            (lam0_d2.d2[0][0] - 25.0).abs() < 1e-10,
            "got d2lam0/dtheta2 = {}",
            lam0_d2.d2[0][0]
        );
        {
            let _guard = TapeScope::guard();
            let th = TapeScope::with_active(|t| t.input(0.0));
            let (w0_tv, _) = eval_pcrp(th);
            let g_tv = TapeScope::gradient_from(w0_tv).gradient(th);
            assert!((g_tv - (-7.8125)).abs() < 1e-10, "got tape grad = {g_tv}");
        }

        // 2. Marchenko-Pastur denoising on block-diagonal covariance with off-diagonal perturbation.
        fn eval_mp<T: Real>(theta: T) -> (T, T) {
            let cov = vec![
                vec![T::from_f64(0.09), T::from_f64(0.081), T::zero()],
                vec![T::from_f64(0.081), T::from_f64(0.09), theta],
                vec![T::zero(), theta, T::from_f64(0.01)],
            ];
            let out = marchenko_pastur_denoise_covariance(&cov, 50).unwrap();
            (out[0][2], out[1][2])
        }
        let h = 1e-6;
        let (p02, p12) = eval_mp(h);
        let (m02, m12) = eval_mp(-h);
        let fd02 = (p02 - m02) / (2.0 * h);
        let fd12 = (p12 - m12) / (2.0 * h);
        assert!(fd02 > 0.9 && fd12 > 0.9);
        let (o02_d1, o12_d1) = eval_mp(Dual::<1>::variable(0.0, 0));
        assert!(
            (o02_d1.d[0] - fd02).abs() < 1e-7 && (o12_d1.d[0] - fd12).abs() < 1e-7,
            "MP Dual mismatch: ({}, {}) vs FD ({fd02}, {fd12})",
            o02_d1.d[0],
            o12_d1.d[0]
        );
        let (o02_d2, o12_d2) = eval_mp(Dual2::<1>::variable(0.0, 0));
        assert!((o02_d2.d1[0] - fd02).abs() < 1e-7 && (o12_d2.d1[0] - fd12).abs() < 1e-7);
        {
            let _guard = TapeScope::guard();
            let th = TapeScope::with_active(|t| t.input(0.0));
            let (o02_tv, _) = eval_mp(th);
            assert!((TapeScope::gradient_from(o02_tv).gradient(th) - fd02).abs() < 1e-7);
        }

        // 3. Potters-Bouchaud RIE scale equivariance: RIE(c * S) == c * RIE(S) at c = 1e-10.
        let s_base = vec![vec![0.04, 0.01], vec![0.01, 0.09]];
        let c = 1e-10;
        let s_scaled: Vec<Vec<f64>> = s_base
            .iter()
            .map(|r| r.iter().map(|&x| c * x).collect())
            .collect();
        let r_base =
            solve_potters_bouchaud_rie_nonlinear_shrinkage(&PottersBouchaudRieCovarianceSpec {
                sample_covariance: s_base,
                num_observations_t: 4,
            });
        let r_scaled =
            solve_potters_bouchaud_rie_nonlinear_shrinkage(&PottersBouchaudRieCovarianceSpec {
                sample_covariance: s_scaled,
                num_observations_t: 4,
            });
        for i in 0..2 {
            let exp_ev = c * r_base.rie_cleaned_eigenvalues[i];
            assert!(
                (r_scaled.rie_cleaned_eigenvalues[i] - exp_ev).abs() / exp_ev.abs() < 1e-12,
                "RIE eigenvalue {i} broke scale equivariance: {} vs {exp_ev}",
                r_scaled.rie_cleaned_eigenvalues[i]
            );
            for j in 0..2 {
                let exp_cov = c * r_base.cleaned_covariance[i][j];
                assert!(
                    (r_scaled.cleaned_covariance[i][j] - exp_cov).abs() / exp_cov.abs().max(1e-30)
                        < 1e-12
                );
            }
            assert!(
                (r_scaled.rie_min_variance_weights[i] - r_base.rie_min_variance_weights[i]).abs()
                    < 1e-12
            );
        }
        assert!(
            (r_scaled.rie_condition_number - r_base.rie_condition_number).abs()
                / r_base.rie_condition_number
                < 1e-12
        );
    }

    #[test]
    fn wdro_evar_three_free_asset_tied_max_loss_epigraph_ad_and_certification() {
        use ql_ad::{Dual2, Real, TapeScope};
        use ql_portfolio::{WdroEvarReport, WdroEvarSpec, solve_wdro_evar};

        fn solve_case<T: Real>(alpha: f64, radius: f64, theta: T) -> WdroEvarReport<T> {
            let spec = WdroEvarSpec {
                scenarios: vec![
                    vec![
                        T::from_f64(-0.12) + theta,
                        T::from_f64(0.03),
                        T::from_f64(0.01),
                    ],
                    vec![T::from_f64(0.04), T::from_f64(-0.11), T::from_f64(0.02)],
                    vec![T::from_f64(0.02), T::from_f64(0.03), T::from_f64(-0.10)],
                    vec![T::from_f64(0.08), T::from_f64(0.06), T::from_f64(0.05)],
                    vec![T::from_f64(0.11), T::from_f64(0.09), T::from_f64(0.07)],
                ],
                probabilities: vec![T::from_f64(0.2); 5],
                alpha: T::from_f64(alpha),
                radius: T::from_f64(radius),
                risk_aversion: T::from_f64(2.0),
                budget: T::one(),
                lower_bounds: vec![T::zero(); 3],
                upper_bounds: vec![T::one(); 3],
                max_iterations: 256,
            };
            solve_wdro_evar(&spec).unwrap()
        }

        for (alpha, radius) in [(0.55_f64, 0.03_f64), (0.92_f64, 0.0_f64)] {
            let rep_f64 = solve_case(alpha, radius, 0.0_f64);
            assert!(
                rep_f64.duality_gap <= 1e-11,
                "alpha={alpha} radius={radius}: duality_gap={} > 1e-11",
                rep_f64.duality_gap
            );
            assert!(
                rep_f64.weights.iter().all(|&w| w > 0.05 && w < 0.95),
                "expected 3 strictly interior free assets, got {:?}",
                rep_f64.weights
            );

            let rep_d2 = solve_case(alpha, radius, Dual2::<1>::variable(0.0, 0));
            assert!(rep_d2.duality_gap.val <= 1e-11);
            for i in 0..3 {
                assert!(
                    (rep_d2.weights[i].val - rep_f64.weights[i]).abs() < 1e-13,
                    "primal mismatch at asset {i}"
                );
            }

            let h1 = 1e-6;
            let rp1 = solve_case(alpha, radius, h1);
            let rm1 = solve_case(alpha, radius, -h1);
            let h2 = 1e-4;
            let rp2 = solve_case(alpha, radius, h2);
            let rm2 = solve_case(alpha, radius, -h2);

            let obj = |r: &WdroEvarReport<f64>| 2.0 * r.evar - r.robust_mean;
            let obj_d2 = rep_d2.evar * 2.0 - rep_d2.robust_mean;
            let fd_w0_1 = (rp1.weights[0] - rm1.weights[0]) / (2.0 * h1);
            let fd_w0_2 = (rp2.weights[0] - 2.0 * rep_f64.weights[0] + rm2.weights[0]) / (h2 * h2);
            let fd_evar_1 = (rp1.evar - rm1.evar) / (2.0 * h1);
            let fd_evar_2 = (rp2.evar - 2.0 * rep_f64.evar + rm2.evar) / (h2 * h2);
            let fd_obj_1 = (obj(&rp1) - obj(&rm1)) / (2.0 * h1);
            let fd_obj_2 = (obj(&rp2) - 2.0 * obj(&rep_f64) + obj(&rm2)) / (h2 * h2);

            assert!(
                (rep_d2.weights[0].d1[0] - fd_w0_1).abs() < 1e-6 * (1.0 + fd_w0_1.abs()),
                "alpha={alpha} radius={radius}: dw0/dtheta d2={} vs fd={fd_w0_1}",
                rep_d2.weights[0].d1[0]
            );
            assert!(
                (rep_d2.weights[0].d2[0][0] - fd_w0_2).abs() < 1e-4 * (1.0 + fd_w0_2.abs()),
                "alpha={alpha} radius={radius}: d2w0/dtheta2 d2={} vs fd={fd_w0_2}",
                rep_d2.weights[0].d2[0][0]
            );
            assert!(
                (rep_d2.evar.d1[0] - fd_evar_1).abs() < 1e-6 * (1.0 + fd_evar_1.abs()),
                "alpha={alpha} radius={radius}: devar/dtheta d2={} vs fd={fd_evar_1}",
                rep_d2.evar.d1[0]
            );
            assert!(
                (rep_d2.evar.d2[0][0] - fd_evar_2).abs() < 1e-4 * (1.0 + fd_evar_2.abs()),
                "alpha={alpha} radius={radius}: d2evar/dtheta2 d2={} vs fd={fd_evar_2}",
                rep_d2.evar.d2[0][0]
            );
            assert!(
                (obj_d2.d1[0] - fd_obj_1).abs() < 1e-6 * (1.0 + fd_obj_1.abs()),
                "alpha={alpha} radius={radius}: dobj/dtheta d2={} vs fd={fd_obj_1}",
                obj_d2.d1[0]
            );
            assert!(
                (obj_d2.d2[0][0] - fd_obj_2).abs() < 1e-4 * (1.0 + fd_obj_2.abs()),
                "alpha={alpha} radius={radius}: d2obj/dtheta2 d2={} vs fd={fd_obj_2}",
                obj_d2.d2[0][0]
            );
            assert!(
                (rep_d2.weights[0].d1[0] + rep_d2.weights[1].d1[0] + rep_d2.weights[2].d1[0]).abs()
                    < 1e-12
            );

            let guard = TapeScope::guard_with_hessian();
            let th = TapeScope::with_active(|t| t.input(0.0));
            let rep_tv = solve_case(alpha, radius, th);
            assert!(rep_tv.duality_gap.val() <= 1e-11);
            let obj_tv = rep_tv.evar * 2.0 - rep_tv.robust_mean;
            let mut tape = guard.stop().unwrap();
            let (val_w0, grad_w0, hess_w0) = tape.value_grad_and_hessian(&rep_tv.weights[0], &[th]);
            let (_, grad_evar, hess_evar) = tape.value_grad_and_hessian(&rep_tv.evar, &[th]);
            let (_, grad_obj, hess_obj) = tape.value_grad_and_hessian(&obj_tv, &[th]);
            tape.clear();
            assert!((val_w0 - rep_f64.weights[0]).abs() < 1e-13);
            assert!((grad_w0[0] - rep_d2.weights[0].d1[0]).abs() < 1e-11);
            assert!((hess_w0[0][0] - rep_d2.weights[0].d2[0][0]).abs() < 1e-9);
            assert!((grad_evar[0] - rep_d2.evar.d1[0]).abs() < 1e-11);
            assert!((hess_evar[0][0] - rep_d2.evar.d2[0][0]).abs() < 1e-9);
            assert!((grad_obj[0] - obj_d2.d1[0]).abs() < 1e-11);
            assert!((hess_obj[0][0] - obj_d2.d2[0][0]).abs() < 1e-9);
        }
    }

    #[test]
    fn checked_portfolio_apis_rollback_tape_on_error() {
        use ql_portfolio::{
            AlmgrenChrissSpec, BouchaudWebsterPropagatorImpactSpec, ClimateDisclosureExposure,
            ClimateDisclosureSpec, ClimateExposure, ClimateScenario, ClimateStressSpec,
            DarkLitRoutingSpec, EngleRussellAcdTradeDurationSpec, FactorEigenRiskParitySpec,
            GsibIndicator, GsibScoreSpec, ObizhaevaWangSpec, ObizhaevaWangTransientImpactSpec,
            try_almgren_chriss_execution, try_effective_number_of_bets_minimum_torsion,
            try_evaluate_climate_disclosure, try_evaluate_climate_stress,
            try_evaluate_engle_russell_acd_v16, try_evaluate_gsib_score,
            try_evaluate_obizhaeva_wang_transient_impact_v16, try_hierarchical_risk_parity,
            try_obizhaeva_wang_execution, try_optimal_dark_lit_execution,
            try_solve_bouchaud_webster_execution_v16, try_solve_principal_component_risk_parity,
        };

        let _guard = TapeScope::guard();
        let tv_zero = TapeScope::with_active(|t| t.input(0.0));
        let tv_one = TapeScope::with_active(|t| t.input(1.0));
        let tv_two = TapeScope::with_active(|t| t.input(2.0));
        let tv_half = TapeScope::with_active(|t| t.input(0.5));
        let tv_small = TapeScope::with_active(|t| t.input(0.1));
        let tv_ten = TapeScope::with_active(|t| t.input(10.0));
        let tv_max = TapeScope::with_active(|t| t.input(f64::MAX));
        let _prefix = tv_one + tv_two;

        // 1. climate_disclosure.rs (exposure 0 pushes tape ops before exposure 1 fails)
        let before = TapeScope::with_active(|t| t.len());
        assert!(
            try_evaluate_climate_disclosure(&ClimateDisclosureSpec {
                exposures: vec![
                    ClimateDisclosureExposure {
                        sector: "energy".into(),
                        exposure: tv_ten,
                        enterprise_value: Some(tv_ten),
                        scope1_emissions: Some(tv_one),
                        scope2_emissions: Some(tv_one),
                        scope3_emissions: Some(tv_one),
                        revenue: Some(tv_ten),
                        physical_risk_score: tv_half,
                        transition_risk_score: tv_half,
                    },
                    ClimateDisclosureExposure {
                        sector: "utilities".into(),
                        exposure: tv_ten,
                        enterprise_value: None,
                        scope1_emissions: None,
                        scope2_emissions: None,
                        scope3_emissions: None,
                        revenue: None,
                        physical_risk_score: tv_two, // invalid > 1
                        transition_risk_score: tv_half,
                    },
                ],
            })
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        // 2. climate_scenario.rs (scenario 0 pushes tape ops, scenario 1 overflows)
        let before = TapeScope::with_active(|t| t.len());
        assert!(
            try_evaluate_climate_stress(&ClimateStressSpec {
                exposures: vec![ClimateExposure {
                    notional: tv_ten,
                    physical_loss_sensitivity: tv_small,
                    transition_loss_sensitivity: tv_small,
                    physical_liquidity_sensitivity: tv_small,
                    transition_liquidity_sensitivity: tv_small,
                }],
                scenarios: vec![
                    ClimateScenario {
                        name: "ok".into(),
                        horizon_years: tv_one,
                        physical_shock: tv_small,
                        transition_shock: tv_small,
                        liquidity_shock: tv_small,
                    },
                    ClimateScenario {
                        name: "overflow".into(),
                        horizon_years: tv_two,
                        physical_shock: tv_max,
                        transition_shock: tv_max,
                        liquidity_shock: tv_small,
                    },
                ],
                initial_capital: tv_ten,
                risk_weighted_assets: tv_ten,
                initial_liquidity_buffer: tv_ten,
                baseline_liquidity_outflows: tv_one,
            })
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        // 3. gsib_score.rs (first categories push tape ops before complexity fails)
        let ok_ind = vec![GsibIndicator {
            bank_amount: tv_one,
            sample_total: tv_ten,
            category_weight: tv_one,
        }];
        let before = TapeScope::with_active(|t| t.len());
        assert!(
            try_evaluate_gsib_score(&GsibScoreSpec {
                size: ok_ind.clone(),
                cross_jurisdictional_activity: ok_ind.clone(),
                interconnectedness: ok_ind.clone(),
                substitutability: ok_ind,
                complexity: vec![],
            })
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        // 4. hierarchical_and_covariance_shrinkage.rs
        let before = TapeScope::with_active(|t| t.len());
        assert!(
            try_hierarchical_risk_parity(&[vec![tv_one, tv_two], vec![tv_two, tv_one]]).is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        let before = TapeScope::with_active(|t| t.len());
        assert!(
            try_solve_principal_component_risk_parity(&FactorEigenRiskParitySpec {
                covariance: vec![vec![tv_one]],
                factor_risk_budgets: vec![tv_zero],
            })
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        // 5. attribution_and_capital_allocation.rs (row 0 pushes sqrt before row 1 fails)
        let before = TapeScope::with_active(|t| t.len());
        assert!(
            try_effective_number_of_bets_minimum_torsion(
                &[tv_half, tv_half],
                &[vec![tv_one, tv_zero], vec![tv_zero, tv_zero]],
            )
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        // 6. optimal_execution.rs
        let before = TapeScope::with_active(|t| t.len());
        assert!(
            try_almgren_chriss_execution(&AlmgrenChrissSpec {
                initial_inventory: tv_ten,
                horizon: tv_zero,
                num_steps: 4,
                volatility: tv_small,
                temporary_impact: tv_small,
                permanent_impact: tv_small,
                risk_aversion: tv_small,
            })
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        let before = TapeScope::with_active(|t| t.len());
        assert!(
            try_obizhaeva_wang_execution(&ObizhaevaWangSpec {
                initial_inventory: tv_ten,
                trade_times: vec![0.0],
                volatility: tv_small,
                transient_impact: tv_small,
                resilience_speed: tv_one,
                temporary_impact: tv_small,
                risk_aversion: tv_small,
            })
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        let before = TapeScope::with_active(|t| t.len());
        assert!(
            try_optimal_dark_lit_execution(&DarkLitRoutingSpec {
                initial_inventory: tv_ten,
                horizon: tv_zero,
                num_steps: 4,
                volatility: tv_small,
                lit_temporary_impact: tv_small,
                lit_permanent_impact: tv_small,
                dark_fill_intensity: tv_small,
                risk_aversion: tv_small,
            })
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        // 7. microstructure_and_discovery.rs (full loop runs before output overflow)
        let before = TapeScope::with_active(|t| t.len());
        assert!(
            try_evaluate_engle_russell_acd_v16(&EngleRussellAcdTradeDurationSpec {
                inter_trade_durations: vec![tv_one, tv_two],
                omega: tv_one,
                alpha: tv_small,
                beta: tv_small,
                weibull_shape_gamma: tv_one,
                initial_expected_duration: tv_one,
                elapsed_time_since_last_trade: tv_small,
                base_price_impact_bps: tv_max,
                duration_impact_elasticity: tv_two,
            })
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        // 8. transient_impact_and_blocks.rs (both functions compute tape ops before overflow)
        let before = TapeScope::with_active(|t| t.len());
        assert!(
            try_solve_bouchaud_webster_execution_v16(&BouchaudWebsterPropagatorImpactSpec {
                metaorder_size_q: tv_max,
                daily_volume_vd: tv_one,
                daily_volatility_sigma: tv_small,
                y_prefactor: tv_one,
                propagator_exponent_beta: tv_half,
                propagator_scale_g0: tv_one,
                regularization_tau0: tv_small,
                temporary_impact_eta: tv_small,
                risk_aversion_lambda: tv_small,
                horizon: tv_one,
                num_slices: 3,
            })
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        let before = TapeScope::with_active(|t| t.len());
        assert!(
            try_evaluate_obizhaeva_wang_transient_impact_v16(&ObizhaevaWangTransientImpactSpec {
                order_size: tv_max,
                volatility: tv_two,
                liquidity: tv_two,
                resilience: tv_one,
                horizon: tv_one,
                permanent_impact: tv_two,
            })
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        // 9. P1 safety guards: non-panicking Hill/Pickands, Potters-Bouchaud RIE, and EVaR.
        let bad_hill = ql_portfolio::EmbrechtsHillPickandsSubexponentialSpec {
            loss_samples: vec![1.0, 2.0, 3.0],
            tail_order_k: 2,
            extreme_tail_prob: 0.01,
            portfolio_positions_count: 4,
        };
        let hill_zero =
            ql_portfolio::evaluate_embrechts_hill_pickands_and_subexponential_tail(&bad_hill);
        assert_eq!(hill_zero.hill_xi_tail_index, 0.0);
        let overflow_hill = ql_portfolio::EmbrechtsHillPickandsSubexponentialSpec {
            loss_samples: vec![1.0, 2.0, 3.0, 4.0],
            tail_order_k: usize::MAX,
            extreme_tail_prob: 0.01,
            portfolio_positions_count: 1,
        };
        assert_eq!(
            ql_portfolio::evaluate_embrechts_hill_pickands_and_subexponential_tail(&overflow_hill)
                .weissman_extreme_var,
            0.0
        );
        let before = TapeScope::with_active(|t| t.len());
        assert!(
            ql_portfolio::try_evaluate_embrechts_hill_pickands_and_subexponential_tail(
                &ql_portfolio::EmbrechtsHillPickandsSubexponentialSpec {
                    loss_samples: vec![tv_one, tv_two],
                    tail_order_k: 1,
                    extreme_tail_prob: tv_small,
                    portfolio_positions_count: 2,
                }
            )
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        let empty_rie = ql_portfolio::PottersBouchaudStieltjesRieSpec::<f64> {
            sample_eigenvalues: Vec::new(),
            aspect_ratio_q: 0.4,
            stieltjes_bandwidth_eta: 0.25,
        };
        assert!(
            ql_portfolio::evaluate_potters_bouchaud_stieltjes_rie_shrinkage(&empty_rie)
                .rie_shrunk_eigenvalues
                .is_empty()
        );
        let before = TapeScope::with_active(|t| t.len());
        assert!(
            ql_portfolio::try_evaluate_potters_bouchaud_stieltjes_rie_shrinkage(
                &ql_portfolio::PottersBouchaudStieltjesRieSpec {
                    sample_eigenvalues: vec![tv_one, tv_zero],
                    aspect_ratio_q: tv_half,
                    stieltjes_bandwidth_eta: tv_small,
                }
            )
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        assert!(ql_portfolio::entropic_value_at_risk::<f64>(&[], 0.95).is_nan());
        assert!(ql_portfolio::entropic_value_at_risk(&[-0.02, 0.01], 0.5).is_nan());
        assert!(ql_portfolio::entropic_value_at_risk(&[-0.02, 0.01], 1.0).is_nan());
    }
}
