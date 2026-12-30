use ql_ad::{Dual2, Real, TapeScope};
use ql_portfolio::*;

fn close(x: f64, expected: f64) {
    assert!(
        (x - expected).abs() <= 5e-12 * (1. + expected.abs()),
        "{x} vs {expected}"
    );
}

fn johansen<T: Real>(s0: T, s1: T, bump: T) -> JohansenTsayVecmCointegrationReport<T> {
    let prices = [
        [101., 112.],
        [102., 111.],
        [101., 113.],
        [103., 116.],
        [104., 114.],
        [103., 112.],
        [99., 109.],
        [98., 105.],
        [99., 104.],
        [103., 108.],
        [107., 111.],
        [108., 114.],
        [106., 112.],
        [104., 109.],
        [104., 106.],
        [102., 105.],
        [102., 104.],
        [100., 104.],
        [98., 100.],
        [100., 102.],
    ];
    let mut price_series = prices.map(|[x, y]| [s0 * x, s1 * y]).to_vec();
    price_series[14][1] += bump * s1;
    solve_johansen_tsay_vecm_cointegration_basket(&JohansenTsayVecmCointegrationSpec {
        price_series,
    })
}

#[test]
fn johansen_matches_svd_of_the_centered_changes_and_lagged_levels() {
    // Independent thin QR of ΔY and Y(-1), then SVD of Q_delta' Q_level.
    // Normalize R_level^{-1} v_max to a first coefficient of one.
    for (a, b) in [
        (1., 1.),
        (1e-100, 1e100),
        (1e100, 1e-100),
        (1e-200, 1e-200),
        (1e200, 1e200),
    ] {
        let v = johansen(a, b, 0.);
        close(v.canonical_eigenvalues[0], 0.18612197555454066);
        close(v.canonical_eigenvalues[1], 0.04379830623617689);
        close(v.johansen_max_eigen_stat_r0, 3.912950655201567);
        close(v.johansen_trace_stat_r1, 0.8509418174131566);
        close(
            v.johansen_trace_stat_r0,
            v.johansen_max_eigen_stat_r0 + v.johansen_trace_stat_r1,
        );
        close(v.cointegrating_vector_beta[0], 1.);
        close(
            v.cointegrating_vector_beta[1] * (b / a),
            -0.2645909925348949,
        );
        close(v.adjustment_speed_alpha[0], -0.30802370978584365);
        close(v.adjustment_speed_alpha[1] * (a / b), -0.0626894734212574);
        close(v.ou_mean_reversion_kappa, 0.3445157951862836);
        close(v.ou_half_life_periods, 2.0119460130562454);
        close(v.terminal_spread_z_score, -0.20464889403137052);
    }
}

#[test]
fn johansen_price_derivatives_and_numeraire_invariance() {
    type D = Dual2<2>;
    let v = johansen(D::variable(1., 0), D::one(), D::variable(0., 1));
    let lambda = v.canonical_eigenvalues[0];
    close(lambda.d1[0], 0.);
    close(lambda.d2[0][1], 0.);
    let beta = v.cointegrating_vector_beta[1];
    close(beta.d1[0], beta.val);
    close(beta.d2[0][1], beta.d1[1]);
    let h = 2e-4;
    let f = |x| johansen(1., 1., x).canonical_eigenvalues[0];
    let fd = (f(-2. * h) - 8. * f(-h) + 8. * f(h) - f(2. * h)) / (12. * h);
    assert!((lambda.d1[1] - fd).abs() < 2e-10);
    let _guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(0.));
    let v = johansen(ql_ad::TapeVar::one(), ql_ad::TapeVar::one(), x);
    close(
        TapeScope::gradient_from(v.canonical_eigenvalues[0]).gradient(x),
        lambda.d1[1],
    );
}

#[test]
fn johansen_rank_deficient_examples_do_not_invent_full_rank() {
    let v = solve_johansen_tsay_vecm_cointegration_basket(&JohansenTsayVecmCointegrationSpec {
        price_series: (0..8)
            .map(|i| {
                [
                    100. + i as f64,
                    100. + i as f64 + 0.5 * (1. - 0.9_f64.powi(i)),
                ]
            })
            .collect(),
    });
    close(v.canonical_eigenvalues[0], 1.);
    close(v.canonical_eigenvalues[1], 0.);
    assert!(v.johansen_trace_stat_r0.is_finite());
    let v = solve_johansen_tsay_vecm_cointegration_basket(&JohansenTsayVecmCointegrationSpec {
        price_series: vec![[100., 101.], [101., 102.], [102., 103.], [103., 104.]],
    });
    assert_eq!(v.canonical_eigenvalues, [0., 0.]);
    assert!(v.ou_mean_reversion_kappa.is_finite());
}

fn law<T: Real>(bound: T, target: T, ic: T) -> GrinoldKahnClarkeFundamentalLawReport<T> {
    let f = T::from_f64;
    evaluate_grinold_kahn_clarke_fundamental_law(&GrinoldKahnClarkeFundamentalLawSpec {
        standardized_scores_z: vec![f(10.), f(-1.), f(2.)],
        residual_volatilities: vec![f(0.2), f(0.3), f(0.4)],
        benchmark_weights: vec![f(0.4), f(0.05), f(0.55)],
        information_coefficient_ic: ic,
        rebalances_per_year: 12,
        signal_autocorrelation_rho: f(0.),
        target_tracking_error: target,
        max_active_weight_bound: bound,
    })
}

#[test]
fn active_risk_redistributes_only_to_unconstrained_assets() {
    let v = law(0.1, 0.04, 0.1);
    let w = &v.constrained_active_weights;
    close(w[0], 0.1);
    close(w[1], -0.05);
    close(
        w[2],
        (0.04_f64.powi(2) - 0.02_f64.powi(2) - 0.015_f64.powi(2)).sqrt() / 0.4,
    );
    let mut v = law(0.1, 0.5, 0.1);
    assert_eq!(v.constrained_active_weights, [0.1, -0.05, 0.1]);
    for (b, t, i) in [(0., 0.04, 0.1), (0.1, 0., 0.1), (0.1, 0.04, 0.)] {
        v = law(b, t, i);
        assert_eq!(v.constrained_active_weights, [0.; 3]);
        assert_eq!(v.expected_active_return, 0.);
        assert_eq!(v.transfer_coefficient_tc, 0.);
    }
    let v = law(
        Dual2::<2>::variable(0.1, 0),
        Dual2::variable(0.04, 1),
        Dual2::from_value(0.1),
    );
    let w = &v.constrained_active_weights;
    close(w[0].d1[0], 1.);
    close(
        w[2].d1[0],
        -0.2_f64.powi(2) * 0.1 / (0.4_f64.powi(2) * w[2].val),
    );
    close(w[2].d1[1], 0.04 / (0.4_f64.powi(2) * w[2].val));
}

#[test]
fn factor_neutrality_and_penalized_first_order_conditions_are_unit_invariant() {
    for s in [1., 1e-24, 1e24, 1e-170, 1e170] {
        let v = solve_paleologo_factor_neutral_portfolio(&PaleologoFactorNeutralAlphaSpec {
            raw_alphas: vec![s, 2. * s],
            factor_loadings_b: vec![vec![1.], vec![1.]],
            factor_covariance_omega: vec![vec![s]],
            sample_idio_variances: vec![0.1 * s, 0.2 * s],
            idio_shrinkage_xi: 0.,
            idio_risk_aversion: 2.,
            factor_risk_aversion: 3.,
            factor_crowding_scores: vec![0.5],
            crowding_penalty_lambda: 0.4 * s,
        });
        close(v.pure_factor_neutral_weights[0], -1. / 0.6);
        close(v.pure_factor_neutral_weights[1], 1. / 0.6);
        close(
            v.idiosyncratic_information_ratio / s.sqrt(),
            (1. / 0.3_f64).sqrt(),
        );
        let w = &v.crowding_penalized_weights;
        let exposure = w[0] + w[1];
        close(0.2 * w[0] + 3.1 * exposure, 1.);
        close(0.4 * w[1] + 3.1 * exposure, 2.);
        let iv = 0.1 * w[0] * w[0] + 0.2 * w[1] * w[1];
        close(
            v.proportion_idiosyncratic_variance_pvi,
            iv / (iv + exposure * exposure),
        );
    }
}

#[test]
fn backdoor_and_collider_partial_regressions_do_not_subtract_the_common_signal() {
    for scale in [1., 1e-40, 1e40] {
        let v = evaluate_lopez_de_prado_causal_backdoor_vs_collider_bias(
            &LopezDePradoCausalFactorSpec {
                true_causal_beta_xy: 0.5,
                confounder_to_factor_axz: 2.,
                confounder_to_return_byz: 0.75,
                factor_to_collider_ccx: 0.25,
                return_to_collider_ccy: 0.5,
                confounder_var: 1e25 * scale,
                factor_idiosyncratic_var: scale,
                return_idiosyncratic_var: 2. * scale,
                collider_idiosyncratic_var: scale,
            },
        );
        close(v.unadjusted_observational_beta, 0.875);
        close(v.backdoor_adjusted_beta, 0.5);
        // Given Z, C = .5 X + .5 epsilon_y + epsilon_c.
        close(
            v.kitchen_sink_collider_conditioned_beta,
            0.5 - 0.5 * 0.5 * 2. / 1.5,
        );
    }
}

#[test]
fn characteristic_tilts_agree_with_the_two_asset_normal_equations_at_small_scale() {
    for s in [1., 1e-10, 1e-100, 1e100] {
        let v = evaluate_brandt_santa_clara_valkanov_parametric_portfolio_policy(
            &BrandtSantaClaraValkanovPppSpec {
                value_characteristic_mean_return: 0.06 * s * s,
                momentum_characteristic_mean_return: 0.03 * s * s,
                value_characteristic_variance: 0.04 * s * s,
                momentum_characteristic_variance: 0.09 * s * s,
                value_momentum_covariance: 0.01 * s * s,
                benchmark_value_covariance: 0.,
                benchmark_momentum_covariance: 0.,
                relative_risk_aversion_gamma: 3.,
            },
        );
        let (x, y) = (
            v.optimal_value_characteristic_theta,
            v.optimal_momentum_characteristic_theta,
        );
        close(0.04 * x + 0.01 * y, 0.02);
        close(0.01 * x + 0.09 * y, 0.01);
        let u = evaluate_brandt_santa_clara_valkanov_crra_characteristic_tilt(
            &BrandtSantaClaraValkanovCharacteristicTiltSpec {
                benchmark_expected_return_mu_b: 0.,
                benchmark_volatility_sigma_b: 0.,
                value_characteristic_premium_mu_v: 0.06 * s * s,
                momentum_characteristic_premium_mu_m: 0.03 * s * s,
                value_characteristic_vol_sigma_v: 0.2 * s,
                momentum_characteristic_vol_sigma_m: 0.3 * s,
                characteristic_correlation_rho_vm: 1. / 6.,
                relative_risk_aversion_gamma: 3.,
            },
        );
        close(u.optimal_value_tilt_theta_v, x);
        close(u.optimal_momentum_tilt_theta_m, y);
        close(
            u.crra_certainty_equivalent_return / s / s,
            v.certainty_equivalent_utility_gain_bps / s / s / 1e4,
        );
    }
}

#[test]
fn logit_saturates_in_both_tails_and_preserves_a_small_outside_share() {
    type D = Dual2<1>;
    let d = D::from_value;
    for x in [-2000., 0., 2000.] {
        let v = evaluate_koijen_yogo_characteristic_demand_system_elasticity(
            &KoijenYogoDemandSystemAssetPricingSpec {
                log_market_to_book_me_be: D::variable(x, 0),
                beta_loading_beta_m: d(0.),
                profitability_characteristic_prof: d(0.),
                institutional_price_elasticity_coeff_beta0: d(0.99),
                characteristic_tilt_strength_beta_x: d(1.),
                outside_asset_portfolio_weight_w0: d(0.001),
                active_institutional_aum_share_theta: d(0.999),
                inelastic_passive_flow_shock_f: d(0.03),
            },
        );
        let q = if x < 0. {
            0.
        } else if x > 0. {
            1.
        } else {
            0.5
        };
        let weight = 0.999 * q;
        close(v.institutional_logit_portfolio_weight.val, weight);
        close(
            v.institutional_logit_portfolio_weight.d1[0],
            0.999 * 0.99 * q * (1. - q),
        );
        // The fixed outside budget cancels in the ratio of active
        // holdings to total holdings in this particular stock.
        let ownership = 0.999 * q / (0.999 * q + 0.001 * 0.5);
        close(
            v.aggregate_demand_price_elasticity.val,
            1. - ownership * 0.99 * (1. - q),
        );
        assert!(v.price_inelasticity_multiplier.all_lanes_finite());
    }
}

#[test]
fn inverse_variance_and_sentiment_predictions_use_their_own_units() {
    for s in [1., 1e-180, 1e180] {
        let v = evaluate_moreira_muir_volatility_managed_portfolio_alpha(
            &MoreiraMuirVolatilityManagedPortfolioSpec {
                unconditional_factor_expected_return_mu: 0.004,
                unconditional_factor_variance_bar_var: s * 0.004,
                lagged_realized_variance_rv_prev: s * 0.001,
                volatility_scaling_constant_c: s * 0.003,
                return_variance_predictability_slope_phi: 0.,
                turnover_transaction_cost_kappa: 0.,
                variance_persistence_rho: 0.5,
            },
        );
        close(v.volatility_managed_weight, 3.);
        close(v.managed_portfolio_expected_return, 0.012);
        assert!(v.volatility_managed_spanning_alpha.is_nan());
        assert!(v.net_appraisal_ratio_gain.is_nan());
    }
    for score in [-1., 1., 1e-12] {
        let p = evaluate_stambaugh_yuan_cluster_mispricing_allocation(
            &StambaughYuanMispricingFactorConfig {
                management_cluster_score: score,
                performance_cluster_score: score,
                investor_sentiment_index: 0.5,
                short_leg_arbitrage_friction: 0.2,
                risk_aversion: 2.,
            },
        );
        // Tables 1 and 3 give monthly means and sentiment sensitivities.
        // Individual stock anomaly ranks are separate from factor returns.
        close(p.mgmt_factor_premium_bps, 12. * (62. + 44. * 0.5));
        close(p.perf_factor_premium_bps, 12. * (70. + 36. * 0.5));
        assert!(p.short_leg_overpricing_alpha_share.is_nan());
        assert!(p.optimal_mispricing_portfolio_weight.is_nan());
        assert!(p.sentiment_regime_alpha_bps.iter().all(|x| x.is_nan()));
    }
}

#[test]
fn decay_blend_is_homogeneous_in_the_information_coefficients() {
    for sign in [1., -1., 1e-20] {
        let r = evaluate_grinold_qian_christopherson_ic_decay_and_timing(
            &GrinoldQianChristophersonAlphaDecaySpec {
                fast_signal_ic0: 0.1 * sign,
                fast_signal_half_life_months: 1.,
                slow_signal_ic0: 0.05 * sign,
                slow_signal_half_life_months: 2.,
                signal_correlation: 0.,
                rebalance_horizon_months: 0.,
                transaction_cost_penalty: 0.,
                factor_active_exposures: vec![],
                factor_benchmark_returns: vec![],
                normal_factor_exposures: vec![],
            },
        );
        close(r.optimal_fast_signal_weight, 2. / 3.);
        close(r.optimal_slow_signal_weight, 1. / 3.);
        close(r.composite_blended_ic / sign, 0.05 * 5_f64.sqrt());
    }
}

#[test]
fn etf_basis_is_independent_of_nav_units() {
    for s in [1., 1e-40, 1e306] {
        let p = evaluate_madhavan_abner_hill_etf_ap_arbitrage_and_tax_alpha(
            &MadhavanAbnerHillEtfApArbitrageSpec {
                etf_market_price: 103. * s,
                reported_inav: 100. * s,
                futures_beta_return: 0.1,
                stale_underlying_weight: 0.2,
                ap_creation_fee_bps: 2.,
                basket_bid_ask_spread_bps: 1.,
                creation_unit_volatility_bps: 2.,
                ap_risk_aversion: 1.,
                embedded_unrealized_gain_fraction: 0.2,
                annual_redemption_turnover: 0.5,
                capital_gains_tax_rate: 0.25,
            },
        );
        close(p.synchronous_economic_nav / s, 102.);
        close(p.illusionary_inav_premium_bps, 300.);
        close(p.true_arbitrage_basis_bps, 1e4 / 102.);
    }
}

#[test]
fn active_return_and_risk_share_an_annual_clock() {
    // Kahn (4.23)–(4.25) replaces 12 of 300 signals each week.
    let c = Dual2::<1>::from_value;
    let r = evaluate_grinold_kahn_clarke_fundamental_law(&GrinoldKahnClarkeFundamentalLawSpec {
        standardized_scores_z: (0..300)
            .map(|i| c(if i % 2 == 0 { 1. } else { -1. }))
            .collect(),
        residual_volatilities: vec![c(0.2); 300],
        benchmark_weights: vec![c(1. / 300.); 300],
        information_coefficient_ic: c(0.1),
        rebalances_per_year: 52,
        signal_autocorrelation_rho: Dual2::variable(288. / 300., 0),
        target_tracking_error: c(0.005),
        max_active_weight_bound: c(0.1),
    });
    let eff = r.autocorrelation_adjusted_breadth_br_eff;
    close(eff.val, 624.);
    close(eff.d1[0], -300. * 52.);
    let ir = r.unconstrained_information_ratio;
    close(ir.val, 0.1 * 624_f64.sqrt());
    close(ir.d1[0], -0.1 * 0.5 * 300. * 52. / 624_f64.sqrt());
    close(r.expected_active_return.val, ir.val * 0.005);
    close(
        r.optimal_active_risk_aversion_lambda.val,
        ir.val / (2. * 0.005),
    );
    for ic in [-0.1, 0., 0.1] {
        let r = law(0.1, 0.5, ic);
        let mut risk = 0_f64;
        let mut mean = 0.;
        for ((&w, &alpha), sigma) in r
            .constrained_active_weights
            .iter()
            .zip(&r.refined_alphas)
            .zip([0.2, 0.3, 0.4])
        {
            risk = risk.hypot(w * sigma);
            mean += w * alpha;
        }
        close(r.expected_active_return, mean);
        close(r.constrained_information_ratio * risk, mean);
        assert!(r.constrained_information_ratio >= 0.);
    }
}

#[test]
fn opposing_signals_have_a_finite_gross_exposure_and_multiple_correlation() {
    for slow in [-0.1, (-0.1_f64).next_up(), (-0.1_f64).next_down()] {
        let r = evaluate_grinold_qian_christopherson_ic_decay_and_timing(
            &GrinoldQianChristophersonAlphaDecaySpec {
                fast_signal_ic0: 0.1,
                fast_signal_half_life_months: 1.,
                slow_signal_ic0: slow,
                slow_signal_half_life_months: 2.,
                signal_correlation: 0.2,
                rebalance_horizon_months: 0.,
                transaction_cost_penalty: 0.,
                factor_active_exposures: vec![0.1, -0.05],
                factor_benchmark_returns: vec![0.02, 0.01],
                normal_factor_exposures: vec![0.05, -0.02],
            },
        );
        close(r.optimal_fast_signal_weight, 0.5);
        close(r.optimal_slow_signal_weight, -0.5);
        close(
            r.composite_blended_ic,
            (2. * 0.1_f64.powi(2) / (1. - 0.2)).sqrt(),
        );
        close(r.christopherson_policy_return, 0.0008);
        close(r.christopherson_factor_timing_return, 0.0007);
        close(r.total_factor_contribution, 0.0015);
        assert!(r.turnover_adjusted_information_ratio.is_nan());
    }
}

#[test]
fn factor_risk_requires_aligned_loadings_and_a_valid_covariance() {
    let base = PaleologoFactorNeutralAlphaSpec {
        raw_alphas: vec![1., 2.],
        factor_loadings_b: vec![vec![1.], vec![1.]],
        factor_covariance_omega: vec![vec![1.]],
        sample_idio_variances: vec![0.1, 0.2],
        idio_shrinkage_xi: 0.,
        idio_risk_aversion: 1.,
        factor_risk_aversion: 1.,
        factor_crowding_scores: vec![0.],
        crowding_penalty_lambda: 0.,
    };
    for bad in [
        PaleologoFactorNeutralAlphaSpec {
            factor_loadings_b: vec![vec![1.]],
            ..base.clone()
        },
        PaleologoFactorNeutralAlphaSpec {
            sample_idio_variances: vec![-0.1, 0.2],
            ..base.clone()
        },
        PaleologoFactorNeutralAlphaSpec {
            factor_covariance_omega: vec![vec![-0.02]],
            ..base.clone()
        },
        PaleologoFactorNeutralAlphaSpec {
            idio_shrinkage_xi: 1.01,
            ..base
        },
    ] {
        let r = solve_paleologo_factor_neutral_portfolio(&bad);
        assert!(r.proportion_idiosyncratic_variance_pvi.is_nan());
        assert!(r.expected_active_return.is_nan());
    }
}

#[test]
fn trace_retains_the_residual_variance_near_a_unit_canonical_root() {
    let c = Dual2::<1>::from_value;
    for eps in [1e-8, 2e-8, 4e-8] {
        let series = (0..20)
            .map(|i| {
                let noise = if i == 8 {
                    Dual2::variable(eps, 0)
                } else {
                    c(0.)
                };
                [c(0.95_f64.powi(i)) + noise, c(1.)]
            })
            .collect::<Vec<_>>();
        let r = solve_johansen_tsay_vecm_cointegration_basket(&JohansenTsayVecmCointegrationSpec {
            price_series: series.clone(),
        });
        // Only one variable varies. Regress the change on its lag with intercept.
        let x = series[..19].iter().map(|p| p[0].val).collect::<Vec<_>>();
        let y = series
            .windows(2)
            .map(|p| p[1][0].val - p[0][0].val)
            .collect::<Vec<_>>();
        let mx = x.iter().sum::<f64>() / 19.;
        let my = y.iter().sum::<f64>() / 19.;
        let xx = x.iter().map(|x| (x - mx).powi(2)).sum::<f64>();
        let yy = y.iter().map(|y| (y - my).powi(2)).sum::<f64>();
        let slope = x
            .iter()
            .zip(&y)
            .map(|(x, y)| (x - mx) * (y - my))
            .sum::<f64>()
            / xx;
        let rss = x
            .iter()
            .zip(&y)
            .map(|(x, y)| (y - my - slope * (x - mx)).powi(2))
            .sum::<f64>();
        let trace = r.johansen_trace_stat_r0;
        assert!((trace.val + 19. * (rss / yy).ln()).abs() < 2e-7);
        assert!((trace.d1[0] * eps + 38.).abs() < 1e-5);
        assert!((trace.d2[0][0] * eps * eps - 38.).abs() < 1e-5);
    }
}

#[test]
fn non_ou_dynamics_have_no_fitted_reversion_clock() {
    for phi in [-0.5_f64, 1.05] {
        let r = solve_johansen_tsay_vecm_cointegration_basket(&JohansenTsayVecmCointegrationSpec {
            price_series: (0..20).map(|i| [phi.powi(i), 1.]).collect(),
        });
        close(1. + r.adjustment_speed_alpha[0], phi);
        assert!(r.ou_mean_reversion_kappa.is_nan());
        assert!(r.ou_half_life_periods.is_nan());
    }
}

#[test]
fn population_slopes_need_independent_residuals_and_avoid_common_signal_overflow() {
    let slope = |vx, vz| {
        evaluate_lopez_de_prado_causal_backdoor_vs_collider_bias(&LopezDePradoCausalFactorSpec {
            true_causal_beta_xy: 0.5,
            confounder_to_factor_axz: 2.,
            confounder_to_return_byz: 0.75,
            factor_to_collider_ccx: 0.25,
            return_to_collider_ccy: 0.5,
            confounder_var: vz,
            factor_idiosyncratic_var: vx,
            return_idiosyncratic_var: 2.,
            collider_idiosyncratic_var: 1.,
        })
    };
    close(slope(1., 1e308).unadjusted_observational_beta, 0.875);
    let r = slope(0., 1.);
    close(r.unadjusted_observational_beta, 0.875);
    assert!(r.backdoor_adjusted_beta.is_nan());
    assert!(r.backdoor_recovery_abs_error.is_nan());
    assert!(r.kitchen_sink_collider_conditioned_beta.is_nan());
    let r =
        evaluate_lopez_de_prado_causal_backdoor_vs_collider_bias(&LopezDePradoCausalFactorSpec {
            true_causal_beta_xy: 1.,
            confounder_to_factor_axz: 1.,
            confounder_to_return_byz: -1.,
            factor_to_collider_ccx: 0.,
            return_to_collider_ccy: 1.,
            confounder_var: 1.,
            factor_idiosyncratic_var: 1e-20,
            return_idiosyncratic_var: 1.,
            collider_idiosyncratic_var: 1e-20,
        });
    close(r.unadjusted_observational_beta * 1e20, 1.);
    close(r.kitchen_sink_collider_conditioned_beta * 1e20, 1.);
}

#[test]
fn etf_execution_band_is_distinct_from_inventory_risk_and_investor_tax() {
    // Hill (2025), Exhibit 9. Two cents of AP costs on a $40 basket.
    for (price, edge, sign) in [(40.20, 45., 1.), (39.75, 57.5, -1.), (40.01, 0., 0.)] {
        let r = evaluate_madhavan_abner_hill_etf_ap_arbitrage_and_tax_alpha(
            &MadhavanAbnerHillEtfApArbitrageSpec {
                etf_market_price: price,
                reported_inav: 40.,
                futures_beta_return: 0.,
                stale_underlying_weight: 0.,
                ap_creation_fee_bps: 2.,
                basket_bid_ask_spread_bps: 6.,
                creation_unit_volatility_bps: 50.,
                ap_risk_aversion: 4.,
                embedded_unrealized_gain_fraction: 0.3,
                annual_redemption_turnover: 0.2,
                capital_gains_tax_rate: 0.25,
            },
        );
        close(r.ap_no_arbitrage_half_band_bps, 5.);
        close(r.net_ap_creation_redemption_profit_bps, edge);
        close(
            r.optimal_ap_creation_intensity * 4. * 0.005 * 0.005,
            sign * edge * 1e-4,
        );
        close(r.annual_in_kind_heartbeat_tax_alpha_bps, 150.);
        assert!(r.etf_vs_mutual_fund_after_tax_advantage_bps.is_nan());
    }
}

#[test]
fn characteristic_tilts_reject_indefinite_risk() {
    let r = evaluate_brandt_santa_clara_valkanov_parametric_portfolio_policy(
        &BrandtSantaClaraValkanovPppSpec {
            value_characteristic_mean_return: 0.04,
            momentum_characteristic_mean_return: -0.04,
            value_characteristic_variance: 0.01,
            momentum_characteristic_variance: 0.01,
            value_momentum_covariance: 0.02,
            benchmark_value_covariance: 0.,
            benchmark_momentum_covariance: 0.,
            relative_risk_aversion_gamma: 5.,
        },
    );
    assert!(r.certainty_equivalent_utility_gain_bps.is_nan());
    let r = evaluate_brandt_santa_clara_valkanov_crra_characteristic_tilt(
        &BrandtSantaClaraValkanovCharacteristicTiltSpec {
            benchmark_expected_return_mu_b: 0.,
            benchmark_volatility_sigma_b: 0.,
            value_characteristic_premium_mu_v: 0.04,
            momentum_characteristic_premium_mu_m: -0.04,
            value_characteristic_vol_sigma_v: 0.1,
            momentum_characteristic_vol_sigma_m: 0.1,
            characteristic_correlation_rho_vm: 2.,
            relative_risk_aversion_gamma: 5.,
        },
    );
    assert!(r.crra_certainty_equivalent_return.is_nan());
}

#[test]
fn own_price_elasticity_matches_an_aggregate_holding_derivative() {
    let c = Dual2::<2>::from_value;
    let r = evaluate_koijen_yogo_characteristic_demand_system_elasticity(
        &KoijenYogoDemandSystemAssetPricingSpec {
            log_market_to_book_me_be: Dual2::variable(0.65, 0),
            beta_loading_beta_m: c(1.05),
            profitability_characteristic_prof: c(0.32),
            institutional_price_elasticity_coeff_beta0: c(-0.45),
            characteristic_tilt_strength_beta_x: c(1.2),
            outside_asset_portfolio_weight_w0: c(0.22),
            active_institutional_aum_share_theta: c(0.68),
            inelastic_passive_flow_shock_f: Dual2::variable(0., 1),
        },
    );
    let w = r.institutional_logit_portfolio_weight;
    let holdings = w * 0.68 + 0.32 * 0.78 / 2.;
    let elasticity = 1. - holdings.d1[0] / holdings.val;
    close(r.aggregate_demand_price_elasticity.val, elasticity);
    assert_eq!(r.equilibrium_log_price_impact.val, 0.);
    close(r.equilibrium_log_price_impact.d1[1] * elasticity, 1.);
    close(
        r.equilibrium_log_price_impact.d2[0][1],
        r.price_inelasticity_multiplier.d1[0],
    );
}

fn timing<T: Real>(kappa: T, unit: f64) -> MoreiraMuirVolatilityManagedPortfolioSpec<T> {
    let c = T::from_f64;
    MoreiraMuirVolatilityManagedPortfolioSpec {
        unconditional_factor_expected_return_mu: c(0.004),
        unconditional_factor_variance_bar_var: c(0.002 * unit),
        lagged_realized_variance_rv_prev: c(0.002 * unit),
        volatility_scaling_constant_c: c(0.002 * unit),
        return_variance_predictability_slope_phi: c(0.),
        turnover_transaction_cost_kappa: kappa,
        variance_persistence_rho: c(0.72),
    }
}

#[test]
fn monthly_spanning_alpha_and_costs_use_lagged_positions_and_observed_turnover() {
    let c = Dual2::<1>::from_value;
    for s in [1., 1e-180, 1e180] {
        let cfg = timing(Dual2::variable(0.001, 0), s);
        let history = [[0.004, -0.02], [0.002, -0.01], [0.001, 0.01], [0.002, 0.02]]
            .map(|[v, r]| [c(v * s), c(r)]);
        let r = cfg.try_with_monthly_history(&history, c(1.)).unwrap();
        // Holdings 1/2,1,2,1 give managed returns −1%,−1%,2%,2%.
        // The monthly regression has slope .9 and residuals ±.003,±.006.
        let sigma = 0.000045_f64.sqrt();
        close(r.volatility_managed_spanning_alpha.val, 0.06);
        close(
            r.net_appraisal_ratio_gain.val,
            12_f64.sqrt() * (0.005 - 0.001 * 0.75) / sigma,
        );
        close(
            r.net_appraisal_ratio_gain.d1[0],
            -12_f64.sqrt() * 0.75 / sigma,
        );
        let mut unchanged = history;
        for row in &mut unchanged {
            row[0] = c(0.002 * s);
        }
        let flat = cfg.try_with_monthly_history(&unchanged, c(1.)).unwrap();
        assert_eq!(flat.volatility_managed_spanning_alpha.val, 0.);
        assert_eq!(flat.net_appraisal_ratio_gain.val, 0.);
        assert_eq!(
            r.managed_portfolio_expected_return.val,
            flat.managed_portfolio_expected_return.val
        );
    }
}

#[test]
fn monthly_history_rejects_bad_lanes_and_restores_the_regression_tape() {
    let c = Dual2::<1>::from_value;
    let mut bad = c(0.01);
    bad.d2[0][0] = f64::INFINITY;
    assert!(matches!(
        timing(c(0.), 1.).try_with_monthly_history(&[[c(0.01), bad]; 3], c(0.)),
        Err(SpanningTestError::NonFiniteInput)
    ));
    let guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|tx| tx.input(0.01));
    let c = ql_ad::TapeVar::from_f64;
    let mark = TapeScope::with_active(|tx| (tx.len(), tx.mark()));
    let cfg = timing(c(0.001), 1.);
    assert!(matches!(
        cfg.try_with_monthly_history(&[[c(0.01), x]; 4], c(0.)),
        Err(SpanningTestError::InvalidMoments)
    ));
    assert_eq!(TapeScope::with_active(|tx| (tx.len(), tx.mark())), mark);
    guard.stop().unwrap();
}

#[test]
fn tiny_skill_does_not_remove_position_limits() {
    for ic in [0.1, 1e-310, 1e-320] {
        let r =
            evaluate_grinold_kahn_clarke_fundamental_law(&GrinoldKahnClarkeFundamentalLawSpec {
                standardized_scores_z: vec![2., -1.],
                residual_volatilities: vec![1., 1.],
                benchmark_weights: vec![0.5, 0.5],
                information_coefficient_ic: ic,
                rebalances_per_year: 1,
                signal_autocorrelation_rho: 0.,
                target_tracking_error: 0.5,
                max_active_weight_bound: 0.1,
            });
        assert_eq!(r.constrained_active_weights, [0.1, -0.1]);
        close(r.transfer_coefficient_tc, 3. / 10_f64.sqrt());
    }
}

#[test]
fn changing_alpha_units_preserves_the_fraction_of_specific_risk() {
    for scale in [1., 1e200, 1e-200] {
        let p = solve_paleologo_factor_neutral_portfolio(&PaleologoFactorNeutralAlphaSpec {
            raw_alphas: vec![scale],
            factor_loadings_b: vec![vec![1.]],
            factor_covariance_omega: vec![vec![1.]],
            sample_idio_variances: vec![1.],
            idio_shrinkage_xi: 0.,
            idio_risk_aversion: 1.,
            factor_risk_aversion: 1.,
            factor_crowding_scores: vec![0.],
            crowding_penalty_lambda: 0.,
        });
        close(p.crowding_penalized_weights[0] / scale, 0.5);
        close(p.proportion_idiosyncratic_variance_pvi, 0.5);
    }
}

#[test]
fn covariance_boundary_is_resolved_before_converting_to_correlation() {
    let v = 0.01_f64;
    let policy = |cov| {
        evaluate_brandt_santa_clara_valkanov_parametric_portfolio_policy(
            &BrandtSantaClaraValkanovPppSpec {
                value_characteristic_mean_return: 0.04,
                momentum_characteristic_mean_return: -0.04,
                value_characteristic_variance: v,
                momentum_characteristic_variance: v,
                value_momentum_covariance: cov,
                benchmark_value_covariance: 0.,
                benchmark_momentum_covariance: 0.,
                relative_risk_aversion_gamma: 5.,
            },
        )
    };
    let r = policy(v.next_down());
    close(
        r.optimal_value_characteristic_theta * (v - v.next_down()),
        0.008,
    );
    close(
        r.optimal_momentum_characteristic_theta * (v - v.next_down()),
        -0.008,
    );
    assert!(policy(v).certainty_equivalent_utility_gain_bps.is_nan());
    assert!(
        policy(v.next_up())
            .certainty_equivalent_utility_gain_bps
            .is_nan()
    );
}

#[test]
fn rejected_risk_matrices_leave_no_active_tape_nodes() {
    let c = ql_ad::TapeVar::from_f64;
    let guard = TapeScope::guard_with_hessian();
    let [v, zero] = TapeScope::with_active(|tx| [tx.input(0.01), tx.input(0.)]);
    let mark = TapeScope::with_active(|tx| (tx.len(), tx.mark()));
    let singular = evaluate_brandt_santa_clara_valkanov_parametric_portfolio_policy(
        &BrandtSantaClaraValkanovPppSpec {
            value_characteristic_mean_return: c(0.04),
            momentum_characteristic_mean_return: c(-0.04),
            value_characteristic_variance: v,
            momentum_characteristic_variance: v,
            value_momentum_covariance: v,
            benchmark_value_covariance: c(0.),
            benchmark_momentum_covariance: c(0.),
            relative_risk_aversion_gamma: c(5.),
        },
    );
    assert!(singular.optimal_value_characteristic_theta.val().is_nan());
    assert_eq!(TapeScope::with_active(|tx| (tx.len(), tx.mark())), mark);
    let no_variance = solve_paleologo_factor_neutral_portfolio(&PaleologoFactorNeutralAlphaSpec {
        raw_alphas: vec![v],
        factor_loadings_b: vec![vec![c(1.)]],
        factor_covariance_omega: vec![vec![c(1.)]],
        sample_idio_variances: vec![zero],
        idio_shrinkage_xi: c(0.),
        idio_risk_aversion: c(1.),
        factor_risk_aversion: c(1.),
        factor_crowding_scores: vec![c(0.)],
        crowding_penalty_lambda: c(0.),
    });
    assert!(
        no_variance
            .proportion_idiosyncratic_variance_pvi
            .val()
            .is_nan()
    );
    assert_eq!(TapeScope::with_active(|tx| (tx.len(), tx.mark())), mark);
    guard.stop().unwrap();
}
