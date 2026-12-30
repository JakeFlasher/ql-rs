use ql_ad::{Dual2, Real, TapeScope, TapeVar};
use ql_models::*;

fn close(value: f64, expected: f64) {
    assert!(
        (value - expected).abs() <= 2e-13 * expected.abs().max(1e-25),
        "{value} vs {expected}"
    );
}

#[test]
fn lucas_tree_keeps_zero_risk_and_requires_an_identifiable_inverse() {
    let c = Dual2::<1>::from_value;
    let model = |gamma, loading, vol, beta| {
        evaluate_lucas_mehra_prescott_endowment_tree_equity_premium(
            &LucasMehraPrescottEndowmentTreeSpec {
                mean_consumption_growth_mu_c: c(0.01),
                consumption_growth_vol_sigma_c: c(vol),
                dividend_consumption_leverage_lambda: Dual2::variable(loading, 0),
                crra_risk_aversion_gamma: c(gamma),
                subjective_discount_factor_beta: c(beta),
                historical_observed_equity_premium: c(0.04),
            },
        )
    };
    for (loading, vol) in [(1., 0.), (0., 0.1)] {
        let r = model(2., loading, vol, 0.95);
        assert!(r.implied_puzzle_risk_aversion_gamma.val.is_nan());
        close(r.theoretical_crra_equity_risk_premium.val, 0.);
        close(r.theoretical_crra_equity_risk_premium.d1[0], 2. * vol * vol);
        close(r.mehra_prescott_equity_premium_puzzle_wedge.val, 0.04);
    }
    let neutral = model(0., 1., 0.1, 0.95);
    close(neutral.equilibrium_log_risk_free_rate.val, -0.95_f64.ln());
    close(neutral.theoretical_crra_equity_risk_premium.val, 0.);
    close(neutral.implied_puzzle_risk_aversion_gamma.val, 4.);
    // Both γ and λ scale inversely with the standard deviation.
    let scaled = model(1e200, 1e200, 1e-200, 0.95);
    close(scaled.theoretical_crra_equity_risk_premium.val, 1.);
    close(scaled.precautionary_savings_rate_drag.val, 0.5);
    for beta in [0., 1., f64::NAN] {
        assert!(
            model(2., 1., 0.1, beta)
                .equilibrium_log_risk_free_rate
                .val
                .is_nan()
        );
    }
}

#[test]
fn invalid_household_inputs_are_rejected_before_tape_work() {
    let _guard = TapeScope::guard_with_hessian();
    let beta = TapeScope::with_active(|g| g.input(0.95));
    let before = TapeScope::with_active(|g| g.len());
    let c = TapeVar::from_f64;
    let r = evaluate_constantinides_duffie_heterogeneous_idiosyncratic_sdf(
        &ConstantinidesDuffieHeterogeneousSdfSpec {
            subjective_discount_factor_beta: beta,
            relative_risk_aversion_gamma: c(2.),
            aggregate_consumption_growth_dc: c(0.01),
            baseline_idiosyncratic_variance_y02: c(-0.02),
            countercyclical_variance_slope_b: c(0.25),
            aggregate_consumption_volatility_sigma_c: c(0.05),
        },
    );
    assert!(r.constantinides_duffie_sdf.val().is_nan());
    assert_eq!(before, TapeScope::with_active(|g| g.len()));
}

#[test]
fn habit_short_rate_and_sharpe_satisfy_the_log_kernel_above_and_below_the_cutoff() {
    for deviation in [-0.12, 0., 0.499, 0.51] {
        let c = Dual2::<1>::from_value;
        let r = evaluate_campbell_cochrane_external_habit_sdf(&CampbellCochraneExternalHabitSpec {
            utility_curvature_gamma: c(2.),
            consumption_growth_mean_gc: c(0.0189),
            consumption_growth_vol_sigmac: c(0.015),
            log_surplus_persistence_phis: c(0.87),
            subjective_discount_rate_rho_time: c(0.0116),
            current_log_surplus_deviation_ds: Dual2::variable(deviation, 0),
        });
        // Campbell–Cochrane, Eqs. 5–8. M is conditionally lognormal.
        let sd = 2. * 0.015 * (1. + r.sensitivity_function_lambda_s.val);
        close(
            r.conditional_max_sharpe_ratio.val,
            (sd * sd).exp_m1().sqrt(),
        );
        close(
            r.real_risk_free_rate_rf.val,
            0.0116 + 2. * (0.0189 - 0.13 * deviation) - 0.5 * sd * sd,
        );
        close(
            r.real_risk_free_rate_rf.d1[0],
            if deviation > 0.4985 { -0.26 } else { 0. },
        );
        close(r.conditional_equity_risk_premium.val, sd * sd / 2.);
    }
}

#[test]
fn iid_endowment_rates_and_log_premia_agree_through_unit_eis() {
    let c = Dual2::<1>::from_value;
    let beta = 0.985_f64;
    let sigma = 0.022_f64;
    for psi in [0.125, 1_f64.next_down(), 1., 1_f64.next_up(), 1.5] {
        let elasticity = Dual2::variable(psi, 0);
        let x = evaluate_epstein_zin_weil_recursive_utility_sdf(
            &EpsteinZinWeilRecursiveUtilitySdfSpec {
                subjective_discount_beta: c(beta),
                relative_risk_aversion_gamma: c(8.),
                intertemporal_elasticity_psi: elasticity,
                expected_consumption_growth_gc: c(0.018),
                consumption_growth_volatility_sigma_c: c(sigma),
                wealth_portfolio_return_volatility_sigma_w: c(sigma),
                consumption_wealth_correlation_rho_cw: c(1.),
            },
        );
        let weil = |rho| {
            evaluate_weil_kreps_porteus_nonexpected_utility_risk_free_puzzle_sdf(
                &WeilKrepsPorteusPuzzleSdfSpec {
                    relative_risk_aversion_gamma: c(8.),
                    intertemporal_substitution_psi: elasticity,
                    time_discount_rate_rho: c(rho),
                    consumption_growth_mean: c(0.018),
                    consumption_growth_volatility: c(sigma),
                },
            )
        };
        assert!(weil(0.).weil_equilibrium_risk_free_rate.val.is_nan());
        let y = weil(-beta.ln());
        // Price ratio κ/(1−κ) and gross return G/κ for the iid tree.
        let growth = 0.018 - 3.5 * sigma * sigma;
        let log_k = beta.ln() + (1. - 1. / psi) * growth;
        let log_equity = 0.018 + 0.5 * sigma * sigma - log_k;
        let premium = 8. * sigma * sigma;
        for rf in [
            x.equilibrium_real_risk_free_rate,
            y.weil_equilibrium_risk_free_rate,
        ] {
            close(rf.val, log_equity - premium);
            close(rf.d1[0], -growth / psi.powi(2));
            close(rf.d2[0][0], 2. * growth / psi.powi(3));
        }
        close(y.weil_equity_risk_premium.val, premium);
        close(
            y.risk_free_rate_puzzle_relief.val,
            y.crra_counterfactual_risk_free_rate.val - y.weil_equilibrium_risk_free_rate.val,
        );
        close(
            x.hansen_jagannathan_max_sharpe_bound.val,
            (8. * premium).exp_m1().sqrt(),
        );
        assert_eq!(x.hansen_jagannathan_max_sharpe_bound.d1, [0.]);
        assert_eq!(x.epstein_zin_theta_index.val.is_nan(), psi == 1.);
    }
}

#[test]
fn unit_risk_aversion_prices_only_wealth_news_near_unit_eis() {
    let c = Dual2::<1>::from_value;
    for (psi, sc) in [
        (1_f64.next_down(), 0.01),
        (1_f64.next_up(), 0.01),
        (0.5, 1e10),
    ] {
        let r = evaluate_epstein_zin_weil_recursive_utility_sdf(
            &EpsteinZinWeilRecursiveUtilitySdfSpec {
                subjective_discount_beta: c(0.99),
                relative_risk_aversion_gamma: c(1.),
                intertemporal_elasticity_psi: Dual2::variable(psi, 0),
                expected_consumption_growth_gc: c(0.02),
                consumption_growth_volatility_sigma_c: c(sc),
                wealth_portfolio_return_volatility_sigma_w: c(0.2),
                consumption_wealth_correlation_rho_cw: c(0.),
            },
        );
        // θ=0, so log M loads −1 on the wealth return and zero on growth.
        assert_eq!(
            r.wealth_return_continuation_risk_price.into_parts(),
            c(1.).into_parts()
        );
        assert_eq!(
            r.log_sdf_variance.into_parts(),
            c(0.2_f64.powi(2)).into_parts()
        );
        let rf = r.equilibrium_real_risk_free_rate;
        close(rf.val, -0.99_f64.ln() + 0.02 / psi - 0.5 * 0.2_f64.powi(2));
        close(rf.d1[0], -0.02 / psi.powi(2));
        close(rf.d2[0][0], 0.04 / psi.powi(3));
    }
}

#[test]
fn singular_return_weights_do_not_invent_continuation_news() {
    let mut cfg = EpsteinZinWeilRecursiveUtilitySdfSpec {
        subjective_discount_beta: 0.99,
        relative_risk_aversion_gamma: 8.,
        intertemporal_elasticity_psi: 1.,
        expected_consumption_growth_gc: 0.02,
        consumption_growth_volatility_sigma_c: 0.01,
        wealth_portfolio_return_volatility_sigma_w: 0.2,
        consumption_wealth_correlation_rho_cw: 0.5,
    };
    let z = evaluate_epstein_zin_weil_recursive_utility_sdf(&cfg);
    assert!(z.equilibrium_real_risk_free_rate.is_nan());
    assert!(z.log_sdf_variance.is_nan());
    assert_eq!(z.early_uncertainty_resolution_wedge, 7.);
    cfg.intertemporal_elasticity_psi = 2.;
    cfg.relative_risk_aversion_gamma = 1.5;
    cfg.consumption_wealth_correlation_rho_cw = 0.;
    let invalid =
        evaluate_epstein_zin_weil_recursive_utility_sdf(&EpsteinZinWeilRecursiveUtilitySdfSpec {
            subjective_discount_beta: 1.,
            ..cfg
        });
    assert!(invalid.equilibrium_real_risk_free_rate.is_nan());
    for s in [1e-200, 1e-158, 1., 30.] {
        cfg.consumption_growth_volatility_sigma_c = s;
        cfg.wealth_portfolio_return_volatility_sigma_w = s * 0.25;
        let r = evaluate_epstein_zin_weil_recursive_utility_sdf(&cfg);
        let sd = s / 2_f64.sqrt();
        let bound = if s < 1e-100 {
            sd
        } else {
            (0.5 * s * s).exp_m1().sqrt()
        };
        close(r.hansen_jagannathan_max_sharpe_bound / s, bound / s);
    }
    cfg.relative_risk_aversion_gamma = 2.;
    cfg.intertemporal_elasticity_psi = 0.5;
    cfg.consumption_growth_volatility_sigma_c = 15.;
    close(
        evaluate_epstein_zin_weil_recursive_utility_sdf(&cfg).hansen_jagannathan_max_sharpe_bound,
        450_f64.exp(),
    );
}

#[test]
fn shared_shocks_survive_underflow_and_nearly_offsetting_return_weights() {
    let bound = |gamma, psi, sc, sw, rho| {
        evaluate_epstein_zin_weil_recursive_utility_sdf(&EpsteinZinWeilRecursiveUtilitySdfSpec {
            subjective_discount_beta: 0.99,
            relative_risk_aversion_gamma: gamma,
            intertemporal_elasticity_psi: psi,
            expected_consumption_growth_gc: 0.02,
            consumption_growth_volatility_sigma_c: sc,
            wealth_portfolio_return_volatility_sigma_w: sw,
            consumption_wealth_correlation_rho_cw: rho,
        })
        .hansen_jagannathan_max_sharpe_bound
    };
    let (lo, hi) = (1_f64.next_down(), 1_f64.next_up());
    for s in [0.01, 1e-200] {
        // c=1/2 and c=2 respectively. Only the gap to unit γ remains.
        assert_eq!(bound(lo, hi, s, s, -1.), (1. - lo) * s);
        assert_eq!(bound(hi, lo, s, 2. * s, 1.), (hi - 1.) * 2. * s);
    }
    let tiny = 1e-200;
    close(bound(8., lo, tiny, tiny, 1.) / tiny, 8.);
}

#[test]
fn lagged_external_habit_equity_return_prices_both_the_dividend_and_resale() {
    let price = |h, beta| {
        evaluate_abel_catching_up_with_the_joneses_habit_sdf(&AbelCatchingUpWithTheJonesesConfig {
            relative_risk_aversion_alpha: 6.,
            external_habit_benchmark_gamma: h,
            mean_consumption_growth: 0.018,
            consumption_growth_volatility: 0.02,
            subjective_discount_beta: beta,
        })
    };
    assert!(price(0.4, 1.).expected_risk_free_rate_bps.is_nan());
    for h in [0., 0.4, 1.] {
        let r = price(h, 0.985);
        let moment = |p: f64| (p * 0.018 + 0.5 * (0.02 * p).powi(2)).exp();
        let a = 5. * h;
        // Abel Eqs. 14–18. Conditional stock and bond returns share G_t^(−a).
        let price = 0.985 * moment(-5.) / (1. - 0.985 * moment(a - 5.));
        let stock = moment(1.) / price + moment(1. + a);
        let bond = 1. / (0.985 * moment(-6.));
        assert!((r.abel_habit_equity_premium_bps - (stock / bond).ln() * 1e4).abs() < 4e-12);
    }
}

#[test]
fn disappointment_is_a_state_event_and_ties_remain_unpenalized() {
    let price = |delta, penalty, sigma| {
        evaluate_routledge_zin_generalized_disappointment_sdf(
            &RoutledgeZinGeneralizedDisappointmentSdfConfig {
                baseline_curvature_risk_aversion: 1.,
                disappointment_penalty_theta: penalty,
                disappointment_threshold_delta: delta,
                consumption_growth_volatility: sigma,
                recession_transition_probability: 0.5,
            },
        )
    };
    // Equally likely 1/2 and 2 have log-utility CE 1. With penalty 2
    // the normalized weights are 12/13 and 1/13.
    let s = std::f64::consts::LN_2;
    let plain = (25_f64 / 16.).ln();
    for delta in [0.4, 0.5] {
        let r = price(delta, 2., s);
        assert_eq!(r.disappointment_event_probability, 0.);
        close(r.gda_equity_risk_premium_bps, plain * 1e4);
    }
    let r = price(0.8, 2., s);
    let shifted = (65_f64 / 32.).ln();
    assert_eq!(r.disappointment_event_probability, 0.5);
    close(r.gda_sdf_volatility, 11. / 13.);
    close(r.gda_equity_risk_premium_bps, 1e4 * shifted);
    close(r.disappointment_premium_share, 1. - plain / shifted);
    for sigma in [0., 0.02] {
        let z = price(0.95, 0., sigma);
        assert_eq!(z.disappointment_event_probability, 0.);
        assert_eq!(z.disappointment_premium_share, 0.);
    }
}

#[test]
fn housing_moments_reduce_to_their_single_risk_benchmarks() {
    let pst = evaluate_piazzesi_schneider_tuzel_housing_composition_sdf(
        &PiazzesiSchneiderTuzelHousingSdfConfig {
            non_housing_expenditure_share: 0.8,
            intratemporal_substitution_elasticity: 1.25,
            risk_aversion_gamma: 12.,
            consumption_growth_volatility: 0.016,
            expenditure_share_volatility: 0.,
        },
    );
    assert_eq!(pst.composition_risk_premium_bps, 0.);
    close(
        pst.housing_adjusted_sdf_volatility,
        (0.192_f64.powi(2).exp_m1()).sqrt(),
    );
    let lvn = evaluate_lustig_van_nieuwerburgh_housing_collateral_sdf(
        &LustigVanNieuwerburghHousingSdfConfig {
            housing_collateral_ratio_my: 1.,
            aggregate_consumption_volatility: 0.016,
            idiosyncratic_income_dispersion: 0.12,
            household_risk_aversion: 12.,
            housing_expenditure_share: 0.2,
        },
    );
    assert_eq!(lvn.collateral_scarcity_multiplier, 1.);
    close(
        lvn.conditional_equity_risk_premium_bps,
        1e4 * 12. * 0.016_f64.powi(2),
    );
    assert!(lvn.limited_commitment_dispersion_wedge.is_nan());
}

#[test]
fn quarterly_cobb_douglas_savings_policy_satisfies_the_wealth_euler_equation() {
    for sigma in [0., 0.014] {
        let beta = 0.992_f64;
        let gamma = 45.;
        let r = evaluate_tallarini_risk_sensitive_rbc_sdf(&TallariniRiskSensitiveRbcSdfConfig {
            risk_aversion_coefficient: gamma,
            subjective_discount_factor: beta,
            productivity_volatility: sigma,
            capital_share: 0.34,
            productivity_persistence: 0.95,
        });
        assert_eq!(r.investment_to_output_vol_ratio, 1.);
        let rf = r.equilibrium_real_rate_pct / 400.;
        // Y′/(βY) is the gross return on capital. Its log innovation
        // equals the innovation in log consumption.
        let sc = 0.66 * sigma;
        let log_stock = -beta.ln() + sc * sc * 0.5;
        let price = r.hansen_jagannathan_sharpe_ratio;
        close(log_stock - rf, (price * price).ln_1p().sqrt() * sc);
        close(rf + r.precautionary_rate_shift_bps / 4e4, -beta.ln());
    }
}

#[test]
fn the_next_dividend_strip_has_no_exposure_to_innovations_in_later_variances() {
    for v in [0., 0.0004] {
        let price = |rho| {
            evaluate_bekaert_engstrom_xing_uncertainty_risk_aversion_sdf(
                &BekaertEngstromXingUncertaintyConfig {
                    macro_uncertainty_variance: v,
                    local_risk_aversion_q: 4.,
                    uncertainty_persistence: rho,
                    risk_aversion_persistence: 0.88,
                    dividend_leverage_phi: 3.2,
                },
            )
        };
        let r = price(0.);
        assert_eq!(price(0.99), r);
        let q = 4_f64.ln();
        // Direct bill valuation from E[M]. The independent q shock
        // affects the bill and the strip equally.
        let rf = 0.0168 + 1.1576 * (0.0086 - 0.12 * (1. - q))
            - 0.5 * 1.1576_f64.powi(2) * (6.2211_f64.powi(2) * v + 0.1753_f64.powi(2) * q);
        let log_stock = 0.0039 + 3.2_f64.powi(2) * v * 0.5 - r.equilibrium_log_price_dividend;
        let premium = r.uncertainty_equity_premium_bps + r.risk_aversion_equity_premium_bps;
        assert!((premium / 1e4 - (log_stock - rf)).abs() < 2e-16);
        close(r.conditional_equity_volatility, 3.2 * v.sqrt());
    }
}

#[test]
fn yogo_common_exposure_retains_curvature_when_return_prices_offset() {
    let c = Dual2::<2>::from_value;
    for psi in [1_f64.next_down(), 1_f64.next_up()] {
        let gamma = Dual2::variable(3., 0);
        let x = YogoNonseparableDurableConfig {
            nondurable_consumption_cov: c(0.01),
            durable_consumption_cov: c(0.),
            wealth_portfolio_cov: c(0.01),
            risk_aversion_gamma: gamma,
            durable_nondurable_complementarity: c(0.5),
        }
        .try_with_preferences(Dual2::variable(psi, 1), c(0.3))
        .unwrap();
        // Yogo (19) gives b1 + b2 + b3 = γ for a common covariance.
        assert_eq!(
            x.total_durable_sdf_excess_return.into_parts(),
            (gamma * 0.01).into_parts()
        );
    }
}

#[test]
fn yogo_durable_preferences_preserve_signs_reduce_to_ccapm_and_roll_back_tape() {
    // At EIS = 1/gamma = elasticity, durable and wealth wedges vanish and CCAPM holds.
    let cfg = YogoNonseparableDurableConfig {
        nondurable_consumption_cov: -0.01,
        durable_consumption_cov: 0.02,
        wealth_portfolio_cov: -0.03,
        risk_aversion_gamma: 2.,
        durable_nondurable_complementarity: 0.5,
    };
    let ccapm = cfg.try_with_preferences(0.5, 0.3).unwrap();
    close(ccapm.nondurable_consumption_premium, -0.02);
    assert_eq!(ccapm.durable_nonseparability_premium, 0.);
    assert_eq!(ccapm.epstein_zin_wealth_premium, 0.);
    close(ccapm.total_durable_sdf_excess_return, -0.02);

    // Flipping all covariance signs negates every premium component.
    let pos = evaluate_yogo_nonseparable_durable_consumption_sdf(&YogoNonseparableDurableConfig {
        nondurable_consumption_cov: 0.01,
        durable_consumption_cov: -0.02,
        wealth_portfolio_cov: 0.03,
        ..cfg
    });
    let neg = evaluate_yogo_nonseparable_durable_consumption_sdf(&cfg);
    close(
        pos.total_durable_sdf_excess_return + neg.total_durable_sdf_excess_return,
        0.,
    );

    // Unit EIS with gamma != 1 is unidentified and rolls back the caller's tape.
    let guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| t.input(0.01));
    let c = TapeVar::from_f64;
    let before = TapeScope::with_active(|t| t.len());
    let err = YogoNonseparableDurableConfig {
        nondurable_consumption_cov: x,
        durable_consumption_cov: c(0.02),
        wealth_portfolio_cov: c(0.03),
        risk_aversion_gamma: c(2.),
        durable_nondurable_complementarity: c(0.5),
    }
    .try_with_preferences(c(1.), c(0.3))
    .unwrap_err();
    assert!(matches!(err, ModelsError::InvalidInput(_)));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let out = x * x;
    assert_eq!(guard.stop().unwrap().gradient_from(out).gradient(x), 0.02);
}

#[test]
fn internal_habit_policies_agree_on_sharpe_ratio_and_roll_back_infeasible_trials() {
    let (r, rho, sw, stock_vol, z, gamma, a) = (0.01, 0.037, 0.12, 0.20, 0.58, 2.2, 0.35);
    let sun = SundaresanIntertemporalHabitSmoothnessSdfSpec {
        wealth_return_volatility: sw,
        habit_to_consumption_ratio: z,
        utility_curvature_gamma: gamma,
        habit_memory_decay_speed: a,
        subjective_discount_rate: rho,
    }
    .try_with_real_rate(r)
    .unwrap();
    let con = ConstantinidesInternalHabitSdfSpec {
        utility_curvature_gamma: gamma,
        habit_to_consumption_ratio: z,
        habit_decay_rate_a: a,
        habit_formation_parameter_b: a,
        consumption_growth_volatility: sun.smoothed_consumption_volatility,
    }
    .try_with_market(r, rho, stock_vol)
    .unwrap();
    close(
        con.consumption_smoothing_dampening_ratio,
        sun.consumption_to_wealth_smoothness_ratio,
    );
    close(
        con.effective_relative_risk_aversion,
        sun.effective_wealth_risk_aversion,
    );
    close(
        con.internal_habit_equity_risk_premium / stock_vol,
        (sun.habit_equity_premium_pct / 100.) / sw,
    );

    let guard = TapeScope::guard_with_hessian();
    let sc = TapeScope::with_active(|t| t.input(0.25));
    let sc_big = sc * 10.;
    let c = TapeVar::from_f64;
    let before = TapeScope::with_active(|t| t.len());
    // d = 0.25 / (1 - 0.58) > stock_vol violates 0 <= m <= 1 inside TapeScope.
    assert!(
        ConstantinidesInternalHabitSdfSpec {
            utility_curvature_gamma: c(gamma),
            habit_to_consumption_ratio: c(z),
            habit_decay_rate_a: c(a),
            habit_formation_parameter_b: c(a),
            consumption_growth_volatility: sc,
        }
        .try_with_market(c(r), c(rho), c(0.165))
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    // Large wealth volatility makes the Sundaresan quadratic discriminant nonpositive.
    assert!(
        SundaresanIntertemporalHabitSmoothnessSdfSpec {
            wealth_return_volatility: sc_big,
            habit_to_consumption_ratio: c(z),
            utility_curvature_gamma: c(gamma),
            habit_memory_decay_speed: c(a),
            subjective_discount_rate: c(rho),
        }
        .try_with_real_rate(c(r))
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let out = sc * sc;
    assert_eq!(guard.stop().unwrap().gradient_from(out).gradient(sc), 0.5);
}

#[test]
fn robust_and_smooth_ambiguity_kernels_separate_distortion_and_roll_back_errors() {
    let hst = HansenSargentTallariniRobustPricingSdfSpec {
        consumption_growth_volatility: 0.02,
        baseline_risk_aversion: 4.,
        robustness_sensitivity_inverse_theta: 10.,
        subjective_discount_rate: 0.03,
        detection_sample_years: 25.,
    };
    let legacy = evaluate_hansen_sargent_tallarini_robust_permanent_income_pricing_sdf(&hst);
    assert!(legacy.robust_real_risk_free_rate.is_nan());
    for rho in [0., -0.01] {
        let invalid = HansenSargentTallariniRobustPricingSdfSpec {
            subjective_discount_rate: rho,
            ..hst
        };
        assert!(matches!(
            invalid.try_with_mean_log_growth(0.018),
            Err(ModelsError::InvalidInput(_))
        ));
    }
    let full = hst.try_with_mean_log_growth(0.018).unwrap();
    close(full.worst_case_drift_distortion, -0.2);
    close(full.robust_market_price_of_risk, 0.28);
    close(
        full.robust_real_risk_free_rate,
        0.03 + 4. * 0.018 - 0.5 * (4. * 0.02_f64).powi(2) - 4. * 0.02 * 0.2,
    );
    close(full.detection_error_probability, (-0.5_f64).norm_cdf());

    let brz = evaluate_backus_routledge_zin_exotic_preferences_ambiguity_sdf(
        &BackusRoutledgeZinExoticPreferencesConfig {
            risk_aversion_alpha: 4.,
            ambiguity_aversion_theta: 4.,
            known_consumption_shock_vol: 0.03,
            ambiguous_state_volatility: 0.04,
            inverse_eis_rho: 0.75,
        },
    );
    assert_eq!(brz.ambiguity_aversion_premium_bps, 0.);
    close(brz.risk_aversion_premium_bps, 4. * 0.0025 * 1e4);
    close(
        brz.pricing_kernel_entropy_sharpe_bound,
        (0.2_f64.powi(2).exp_m1()).sqrt(),
    );

    let guard = TapeScope::guard_with_hessian();
    let g = TapeScope::with_active(|t| t.input(0.018));
    let c = TapeVar::from_f64;
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        HansenSargentTallariniRobustPricingSdfSpec {
            consumption_growth_volatility: c(-0.02),
            baseline_risk_aversion: c(4.),
            robustness_sensitivity_inverse_theta: c(10.),
            subjective_discount_rate: c(0.03),
            detection_sample_years: c(25.),
        }
        .try_with_mean_log_growth(g)
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let out = g * g;
    assert_eq!(guard.stop().unwrap().gradient_from(out).gradient(g), 0.036);
}
