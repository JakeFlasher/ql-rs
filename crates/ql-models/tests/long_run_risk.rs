use ql_ad::{Dual2, Real, TapeScope, TapeVar};
use ql_models::*;

fn close(got: f64, expected: f64) {
    assert!(
        (got - expected).abs() <= 2e-12 * expected.abs(),
        "{got:?} vs {expected:?}"
    );
}

#[test]
fn one_policy_announcement_prices_both_outcomes() {
    let mut s = PastorVeronesiPoliticalUncertaintySpec {
        perceived_policy_impact_g_hat: -0.012,
        prior_policy_uncertainty_sigma_g0: 0.035,
        fundamental_macro_volatility_sigma_m: 0.14,
        political_cost_dispersion_sigma_pol: 0.085,
        investor_risk_aversion_gamma: 3.5,
        bayesian_learning_duration_tau: 2.,
    };
    let r = evaluate_pastor_veronesi_political_uncertainty_risk_premium(&s);
    let var = 1. / (0.035_f64.powi(-2) + 2. * 0.14_f64.powi(-2));
    close(r.posterior_policy_uncertainty_variance, var);
    // Independent Gaussian policy moments E[exp(a g H)] in both states.
    let old = |a: f64| (-0.12 * a + 50. * a * a * var).exp();
    let new = |a: f64| (50. * a * a * 0.035_f64.powi(2)).exp();
    let cutoff = (old(-2.5) / new(-2.5)).ln();
    let p = ql_math::norm_cdf((cutoff + 0.085 * 0.085 / 2.) / 0.085);
    close(r.policy_regime_switch_probability, p);
    let avg = |x, y| x * (1. - p) + y * p;
    let before = avg(old(-2.5), new(-2.5)) / avg(old(-3.5), new(-3.5));
    let hold = old(-2.5) / old(-3.5) / before - 1.;
    let replace = new(-2.5) / new(-3.5) / before - 1.;
    assert!((r.political_uncertainty_equity_risk_premium - avg(hold, replace)).abs() < 5e-16);
    close(
        r.total_equity_return_volatility,
        (p * (1. - p)).sqrt() * (replace - hold).abs(),
    );
    s.political_cost_dispersion_sigma_pol = 0.;
    let r = evaluate_pastor_veronesi_political_uncertainty_risk_premium(&s);
    assert_eq!(r.policy_regime_switch_probability, 1.);
    assert_eq!(r.political_uncertainty_equity_risk_premium, 0.);
    assert_eq!(r.total_equity_return_volatility, 0.);
}

#[test]
fn currency_resilience_already_includes_the_disaster_probability() {
    let fx = |p, b, h, f| {
        evaluate_farhi_gabaix_rare_disaster_exchange_rate_uip(
            &FarhiGabaixRareDisasterExchangeRatePuzzleSpec {
                global_disaster_probability_p: p,
                world_disaster_recovery_b_star: b,
                home_country_resilience_h: h,
                foreign_country_resilience_h_star: f,
                resilience_mean_reversion_phi_h: 0.18,
                domestic_productivity_growth_g: 0.,
                real_discount_rate_r_bar: 0.159,
            },
        )
    };
    let flat = fx(0.036, 1., 0.01, 0.02);
    assert_eq!(flat.expected_disaster_fx_carry_excess_return, 0.);
    assert_eq!(flat.implied_fama_uip_regression_slope, 1.);
    let b = 0.66_f64.powi(-4);
    let h = 0.036 * (b - 1.);
    let spread = 0.036 * b * 0.098;
    let r = fx(0.036, b, h, h + spread);
    let re = 0.159 + 0.055 - h;
    close(r.domestic_real_interest_rate, 0.159 - h);
    close(r.equilibrium_real_exchange_rate, 1. / re);
    close(
        r.implied_fama_uip_regression_slope,
        (re - (b - 1.) * 0.18) / (b * re),
    );
    close(r.expected_disaster_fx_carry_excess_return, 0.098 * h);
    let swapped = fx(0.036, b, h + spread, h);
    close(
        swapped.domestic_real_interest_rate,
        r.foreign_real_interest_rate,
    );
    close(swapped.expected_disaster_fx_carry_excess_return, -0.098 * h);
    close(
        fx(0.02, b, h, h + spread).expected_disaster_fx_carry_excess_return,
        0.098 * h,
    );
}

#[test]
fn finite_rank_volatility_matches_normalized_sales_even_at_zipf() {
    let c = Dual2::<1>::from_value;
    for z in [1., 1.001, 1.8, 2., 4.] {
        let exponent = Dual2::variable(z, 0);
        let mut sum = c(0.);
        let mut squares = c(0.);
        for i in 1..=500 {
            let w = (c(-(i as f64).ln()) / exponent).exp();
            sum += w;
            squares += w * w;
        }
        let h = squares.sqrt() / sum;
        for (sigma, impulse) in [(0., 0.), (0.12, 0.), (0.12, -0.08)] {
            let r = evaluate_gabaix_granular_residual_macro_volatility(
                &GabaixGranularOriginsMacroVolatilitySpec {
                    economy_firm_count_n: c(500.),
                    firm_idiosyncratic_volatility_sigma_f: c(sigma),
                    pareto_size_tail_exponent_zeta: exponent,
                    domar_input_output_multiplier_mu: c(2.1),
                    realized_granular_residual_gamma: c(impulse),
                },
            );
            let actual = r.granular_herfindahl_root_h_n;
            close(actual.val, h.val);
            close(actual.d1[0], h.d1[0]);
            close(actual.d2[0][0], h.d2[0][0]);
            close(r.granular_aggregate_gdp_volatility.val, 2.1 * sigma * h.val);
            close(r.granular_gdp_growth_impulse.val, 2.1 * impulse);
        }
    }
}

#[test]
fn common_shock_covariance_prices_wealth_even_without_dividend_leverage() {
    for (psi, phi) in [(1.5, 1.), (1., 3.2), (1. / 7.5, 3.2)] {
        let r = evaluate_bansal_kiku_shaliastovich_yaron_macro_volatility_lrr(
            &BansalKikuShaliastovichYaronVolatilityLrrSpec {
                relative_risk_aversion_gamma: 7.5,
                intertemporal_elasticity_psi: psi,
                growth_news_persistence_rho_x: 0.975,
                volatility_persistence_nu_sigma: 0.985,
                spot_macro_variance_sigma2: 0.000064,
                volatility_of_variance_sigma_w: 0.0000028,
                dividend_leverage_phi_d: phi,
            },
        );
        let reference = evaluate_bansal_yaron_long_run_risk_stochastic_vol_equity_premium(
            &BansalYaronLongRunRiskSpec {
                risk_aversion_gamma: 7.5,
                eis_psi: psi,
                growth_persistence_rho_x: 0.975,
                growth_shock_scale_phi_e: 0.045,
                volatility_persistence_nu: 0.985,
                vol_of_vol_sigma_w: 0.0000028,
                current_consumption_vol_sigma_t: 0.008,
                dividend_leverage_phi_d: phi,
                campbell_shiller_kappa1: 0.99,
            },
        );
        close(
            r.total_bksy_equity_risk_premium,
            12. * reference.conditional_equity_risk_premium,
        );
        if phi == 1. {
            assert!(r.volatility_channel_equity_risk_premium > 0.);
        }
        if psi == 1. / 7.5 {
            close(r.total_bksy_equity_risk_premium, 12. * 7.5 * 0.000064);
        }
    }
}

#[test]
fn disaster_premium_weights_the_utility_jump_before_overflow() {
    for (p, loss) in [(0., 0.1), (0.01, 0.8), (1e-300, 0.1)] {
        let r = evaluate_barro_rietz_rare_macro_disaster_partial_default_sdf(
            &BarroRietzRareDisasterSdfSpec {
                disaster_probability_p: p,
                disaster_contraction_fraction_b: 0.8,
                sovereign_partial_default_loss_qd: loss,
                relative_risk_aversion_gamma: 500.,
                normal_consumption_volatility_sigma_c: 0.02,
                corporate_leverage_ratio_l: 0.5,
            },
        );
        let weight = if p == 0. || loss == 0.8 {
            0.
        } else {
            (p.ln() - 500. * (1. - 0.8_f64).ln()).exp()
        };
        close(
            r.unlevered_barro_equity_risk_premium,
            0.2 + (weight - p) * (0.8 - loss),
        );
        close(
            r.levered_barro_equity_risk_premium,
            1.5 * r.unlevered_barro_equity_risk_premium,
        );
        if p == 0. {
            assert_eq!(r.disaster_safe_rate_precautionary_depression_bps, 0.);
        }
    }
}

fn fiscal<T: Real>(rho: T, debt: T) -> CroceKungNguyenSchmidFiscalSdfConfig<T> {
    CroceKungNguyenSchmidFiscalSdfConfig {
        public_debt_to_gdp: debt,
        distortionary_tax_rate: T::from_f64(0.31),
        fiscal_smoothing_persistence: rho,
        fiscal_policy_shock_volatility: T::zero(),
        early_resolution_preference_wedge: T::from_f64(8.2),
    }
}

#[test]
fn debt_policy_alone_cannot_price_equities() {
    let r = evaluate_croce_kung_nguyen_schmid_fiscal_uncertainty_sdf(&fiscal(0.98, 0.));
    assert_eq!(r.fiscal_precautionary_rate_wedge_bps, 0.);
    assert!(r.fiscal_augmented_equity_premium_bps.is_nan());
    assert!(r.tax_adjusted_tobins_q.is_nan());
    assert!(r.tax_smoothing_horizon_erp_bps.iter().all(|x| x.is_nan()));
}

fn gourio<T: Real>(gamma: T, psi: T, debt: T) -> GourioDisasterBusinessCycleSdfConfig<T> {
    GourioDisasterBusinessCycleSdfConfig {
        disaster_arrival_probability: T::from_f64(0.1),
        disaster_capital_destruction_fraction: T::from_f64(0.4),
        epstein_zin_risk_aversion: gamma,
        intertemporal_elasticity_psi: psi,
        corporate_leverage_ratio: debt,
    }
}

#[test]
fn senior_debt_and_equity_split_the_same_capital_claim() {
    let q = 0.1 / (0.1 + 0.9 * 0.6 * 0.6);
    let value = 0.6 * q + 1. - q;
    for face in [0.3_f64, 0.85] {
        let debt = face * (1. - q) + face.min(0.6) * q;
        let r =
            evaluate_gourio_time_varying_disaster_business_cycle_sdf(&gourio(2., 1., debt / value));
        close(r.risk_neutral_disaster_intensity, q);
        let payoff = 0.9 * (1. - face) + 0.1 * (0.6 - face).max(0.);
        close(
            r.countercyclical_equity_premium_bps,
            1e4 * (payoff / (value - debt) - 1.),
        );
        close(
            r.corporate_disaster_credit_spread_bps,
            1e4 * (face / debt).ln(),
        );
        assert_eq!(r.rbc_investment_contraction_bps, 0.);
    }
    let severe = evaluate_gourio_time_varying_disaster_business_cycle_sdf(&gourio(20., 1., 0.));
    assert!(severe.risk_neutral_disaster_intensity < 1.);
}

#[test]
fn sticky_variance_is_a_convex_average_and_full_updating_tracks_objective_variance() {
    let eval = |prior, gain, wedge| {
        evaluate_lochstoer_muir_slow_moving_volatility_expectations_sdf(
            &LochstoerMuirVolatilityExpectationsSdfConfig {
                objective_conditional_variance: 0.036,
                lagged_subjective_variance: prior,
                sticky_updating_gain: gain,
                extrapolative_persistence_wedge: wedge,
                effective_risk_aversion: 3.8,
            },
        )
    };
    assert_eq!(eval(0.036, 0.42, 0.14).variance_belief_wedge, 0.);
    let r = eval(0.025, 0.42, 0.14);
    close(r.subjective_variance_belief, 0.02962);
    close(r.variance_belief_wedge, -0.00638);
    let r = eval(0.025, 1., 0.);
    close(
        r.short_horizon_return_slope,
        3.3 * (1. + 0.82 + 0.82 * 0.82) / 3.,
    );
    // Fully informed two-year forecast from an AR(1) geometric sum.
    let k = 0.97_f64.powf(1. / 12.);
    let u = 1. - 1. / 2.87;
    let pd_slope = 0.82 * 2.8 * u * 0.5 / (1. - 0.82 * k);
    let price_var = (k * pd_slope * 0.0024).powi(2) * 12.;
    let mean = 0.0018 * 12.;
    let forecast = mean + (0.036 - mean) * (1. - 0.82_f64.powi(24)) / (0.18 * 24.);
    close(
        r.medium_horizon_expected_return_pct,
        100. * (3.3 * forecast + (0.5 + 2.8 / u) * price_var),
    );
}

fn household(
    sd: f64,
    third: f64,
    gamma: f64,
) -> ConstantinidesGhoshHouseholdSkewnessSdfReport<Dual2<2>> {
    let c = Dual2::<2>::from_value;
    evaluate_constantinides_ghosh_household_skewness_lrr_sdf(
        &ConstantinidesGhoshHouseholdSkewnessSdfConfig {
            aggregate_consumption_volatility: c(0.018),
            household_dispersion_volatility: Dual2::variable(sd, 0),
            negative_household_skewness_intensity: Dual2::variable(third, 1),
            relative_risk_aversion: c(gamma),
            long_run_growth_persistence: c(0.94),
        },
    )
}

#[test]
fn household_compression_inverts_the_compound_poisson_moments() {
    // At x=√48 the third moment magnitude is six times the variance.
    for (lambda, x, gamma) in [
        (0.5, 0.04_f64, 4.),
        (1e-18, 0.04, 4.),
        (0.01, 48_f64.sqrt(), 1.),
    ] {
        let v = x + x * x / 4.;
        let t = 1.5 * x * x + x * x * x / 8.;
        let a = gamma * (gamma + 1.) / 2.;
        let h = (a * x).exp_m1();
        let sd = (lambda * v).sqrt();
        let third = lambda * t;
        // Invert the Jacobian of (λ v(x), λ t(x)) for the two sensitivities.
        let dv = 1. + x / 2.;
        let dt = 3. * x + 3. * x * x / 8.;
        let dh = a * (1. + h);
        let det = v * dt - t * dv;
        for eta in [third.next_down(), third, third.next_up()] {
            let r = household(sd, eta, gamma);
            let wedge = r.precautionary_rf_compression_bps;
            close(wedge.val, 1e4 * lambda * h);
            close(wedge.d1[0], 1e4 * 2. * sd * (h * dt - t * dh) / det);
            close(wedge.d1[1], 1e4 * (v * dh - h * dv) / det);
            close(r.pricing_kernel_volatility.val, gamma * 0.018);
            assert!(r.total_equity_risk_premium_bps.val.is_nan());
        }
    }
}

#[test]
fn zero_third_moment_has_a_gaussian_limit() {
    let sd = 0.14;
    let r = household(sd, 0., 4.);
    let w = r.precautionary_rf_compression_bps;
    close(w.val, 1e4 * 10. * sd * sd);
    close(w.d1[0], 1e4 * 20. * sd);
    close(w.d1[1], 1e4 * 10. * 19. / 6.);
    assert_eq!(r.household_skewness_premium_bps.val, 0.);
    // Compression is variance times a function of third moment / variance.
    // Its mixed curvature tends to zero linearly in the third moment.
    for third in [0., 1e-30, 1e-20] {
        let v = household(sd, third, 4.).precautionary_rf_compression_bps;
        assert!(v.d2[1][1] > 0.);
        close(v.d2[0][1], -2. * third / sd * v.d2[1][1]);
    }
    let w = household(0., 0., 4.).precautionary_rf_compression_bps;
    assert_eq!(w.val, 0.);
    close(w.d2[0][0], 1e4 * 20.);
    for (sd, m) in [(0., 1e-25), (0.14, -1e-25)] {
        let r = household(sd, m, 4.);
        assert!(r.precautionary_rf_compression_bps.val.is_nan());
        assert!(r.household_skewness_premium_bps.val.is_nan());
    }
}

#[test]
fn a_filter_without_return_exposures_has_no_equity_price() {
    let r = evaluate_veronesi_bayesian_regime_learning_sdf(&VeronesiBayesianLearningSdfConfig {
        high_growth_posterior_prob: 0.78,
        high_state_growth_rate: 0.045,
        low_state_growth_rate: -0.01,
        dividend_signal_volatility: 0.035,
        regime_switching_intensity: 0.2,
        investor_risk_aversion: 4.5,
    });
    close(r.posterior_belief_volatility, 0.78 * 0.22 * 0.055 / 0.035);
    assert!(r.bad_news_in_good_times_amplification.is_nan());
    assert!(r.learning_induced_equity_premium_bps.is_nan());
    let a = evaluate_ai_information_quality_long_run_risk_sdf(&ai(2., 1., 120.));
    assert!(a.information_uncertainty_premium_bps.is_nan());
    assert!(a.ai_equilibrium_equity_premium_bps.is_nan());
}

fn ai<T: Real>(gamma: T, psi: T, tau: T) -> AiInformationQualityLrrConfig<T> {
    AiInformationQualityLrrConfig {
        growth_mean_reversion_kappa: T::from_f64(0.027),
        latent_growth_volatility: T::from_f64(0.005),
        signal_information_precision: tau,
        risk_aversion_gamma: gamma,
        intertemporal_substitution_psi: psi,
    }
}

fn bky<T: Real>([rho, nu, gamma, psi, phi]: [T; 5]) -> BansalKikuYaronLrrReport<T> {
    evaluate_bansal_kiku_yaron_cash_flow_volatility_lrr_sdf(&BansalKikuYaronLrrConfig {
        expected_growth_persistence_rho: rho,
        stochastic_volatility_persistence_nu: nu,
        risk_aversion_gamma: gamma,
        intertemporal_substitution_psi: psi,
        dividend_leverage_phi: phi,
    })
}

#[test]
fn bky_unit_elasticity_differs_from_power_utility() {
    let unit = bky([0.975, 0.988, 7.5, 1., 3.2]);
    assert_eq!(unit.wealth_consumption_growth_loading, 0.);
    close(unit.total_lrr_equity_premium_bps, 309.19329660321);
    let power = bky([0.975, 0.988, 2., 0.5, 3.2]);
    assert_eq!(power.long_run_growth_premium_bps, 0.);
    assert_eq!(power.volatility_of_consumption_premium_bps, 0.);
    close(
        power.total_lrr_equity_premium_bps,
        2. * 2.6 * 0.0072 * 0.0072 * 12e4,
    );
    // With two roots use the increasing crossing k_m=0.9973883501881544.
    close(
        bky([0.85, 0.99999, 15., 1., 2.5]).total_lrr_equity_premium_bps,
        405.32688808518,
    );
    // Three roots. The lowest price gives k_m=0.9914501422043152.
    close(
        bky([0.9999, 0.9999, 15., 1.5, 1.]).total_lrr_equity_premium_bps,
        2_132.097_134_015_112,
    );
    close(
        bky([0.9999, 0.9985, 15., 2., 0.75]).total_lrr_equity_premium_bps,
        1_882.450_896_327_93,
    );
}

#[test]
fn bky_derivatives_include_both_linearization_points() {
    let p = [0.975, 0.999, 10., 1.5, 2.5];
    let d =
        bky(std::array::from_fn(|i| Dual2::<5>::variable(p[i], i))).total_lrr_equity_premium_bps;
    let guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|tx| p.map(|v| tx.input(v)));
    let t = bky(x).total_lrr_equity_premium_bps;
    let (_, g, h) = guard.stop().unwrap().value_grad_and_hessian(&t, &x);
    // Independent 85-digit central differences with a 1e-21 step on the
    // value-function and price-dividend fixed points at Table 1.
    close(d.d1[1], 98_131.489_351_739_42);
    close(d.d2[1][1], 34_783_790.325_382_5);
    close(d.d2[1][4], 11_744.442_190_863_696);
    for (i, step) in [1e-5, 1e-6, 1e-3, 1e-4, 1e-4].into_iter().enumerate() {
        let price = |n: f64| {
            let mut perturbed = p;
            perturbed[i] += step * n;
            bky(perturbed).total_lrr_equity_premium_bps
        };
        let fd = (price(-2.) - price(2.) + 8. * (price(1.) - price(-1.))) / (12. * step);
        assert!((d.d1[i] / fd - 1.).abs() < 1e-7, "{} vs {fd}", d.d1[i]);
        close(g[i], d.d1[i]);
        for j in 0..5 {
            close(h[i][j], d.d2[i][j]);
        }
    }
}

#[test]
fn bky_unpriced_market_preserves_wealth_and_restores_the_dividend_tape() {
    let guard = TapeScope::guard_with_hessian();
    let phi = TapeScope::with_active(|tx| tx.input(3.));
    let before = TapeScope::with_active(|tx| (tx.len(), tx.mark()));
    let c = TapeVar::from_f64;
    let r = bky([c(0.95), c(0.9985), c(1.05), c(1.01), phi]);
    assert!(r.wealth_consumption_growth_loading.val().is_finite());
    assert!(r.total_lrr_equity_premium_bps.val().is_nan());
    assert_eq!(TapeScope::with_active(|tx| (tx.len(), tx.mark())), before);
    guard.stop().unwrap();
}

#[test]
fn quarterly_debt_projection_responds_to_the_signed_gap() {
    let c = Dual2::<2>::from_value;
    let r = fiscal(Dual2::variable(0.98, 0), Dual2::variable(0.86, 1));
    let out = r.try_debt_to_gdp_after_policy(c(0.3), c(-0.02)).unwrap();
    close(out.val, 0.98 * 0.86 - 0.006);
    assert_eq!(out.d1, [0.86, 0.98]);
    assert_eq!(out.d2, [[0., 1.], [1., 0.]]);
    assert!(r.try_debt_to_gdp_after_policy(c(-0.3), c(0.)).is_err());
    let mut bad = c(0.3);
    bad.d2[1][1] = f64::NAN;
    assert!(r.try_debt_to_gdp_after_policy(bad, c(0.)).is_err());
}

#[test]
fn investment_consumption_odds_cross_at_unit_eis() {
    let c = Dual2::<1>::from_value;
    for gamma in [1_f64, 2.] {
        let log_ce = if gamma == 1. {
            0.1 * 0.6_f64.ln()
        } else {
            -(0.9_f64 + 0.1 / 0.6).ln()
        };
        for psi in [0.8, 1., 1.8] {
            let g = gourio(c(gamma), Dual2::variable(psi, 0), c(0.));
            let out = g
                .try_ak_investment_contraction_bps(c(0.3), c(0.1), c(0.1))
                .unwrap();
            let invest = 0.1 - out.val / 1e4;
            close(
                (0.9 + invest) / (0.3 - invest),
                5. * ((psi - 1.) * log_ce).exp(),
            );
            close(
                out.d1[0],
                -1e4 * log_ce * (0.9 + invest) * (0.3 - invest) / 1.2,
            );
        }
    }
    let g = gourio(500., 1.5, 0.);
    let extreme = GourioDisasterBusinessCycleSdfConfig {
        disaster_capital_destruction_fraction: 0.8,
        ..g
    };
    let change = extreme
        .try_ak_investment_contraction_bps(0.3, 0.1, 0.1)
        .unwrap();
    // In the loss-state numeraire the survival contribution is below 1e−340.
    let m = (0.2 * 0.1_f64.powf(-1. / 499.)).sqrt();
    close(change, 1e4 * 0.2 * (1. - m) / (0.2 + m));
    assert!(g.try_ak_investment_contraction_bps(0.3, 0.1, 0.3).is_err());
}

#[test]
fn technology_precision_bounds_and_information_hedging_demand() {
    let c = Dual2::<1>::from_value;
    let sigma = 0.099_f64;
    let tau = 1. / (sigma * sigma);
    let g = Dual2::variable(1., 0);
    for gamma in [g, g + 1.] {
        let a = ai(gamma, c(1.), c(tau));
        let r = a.try_with_technology(c(sigma), c(0.03)).unwrap();
        let q = ((0.027 * 0.027 + tau * 0.005 * 0.005).sqrt() - 0.027) / tau;
        close(
            r.information_uncertainty_premium_bps.val,
            (gamma.val - 1.) * q / 0.057 * 1e4,
        );
        close(
            r.ai_equilibrium_equity_premium_bps.val,
            (gamma.val * sigma * sigma + (gamma.val - 1.) * q / 0.057) * 1e4,
        );
        close(r.information_uncertainty_premium_bps.d1[0], q / 0.057 * 1e4);
        assert!(a.try_with_technology(c(0.098), c(0.03)).is_err());
    }
}

#[test]
fn failed_projections_restore_the_callers_tape() {
    let guard = TapeScope::guard_with_hessian();
    let v = TapeScope::with_active(|tx| tx.input(f64::MAX));
    let c = TapeVar::from_f64;
    let before = TapeScope::with_active(|tx| (tx.len(), tx.mark()));
    assert!(
        fiscal(c(0.98), v)
            .try_debt_to_gdp_after_policy(v, c(1.))
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|tx| (tx.len(), tx.mark())), before);
    assert!(
        ai(c(2.), c(1.), c(120.))
            .try_with_technology(v, c(0.03))
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|tx| (tx.len(), tx.mark())), before);
    guard.stop().unwrap();
}

#[test]
fn ai_innovation_and_variance_keep_their_own_scales() {
    let c = Dual2::<1>::from_value;
    let r = evaluate_ai_information_quality_long_run_risk_sdf(&AiInformationQualityLrrConfig {
        growth_mean_reversion_kappa: c(1.),
        latent_growth_volatility: Dual2::variable(1., 0) * 1e-200,
        ..ai(c(2.), c(1.), c(1e308))
    });
    let vol = r.filtered_growth_innovation_vol;
    // q≈σ²/(2κ) rounds to zero but q√τ and both its derivatives are finite.
    close(vol.val, 5e-247);
    close(vol.d1[0], 1e-246);
    close(vol.d2[0][0], 1e-246);
    let r = evaluate_ai_information_quality_long_run_risk_sdf(&AiInformationQualityLrrConfig {
        growth_mean_reversion_kappa: 1e-320,
        latent_growth_volatility: 1e-10,
        ..ai(2., 1., 0.)
    });
    close(r.kalman_posterior_growth_variance, 5e-21 / 1e-320);
}
