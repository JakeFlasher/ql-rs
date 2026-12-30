use ql_ad::{Dual2, Real, TapeScope, TapeVar};
use ql_models::*;

fn close(got: f64, expected: f64) {
    assert!(
        (got - expected).abs() <= 2e-13 * expected.abs().max(1e-12),
        "{got} vs {expected}"
    );
}

#[test]
fn the_steady_state_gain_solves_the_output_update_and_keeps_phillips_news_lagged() {
    for signal in [0., 1e-14, 0.042, 1., 1.01, 20., 1e12] {
        let c = Dual2::<1>::from_value;
        let mut s = LaubachWilliamsNaturalRateRStarSpec {
            prior_trend_growth_g0: c(0.02),
            prior_other_factor_z0: c(0.005),
            nominal_policy_rate_i: c(0.07),
            expected_inflation_pi_e: c(0.04),
            realized_core_inflation_pi: c(0.046),
            is_curve_surprise_dy: Dual2::variable(0.01, 0),
            is_rate_sensitivity_a_r: c(0.25),
            phillips_slope_b_y: c(0.5),
            signal_to_noise_ratio_lambda_z: c(signal),
        };
        let report = evaluate_laubach_williams_natural_rate_r_star(&s);
        let gain = report.kalman_gain_on_r_star.val;
        let k = 0.25 * gain;
        let predicted = k + signal * signal;
        close(k, predicted / (1. + predicted));
        close(report.posterior_natural_real_rate_r_star.d1[0], gain);
        close(
            report.posterior_natural_real_rate_r_star.val,
            0.025 + gain * 0.01125,
        );
        close(
            report.filtered_output_gap_pct.val,
            100. * (-0.25 * 0.005 + k * 0.01125),
        );
        s.phillips_slope_b_y = c(0.);
        s.realized_core_inflation_pi = c(0.056);
        let changed = evaluate_laubach_williams_natural_rate_r_star(&s);
        assert_eq!(
            report.posterior_natural_real_rate_r_star.into_parts(),
            changed.posterior_natural_real_rate_r_star.into_parts()
        );
        close(
            changed.taylor_rule_implied_nominal_rate.val
                - report.taylor_rule_implied_nominal_rate.val,
            0.015,
        );
    }
}

#[test]
fn a_precise_is_observation_retains_the_small_posterior_stance() {
    let v = evaluate_laubach_williams_natural_rate_r_star(&LaubachWilliamsNaturalRateRStarSpec {
        prior_trend_growth_g0: 0.01,
        prior_other_factor_z0: 0.,
        nominal_policy_rate_i: 0.02,
        expected_inflation_pi_e: 0.,
        realized_core_inflation_pi: 0.,
        is_curve_surprise_dy: 0.,
        is_rate_sensitivity_a_r: 0.5,
        phillips_slope_b_y: 0.5,
        signal_to_noise_ratio_lambda_z: 1e12,
    });
    close(v.real_monetary_policy_stance_gap * 1e26, 1.);
    close(v.filtered_output_gap_pct * 1e26, -50.);
}

#[test]
fn local_price_feedback_recovers_the_volatility_ratio_until_instability() {
    let c = Dual2::<1>::from_value;
    let price = |lev| {
        evaluate_brunnermeier_sannikov_intermediary_volatility_paradox(
            &BrunnermeierSannikovVolatilityParadoxSpec {
                intermediary_wealth_share_eta: Dual2::variable(0.25, 0),
                fundamental_capital_volatility_sigma: c(0.025),
                expert_productivity_wedge_delta_a: c(0.09),
                fire_sale_illiquidity_sensitivity_phi: c(2.2),
                household_discount_rate_rho: c(0.05),
                intermediary_leverage_ratio: c(lev),
            },
        )
    };
    let flat = price(1.);
    assert_eq!(flat.volatility_paradox_amplification_ratio.val, 1.);
    assert_eq!(flat.endogenous_price_volatility_sigma_q.val, 0.);
    let r = price(2.);
    let q = r.equilibrium_capital_price_q;
    let a = r.volatility_paradox_amplification_ratio.val;
    close(a * (1. - 0.25 * q.d1[0] / q.val), 1.);
    close(r.amplified_total_return_volatility.val, a * 0.025);
    close(r.endogenous_price_volatility_sigma_q.val, (a - 1.) * 0.025);
    assert!(price(3.9).amplified_total_return_volatility.val.is_nan());
}

#[test]
fn a_slack_incentive_constraint_has_no_finite_leverage_ceiling() {
    let policy = |mu, psi| {
        evaluate_gertler_karadi_intermediary_credit_policy(
            &GertlerKaradiUnconventionalMonetaryPolicySpec {
                risk_free_deposit_rate_r: 0.035,
                moral_hazard_divertible_fraction_lambda: 0.38,
                franchise_net_worth_multiplier_nu: 1.55,
                excess_return_shadow_value_mu: mu,
                central_bank_intermediation_share_psi: psi,
                central_bank_efficiency_cost_tau: 0.0015,
                capital_quality_shock_xi: 0.25,
            },
        )
    };
    for m in [0.38, 0.5] {
        let r = policy(m, 0.25);
        assert_eq!(r.endogenous_private_leverage_ratio_phi, f64::INFINITY);
        assert_eq!(r.total_intermediation_leverage_phi_c, f64::INFINITY);
    }
    let public = policy(0.042, 1.);
    assert!(public.total_intermediation_leverage_phi_c.is_nan());
    let private = policy(0.042, 0.);
    assert_eq!(
        private.endogenous_private_leverage_ratio_phi,
        public.endogenous_private_leverage_ratio_phi
    );
    assert_eq!(private.unconventional_policy_spread_relief_bps, 0.);
}

#[test]
fn delayed_equity_and_both_bonds_share_the_same_log_normal_kernel() {
    // M = exp(−.02) C^(−γ). Earnings paid in cash lose one period of inflation.
    for (gamma, sc, sp, rho) in [
        (0.25, 0.03, 0.015, -0.5),
        (2., 0., 0.03, 0.),
        (4., 0.02, 0.03, 0.),
        (4., 0.02, 0.03, 1.),
        (4., 0.02, 0.03, -1.),
    ] {
        let x = evaluate_labadie_stochastic_inflation_cash_in_advance_equity_premium_sdf(
            &LabadieStochasticInflationSdfSpec {
                relative_risk_aversion_gamma: gamma,
                real_consumption_volatility: sc,
                inflation_volatility: sp,
                real_inflation_correlation: rho,
                expected_inflation_rate: 0.025,
            },
        );
        let moment = |a: f64, b: f64| {
            (a * 0.018
                + b * 0.025
                + 0.5 * ((a * sc).powi(2) + (b * sp).powi(2))
                + a * b * rho * sc * sp)
                .exp()
        };
        let disc = (-0.02f64).exp();
        let real = (disc * moment(-gamma, 0.)).recip();
        let nominal = disc * moment(-gamma, -1.);
        let price = nominal / (1. - disc * moment(1. - gamma, 0.));
        close(x.equilibrium_nominal_bond_yield, -nominal.ln());
        close(
            real + x.inflation_risk_premium_bps / 10000.,
            moment(0., -1.) / nominal,
        );
        close(
            real + x.monetary_equity_risk_premium_bps / 10000.,
            moment(1., 0.) + moment(0., -1.) / price,
        );
        assert_eq!(
            x.nominal_real_equity_premium_wedge_bps,
            -x.inflation_risk_premium_bps
        );
        if rho == 0. {
            assert_eq!(x.inflation_risk_premium_bps, 0.);
        }
        if sc == 0. {
            assert_eq!(x.monetary_equity_risk_premium_bps, 0.);
        }
    }
}

#[test]
fn a_divergent_endowment_value_does_not_invalidate_nominal_debt() {
    let r = evaluate_labadie_stochastic_inflation_cash_in_advance_equity_premium_sdf(
        &LabadieStochasticInflationSdfSpec {
            relative_risk_aversion_gamma: 10.,
            real_consumption_volatility: 0.1,
            inflation_volatility: 0.02,
            real_inflation_correlation: 0.,
            expected_inflation_rate: 0.025,
        },
    );
    assert!(r.monetary_equity_risk_premium_bps.is_nan());
    close(r.equilibrium_nominal_bond_yield, 0.2 - 0.5 + 0.025 - 0.0002);
}

#[test]
fn the_margin_to_instability_survives_a_tiny_fire_sale_slope() {
    // At Δa=ρ, L=2 and σ=0 the denominator is the small gap between
    // average and marginal price, with multiplier asymptotic to 2/(φη).
    let c = Dual2::<1>::from_value;
    let r = evaluate_brunnermeier_sannikov_intermediary_volatility_paradox(
        &BrunnermeierSannikovVolatilityParadoxSpec {
            intermediary_wealth_share_eta: c(0.25),
            fundamental_capital_volatility_sigma: c(0.),
            expert_productivity_wedge_delta_a: c(0.05),
            fire_sale_illiquidity_sensitivity_phi: Dual2::variable(1e-21, 0),
            household_discount_rate_rho: c(0.05),
            intermediary_leverage_ratio: c(2.),
        },
    );
    let x = r.volatility_paradox_amplification_ratio;
    close(x.val, 8e21);
    close(x.d1[0], -8e42);
    close(x.d2[0][0], 16e63);
}
fn franchise<T: Real>(h: T, shock: T) -> DrechslerSavovSchnablDepositChannelSpec<T> {
    DrechslerSavovSchnablDepositChannelSpec {
        fed_funds_policy_rate_f: T::from_f64(0.05),
        bank_branch_herfindahl_hhi: h,
        household_cash_substitution_elasticity_eps: T::from_f64(2.),
        bank_liquidity_management_cost_c: T::zero(),
        wholesale_funding_sensitivity_delta: T::from_f64(0.35),
        loan_illiquidity_spread_alpha: T::zero(),
        aggregate_liquidity_demand_kappa: T::one(),
        policy_rate_hike_shock_df: shock,
    }
}

#[test]
fn a_deposit_franchise_needs_household_and_interbank_preferences() {
    let s = franchise(0.5, 0.01);
    let r = evaluate_drechsler_savov_schnabl_deposit_channel_liquidity_premium(&s);
    assert!(r.equilibrium_deposit_spread.is_nan());
    for h in [0.1, 0.25, 0.5, 1.] {
        let r = franchise(h, 0.01)
            .try_with_household_preferences(0.25, 1.25, 0.75)
            .unwrap();
        let spread = r.equilibrium_deposit_spread;
        let beta = r.deposit_spread_passthrough_beta;
        close(spread, 0.05 * beta);
        if h <= 0.25 {
            assert_eq!(beta, 0.);
            assert_eq!(r.equilibrium_liquidity_premium_wedge, 0.);
        } else {
            // Recover the deposit elasticity from equation (8), and price liquidity as a CES composite.
            let weight = 0.75f64.powi(2) / beta;
            close(
                (2. + 0.25 * weight) / (1. + weight),
                1. - 0.25 * (1. / h - 1.),
            );
            close(r.equilibrium_liquidity_premium_wedge, 0.06 / (1. + weight));
        }
        let deposit_ratio = (0.06f64 / 0.05).powf(-0.25);
        close(
            r.bank_lending_contraction_rate.exp(),
            deposit_ratio + 0.35 * (1. - deposit_ratio),
        );
    }
}

#[test]
fn the_loan_flow_keeps_a_sub_ulp_policy_change_and_its_curvature() {
    let c = Dual2::<1>::from_value;
    let r = franchise(c(0.5), Dual2::variable(1e-22, 0))
        .try_with_household_preferences(c(0.25), c(1.25), c(1.))
        .unwrap();
    let loans = r.bank_lending_contraction_rate;
    close(loans.val * 1e22, -3.25);
    close(loans.d1[0], -3.25);
    close(
        loans.d2[0][0],
        0.65 * 0.25 * (1. + 0.35 * 0.25) / 0.05f64.powi(2),
    );

    let mut s = franchise(0.5, 0.55);
    s.wholesale_funding_sensitivity_delta = 1.0_f64.next_down();
    let r = s.try_with_household_preferences(0.9, 1.25, 1.).unwrap();
    close(
        r.bank_lending_contraction_rate / (1. - s.wholesale_funding_sensitivity_delta),
        12_f64.powf(-0.9) - 1.,
    );
}

#[test]
fn highly_substitutable_cash_leaves_a_finite_deposit_weight() {
    let mut s = franchise(0.5, 0.01);
    s.household_cash_substitution_elasticity_eps = f64::MAX;
    let r = s.try_with_household_preferences(0.25, 1.25, 4.).unwrap();
    close(r.deposit_spread_passthrough_beta, 4.);
    close(r.equilibrium_liquidity_premium_wedge, 0.06);
}

#[test]
fn deposit_preferences_reject_bad_seeds_and_unrepresentable_sensitivities() {
    let c = Dual2::<1>::from_value;
    let eval = |s: DrechslerSavovSchnablDepositChannelSpec<_>| {
        s.try_with_household_preferences(c(0.25), c(1.25), c(1.))
    };
    let mut s = franchise(c(0.5), c(0.01));
    s.bank_liquidity_management_cost_c.d2[0][0] = f64::NAN;
    assert!(matches!(eval(s), Err(ModelsError::InvalidInput(_))));
    for seed in [f64::NAN, f64::MAX] {
        let mut h = c(0.5);
        h.d1[0] = seed;
        assert!(matches!(
            eval(franchise(h, c(0.01))),
            Err(ModelsError::InvalidInput(_))
        ));
    }
}

#[test]
fn rejected_franchise_inputs_and_exploding_spreads_restore_the_tape() {
    let guard = TapeScope::guard_with_hessian();
    let [h, s, delta] =
        TapeScope::with_active(|tx| [tx.input(0.5), tx.input(0.01), tx.input(f64::MAX)]);
    let c = ql_ad::TapeVar::from_f64;
    let before = TapeScope::with_active(|tx| (tx.len(), tx.mark()));
    for eta in [1., 1.25] {
        assert!(matches!(
            franchise(h, s).try_with_household_preferences(c(0.25), c(eta), delta),
            Err(ModelsError::InvalidInput(_))
        ));
        assert_eq!(TapeScope::with_active(|tx| (tx.len(), tx.mark())), before);
    }
    guard.stop().unwrap();
}

fn jq_eval<T: Real>(p: [T; 5]) -> JermannQuadriniFinancialShocksReport<T> {
    let [xi, kappa, gamma, sz, sx] = p;
    evaluate_jermann_quadrini_financial_shocks_enforcement_sdf(
        &JermannQuadriniFinancialShocksConfig {
            enforcement_capacity_xi: xi,
            equity_payout_adjustment_cost: kappa,
            tfp_shock_volatility: sz,
            financial_shock_volatility: sx,
            risk_aversion_gamma: gamma,
        },
    )
}

fn close_tol(got: f64, expected: f64, tol: f64) {
    assert!(
        (got - expected).abs() <= tol * (1. + expected.abs()),
        "{got} vs {expected}"
    );
}

#[test]
fn jq_binding_enforcement_sda_matches_independent_eigenvalue_reference() {
    let beta = 0.9825;
    let borrow = 0.65 / beta + 0.35;
    // Reference rows from the independent nonlinear complex-step eigenvalue solver.
    let references = [
        (
            [0.1634, 0.146, 1.0, 0.0045, 0.0098],
            [
                0.037_715_708_839_037_736,
                0.003_717_049_973_025_617_6,
                0.041_035_189_514_838_276,
            ],
        ),
        (
            [0.42, 1.85, 8.5, 0.018, 0.045],
            [
                0.014_673_206_724_520_872,
                0.027_764_586_003_914_078,
                0.507_824_955_160_351,
            ],
        ),
        (
            [0.55, 0.0, 3.0, 0.02, 0.04],
            [
                0.011_204_994_225_997_755,
                0.004_688_912_596_665_325,
                0.671_942_660_487_299_9,
            ],
        ),
    ];
    for (p, [ref_mu, ref_vol, ref_erp]) in references {
        let r = jq_eval(p);
        close(
            r.enforcement_shadow_multiplier,
            0.35 * (1. - beta) / (borrow * beta * p[0]),
        );
        assert_eq!(r.financial_labor_wedge, r.enforcement_shadow_multiplier);
        close_tol(r.enforcement_shadow_multiplier, ref_mu, 1e-11);
        close_tol(r.amplified_equity_volatility, ref_vol, 1e-11);
        close_tol(r.financial_shock_equity_premium_bps, ref_erp, 1e-11);
    }

    // Independent TFP and enforcement shocks add cleanly in variance and covariance.
    let base = [0.1634, 0.146, 1.0, 0.0045, 0.0098];
    let both = jq_eval(base);
    let tfp = jq_eval([base[0], base[1], base[2], base[3], 0.]);
    let fin = jq_eval([base[0], base[1], base[2], 0., base[4]]);
    close(
        both.amplified_equity_volatility.powi(2),
        tfp.amplified_equity_volatility.powi(2) + fin.amplified_equity_volatility.powi(2),
    );
    close(
        both.financial_shock_equity_premium_bps,
        tfp.financial_shock_equity_premium_bps + fin.financial_shock_equity_premium_bps,
    );
    // The covariance may underflow in decimal units while its bp quote survives.
    let bp = |shock| {
        jq_eval([base[0], base[1], base[2], shock, shock]).financial_shock_equity_premium_bps
    };
    assert_eq!(bp(1e-162), bp(0.01) * 1e-160 * 1e-160);

    // Zero shocks produce zero risk with zero first-order sensitivity.
    let zero_p = [0.42, 1.85, 8.5, 0., 0.];
    let zero = jq_eval(std::array::from_fn(|j| Dual2::<5>::variable(zero_p[j], j)));
    close(
        zero.enforcement_shadow_multiplier.val,
        0.35 * (1. - beta) / (borrow * beta * 0.42),
    );
    assert_eq!(zero.amplified_equity_volatility.val, 0.);
    assert_eq!(zero.financial_shock_equity_premium_bps.val, 0.);
    assert_eq!(zero.amplified_equity_volatility.d1, [0.; 5]);
    assert_eq!(zero.financial_shock_equity_premium_bps.d1, [0.; 5]);
}

#[test]
fn jq_binding_enforcement_ad_matches_dual2_and_tape_gradients_and_hessians() {
    let cases = [
        (
            [0.1634, 0.146, 1.0, 0.0045, 0.0098],
            [
                -0.236_639_854_620_663_95,
                0.178_353_106_949_475_65,
                0.015_181_377_672_936_348,
                11.514_795_252_656_178,
                3.087_122_489_053_346_6,
            ],
        ),
        (
            [0.42, 1.85, 8.5, 0.018, 0.045],
            [
                1.725_050_779_557_046_4,
                -0.401_408_880_748_428_3,
                -0.013_188_565_433_547_432,
                48.910_415_125_044_615,
                3.005_831_957_152_150_6,
            ],
        ),
    ];
    for (p, ref_erp_grad) in cases {
        let s = jq_eval(p);
        let s_arr = [
            s.enforcement_shadow_multiplier,
            s.amplified_equity_volatility,
            s.financial_shock_equity_premium_bps,
        ];
        let d = jq_eval(std::array::from_fn(|j| Dual2::<5>::variable(p[j], j)));
        let d_arr = [
            d.enforcement_shadow_multiplier,
            d.amplified_equity_volatility,
            d.financial_shock_equity_premium_bps,
        ];
        let guard = TapeScope::guard_with_hessian();
        let vars: [TapeVar; 5] = TapeScope::with_active(|tx| p.map(|q| tx.input(q)));
        let t = jq_eval(vars);
        let t_arr = [
            t.enforcement_shadow_multiplier,
            t.amplified_equity_volatility,
            t.financial_shock_equity_premium_bps,
        ];
        let tape = guard.stop().unwrap();
        for ((t_out, d_out), s_out) in t_arr.iter().zip(&d_arr).zip(&s_arr) {
            let (val, grad, hess) = tape.value_grad_and_hessian(t_out, &vars);
            close_tol(val, d_out.val, 1e-12);
            close_tol(*s_out, d_out.val, 1e-12);
            for ((&g, &d1), (h_row, d2_row)) in
                grad.iter().zip(&d_out.d1).zip(hess.iter().zip(&d_out.d2))
            {
                close_tol(g, d1, 1e-11);
                for (&h, &d2) in h_row.iter().zip(d2_row) {
                    close_tol(h, d2, 1e-11);
                }
            }
        }
        for (&got, &expected) in d_arr[2].d1.iter().zip(&ref_erp_grad) {
            close_tol(got, expected, 1e-11);
        }
    }
}

#[test]
fn jq_inadmissible_inputs_return_nan_and_restore_the_ad_tape() {
    for bad_xi in [0., -0.2, 1.1, 1e-320] {
        let r = jq_eval([bad_xi, 0.146, 1.0, 0.0045, 0.0098]);
        assert!(r.enforcement_shadow_multiplier.is_nan());
        assert!(r.financial_labor_wedge.is_nan());
        assert!(r.amplified_equity_volatility.is_nan());
        assert!(r.financial_shock_equity_premium_bps.is_nan());
    }
    let c = Dual2::<1>::from_value;
    for seed in [f64::NAN, f64::MAX] {
        for i in [0, 3] {
            let mut p = [0.1634, 0.146, 1., 0.0045, 0.0098].map(c);
            p[i].d1[0] = seed;
            let r = jq_eval(p);
            assert_eq!(r.enforcement_shadow_multiplier.val.is_nan(), i == 0);
            assert!(r.amplified_equity_volatility.val.is_nan());
            assert!(r.financial_shock_equity_premium_bps.val.is_nan());
        }
    }
    for bad in [
        [0.005, 0.146, 1.0, 0.0045, 0.0098],
        [0.42, -0.1, 8.5, 0.018, 0.045],
        [0.42, f64::INFINITY, 8.5, 0.018, 0.045],
        [0.42, 1.85, 0., 0.018, 0.045],
        [0.42, 1.85, 8.5, -0.01, 0.045],
        [0.42, 1.85, 8.5, 0.018, f64::INFINITY],
        [0.42, 1.85, 8.5, 1e300, 0.045],
    ] {
        let r = jq_eval(bad);
        assert!(r.enforcement_shadow_multiplier.is_finite());
        assert_eq!(
            r.financial_labor_wedge.is_nan(),
            r.enforcement_shadow_multiplier >= 1.
        );
        assert!(r.amplified_equity_volatility.is_nan());
        assert!(r.financial_shock_equity_premium_bps.is_nan());
    }

    let guard = TapeScope::guard_with_hessian();
    let [zero_xi, tiny_xi, xi, neg_kappa, huge_sz] =
        TapeScope::with_active(|tx| [0., 1e-320, 0.42, -1., 1e300].map(|x| tx.input(x)));
    let c = TapeVar::from_f64;
    let before = TapeScope::with_active(|tx| (tx.len(), tx.mark()));
    for bad_xi in [zero_xi, tiny_xi] {
        let r0 = jq_eval([bad_xi, c(1.85), c(8.5), c(0.018), c(0.045)]);
        assert!(r0.amplified_equity_volatility.val().is_nan());
        assert_eq!(TapeScope::with_active(|tx| (tx.len(), tx.mark())), before);
    }

    // An overflow after the full SDA rolls back to the same tape footprint as an early rejection.
    let mark1 = TapeScope::with_active(|tx| tx.len());
    let r1 = jq_eval([xi, neg_kappa, c(8.5), c(0.018), c(0.045)]);
    assert!(r1.amplified_equity_volatility.val().is_nan());
    let delta_early = TapeScope::with_active(|tx| tx.len()) - mark1;

    let mark2 = TapeScope::with_active(|tx| tx.len());
    let r2 = jq_eval([xi, c(1.85), c(8.5), huge_sz, c(0.045)]);
    assert!(r2.amplified_equity_volatility.val().is_nan());
    let delta_deep = TapeScope::with_active(|tx| tx.len()) - mark2;
    assert_eq!(delta_deep, delta_early);
    guard.stop().unwrap();
}
