use ql_ad::{Dual2, Real, TapeScope};
use ql_curves::*;

type D = Dual2<1>;

fn close(actual: f64, expected: f64) {
    let tol = 2e-13 * expected.abs().max(1e-300);
    assert!(
        (actual - expected).abs() <= tol,
        "{actual:e} vs {expected:e}"
    );
}

fn corridor<T: Real>(
    reserves: T,
    sigma: f64,
    width: f64,
    wedge: f64,
) -> PooleWhitesellCorridorReserveMetrics<T> {
    evaluate_poole_whitesell_corridor_reserve_demand(&PooleWhitesellCorridorReserveSpec {
        deposit_facility_rate_bps: T::from_f64(425.),
        lending_facility_rate_bps: T::from_f64(425. + width),
        aggregate_reserve_buffer: reserves,
        payment_shock_volatility: T::from_f64(sigma),
        interbank_friction_wedge_bps: T::from_f64(wedge),
    })
}

#[test]
fn reserve_slope_prices_the_otc_wedge_on_both_sides_of_the_corridor() {
    // At the workstation inputs, p = erfc(0.72/sqrt(2))/2.
    for (r, rate, slope) in [
        (18., 441.112_409_907_045_9, 0.771_886_549_334_067),
        (-18., 467.536_160_129_120_8, 0.459_518_492_545_344_8),
    ] {
        let v = corridor(D::variable(r, 0), 25., 50., 6.);
        close(v.equilibrium_overnight_rate_bps.val, rate);
        close(v.marginal_reserve_liquidity_slope_bps.val, slope);
        close(v.equilibrium_overnight_rate_bps.d1[0], -slope);
        close(
            v.marginal_reserve_liquidity_slope_bps.d1[0],
            -v.equilibrium_overnight_rate_bps.d2[0][0],
        );
        let value = |x| corridor(x, 25., 50., 6.).equilibrium_overnight_rate_bps;
        assert!(((value(r - 0.0001) - value(r + 0.0001)) / 0.0002 - slope).abs() < 2e-9);
    }
    let guard = TapeScope::guard();
    let r = TapeScope::with_active(|t| t.input(18.));
    let y = corridor(r, 25., 50., 6.);
    close(
        TapeScope::gradient_from(y.equilibrium_overnight_rate_bps).gradient(r),
        -y.marginal_reserve_liquidity_slope_bps.val(),
    );
    drop(guard.stop());
}

#[test]
fn corridor_has_exact_zero_and_narrow_width_limits_and_preserves_a_small_tail() {
    let y = corridor(0., 25., 0., 0.);
    assert_eq!(y.floor_to_overnight_spread_bps, 0.);
    assert_eq!(y.marginal_reserve_liquidity_slope_bps, 0.);
    let y = corridor(0., 25., 0.25, 0.);
    close(y.floor_to_overnight_spread_bps, 0.125);
    let y = corridor(2e-6, 1e-6, 0.5, 0.5);
    close(y.reserve_deficiency_probability, 0.022_750_131_948_179_216);
    close(
        y.marginal_reserve_liquidity_slope_bps,
        130_064.209_834_231_15,
    );
    // When width=4δ, the spread's remaining distance to the ceiling is 4δΦ(-9)².
    let y = corridor(D::variable(-9., 0), 1., 4., 1.);
    close(
        y.marginal_reserve_liquidity_slope_bps.val,
        9.281_306_615_053_009e-37,
    );
    close(
        -y.equilibrium_overnight_rate_bps.d1[0],
        y.marginal_reserve_liquidity_slope_bps.val,
    );
}

#[test]
fn carpenter_demiralp_reports_a_marginal_and_not_an_average_impact() {
    let c = D::from_value;
    for x in [-3.5, 0., 3.5] {
        let y = evaluate_carpenter_demiralp_liquidity_effect_reserve_balances(
            &CarpenterDemiralpLiquidityEffectSpec {
                target_fed_funds_rate_bps: c(450.),
                unanticipated_reserve_shock: D::variable(x, 0),
                baseline_reserve_balance: c(22.),
                maintenance_period_day_weight: c(1.35),
                large_bank_clearing_share: c(0.62),
            },
        );
        let slope = 28. / 22. * 1.35 * (0.70 + 0.60 * 0.62) * (1. + 5.4 * (x / 22.).powi(2));
        close(y.marginal_reserve_shock_slope_bps.val, slope);
        close(y.realized_fed_funds_rate_bps.d1[0], -slope);
        close(
            y.marginal_reserve_shock_slope_bps.d1[0],
            -y.realized_fed_funds_rate_bps.d2[0][0],
        );
    }
}

#[test]
fn pure_dealer_margin_sums_symmetric_fee_quotes_and_separates_signed_loan_skew() {
    let c = D::from_value;
    for (inv, vol) in [(-0.25, 0.015), (0.25, 0.015), (0., 0.), (1., 0.0001)] {
        let y = evaluate_ho_saunders_dealer_interest_rate_margin_interbank_spread(
            &HoSaundersDealerInterestMarginSpec {
                arrival_inelasticity_markup_bps: c(18.),
                bank_risk_aversion: c(2.5),
                refinancing_rate_volatility: D::variable(vol, 0),
                transaction_block_size: c(1.4),
                inventory_imbalance: c(inv),
            },
        );
        // Optimize the two symmetric arrival objectives for I = loans minus deposits.
        let risk = 0.5 * 2.5 * vol * vol * 10_000.;
        let loan = 9. + risk * (0.7 + inv);
        let deposit = 9. + risk * (0.7 - inv);
        close(y.total_pure_dealer_margin_bps.val, loan + deposit);
        close(y.inventory_skew_quote_adjustment_bps.val, risk * inv);
        close(y.rate_risk_inventory_premium_bps.val, risk * 1.4);
        close(
            y.total_pure_dealer_margin_bps.d1[0],
            2.5 * 1.4 * vol * 10_000.,
        );
        close(y.total_pure_dealer_margin_bps.d2[0][0], 2.5 * 1.4 * 10_000.);
    }
}

#[test]
fn paired_repo_trade_pays_specialness_and_finances_both_haircuts() {
    let mut s = TuckmanRepoSpecialnessBasisSpec {
        otr_dirty_price: 100.,
        otr_yield: 0.04,
        oftr_yield: 0.0415,
        modified_duration: 7.5,
        gc_repo_rate: 0.05,
        special_repo_rate: 0.035,
        specialness_horizon_years: 0.25,
        repo_haircut_fraction: 0.02,
        equity_funding_rate: 0.06,
    };
    for price in [100., 1e-315, 1e307] {
        s.otr_dirty_price = price;
        let y = evaluate_tuckman_repo_specialness_and_oftr_basis(&s);
        close(
            y.repo_specialness_pv_per_100,
            100. * 0.015 * 0.25 * (-0.05_f64 * 0.25).exp(),
        );
        close(y.levered_basis_net_carry_bps, -139.);
        close(y.haircut_funded_levered_roe, -0.3475);
        assert!(y.spread_decomposition_conservation_error <= 2e-14);
    }
    s.repo_haircut_fraction = 1e-19;
    close(
        evaluate_tuckman_repo_specialness_and_oftr_basis(&s).haircut_funded_levered_roe,
        -6.75e16,
    );
    s.repo_haircut_fraction = 0.;
    let y = evaluate_tuckman_repo_specialness_and_oftr_basis(&s);
    assert_eq!(y.haircut_funded_levered_roe, f64::NEG_INFINITY);
    close(y.levered_basis_net_carry_bps, -135.);
    s.special_repo_rate = s.gc_repo_rate;
    assert_eq!(
        evaluate_tuckman_repo_specialness_and_oftr_basis(&s).haircut_funded_levered_roe,
        f64::INFINITY
    );
    s.oftr_yield = s.otr_yield;
    let y = evaluate_tuckman_repo_specialness_and_oftr_basis(&s);
    assert_eq!(y.spread_decomposition_conservation_error, 0.);
    close(y.haircut_funded_levered_roe, -0.01);
}

fn average(f: impl Fn(f64) -> f64) -> f64 {
    // Composite Simpson on the normalized interval, independent of the OU kernels.
    let m = 4096;
    (0..=m)
        .map(|i| {
            let weight = if i == 0 || i == m {
                1.
            } else if i % 2 == 0 {
                2.
            } else {
                4.
            };
            weight * f(f64::from(i) / f64::from(m))
        })
        .sum::<f64>()
        / (3. * f64::from(m))
}

fn duration(k: f64, t: f64) -> f64 {
    if k == 0. { t } else { -(-k * t).exp_m1() / k }
}

#[test]
fn central_tendency_retains_the_equal_speed_loading_and_frozen_variance_limit() {
    let c = D::from_value;
    let tau = 3.;
    for (a, b) in [(0., 0.), (0.35, 0.35), (0.45, 0.05), (0.05, 0.45)] {
        let v = evaluate_balduzzi_das_foresi_sundaram_central_tendency_yield(
            &BalduzziDasForesiSundaramCentralTendencySpec {
                short_rate: c(-0.005),
                central_tendency_theta: c(0.035),
                short_rate_variance: c(0.00018),
                short_rate_mean_reversion: D::variable(a, 0),
                central_tendency_mean_reversion: c(b),
                maturity_years: c(tau),
            },
        );
        let short = average(|x| (-a * tau * x).exp());
        let target = average(|x| a * (-b * tau * x).exp() * duration(a - b, tau * x));
        let convexity = 0.5 * average(|x| duration(a, tau * x).powi(2));
        close(v.short_rate_loading.val, short);
        close(v.central_tendency_loading.val, target);
        close(v.variance_convexity_loading.val, convexity);
        close(
            v.model_zero_yield_bps.val,
            10_000.
                * (-0.005 * short + 0.035 * target + 0.045 * (1. - short - target)
                    - 0.00018 * convexity),
        );
        if a == b {
            let d1 = average(|x| {
                let s = tau * x;
                (-a * s).exp() * s * (1. - a * s / 2.)
            });
            let d2 = average(|x| {
                let s = tau * x;
                (-a * s).exp() * s * s * (-1. + a * s / 3.)
            });
            close(v.central_tendency_loading.d1[0], d1);
            close(v.central_tendency_loading.d2[0][0], d2);
        }
    }
}

#[test]
fn joint_credit_liquidity_convexity_integrates_the_two_ou_loadings() {
    let t = 3.;
    let c = D::from_value;
    for (a, b) in [(0., 0.), (0., 0.4), (0.35, 0.35), (0.1, 0.6)] {
        let v = evaluate_duffie_singleton_swap_spread_credit_liquidity(
            &DuffieSingletonSwapSpreadCreditLiquiditySpec {
                spot_interbank_credit_loss_rate_sc: c(0.),
                long_run_credit_loss_rate_theta_c: c(0.003),
                credit_mean_reversion_kappa_c: D::variable(a, 0),
                spot_treasury_specialness_convenience_sl: c(0.001),
                long_run_liquidity_convenience_theta_l: c(0.005),
                liquidity_mean_reversion_kappa_l: c(b),
                credit_liquidity_covariance_psi: c(0.0001),
                maturity_years_tau: c(t),
            },
        );
        close(
            v.swap_spread_credit_component_bps.val,
            average(|x| 30. * (1. - (-a * x * t).exp())),
        );
        close(
            v.swap_spread_liquidity_convenience_component_bps.val,
            average(|x| 50. - 40. * (-b * x * t).exp()),
        );
        close(
            v.joint_convexity_adjustment_bps.val,
            -average(|x| duration(a, x * t) * duration(b, x * t)),
        );
        if a == 0. && b == 0. {
            close(v.joint_convexity_adjustment_bps.d1[0], t.powi(3) / 8.);
            close(v.joint_convexity_adjustment_bps.d2[0][0], -t.powi(4) / 15.);
        }
    }
}

#[test]
fn quadratic_interbank_spread_averages_expected_squares_including_ou_variance() {
    let c = D::from_value;
    let t = 4.;
    for k in [0., 1e-10, 0.6] {
        let v = evaluate_dubecq_monfort_renne_roussellet_quadratic_interbank_basis(
            &DubecqMonfortQuadraticBasisSpec {
                credit_latent_state: c(0.02),
                liquidity_latent_state: c(0.01),
                cross_quadratic_interaction: c(0.3),
                credit_mean_reversion: D::variable(k, 0),
                liquidity_mean_reversion: c(0.2),
                credit_state_vol: c(0.031),
                liquidity_state_vol: c(0.025),
                tenor_years: c(t),
            },
        );
        let credit = average(|u| 4. * (-2. * k * t * u).exp() + 9.61 * duration(2. * k, t * u));
        let liq = average(|u| {
            (-0.4 * t * u).exp() + 0.6 * (-(k + 0.2) * t * u).exp() + 6.25 * duration(0.4, t * u)
        });
        close(v.term_ibor_ois_spread_bps.val, credit + liq);
        close(v.non_default_liquidity_share.val, liq / (credit + liq));
        if k == 0. {
            let d1 = average(|u| {
                -8. * t * u - 9.61 * (t * u).powi(2) - 0.6 * t * u * (-0.2 * t * u).exp()
            });
            close(v.term_ibor_ois_spread_bps.d1[0], d1);
        }
    }
}

#[test]
fn zero_decay_preserves_supply_duration_and_executed_prices_compound_once() {
    let c = D::from_value;
    let spec = JarrowProtterLiquidityCurveSpec {
        frictionless_zero_yield: c(0.03),
        block_order_size: c(2.),
        linear_supply_slope: c(0.0004),
        quadratic_supply_curvature: c(0.0001),
        maturity_resiliency_decay: D::variable(0., 0),
        maturity_years: c(5.),
    };
    let v = evaluate_jarrow_protter_liquidity_supply_term_structure(&spec);
    close(v.execution_supply_bond_price.val, (-0.145_f64).exp());
    close(v.execution_yield_impact_bps.val, -10.);
    close(v.execution_yield_impact_bps.d1[0], 25.);
    close(v.execution_yield_impact_bps.d2[0][0], -250. / 3.);
    close(v.quadratic_liquidity_cost.val, 0.004 * (-0.15_f64).exp());
    let v =
        evaluate_jarrow_protter_liquidity_supply_term_structure(&JarrowProtterLiquidityCurveSpec {
            frictionless_zero_yield: c(0.8),
            block_order_size: c(1.),
            linear_supply_slope: c(0.8),
            quadratic_supply_curvature: c(0.),
            maturity_years: c(1000.),
            ..spec
        });
    close(v.execution_supply_bond_price.val, 1.);
}

#[test]
fn one_term_structure_anchor_reconciles_real_yields_and_inflation_premia() {
    let cfg = AbrahamsAdrianCrumpMoenchYuRealNominalConfig::default();
    let v = evaluate_abrahams_adrian_crump_moench_yu_real_nominal_yield_decomposition(&cfg);
    assert_eq!(
        v.corrected_breakeven_curve[2],
        v.liquidity_corrected_ten_year_breakeven
    );
    close(
        v.ten_year_expected_inflation + v.ten_year_inflation_risk_premium,
        v.liquidity_corrected_ten_year_breakeven,
    );
    close(
        v.liquidity_adjusted_ten_year_real_yield + v.liquidity_corrected_ten_year_breakeven,
        cfg.ten_year_nominal_yield,
    );
}

#[test]
fn regime_odds_allow_zero_negative_and_extreme_risk_prices() {
    let c = D::from_value;
    for g in [0., -2., 1e-18, 1_000., -1_000.] {
        let v = evaluate_dai_singleton_yang_regime_shift_term_structure(
            &DaiSingletonYangRegimeShiftTermStructureSpec {
                low_vol_regime_yield: c(-0.005),
                high_vol_regime_yield: c(0.02),
                physical_transition_prob: c(0.2),
                regime_shift_risk_price: D::variable(g, 0),
                diffusive_risk_premium: c(0.),
                maturity_years: c(2.),
            },
        );
        let p = 1. / (1. + 4. * (-g).exp());
        close(v.risk_neutral_transition_prob.val, p);
        close(v.risk_neutral_transition_prob.d1[0], p * (1. - p));
        close(
            v.risk_neutral_transition_prob.d2[0][0],
            p * (1. - p) * (1. - 2. * p),
        );
        let difference = if g.abs() < 1e-15 { 0.16 * g } else { p - 0.2 };
        close(
            v.regime_shift_term_premium_bps.val,
            250. * difference * (1. - (-0.5_f64).exp()),
        );
    }
}

#[test]
fn panel_refreshment_and_fomc_channels_have_zero_reversion_limits() {
    let c = D::from_value;
    let v =
        evaluate_filipovic_trolle_interbank_risk_term_structure(&FilipovicTrolleInterbankSpec {
            initial_default_intensity: c(0.001),
            long_run_default_intensity: c(0.002),
            default_mean_reversion: D::variable(0., 0),
            initial_liquidity_spread: c(0.),
            long_run_liquidity_spread: c(0.004),
            liquidity_mean_reversion: c(0.),
            tenor_years: c(2.),
        });
    close(v.total_interbank_spread_bps.val, 6.);
    close(v.default_spread_component_bps.d1[0], 6. * (1. - 0.25 / 2.));
    close(v.default_risk_share.val, 1.);
    let m = evaluate_nakamura_steinsson_fomc_information_effect(
        &NakamuraSteinssonFomcInformationEffectSpec {
            policy_news_composite_shock_ds: c(0.001),
            fed_information_share_omega: c(0.),
            natural_rate_information_loading_psi: c(0.9),
            information_decay_kappa_info: c(0.2),
            monetary_gap_decay_kappa_mp: D::variable(0., 0),
            information_inflation_loading_gamma_inf: c(0.6),
            monetary_disinflation_loading_gamma_mp: c(0.2),
            maturity_years_tau: c(3.),
        },
    );
    close(m.natural_real_rate_revision_bps.val, 0.);
    close(m.monetary_real_rate_gap_shock_bps.val, 10.);
    close(m.monetary_real_rate_gap_shock_bps.d1[0], -15.);
    close(m.nominal_forward_rate_response_bps.val, 8.);
}

fn taylor_curve<T: Real>(k: T, g: T) -> RomerVeronesiTaylorRuleMacroCurveSpec<T> {
    let c = T::from_f64;
    RomerVeronesiTaylorRuleMacroCurveSpec {
        natural_real_rate_r_star: c(0.01),
        inflation_target_pi_star: c(0.02),
        current_inflation: c(0.04),
        current_output_gap: c(0.01),
        taylor_inflation_weight_phi_pi: c(1.5),
        taylor_output_weight_phi_y: c(0.5),
        inflation_mean_reversion: k,
        output_gap_mean_reversion: g,
        inflation_vol: c(0.02),
        output_gap_vol: c(0.01),
        market_price_of_inflation_risk: c(0.),
        zlb_floor_rate: c(0.07),
        maturities: vec![c(0.), c(1.), c(10.)],
    }
}

#[test]
fn taylor_yield_recovers_constant_and_brownian_limits() {
    let mut fixed = taylor_curve(0.4, 0.3);
    fixed.taylor_inflation_weight_phi_pi = 0.;
    fixed.taylor_output_weight_phi_y = 0.;
    fixed.market_price_of_inflation_risk = 0.2;
    let r = evaluate_romer_veronesi_taylor_rule_macro_yield_curve(&fixed);
    assert_eq!(r.macro_affine_zero_yields, vec![0.03; 3]);
    assert_eq!(r.macro_term_premia_bps, vec![0.; 3]);

    let mut long = taylor_curve(0.4, 0.3);
    long.maturities = vec![1e200];
    long.market_price_of_inflation_risk = -0.2;
    let r = evaluate_romer_veronesi_taylor_rule_macro_yield_curve(&long);
    let pi = 0.03 / 0.4;
    let gap = 0.005 / 0.3;
    close(
        r.macro_affine_zero_yields[0],
        0.03 - 0.2 * pi - (pi * pi + gap * gap) / 2.,
    );

    let s = taylor_curve(D::variable(0., 0), D::from_value(0.));
    let r = evaluate_romer_veronesi_taylor_rule_macro_yield_curve(&s);
    close(r.unconstrained_taylor_shadow_rate.val, 0.065);
    close(r.zlb_constrained_policy_rate.val, 0.07);
    close(r.macro_affine_zero_yields[0].val, 0.065);
    close(r.macro_term_premia_bps[0].val, 0.);
    // The integral of standard Brownian motion has variance T³/3.
    let risk = -(0.03_f64.powi(2) + 0.005_f64.powi(2)) * 100. / 6.;
    close(r.macro_term_premia_bps[2].val, 10_000. * risk);
    close(r.macro_affine_zero_yields[2].val, 0.065 + risk);
    close(r.yield_inflation_beta_10y.val, 1.5);
    close(r.yield_inflation_beta_10y.d1[0], -7.5);
    close(r.yield_inflation_beta_10y.d2[0][0], 50.);
}

#[test]
fn taylor_curve_matches_direct_integrals_and_state_sensitivities() {
    let c = Dual2::<2>::from_value;
    let mut s = taylor_curve(c(0.4), c(0.3));
    s.current_inflation = Dual2::variable(0.04, 0);
    s.current_output_gap = Dual2::variable(0.01, 1);
    for lambda in [-0.3, 0., 0.2] {
        s.market_price_of_inflation_risk = c(lambda);
        let r = evaluate_romer_veronesi_taylor_rule_macro_yield_curve(&s);
        for (i, t) in [0., 1., 10.].into_iter().enumerate() {
            let (mut mean, mut premium) = (0., 0.);
            for (u, w) in ql_math::quadrature::gauss_legendre(32).unit_interval() {
                let x = -0.4 * u * t;
                let y = -0.3 * u * t;
                let pi = -0.03 * x.exp_m1() / 0.4;
                let gap = -0.005 * y.exp_m1() / 0.3;
                mean += w * (0.03 + 0.03 * x.exp() + 0.005 * y.exp());
                premium += w * (lambda * pi - (pi * pi + gap * gap) / 2.);
            }
            close(r.expectations_hypothesis_yields[i].val, mean);
            close(r.macro_term_premia_bps[i].val, 10_000. * premium);
            close(r.macro_affine_zero_yields[i].val, mean + premium);
        }
        let ten = r.macro_affine_zero_yields[2];
        close(r.yield_inflation_beta_10y.val, ten.d1[0]);
        close(r.yield_output_gap_beta_10y.val, ten.d1[1]);
    }
}

#[test]
fn conditional_var_prices_one_quarter_and_a_persistent_macro_path() {
    let c = D::from_value;
    let build = |p, n, lambda| {
        evaluate_ang_piazzesi_macro_var_term_structure(&AngPiazzesiMacroVarTermStructureSpec {
            inflation_factor_pi: c(0.01),
            real_activity_factor_yg: c(0.),
            latent_level_slope_factor_l: c(0.002),
            physical_macro_persistence_phi_p: D::variable(p, 0),
            market_price_of_risk_slope_lambda1: c(lambda),
            unconditional_short_rate_delta0: c(0.02),
            maturity_quarters_n: c(n),
        })
    };
    let y = build(0.85, 1., 0.4);
    close(
        y.model_implied_nominal_yield_bps.val,
        y.short_rate_taylor_rule_bps.val,
    );
    close(y.macro_var_term_premium_bps.val, 0.);
    for p in [0., 1e-310, 1e-6, 0.02, 0.999_999_999_999, 1.] {
        let v = build(p, 8., 0.);
        let avg = (0..8).map(|k| p.powi(k)).sum::<f64>() / 8.;
        let derivative = (1..8).map(|k| f64::from(k) * p.powi(k - 1)).sum::<f64>() / 8.;
        close(v.macro_var_term_premium_bps.val, 0.);
        close(v.macro_factor_yield_contribution_bps.val, 58. * avg);
        close(
            v.macro_factor_yield_contribution_bps.d1[0],
            58. * derivative,
        );
        let second = (2..8)
            .map(|k| f64::from(k * (k - 1)) * p.powi(k - 2))
            .sum::<f64>()
            / 8.;
        close(v.macro_factor_yield_contribution_bps.d2[0][0], 58. * second);
    }
}

#[test]
fn quarterly_var_preserves_the_premium_from_small_persistence_changes() {
    let v = evaluate_ang_piazzesi_macro_var_term_structure(&AngPiazzesiMacroVarTermStructureSpec {
        inflation_factor_pi: 0.01,
        real_activity_factor_yg: 0.,
        latent_level_slope_factor_l: 0.002,
        physical_macro_persistence_phi_p: 0.85,
        market_price_of_risk_slope_lambda1: 1e-20,
        unconditional_short_rate_delta0: 0.02,
        maturity_quarters_n: 2.,
    });
    // For two quarters the first short rate cancels exactly.
    close(
        v.macro_var_term_premium_bps,
        -1e-20 * (0.08 * 58. + 0.05 * 14.4) / 2.,
    );
}

#[test]
fn fractional_macro_horizon_respects_the_clipped_path_and_small_shifts() {
    fn spec<S: Real>(n: S, p: f64, lambda: f64) -> AngPiazzesiMacroVarTermStructureSpec<S> {
        AngPiazzesiMacroVarTermStructureSpec {
            inflation_factor_pi: S::from_f64(0.01),
            real_activity_factor_yg: S::zero(),
            latent_level_slope_factor_l: S::zero(),
            physical_macro_persistence_phi_p: S::from_f64(p),
            market_price_of_risk_slope_lambda1: S::from_f64(lambda),
            unconditional_short_rate_delta0: S::from_f64(0.02),
            maturity_quarters_n: n,
        }
    }
    for input in [
        spec(0., 0.85, 0.),
        spec(f64::NAN, 0.85, 0.),
        spec(8., f64::NAN, 0.),
    ] {
        let invalid = evaluate_ang_piazzesi_macro_var_term_structure(&input);
        assert!(invalid.model_implied_nominal_yield_bps.is_nan());
        close(invalid.short_rate_taylor_rule_bps, 258.);
    }
    let guard = TapeScope::guard_with_hessian();
    let n = TapeScope::with_active(|tx| tx.input(0.25));
    let rate = evaluate_ang_piazzesi_macro_var_term_structure(&spec(n, 0.01, 0.3))
        .macro_factor_yield_contribution_bps;
    let (value, grad, hess) = guard.stop().unwrap().value_grad_and_hessian(&rate, &[n]);
    // The clipped persistence is identically zero, so the loading is 1/n.
    close(value, 58. / 0.25);
    close(grad[0], -58. / 0.25_f64.powi(2));
    close(hess[0][0], 116. / 0.25_f64.powi(3));

    let v = evaluate_ang_piazzesi_macro_var_term_structure(&spec(1.5, 0., -1e-19));
    // (1-p^(3/2))/(1-p) = 1+p/(1+sqrt(p)).
    let p = 8e-21_f64;
    close(
        v.macro_var_term_premium_bps,
        58. * p / (1. + p.sqrt()) / 1.5,
    );
}

#[test]
fn gdp_forecast_uses_future_growth_and_a_fixed_five_year_spread() {
    let c = D::from_value;
    let forecast = |h, lambda| {
        evaluate_ang_piazzesi_wei_yield_curve_gdp_growth_forecast(&AngPiazzesiWeiGdpYieldSpec {
            short_rate_level: D::variable(0.04, 0),
            yield_curve_term_spread: c(0.0115),
            lagged_gdp_growth: c(0.024),
            macro_risk_price_lambda: c(lambda),
            forecast_horizon_quarters: c(h),
        })
    };
    // Iterate the rounded Table 4 quarterly equations in annual log units.
    let first = forecast(1., 0.);
    close(first.forecasted_real_gdp_growth.val, 0.036512);
    close(first.forecasted_real_gdp_growth.d1[0], -0.269);
    let year = forecast(4., 0.32);
    close(year.forecasted_real_gdp_growth.val, 0.038_223_546_345_486);
    close(year.forecasted_real_gdp_growth.d1[0], -0.285_146_524_877_25);
    close(
        year.short_rate_monetary_drag.val,
        0.285_146_524_877_25 * 0.04,
    );
    close(
        year.expectations_slope_component.val,
        0.010_540_668_730_808_94,
    );
    close(
        year.affine_term_premium_wedge.val + year.expectations_slope_component.val,
        0.0115,
    );
    assert_eq!(
        year.affine_term_premium_wedge,
        first.affine_term_premium_wedge
    );
    assert_eq!(year, forecast(4., -1.));
    close(
        forecast(1.5, 0.).forecasted_real_gdp_growth.val,
        (first.forecasted_real_gdp_growth.val
            + 2. * forecast(2., 0.).forecasted_real_gdp_growth.val)
            / 3.,
    );
}

#[test]
fn signaling_shifts_the_shadow_path_before_applying_the_floor() {
    let c = D::from_value;
    let report = |s, vol, purchases| {
        evaluate_bauer_rudebusch_qe_signaling_term_premium(
            &BauerRudebuschQeSignalingTermPremiumSpec {
                shadow_short_rate_s0: c(s),
                effective_lower_bound_r_elb: c(0.),
                shadow_rate_volatility_sigma_s: vol,
                lsap_purchase_shock_q: purchases,
                signaling_path_sensitivity_beta_sig: c(0.01),
                portfolio_balance_sensitivity_beta_pb: c(0.001),
                baseline_term_premium_tp0: c(0.005),
                maturity_years_tau: c(4.),
            },
        )
    };
    let invalid = report(f64::NAN, c(0.01), c(0.));
    assert!(
        invalid
            .constrained_expectations_component_yield
            .val
            .is_nan()
    );
    let invalid = report(0., c(0.01), c(f64::NAN));
    assert!(invalid.qe_signaling_channel_change_bps.val.is_nan());
    let zero = report(0., D::variable(0., 0), c(0.));
    let phi = std::f64::consts::TAU.sqrt().recip();
    close(zero.constrained_expectations_component_yield.val, 0.);
    close(
        zero.constrained_expectations_component_yield.d1[0],
        4. * phi / 3.,
    );
    let at_floor = report(0., c(0.01), D::variable(0., 0));
    let rate = at_floor.constrained_expectations_component_yield;
    close(rate.val, 2. * 0.02 * phi / 3.);
    close(rate.d1[0], -0.005);
    close(rate.d2[0][0], 2. * phi * 0.01_f64.powi(2) / 0.02);
    close(at_floor.qe_signaling_channel_change_bps.val, 0.);
    close(at_floor.qe_signaling_channel_change_bps.d1[0], -50.);
    close(at_floor.qe_portfolio_balance_change_bps.val, 0.);
    let tiny = report(0., c(0.01), c(1e-25));
    close(tiny.qe_signaling_channel_change_bps.val, -5e-24);
    for sigma in [0., 0.01] {
        let v = report(0.005, c(sigma), c(1.));
        // Symmetric normal shocks. The time values at ±50 bp coincide.
        close(v.qe_signaling_channel_change_bps.val, -50.);
        close(v.qe_portfolio_balance_change_bps.val, -10.);
        assert!(v.constrained_expectations_component_yield.val >= 0.);
        close(
            v.post_qe_long_bond_yield.val,
            report(0.005, c(sigma), c(0.)).post_qe_long_bond_yield.val - 0.006,
        );
    }
}

#[test]
fn monthly_policy_curve_matches_forward_impulse_responses() {
    for (rho, lambda) in [(0., -0.5), (0.026, 0.83), (0.76, 0.34), (1., 0.)] {
        let v = evaluate_rudebusch_wu_macro_taylor_yield_curve(&RudebuschWuMacroTaylorYieldSpec {
            perceived_inflation_target_level: 0.025,
            inflation_gap_deviation: 0.012,
            macroeconomic_output_gap: 0.008,
            policy_rate_smoothing_rho: rho,
            cyclical_risk_price_lambda: lambda,
        });
        let s = (1. - rho) * (1.253 * 0.012 + 0.2 * 0.008);
        close(v.cyclical_policy_slope_bps, 10_000. * s);
        close(v.implied_policy_short_rate_bps, 250. + 10_000. * s);
        // Accumulate the response of the monthly short rate and its time
        // integral to a single innovation of each possible age.
        let (mut u, mut rate, mut sum) = (0., s, s);
        let (mut shock, mut impact, mut integrated, mut variance) = (0.00559, 0.00559, 0., 0.);
        for _ in 1..120 {
            u = 0.975 * u - 0.00559 * lambda * rate;
            rate = rho * rate + u;
            sum += rate;
            integrated += impact / 12.;
            variance += integrated * integrated;
            shock = 0.975 * shock - 0.00559 * lambda * impact;
            impact = rho * impact + shock;
        }
        let physical = (0..120).map(|k| s * rho.powi(k)).sum::<f64>() / 120.;
        let q = sum / 120. - variance / 20.;
        close(v.macro_taylor_term_premium_bps, (q - physical) * 10_000.);
        close(v.equilibrium_ten_year_yield_bps, (0.025 + q) * 10_000.);
    }
}

#[test]
fn annual_policy_loadings_match_discounted_rate_paths() {
    let c = Dual2::<2>::from_value;
    let mut s = SmithTaylorPolicyRuleYieldSpec {
        current_inflation: Dual2::variable(0.028, 0),
        current_output_gap: Dual2::variable(0.008, 1),
        policy_inflation_response: c(1.65),
        policy_output_response: c(0.55),
        macro_transmission_sensitivity: c(0.35),
        baseline_inflation_persistence: c(0.82),
        inflation_risk_price: c(1.4),
        inflation_shock_vol: c(0.014),
        maturity_years: c(1.),
    };
    let v = evaluate_smith_taylor_policy_rule_term_structure(&s);
    close(v.policy_rule_bond_yield_bps.val, 506.);
    close(v.endogenous_inflation_decay_rate.val, 0.4075);
    s.maturity_years = c(2.5);
    let v = evaluate_smith_taylor_policy_rule_term_structure(&s);
    let q = 0.82_f64 - 0.35 * 0.65 + 0.014 * 1.4;
    let b_pi = 1.65 * (1. + q + 0.5 * q * q) / 2.5;
    let b_y = 0.55 * (1. - 0.35 * 1.65 * (1. + 0.5 * q)) / 2.5;
    let var = (0.014_f64 * 1.65).powi(2) * ((1. + 0.5 * q).powi(2) + 0.25);
    let rate = v.policy_rule_bond_yield_bps;
    close(rate.val, 10_000. * (0.028 * b_pi + 0.008 * b_y - var / 5.));
    close(rate.d1[0], 10_000. * b_pi);
    close(rate.d1[1], 10_000. * b_y);
    close(v.yield_inflation_slope_loading.val, b_pi);
    close(v.yield_output_gap_slope_loading.val, b_y);
    s.inflation_shock_vol = c(-0.1);
    assert!(
        evaluate_smith_taylor_policy_rule_term_structure(&s)
            .policy_rule_bond_yield_bps
            .val
            .is_nan()
    );
}

fn smoothed_rule<S: Real>(rho: S, t: S) -> GallmeyerHollifieldZinRuleSpec<S> {
    GallmeyerHollifieldZinRuleSpec {
        real_short_rate: S::from_f64(0.018),
        expected_inflation: S::from_f64(0.025),
        interest_rate_smoothing: rho,
        inflation_reaction_coeff: S::from_f64(1.55),
        real_rate_risk_price: S::zero(),
        inflation_risk_price: S::from_f64(1.25),
        inflation_volatility: S::from_f64(0.014),
        maturity_years: t,
    }
}

#[test]
fn smoothed_rule_requires_history_and_persistence_only_where_they_enter() {
    let legacy = evaluate_gallmeyer_hollifield_zin_taylor_rule_term_structure;
    let v = legacy(&smoothed_rule(0., 1.));
    close(v.nominal_zero_yield_bps, 10_000. * (0.018 + 1.55 * 0.025));
    close(v.nominal_term_premium_bps, 0.);
    assert!(v.endogenous_inflation_persistence.is_nan());
    let partial = legacy(&smoothed_rule(0.72, 2.));
    assert!(partial.equilibrium_nominal_short_rate.is_nan());
    assert!(partial.nominal_zero_yield_bps.is_nan());
    let g = (1. - 0.72) * 1.55;
    let risk = -0.014_f64.powi(2) * g * (1.25 + 0.5 * g) / 2.;
    close(partial.nominal_term_premium_bps, 10_000. * risk);
    assert!(
        legacy(&smoothed_rule(0.72, 5.))
            .nominal_term_premium_bps
            .is_nan()
    );
}

#[test]
fn smoothed_policy_prices_one_and_two_year_holds_with_the_lagged_rate() {
    let curve = try_evaluate_gallmeyer_hollifield_zin_taylor_rule_term_structure;
    let first = 0.72 * 0.043 + 0.28 * (0.018 + 1.55 * 0.025);
    for t in [0., 1e-10, 1.] {
        let v = curve(&smoothed_rule(0.72, t), 0.043, 0.8).unwrap();
        close(v.equilibrium_nominal_short_rate, first);
        close(v.nominal_zero_yield_bps, 10_000. * first);
        close(v.nominal_term_premium_bps, 0.);
    }
    let v = curve(&smoothed_rule(0.72, 2.), 0.043, 0.8).unwrap();
    let next = 0.72 * first + 0.28 * (0.018 + 1.55 * 0.8 * 0.025);
    let g = 0.28 * 1.55;
    let premium = -0.014_f64.powi(2) * g * (1.25 + 0.5 * g) / 2.;
    close(
        v.nominal_zero_yield_bps,
        10_000. * ((first + next) * 0.5 + premium),
    );
    close(v.nominal_term_premium_bps, 10_000. * premium);
    let fixed = curve(&smoothed_rule(1., 1e12), 1e-20, 0.8).unwrap();
    close(fixed.nominal_zero_yield_bps, 1e-16);
    close(fixed.nominal_term_premium_bps, 0.);
}

#[test]
fn smoothed_policy_rejects_bad_inputs_and_restores_the_tape() {
    let evaluate = try_evaluate_gallmeyer_hollifield_zin_taylor_rule_term_structure;
    let guard = TapeScope::guard_with_hessian();
    let [rho, t, large] =
        TapeScope::with_active(|tx| [tx.input(0.72), tx.input(5.), tx.input(1e308)]);
    let mark = TapeScope::with_active(|tx| tx.len());
    let s = smoothed_rule(rho, t);
    assert_eq!(evaluate(&s, rho, t), Err(PolicyYieldError::InvalidInput));
    assert_eq!(
        evaluate(&s, large, rho),
        Err(PolicyYieldError::NonFiniteResult)
    );
    assert_eq!(TapeScope::with_active(|tx| tx.len()), mark);
    let _ = guard.stop();
}

fn policy_spec<S: Real>(rate: S, share: S) -> BernankeReinhartSackPolicyYieldSpec<S> {
    BernankeReinhartSackPolicyYieldSpec {
        zlb_forward_guidance_horizon_years: S::from_f64(2.),
        unconstrained_natural_rate: rate,
        lsap_duration_extraction_share: share,
        bond_yield_volatility: S::from_f64(0.011),
        target_bond_maturity_years: S::from_f64(10.),
    }
}

#[test]
fn policy_without_a_term_premium_reports_only_identified_quantities() {
    let evaluate = evaluate_bernanke_reinhart_sack_monetary_policy_alternatives_yield;
    let mut spec = policy_spec(0.032, 0.);
    spec.zlb_forward_guidance_horizon_years = 0.;
    let base = evaluate(&spec);
    close(base.total_policy_yield_compression_bps, 0.);
    close(base.portfolio_balance_lsap_compression_bps, 0.);
    assert!(base.equilibrium_policy_adjusted_yield.is_nan());
    let partial = evaluate(&policy_spec(0.032, 0.24));
    close(partial.forward_guidance_signaling_compression_bps, 64.);
    assert!(partial.total_policy_yield_compression_bps.is_nan());
    let full = evaluate(&policy_spec(0.032, 1.));
    close(full.equilibrium_policy_adjusted_yield, 0.0256);
    let share = evaluate_bernanke_reinhart_sack_monetary_policy_alternatives_yield(&policy_spec(
        D::from_value(0.032),
        D::variable(0., 0),
    ));
    close(share.total_policy_yield_compression_bps.val, 64.);
    assert!(share.total_policy_yield_compression_bps.d1[0].is_nan());
}

#[test]
fn policy_hold_and_duration_supply_exhaust_their_respective_components() {
    let evaluate = try_evaluate_bernanke_reinhart_sack_monetary_policy_alternatives_yield;
    for rate in [-0.01_f64, 0., 0.032] {
        for h in [0., 2., 10., 14.] {
            let mut s = policy_spec(rate, 0.24);
            s.zlb_forward_guidance_horizon_years = h;
            let v = evaluate(&s, 0.006).unwrap();
            let base = rate.max(0.);
            let removed = base * h.min(10.) / 10.;
            close(
                v.forward_guidance_signaling_compression_bps,
                removed * 10_000.,
            );
            close(v.portfolio_balance_lsap_compression_bps, 14.4);
            close(
                v.total_policy_yield_compression_bps,
                removed * 10_000. + 14.4,
            );
            close(
                v.equilibrium_policy_adjusted_yield,
                base - removed + 0.00456,
            );
        }
    }
    let full = evaluate(&policy_spec(0., 1.), -0.006).unwrap();
    close(full.portfolio_balance_lsap_compression_bps, -60.);
    close(full.equilibrium_policy_adjusted_yield, 0.);
    let s = policy_spec(D::from_value(0.032), D::variable(0., 0));
    let v = try_evaluate_bernanke_reinhart_sack_monetary_policy_alternatives_yield(
        &s,
        D::from_value(0.006),
    )
    .unwrap();
    close(v.total_policy_yield_compression_bps.d1[0], 60.);
    close(v.equilibrium_policy_adjusted_yield.d1[0], -0.006);
}

#[test]
fn invalid_policy_or_premium_leaves_the_callers_tape_unchanged() {
    let evaluate = try_evaluate_bernanke_reinhart_sack_monetary_policy_alternatives_yield;
    let guard = TapeScope::guard_with_hessian();
    let [rate, q, tp] =
        TapeScope::with_active(|tx| [tx.input(0.03), tx.input(0.4), tx.input(1e308)]);
    let mark = TapeScope::with_active(|tx| tx.len());
    assert_eq!(
        evaluate(&policy_spec(rate, tp), q),
        Err(PolicyYieldError::InvalidInput)
    );
    assert_eq!(
        evaluate(&policy_spec(rate, q), tp),
        Err(PolicyYieldError::NonFiniteResult)
    );
    assert_eq!(TapeScope::with_active(|tx| tx.len()), mark);
    let _ = guard.stop();
    let c = D::from_value;
    let invalid = D {
        d1: [f64::NAN],
        ..c(0.)
    };
    assert_eq!(
        try_evaluate_bernanke_reinhart_sack_monetary_policy_alternatives_yield(
            &policy_spec(c(0.032), c(0.2)),
            invalid
        ),
        Err(PolicyYieldError::InvalidInput)
    );
}

#[test]
fn negative_term_premium_preserves_offsetting_policy_channels() {
    let q = 0.5_f64.next_up();
    let rate = 0.03125;
    let mut spec = policy_spec(rate, q);
    spec.zlb_forward_guidance_horizon_years = 5.;
    let v = try_evaluate_bernanke_reinhart_sack_monetary_policy_alternatives_yield(&spec, -rate)
        .unwrap();
    // Exactly half the short-rate path is removed. The baseline yield is zero.
    let change = rate * (q - 0.5);
    close(v.total_policy_yield_compression_bps, -10_000. * change);
    close(v.equilibrium_policy_adjusted_yield, change);
}

#[test]
fn hidden_factor_moves_only_the_difference_between_two_loadings() {
    let report = |h, lambda| {
        evaluate_duffee_hidden_unspanned_factor_term_premium(&DuffeeHiddenFactorTermStructureSpec {
            spanned_level_factor: -0.003,
            spanned_slope_factor: 0.01,
            hidden_risk_premium_factor: h,
            physical_expectation_loading: 0.42,
            market_price_of_risk_loading: lambda,
            maturity_years: 5.,
        })
    };
    let initial = report(0., 0.42).observed_zero_yield_bps;
    let large = report(1e200, 0.42);
    close(large.observed_zero_yield_bps, initial);
    close(large.unspanned_return_forecast_share, 1.);
    let v = report(2., 0.3);
    close(
        v.observed_zero_yield_bps - initial,
        120. * (0.3 - 0.42) * 2. * duration(0.42, 5.) / 5.,
    );
}

#[test]
fn sofr_has_no_reporting_spike_outside_the_reporting_window() {
    let v = evaluate_klingler_syrstad_sofr_repo_balance_sheet_spike(
        &KlinglerSyrstadSofrRepoSpecialnessSpikeSpec {
            ois_policy_rate_r_ois: 0.05,
            treasury_collateral_specialness_s_spec: 0.,
            dealer_treasury_inventory_congestion_q: 0.1,
            quarter_end_balance_sheet_spike_a_qe: 0.01,
            reporting_date_weight_omega_qe: 0.,
            bank_credit_sensitive_spread_s_cr: 1e-20,
            repo_rate_volatility_sigma_repo: 0.,
            tenor_years_tau: 0.,
        },
    );
    assert_eq!(v.expected_quarter_end_repo_spike_bps, 0.);
    assert_eq!(v.compounded_term_sofr_rate, 0.05);
    close(v.credit_vs_sofr_term_basis_bps, 1e-16);
}

#[test]
fn continuous_credit_spread_recovers_the_expected_promised_payoff() {
    let c = D::from_value;
    let t = 0.25;
    for p in [0., 1e-20, 0.008, 0.8, 1.] {
        let v = evaluate_eisenschmidt_tapking_interbank_liquidity_basis(
            &EisenschmidtTapkingInterbankBasisSpec {
                borrower_default_probability: D::variable(p, 0),
                lender_liquidity_shock_prob: c(0.),
                lender_refinancing_surcharge_bps: c(145.),
                central_bank_collateral_haircut: c(0.),
                money_market_tenor_years: c(t),
            },
        );
        let s = v.borrower_credit_spread_component_bps;
        close(-(-s.val * t / 1e4).exp_m1(), 0.60 * p);
        close(s.d1[0], 6_000. / (t * (1. - 0.60 * p)));
        close(s.d2[0][0], 3_600. / (t * (1. - 0.60 * p).powi(2)));
        close(v.total_unsecured_ibor_ois_basis_bps.val, s.val);
        close(v.liquidity_hoarding_basis_share.val, 0.);
    }
}

#[test]
fn interbank_shares_attribute_small_and_single_component_books_exactly() {
    let v = evaluate_filipovic_trolle_interbank_basis_decomposition(
        &FilipovicTrolleInterbankRiskConfig {
            panel_bank_default_intensity: 1e-15,
            interbank_liquidity_factor: 0.,
            panel_renewal_attenuation_rate: 0.,
            loss_given_interbank_default: 1.,
            tenor_horizon_years: 0.,
        },
    );
    close(v.total_interbank_basis_bps, 1e-11);
    assert_eq!(v.default_component_share, 1.);
    let v = evaluate_gefang_koop_potter_libor_ois_decomposition(&GefangKoopPotterLiborOisSpec {
        bank_cds_spread_bps: 0.,
        repo_gc_liquidity_spread_bps: 2.,
        liquidity_hoarding_factor: 1.,
        tenor_years: 0.25,
        credit_liquidity_interaction: 0.,
    });
    close(v.bank_credit_component_bps, 0.);
    assert_eq!(v.liquidity_stress_share, 1.);
    for credit in [0., 0.01] {
        let v =
            evaluate_schwarz_mind_the_gap_liquidity_credit_spread(&SchwarzMindTheGapSpreadSpec {
                agency_sovereign_liquidity_bps: 0.,
                interbank_order_book_spread_bps: 0.,
                bank_tier_credit_differential_bps: credit,
                tenor_years: 0.5,
                liquidity_amplification_beta: 0.8,
            });
        close(v.total_ibor_ois_spread_bps, credit * 0.7);
        close(v.liquidity_explained_share, 0.);
    }
    let v = evaluate_angelini_nobili_picillo_interbank_borrower_lender_spread(
        &AngeliniNobiliPicilloInterbankSpec {
            aggregate_risk_aversion: 0.,
            borrower_credit_weakness: 0.,
            lender_liquidity_hoarding: 0.,
            loan_tenor_years: 0.25,
            relationship_lending_discount: 0.9,
        },
    );
    close(v.total_interbank_spread_bps, 0.);
}

#[test]
fn taf_relief_is_zero_without_auction_and_does_not_consume_credit() {
    for volume in [0., 0.25, 1.] {
        let v =
            evaluate_taylor_williams_black_swan_libor_ois_basis(&TaylorWilliamsLiborOisBasisSpec {
                bank_panel_cds_spread_bps: 10.,
                libor_minus_repo_spread_bps: 10.,
                taf_auction_liquidity_ratio: volume,
                ois_expectations_dispersion_bps: 0.,
                term_maturity_years: 0.25,
            });
        let residual = 8. / (1. + volume);
        let relief = (10. * volume).min(residual);
        let total = 10. + residual - relief;
        close(v.taf_liquidity_relief_bps, relief);
        close(v.equilibrium_libor_ois_spread_bps, total);
        close(v.counterparty_credit_basis_share, 10. / total);
    }
    for q in [0., 1e-19, 0.8, 1.] {
        let v =
            evaluate_mcandrews_sarkar_wang_taf_interbank_basis(&McAndrewsSarkarWangTafBasisSpec {
                interbank_cds_spread_bps: 0.,
                funding_hoarding_intensity: 1.,
                taf_allotment_fraction: q,
                auction_participation_elasticity: 1.,
                ois_rate_volatility_bps: 0.,
            });
        close(v.taf_liquidity_relief_bps, 82. * 0.675 * (-(-q).exp_m1()));
        close(
            v.taf_liquidity_relief_bps + v.equilibrium_libor_ois_basis_bps,
            v.stressed_libor_ois_basis_bps,
        );
        assert_eq!(v.non_default_liquidity_share, 1.);
    }
}

#[test]
fn funding_quotes_keep_negative_overnight_rates_and_reconcile_trimmed_bias() {
    let v = evaluate_schrimpf_sushko_rfr_term_credit_sensitive_spread(
        &SchrimpfSushkoRfrCreditBasisSpec {
            overnight_rfr_rate: -0.005,
            bank_wholesale_funding_spread_bps: 0.,
            treasury_collateral_scarcity_bps: 0.,
            expected_policy_rate_slope_bps: 0.,
            benchmark_tenor_years: 0.25,
        },
    );
    close(v.wholesale_term_benchmark_rate_bps, -50.);
    close(v.total_credit_sensitive_rfr_basis_bps, 0.);
    for stigma in [0., 0.95] {
        let v = evaluate_gyntelberg_wooldridge_trimmed_interbank_fixing(
            &GyntelbergWooldridgeFixingBiasSpec {
                true_unsecured_funding_spread_bps: 0.7,
                contributor_quote_dispersion_bps: 90.,
                stigma_underreporting_intensity: stigma,
                tail_trimming_fraction: 0.25,
                fx_swap_implied_spread_bps: -2.,
            },
        );
        close(
            v.published_trimmed_fixing_bps + v.strategic_stigma_downward_bias_bps,
            0.7,
        );
        close(
            v.fx_swap_fixing_dislocation_bps + v.published_trimmed_fixing_bps,
            -2.,
        );
        if stigma == 0. {
            assert_eq!(v.published_trimmed_fixing_bps, 0.7);
        }
    }
}

#[test]
fn no_noise_or_short_covering_has_no_scarcity_and_repo_scaling_is_homogeneous() {
    let y =
        evaluate_hu_pan_wang_treasury_noise_illiquidity_factor(&HuPanWangYieldCurveNoiseConfig {
            rmse_fitting_deviation_bps: 0.,
            intermediary_leverage_tightness: 1.,
            seasoned_issue_age_dispersion: 0.2,
            repo_haircut_shock_bps: 0.,
            noise_beta_sensitivity: 0.,
        });
    close(y.systemic_noise_illiquidity_index_bps, 0.);
    close(y.arbitrage_capital_shadow_spread_bps, 0.);
    let repo = |d, unit| {
        evaluate_corradin_maddaloni_special_repo_scarcity_basis(&CorradinMaddaloniSpecialRepoSpec {
            general_collateral_repo_rate_bps: 340. * unit,
            central_bank_qe_holding_share: 0.25,
            dealer_short_covering_intensity: d,
            fail_to_deliver_penalty_bps: 250. * unit,
            securities_lending_fee_cap_bps: 85. * unit,
        })
    };
    close(repo(0., 1.).equilibrium_repo_specialness_bps, 0.);
    close(repo(0., 0.).equilibrium_repo_specialness_bps, 0.);
    let ordinary = repo(0.25, 1.).equilibrium_repo_specialness_bps;
    for unit in [1e-200, 1e200] {
        let v = repo(0.25, unit);
        close(v.equilibrium_repo_specialness_bps / unit, ordinary);
        close(v.implied_special_repo_rate_bps / unit, 340. - ordinary);
    }
}

#[test]
fn segmented_markets_keep_the_single_counterparty_and_no_search_limits() {
    let market = |theta, scarcity, share| {
        evaluate_bech_klee_fed_funds_bargaining_basis(&BechKleeFedFundsBargainingSpec {
            ioer_rate: 0.045,
            discount_window_rate: 0.0525,
            bank_bargaining_power: theta,
            reserve_scarcity_probability: scarcity,
            gse_lending_market_share: share,
        })
    };
    let bank = market(0.6, 0., 0.);
    close(bank.effective_fed_funds_rate, 0.045);
    close(bank.ioer_effr_corridor_wedge_bps, 0.);
    close(market(1., 0.5, 1.).effective_fed_funds_rate, 0.76 * 0.045);
    close(
        market(1., 0., 1e-20).ioer_effr_corridor_wedge_bps,
        0.24 * 0.045 * 1e-16,
    );
    let search = |intensity, window| {
        evaluate_afonso_lagos_otc_fed_funds_search_bargaining(&AfonsoLagosFedFundsSearchSpec {
            discount_window_penalty_rate: window,
            interest_on_reserves_rate: 0.04,
            otc_meeting_intensity: intensity,
            aggregate_excess_reserve_ratio: 0.,
            reserve_imbalance_dispersion: 0.25,
        })
    };
    close(search(0., 0.05).equilibrium_otc_fed_funds_rate, 0.045);
    close(search(1e-20, 0.05).expected_reallocation_efficiency, 5e-21);
    close(search(1., 0.04).corridor_window_discount_bps, 0.);
    close(search(1., 0.04).bilateral_rate_dispersion_bps, 0.);
}

#[test]
fn no_friction_no_credit_or_relationship_means_no_related_surcharge() {
    let v =
        evaluate_hamilton_daily_reserve_maintenance_fed_funds(&HamiltonDailyReserveFedFundsSpec {
            baseline_fed_funds_rate: 0.045,
            discount_window_penalty_spread: 0.,
            reserve_deficiency_z_score: 0.,
            line_of_defense_friction: 0.,
            remaining_maintenance_days: 1.,
        });
    close(v.settlement_deficiency_probability, 0.5);
    close(v.martingale_departure_wedge_bps, 0.);
    close(v.settlement_day_volatility_bps, 0.);
    close(v.equilibrium_daily_fed_funds_bps, 450.);
    let loan = |credit, rel| {
        evaluate_furfine_interbank_overnight_credit_tiering(&FurfineInterbankCreditTieringSpec {
            benchmark_overnight_rate: 0.01,
            borrower_credit_risk_ratio: credit,
            borrower_capital_buffer: 0.035,
            bilateral_relationship_intensity: rel,
            log_transaction_size_factor: 1.,
        })
    };
    close(loan(0., 0.1).net_interbank_borrowing_spread_bps, 0.);
    close(loan(0.02, 0.).relationship_monitoring_discount_bps, 0.);
    let y = loan(0.02, 1e-18);
    close(
        y.relationship_monitoring_discount_bps,
        y.unmitigated_credit_tiering_bps * 4.5e-19,
    );
}

#[test]
fn volatility_ratios_have_finite_zero_noise_limits() {
    let rate = |noise| {
        evaluate_bartolini_bertola_prati_day_to_day_monetary_policy_fed_funds(
            &BartoliniBertolaPratiFedFundsSpec {
                target_fed_funds_rate_bps: 450.,
                daily_liquidity_shock_vol_bps: noise,
                central_bank_intervention_weight: 0.35,
                days_to_settlement: 2.,
                interbank_transaction_cost_bps: 0.,
            },
        )
    };
    let y = rate(0.);
    close(y.intraday_rate_volatility_bps, 0.);
    close(y.expected_settlement_rate_bps, 450.);
    close(
        y.settlement_day_volatility_spike_ratio,
        rate(20.).settlement_day_volatility_spike_ratio,
    );
    let intra = |vol| {
        evaluate_demiralp_preslopsky_whitesell_fed_funds_intraday_regime(
            &DemiralpPreslopskyWhitesellIntradayFedFundsSpec {
                late_afternoon_flow_volatility_bps: vol,
                daylight_overdraft_fee_bps: 0.,
                settlement_day_urgency_weight: 0.3,
                morning_omo_injection_bn: 0.,
                brokered_market_share: 0.,
            },
        )
    };
    let z = intra(0.);
    close(z.late_afternoon_volatility_bps, 0.);
    close(z.morning_post_omo_volatility_bps, 0.);
    close(z.daylight_overdraft_intraday_spread_bps, 0.);
    close(
        z.intraday_volatility_amplification_ratio,
        intra(17.).intraday_volatility_amplification_ratio,
    );
}

#[test]
fn precautionary_holding_spreads_have_zero_and_abundant_reserve_limits() {
    let evaluate = |vol, stigma, reserves| {
        evaluate_ashcraft_mcandrews_skeie_precautionary_reserves_interbank(
            &AshcraftMcAndrewsSkeiePrecautionaryReservesSpec {
                payment_shock_volatility_bn: vol,
                interbank_credit_reluctance: 0.5,
                discount_window_stigma_bps: stigma,
                aggregate_excess_reserves_bn: reserves,
                morning_hoarding_weight: 0.25,
            },
        )
    };
    for v in [evaluate(0., 100., 0.), evaluate(5., 0., 100.)] {
        close(v.precautionary_reserve_demand_bn, 0.);
        close(v.intraday_fed_funds_volatility_bps, 0.);
    }
    let y = evaluate(1., 100., 1e20);
    close(
        y.morning_precautionary_spread_bps,
        12.5 * y.precautionary_reserve_demand_bn / 1e20,
    );
    let rare = evaluate(2., 1e200, 0.);
    close(rare.morning_precautionary_spread_bps, 1.25e199);
    close(
        rare.intraday_fed_funds_volatility_bps,
        1.15 * 1.25e199_f64.hypot(0.45 * 0.75e200),
    );
}

#[test]
fn deterministic_corridor_and_discount_window_tail_retain_deficiency_limits() {
    for (r, p) in [(-0.0001, 1.), (0., 0.5), (0.0001, 0.)] {
        let y = corridor(r, 0., 50., 0.);
        close(y.reserve_deficiency_probability, p);
        if r == 0. {
            assert_eq!(y.marginal_reserve_liquidity_slope_bps, f64::INFINITY);
        } else {
            close(y.marginal_reserve_liquidity_slope_bps, 0.);
        }
    }
    let v = evaluate_clouse_dow_discount_window_stigma_fixed_cost_fed_funds(
        &ClouseDowDiscountWindowStigmaSpec {
            discount_window_rate_bps: 450.,
            discount_window_stigma_bps: 2.,
            reserve_deficiency_ratio: 0.06,
            reserve_shock_volatility: 0.01,
            overdraft_penalty_rate_bps: 455.,
        },
    );
    // Below the rounding threshold of the all-in rate, with z = -9.
    let probability = 1.128_588_405_953_842_5e-19;
    close(
        v.spread_over_discount_rate_bps,
        2. * probability + 1.25 * (-10.2_f64).norm_cdf(),
    );
}

#[test]
fn reserve_slope_resolves_near_balance_and_large_rate_units_in_the_tail() {
    let v = corridor(D::variable(1e-18, 0), 1., 0., 6.);
    // erf(x/sqrt(2)) ~ sqrt(2/pi) x.
    let slope = 24e-18 / std::f64::consts::PI;
    close(v.marginal_reserve_liquidity_slope_bps.val, slope);
    close(-v.equilibrium_overnight_rate_bps.d1[0], slope);
    let v = corridor(D::variable(40., 0), 1., 1e175, 0.);
    // 160-digit normal tail scaled before converting the result to binary64.
    close(
        v.floor_to_overnight_spread_bps.val,
        3.655_893_540_915_029_3e-175,
    );
    close(
        v.marginal_reserve_liquidity_slope_bps.val,
        1.463_270_250_838_303_1e-173,
    );
    close(
        -v.equilibrium_overnight_rate_bps.d1[0],
        v.marginal_reserve_liquidity_slope_bps.val,
    );
    close(
        v.equilibrium_overnight_rate_bps.d2[0][0],
        v.marginal_reserve_liquidity_slope_bps.val * 40.,
    );
}

#[test]
fn local_swap_converts_both_legs_and_preserves_a_small_fx_covariance() {
    let c = D::from_value;
    let build = |scale, vol| {
        evaluate_adb_rbi_ndirs_and_asset_swap_basis(&AdbRbiNdirsAssetSwapSpec {
            payment_tenors: vec![c(1.), c(2.)],
            onshore_forward_rates: vec![c(0.03), c(0.032)],
            usd_ois_discount_factors: vec![c(scale), c(0.95 * scale)],
            local_rate_vol: D::variable(vol, 0),
            ndf_fx_vol: c(0.2),
            rate_fx_corr: c(0.2),
            sovereign_bond_yield: c(0.05),
            usd_sofr_yield: c(0.03),
            ndf_ccs_basis_spread: c(0.005),
            withholding_tax_rate: c(0.1),
        })
    };
    let onshore = (0.03 + 0.95 * 0.032) / 1.95;
    for scale in [1., 1e-30, 1e-300] {
        let v = build(scale, 0.);
        close(v.onshore_par_irs_rate.val, onshore);
        close(v.offshore_par_ndirs_rate.val, onshore);
        close(v.ndirs_quanto_convexity_bps.val, 0.);
        close(
            v.offshore_par_ndirs_rate.d1[0],
            -0.04 * (0.03 + 1.90 * 0.032) / 1.95,
        );
        close(
            v.offshore_par_ndirs_rate.d2[0][0],
            0.04 * 0.04 * (0.03 + 3.8 * 0.032) / 1.95,
        );
        let w = build(scale, 0.10);
        // Divide each converted floating cashflow by the expected conversion
        // of a unit fixed cashflow under the same payment measure.
        let rate = |forward: f64, t: f64| {
            let var_fx = 0.2 * 0.2 * t;
            let e_inverse = var_fx.exp();
            let e_float = forward * (var_fx - 0.2 * 0.1 * 0.2 * t).exp();
            e_float / e_inverse
        };
        // The swap pays the converted fixed rate and receives SOFR plus basis.
        let hedge = (rate(0.03, 1.) + 0.95 * rate(0.032, 2.)) / 1.95;
        close(w.offshore_par_ndirs_rate.val, hedge);
        close(w.fx_hedged_usd_asset_swap_yield.val, 0.045 - hedge + 0.035);
        close(
            w.usd_asset_swap_pickup_bps.val,
            (0.045 - hedge + 0.005) * 1e4,
        );
        close(
            w.usd_asset_swap_pickup_bps.d1[0],
            400. * (rate(0.03, 1.) + 1.90 * rate(0.032, 2.)) / 1.95,
        );
        close(
            build(scale, 1e-20).ndirs_quanto_convexity_bps.val,
            v.offshore_par_ndirs_rate.d1[0] * 1e-16,
        );
    }
}

fn fra_spec() -> BianchettiMercurioMultiCurveFraQuantoSpec<f64> {
    BianchettiMercurioMultiCurveFraQuantoSpec {
        ois_forward_rate_f_d: 0.04,
        ibor_funding_spread_s0: 0.0045,
        fixed_fra_rate_k: 0.04,
        ois_forward_volatility_sigma_d: 0.22,
        spread_volatility_sigma_s: 0.35,
        ois_spread_correlation_rho: -0.25,
        fixing_time_years_t1: 1.5,
        accrual_fraction_tau: 0.5,
    }
}

#[test]
fn upfront_fra_has_no_quanto_adjustment_for_immediate_or_single_curve_fixing() {
    for s in [
        BianchettiMercurioMultiCurveFraQuantoSpec {
            fixing_time_years_t1: 0.,
            ..fra_spec()
        },
        BianchettiMercurioMultiCurveFraQuantoSpec {
            ibor_funding_spread_s0: 0.,
            fixed_fra_rate_k: 0.03,
            ..fra_spec()
        },
        BianchettiMercurioMultiCurveFraQuantoSpec {
            ois_forward_rate_f_d: -0.01,
            ois_forward_volatility_sigma_d: 0.,
            spread_volatility_sigma_s: 0.,
            ..fra_spec()
        },
    ] {
        let v = evaluate_bianchetti_mercurio_multi_curve_fra_quanto_convexity(&s);
        let l = s.ois_forward_rate_f_d + s.ibor_funding_spread_s0;
        let t = s.accrual_fraction_tau;
        let df = (-s.ois_forward_rate_f_d * s.fixing_time_years_t1).exp();
        close(v.adjusted_par_fra_rate, l);
        close(v.multi_curve_quanto_convexity_adjustment, 0.);
        close(
            v.multi_curve_payer_fra_pv,
            df * t * (l - s.fixed_fra_rate_k) / (1. + t * l),
        );
    }
}

#[test]
fn joint_fra_covariance_matches_a_symmetric_two_factor_price_expansion() {
    let s = fra_spec();
    let v = evaluate_bianchetti_mercurio_multi_curve_fra_quanto_convexity(&s);
    let tau = s.accrual_fraction_tau;
    let fixing = s.fixing_time_years_t1;
    let d = s.ois_forward_rate_f_d;
    let spread = s.ibor_funding_spread_s0;
    let rho = s.ois_spread_correlation_rho;
    let projected = |h: f64| {
        let mut weighted = 0.;
        let mut weight = 0.;
        let mut pv = 0.;
        for x in [-1., 1.] {
            for y in [-1., 1.] {
                let f = d * (1. + s.ois_forward_volatility_sigma_d * fixing.sqrt() * h * x);
                let z = rho * x + (1. - rho * rho).sqrt() * y;
                let l = f + spread * (1. + s.spread_volatility_sigma_s * fixing.sqrt() * h * z);
                let w = (1. + f * tau) / (1. + l * tau);
                weighted += w * l;
                weight += w;
                pv += w * tau * (l - s.fixed_fra_rate_k);
            }
        }
        (
            weighted / weight,
            (-d * fixing).exp() * pv / (4. * (1. + d * tau)),
        )
    };
    let (a, b) = projected(0.);
    let (c, e) = projected(0.25);
    let (f, g) = projected(0.125);
    let quadratic =
        |v0: f64, v1: f64, v2: f64| v0 + (16. * (v2 - v0) - (v1 - v0)) / (3. * 0.25 * 0.25);
    assert!((v.adjusted_par_fra_rate - quadratic(a, c, f)).abs() < 2e-14);
    let payer_delta =
        (-d * fixing).exp() * tau * (1. + tau * s.fixed_fra_rate_k) / (1. + tau * a).powi(2);
    let second_order_pv = b - payer_delta * v.multi_curve_quanto_convexity_adjustment;
    assert!((second_order_pv - quadratic(b, e, g)).abs() < 2e-14);
    close(
        v.multi_curve_payer_fra_pv,
        (-d * fixing).exp() * tau * (v.adjusted_par_fra_rate - s.fixed_fra_rate_k)
            / (1. + tau * v.adjusted_par_fra_rate),
    );
    let at_par = evaluate_bianchetti_mercurio_multi_curve_fra_quanto_convexity(
        &BianchettiMercurioMultiCurveFraQuantoSpec {
            fixed_fra_rate_k: v.adjusted_par_fra_rate,
            ..s
        },
    );
    assert_eq!(at_par.multi_curve_payer_fra_pv, 0.);
}

#[test]
fn central_tendency_retains_slow_anchor_and_fast_transient_risk() {
    let c = D::from_value;
    let at = |x, y| {
        evaluate_balduzzi_das_foresi_sundaram_central_tendency_yield(
            &BalduzziDasForesiSundaramCentralTendencySpec {
                short_rate: c(0.),
                central_tendency_theta: c(0.),
                short_rate_variance: c(0.),
                short_rate_mean_reversion: D::variable(x, 0),
                central_tendency_mean_reversion: c(y),
                maturity_years: c(1.),
            },
        )
    };
    let y = at(1e-18, 1e-18).model_zero_yield_bps;
    // The anchor starts at x*y/6 - x*y*(x+y)/24.
    close(y.val, 7.5e-35);
    close(y.d1[0], 7.5e-17);
    close(y.d2[0][0], -3.75e-17);
    close(at(2., 0.).model_zero_yield_bps.val, 0.);
    // At coincident speeds the x derivative comes solely from the
    // endpoint exponential, with moments 1/2 and 1/3.
    let target = at(100., 100.).central_tendency_loading;
    close(target.d1[0], (-100_f64).exp() / 2.);
    close(target.d2[0][0], -(-100_f64).exp() / 3.);
}

#[test]
fn short_atm_fra_preserves_the_full_covariance_correction_in_cash() {
    let s = BianchettiMercurioMultiCurveFraQuantoSpec {
        ois_forward_rate_f_d: 0.,
        ibor_funding_spread_s0: 0.04,
        fixed_fra_rate_k: 0.04,
        fixing_time_years_t1: 0.25,
        accrual_fraction_tau: 1e-4,
        ..fra_spec()
    };
    let v = evaluate_bianchetti_mercurio_multi_curve_fra_quanto_convexity(&s);
    let tau = s.accrual_fraction_tau;
    let adjustment = tau * 0.25 * (0.04_f64 * 0.35).powi(2) / (1. + tau * 0.04);
    close(
        v.multi_curve_payer_fra_pv,
        -tau * adjustment / (1. + tau * (0.04 - adjustment)),
    );
}

#[test]
fn matched_local_bond_and_swap_earn_only_usd_cash_plus_basis() {
    let c = D::from_value;
    for quote in [0., 1e-20, -0.0025] {
        let basis = Dual2::variable(quote, 0);
        let local = Dual2::variable(0.06, 0);
        let r = evaluate_adb_rbi_ndirs_and_asset_swap_basis(&AdbRbiNdirsAssetSwapSpec {
            payment_tenors: vec![c(1.)],
            onshore_forward_rates: vec![local],
            usd_ois_discount_factors: vec![c(1. / 1.02)],
            local_rate_vol: c(0.),
            ndf_fx_vol: c(0.),
            rate_fx_corr: c(0.),
            sovereign_bond_yield: local,
            usd_sofr_yield: c(0.02),
            ndf_ccs_basis_spread: basis,
            withholding_tax_rate: c(0.),
        });
        close(r.fx_hedged_usd_asset_swap_yield.val, 0.02 + quote);
        assert_eq!(r.usd_asset_swap_pickup_bps.val, quote * 1e4);
        close(r.usd_asset_swap_pickup_bps.d1[0], 1e4);
    }
}

#[test]
fn gaussian_spread_convexity_integrates_every_rate_shock_to_payment() {
    let c = D::from_value;
    for (t, k) in [(1., 0.), (5., 0.), (5., 0.45), (30., 0.01)] {
        let r = evaluate_kijima_tanaka_linear_basis_multi_curve_swap(&KijimaTanakaMultiCurveSpec {
            initial_ibor_ois_spread: c(0.0025),
            long_run_ibor_ois_spread: c(0.0038),
            spread_mean_reversion: c(k),
            ois_volatility: c(0.009),
            spread_volatility: D::variable(0.0045, 0),
            rate_spread_correlation: c(-0.4),
            swap_maturity_years: c(t),
        });
        // Discount by exp(−∫r) and accrue the spread as exp(∫s).
        let var = average(|u| 0.5 * 0.0045f64.powi(2) * duration(k, u * t).powi(2)) * 1e4;
        let cross =
            average(|u| 0.4 * 0.009 * 0.0045 * duration(k, u * t) * duration(k * 0.5, u * t)) * 1e4;
        close(r.spread_variance_convexity_bps.val, var);
        close(r.cross_curve_convexity_bps.val, cross);
        let par = r.multi_curve_basis_swap_spread_bps;
        close(par.val, r.expected_average_spread_bps.val + var + cross);
        close(par.d1[0], (2. * var + cross) / 0.0045);
        close(par.d2[0][0], 2. * var / 0.0045f64.powi(2));
    }
}

#[test]
fn zero_maturity_bootstrap_returns_the_instantaneous_levels_and_slopes() {
    let c = D::from_value;
    let r = evaluate_ametrano_bianchetti_dual_curve_tenor_basis_swap_bootstrap(
        &AmetranoBianchettiTenorBasisSpec {
            ois_discount_rate_r_ois: c(0.04),
            ois_slope_theta_ois: c(0.02),
            ibor_3m_spread_over_ois_s3: c(0.002),
            tenor_basis_3m_vs_6m_spread_b36: c(0.001),
            tenor_basis_term_steepening_gamma: c(0.001),
            compounding_convexity_vol_sigma3: c(0.01),
            swap_maturity_years_t: D::variable(0., 0),
        },
    );
    close(r.terminal_6m_pseudo_discount_factor.val, 1.);
    close(r.terminal_6m_pseudo_discount_factor.d1[0], -0.043);
    close(r.ois_discounted_3m_par_swap_rate.val, 0.042);
    close(r.bootstrapped_6m_ibor_par_swap_rate.val, 0.043);
    // Four payment dates have mean 5T/8. The first subperiod earns (r+s)T/8.
    close(
        r.implied_6m_over_3m_swap_spread.d1[0],
        0.001 * 5. / 8. + 0.002 * 0.042 / 16.,
    );
    close(
        r.ois_discounted_3m_par_swap_rate.d1[0],
        0.02 + 0.04 * 0.04 / 8. + 0.002 * 0.04 / 16.,
    );
}

#[test]
fn nearly_offsetting_quadratic_states_preserve_the_residual_and_its_risk() {
    let c = D::from_value;
    let evaluate = |x, y, credit, liquidity, interaction| {
        evaluate_dubecq_monfort_renne_roussellet_quadratic_interbank_basis(
            &DubecqMonfortQuadraticBasisSpec {
                credit_latent_state: x,
                liquidity_latent_state: c(y),
                cross_quadratic_interaction: c(interaction),
                credit_mean_reversion: credit,
                liquidity_mean_reversion: c(liquidity),
                credit_state_vol: c(0.),
                liquidity_state_vol: c(0.),
                tenor_years: c(1.),
            },
        )
    };
    for k in [0., 1.5, 50.] {
        for gap in [0., 1e-10, 1e-8] {
            let x = 0.1;
            let y = -x + gap;
            let r = evaluate(D::variable(x, 0), y, c(k), k, 2.);
            // With ψ=2 and equal speeds the instantaneous spread is a perfect square.
            let a = duration(k * 2., 1.) * 1e4;
            let total = r.term_ibor_ois_spread_bps;
            close(total.val, a * (x + y).powi(2));
            close(total.d1[0], 2. * a * (x + y));
            close(total.d2[0][0], 2. * a);
            if gap == 0. {
                assert_eq!(r.non_default_liquidity_share.val, 0.);
            }
        }
    }
    // At opposite states integrate the difference of the two decays.
    for k in [0.3, 0.5, 0.5 + 1e-9, 0.7] {
        let r = evaluate(c(0.1), -0.1, D::variable(k, 0), 0.5, 2.);
        let total = r.term_ibor_ois_spread_bps;
        let weight = |u: f64| 100. * (-u).exp();
        let diff = |u: f64| (-(k - 0.5) * u).exp_m1();
        close(total.val, average(|u| weight(u) * diff(u).powi(2)));
        close(
            total.d1[0],
            average(|u| -2. * u * weight(u) * (1. + diff(u)) * diff(u)),
        );
        close(
            total.d2[0][0],
            average(|u| 2. * u * u * weight(u) * (1. + diff(u)) * (1. + 2. * diff(u))),
        );
    }
    // At fast decay the omitted tail past one year is below exp(−100).
    for k in [50., 1e5, 1e8] {
        let x = k + 0.5;
        let r = evaluate(c(0.1), -0.1, D::variable(x, 0), k, 2.);
        let expected = 100. * (x - k).powi(2) / (2. * x * k * (x + k));
        close(r.term_ibor_ois_spread_bps.val, expected);
        close(
            r.term_ibor_ois_spread_bps.d1[0],
            expected * (2. / (x - k) - 1. / x - 1. / (x + k)),
        );
    }
    let r = evaluate(c(0.1), -0.1, c(0.5), 0.5, 2.01);
    assert!(r.term_ibor_ois_spread_bps.val.is_nan() && r.non_default_liquidity_share.val.is_nan());
}

#[test]
fn unavailable_denominators_cannot_be_replaced_by_an_assumed_tenor_or_balance() {
    let r = evaluate_eisenschmidt_tapking_interbank_liquidity_basis(
        &EisenschmidtTapkingInterbankBasisSpec {
            borrower_default_probability: 0.1,
            lender_liquidity_shock_prob: 0.,
            lender_refinancing_surcharge_bps: 100.,
            central_bank_collateral_haircut: 0.,
            money_market_tenor_years: 0.,
        },
    );
    assert!(r.total_unsecured_ibor_ois_basis_bps.is_nan());
    let r = evaluate_carpenter_demiralp_liquidity_effect_reserve_balances(
        &CarpenterDemiralpLiquidityEffectSpec {
            target_fed_funds_rate_bps: 450.,
            unanticipated_reserve_shock: -2.,
            baseline_reserve_balance: 0.,
            maintenance_period_day_weight: 1.,
            large_bank_clearing_share: 0.5,
        },
    );
    assert!(r.realized_fed_funds_rate_bps.is_nan());
    let r = evaluate_bartolini_bertola_prati_day_to_day_monetary_policy_fed_funds(
        &BartoliniBertolaPratiFedFundsSpec {
            target_fed_funds_rate_bps: 450.,
            daily_liquidity_shock_vol_bps: 18.,
            central_bank_intervention_weight: 0.7,
            days_to_settlement: -1.,
            interbank_transaction_cost_bps: 3.5,
        },
    );
    assert!(r.expected_settlement_rate_bps.is_nan());
    let r =
        evaluate_furfine_interbank_overnight_credit_tiering(&FurfineInterbankCreditTieringSpec {
            benchmark_overnight_rate: 0.04,
            borrower_credit_risk_ratio: 0.02,
            borrower_capital_buffer: f64::NAN,
            bilateral_relationship_intensity: 0.65,
            log_transaction_size_factor: 1.2,
        });
    assert!(r.net_interbank_borrowing_spread_bps.is_nan());
    let r =
        evaluate_hamilton_daily_reserve_maintenance_fed_funds(&HamiltonDailyReserveFedFundsSpec {
            baseline_fed_funds_rate: 0.04,
            discount_window_penalty_spread: 0.01,
            reserve_deficiency_z_score: 0.2,
            line_of_defense_friction: 0.001,
            remaining_maintenance_days: 0.,
        });
    assert!(r.equilibrium_daily_fed_funds_bps.is_nan());
}

#[test]
fn empty_local_swap_and_invalid_repo_capital_leave_only_independent_fields() {
    let r = evaluate_adb_rbi_ndirs_and_asset_swap_basis(&AdbRbiNdirsAssetSwapSpec {
        payment_tenors: vec![],
        onshore_forward_rates: vec![],
        usd_ois_discount_factors: vec![],
        local_rate_vol: 0.,
        ndf_fx_vol: 0.,
        rate_fx_corr: 0.,
        sovereign_bond_yield: 0.06,
        usd_sofr_yield: 0.02,
        ndf_ccs_basis_spread: 0.,
        withholding_tax_rate: 0.,
    });
    close(r.after_tax_sovereign_yield, 0.06);
    assert!(r.offshore_par_ndirs_rate.is_nan() && r.usd_asset_swap_pickup_bps.is_nan());
    let r = evaluate_tuckman_repo_specialness_and_oftr_basis(&TuckmanRepoSpecialnessBasisSpec {
        otr_dirty_price: -1.,
        otr_yield: 0.04,
        oftr_yield: 0.043,
        modified_duration: 7.5,
        gc_repo_rate: 0.05,
        special_repo_rate: 0.035,
        specialness_horizon_years: 0.25,
        repo_haircut_fraction: -0.01,
        equity_funding_rate: 0.06,
    });
    close(r.repo_specialness_spread_bps, 150.);
    assert!(r.repo_specialness_pv_per_100.is_nan() && r.haircut_funded_levered_roe.is_nan());
}
