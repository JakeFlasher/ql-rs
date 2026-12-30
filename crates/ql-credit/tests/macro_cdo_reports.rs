use ql_ad::{Dual, Real, TapeScope, TapeVar};
use ql_credit::*;

fn close(x: f64, expected: f64, tol: f64) {
    assert!((x - expected).abs() <= tol, "{x:?} vs {expected:?}");
}

fn barriers<T: Real>(
    sigma: T,
    lambda: T,
    m: T,
    t: T,
    theta: T,
) -> GieseckeIncompleteInformationCorrelatedDefaultCdoReport<T> {
    evaluate_giesecke_incomplete_information_correlated_default_cdo(
        &GieseckeIncompleteInformationCorrelatedDefaultCdoConfig {
            asset_volatility: sigma,
            random_barrier_rate_lambda: lambda,
            observed_running_min_drawdown: m,
            barrier_frailty_clayton_theta: theta,
            horizon_years: t,
        },
    )
}

#[test]
fn the_observed_low_conditions_the_barrier_distribution() {
    // Independent integration of 2 phi(z+u) (1-exp(-lambda sigma sqrt(T) u))
    // over positive u with z=-m/(sigma sqrt(T)).
    let c = Dual::<3>::from_value;
    let x = Dual::<3>::variable;
    let r = barriers(x(0.25, 0), x(2., 1), x(-0.1, 2), c(5.), c(0.));
    let p = r.conditional_marginal_default_prob;
    close(p.val, 0.4138392312349604, 1e-14);
    close(p.d[0], 1.2906684413880578, 5e-14);
    close(p.d[1], 0.11691471259825113, 5e-14);
    close(p.d[2], 0.8883768515051216, 5e-14);
    close(
        r.short_maturity_incomplete_info_spread_bps.val,
        1068.3223552073036,
        1e-10,
    );
    assert_eq!(r.bayesian_barrier_contagion_multiplier.val, 1.);
    let r = barriers(0.25, 2., -0.1, 5., 1.5);
    assert_eq!(r.bayesian_barrier_contagion_multiplier, 2.5);
    close(r.conditional_marginal_default_prob, p.val, 1e-15);
    for (point, u) in r.tranche_profile.iter().zip([0.03, 0.07, 0.15, 0.30]) {
        assert_eq!(point.detachment_point, u);
        assert!(point.incomplete_info_expected_loss.is_nan());
        assert!(point.complete_info_benchmark_loss.is_nan());
    }
}

#[test]
fn hidden_barrier_keeps_rare_defaults_and_rare_survival() {
    let r = barriers(0.25, 1e-18, -0.1, 5., 0.);
    close(
        r.conditional_marginal_default_prob / 3.531485555701056e-19,
        1.,
        2e-14,
    );
    let r = barriers(0.1, 1e-13, -1., 1., 0.4);
    close(
        r.conditional_marginal_default_prob / 1.4949120509178643e-38,
        1.,
        2e-14,
    );
    let r = barriers(1., 1e20, 0., 1., 0.);
    assert_eq!(r.conditional_marginal_default_prob, 1.);
    close(
        r.short_maturity_incomplete_info_spread_bps,
        -10000. * (std::f64::consts::FRAC_2_PI.sqrt() / 1e20).ln(),
        1e-9,
    );
    assert_eq!(
        barriers(0., 2., -0.1, 1., 0.).conditional_marginal_default_prob,
        0.
    );
    let immediate = barriers(0.3, 1., -0.1, 0., 0.);
    assert_eq!(immediate.conditional_marginal_default_prob, 0.);
    assert!(immediate.short_maturity_incomplete_info_spread_bps.is_nan());
}

#[test]
fn invalid_barrier_or_active_lane_leaves_no_tape_work() {
    let mut m = Dual::<1>::from_value(-0.2);
    m.d[0] = f64::NAN;
    let c = Dual::<1>::from_value;
    assert!(
        barriers(c(0.25), c(1.), m, c(1.), c(0.))
            .conditional_marginal_default_prob
            .val
            .is_nan()
    );
    let _guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(0.25));
    let c = TapeVar::from_f64;
    let n = TapeScope::with_active(|t| t.len());
    assert!(
        barriers(x, c(1.), c(0.1), c(1.), c(0.))
            .conditional_marginal_default_prob
            .val()
            .is_nan()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), n);
}

#[test]
fn physical_regime_mixture_cannot_identify_a_risk_neutral_spread() {
    let report = |lo, hi, lgd| {
        evaluate_giesecke_longstaff_schaefer_strebulaev_default_regime(
            &GieseckeLongstaffSchaeferStrebulaevDefaultSpec {
                low_regime_hazard_rate_lambda_l: lo,
                high_regime_hazard_rate_lambda_h: hi,
                equity_market_volatility_sigma_eq: 0.,
                trailing_equity_return_r_eq: 0.,
                real_gdp_growth_rate_g: 0.,
                loss_given_default_lgd: lgd,
            },
        )
    };
    let r = report(0., 0., 0.6);
    assert_eq!(r.physical_regime_default_intensity, 0.);
    assert_eq!(r.actuarial_expected_loss_bps, 0.);
    let r = report(0.012, 0.012, 1.);
    close(
        r.high_default_regime_probability,
        1. / (1. + 1.85_f64.exp()),
        1e-15,
    );
    close(r.actuarial_expected_loss_bps, 120., 1e-13);
    assert!(r.secular_regime_credit_spread_bps.is_nan());
}

fn option_inputs() -> CremersDriessenMaenhoutOptionCreditSpec<f64> {
    CremersDriessenMaenhoutOptionCreditSpec {
        atm_implied_volatility: 0.29,
        otm_put_volatility_skew: 0.07,
        market_implied_volatility: 0.18,
        market_put_skew: 0.05,
        firm_leverage: 0.42,
        jump_risk_premium_multiplier: 2.2,
    }
}

#[test]
fn two_option_quotes_do_not_identify_a_credit_spread() {
    let r = evaluate_cremers_driessen_maenhout_option_skew_credit_spread(&option_inputs());
    assert!(r.diffusive_credit_spread_bps.is_nan());
    assert!(r.jump_skew_credit_spread_bps.is_nan());
    assert!(r.total_option_implied_spread_bps.is_nan());
    assert!(r.systematic_jump_premium_share.is_nan());
}

fn pool(p: f64, rho: f64, n: f64) -> FingerCreditMetricsGranularityCdoSpec<f64> {
    FingerCreditMetricsGranularityCdoSpec {
        obligor_default_probability: p,
        asset_factor_correlation: rho,
        effective_obligor_count: n,
        senior_tranche_attachment: 0.03,
        loss_given_default: 0.60,
    }
}

#[test]
fn finger_reports_variance_without_an_unspecified_fee_leg() {
    let r = evaluate_finger_one_factor_creditmetrics_cdo_granularity(&pool(0.2, 0., 125.));
    close(
        r.finite_pool_granularity_variance,
        0.36 * 0.2 * 0.8 / 125.,
        1e-17,
    );
    assert!(r.infinite_pool_senior_spread_bps.is_nan());
    assert!(r.granularity_adjusted_senior_spread_bps.is_nan());
}

#[test]
fn observed_put_volatility_difference_and_finite_pool_risk_keep_their_units() {
    close(
        option_inputs().firm_minus_market_put_volatility(),
        0.13,
        1e-16,
    );
    for p in [0_f64, 0.2, 0.5, 1.] {
        let single = 0.60 * (p * (1. - p)).sqrt();
        close(
            pool(p, 0., 125.).finite_pool_loss_std(),
            single / 125_f64.sqrt(),
            1e-15,
        );
        close(pool(p, 1., 125.).finite_pool_loss_std(), single, 1e-15);
        close(pool(p, 0.6, 1.).finite_pool_loss_std(), single, 1e-15);
    }
}
fn super_senior<T: Real>(
    idio: T,
    macro_rate: T,
    p: T,
    a: f64,
    d: f64,
    r: f64,
) -> CollinDufresneGoldsteinYangSuperSeniorCdoAnalytics<T> {
    let c = T::from_f64;
    evaluate_collin_dufresne_goldstein_yang_super_senior_cdo(
        &CollinDufresneGoldsteinYangSuperSeniorCdoSpec {
            idiosyncratic_hazard_rate_lambda_i: idio,
            catastrophic_macro_jump_intensity_lambda_m: macro_rate,
            macro_crisis_conditional_default_prob_p_m: p,
            loss_given_default_lgd: c(0.6),
            super_senior_attachment_a: c(a),
            super_senior_detachment_d: c(d),
            risk_free_rate_r: c(r),
            maturity_years_t: c(5.),
        },
    )
}

#[test]
fn catastrophe_and_idiosyncratic_limits_price_actual_cashflows() {
    let base = super_senior(0., 0., 0., 0.15, 0.30, 0.);
    assert_eq!(base.conditional_catastrophic_portfolio_loss, 0.);
    assert_eq!(base.super_senior_tranche_par_spread_bps, 0.);
    assert_eq!(base.super_senior_risky_annuity, 5.);
    // Even when the default probability rounds to one, losses stop at LGD.
    let senior = super_senior(8., 0.02, 0.5, 0.60, 0.75, 0.);
    assert_eq!(senior.super_senior_risky_annuity, 5.);
    assert_eq!(senior.super_senior_tranche_par_spread_bps, 0.);
    for r in [-0.01, 0., 0.03] {
        let q = super_senior(0., 0.02, 1., 0.15, 0.30, r);
        let unit = -(-(r + 0.02_f64) * 5.).exp_m1() / (r + 0.02);
        close(q.super_senior_risky_annuity, unit, 1e-14);
        close(q.super_senior_tranche_par_spread_bps, 200., 2e-12);
        let q = super_senior(0.02, 0., 0., 0., 0.60, r);
        close(q.super_senior_risky_annuity, unit, 1e-14);
        close(q.super_senior_tranche_par_spread_bps, 200., 2e-12);
    }
    let partial = super_senior(0., 0.02, 0.375, 0.15, 0.30, 0.);
    let loss = 0.5 * -(-0.1_f64).exp_m1();
    let annuity = 0.5 * 5. + loss / 0.02;
    close(
        partial.super_senior_conditional_tranche_loss_fraction,
        0.5,
        2e-15,
    );
    close(partial.super_senior_risky_annuity, annuity, 1e-14);
    close(
        partial.super_senior_tranche_par_spread_bps,
        10000. * loss / annuity,
        1e-12,
    );
}

#[test]
fn actuarial_hazard_zero_cannot_generate_cds_cashflows() {
    let price = |hazard, lgd| {
        evaluate_berndt_duffie_credit_risk_premium_ratio(&BerndtDuffieCreditRiskPremiumSpec {
            moodys_kmv_physical_edf_intensity: hazard,
            physical_loss_given_default_lgd: lgd,
            risk_neutral_lgd_markup_xi: 1.,
            macro_cycle_distress_z: 0.,
            default_event_jump_risk_aversion_gamma: 0.,
            cds_maturity_years_t: 5.,
        })
    };
    let r = price(0., 0.60);
    assert_eq!(r.risk_neutral_default_intensity, 0.);
    assert_eq!(r.actuarial_expected_loss_spread_bps, 0.);
    assert_eq!(r.credit_risk_premium_wedge_bps, 0.);
    assert_eq!(price(0.01, 0.).par_cds_spread_bps, 0.);
    let r = price(0.01, 0.6);
    close(r.par_cds_spread_bps, 72., 1e-13);
    close(r.credit_risk_premium_wedge_bps, 12., 1e-13);
}

#[test]
fn zero_habit_and_boundary_shift_preserve_physical_yields_in_both_tails() {
    let report = |dd, lgd| {
        evaluate_chen_collin_dufresne_goldstein_habit_credit_puzzle(
            &ChenCollinDufresneGoldsteinHabitCreditSpec {
                physical_distance_to_default: dd,
                asset_consumption_correlation: 0.,
                habit_sharpe_ratio: 0.,
                countercyclical_boundary_shift: 0.,
                loss_given_default: lgd,
                horizon_years: 0.25,
            },
        )
    };
    for dd in [-2., 0., 2., 10.] {
        let r = report(dd, 0.6);
        let expected = -40000. * (-0.6 * ql_math::norm_cdf(-dd)).ln_1p();
        close(r.physical_credit_spread_bps / expected, 1., 2e-14);
        assert_eq!(r.spread_puzzle_multiplier, 1.);
    }
    let deep = report(-12., 1.);
    close(
        deep.habit_risk_neutral_spread_bps,
        -40000. * ql_math::norm_cdf(-12_f64).ln(),
        1e-8,
    );
    let zero = report(2., 0.);
    assert_eq!(zero.physical_credit_spread_bps, 0.);
    assert!(zero.spread_puzzle_multiplier.is_nan());
}

#[test]
fn state_prices_respect_zero_loss_and_neutral_crash_weights() {
    let price = |el, m| {
        evaluate_coval_jurek_stafford_economic_catastrophe_tranche(
            &CovalJurekStaffordCatastropheTrancheSpec {
                physical_expected_loss_bps: el,
                asset_pool_correlation: 0.3,
                crash_state_price_multiplier: m,
                index_put_skew_wedge: 0.08,
                tranche_attachment_point: 0.065,
            },
        )
    };
    assert_eq!(price(0., 4.4).catastrophe_tranche_fair_spread_bps, 0.);
    assert_eq!(price(26., 1.).catastrophe_systematic_wedge_bps, 0.);
    let q = price(26., 4.4);
    close(q.catastrophe_tranche_fair_spread_bps, 114.4, 1e-13);
    close(q.catastrophe_systematic_wedge_bps, 88.4, 1e-13);
    assert_eq!(q.risk_neutral_to_physical_loss_multiple, 4.4);
}

fn structure<T: Real>(
    x: T,
    vol: T,
    h: f64,
    l: f64,
    a: f64,
    b: f64,
) -> HackbarthMiaoMorellecRegimeCreditAnalytics<T> {
    let c = T::from_f64;
    evaluate_hackbarth_miao_morellec_regime_capital_structure_spread(
        &HackbarthMiaoMorellecRegimeCreditSpec {
            idiosyncratic_cashflow_coverage_x: x,
            expansion_cashflow_multiplier_alpha_h: c(h),
            recession_cashflow_multiplier_alpha_l: c(l),
            expansion_to_recession_hazard_lambda_hl: c(a),
            recession_to_expansion_hazard_lambda_lh: c(b),
            idiosyncratic_volatility_sigma_x: vol,
        },
    )
}

#[test]
fn equal_macro_states_recover_the_perpetual_default_barrier() {
    let p = (0.25_f64 + 0.1 / 0.25_f64.powi(2)).sqrt() - 0.5;
    let h = p / (1. + p);
    for a in [0., 0.2, 0.9] {
        let r = structure(2., 0.25, 1., 1., a, 0.65);
        close(r.expansion_default_threshold_xh, h, 1e-14);
        close(r.recession_default_threshold_xl, h, 1e-14);
        close(
            r.regime_weighted_default_probability,
            (h / 2.).powf(p),
            1e-14,
        );
    }
    let adjacent = structure(2., 0.25, 1_f64.next_up(), 1., 0.24, 2.);
    close(adjacent.expansion_default_threshold_xh, h, 1e-14);
    close(adjacent.recession_default_threshold_xl, h, 1e-14);
    assert_eq!(
        structure(0.25, 0.25, 1.22, 0.78, 0.24, 0.65).regime_weighted_default_probability,
        1.
    );
    assert_eq!(
        structure(2.15, 0., 1.22, 0.78, 0.24, 0.65).regime_weighted_default_probability,
        0.
    );
}

#[test]
fn switching_equity_matches_value_and_slope_conditions_in_both_states() {
    // A separate 50-digit solve uses four continuation coefficients plus
    // both boundaries. Match value and slope at the two stopping points
    // and at the interface where expansion continues alone.
    for (x, claim, bp) in [
        (0.42, 0.9877839876529781, 487.7099378278107),
        (2.15, 0.2455813526886262, 71.2005299620621),
    ] {
        let q = structure(x, 0.25, 1.22, 0.78, 0.24, 0.65);
        close(q.expansion_default_threshold_xh, 0.4111936010583235, 1e-13);
        close(q.recession_default_threshold_xl, 0.4392915978717501, 1e-13);
        close(q.regime_weighted_default_probability, claim, 2e-13);
        close(q.hackbarth_miao_morellec_credit_spread_bps, bp, 1e-9);
        assert!(q.optimal_regime_leverage_ratio.is_nan());
    }
}

#[test]
fn stress_recovery_respects_the_declared_recovery_model() {
    let q = evaluate_frye_altman_procyclical_downturn_lgd_credit_loss(&FryeAltmanDownturnLgdSpec {
        default_threshold_z_pd: -2.,
        asset_factor_correlation_rho: 1.,
        expected_recovery_rate_mu_r: 0.4,
        recovery_volatility_sigma_r: 0.4,
        recovery_factor_loading_q_r: 0.8,
        adverse_macro_quantile_z_alpha: 2.,
    });
    // At a perfect-correlation tie Frye's strict event A < threshold fails.
    assert_eq!(q.conditional_downturn_pd, 0.);
    close(q.conditional_downturn_lgd, 1.24, 1e-14);
    let g = evaluate_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo(
        &GordyAsrfPortfolioInvariantCdoSpec {
            unconditional_default_probability: 0.6,
            loss_given_default: 0.95,
            systemic_asset_correlation: 0.8,
            herfindahl_exposure_index: 0.01,
            systematic_lgd_sensitivity: 2.,
        },
    );
    assert!(g.asymptotic_conditional_tail_loss.is_nan());
}

#[test]
fn catastrophe_annuity_matches_independent_survival_integration() {
    // Integrate discounted surviving face between analytic layer crossings.
    // Integration by parts gives protection = 1 - discounted final balance - r * annuity.
    for (i, m, p, r, annuity, spread) in [
        (
            0.015,
            0.018,
            0.36,
            0.036,
            4.466790092912621,
            109.37466401622247,
        ),
        (0.15, 0.10, 0.20, -0.02, 2.95332761881078, 3586.011066400656),
        (0.30, 0.40, 0.60, 0.02, 1.1432842440907196, 8546.731227765),
    ] {
        let r = super_senior(i, m, p, 0.15, 0.30, r);
        close(r.super_senior_risky_annuity, annuity, 5e-14);
        close(r.super_senior_tranche_par_spread_bps, spread, 2e-10);
    }
}

#[test]
fn tiny_macroeconomic_exposure_still_pays_protection() {
    let r = super_senior(0., 0.03, 1e-18, 0., 0.60, 0.02);
    close(
        r.super_senior_tranche_par_spread_bps / 2.789321756891979e-16,
        1.,
        2e-14,
    );
}

#[test]
fn the_structural_root_and_catastrophe_timing_carry_smooth_risk() {
    let c = Dual::<1>::from_value;
    let x = Dual::<1>::variable(0.25, 0);
    let price = |s: f64| {
        structure(2.15, s, 1.22, 0.78, 0.24, 0.65).hackbarth_miao_morellec_credit_spread_bps
    };
    let h = 1e-5;
    let fd = (price(0.25 + h) - price(0.25 - h)) / (2. * h);
    let ad =
        structure(c(2.15), x, 1.22, 0.78, 0.24, 0.65).hackbarth_miao_morellec_credit_spread_bps;
    close(ad.d[0], fd, 2e-6);
    let guard = TapeScope::guard();
    let vol = TapeScope::with_active(|t| t.input(0.25));
    let r = structure(ql_ad::TapeVar::from_f64(2.15), vol, 1.22, 0.78, 0.24, 0.65);
    let tape = guard.stop().unwrap();
    close(
        tape.gradient_from(r.hackbarth_miao_morellec_credit_spread_bps)
            .gradient(vol),
        ad.d[0],
        1e-8,
    );
    let price =
        |i: f64| super_senior(i, 0.10, 0.20, 0.15, 0.30, -0.02).super_senior_tranche_par_spread_bps;
    let i = Dual::<1>::variable(0.15, 0);
    let ad =
        super_senior(i, c(0.10), c(0.20), 0.15, 0.30, -0.02).super_senior_tranche_par_spread_bps;
    let fd = (price(0.15 + 1e-6) - price(0.15 - 1e-6)) / 2e-6;
    close(ad.d[0] / fd, 1., 1e-8);
}

#[test]
fn annualized_barrier_yield_can_survive_a_rounded_probability() {
    let short = barriers(1., 1e100, -4e-99, 1e-200, 0.);
    assert_eq!(short.conditional_marginal_default_prob, 0.);
    close(
        short.short_maturity_incomplete_info_spread_bps / 1.781220882832227e-147,
        1.,
        2e-12,
    );
    let far = barriers(1e200, 1e200, 0., 1., 0.);
    assert_eq!(far.conditional_marginal_default_prob, 1.);
    close(
        far.short_maturity_incomplete_info_spread_bps,
        9212598.28550263,
        1e-8,
    );
}

#[test]
fn no_switching_needs_no_regime_prior_for_identical_default_claims() {
    let safe = structure(2., 0., 1.22, 0.78, 0., 0.);
    assert_eq!(safe.regime_weighted_default_probability, 0.);
    assert_eq!(safe.hackbarth_miao_morellec_credit_spread_bps, 0.);
    let p = structure(2., 0.25, 1., 1., 0., 0.);
    let power = (0.25_f64 + 0.1 / 0.25_f64.powi(2)).sqrt() - 0.5;
    close(
        p.regime_weighted_default_probability,
        (power / (1. + power) / 2.).powf(power),
        1e-14,
    );
    assert!(p.hackbarth_miao_morellec_credit_spread_bps.is_nan());
}
