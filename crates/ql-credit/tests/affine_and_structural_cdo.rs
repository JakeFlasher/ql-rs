use ql_ad::{Dual2, Real, TapeScope};
use ql_credit::*;

fn close(value: f64, expected: f64, tolerance: f64) {
    assert!(
        (value - expected).abs() <= tolerance,
        "{value} != {expected} ± {tolerance}"
    );
}

fn duffie<T: Real>(k: T, sigma: T, jump: T, t: T) -> DuffieGarleanuAffineJumpCdoAnalytics<T> {
    let c = T::from_f64;
    evaluate_duffie_garleanu_affine_jump_intensity_cdo_tranche(&DuffieGarleanuAffineJumpCdoSpec {
        initial_common_intensity_lambda_c0: c(0.012),
        common_reversion_speed_kappa_c: k,
        common_long_run_theta_c: c(0.012),
        common_feller_volatility_sigma_c: sigma,
        common_jump_arrival_rate_mu_j: c(0.25),
        common_mean_jump_size_eta_j: jump,
        idiosyncratic_intensity_lambda_id: c(0.01),
        loss_given_default_lgd: c(0.6),
        attachment_point_ka: c(0.03),
        detachment_point_kd: c(0.07),
        risk_free_rate_r: c(0.03),
        maturity_years_t: t,
    })
}

#[test]
fn affine_survival_matches_independent_riccati_solutions_and_deterministic_limit() {
    // DOP853 on B'=u-kB-sigma² B²/2, A'=-k theta B-mu eta B/(1+eta B).
    for (k, t, q1, q2) in [
        (0.8, 5., 0.848018799295689, 0.724431164561903),
        (2., 10., 0.7576694645209702, 0.5761134912053919),
        (100., 10., 0.8015178871803429, 0.6424318990958378),
    ] {
        let v = duffie(k, 0.15, 0.05, t);
        close(v.single_name_survival_probability, q1, 2e-13);
        close(v.pairwise_joint_survival_probability, q2, 2e-13);
        close(
            v.implied_default_event_correlation,
            (q2 - q1 * q1) / (q1 * (1. - q1)),
            3e-12,
        );
    }
    let deterministic = duffie(0.5, 0., 0., 5.);
    close(
        deterministic.single_name_survival_probability,
        (-0.11_f64).exp(),
        2e-15,
    );
    close(deterministic.implied_default_event_correlation, 0., 1e-14);
    // Independent 55-digit Riccati coefficients and quadrature of the
    // exponential jump transform, including the near-zero reversion limit.
    for (k, sigma, jump, correlation) in [
        (0.35, 0., 1e-10, 5.841523166396944e-19),
        (0.35, 1e-10, 0., 1.401965563286419e-20),
        (1e-5, 1e-8, 1e-8, 1.834612894306604e-14),
        (0.8, 1e-8, 1e-8, 2.1813770888113133e-15),
        (10., 2.001e-5, 2.001e-7, 2.0124505638563006e-12),
    ] {
        let report = duffie(k, sigma, jump, 5.);
        close(
            report.implied_default_event_correlation,
            correlation,
            3e-13 * correlation,
        );
    }
}

fn mortensen<T: Real>(rate: T, mean: T) -> MortensenCorrelatedAffineIntensityCdoReport<T> {
    let c = T::from_f64;
    evaluate_mortensen_correlated_affine_intensity_cdo(
        &MortensenCorrelatedAffineIntensityCdoConfig {
            systemic_intensity_level: c(0.012),
            idiosyncratic_intensity_level: c(0.010),
            systemic_factor_loading: c(0.85),
            systemic_jump_arrival_rate: rate,
            systemic_jump_mean_size: mean,
            loss_given_default: c(0.60),
        },
    )
}

#[test]
fn systemic_jump_survival_moments_and_node_weights_agree() {
    let report = mortensen(0.25, 0.02);
    close(
        report.five_year_unconditional_survival,
        0.9242394825174534,
        2e-14,
    );
    close(
        report.implied_default_correlation,
        0.02177944471810213,
        3e-13,
    );
    // Recover the probability of one component's high state from E[Q]
    // and the two leftmost nodes. Verify the four nodes reproduce E[Q²].
    let q = report
        .conditional_node_portfolio_losses
        .map(|x| 1. - x / 0.6);
    let p = (1. - (report.five_year_unconditional_survival / q[0]).cbrt()) / (1. - q[1] / q[0]);
    assert!((0.0..1.0).contains(&p));
    let r = 1. - p;
    let weights = [r * r * r, 3. * p * r * r, 3. * p * p * r, p * p * p];
    let q2: f64 = weights.iter().zip(q).map(|(w, x)| w * x * x).sum();
    close(q2, 0.8557436365257021, 1e-13);
    // At zero discount, expected tranche loss equals upfront plus
    // running premium times the risky annuity, all per tranche notional.
    // Independent 75-digit jump-transform quadrature at 20 quarter ends.
    for (a, b, quote, annuity) in [
        (0., 0.03, report.equity_tranche_spread_bps, 1.),
        (
            0.03,
            0.07,
            report.mezzanine_tranche_spread_bps,
            4.398804676704908,
        ),
        (
            0.07,
            0.15,
            report.senior_tranche_spread_bps,
            4.974228871032445,
        ),
    ] {
        let loss: f64 = weights
            .iter()
            .zip(report.conditional_node_portfolio_losses)
            .map(|(w, x)| w * (x.min(b) - x.min(a)))
            .sum();
        close(quote * 1e-4 * annuity, loss / (b - a), 1e-13);
    }
    for (rate, mean) in [(0., 0.02), (0.25, 0.)] {
        let flat = mortensen(rate, mean);
        let loss = flat.five_year_default_probability * 0.6;
        close(flat.equity_tranche_spread_bps, 10000. * loss / 0.03, 2e-11);
        for node in flat.conditional_node_portfolio_losses {
            close(node, loss, 1e-15);
        }
        close(
            flat.five_year_default_probability,
            0.0465659730052681,
            2e-15,
        );
        close(flat.implied_default_correlation, 0., 1e-15);
        close(flat.mezzanine_tranche_spread_bps, 0., 1e-12);
        close(flat.senior_tranche_spread_bps, 0., 1e-12);
    }
    let small = mortensen(0.25, 1e-5);
    close(
        small.five_year_unconditional_survival,
        0.953418748904471,
        2e-14,
    );
}

#[test]
fn saturated_mortensen_nodes_keep_the_deterministic_quarterly_annuity() {
    let v = evaluate_mortensen_correlated_affine_intensity_cdo(
        &MortensenCorrelatedAffineIntensityCdoConfig {
            systemic_intensity_level: 0.1,
            systemic_jump_arrival_rate: 0.01,
            systemic_jump_mean_size: 0.,
            ..Default::default()
        },
    );
    let balances = (0..=20)
        .map(|j| {
            let pd = -(-0.095 * -(-0.35 * f64::from(j) * 0.25).exp_m1() / 0.35).exp_m1();
            1. - ((0.6 * pd - 0.03) / 0.04).clamp(0., 1.)
        })
        .collect::<Vec<_>>();
    close(balances[20], 0., 0.);
    let annuity = balances
        .windows(2)
        .map(|b| 0.125 * (b[0] + b[1]))
        .sum::<f64>();
    close(v.mezzanine_tranche_spread_bps, 1e4 / annuity, 1e-10);
    let invalid = mortensen(-0.01, 0.02);
    assert!(invalid.five_year_unconditional_survival.is_nan());
}

#[test]
fn finite_horizon_hawkes_moments_cross_the_critical_boundary_continuously() {
    let f = |delta| {
        evaluate_errais_giesecke_goldberg_hawkes_contagion_credit_loss(
            &ErraisGieseckeGoldbergHawkesCreditSpec {
                initial_default_intensity_lambda0: 0.1,
                long_run_baseline_intensity_mu: 0.1,
                mean_reversion_speed_kappa: 0.2,
                self_exciting_contagion_impact_delta: delta,
                expected_loss_per_default_ell: 0.2,
                horizon_years_t: 5.,
                tranche_detachment_fraction_d: 0.1,
            },
        )
    };
    for (delta, lambda, loss) in [
        (0.8, 0.17250769876880728, 0.13746150615596375),
        (0.98, 0.1970265007968991, 0.14867496015504902),
        (1., 0.2, 0.15),
    ] {
        let v = f(delta);
        close(v.effective_net_decay_kappa_hat, 0.2 * (1. - delta), 1e-15);
        close(v.expected_terminal_intensity_lambda_t, lambda, 1e-14);
        close(v.expected_cumulative_portfolio_loss, loss, 1e-14);
        assert!(v.contagion_adjusted_tranche_risk_charge.is_finite());
    }
}

fn local<T: Real>(hazard: T, alpha: T) -> CousinLaurentLocalIntensityCdoConfig<T> {
    let c = T::from_f64;
    CousinLaurentLocalIntensityCdoConfig {
        base_portfolio_hazard_rate: hazard,
        contagion_convexity_slope: alpha,
        attachment_point: c(0.09),
        detachment_point: c(0.48),
        recovery_rate: c(0.40),
    }
}

fn additive<T: Real>(hazard: T, jump: T, t: T) -> HerbertssonMatrixContagionCdoSpec<T> {
    let c = T::from_f64;
    HerbertssonMatrixContagionCdoSpec {
        baseline_hazard_rate: hazard,
        contagion_jump_intensity: jump,
        tranche_attachment: c(0.09),
        tranche_width: c(0.39),
        loss_given_default: c(0.6),
        maturity_years: t,
    }
}

fn multiplicative<T: Real>(
    hazard: T,
    beta: T,
    realized: T,
) -> CousinJeanblancLaurentMarkovianCdoSpec<T> {
    CousinJeanblancLaurentMarkovianCdoSpec {
        baseline_default_intensity: hazard,
        contagion_amplification_beta: beta,
        realized_default_fraction: realized,
        tranche_attachment_point: T::from_f64(0.09),
        index_cds_spread_sensitivity: T::from_f64(0.28),
    }
}

#[test]
fn positive_contagion_cannot_reduce_the_effective_hazard() {
    let c = Dual2::<1>::from_value;
    for (jump, t) in [(0., 0.1), (1e-5, 0.25), (0.0085, 5.)] {
        let report = evaluate_herbertsson_matrix_analytic_contagion_cdo_tranche(
            &HerbertssonMatrixContagionCdoSpec {
                tranche_attachment: c(0.06),
                tranche_width: c(0.04),
                ..additive(c(0.012), Dual2::variable(jump, 0), c(t))
            },
        );
        let hazard = report.contagion_amplified_hazard_rate;
        assert!(hazard.val >= 0.012 - 2e-15 && hazard.d1[0] > 0.);
        close(
            report.expected_portfolio_loss_fraction.val,
            -0.6 * (-hazard.val * t).exp_m1(),
            1e-15,
        );
        if jump == 0. {
            close(hazard.val, 0.012, 2e-15);
            // Conditional on a name surviving, each other name contributes
            // the average of its independent default probability over [0,T].
            let x = 0.012 * t;
            close(hazard.d1[0], 124. * (1. + (-x).exp_m1() / x), 3e-14);
        }
    }
}

#[test]
fn contagion_reports_do_not_create_defaults_or_hedges() {
    let x = evaluate_cousin_laurent_local_intensity_cdo_tranche(&local(0., 0.38));
    assert_eq!(
        (
            x.expected_portfolio_loss_fraction,
            x.local_contagion_amplification,
            x.expected_tranche_loss_fraction,
            x.tranche_par_spread_bps
        ),
        (0., 1., 0., 0.)
    );
    let y = evaluate_herbertsson_matrix_analytic_contagion_cdo_tranche(&additive(0., 0.0085, 5.));
    assert_eq!(
        (
            y.contagion_amplified_hazard_rate,
            y.expected_portfolio_loss_fraction,
            y.expected_tranche_loss_fraction,
            y.matrix_analytic_tranche_spread_bps
        ),
        (0., 0., 0., 0.)
    );
    for (lambda, fraction) in [(0., 0.), (0.018, 1.), (0.018, 0.5)] {
        let z = evaluate_cousin_jeanblanc_laurent_markovian_contagion_cdo(&multiplicative(
            lambda, 0.36, fraction,
        ));
        assert_eq!(
            (
                z.tranche_default_jump_exposure,
                z.markovian_index_cds_hedge_ratio,
                z.fair_contagion_tranche_spread_bps
            ),
            (0., 0., 0.)
        );
        let intensity = |f: f64| lambda * (1. - f) * (0.36 * f).exp() * 6000.;
        let expected = if fraction == 0.5 {
            (intensity(62. / 125.) + intensity(63. / 125.)) * 0.5
        } else {
            0.
        };
        close(z.state_contagion_loss_intensity_bps, expected, 3e-14);
    }
}

#[test]
fn no_contagion_reprices_end_of_period_premiums_from_binomial_probabilities() {
    let grid = HomogeneousCdoGrid {
        pool_size: 8,
        premium_periods: 12,
    };
    for (lambda, t) in [(0.01_f64, 0.25_f64), (0.13, 3.), (0.8, 5.)] {
        let expected = |time: f64| {
            let p = -(-lambda * time).exp_m1();
            let weights = [1., 8., 28., 56., 70., 56., 28., 8., 1.];
            weights
                .iter()
                .enumerate()
                .map(|(k, coeff)| {
                    let loss = (0.6 * k as f64 / 8. - 0.09).clamp(0., 0.39);
                    coeff * p.powi(k as i32) * (1. - p).powi(8 - k as i32) * loss
                })
                .sum::<f64>()
        };
        let annuity = (1..=12)
            .map(|k| 0.39 - expected(t * k as f64 / 12.))
            .sum::<f64>()
            * t
            / 12.;
        let x =
            try_evaluate_cousin_laurent_local_intensity_cdo_tranche(&local(lambda, 0.), t, grid)
                .unwrap();
        let y = try_evaluate_herbertsson_matrix_analytic_contagion_cdo_tranche(
            &additive(lambda, 0., t),
            grid,
        )
        .unwrap();
        let z = try_evaluate_cousin_jeanblanc_laurent_markovian_contagion_cdo(
            &multiplicative(lambda, 0., 0.),
            0.48,
            0.6,
            t,
            grid,
        )
        .unwrap();
        for spread in [
            x.tranche_par_spread_bps,
            y.matrix_analytic_tranche_spread_bps,
            z.fair_contagion_tranche_spread_bps,
        ] {
            close(spread / 10_000. * annuity, expected(t), 2e-15);
        }
        close(x.local_contagion_amplification, 1., 1e-15);
        close(y.contagion_amplified_hazard_rate, lambda, 2e-15);
        close(
            x.expected_portfolio_loss_fraction,
            -0.6 * (-lambda * t).exp_m1(),
            1e-15,
        );
        close(y.expected_tranche_loss_fraction, expected(t) / 0.39, 3e-15);
    }
}

#[test]
fn two_equal_birth_rates_give_erlang_losses_and_a_common_coupon_jump_hedge() {
    let grid = HomogeneousCdoGrid {
        pool_size: 2,
        premium_periods: 1,
    };
    // Both exits equal 0.32. Starting at k=0, P(1)=qT exp(-qT).
    let p0 = (-0.64_f64).exp();
    let p1 = 0.64 * p0;
    let p2 = 1. - p0 - p1;
    let prot = [0.21 * p1 + 0.39 * p2, 0.18 * (1. - p0)];
    let ann = [2. * (0.39 * p0 + 0.18 * p1), 2. * 0.18 * p0];
    let x =
        try_evaluate_cousin_laurent_local_intensity_cdo_tranche(&local(0.16, 1. / 0.3), 2., grid)
            .unwrap();
    let y = try_evaluate_herbertsson_matrix_analytic_contagion_cdo_tranche(
        &additive(0.16, 0.16, 2.),
        grid,
    )
    .unwrap();
    close(
        x.local_contagion_amplification,
        1. + p1 / (2. * p0 + p1),
        1e-15,
    );
    close(
        y.expected_portfolio_loss_fraction,
        0.3 * p1 + 0.6 * p2,
        1e-15,
    );
    for v in [
        x.tranche_par_spread_bps,
        y.matrix_analytic_tranche_spread_bps,
    ] {
        close(v / 10_000., prot[0] / ann[0], 2e-15);
    }
    for w in [0., 0.5, 1.] {
        let mix = |[a, b]: [f64; 2]| (1. - w) * a + w * b;
        let coupon = mix(prot) / mix(ann);
        let index = mix([0.3 * p1 + 0.6 * p2, 0.3 * (1. - p0)]) / mix([2. * p0 + p1, p0]);
        let current = prot[0] - coupon * ann[0];
        let next = prot[1] - coupon * ann[1];
        let [j, k] = [(0.21 + next - current) / 0.39, (0.18 - next) / 0.39];
        for shock in [0., 0.28] {
            let z = try_evaluate_cousin_jeanblanc_laurent_markovian_contagion_cdo(
                &CousinJeanblancLaurentMarkovianCdoSpec {
                    index_cds_spread_sensitivity: shock,
                    ..multiplicative(0.16, 2. * 2_f64.ln(), w / 2.)
                },
                0.48,
                0.6,
                2.,
                grid,
            )
            .unwrap();
            let index_jump = 0.3 + shock * index * p0;
            close(z.fair_contagion_tranche_spread_bps / 10_000., coupon, 1e-15);
            close(z.state_contagion_loss_intensity_bps, 960., 3e-13);
            close(z.tranche_default_jump_exposure, mix([j, k]), 1e-15);
            close(
                z.markovian_index_cds_hedge_ratio,
                mix([j * index_jump, k * 0.3]) / mix([index_jump.powi(2), 0.09]),
                3e-15,
            );
        }
    }
}

#[test]
fn active_zero_hazard_and_one_name_cashflows_have_exact_sensitivities() {
    let grid = HomogeneousCdoGrid {
        pool_size: 1,
        premium_periods: 4,
    };
    let c = Dual2::<1>::from_value;
    for lambda in [0., 1e-14, 0.16, 6.] {
        let rate = Dual2::variable(lambda, 0);
        let x = try_evaluate_cousin_laurent_local_intensity_cdo_tranche(
            &local(rate, c(0.38)),
            c(3.),
            grid,
        )
        .unwrap();
        let y = try_evaluate_herbertsson_matrix_analytic_contagion_cdo_tranche(
            &additive(rate, c(0.4), c(3.)),
            grid,
        )
        .unwrap();
        let z = try_evaluate_cousin_jeanblanc_laurent_markovian_contagion_cdo(
            &multiplicative(rate, c(0.36), c(0.)),
            c(0.48),
            c(0.6),
            c(3.),
            grid,
        )
        .unwrap();
        for spread in [
            x.tranche_par_spread_bps,
            y.matrix_analytic_tranche_spread_bps,
            z.fair_contagion_tranche_spread_bps,
        ] {
            let s = spread / 10_000.;
            let h = lambda * 0.75;
            close(s.val, h.exp_m1() / 0.75, 2e-14 * h.exp());
            close(s.d1[0], h.exp(), 2e-14 * h.exp());
            close(s.d2[0][0], 0.75 * h.exp(), 2e-14 * h.exp());
        }
    }
    // A first default from zero baseline can still trigger a second.
    let v = try_evaluate_herbertsson_matrix_analytic_contagion_cdo_tranche(
        &HerbertssonMatrixContagionCdoSpec {
            tranche_attachment: c(0.3),
            tranche_width: c(0.3),
            ..additive(Dual2::variable(0., 0), c(0.4), c(3.))
        },
        HomogeneousCdoGrid {
            pool_size: 2,
            ..grid
        },
    )
    .unwrap();
    close(
        v.expected_tranche_loss_fraction.d1[0],
        2. * (3. + (-1.2_f64).exp_m1() / 0.4),
        1e-14,
    );
}

#[test]
fn jump_hedge_reverse_and_forward_curvature_agree_with_repricing() {
    fn quote<T: Real>(b: T) -> T {
        let c = T::from_f64;
        try_evaluate_cousin_jeanblanc_laurent_markovian_contagion_cdo(
            &multiplicative(c(0.18) + b * 0.03, c(0.26) + b, c(0.08) + b * 0.01),
            c(0.48),
            c(0.6),
            c(2.) + b * 0.2,
            HomogeneousCdoGrid {
                pool_size: 9,
                premium_periods: 8,
            },
        )
        .unwrap()
        .markovian_index_cds_hedge_ratio
    }
    let h = 2e-4;
    let [l, z, r] = [-h, 0., h].map(|b| quote(Dual2::<1>::variable(b, 0)));
    close(z.d1[0], (r.val - l.val) / (2. * h), 3e-8);
    close(z.d2[0][0], (r.d1[0] - l.d1[0]) / (2. * h), 3e-8);
    {
        let _guard = TapeScope::guard();
        let x = TapeScope::with_active(|t| t.input(0.));
        close(
            TapeScope::gradient_from(quote(x)).gradient(x),
            z.d1[0],
            2e-13,
        );
    }
    let guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| t.input(0.));
    let y = quote(x);
    let (price, gradient, hessian) = guard.stop().unwrap().value_grad_and_hessian(&y, &[x]);
    close(price, z.val, 1e-13);
    close(gradient[0], z.d1[0], 2e-13);
    close(hessian[0][0], z.d2[0][0], 2e-12);
}

#[test]
fn homogeneous_cdo_rejects_bad_terms_and_rolls_back_trial_nodes() {
    use MarkovLossSmileError::*;
    let grid = HomogeneousCdoGrid::default();
    for (a, d) in [(0.05, 0.05), (-0.02, 0.3), (0.3, 1.1), (0., f64::NAN)] {
        assert!(matches!(
            try_evaluate_cousin_laurent_local_intensity_cdo_tranche(
                &CousinLaurentLocalIntensityCdoConfig {
                    attachment_point: a,
                    detachment_point: d,
                    ..local(0.02, 0.4)
                },
                5.,
                grid
            ),
            Err(InvalidInput(_))
        ));
    }
    for n in [0, MAX_MARKOV_POOL_SIZE + 1] {
        assert!(
            try_evaluate_herbertsson_matrix_analytic_contagion_cdo_tranche(
                &additive(0.02, 0.4, 5.),
                HomogeneousCdoGrid {
                    pool_size: n,
                    ..grid
                }
            )
            .is_err()
        );
    }
    let _guard = TapeScope::guard_with_capacity(96);
    let input = TapeScope::with_active(|t| t.input(0.02));
    let c = ql_ad::TapeVar::from_f64;
    let before = TapeScope::with_active(|t| t.len());
    let cfg = multiplicative(input, c(1e6), input);
    assert!(matches!(
        try_evaluate_cousin_jeanblanc_laurent_markovian_contagion_cdo(
            &cfg,
            c(0.47),
            c(0.6),
            c(5.),
            grid
        ),
        Err(NonFiniteResult(_))
    ));
    assert!(
        evaluate_cousin_jeanblanc_laurent_markovian_contagion_cdo(&cfg)
            .tranche_default_jump_exposure
            .val()
            .is_nan()
    );
    assert!(matches!(
        try_evaluate_herbertsson_matrix_analytic_contagion_cdo_tranche(
            &additive(input, c(1e6), c(5.)),
            grid
        ),
        Err(GridCapExceeded(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn senior_loss_remains_resolved_on_both_sides_of_a_poisson_split() {
    // Full LGD. Evaluate the terminal binomial tail directly, starting at
    // k=0 and using successive probability ratios. The first loss is <1e-28.
    for (lambda, a) in [
        (0.015_f64, 0.15_f64),
        (0.512 - 1e-9, 0.7),
        (0.512 + 1e-9, 0.7),
    ] {
        let grid = HomogeneousCdoGrid {
            pool_size: 250,
            premium_periods: 1,
        };
        let x = try_evaluate_cousin_laurent_local_intensity_cdo_tranche(
            &CousinLaurentLocalIntensityCdoConfig {
                attachment_point: a,
                detachment_point: 1.,
                recovery_rate: 0.,
                ..local(lambda, 0.)
            },
            1.,
            grid,
        )
        .unwrap();
        let mut p = (-250. * lambda).exp();
        let mut loss = 0.;
        for k in 0..=250 {
            loss += p * (k as f64 / 250. - a).max(0.) / (1. - a);
            p *= lambda.exp_m1() * (250 - k) as f64 / (k + 1) as f64;
        }
        close(x.expected_tranche_loss_fraction / loss, 1., 8e-14);
        close(
            x.tranche_par_spread_bps * (1. - loss) / (10_000. * loss),
            1.,
            8e-14,
        );
    }
}

#[test]
fn exact_realized_count_uses_the_right_intensity_derivative() {
    let c = Dual2::<1>::from_value;
    let x = try_evaluate_cousin_jeanblanc_laurent_markovian_contagion_cdo(
        &multiplicative(c(0.018), c(0.36), Dual2::variable(0.58, 0)),
        c(0.5),
        c(0.6),
        c(1.),
        HomogeneousCdoGrid {
            pool_size: 100,
            premium_periods: 4,
        },
    )
    .unwrap();
    let rate = |f: f64| 108. * (1. - f) * (0.36 * f).exp();
    close(x.state_contagion_loss_intensity_bps.val, rate(0.58), 3e-14);
    close(
        x.state_contagion_loss_intensity_bps.d1[0],
        100. * (rate(0.59) - rate(0.58)),
        3e-12,
    );
}

fn chapovsky<T: Real>(
    lambda: T,
    sigma: T,
    jump: T,
    a: T,
    b: T,
) -> ChapovskyRennieTavaresCdoMetrics<T> {
    try_evaluate_chapovsky_rennie_tavares_stochastic_intensity_cdo(
        &ChapovskyRennieTavaresCdoSpec {
            baseline_systemic_hazard_rate: lambda,
            systemic_intensity_volatility: sigma,
            systemic_jump_arrival_rate: jump,
            tranche_attachment_point: a,
            tranche_detachment_point: b,
        },
        lambda * 2.1,
    )
    .unwrap()
}

#[test]
fn lognormal_hazard_tranches_match_integrated_loss_tail_and_exhaust_the_pool() {
    // Independent integration of P(H > -log(1-k/LGD)) over tranche strikes.
    for (lambda, sigma, jump, a, b, pool, tranche, annuity) in [
        (
            0.018,
            0.032,
            0.08,
            0.03,
            0.07,
            0.0705473789482077,
            0.6671552501484808,
            3.8623858274054124,
        ),
        (
            0.01,
            0.1,
            0.005,
            0.005,
            0.02,
            0.028909728283599775,
            0.6713605269608839,
            3.016322305845435,
        ),
        (
            0.018,
            0.032,
            0.08,
            0.50,
            0.70,
            0.0705473789482077,
            1.3767033645570881e-8,
            4.9999999962518,
        ),
        (0.018, 0.032, 0.08, 0.62, 0.90, 0.0705473789482077, 0., 5.),
        (
            0.025,
            0.,
            0.,
            0.03,
            0.07,
            0.07050185844924275,
            1.,
            3.488910529505678,
        ),
    ] {
        let report = chapovsky(lambda, sigma, jump, a, b);
        close(report.expected_portfolio_loss_fraction, pool, 2e-14);
        close(
            report.expected_tranche_loss_fraction,
            tranche,
            1e-13 * tranche,
        );
        close(
            report.fair_tranche_spread_bps * annuity / 1e4,
            tranche,
            3e-14,
        );
        let losses: f64 = [(0., a), (a, b), (b, 1.)]
            .into_iter()
            .map(|(low, high)| {
                (high - low)
                    * chapovsky(lambda, sigma, jump, low, high).expected_tranche_loss_fraction
            })
            .sum();
        close(losses, pool, 2e-14);
    }
    // At vanishing variance the first correction is -LGD exp(-mean) Var(H)/2.
    let c = Dual2::<2>::from_value;
    let loss = chapovsky(
        c(0.018),
        Dual2::variable(0., 0),
        Dual2::variable(0., 1),
        c(0.03),
        c(0.07),
    )
    .expected_portfolio_loss_fraction;
    let scale = 0.6 * (-0.09_f64).exp();
    let j = 0.018 * 2.1;
    close(
        loss.d1[1],
        scale * (j * 25. / 2. - j * j * 125. / 6.),
        1e-14,
    );
    close(loss.d2[0][0], -scale * 0.018 * 125. / 3., 1e-13);
    let m = j * 25. / 2.;
    let v = j * j * 125. / 3.;
    close(
        loss.d2[1][1],
        scale * (-m * m + m * v + v * v * (1. / 0.09 - 0.25)),
        1e-13,
    );
    for tiny in [1e-16, 1e-80, 1e-150] {
        let q = chapovsky(c(0.018), c(0.), Dual2::variable(tiny, 1), c(0.03), c(0.07));
        close(q.expected_portfolio_loss_fraction.d1[1], loss.d1[1], 1e-14);
        close(
            q.expected_portfolio_loss_fraction.d2[1][1],
            loss.d2[1][1],
            1e-13,
        );
        let q = chapovsky(c(0.018), Dual2::variable(tiny, 0), c(0.), c(0.03), c(0.07));
        close(
            q.expected_portfolio_loss_fraction.d1[0] / tiny,
            loss.d2[0][0],
            1e-13,
        );
        close(
            q.integrated_hazard_log_volatility.d1[0],
            (5. / (3. * 0.018_f64)).sqrt(),
            2e-14,
        );
    }
    // 0 <= E[H] - E[1-exp(-H)] <= E[H²]/2, even if the first
    // moment lives more than twelve standard deviations above the mode.
    let tiny = chapovsky(1e-100, 1e-55, 0., 0., 1.);
    close(tiny.expected_portfolio_loss_fraction, 3e-100, 4.3e-110);
}

#[test]
fn common_jump_size_controls_the_integrated_variance_and_the_fee_leg() {
    let v = ChapovskyRennieTavaresCdoSpec {
        baseline_systemic_hazard_rate: 0.018,
        systemic_intensity_volatility: 0.032,
        systemic_jump_arrival_rate: 0.08,
        tranche_attachment_point: 0.03,
        tranche_detachment_point: 0.07,
    };
    let legacy = evaluate_chapovsky_rennie_tavares_stochastic_intensity_cdo;
    let priced = try_evaluate_chapovsky_rennie_tavares_stochastic_intensity_cdo;
    assert!(legacy(&v).fair_tranche_spread_bps.is_nan());
    let lossless = legacy(&ChapovskyRennieTavaresCdoSpec {
        tranche_attachment_point: 0.6,
        tranche_detachment_point: 0.8,
        ..v
    });
    assert_eq!(lossless.fair_tranche_spread_bps, 0.);
    assert!(lossless.expected_portfolio_loss_fraction.is_nan());
    let no_arrivals = ChapovskyRennieTavaresCdoSpec {
        systemic_jump_arrival_rate: 0.,
        ..v
    };
    let diffusive = legacy(&no_arrivals);
    assert_eq!(diffusive, priced(&v, 0.).unwrap());
    assert_eq!(diffusive, priced(&no_arrivals, 0.04).unwrap());
    close(diffusive.fair_tranche_spread_bps, 1165.1733786822685, 1e-10);
    let deterministic = legacy(&ChapovskyRennieTavaresCdoSpec {
        systemic_intensity_volatility: 0.,
        ..no_arrivals
    });
    close(
        deterministic.fair_tranche_spread_bps,
        1226.08903299582,
        1e-10,
    );
    let c = Dual2::<1>::from_value;
    let spec = ChapovskyRennieTavaresCdoSpec {
        baseline_systemic_hazard_rate: c(0.018),
        systemic_intensity_volatility: c(0.032),
        systemic_jump_arrival_rate: c(0.08),
        tranche_attachment_point: c(0.03),
        tranche_detachment_point: c(0.07),
    };
    let with_mark = |j| {
        try_evaluate_chapovsky_rennie_tavares_stochastic_intensity_cdo(&spec, Dual2::variable(j, 0))
            .unwrap()
    };
    // Five-point differences of independent strike-tail quadrature.
    let spread = with_mark(0.0378).fair_tranche_spread_bps;
    close(spread.d1[0], 5940.9705556, 1e-5);
    close(spread.d2[0][0], -132031.8175, 0.01);
    let vol = with_mark(0.).integrated_hazard_log_volatility;
    // At j=0 the derivative of ln(1+v/m²) is (v'-2vm'/m)/(m²+v).
    let m = 0.018 * 5.;
    let dm = 0.08 * 25. / 2.;
    let v = 0.032 * 0.032 * 0.018 * 125. / 3.;
    let dv = 0.032 * 0.032 * 0.08 * 625. / 12.;
    close(
        vol.d1[0],
        (dv - 2. * v * dm / m) / (m * m + v) / (2. * vol.val),
        1e-14,
    );
    let thin = chapovsky(0.018, 0.032, 0.08, 0.1, 0.1_f64.next_up());
    let mean: f64 = 0.018 * 5. + 0.08 * 0.0378 * 25. / 2.;
    let z = thin.integrated_hazard_log_volatility;
    let tail = ql_math::norm_cdf((mean.ln() - z * z / 2. - (-(-0.1_f64 / 0.6).ln_1p()).ln()) / z);
    close(thin.expected_tranche_loss_fraction, tail, 2e-15);
}

#[test]
fn invalid_jump_terms_and_decreasing_quarterly_losses_restore_the_tape() {
    use ql_ad::TapeVar;
    let _guard = TapeScope::guard_with_hessian();
    let loading = TapeScope::with_active(|t| t.input(0.7));
    let c = TapeVar::from_f64;
    let v = ChapovskyRennieTavaresCdoSpec {
        baseline_systemic_hazard_rate: c(0.7),
        systemic_intensity_volatility: loading,
        systemic_jump_arrival_rate: c(0.08),
        tranche_attachment_point: c(0.03),
        tranche_detachment_point: c(0.07),
    };
    TapeScope::set_mark();
    let state = || TapeScope::with_active(|t| (t.len(), t.mark()));
    let before = state();
    for x in [-0.01, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            try_evaluate_chapovsky_rennie_tavares_stochastic_intensity_cdo(&v, c(x)),
            Err(TrancheError::Domain)
        ));
    }
    // The fitted lognormal layer declines from .99997317 at 1.5y
    // to .99989463 at 5y. Pricing this would refund realized defaults.
    assert!(matches!(
        try_evaluate_chapovsky_rennie_tavares_stochastic_intensity_cdo(&v, c(0.04)),
        Err(TrancheError::InconsistentLoss)
    ));
    assert_eq!(state(), before);
}

#[test]
fn gaussian_frailty_reports_current_moments_without_a_future_tail_fit() {
    let c = Dual2::<1>::from_value;
    let evaluate = |gamma, variance| {
        evaluate_duffie_eckner_horel_saita_frailty_correlated_default(
            &DuffieEcknerHorelSaitaFrailtySpec {
                observable_covariate_hazard: c(0.014),
                posterior_frailty_factor_mean: c(0.35),
                posterior_frailty_variance: variance,
                frailty_loading_gamma: gamma,
                portfolio_tail_loss_threshold: c(0.10),
            },
        )
    };
    let v = evaluate(c(0.68), c(0.22));
    close(v.frailty_filtered_hazard_bps.val, 186.88742357597158, 1e-12);
    close(
        v.frailty_tail_clustering_multiplier.val,
        1.107082304384239,
        1e-15,
    );
    assert!(v.frailty_senior_tail_loss_bps.val.is_nan());
    assert!(v.omitted_frailty_tail_bias_bps.val.is_nan());
    let f = evaluate(Dual2::variable(0., 0), c(0.22));
    close(f.omitted_frailty_tail_bias_bps.val, 0., 0.);
    close(f.frailty_filtered_hazard_bps.val, 140., 1e-14);
    close(f.frailty_filtered_hazard_bps.d1[0], 49., 1e-13);
    close(
        f.frailty_filtered_hazard_bps.d2[0][0],
        140. * (0.22 + 0.35 * 0.35),
        1e-13,
    );
    close(f.frailty_tail_clustering_multiplier.d2[0][0], 0.44, 1e-15);
    assert!(
        evaluate(c(0.68), c(-0.01))
            .frailty_filtered_hazard_bps
            .val
            .is_nan()
    );
}

#[test]
fn clayton_jump_is_relative_to_joint_survival_before_the_default() {
    for (ui, uj, theta) in [
        (0.91_f64, 0.88_f64, 0.65_f64),
        (0.95, 0.2, 1.2),
        (0.6, 0.5, 0.),
    ] {
        let report = evaluate_schonbucher_schubert_copula_intensity_jump(
            &SchonbucherSchubertCopulaJumpSpec {
                obligor_baseline_hazard: 0.022,
                defaulted_entity_survival_u: uj,
                surviving_obligor_survival_u: ui,
                clayton_tail_dependence_theta: theta,
                loss_given_default: 0.6,
            },
        );
        let pre = 0.022 * ui.powf(-theta) / (ui.powf(-theta) + uj.powf(-theta) - 1.);
        close(report.post_default_hazard_rate, pre * (1. + theta), 1e-15);
        close(report.cds_spread_jump_bps, 1e4 * 0.60 * theta * pre, 1e-12);
        close(report.hazard_jump_multiplier, 1. + theta, 1e-15);
        if theta == 0. {
            close(report.conditional_survival_drop_ratio, 1., 0.);
        } else {
            assert!(report.conditional_survival_drop_ratio.is_nan());
        }
    }
    let c = Dual2::<1>::from_value;
    let price = |u, theta, g| {
        evaluate_schonbucher_schubert_copula_intensity_jump(&SchonbucherSchubertCopulaJumpSpec {
            obligor_baseline_hazard: c(0.02),
            defaulted_entity_survival_u: c(u),
            surviving_obligor_survival_u: c(u),
            clayton_tail_dependence_theta: theta,
            loss_given_default: g,
        })
    };
    let zero = Dual2::variable(0., 0);
    let initial = price(1., c(1.), zero);
    close(initial.post_default_hazard_rate.val, 0.04, 0.);
    close(initial.cds_spread_jump_bps.val, 0., 0.);
    close(initial.cds_spread_jump_bps.d1[0], 200., 1e-12);
    close(
        price(1e-200, c(2.), c(0.6)).post_default_hazard_rate.val,
        0.03,
        1e-15,
    );
    close(
        price(0.6, zero, c(0.6)).post_default_hazard_rate.d1[0],
        0.02 * (1. + 0.6_f64.ln()),
        1e-15,
    );
    assert!(
        price(0., c(1.), c(0.6))
            .post_default_hazard_rate
            .val
            .is_nan()
    );
}

#[test]
fn gpl_cluster_rates_are_per_name_in_a_hundred_name_pool() {
    let spec = BrigoPallaviciniTorresettiGplCdoSpec {
        idiosyncratic_poisson_intensity: 0.012,
        sector_cluster_poisson_intensity: 0.0045,
        systemic_armageddon_intensity: 0.0012,
        portfolio_loss_given_default: 0.60,
        senior_tranche_attachment: 0.15,
    };
    let report = evaluate_brigo_pallavicini_torresetti_gpl_cdo(&spec);
    let mean = 1.2 * 0.01 + 0.45 * 0.08 + 0.12 * 0.35;
    close(report.expected_portfolio_loss_bps, 1e4 * 0.60 * mean, 1e-12);
    let clusters = 0.45 * 0.08_f64.powi(2) + 0.12 * 0.35_f64.powi(2);
    close(
        report.cluster_loss_variance_share,
        clusters / (clusters + 1.2 * 0.01_f64.powi(2)),
        1e-15,
    );
    assert!(report.senior_tranche_par_spread_bps.is_nan());
    assert!(report.implied_base_correlation_steepness.is_nan());
    let flat = BrigoPallaviciniTorresettiGplCdoSpec {
        idiosyncratic_poisson_intensity: 0.,
        sector_cluster_poisson_intensity: 0.,
        systemic_armageddon_intensity: 0.,
        ..spec
    };
    let q = evaluate_brigo_pallavicini_torresetti_gpl_cdo(&flat);
    assert_eq!(q.expected_portfolio_loss_bps, 0.);
    assert_eq!(q.senior_tranche_par_spread_bps, 0.);
    assert!(q.cluster_loss_variance_share.is_nan());
    let c = Dual2::<1>::from_value;
    let single =
        evaluate_brigo_pallavicini_torresetti_gpl_cdo(&BrigoPallaviciniTorresettiGplCdoSpec {
            idiosyncratic_poisson_intensity: c(0.01),
            sector_cluster_poisson_intensity: Dual2::variable(0., 0),
            systemic_armageddon_intensity: c(0.),
            portfolio_loss_given_default: c(0.6),
            senior_tranche_attachment: c(0.6),
        });
    close(single.expected_portfolio_loss_bps.d1[0], 48000., 1e-11);
    close(single.cluster_loss_variance_share.d1[0], 6400., 1e-11);
    close(single.senior_tranche_par_spread_bps.val, 0., 0.);
}

fn ou<T: Real>(k: T) -> T {
    let c = T::from_f64;
    evaluate_duffie_saita_wang_stochastic_covariate_survival(
        &DuffieSaitaWangMultiPeriodDefaultSpec {
            baseline_log_hazard_beta0: c(-2.4),
            initial_distance_to_default_dd0: c(2.6),
            long_run_distance_to_default_bar: c(2.2),
            dd_mean_reversion_kappa: k,
            dd_volatility_sigma: c(0.45),
            dd_hazard_loading_beta_d: c(0.85),
            horizon_years_t: c(3.),
        },
    )
    .expected_cumulative_hazard
}

#[test]
fn ou_expected_cumulative_hazard_integrates_the_lognormal_marginals() {
    close(ou(0.38), 0.036446192072315836, 1e-14);
    close(ou(1e-8), 0.03338488393356372, 1e-14);
    let x = 0.5 * (0.85_f64 * 0.45).powi(2);
    close(
        ou(0.),
        (-2.4_f64 - 0.85 * 2.6).exp() * (x * 3.).exp_m1() / x,
        1e-14,
    );
}

fn ericsson<T: Real>(v: T, b: T, sigma: T) -> EricssonRenebyCorporateSecurityMetrics<T> {
    evaluate_ericsson_reneby_barrier_corporate_security(&EricssonRenebyCorporateSecuritySpec {
        firm_asset_value: v,
        default_barrier_value: b,
        asset_volatility: sigma,
        risk_free_rate: T::from_f64(0.042),
        debt_maturity_years: T::from_f64(5.),
    })
}

#[test]
fn barrier_claims_match_integrated_killed_density_and_cash_units() {
    // Integrate the Gaussian terminal log-distance density less its
    // reflected image over surviving paths, with strike 1.12 times barrier.
    for scale in [1., 0.01, 100.] {
        let v = ericsson(100. * scale, 58. * scale, 0.24);
        close(v.first_passage_default_prob, 0.2726021937134121, 2e-14);
        close(
            v.down_and_out_equity_value / scale,
            47.55229337663882,
            2e-12,
        );
        close(
            v.risky_debt_value / scale,
            58. * 1.12 * (-0.21_f64).exp() * (1. - 0.45 * v.first_passage_default_prob),
            2e-12,
        );
    }
    let hit = ericsson(58., 58., 0.24);
    assert_eq!(
        (
            hit.first_passage_default_prob,
            hit.down_and_out_equity_value
        ),
        (1., 0.)
    );
}

#[test]
fn vasicek_variance_uses_joint_default_probability_and_total_variance() {
    // At median thresholds the default covariance is asin(rho)/(2 pi).
    // The total variance stays differentiable at independence.
    let c = Dual2::<1>::from_value;
    for rho in [0., 1e-22, 1e-12, 0.5, 1.0_f64.next_down()] {
        let pool = FingerCreditMetricsGranularityCdoSpec {
            obligor_default_probability: c(0.5),
            asset_factor_correlation: Dual2::variable(rho, 0),
            effective_obligor_count: c(125.),
            senior_tranche_attachment: c(0.3),
            loss_given_default: c(0.60),
        };
        let report = evaluate_finger_one_factor_creditmetrics_cdo_granularity(&pool);
        let cov = rho.asin() / std::f64::consts::TAU;
        let std = 0.6 * cov.sqrt();
        let gran = 0.36 * rho.acos() / (std::f64::consts::TAU * 125.);
        close(
            report.asymptotic_infinite_pool_loss_std.val,
            std,
            1e-13 * std,
        );
        close(
            report.finite_pool_granularity_variance.val,
            gran,
            1e-13 * gran,
        );
        let dvar = 0.36 * (124. / 125.) / (std::f64::consts::TAU * (1. - rho * rho).sqrt());
        let delta = dvar / (2. * (std * std + gran).sqrt());
        close(pool.finite_pool_loss_std().d1[0], delta, 1e-12 * delta);
    }
    for (p, rho, stddev, granularity) in [
        (0.042, 0.24, 0.03115003276755678, 0.00010811708366864112),
        (0.2, 0.8, 0.1790313735486654, 0.00020438213828222584),
        (0.01, 0., 0., 0.000028512),
    ] {
        let v = evaluate_finger_one_factor_creditmetrics_cdo_granularity(
            &FingerCreditMetricsGranularityCdoSpec {
                obligor_default_probability: p,
                asset_factor_correlation: rho,
                effective_obligor_count: 125.,
                senior_tranche_attachment: 0.1,
                loss_given_default: 0.60,
            },
        );
        close(v.asymptotic_infinite_pool_loss_std, stddev, 3e-13);
        close(v.finite_pool_granularity_variance, granularity, 1e-15);
        close(
            stddev * stddev + 125. * granularity,
            0.36 * p * (1. - p),
            2e-13,
        );
    }
}

#[test]
fn near_independent_pool_retains_the_fourth_correlation_derivative() {
    use ql_ad::Jet1;
    type J = Jet1<Jet1<Dual2<1>>>;
    let c = J::from_f64;
    let v = evaluate_finger_one_factor_creditmetrics_cdo_granularity(
        &FingerCreditMetricsGranularityCdoSpec {
            obligor_default_probability: c(0.1),
            asset_factor_correlation: J::variable(Jet1::variable(Dual2::variable(0., 0))),
            effective_obligor_count: c(125.),
            senior_tranche_attachment: c(0.3),
            loss_given_default: c(0.6),
        },
    );
    // At independence, d⁴Φ₂(x,x;ρ)/dρ⁴ = φ(x)² (x³ − 3x)².
    close(
        v.finite_pool_granularity_variance.dv.dv.d2[0][0],
        -0.0002685163111497056,
        3e-18,
    );
}

#[test]
fn structural_probit_and_sector_loss_equal_one_factor_limits() {
    let v =
        evaluate_pykhtin_multi_factor_gaussian_copula_granularity_cdo(&PykhtinMultiFactorCdoSpec {
            portfolio_default_probability: 0.025,
            intra_sector_correlation: 0.24,
            inter_sector_correlation: 0.55,
            effective_sector_count: 6.,
            effective_obligor_count: 160.,
        });
    close(v.effective_single_factor_correlation, 0.15, 1e-14);
    close(v.single_factor_tail_loss, 0.12234835371890034, 1e-13);
    // Central differences of phi(z)*Var(L|z)/L'(z) with conditional
    // joint probabilities obtained by one-dimensional Gaussian quadrature.
    close(
        v.multi_factor_granularity_adjustment,
        0.007884062467143405,
        1e-11,
    );
    let hpw = evaluate_hull_predescu_white_structural_passage_cdo_tranche(
        &HullPredescuWhiteStructuralCdoSpec {
            unconditional_default_prob: 0.025,
            baseline_asset_correlation: 0.15,
            systemic_stress_corr_increment: 0.,
            systemic_factor_realization: -3.090232306167813,
            attachment_point: 0.1,
            loss_given_default: 0.6,
        },
    );
    close(
        hpw.conditional_portfolio_loss,
        v.single_factor_tail_loss,
        1e-13,
    );
    let g = evaluate_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo(
        &GordyAsrfPortfolioInvariantCdoSpec {
            unconditional_default_probability: 0.02,
            loss_given_default: 0.6,
            systemic_asset_correlation: 0.18,
            herfindahl_exposure_index: 0.012,
            systematic_lgd_sensitivity: 0.,
        },
    );
    close(
        g.asymptotic_conditional_tail_loss,
        0.12363975319670256,
        1e-13,
    );
    close(g.herfindahl_granularity_addon, 0.013208912595141129, 1e-11);
    let irb = irb(0.02, 0.6, 0.18, 0.999, 1., 0.012);
    close(
        irb.total_granularity_adjusted_capital,
        g.total_finite_portfolio_capital,
        1e-13,
    );
}

fn irb<T: Real>(
    p: T,
    lgd: T,
    rho: T,
    alpha: T,
    m: T,
    h: T,
) -> VasicekGordyAsrfIrbGranularityReport<T> {
    evaluate_vasicek_gordy_asrf_irb_capital_granularity_adjustment(
        &VasicekGordyAsrfIrbGranularitySpec {
            unconditional_pd: p,
            downturn_lgd: lgd,
            asset_correlation_rho: rho,
            confidence_level_alpha: alpha,
            effective_maturity_years_m: m,
            herfindahl_concentration_index_h: h,
        },
    )
}

#[test]
fn irb_uses_resolved_pd_lgd_and_effective_maturity_including_subyear_exposures() {
    type D = Dual2<2>;
    let c = D::from_value;
    let p = D::variable(0.7, 0);
    let m = D::variable(1., 1);
    let a = irb(p, c(0.45), c(0.12), c(0.999), m, c(0.012));
    close(a.expected_credit_loss_el.val, 0.315, 1e-16);
    close(
        a.total_granularity_adjusted_capital.val,
        0.12556235901212884,
        3e-15,
    );
    close(
        a.total_granularity_adjusted_capital.d1[0],
        -0.33026365134668846,
        5e-14,
    );
    close(a.implied_rwa_density_pct.val, 156.95294876516105, 2e-12);
    // At M=1 the multiplier equals one for every PD, but the M derivative remains live.
    let ma = a.basel_maturity_adjustment_factor;
    assert_eq!((ma.val, ma.d1[0], ma.d2[0][0]), (1., 0., 0.));
    assert!(ma.d1[1] > 0.);
    let b = irb(0.01, 0.45, 0.18, 0.999, 0.5, 0.012);
    close(
        b.basel_maturity_adjustment_factor,
        0.9133968330253906,
        2e-15,
    );
    close(
        b.asymptotic_irb_unexpected_loss_capital,
        0.04977771123126224,
        2e-15,
    );
    // LGD is a multiplier, including at the zero-loss boundary.
    let lgd = D::variable(0., 0);
    let z = irb(c(0.01), lgd, c(0.18), c(0.999), c(0.5), c(0.012));
    assert_eq!(z.expected_credit_loss_el.val, 0.);
    assert_eq!(z.implied_rwa_density_pct.val, 0.);
    close(
        z.total_granularity_adjusted_capital.d1[0] * 0.45,
        b.total_granularity_adjusted_capital,
        1e-15,
    );
}

#[test]
fn irb_and_portfolio_loss_law_share_quantiles_and_resolve_small_capital() {
    for (p, rho, alpha) in [
        (0.01, 0.01, 0.99999),
        (0.02, 0.92, 0.85),
        (0.7, 0.12, 0.999),
        (0.25, 1., 0.75),
        (0.25, 1., 0.75_f64.next_up()),
        (0.02, 0., 0.999),
    ] {
        let q = GaussianLhpLossLaw::new(p, 0., rho)
            .unwrap()
            .quantile(0., 1., alpha)
            .unwrap();
        let r = irb(p, 0.45, rho, alpha, 1., 0.);
        close(r.conditional_stressed_default_rate_q, q, 3e-15);
        close(r.total_granularity_adjusted_capital, 0.45 * (q - p), 3e-15);
    }
    // Independent inverse-erf evaluations of CRE31.5 with H=0.
    for (p, rho, m, expected) in [
        (1e-12, 0.239999999994, 1., 5.380848367748763e-11),
        (1_f64.next_down(), 0.12, 3., 5.139381260814661e-17),
        (0.01, 1e-48, 1., 3.70625898895671e-26),
        (4e-6, 0.18, 3., 0.003491756385499164),
    ] {
        close(
            irb(p, 0.45, rho, 0.999, m, 0.).total_granularity_adjusted_capital / expected,
            1.,
            2e-13,
        );
    }
    let tail = irb(0.75, 0.45, 0.18, 1e-130, 1., 0.);
    close(
        tail.conditional_stressed_default_rate_q / 9.723963939745295e-27,
        1.,
        2e-13,
    );
    let rare = irb(1e-300, 0.45, 1e-18, 0.99, 1., 0.);
    close(
        rare.total_granularity_adjusted_capital / 3.881121295951339e-308,
        1.,
        2e-13,
    );
}

#[test]
fn irb_near_perfect_correlation_keeps_complementary_probit_risk() {
    use ql_ad::Jet1;
    type J = Jet1<Jet1<Dual2<1>>>;
    let c = J::from_f64;
    // Independent inverse-erf differentiation with 102 decimal digits.
    let p = J::variable(Jet1::variable(Dual2::variable((1. - 0.9_f64).next_up(), 0)));
    let v = irb(p, c(0.45), c(1_f64.next_down()), c(0.9), c(1.), c(0.012));
    let q = v.conditional_stressed_default_rate_q;
    close(q.val(), 0.5000000003004762, 1e-16);
    close(q.v.v.d2[0][0] / -1663287941.5614264, 1., 5e-14);
    close(q.dv.dv.d2[0][0] / 2.8414249582152666e27, 1., 5e-14);
}

#[test]
fn irb_undefined_multipliers_do_not_turn_into_ordinary_capital() {
    let defaulted = irb(1., 0.45, 0.12, 0.999, 1., 0.);
    assert_eq!(defaulted.expected_credit_loss_el, 0.45);
    assert!(defaulted.implied_rwa_density_pct.is_nan());
    assert_eq!(
        irb(0., 0.45, 0.12, 0.999, 1., 0.).implied_rwa_density_pct,
        0.
    );
    let independent = irb(0.1, 0.45, 0., 0.999, 1., 0.02);
    assert_eq!(independent.asymptotic_irb_unexpected_loss_capital, 0.);
    assert!(independent.finite_pool_granularity_adjustment_ga.is_nan());
    for pd in [1e-12, 2.9272443102476565e-6] {
        assert_eq!(
            irb(pd, 0.45, 0.18, 0.999, 1., 0.).basel_maturity_adjustment_factor,
            1.
        );
        assert!(
            irb(pd, 0.45, 0.18, 0.999, 3., 0.)
                .implied_rwa_density_pct
                .is_nan()
        );
    }
    let c = Dual2::<1>::from_value;
    for pd in [0., 2.9272443102476565e-6] {
        let r = irb(
            c(pd),
            c(0.45),
            c(0.18),
            c(0.999),
            Dual2::variable(1., 0),
            c(0.),
        );
        assert_eq!(r.basel_maturity_adjustment_factor.val, 1.);
        assert!(r.basel_maturity_adjustment_factor.d1[0].is_nan());
        assert!(r.total_granularity_adjusted_capital.val.is_finite());
    }
    for (p, l, r, a, m, h) in [
        (-0.1, 0.4, 0.2, 0.99, 1., 0.01),
        (0.1, 1.1, 0.2, 0.99, 1., 0.01),
        (0.1, 0.4, 1.2, 0.99, 1., 0.01),
        (0.1, 0.4, 0.2, 1., 1., 0.01),
        (0.1, 0.4, 0.2, 0.99, 0., 0.01),
        (0.1, 0.4, 0.2, 0.99, 1., -0.01),
    ] {
        assert!(irb(p, l, r, a, m, h).implied_rwa_density_pct.is_nan());
    }
}

#[test]
fn granularity_tail_survives_a_vanishing_conditional_density() {
    // Differentiate the conditional variance times the factor density,
    // divided by the conditional loss slope (Emmer–Tasche, eq. 2.7).
    for (rho, expected) in [
        (0.99999, 1.5549763259445154e-7),
        (0.9999999999999, 1.5554560703505309e-15),
    ] {
        let v = irb(0.01, 0.45, rho, 0.999, 1., 0.012);
        let g = evaluate_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo(
            &GordyAsrfPortfolioInvariantCdoSpec {
                unconditional_default_probability: 0.01,
                loss_given_default: 0.45,
                systemic_asset_correlation: rho,
                herfindahl_exposure_index: 0.012,
                systematic_lgd_sensitivity: 0.,
            },
        );
        close(
            v.finite_pool_granularity_adjustment_ga / expected,
            1.,
            5e-14,
        );
        close(g.herfindahl_granularity_addon / expected, 1., 5e-14);
    }
}

#[test]
fn identical_sector_factors_retain_exact_single_factor_granularity_risk() {
    let c = Dual2::<1>::from_value;
    for (pd, rho) in [(0.01, 0.6), ((1. - 0.999_f64).next_up(), 1_f64.next_down())] {
        let p = Dual2::variable(pd, 0);
        let many = evaluate_pykhtin_multi_factor_gaussian_copula_granularity_cdo(
            &PykhtinMultiFactorCdoSpec {
                portfolio_default_probability: p,
                intra_sector_correlation: c(rho),
                inter_sector_correlation: c(1.),
                effective_sector_count: c(7.),
                effective_obligor_count: c(1e18),
            },
        );
        let one = irb(p, c(0.6), c(rho), c(0.999), c(1.), c(1. / 1e18));
        for (lhs, rhs) in [
            (
                many.single_factor_tail_loss,
                one.conditional_stressed_default_rate_q * 0.6,
            ),
            (
                many.multi_factor_granularity_adjustment,
                one.finite_pool_granularity_adjustment_ga,
            ),
        ] {
            assert_eq!((lhs.val, lhs.d1, lhs.d2), (rhs.val, rhs.d1, rhs.d2));
        }
    }
}

#[test]
fn pykhtin_preserves_name_and_sector_residual_variances() {
    // Independent integration of Plackett's correlation derivative.
    let high = 1_f64.next_down();
    for (p, intra, inter, loss, adjustment) in [
        (
            1. - 0.999,
            high,
            high,
            0.29999999522720044,
            3.330212785331487e-10,
        ),
        (0.3, high, 0.25, 0.5994811420676329, 0.11698284512369722),
        (
            0.3,
            1. - 2_f64.powi(-38),
            0.99999,
            0.6,
            5.543228818854308e-7,
        ),
    ] {
        let r = evaluate_pykhtin_multi_factor_gaussian_copula_granularity_cdo(
            &PykhtinMultiFactorCdoSpec {
                portfolio_default_probability: p,
                intra_sector_correlation: intra,
                inter_sector_correlation: inter,
                effective_sector_count: 2.,
                effective_obligor_count: 125.,
            },
        );
        close(r.single_factor_tail_loss, loss, 5e-15);
        close(r.multi_factor_granularity_adjustment, adjustment, 5e-15);
    }

    fn charge<T: Real>(p: T) -> T {
        let c = T::from_f64;
        evaluate_pykhtin_multi_factor_gaussian_copula_granularity_cdo(&PykhtinMultiFactorCdoSpec {
            portfolio_default_probability: p,
            intra_sector_correlation: c(1. - 2_f64.powi(-38)),
            inter_sector_correlation: c(0.99999),
            effective_sector_count: c(2.),
            effective_obligor_count: c(125.),
        })
        .multi_factor_granularity_adjustment
    }
    use ql_ad::Jet1;
    type J = Jet1<Jet1<Dual2<1>>>;
    let v = charge(J::variable(Jet1::variable(Dual2::variable(0.3, 0))));
    close(v.dv.dv.d2[0][0], 0.0004755011874980883, 1e-16);
    let tape = TapeScope::guard_with_hessian();
    let p = TapeScope::with_active(|t| t.input(0.3));
    let a = charge(p);
    let (_, d, h) = tape.stop().unwrap().value_grad_and_hessian(&a, &[p]);
    close(d[0], -1.1986036232339228e-6, 1e-18);
    close(h[0][0], 5.00612515043802e-6, 1e-18);
}

fn markov_tranche<T: Real>(
    [h0, h1, a, b, p, k, d, g, r, t]: [T; 10],
) -> GrazianoRogersMarkovCdoMetrics<T> {
    evaluate_graziano_rogers_markov_cdo_tranche(&GrazianoRogersMarkovCdoSpec {
        calm_regime_intensity: h0,
        stressed_regime_intensity: h1,
        transition_rate_to_stressed: a,
        transition_rate_to_calm: b,
        initial_stressed_regime_prob: p,
        attachment_point: k,
        detachment_point: d,
        loss_given_default: g,
        risk_free_rate: r,
        maturity_years: t,
    })
}

#[test]
fn regime_legs_match_poisson_redraws_and_partition_the_index() {
    // Redraw the state at Poisson rate q01+q10. Given n draws, time
    // spent in m stressed spacings has a Beta(m,n+1−m) distribution,
    // with atoms at the two endpoints. Integrate the layer over this
    // mixture and discount its cumulative increments by parts.
    let mut s = [0.012, 0.085, 0.25, 0.85, 0.18, 0.03, 0.07, 0.6, 0.035, 5.];
    for [rate, pv01, protection] in [
        [0.035, 3.2018922374280203, 0.6028822829460041],
        [-0.03, 3.689850695624464, 0.7228859900912596],
        [0., 3.452630277644473, 0.6642086788901758],
    ] {
        s[8] = rate;
        let x = markov_tranche(s);
        close(x.markov_tranche_spread_bps * pv01 / 1e4, protection, 2e-13);
        close(x.regime_switching_convexity_bps, -3357.9132110982423, 1e-9);
    }
    let (mut loss, mut fees) = (0., 0.);
    for pair in [0., 0.03, 0.07, 0.12, 0.6].windows(2) {
        s[5] = pair[0];
        s[6] = pair[1];
        let x = markov_tranche(s);
        let paid = x.expected_tranche_loss_fraction * (pair[1] - pair[0]);
        loss += paid;
        fees += paid * 1e4 / x.markov_tranche_spread_bps;
    }
    close(loss, 0.07658654802829874, 2e-13);
    // 0.6 times the sum of 20 quarterly survival factors from a
    // two-state killed matrix exponential, times the accrual fraction.
    close(fees, 2.796741500166384, 2e-12);
}

#[test]
fn regime_spread_keeps_rate_switching_and_strike_risk() {
    let c = Dual2::<1>::from_value;
    let input = [0.012, 0.085, 0.25, 0.85, 0.18, 0.03, 0.07, 0.6, 0.035, 5.];
    // Five-point finite differences of the independent Beta mixture.
    for (i, slope, curvature) in [
        (2, 4914.96110246, -4464.85),
        (5, -35019.7262384, -738918.89),
        (8, -1161.8941196, 374.33344),
    ] {
        let mut p = input.map(c);
        p[i] = Dual2::variable(input[i], 0);
        let spread = markov_tranche(p).markov_tranche_spread_bps;
        close(spread.d1[0], slope, 3e-7);
        close(spread.d2[0][0], curvature, 0.02);
    }
    // For a flat hazard h the whole-LGD spread per year is
    // h·expm1((r+h)Δ)/((r+h)Δ), including the removable r=−h limit.
    let mut p = [0.2, 0.2, 0., 0., 0., 0., 0.6, 0.6, -0.2, 5.].map(c);
    p[8] = Dual2::variable(-0.2, 0);
    let s = markov_tranche(p).markov_tranche_spread_bps;
    close(s.val, 2000., 2e-11);
    close(s.d1[0], 250., 3e-10);
    close(s.d2[0][0], 2000. / 48., 2e-9);
    // At fast switching the average annual hazard tends to .03025.
    // Discount active protection between the deterministic strike hits.
    let mut fast = input;
    fast[2] = 1e5;
    fast[3] = 3e5;
    close(
        markov_tranche(fast).markov_tranche_spread_bps,
        3462.9429967710225,
        0.003,
    );
    let mut bad = input;
    bad[4] = 1.01;
    assert!(markov_tranche(bad).markov_tranche_spread_bps.is_nan());
}

fn structural_layer<T: Real>(
    [p, rho, inc, z, a, g]: [T; 6],
) -> HullPredescuWhiteStructuralCdoMetrics<T> {
    evaluate_hull_predescu_white_structural_passage_cdo_tranche(
        &HullPredescuWhiteStructuralCdoSpec {
            unconditional_default_prob: p,
            baseline_asset_correlation: rho,
            systemic_stress_corr_increment: inc,
            systemic_factor_realization: z,
            attachment_point: a,
            loss_given_default: g,
        },
    )
}

#[test]
fn structural_single_monitor_clips_loss_and_accrues_midperiod() {
    let none = structural_layer([0.02, 0.15, 0., 0., 0.3, 0.1]);
    assert_eq!(none.structural_tranche_expected_loss, 0.);
    assert_eq!(none.structural_tranche_spread_bps, 0.);
    let full = structural_layer([0.3, 0., 0., 0., 0.1, 0.6]);
    assert_eq!(full.structural_tranche_expected_loss, 1.);
    assert_eq!(full.structural_tranche_spread_bps, 4000.);
    let high = structural_layer([0.5, 0.96, 0.03, 1., 0.03, 0.6]);
    close(high.effective_structural_correlation, 0.99, 1e-15);
    assert_eq!(high.structural_tranche_expected_loss, 0.);
    let bad = structural_layer([0.5, 0.96, 0.1, 1., 0.03, 0.6]);
    assert!(bad.structural_tranche_spread_bps.is_nan());
    // At p=ρ=1/2 the conditional PD is Φ(−Z).
    let c = Dual2::<1>::from_value;
    let x = structural_layer([
        c(0.5),
        c(0.3),
        c(0.2),
        Dual2::variable(0., 0),
        c(0.28),
        c(0.6),
    ]);
    let slope = -15. / std::f64::consts::TAU.sqrt();
    let spread = x.structural_tranche_spread_bps;
    close(x.structural_tranche_expected_loss.val, 0.5, 2e-15);
    close(spread.val, 1000. / 0.75, 1e-11);
    close(spread.d1[0], 2000. * slope / 0.75_f64.powi(2), 2e-10);
    close(
        spread.d2[0][0],
        2000. * slope * slope / 0.75_f64.powi(3),
        2e-9,
    );
}

fn regime<T: Real>(a: T, b: T, shock: T) -> GrazianoRogersMarkovCdoMetrics<T> {
    let c = T::from_f64;
    markov_tranche([
        shock * 0.001 + 0.012,
        c(0.085),
        a,
        b,
        c(0.18),
        shock * 0.002 + 0.03,
        shock * 0.004 + 0.07,
        c(0.60),
        c(0.035),
        c(5.),
    ])
}

#[test]
fn markov_loss_includes_switching_during_survival() {
    for (a, b, mean, tranche) in [
        (0.25, 0.85, 0.07658654802829874, 0.6642086788901753),
        (1., 1., 0.12227542993437251, 0.9680427849484563),
        (0., 0., 0.06604471268252607, 0.28129623691374067),
        (1e4, 3e4, 0.08422021152798, 1.),
    ] {
        let v = regime(a, b, 0.);
        close(v.expected_portfolio_loss, mean, 1e-13);
        close(v.expected_tranche_loss_fraction, tranche, 2e-12);
    }
}

fn frey<T: Real>(baseline: T, interaction: T, fraction: T, lgd: T) -> T {
    evaluate_frey_backhaus_interacting_intensity_cdo(&FreyBackhausInteractingCdoSpec {
        baseline_default_intensity: baseline,
        contagion_interaction_alpha: interaction,
        current_default_fraction: fraction,
        tranche_attachment_point: T::from_f64(0.07),
        loss_given_default: lgd,
    })
    .expected_5y_portfolio_loss_fraction
}

#[test]
fn mean_field_feedback_is_independent_of_lgd_and_keeps_absorbing_states() {
    let current = 0.04;
    for lgd in [0.35, 0.6, 0.9] {
        let base = 0.018;
        let alpha = 0.24;
        let end = frey(base, alpha, current, lgd) / lgd;
        // The odds (baseline + alpha*m)/(1-m) grow at rate baseline+alpha.
        let odds = |m| (base + alpha * m) / (1. - m);
        close(
            odds(end) / odds(current),
            ((base + alpha) * 5_f64).exp(),
            2e-14,
        );
        close(
            frey(base, 0., current, lgd),
            lgd * (1. - (1. - current) * (-base * 5.).exp()),
            1e-14,
        );
        close(
            frey(0., alpha, current, lgd),
            lgd * current / (current + (1. - current) * (-alpha * 5.).exp()),
            1e-14,
        );
        assert_eq!(frey(0., alpha, 0., lgd), 0.);
        assert_eq!(frey(0., 0., current, lgd), lgd * current);
    }
    let seed = Dual2::<1>::variable(0., 0);
    let c = Dual2::<1>::from_value;
    let y = frey(seed, c(0.), c(current), c(0.6));
    close(y.d1[0], 0.6 * (1. - current) * 5., 1e-14);
    close(y.d2[0][0], -0.6 * (1. - current) * 25., 1e-13);
}

#[test]
fn vanishing_shot_noise_keeps_arrival_and_impulse_derivatives() {
    let c = Dual2::<2>::from_value;
    let rate = Dual2::<2>::variable(0., 0);
    let size = Dual2::<2>::variable(0., 1);
    let v = mortensen(rate, size);
    let b = -(-1.75_f64).exp_m1() / 0.35;
    let survival = (-b * (0.012 * 0.85 + 0.010)).exp();
    close(
        v.five_year_default_probability.d2[0][1],
        survival * 0.85 * (5. - b) / 0.35,
        2e-13,
    );

    let zero = mortensen(rate, c(0.02));
    let small = mortensen(1e-8, 0.02);
    close(
        zero.mezzanine_tranche_spread_bps.d1[0],
        small.mezzanine_tranche_spread_bps / 1e-8,
        2e-4,
    );
    let q1 = mortensen(c(0.25), size).five_year_default_probability;
    close(q1.d1[1], survival * 0.85 * 0.25 * (5. - b) / 0.35, 2e-13);
    for tiny in [1e-18, 1e-80, 1e-240] {
        let x = mortensen(tiny, 0.02);
        close(
            x.mezzanine_tranche_spread_bps / tiny,
            zero.mezzanine_tranche_spread_bps.d1[0],
            1e-10,
        );
        close(
            x.implied_default_correlation / tiny,
            zero.implied_default_correlation.d1[0],
            1e-12,
        );
    }
}

fn smooth_cases<T: Real>(s: T) -> [T; 11] {
    let c = T::from_f64;
    let m = mortensen(s * 0.04 + 0.25, s * 0.003 + 0.02);
    let crt = chapovsky(
        s * 0.002 + 0.018,
        s * 0.002 + 0.032,
        s * 0.005 + 0.08,
        s * 0.001 + 0.03,
        s * 0.003 + 0.07,
    );
    let p =
        evaluate_pykhtin_multi_factor_gaussian_copula_granularity_cdo(&PykhtinMultiFactorCdoSpec {
            portfolio_default_probability: s * 0.002 + 0.025,
            intra_sector_correlation: s * 0.01 + 0.24,
            inter_sector_correlation: s * 0.02 + 0.55,
            effective_sector_count: s * 0.3 + 6.,
            effective_obligor_count: c(160.),
        });
    [
        duffie(
            s * 0.2 + 0.8,
            s * 0.01 + 0.15,
            s * 0.005 + 0.05,
            s * 0.1 + 5.,
        )
        .implied_default_event_correlation,
        duffie(
            s * 0.02 + 0.35,
            s * 0.0002 + 0.003,
            s * 0.0001 + 0.001,
            s * 0.1 + 5.,
        )
        .implied_default_event_correlation
            * 1e3,
        ou(s * 0.04 + 0.38),
        m.equity_tranche_spread_bps * 0.0001,
        m.mezzanine_tranche_spread_bps * 0.001,
        crt.expected_portfolio_loss_fraction,
        crt.expected_tranche_loss_fraction,
        ericsson(s * 4. + 100., s * 2.5 + 58., s * 0.02 + 0.24).down_and_out_equity_value * 0.01,
        regime(s * 0.02 + 0.25, s * 0.03 + 0.85, s).expected_tranche_loss_fraction,
        p.multi_factor_granularity_adjustment,
        frey(s * 0.002 + 0.018, s * 0.01 + 0.24, s * 0.005 + 0.04, c(0.6)),
    ]
}

#[test]
fn smooth_branch_delta_and_curvature_match_repricing_and_reverse_ad() {
    let h = 0.001;
    let [l, z, r] = [-h, 0., h].map(smooth_cases);
    let fw = smooth_cases(Dual2::<1>::variable(0., 0));
    let _guard = TapeScope::guard_with_capacity(8192);
    let input = TapeScope::with_active(|t| t.input(0.));
    let rv = smooth_cases(input);
    for j in 0..z.len() {
        close(fw[j].val, z[j], 5e-14);
        close(fw[j].d1[0], (r[j] - l[j]) / (2. * h), 3e-9);
        close(fw[j].d2[0][0], (r[j] - 2. * z[j] + l[j]) / (h * h), 3e-8);
        close(
            TapeScope::gradient_from(rv[j]).gradient(input),
            fw[j].d1[0],
            3e-13,
        );
    }
}

fn noisy_credit<T: Real>(y: T, a: T, r: T, t: T) -> DuffieLandoNoisyCreditReport<T> {
    evaluate_duffie_lando_noisy_accounting_credit_spread(&DuffieLandoNoisyCreditSpec {
        reported_log_distance_x_hat: y,
        initial_log_distance_x0: T::from_f64(0.55),
        asset_volatility_sigma: T::from_f64(0.25),
        risk_free_rate: T::from_f64(0.04),
        payout_rate_delta: T::from_f64(0.015),
        report_age_t0: T::from_f64(0.5),
        accounting_noise_std_a: a,
        recovery_rate: r,
        horizon_tau: t,
    })
}

#[test]
fn noisy_accounting_uses_the_surviving_posterior_and_signed_spread_difference() {
    // Integrate the prior density times the bridge survival probability
    // and observation likelihood directly in log distance.
    let x = noisy_credit(0.45, 0.18, 0.4, 2.);
    close(x.posterior_mean_distance, 0.4993909710729312, 2e-14);
    close(x.noisy_accounting_survival_prob, 0.8087813806202122, 2e-14);
    close(
        x.instantaneous_default_intensity,
        0.0013748687109051724,
        2e-16,
    );
    close(x.noisy_credit_spread_bps, 609.3195961387023, 3e-11);
    close(x.transparent_black_cox_spread_bps, 681.4798012349381, 3e-11);
    close(
        x.accounting_opacity_spread_premium_bps,
        -72.16020509623581,
        3e-11,
    );
    let known = noisy_credit(0.45, 0., 0.4, 2.);
    close(
        known.noisy_credit_spread_bps,
        x.transparent_black_cox_spread_bps,
        1e-12,
    );
    assert_eq!(known.accounting_opacity_spread_premium_bps, 0.);
    assert_eq!(known.instantaneous_default_intensity, 0.);
    assert_eq!(noisy_credit(0.45, 0.18, 1., 2.).noisy_credit_spread_bps, 0.);
    let short = noisy_credit(0.45, 0.18, 0.4, 0.);
    close(
        short.noisy_credit_spread_bps,
        6000. * x.instantaneous_default_intensity,
        1e-12,
    );
    assert_eq!(short.noisy_accounting_survival_prob, 1.);
    let tiny = noisy_credit(0.45, 0.18, 0.4, 1e-14);
    close(
        tiny.noisy_credit_spread_bps / short.noisy_credit_spread_bps,
        1.,
        1e-6,
    );
    let c = Dual2::<2>::from_value;
    let active = noisy_credit(
        Dual2::variable(0.45, 0),
        Dual2::variable(0.18, 1),
        c(0.4),
        c(2.),
    );
    close(
        active.noisy_credit_spread_bps.d1[0],
        -1488.46738354223,
        1e-7,
    );
    close(active.noisy_credit_spread_bps.d1[1], -376.73009966397, 1e-7);
    close(active.noisy_credit_spread_bps.d2[0][0], 2888.2391395, 8e-5);
    close(active.noisy_credit_spread_bps.d2[1][1], 2239.2018470, 8e-5);
}

fn leland<T: Real>(v: T, c: T, p: T, t: T, r: T, sigma: T) -> DuffieSingletonLelandToftReport<T> {
    evaluate_duffie_singleton_leland_toft_capital_structure(&DuffieSingletonLelandToftSpec {
        unlevered_asset_value: v,
        annual_coupon_c: c,
        debt_principal_p: p,
        rollover_maturity_t: t,
        corporate_tax_rate: T::from_f64(0.25),
        bankruptcy_cost_alpha: T::from_f64(0.2),
        asset_payout_rate: T::from_f64(0.02),
        risk_free_rate: r,
        asset_volatility: sigma,
    })
}

#[test]
fn leland_toft_uniform_debt_book_and_equity_smooth_pasting() {
    // Independently average the individual bonds in eq. (3) and solve
    // the boundary derivative from the finite-maturity hitting law.
    let x = leland(100., 5., 80., 5., 0.03, 0.2);
    close(x.endogenous_default_boundary_vb, 66.72058852786425, 2e-11);
    close(x.risky_debt_fair_value, 80.26630915399991, 2e-11);
    close(x.endogenous_equity_value, 24.696838425714162, 2e-11);
    close(x.arrow_debreu_default_pv, 0.6672058852786427, 2e-13);
    let hit = leland(30., 5., 80., 5., 0.03, 0.2);
    assert_eq!(hit.arrow_debreu_default_pv, 1.);
    assert_eq!(hit.tax_shield_present_value, 0.);
    close(hit.risky_debt_fair_value, 24., 1e-14);
    assert_eq!(hit.endogenous_equity_value, 0.);
    let b = x.endogenous_default_boundary_vb;
    let delta = 1e-4;
    let above = leland(b + delta, 5., 80., 5., 0.03, 0.2);
    assert!(above.endogenous_equity_value >= 0. && above.endogenous_equity_value / delta < 1e-5);
    close(
        leland(100., 0., 80., 5., 0.03, 0.2).risky_debt_fair_value,
        70.36183791054515,
        2e-11,
    );
    let large = leland(1e8, 5., 80., 5., 0.03, 0.2);
    let a = -(-0.15_f64).exp_m1() / 0.15;
    close(
        large.risky_debt_fair_value,
        80. * a + 5. / 0.03 * (1. - a),
        2e-11,
    );
    let tiny = leland(100., 5., 80., 1e-8, 0.03, 0.2);
    close(tiny.endogenous_default_boundary_vb, 99.997467322359, 1e-10);
    let c = Dual2::<2>::from_value;
    let y = leland(
        c(100.),
        c(5.),
        c(80.),
        Dual2::variable(5., 0),
        c(0.03),
        Dual2::variable(0.2, 1),
    );
    close(
        y.endogenous_default_boundary_vb.d1[0],
        -1.62030323774687,
        2e-9,
    );
    close(y.risky_debt_fair_value.d1[1], -46.79868519358, 3e-8);
    close(y.risky_debt_fair_value.d2[1][1], 79.223860775, 5e-5);
}

#[test]
fn structural_reports_agree_on_units_and_restore_failed_tapes() {
    // The instrument reports hazard in basis points. The capital-structure
    // API takes log distance directly and quotes instantaneous hazard per year.
    let instrument = ql_instruments::evaluate_duffie_lando_imperfect_information_credit(
        &ql_instruments::DuffieLandoImperfectInformationCreditSpec {
            initial_asset_value: 100. * 0.55_f64.exp(),
            default_barrier_value: 100.,
            noisy_reported_log_distance_y: -0.15,
            asset_volatility: 0.25,
            accounting_noise_std_a: 0.18,
            risk_free_rate: 0.04,
            asset_payout_rate: 0.015,
            observation_elapsed_years_t0: 0.5,
            bond_maturity_years: 2.,
            recovery_rate: 0.4,
        },
    )
    .unwrap();
    let x = noisy_credit(-0.15, 0.18, 0.4, 2.);
    close(
        x.noisy_credit_spread_bps,
        instrument.implied_credit_spread_bps,
        2e-11,
    );
    close(
        x.instantaneous_default_intensity,
        instrument.duffie_lando_hazard_rate_bps * 1e-4,
        2e-14,
    );
    let _guard = TapeScope::guard_with_capacity(8192);
    let asset = TapeScope::with_active(|t| t.input(1.));
    let c = ql_ad::TapeVar::from_f64;
    let before = TapeScope::with_active(|t| t.len());
    // On immediate default with 100% liquidation cost the current
    // yield on zero-valued debt cannot be quoted.
    assert!(
        try_evaluate_duffie_singleton_leland_toft_capital_structure(
            &DuffieSingletonLelandToftSpec {
                unlevered_asset_value: asset,
                annual_coupon_c: c(5.),
                debt_principal_p: c(80.),
                rollover_maturity_t: c(5.),
                corporate_tax_rate: c(0.25),
                bankruptcy_cost_alpha: c(1.),
                asset_payout_rate: c(0.02),
                risk_free_rate: c(0.03),
                asset_volatility: c(0.2),
            }
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let price = noisy_credit(asset * 0.45, c(0.18), c(0.4), c(2.)).noisy_credit_spread_bps;
    close(
        TapeScope::gradient_from(price).gradient(asset),
        -1488.46738354223 * 0.45,
        1e-7,
    );
}

#[test]
fn hawkes_dashboard_layers_recover_the_fixed_mark_poisson_law() {
    // At zero excitation both reports are slices of the same Poisson law.
    // Differentiate the horizon as well as pricing each level.
    let c = Dual2::<1>::from_value;
    let t = Dual2::<1>::variable(5., 0);
    let hazard = c(0.035);
    for mark in [0.6, 0.5, 0.3, 0.12] {
        let egg = evaluate_errais_giesecke_goldberg_hawkes_contagion_credit_loss(
            &ErraisGieseckeGoldbergHawkesCreditSpec {
                initial_default_intensity_lambda0: hazard,
                long_run_baseline_intensity_mu: hazard,
                mean_reversion_speed_kappa: c(1.4),
                self_exciting_contagion_impact_delta: c(0.),
                expected_loss_per_default_ell: c(mark),
                horizon_years_t: t,
                tranche_detachment_fraction_d: c(0.41),
            },
        );
        let ags = evaluate_azizpour_giesecke_schwenkler_default_clustering(
            &AzizpourGieseckeSchwenklerDefaultClusteringSpec {
                baseline_macro_intensity_lambda0: hazard,
                latent_frailty_intensity_y: c(0.),
                contagion_self_excitation_delta: c(0.),
                contagion_decay_speed_kappa: c(1.4),
                recent_default_cluster_shock_n: c(0.),
                loss_given_default_lgd: c(mark),
                senior_tranche_attachment_k: c(0.41),
                horizon_years_t: t,
            },
        );
        let mut p = (-hazard * t).exp();
        let (mut equity, mut senior) = (c(0.), c(0.));
        for n in 1..=35 {
            p = p * hazard * t / (n as f64);
            let level = (n as f64 * mark).min(1.);
            equity += p * level.min(0.41);
            senior += p * (level - 0.41).max(0.);
        }
        let charge = egg.contagion_adjusted_tranche_risk_charge;
        assert!((0. ..=0.41).contains(&charge.val));
        assert_eq!(ags.contagion_frailty_clustering_share.val, 0.);
        for error in [
            charge - equity,
            ags.senior_tranche_clustered_loss_bps * t / 10_000. - senior,
        ] {
            assert!(
                error.val.abs() < 2e-15
                    && error.d1[0].abs() < 2e-15
                    && error.d2[0][0].abs() < 2e-15,
                "{mark} {error:?}"
            );
        }
    }
}

#[test]
fn contagion_reports_retain_the_supplied_jump_and_conditional_intensity() {
    let c = Dual2::<1>::from_value;
    let k = 0.2;
    let t = 5.;
    let mu = 0.035;
    let count = |jump| {
        evaluate_azizpour_giesecke_schwenkler_default_clustering(
            &AzizpourGieseckeSchwenklerDefaultClusteringSpec {
                baseline_macro_intensity_lambda0: c(mu),
                latent_frailty_intensity_y: c(0.),
                contagion_self_excitation_delta: Dual2::variable(jump, 0),
                contagion_decay_speed_kappa: c(k),
                recent_default_cluster_shock_n: c(0.),
                loss_given_default_lgd: c(0.6),
                senior_tranche_attachment_k: c(0.6),
                horizon_years_t: c(t),
            },
        )
        .expected_clustered_default_count
    };
    // Expansion of the expected count at the critical jump delta = kappa.
    for delta in [k - 1e-14, k] {
        let n = count(delta);
        close(n.val, mu * t * (1. + k * t / 2.), 1e-14);
        close(n.d1[0], mu * t * t * (0.5 + k * t / 6.), 1e-13);
        close(n.d2[0][0], mu * t * t * t * (1. / 3. + k * t / 12.), 2e-13);
    }
    let egg = evaluate_errais_giesecke_goldberg_hawkes_contagion_credit_loss(
        &ErraisGieseckeGoldbergHawkesCreditSpec {
            initial_default_intensity_lambda0: c(0.035),
            long_run_baseline_intensity_mu: c(0.025),
            mean_reversion_speed_kappa: c(1.4),
            self_exciting_contagion_impact_delta: Dual2::variable(0.95, 0),
            expected_loss_per_default_ell: c(0.60),
            horizon_years_t: c(5.),
            tranche_detachment_fraction_d: c(0.12),
        },
    );
    let lam = 0.025 * 5. + 0.01 * (1. - (-7_f64).exp()) / 1.4;
    let first = egg.contagion_adjusted_tranche_risk_charge;
    close(first.val, 0.12 * (-(-lam).exp_m1()), 1e-15);
    assert_eq!(first.d1[0], 0.);
    assert_eq!(first.d2[0][0], 0.);
}

#[test]
fn senior_loss_matches_the_one_event_series_and_its_sensitivities() {
    // With LGD equal to attachment, the layer pays its entire width at
    // the second event. Expand exp((jump/kappa)*exp(-kappa*(T-s))) in
    // the exact one-event density. This avoids numerical quadrature.
    let c = Dual2::<2>::from_value;
    for (mu, n, k, delta, t) in [
        (0.027, 3., 1.25, 0.035, 5.),
        (0.003, 2., 1., 0.99, 1.),
        (0.03, 0.3, 1., 0.99, 0.5_f64.next_down()),
        (0.03, 0.3, 1., 0.99, 0.5),
        (1e-8, 0.1, 1., 0.8, 1e6),
    ] {
        let jump = Dual2::variable(delta, 0);
        let time = Dual2::variable(t, 1);
        let report = evaluate_azizpour_giesecke_schwenkler_default_clustering(
            &AzizpourGieseckeSchwenklerDefaultClusteringSpec {
                baseline_macro_intensity_lambda0: c(mu),
                latent_frailty_intensity_y: c(0.),
                contagion_self_excitation_delta: jump,
                contagion_decay_speed_kappa: c(k),
                recent_default_cluster_shock_n: c(n),
                loss_given_default_lgd: c(0.6),
                senior_tranche_attachment_k: c(0.6),
                horizon_years_t: time,
            },
        );
        let h = |i: f64| {
            if i == 0. {
                time
            } else {
                -(-time * (i * k)).exp_m1() / (i * k)
            }
        };
        let lam = time * mu + jump * n * h(1.);
        let p0 = (-lam).exp();
        let r = jump / k;
        let mut weight = (-r).exp();
        let mut one = lam * weight;
        for i in 1..=32 {
            let i = i as f64;
            weight = weight * r / i;
            one += weight * (h(i) * mu + jump * n * (-time * k).exp() * h(i - 1.));
        }
        let exact = (c(1.) - p0 - p0 * one) * 4000. / time;
        let result = report.senior_tranche_clustered_loss_bps;
        for (actual, expected) in [
            (result.val, exact.val),
            (result.d1[0], exact.d1[0]),
            (result.d1[1], exact.d1[1]),
            (result.d2[0][0], exact.d2[0][0]),
            (result.d2[0][1], exact.d2[0][1]),
            (result.d2[1][1], exact.d2[1][1]),
        ] {
            assert!(
                (actual / expected - 1.).abs() < 1e-10,
                "{t} {actual:e} vs {expected:e}"
            );
        }
    }
}

fn gamma_model<T: Real>(
    [rate, loading, shape, a, d]: [T; 5],
) -> MortensenIntensityGammaCdoMetrics<T> {
    evaluate_mortensen_intensity_gamma_structural_cdo_tranche(&MortensenIntensityGammaCdoSpec {
        obligor_mean_hazard_rate: rate,
        systemic_intensity_loading: loading,
        gamma_process_shape_nu: shape,
        tranche_attachment_point: a,
        tranche_detachment_point: d,
    })
}

#[test]
fn gamma_partition_prices_the_pool_and_respects_the_recovery_cap() {
    let cuts = [0., 0.01, 0.03, 0.07, 0.12, 0.55, 0.6, 1.];
    for [rate, a, n] in [
        [0.019_f64, 0.42, 1.85],
        [0.12, 0.75, 12.5],
        [0.019, 1., 1.3],
        [0.02, 0., 0.8],
        [0.02, 0.001, 0.8],
        [0.02, 1., 0.0001],
        [0., 0.2, 0.4],
        [1e-200, 0.5, 1.3],
    ] {
        let mean = 5. * rate;
        let h = mean * (1. - a) + n * (a * mean / n).ln_1p();
        let whole = gamma_model([rate, a, n, 0., 1.]);
        let loss = whole.expected_tranche_loss_fraction;
        close(loss, -0.6 * (-h).exp_m1(), 3e-14 * loss);
        let expected_var = (mean * a).powi(2) / n;
        close(
            whole.integrated_systemic_intensity_variance,
            expected_var,
            1e-15 * expected_var.max(1.),
        );
        let mut sum = 0.;
        for w in cuts.windows(2) {
            let t = gamma_model([rate, a, n, w[0], w[1]]);
            assert!((0. ..=1.).contains(&t.expected_tranche_loss_fraction));
            sum += t.expected_tranche_loss_fraction * (w[1] - w[0]);
        }
        close(sum, loss, 2e-13 * loss);
    }
    let at = |a, d| gamma_model([0.019, 0.42, 1.85, a, d]);
    close(at(0.6, 1.).expected_tranche_loss_fraction, 0., 0.);
    close(
        at(0.599, 0.6).expected_tranche_loss_fraction,
        5.590_403_124_496_497e-128,
        3e-138,
    );
    // A very small nonzero loading leaves a narrow transition at the deterministic floor.
    close(
        gamma_model([0.02, 1e-8, 1.5, 0.057097545, 0.057097551]).expected_tranche_loss_fraction,
        0.696_115_696_167_198_6,
        4e-14,
    );
}

#[test]
fn gamma_thin_layers_keep_the_floor_and_the_first_loss_risk() {
    // At shape one, P(L > k) = (1-k/0.6)^10 near zero.
    let c = Dual2::<1>::from_value;
    let d = Dual2::variable(1e-18, 0);
    let equity = gamma_model([c(0.02), c(1.), c(1.), c(0.), d]).expected_tranche_loss_fraction;
    close(equity.val, 1., 1e-15);
    close(equity.d1[0], -10. / 1.2, 1e-13);
    close(equity.d2[0][0], 90. / 1.08, 1e-11);
    let clayton = evaluate_schonbucher_archimedean_clayton_copula_cdo_tranche_loss(
        &SchonbucherClaytonCopulaCdoSpec {
            pool_hazard_rate_lambda: 0.1_f64.ln_1p(),
            recovery_rate_r: 0.4,
            clayton_dependence_theta: 1.,
            attachment_point_ka: 0.,
            detachment_point_kb: d.val,
            risk_free_rate_r: 0.,
            maturity_years_t: 1.,
        },
    );
    close(clayton.expected_tranche_loss_fraction, 1., 1e-15);
    // At small shape most of the mass can lie below even this strike.
    let skewed = gamma_model([0.02, 1., 0.01, 0., d.val]);
    close(
        skewed.expected_tranche_loss_fraction,
        0.353_797_873_188_532_34,
        3e-15,
    );
    // The lower tail is negligible at this strike in the deterministic limit.
    let concentrated = gamma_model([0.019, 1., 1e18, 0., d.val]);
    close(concentrated.expected_tranche_loss_fraction, 1., 1e-15);
    // 95-digit conditional gamma integrals just above the deterministic floor.
    let a = 0.032_165_697_497_426_1_f64;
    for (shape, expected) in [
        (1.85, 1.),
        (0.25, 0.999_874_393_257_552_1),
        (0.01, 0.322_770_097_743_178_7),
    ] {
        let loss = gamma_model([0.019, 0.42, shape, a, a.next_up()]);
        assert!((0. ..=1.).contains(&loss.expected_tranche_loss_fraction));
        close(loss.expected_tranche_loss_fraction, expected, 3e-14);
    }
    let c = Dual2::<2>::from_value;
    for (steps, mixed) in [
        (1, 734.552_921_539_024_6),
        (4, 721.552_569_512_789_5),
        (10, 707.738_275_302_583_6),
    ] {
        let strike = Dual2::variable(f64::from_bits(a.to_bits() + steps), 0);
        let shape = Dual2::variable(1., 1);
        let near =
            gamma_model([c(0.019), c(0.42), shape, c(a), strike]).expected_tranche_loss_fraction;
        close(near.d1[0], -22.068_635_631_157_903, 1e-12);
        close(near.d2[0][0], 623.456_525_258_456, 2e-11);
        close(near.d2[0][1], mixed, 2e-11);
    }
}

#[test]
fn exponential_common_factor_has_closed_form_excess_and_joint_survival() {
    let (a, d, rate, b) = (0.07_f64, 0.12, 0.024, 0.65);
    let common = 5. * rate * b;
    let fixed = 5. * rate * (1. - b);
    let stop = |k: f64| {
        let cut = -(-k / 0.6).ln_1p() - fixed;
        (0.6 - k) * (-cut / common).exp() * common / (1. + common)
    };
    let t = gamma_model([rate, b, 1., a, d]);
    let loss = (stop(a) - stop(d)) / (d - a);
    close(t.expected_tranche_loss_fraction, loss, 2e-14);
    close(
        t.mortensen_tranche_spread_bps,
        // Independent upper-Gamma integration through the 20 coupon dates.
        1e4 * loss / 4.653117442325322,
        1e-10,
    );
    // Double integral of the joint survivor gives E[tau1 tau2].
    let mean = 5. / (fixed + common.ln_1p());
    let cross = 10. * mean / (fixed * 2. + (2. * common).ln_1p());
    close(
        t.implied_default_time_correlation,
        cross / (mean * mean) - 1.,
        1e-15,
    );
}

#[test]
fn gamma_layer_retains_shape_strike_and_zero_rate_risk() {
    // 75-digit upper incomplete-gamma stop losses and their derivatives.
    let f = |d| {
        gamma_model(core::array::from_fn(|i| {
            Dual2::<5>::variable([0.019, 0.42, 1.85, 0.06, d][i], i)
        }))
    };
    let t = f(0.12);
    let x = t.expected_tranche_loss_fraction;
    close(
        t.implied_default_time_correlation.val,
        0.004_379_498_944_012_719,
        3e-16,
    );
    let spread = t.mortensen_tranche_spread_bps;
    close(spread.val, 135.22933842647023, 1e-11);
    close(spread.d1[0], 34948.86593357275, 2e-9);
    close(spread.d2[0][0], 5330298.319102037, 3e-7);
    close(x.val, 0.066_722_409_046_425_92, 4e-15);
    close(x.d1[0], 16.998_061_747_524_84, 3e-12);
    close(x.d1[2], -0.023_099_373_900_796_67, 2e-14);
    close(x.d2[2][2], 0.015_089_464_156_264_51, 2e-13);
    let thin = f(0.06_f64.next_up()).expected_tranche_loss_fraction;
    close(thin.val, 0.284_561_636_881_432_3, 3e-15);
    for i in [3, 4] {
        close(thin.d1[i], -9.063_699_054_798_022, 3e-13);
        close(thin.d2[i][i], 318.393_547_972_755_1, 2e-11);
    }
    let c = Dual2::<1>::from_value;
    for rate in [0., 1e-200] {
        let t = gamma_model([Dual2::variable(rate, 0), c(0.4), c(0.85), c(0.), c(0.03)]);
        let x = t.expected_tranche_loss_fraction;
        close(x.d1[0], 100., 3e-13);
        close(t.mortensen_tranche_spread_bps.d1[0], 200_000., 3e-9);
        close(x.d2[0][0], -500. * (1. + 0.16 / 0.85), 2e-11);
        close(t.implied_default_time_correlation.d1[0], 0.4 / 0.85, 3e-15);
    }
}

fn gibson<T: Real>([p, g, rho, k, d]: [T; 5]) -> GibsonSyntheticCdoLeverageMetrics<T> {
    evaluate_gibson_synthetic_cdo_tranche_correlation_leverage(&GibsonSyntheticCdoLeverageSpec {
        portfolio_default_probability: p,
        loss_given_default: g,
        pairwise_asset_correlation: rho,
        equity_detachment_point: k,
        mezzanine_detachment_point: d,
    })
}

#[test]
fn gibson_lhp_matches_uniform_loss_and_leverage_even_for_small_lgd() {
    for g in [0.2, 1e-14, 1e-21] {
        let m = gibson([0.5, g, 0.5, g * 0.5, g * 0.75]);
        close(m.equity_tranche_expected_loss, 0.75, 2e-15);
        close(m.mezzanine_tranche_expected_loss, 0.375, 2e-15);
        close(m.equity_tranche_leverage_multiple * g, 1.5, 4e-15);
        close(
            m.equity_correlation_relief_index,
            std::f64::consts::FRAC_1_PI,
            1e-15,
        );
    }
    let covered = gibson([0.5, f64::from_bits(1), 0.2, 0.03125, 0.07]);
    assert_eq!(covered.equity_tranche_expected_loss, f64::from_bits(16));
    assert_eq!(covered.equity_tranche_leverage_multiple, 32.);
}

#[test]
fn gibson_correlation_relief_keeps_the_gap_between_strike_and_mean() {
    // k / g rounds to p even though k and g * p differ in exact arithmetic.
    let c = Dual2::<1>::from_value;
    // Independent 95-digit evaluation of Plackett's derivative and its slope.
    for (rho, expected, slope) in [
        (1e-40, 0., 0.),
        (
            1e-32,
            3_329_872_557_204_801.,
            -1.498_360_405_242_329_4e47_f64,
        ),
    ] {
        let m = gibson([c(0.1), c(0.6), Dual2::variable(rho, 0), c(0.06), c(0.12)]);
        let relief = m.equity_correlation_relief_index;
        let loss = m.equity_tranche_expected_loss;
        close(relief.val, expected, 2e-14 * expected);
        close(relief.val, -loss.d1[0], 2e-14 * expected);
        close(relief.d1[0], slope, 2e-14 * slope.abs());
        close(relief.d1[0], -loss.d2[0][0], 1e-13 * slope.abs());
    }
}

#[test]
fn gibson_relief_is_minus_equity_correlation_derivative() {
    let model = |d| {
        let v = |i| Dual2::<4>::variable([0.035, 0.6, 0.25, 0.03][i], i);
        gibson([v(0), v(1), v(2), v(3), Dual2::from_value(d)])
    };
    let m = model(0.07);
    let x = m.equity_tranche_expected_loss;
    let relief = m.equity_correlation_relief_index;
    // Independent integration of the conditional Gaussian loss over the market factor.
    close(x.val, 0.468_032_438_129_600_27, 3e-15);
    close(
        m.mezzanine_tranche_expected_loss.val,
        0.119_163_686_680_329_17,
        2e-15,
    );
    close(relief.val, 0.703_791_770_709_550_3, 3e-15);
    close(x.d1[2], -relief.val, 3e-14);
    for i in 0..4 {
        close(x.d2[i][2], -relief.d1[i], 4e-12);
    }
    let full = model(1.);
    close(full.equity_correlation_relief_index.val, relief.val, 0.);
    close(
        0.03 * x.val + 0.97 * full.mezzanine_tranche_expected_loss.val,
        0.035 * 0.6,
        1e-16,
    );
    let above = gibson([0.015, 0.05, 0.25, 0.08, 0.2]);
    close(above.mezzanine_tranche_expected_loss, 0., 0.);
    close(above.equity_correlation_relief_index, 0., 0.);
}

#[test]
fn gamma_quarterly_balances_net_to_the_laplace_marginal() {
    // At A=0,D=LGD remaining layer face is exp(−ψ(1) t/5).
    // Aggregate the recovered premium legs of four disjoint pieces.
    let c = Dual2::<1>::from_value;
    let rate = Dual2::variable(0.019, 0);
    let at = |a, d| gamma_model([rate, c(0.42), c(1.85), c(a), c(d)]);
    let h = rate * (5. * 0.58) + (rate * (5. * 0.42 / 1.85)).ln_1p() * 1.85;
    let integral = (1..=20).fold(c(0.), |sum, j| {
        let survival = |i: i32| (-h * (f64::from(i) / 20.)).exp();
        sum + (survival(j - 1) + survival(j)) * 0.125
    });
    let mut premium = c(0.);
    for pair in [0., 0.03, 0.07, 0.12, 0.6].windows(2) {
        let layer = at(pair[0], pair[1]);
        premium += layer.expected_tranche_loss_fraction * (pair[1] - pair[0]) * 1e4
            / layer.mortensen_tranche_spread_bps;
    }
    let residual = premium - integral * 0.6;
    close(residual.val, 0., 2e-14);
    close(residual.d1[0], 0., 2e-11);
    close(residual.d2[0][0], 0., 3e-8);
    let flat = gamma_model([0.2, 0., 1., 0., 0.6]);
    close(
        flat.mortensen_tranche_spread_bps,
        8e4 * (0.2_f64 / 8.).tanh(),
        2e-12,
    );
}

#[test]
fn gibson_limits_use_deterministic_and_joint_default_losses() {
    let model = |p, rho| gibson([p, 0.5, rho, 0.03125, 0.09375]);
    let flat = model(0.125, 0.);
    assert_eq!(flat.equity_tranche_expected_loss, 1.);
    assert_eq!(flat.mezzanine_tranche_expected_loss, 0.5);
    assert_eq!(flat.equity_tranche_leverage_multiple, 16.);
    assert_eq!(flat.equity_correlation_relief_index, 0.);
    let joint = model(0.125, 1.);
    assert_eq!(joint.equity_tranche_expected_loss, 0.125);
    assert_eq!(joint.mezzanine_tranche_expected_loss, 0.125);
    assert_eq!(joint.equity_tranche_leverage_multiple, 2.);
    assert_eq!(joint.equity_correlation_relief_index, f64::INFINITY);
    assert_eq!(
        model(0.0625, 0.).equity_correlation_relief_index,
        f64::INFINITY
    );
    // p*LGD rounds onto the strike, but the exact gap is positive.
    let z = gibson([0.1, 0.6, 0., 0.06, 0.12]);
    assert_eq!(z.equity_correlation_relief_index, 0.);
    assert_eq!(
        z.mezzanine_tranche_expected_loss,
        0.1_f64.mul_add(0.6, -0.06) / 0.06
    );
    for rho in [0., 0.5, 1.] {
        let none = model(0., rho);
        assert_eq!(none.equity_tranche_expected_loss, 0.);
        assert_eq!(none.mezzanine_tranche_expected_loss, 0.);
        assert_eq!(
            none.equity_tranche_leverage_multiple,
            if rho == 1. { 2. } else { 32. }
        );
        let all = model(1., rho);
        assert_eq!(all.equity_tranche_expected_loss, 1.);
        assert_eq!(all.mezzanine_tranche_expected_loss, 1.);
        assert_eq!(all.equity_correlation_relief_index, 0.);
    }
    let c = Dual2::<1>::from_value;
    let off = gibson([
        c(0.125),
        c(0.5),
        Dual2::variable(0., 0),
        c(0.03125),
        c(0.09375),
    ]);
    assert_eq!(
        off.mezzanine_tranche_expected_loss.into_parts(),
        c(0.5).into_parts()
    );
    for (rho, expected) in [(0., 16.), (1., 1.)] {
        let v = gibson([
            Dual2::variable(0., 0),
            c(0.5),
            c(rho),
            c(0.03125),
            c(0.09375),
        ]);
        assert_eq!(v.equity_tranche_expected_loss.d1[0], expected);
    }
    let zero = gibson([
        c(0.125),
        Dual2::variable(0., 0),
        c(0.25),
        c(0.03125),
        c(0.09375),
    ]);
    assert_eq!(zero.equity_tranche_expected_loss.d1[0], 4.);
    assert_eq!(zero.equity_tranche_leverage_multiple.val, 32.);
}

fn interacting<T: Real>([base, alpha, m, a, g]: [T; 5]) -> FreyBackhausInteractingCdoMetrics<T> {
    evaluate_frey_backhaus_interacting_intensity_cdo(&FreyBackhausInteractingCdoSpec {
        baseline_default_intensity: base,
        contagion_interaction_alpha: alpha,
        current_default_fraction: m,
        tranche_attachment_point: a,
        loss_given_default: g,
    })
}

#[test]
fn mean_field_quotes_use_remaining_balances_and_settlement() {
    // 75-digit integration of each balance to its exhaustion time. Bump
    // m by 1e−27, hold the par coupons fixed and include settlement in
    // both gains. The second tranche is still outstanding at the horizon.
    for [m, a, spread, hedge] in [
        [0.04, 0.07, 3093.051754520055, 7.487378302250942],
        [0.04, 0.135, 631.9929512777117, 17.498522786774054],
        [0.2, 0.1, 21906.41265135782, 21.77869685758189],
    ] {
        let q = interacting([0.018, 0.24, m, a, 0.6]);
        close(q.interacting_tranche_spread_bps, spread, 1e-13 * spread);
        close(q.dynamic_cds_index_hedge_ratio, hedge, 1e-12);
    }
    for inputs in [
        [0., 0., 0., 0.07, 0.6],
        [0., 800., 0., 0., 0.6],
        [0.018, 0.24, 0.04, 0.17, 0.6],
        [0.018, 0.24, 0.04, 0.7, 0.6],
        [0.018, 0.24, 1., 0.07, 0.6],
        [0.018, 0.24, 0.25, 0.07, 0.6],
    ] {
        let q = interacting(inputs);
        assert!(q.expected_5y_portfolio_loss_fraction.is_finite());
        assert_eq!(q.interacting_tranche_spread_bps, 0.);
        assert_eq!(q.dynamic_cds_index_hedge_ratio, 0.);
    }
    // Within one ulp of exhaustion, the unpaid balance is triangular
    // in time to first order. Its integral is positive and quadratic.
    let m = 0.25_f64.next_down();
    let z = interacting([0.018, 0.24, m, 0.075, 0.5]);
    let annual = 0.5 * (1. - m) * z.interacting_obligor_intensity;
    close(
        z.interacting_tranche_spread_bps * (0.125 - 0.5 * m),
        2e4 * annual,
        3e-12,
    );
}

#[test]
fn mean_field_full_pool_and_zero_hazard_keep_smooth_risk() {
    let c = Dual2::<1>::from_value;
    for alpha in [0., 0.24] {
        let z = interacting([Dual2::variable(0.018, 0), c(alpha), c(0.04), c(0.), c(0.05)]);
        // When detachment equals LGD the layer is the index scaled by 1/LGD.
        let hedge = z.dynamic_cds_index_hedge_ratio;
        close(hedge.val, 20., 2e-13);
        close(hedge.d1[0], 0., 5e-12);
        close(hedge.d2[0][0], 0., 5e-10);
        if alpha == 0. {
            let s = z.interacting_tranche_spread_bps;
            close(s.val, 180., 1e-12);
            close(s.d1[0], 1e4, 1e-10);
            close(s.d2[0][0], 0., 2e-10);
        }
    }
    let z = interacting([Dual2::variable(0., 0), c(0.), c(0.), c(0.), c(0.6)]);
    let s = z.interacting_tranche_spread_bps;
    close(s.val, 0., 0.);
    close(s.d1[0], 120000., 1e-9);
    close(s.d2[0][0], 6.6e6, 1e-7);
}

#[test]
fn compact_tranche_inputs_reject_invalid_terms_before_recording() {
    use ql_ad::TapeVar;
    let _scope = TapeScope::guard_with_hessian();
    let p = TapeScope::with_active(|tx| tx.input(0.1));
    let c = TapeVar::from_f64;
    let nodes = || TapeScope::with_active(|tx| tx.len());
    let before = nodes();
    for invalid in [-0.01, f64::NAN, f64::INFINITY] {
        let x = c(invalid);
        let q = interacting([p, p, x, p, p]);
        assert!(q.interacting_tranche_spread_bps.val().is_nan());
        assert!(q.dynamic_cds_index_hedge_ratio.val().is_nan());
        let q = gibson([p, p, x, p, c(0.2)]);
        assert!(q.equity_tranche_expected_loss.val().is_nan());
        assert!(q.equity_correlation_relief_index.val().is_nan());
        let q = gamma_model([p, p, x, p, c(0.2)]);
        assert!(q.expected_tranche_loss_fraction.val().is_nan());
        assert!(q.mortensen_tranche_spread_bps.val().is_nan());
        let q = evaluate_schonbucher_archimedean_clayton_copula_cdo_tranche_loss(
            &SchonbucherClaytonCopulaCdoSpec {
                pool_hazard_rate_lambda: p,
                recovery_rate_r: p,
                clayton_dependence_theta: x,
                attachment_point_ka: p,
                detachment_point_kb: c(0.2),
                risk_free_rate_r: p,
                maturity_years_t: p,
            },
        );
        assert!(q.fair_tranche_par_spread.val().is_nan());
        assert_eq!(nodes(), before);
    }
    let bad = Dual2 {
        val: 0.1,
        d1: [f64::NAN],
        d2: [[0.]],
    };
    let c = Dual2::<1>::from_value;
    assert!(
        gamma_model([bad, c(0.5), c(1.), c(0.), c(1.)])
            .mortensen_tranche_spread_bps
            .val
            .is_nan()
    );
    assert!(
        gibson([c(0.1), bad, c(0.4), c(0.1), c(0.2)])
            .equity_tranche_expected_loss
            .val
            .is_nan()
    );
    assert!(
        interacting([bad, c(0.24), c(0.04), c(0.07), c(0.6)])
            .interacting_obligor_intensity
            .val
            .is_nan()
    );
    assert!(
        gamma_model([0.019, 0.42, 0., 0.06, 0.12])
            .mortensen_tranche_spread_bps
            .is_nan()
    );
    assert!(
        gibson([0.125, 0.5, 0.5, 0.3, 0.2])
            .equity_tranche_expected_loss
            .is_nan()
    );
}

#[test]
fn clayton_whole_pool_retains_zero_lgd_risk() {
    let c = Dual2::<1>::from_value;
    let v = evaluate_schonbucher_archimedean_clayton_copula_cdo_tranche_loss(
        &SchonbucherClaytonCopulaCdoSpec {
            pool_hazard_rate_lambda: c(0.022),
            recovery_rate_r: Dual2::variable(1., 0),
            clayton_dependence_theta: c(0.65),
            attachment_point_ka: c(0.),
            detachment_point_kb: c(0.07),
            risk_free_rate_r: c(0.),
            maturity_years_t: c(5.),
        },
    );
    let slope = (-0.11_f64).exp_m1() / 0.07;
    assert_eq!(v.expected_tranche_loss_fraction.val, 0.);
    close(v.expected_tranche_loss_fraction.d1[0], slope, 1e-14);
    close(v.fair_tranche_par_spread.d1[0], slope / 5., 1e-14);
}

#[test]
fn hawkes_zero_horizon_keeps_three_event_rate_and_derivatives_for_small_marks() {
    use ql_ad::Dual;
    let (mu, y, k, delta, recent, loss) = (0.04, 0.01, 1.4, 0.5, 2.0, 0.2);
    let baseline = mu + y;
    let lam0 = baseline + delta * recent;
    let khat = k - delta;

    // For a = 0 and 3 * loss <= 1, p1 + p2 + p3 matches E[N_t]/t through O(t^2).
    let ags = |t, a| clustered_rate(t, a, Dual2::from_value(delta));
    let t2 = Dual2::<1>::variable(0., 0);
    let full = ags(t2, 0.);
    close(full.val, 1e4 * loss * lam0, 1e-12);
    close(
        full.d1[0],
        1e4 * loss * (k * baseline - khat * lam0) * 0.5,
        1e-11,
    );
    close(
        full.d2[0][0],
        -1e4 * loss * khat * (k * baseline - khat * lam0) / 3.,
        1e-10,
    );

    // Senior attachment 0.5 needs three events of size 0.2 (third = 0.1).
    let third_only = ags(t2, 0.5);
    let expected_d2 =
        2. * 1e4 * 0.1 * lam0 * (lam0 * lam0 / 6. + lam0 * delta / 2. + delta * delta / 3.);
    close(third_only.val, 0., 0.);
    close(third_only.d1[0], 0., 0.);
    close(third_only.d2[0][0], expected_d2, 1e-11);

    let t1 = Dual::<1>::variable(0., 0);
    let c1 = Dual::<1>::from_value;
    let egg1 = evaluate_errais_giesecke_goldberg_hawkes_contagion_credit_loss(
        &ErraisGieseckeGoldbergHawkesCreditSpec {
            initial_default_intensity_lambda0: c1(0.7),
            long_run_baseline_intensity_mu: c1(0.3),
            mean_reversion_speed_kappa: c1(1.4),
            self_exciting_contagion_impact_delta: c1(2.5),
            expected_loss_per_default_ell: c1(0.1),
            horizon_years_t: t1,
            tranche_detachment_fraction_d: c1(0.45),
        },
    );
    close(egg1.contagion_adjusted_tranche_risk_charge.val, 0., 0.);
    close(
        egg1.contagion_adjusted_tranche_risk_charge.d[0],
        0.1 * 0.7,
        1e-15,
    );

    let c2 = Dual2::<1>::from_value;
    let egg2 = evaluate_errais_giesecke_goldberg_hawkes_contagion_credit_loss(
        &ErraisGieseckeGoldbergHawkesCreditSpec {
            initial_default_intensity_lambda0: c2(0.7),
            long_run_baseline_intensity_mu: c2(0.3),
            mean_reversion_speed_kappa: c2(1.4),
            self_exciting_contagion_impact_delta: c2(2.5),
            expected_loss_per_default_ell: c2(0.1),
            horizon_years_t: t2,
            tranche_detachment_fraction_d: c2(0.45),
        },
    );
    let charge = egg2.contagion_adjusted_tranche_risk_charge;
    let total = egg2.expected_cumulative_portfolio_loss;
    close(charge.val, total.val, 0.);
    close(charge.d1[0], total.d1[0], 1e-15);
    close(charge.d2[0][0], total.d2[0][0], 1e-14);
}

fn clustered_rate<T: Real>(time: T, attachment: f64, jump: T) -> T {
    let c = T::from_f64;
    evaluate_azizpour_giesecke_schwenkler_default_clustering(
        &AzizpourGieseckeSchwenklerDefaultClusteringSpec {
            baseline_macro_intensity_lambda0: c(0.04),
            latent_frailty_intensity_y: c(0.01),
            contagion_self_excitation_delta: jump,
            contagion_decay_speed_kappa: c(1.4),
            recent_default_cluster_shock_n: c(2.),
            loss_given_default_lgd: c(0.2),
            senior_tranche_attachment_k: c(attachment),
            horizon_years_t: time,
        },
    )
    .senior_tranche_clustered_loss_bps
}

#[test]
fn hawkes_rate_keeps_the_fourth_arrival_and_short_time_curvature() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let rate = |t, a| clustered_rate(J::variable(Dual2::variable(t, 0)), a, J::from_f64(0.5));
    // The fourth jump pays 0.1. The four leading arrival intensities
    // determine the cubic term in the annualized loss.
    let fourth = rate(0., 0.7);
    close(
        fourth.dv.d2[0][0],
        1e4 * 0.1 * 1.05 * 1.55 * 2.05 * 2.55 / 4.,
        1e-11,
    );
    // Without attachment the first four terms equal 0.2 E[N_t]/t.
    close(rate(0., 0.).dv.d2[0][0], -354.375, 3e-11);

    // Independent 90-digit power series for the affine count PGF.
    let tiny = rate(1e-12, 0.07);
    close(tiny.v.d2[0][0], -1_231.445_833_328_904_7, 1e-10);
    let at = 0.03125_f64 / 1.4;
    for (time, tol) in [(at, 2e-12), (at.next_up(), 1e-8)] {
        let q = rate(time, 0.7);
        for (x, y) in [
            (q.v.val, 0.003_742_564_681_047_24),
            (q.v.d1[0], 0.494_241_606_914_573_75),
            (q.v.d2[0][0], 42.732_148_581_980_034),
            (q.dv.d2[0][0], 1_709.801_032_031_790_6),
        ] {
            close(x / y, 1., tol);
        }
    }
}

#[test]
fn hawkes_short_rate_tape_retains_small_positive_losses() {
    use ql_ad::TapeVar;
    let tape = TapeScope::guard_with_hessian();
    let t = TapeScope::with_active(|t| t.input(1e-6));
    let rate = clustered_rate(t, 0.7, TapeVar::from_f64(0.5));
    let (price, grad, hess) = tape.stop().unwrap().value_grad_and_hessian(&rate, &[t]);
    close(price, 3.544_890_207_880_208e-16, 1e-28);
    close(grad[0], 1.063_466_239_402_869_1e-9, 1e-21);
    close(hess[0][0], 0.002_126_929_186_962_537, 1e-15);
}

#[test]
fn hawkes_reports_reject_invalid_inputs_before_recording() {
    use ql_ad::TapeVar;
    let _guard = TapeScope::guard_with_hessian();
    let t = TapeScope::with_active(|t| t.input(1.));
    let c = TapeVar::from_f64;
    TapeScope::set_mark();
    let state = || TapeScope::with_active(|t| (t.len(), t.mark()));
    let before = state();
    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.01] {
        assert!(clustered_rate(t, 0.7, c(x)).val.is_nan());
        assert_eq!(state(), before);
        let egg = evaluate_errais_giesecke_goldberg_hawkes_contagion_credit_loss(
            &ErraisGieseckeGoldbergHawkesCreditSpec {
                initial_default_intensity_lambda0: c(0.7),
                long_run_baseline_intensity_mu: c(0.3),
                mean_reversion_speed_kappa: c(1.4),
                self_exciting_contagion_impact_delta: c(x),
                expected_loss_per_default_ell: c(0.1),
                horizon_years_t: t,
                tranche_detachment_fraction_d: c(0.45),
            },
        );
        assert!(egg.effective_net_decay_kappa_hat.val.is_nan());
        assert!(egg.contagion_adjusted_tranche_risk_charge.val.is_nan());
        assert_eq!(state(), before);
    }
    let bad = Dual2 {
        val: 0.5,
        d1: [f64::NAN],
        d2: [[0.]],
    };
    assert!(clustered_rate(Dual2::from_value(1.), 0.7, bad).val.is_nan());
}

#[test]
fn hawkes_zero_mark_has_the_count_as_its_right_loss_derivative() {
    let c = Dual2::<1>::from_value;
    let mark = Dual2::variable(0., 0);
    let egg = |loss, horizon, cap| {
        evaluate_errais_giesecke_goldberg_hawkes_contagion_credit_loss(
            &ErraisGieseckeGoldbergHawkesCreditSpec {
                initial_default_intensity_lambda0: c(0.3),
                long_run_baseline_intensity_mu: c(0.3),
                mean_reversion_speed_kappa: c(1.),
                self_exciting_contagion_impact_delta: c(1.5),
                expected_loss_per_default_ell: loss,
                horizon_years_t: c(horizon),
                tranche_detachment_fraction_d: c(cap),
            },
        )
    };
    // At vanishing marks the cap is reached only beyond every finite
    // count. The first excitation correction is 1.5 × ∫₀² (1 − e⁻ˢ) ds.
    let equity = egg(mark, 2., 0.3).contagion_adjusted_tranche_risk_charge;
    close(equity.d1[0], 0.6, 1e-15);
    close(equity.d2[0][0], 0.9 * (1. + (-2_f64).exp()), 1e-15);
    assert_eq!(
        egg(mark, 2., 0.).contagion_adjusted_tranche_risk_charge,
        c(0.)
    );
    for (loss, horizon, cap) in [(1.2, 1., 0.3), (0.4, -1., 0.3), (0.4, 1., -0.1)] {
        assert!(
            egg(c(loss), horizon, cap)
                .expected_terminal_intensity_lambda_t
                .val
                .is_nan()
        );
    }

    let senior = |kappa, loss, strike| {
        evaluate_azizpour_giesecke_schwenkler_default_clustering(
            &AzizpourGieseckeSchwenklerDefaultClusteringSpec {
                baseline_macro_intensity_lambda0: c(0.3),
                latent_frailty_intensity_y: c(0.),
                contagion_self_excitation_delta: c(1.),
                contagion_decay_speed_kappa: c(kappa),
                recent_default_cluster_shock_n: c(0.),
                loss_given_default_lgd: loss,
                senior_tranche_attachment_k: c(strike),
                horizon_years_t: c(2.),
            },
        )
        .senior_tranche_clustered_loss_bps
    };
    // Critical branching gives E[N(T)]/T = 0.3 (1 + T/2).
    close(senior(1., mark, 0.).d1[0], 6000., 1e-12);
    assert_eq!(senior(1., mark, 0.3), c(0.));
    for (kappa, loss, strike) in [(0., 0.5, 0.3), (1., -0.1, 0.3), (1., 0.5, 1.1)] {
        assert!(senior(kappa, c(loss), strike).val.is_nan());
    }
}

#[allow(clippy::too_many_arguments)]
fn dg_desk<T: Real>(
    lam0: T,
    kappa: T,
    theta: T,
    sigma: T,
    mu_j: T,
    eta_j: T,
    lam_id: T,
    lgd: T,
    ka: T,
    kd: T,
    r: T,
    t: T,
) -> DuffieGarleanuAffineJumpCdoAnalytics<T> {
    evaluate_duffie_garleanu_affine_jump_intensity_cdo_tranche(&DuffieGarleanuAffineJumpCdoSpec {
        initial_common_intensity_lambda_c0: lam0,
        common_reversion_speed_kappa_c: kappa,
        common_long_run_theta_c: theta,
        common_feller_volatility_sigma_c: sigma,
        common_jump_arrival_rate_mu_j: mu_j,
        common_mean_jump_size_eta_j: eta_j,
        idiosyncratic_intensity_lambda_id: lam_id,
        loss_given_default_lgd: lgd,
        attachment_point_ka: ka,
        detachment_point_kd: kd,
        risk_free_rate_r: r,
        maturity_years_t: t,
    })
}

#[test]
fn duffie_garleanu_tranches_match_exact_laplace_inversion_and_sensitivities() {
    let base_eval = |sigma: f64, eta_j: f64, ka: f64, kd: f64, r: f64| {
        dg_desk(
            0.015, 0.45, 0.018, sigma, 0.25, eta_j, 0.012, 0.60, ka, kd, r, 5.0,
        )
    };

    // Base desk survival moments & full-pool conservation.
    let full = base_eval(0.09, 0.03, 0.0, 1.0, 0.0);
    close(
        full.single_name_survival_probability,
        0.826_122_344_402_630_3,
        1e-14,
    );
    close(
        full.pairwise_joint_survival_probability,
        0.686_505_474_803_300_5,
        1e-14,
    );
    let expected_pool_loss = 0.60 * (1.0 - full.single_name_survival_probability);
    close(full.tranche_expected_loss_pv, expected_pool_loss, 1e-15);
    close(
        full.tranche_expected_loss_pv,
        0.104_326_593_358_421_79,
        1e-14,
    );

    // Discounted [3%, 7%] at r = 3.5%.
    let disc = base_eval(0.09, 0.03, 0.03, 0.07, 0.035);
    close(disc.tranche_expected_loss_pv, 0.8145941044222405, 1e-11);

    // All 5 tranches across desk base + 4 stress scenarios (all 16 reference values + zeros/ones).
    let tranches = [
        (0.0, 0.03),
        (0.03, 0.07),
        (0.07, 0.15),
        (0.15, 0.60),
        (0.60, 1.00),
    ];
    let scenarios: [(f64, f64, [f64; 5], Option<f64>); 5] = [
        (
            0.09,
            0.03,
            [
                1.0,
                0.970_382_144_967_725_6,
                0.395_202_725_446_286,
                0.008_655_754_497_799_742,
                0.0,
            ],
            Some(0.104_326_593_358_421_79),
        ),
        (
            0.8,
            0.03,
            [
                1.0,
                0.544_288_966_915_184,
                0.182_880_395_074_608_3,
                0.040_406_683_253_258_36,
                0.0,
            ],
            Some(0.084_584_997_746_542_28),
        ),
        (
            0.3,
            1.0,
            [
                1.0,
                0.899_741_676_521_408_1,
                0.720_965_410_684_070_8,
                0.456_600_462_021_810_04,
                0.0,
            ],
            Some(0.329_137_107_825_396_5),
        ),
        (
            0.0,
            0.03,
            [
                1.0,
                1.0,
                0.399_036_125_377_050_13,
                0.006_417_306_078_631_307,
                0.0,
            ],
            None,
        ),
        (
            0.09,
            0.0,
            [
                1.0,
                0.930_436_233_678_989_5,
                0.160_890_141_350_742_06,
                0.000_091_118_611_034_960_79,
                0.0,
            ],
            None,
        ),
    ];
    for (sigma, eta_j, expected, expected_el) in scenarios {
        let mut weighted_sum = 0.0;
        let full_sc = base_eval(sigma, eta_j, 0.0, 1.0, 0.0);
        if let Some(el) = expected_el {
            close(full_sc.tranche_expected_loss_pv, el, 1e-13);
        }
        for ((ka, kd), exp_val) in tranches.into_iter().zip(expected) {
            let pv = base_eval(sigma, eta_j, ka, kd, 0.0).tranche_expected_loss_pv;
            let tol = if exp_val == 0.0 || exp_val == 1.0 {
                1e-15
            } else {
                1e-11
            };
            close(pv, exp_val, tol);
            weighted_sum += (kd - ka) * pv;
        }
        close(weighted_sum, full_sc.tranche_expected_loss_pv, 1e-11);
    }

    // Ultra-thin layer agrees with finite-width partition additivity and finite-difference survival.
    let eps = 1e-6;
    let k0 = 0.10;
    let thin = base_eval(0.09, 0.03, k0, k0 + eps, 0.0).tranche_expected_loss_pv;
    let left = base_eval(0.09, 0.03, 0.07, k0, 0.0).tranche_expected_loss_pv;
    let right = base_eval(0.09, 0.03, k0 + eps, 0.15, 0.0).tranche_expected_loss_pv;
    let whole = base_eval(0.09, 0.03, 0.07, 0.15, 0.0).tranche_expected_loss_pv;
    close(
        (k0 - 0.07) * left + eps * thin + (0.15 - (k0 + eps)) * right,
        0.08 * whole,
        1e-12,
    );
    let fd_h = 1e-4;
    let c_hi =
        (k0 + fd_h - 0.07) * base_eval(0.09, 0.03, 0.07, k0 + fd_h, 0.0).tranche_expected_loss_pv;
    let c_lo =
        (k0 - fd_h - 0.07) * base_eval(0.09, 0.03, 0.07, k0 - fd_h, 0.0).tranche_expected_loss_pv;
    close(thin, (c_hi - c_lo) / (2.0 * fd_h), 1e-5);

    // Dual2 & TapeVar sensitivities across all 7 reference pairs on undiscounted desk [3%, 7%].
    let eval_param = |idx: usize, x_dual: Dual2<1>| -> Dual2<1> {
        let c = Dual2::<1>::from_value;
        let mut p = [
            c(0.015),
            c(0.45),
            c(0.018),
            c(0.09),
            c(0.25),
            c(0.03),
            c(0.012),
            c(0.60),
            c(5.0),
        ];
        p[idx] = x_dual;
        dg_desk(
            p[0],
            p[1],
            p[2],
            p[3],
            p[4],
            p[5],
            p[6],
            p[7],
            c(0.03),
            c(0.07),
            c(0.0),
            p[8],
        )
        .tranche_expected_loss_pv
    };
    let refs: [(usize, f64, f64, f64); 7] = [
        (3, 0.09, -0.716_455_208_026_089_3, -4.570_324_259_512_741),
        (0, 0.015, 2.756_072_325_875_43, -213.472_109_180_654_68),
        (1, 0.45, 0.092_465_079_675_588_27, -0.296_268_197_231_998_2),
        (4, 0.25, 0.101_780_137_765_090_4, -0.344_983_538_304_737_9),
        (6, 0.012, 10.564_806_015_701_613, -2_345.370_810_292_722_6),
        (8, 5.0, 0.053_400_539_661_140_334, -0.074_965_974_826_142_74),
        (7, 0.60, 0.409_234_500_631_822_65, -4.443_447_341_110_733),
    ];
    for (idx, x0, exp_d1, exp_d2) in refs {
        let out = eval_param(idx, Dual2::variable(x0, 0));
        close(out.val, 0.970_382_144_967_725_6, 1e-11);
        close(out.d1[0], exp_d1, 1e-9 * exp_d1.abs().max(1.0));
        close(out.d2[0][0], exp_d2, 1e-7 * exp_d2.abs().max(1.0));

        let guard = TapeScope::guard_with_hessian();
        let x_tv = TapeScope::with_active(|t| t.input(x0));
        let c_tv = ql_ad::TapeVar::from_f64;
        let mut p = [
            c_tv(0.015),
            c_tv(0.45),
            c_tv(0.018),
            c_tv(0.09),
            c_tv(0.25),
            c_tv(0.03),
            c_tv(0.012),
            c_tv(0.60),
            c_tv(5.0),
        ];
        p[idx] = x_tv;
        let y = dg_desk(
            p[0],
            p[1],
            p[2],
            p[3],
            p[4],
            p[5],
            p[6],
            p[7],
            c_tv(0.03),
            c_tv(0.07),
            c_tv(0.0),
            p[8],
        )
        .tranche_expected_loss_pv;
        let (val, grad, hess) = guard.stop().unwrap().value_grad_and_hessian(&y, &[x_tv]);
        close(val, out.val, 1e-12);
        close(grad[0], out.d1[0], 1e-10 * exp_d1.abs().max(1.0));
        close(hess[0][0], out.d2[0][0], 1e-8 * exp_d2.abs().max(1.0));
    }
}

#[test]
fn duffie_garleanu_jump_integral_smooth_ad_at_zero_reversion_and_vol() {
    let c = Dual2::<2>::from_value;
    let k0 = Dual2::variable(0.0, 0);
    let s0 = Dual2::variable(0.0, 1);
    let out = duffie(k0, s0, c(0.03), c(5.0));

    close(
        out.single_name_survival_probability.val,
        0.822_573_739_993_523_2,
        1e-14,
    );
    close(
        out.single_name_survival_probability.d1[0],
        0.104_066_758_071_985_26,
        1e-13,
    );
    close(
        out.single_name_survival_probability.d2[0][0],
        -0.202_656_329_391_774_03,
        1e-12,
    );
    close(out.single_name_survival_probability.d1[1], 0.0, 1e-14);
    close(
        out.single_name_survival_probability.d2[1][1],
        0.667_819_481_336_035_7,
        1e-12,
    );

    close(
        out.pairwise_joint_survival_probability.val,
        0.686_042_592_686_903_3,
        1e-14,
    );
    close(
        out.pairwise_joint_survival_probability.d1[0],
        0.143_895_095_417_239_1,
        1e-13,
    );
    close(
        out.pairwise_joint_survival_probability.d2[0][0],
        -0.220_612_927_627_095_25,
        1e-12,
    );
    close(out.pairwise_joint_survival_probability.d1[1], 0.0, 1e-14);
    close(
        out.pairwise_joint_survival_probability.d2[1][1],
        2.072_718_164_149_356,
        1e-12,
    );

    // Reverse AD (TapeVar) matches Dual2 at kappa = 0, sigma = 0.
    let guard = TapeScope::guard_with_hessian();
    let [kt, st] = TapeScope::with_active(|t| [t.input(0.0), t.input(0.0)]);
    let c_tv = ql_ad::TapeVar::from_f64;
    let out_tv = duffie(kt, st, c_tv(0.03), c_tv(5.0));
    let tape = guard.stop().unwrap();
    let (v1, g1, h1) =
        tape.value_grad_and_hessian(&out_tv.single_name_survival_probability, &[kt, st]);
    close(v1, out.single_name_survival_probability.val, 1e-14);
    close(g1[0], out.single_name_survival_probability.d1[0], 1e-13);
    close(
        h1[0][0],
        out.single_name_survival_probability.d2[0][0],
        1e-12,
    );
    close(
        h1[1][1],
        out.single_name_survival_probability.d2[1][1],
        1e-12,
    );

    // Large eta_j * T = 50 (eta_j = 10.0, T = 5.0) at kappa = 0, sigma = 0.
    let big = duffie(k0, s0, c(10.0), c(5.0));
    // Exact analytical derivatives of log Q1 at kappa=sigma=0:
    // d_kappa log Q1 = lam0 * T^2/2 - theta * T^2/2 + mu_j * eta_j / 2 * int_0^T u^2 / (1 + eta u)^2 du
    // The drift term cancels at lam0 = theta = 0.012.
    // int_0^T u^2 / (1 + eta u)^2 du = (T*(2 + eta*T)/(1 + eta*T) - 2*ln(1 + eta*T)/eta) / eta^2
    // d2_sigma log Q1 = lam0 * T^3 / 3 + mu_j * eta_j / 3 * int_0^T u^3 / (1 + eta u)^2 du
    let eta = 10.0_f64;
    let t_v = 5.0_f64;
    let w = eta * t_v;
    let int_u2 = (t_v * (2.0 + w) / (1.0 + w) - 2.0 * w.ln_1p() / eta) / (eta * eta);
    let int_u3 = (0.5 * w * w - 2.0 * w + 3.0 * w.ln_1p() - w / (1.0 + w)) / eta.powi(4);
    let q1_big = big.single_name_survival_probability.val;
    let exp_dk = q1_big * (0.25 * eta * 0.5 * int_u2);
    let exp_d2s = q1_big * (0.012 * t_v.powi(3) / 3.0 + 0.25 * eta * int_u3 / 3.0);
    close(big.single_name_survival_probability.d1[0], exp_dk, 1e-13);
    close(
        big.single_name_survival_probability.d2[1][1],
        exp_d2s,
        1e-12,
    );
}

#[test]
fn duffie_garleanu_edge_regimes_and_invalid_inputs() {
    // 1. Tiny sigma = 1e-10 matches sigma = 0 cleanly with finite Dual2 derivatives.
    let zero_sig = dg_desk(
        0.015, 0.45, 0.018, 0.0, 0.25, 0.03, 0.012, 0.60, 0.07, 0.15, 0.0, 5.0,
    );
    let tiny_sig = dg_desk(
        0.015, 0.45, 0.018, 1e-10, 0.25, 0.03, 0.012, 0.60, 0.07, 0.15, 0.0, 5.0,
    );
    close(
        tiny_sig.tranche_expected_loss_pv,
        zero_sig.tranche_expected_loss_pv,
        1e-11,
    );
    let c1 = Dual2::<1>::from_value;
    let tiny_ad = dg_desk(
        c1(0.015),
        c1(0.45),
        c1(0.018),
        Dual2::variable(1e-10, 0),
        c1(0.25),
        c1(0.03),
        c1(0.012),
        c1(0.60),
        c1(0.07),
        c1(0.15),
        c1(0.0),
        c1(5.0),
    );
    assert!(tiny_ad.tranche_expected_loss_pv.all_lanes_finite());

    // 2. Active sigma = 0 (at both kappa = 0.45 and kappa = 0.0) has exact d1 = 0 and finite d2 matching FD.
    for kappa in [0.45, 0.0] {
        let act = dg_desk(
            c1(0.015),
            c1(kappa),
            c1(0.018),
            Dual2::variable(0.0, 0),
            c1(0.25),
            c1(0.03),
            c1(0.012),
            c1(0.60),
            c1(0.07),
            c1(0.15),
            c1(0.0),
            c1(5.0),
        )
        .tranche_expected_loss_pv;
        assert!(act.all_lanes_finite());
        close(act.d1[0], 0.0, 1e-12);
        let h = 1e-3;
        let f0 = dg_desk(
            0.015, kappa, 0.018, 0.0, 0.25, 0.03, 0.012, 0.60, 0.07, 0.15, 0.0, 5.0,
        )
        .tranche_expected_loss_pv;
        let fh = dg_desk(
            0.015, kappa, 0.018, h, 0.25, 0.03, 0.012, 0.60, 0.07, 0.15, 0.0, 5.0,
        )
        .tranche_expected_loss_pv;
        // Even in sigma: f(h) = f(0) + 0.5 * f''(0) * h^2 + O(h^4)
        close(act.d2[0][0], 2.0 * (fh - f0) / (h * h), 2e-3);
    }

    // 2b. Small nonzero |Gamma| <= 1e-4 with nonzero sigma and c_map > 0.25 (polynomial branch +
    // exponential quadrature) matches finite differences in both Dual2 and TapeVar.
    let small_gamma_f64 = |kap: f64, sig: f64, eta: f64| {
        dg_desk(
            0.015, kap, 0.018, sig, 0.25, eta, 0.012, 0.60, 0.07, 0.15, 0.0, 5.0,
        )
        .tranche_expected_loss_pv
    };
    let c2 = Dual2::<2>::from_value;
    let sg_ad = dg_desk(
        c2(0.015),
        Dual2::variable(1e-4, 0),
        c2(0.018),
        Dual2::variable(1e-5, 1),
        c2(0.25),
        c2(0.5),
        c2(0.012),
        c2(0.60),
        c2(0.07),
        c2(0.15),
        c2(0.0),
        c2(5.0),
    )
    .tranche_expected_loss_pv;
    assert!(sg_ad.all_lanes_finite());
    let h_k = 1e-6;
    let h_s = 1e-6;
    close(
        sg_ad.d1[0],
        (small_gamma_f64(1e-4 + h_k, 1e-5, 0.5) - small_gamma_f64(1e-4 - h_k, 1e-5, 0.5))
            / (2.0 * h_k),
        1e-6,
    );
    close(
        sg_ad.d1[1],
        (small_gamma_f64(1e-4, 1e-5 + h_s, 0.5) - small_gamma_f64(1e-4, 1e-5 - h_s, 0.5))
            / (2.0 * h_s),
        1e-6,
    );
    {
        let guard = TapeScope::guard_with_hessian();
        let [kt, st] = TapeScope::with_active(|t| [t.input(1e-4), t.input(1e-5)]);
        let ct = ql_ad::TapeVar::from_f64;
        let sg_tv = dg_desk(
            ct(0.015),
            kt,
            ct(0.018),
            st,
            ct(0.25),
            ct(0.5),
            ct(0.012),
            ct(0.60),
            ct(0.07),
            ct(0.15),
            ct(0.0),
            ct(5.0),
        )
        .tranche_expected_loss_pv;
        let (val, grad, hess) = guard
            .stop()
            .unwrap()
            .value_grad_and_hessian(&sg_tv, &[kt, st]);
        close(val, sg_ad.val, 1e-13);
        close(grad[0], sg_ad.d1[0], 1e-10);
        close(grad[1], sg_ad.d1[1], 1e-10);
        close(hess[0][0], sg_ad.d2[0][0], 1e-8);
        close(hess[1][1], sg_ad.d2[1][1], 1e-8);
    }

    // 3. Active T = 0 and active g = 0 on equity [0, K_D] preserve exact derivatives.
    let eq_t0 = dg_desk(
        c1(0.015),
        c1(0.45),
        c1(0.018),
        c1(0.09),
        c1(0.25),
        c1(0.03),
        c1(0.012),
        c1(0.60),
        c1(0.0),
        c1(0.03),
        c1(0.035),
        Dual2::variable(0.0, 0),
    )
    .tranche_expected_loss_pv;
    close(eq_t0.val, 0.0, 0.0);
    // d/dt [e^{-rt} * lgd * (1 - Q1(t)) / kd] at t=0 = lgd * (lam0 + lam_id) / kd
    close(eq_t0.d1[0], 0.60 * (0.015 + 0.012) / 0.03, 1e-13);
    let h_t = 1e-5;
    let f_t1 = dg_desk(
        0.015, 0.45, 0.018, 0.09, 0.25, 0.03, 0.012, 0.60, 0.0, 0.03, 0.035, h_t,
    )
    .tranche_expected_loss_pv;
    let f_t2 = dg_desk(
        0.015,
        0.45,
        0.018,
        0.09,
        0.25,
        0.03,
        0.012,
        0.60,
        0.0,
        0.03,
        0.035,
        2.0 * h_t,
    )
    .tranche_expected_loss_pv;
    close(eq_t0.d2[0][0], (f_t2 - 2.0 * f_t1) / (h_t * h_t), 1e-5);

    let eq_g0 = dg_desk(
        c1(0.015),
        c1(0.45),
        c1(0.018),
        c1(0.09),
        c1(0.25),
        c1(0.03),
        c1(0.012),
        Dual2::variable(0.0, 0),
        c1(0.0),
        c1(0.03),
        c1(0.0),
        c1(5.0),
    );
    let pd1_base = 1.0 - eq_g0.single_name_survival_probability.val;
    close(eq_g0.tranche_expected_loss_pv.val, 0.0, 0.0);
    close(eq_g0.tranche_expected_loss_pv.d1[0], pd1_base / 0.03, 1e-13);

    // Mezzanine [3%, 7%] at T = 0 or g = 0 has zero value and derivatives.
    let mezz_t0 = dg_desk(
        c1(0.015),
        c1(0.45),
        c1(0.018),
        c1(0.09),
        c1(0.25),
        c1(0.03),
        c1(0.012),
        c1(0.60),
        c1(0.03),
        c1(0.07),
        c1(0.035),
        Dual2::variable(0.0, 0),
    )
    .tranche_expected_loss_pv;
    assert_eq!(mezz_t0, c1(0.0));

    // 4. Invalid inputs return all-NaN without recording tape nodes.
    let _guard = TapeScope::guard_with_hessian();
    let active_t = TapeScope::with_active(|t| t.input(5.0));
    let ct = ql_ad::TapeVar::from_f64;
    let before = TapeScope::with_active(|t| t.len());
    let base_spec = DuffieGarleanuAffineJumpCdoSpec {
        initial_common_intensity_lambda_c0: ct(0.015),
        common_reversion_speed_kappa_c: ct(0.45),
        common_long_run_theta_c: ct(0.018),
        common_feller_volatility_sigma_c: ct(0.09),
        common_jump_arrival_rate_mu_j: ct(0.25),
        common_mean_jump_size_eta_j: ct(0.03),
        idiosyncratic_intensity_lambda_id: ct(0.012),
        loss_given_default_lgd: ct(0.60),
        attachment_point_ka: ct(0.03),
        detachment_point_kd: ct(0.07),
        risk_free_rate_r: ct(0.035),
        maturity_years_t: active_t,
    };
    let bad_specs = [
        DuffieGarleanuAffineJumpCdoSpec {
            initial_common_intensity_lambda_c0: ct(-0.01),
            ..base_spec
        },
        DuffieGarleanuAffineJumpCdoSpec {
            common_reversion_speed_kappa_c: ct(-0.1),
            ..base_spec
        },
        DuffieGarleanuAffineJumpCdoSpec {
            common_feller_volatility_sigma_c: ct(f64::NAN),
            ..base_spec
        },
        DuffieGarleanuAffineJumpCdoSpec {
            loss_given_default_lgd: ct(1.2),
            ..base_spec
        },
        DuffieGarleanuAffineJumpCdoSpec {
            attachment_point_ka: ct(0.07),
            detachment_point_kd: ct(0.07),
            ..base_spec
        },
        DuffieGarleanuAffineJumpCdoSpec {
            risk_free_rate_r: ct(f64::INFINITY),
            ..base_spec
        },
        DuffieGarleanuAffineJumpCdoSpec {
            maturity_years_t: ct(-1.0),
            ..base_spec
        },
    ];
    for spec in bad_specs {
        let out = evaluate_duffie_garleanu_affine_jump_intensity_cdo_tranche(&spec);
        assert!(out.single_name_survival_probability.val().is_nan());
        assert!(out.pairwise_joint_survival_probability.val().is_nan());
        assert!(out.implied_default_event_correlation.val().is_nan());
        assert!(out.tranche_expected_loss_pv.val().is_nan());
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
    }
    let bad_lane = Dual2 {
        val: 0.09,
        d1: [f64::NAN],
        d2: [[0.0]],
    };
    let out_lane = dg_desk(
        c1(0.015),
        c1(0.45),
        c1(0.018),
        bad_lane,
        c1(0.25),
        c1(0.03),
        c1(0.012),
        c1(0.60),
        c1(0.03),
        c1(0.07),
        c1(0.0),
        c1(5.0),
    );
    assert!(out_lane.tranche_expected_loss_pv.val.is_nan());

    // 5. Extreme finite overflow in jump_integral returns all-NaN cleanly (never hangs or swallows into 0.0).
    let ovf = dg_desk(
        0.015, 0.0, 0.018, 0.0, 0.1, 1e200, 0.012, 0.60, 0.03, 0.07, 0.0, 1e200,
    );
    assert!(ovf.single_name_survival_probability.is_nan());
    assert!(ovf.pairwise_joint_survival_probability.is_nan());
    assert!(ovf.implied_default_event_correlation.is_nan());
    assert!(ovf.tranche_expected_loss_pv.is_nan());

    let ovf_gl = dg_desk(
        c1(0.015),
        Dual2::variable(0.0, 0),
        c1(0.018),
        c1(0.0),
        c1(0.1),
        c1(1e308),
        c1(0.012),
        c1(0.60),
        c1(0.03),
        c1(0.07),
        c1(0.0),
        c1(10.0),
    );
    assert!(ovf_gl.single_name_survival_probability.val.is_nan());
    assert!(ovf_gl.tranche_expected_loss_pv.val.is_nan());
}

fn dsw_eval<T: Real>(
    b0: T,
    dd0: T,
    d_bar: T,
    kap: T,
    sig: T,
    b_d: T,
    t: T,
) -> DuffieSaitaWangMultiPeriodDefaultAnalytics<T> {
    evaluate_duffie_saita_wang_stochastic_covariate_survival(
        &DuffieSaitaWangMultiPeriodDefaultSpec {
            baseline_log_hazard_beta0: b0,
            initial_distance_to_default_dd0: dd0,
            long_run_distance_to_default_bar: d_bar,
            dd_mean_reversion_kappa: kap,
            dd_volatility_sigma: sig,
            dd_hazard_loading_beta_d: b_d,
            horizon_years_t: t,
        },
    )
}

#[test]
fn duffie_saita_wang_cox_survival_matches_references_regimes_and_ad() {
    // Reference Cox default probabilities across Regimes 1, 2, and 3.
    let cases = [
        // Desk (Regime 1)
        (
            -2.4,
            2.6,
            2.2,
            0.38,
            0.45,
            0.85,
            3.0,
            0.035741689443240965,
            1e-11,
        ),
        // High-vol (Regime 3)
        (
            -1.0,
            2.6,
            2.2,
            0.38,
            0.90,
            0.85,
            5.0,
            0.2663927395090118,
            1e-9,
        ),
        // Zero-reversion (Regime 1)
        (
            -2.4,
            2.6,
            2.2,
            0.0,
            0.45,
            0.85,
            3.0,
            0.032740874353122,
            1e-11,
        ),
        // Long-horizon (Regime 3)
        (
            -1.0,
            2.6,
            2.2,
            0.5,
            0.8,
            0.85,
            10.0,
            0.4658144191238923,
            1e-9,
        ),
        // High-vol zero-reversion (Regime 3)
        (-1.0, 2.6, 2.2, 0.0, 0.8, 0.85, 3.0, 0.1514991816989, 1e-9),
    ];
    for (b0, dd0, d_bar, kap, sig, b_d, t, exp_pd, tol) in cases {
        let out = dsw_eval(b0, dd0, d_bar, kap, sig, b_d, t);
        close(out.multi_period_default_probability, exp_pd, tol);
        close(out.multi_period_survival_probability, 1.0 - exp_pd, tol);
        // Strict Jensen inequality: Cox survival > exp(-E[H]).
        let jensen_pd = -(-out.expected_cumulative_hazard).exp_m1();
        assert!(out.multi_period_default_probability < jensen_pd);
    }

    // Regime 2 large kappa*T (kappa = 20, T = 10) and Regime 3 large vol (kappa = 0, sigma = 1.5, T = 10):
    // verify Dual2 & TapeVar vs central FD and O(1) reverse-AD tape size.
    for (name, kap, sig, t_v) in [
        ("large_kt_regime2", 20.0, 0.45, 10.0),
        ("large_vol_regime3", 0.0, 1.5, 10.0),
    ] {
        let base = dsw_eval(-2.4, 2.6, 2.2, kap, sig, 0.85, t_v);
        assert!(
            base.multi_period_default_probability > 0.0
                && base.multi_period_default_probability < 1.0,
            "{name}: unexpected PD"
        );
        let jensen_pd = -(-base.expected_cumulative_hazard).exp_m1();
        assert!(base.multi_period_default_probability < jensen_pd);

        let c1 = Dual2::<1>::from_value;
        let ad = dsw_eval(
            c1(-2.4),
            c1(2.6),
            c1(2.2),
            c1(kap),
            Dual2::variable(sig, 0),
            c1(0.85),
            c1(t_v),
        )
        .multi_period_default_probability;
        let h = 1e-4;
        let fp = dsw_eval(-2.4, 2.6, 2.2, kap, sig + h, 0.85, t_v).multi_period_default_probability;
        let fm = dsw_eval(-2.4, 2.6, 2.2, kap, sig - h, 0.85, t_v).multi_period_default_probability;
        close(ad.d1[0], (fp - fm) / (2.0 * h), 1e-6);
        close(
            ad.d2[0][0],
            (fp - 2.0 * base.multi_period_default_probability + fm) / (h * h),
            1e-4,
        );

        let guard = TapeScope::guard_with_hessian();
        let sig_tv = TapeScope::with_active(|t| t.input(sig));
        let ct = ql_ad::TapeVar::from_f64;
        let before = TapeScope::with_active(|t| t.len());
        let y = dsw_eval(
            ct(-2.4),
            ct(2.6),
            ct(2.2),
            ct(kap),
            sig_tv,
            ct(0.85),
            ct(t_v),
        )
        .multi_period_default_probability;
        let recorded = TapeScope::with_active(|t| t.len()) - before;
        // Hazard and Cox propagation use a constant-size reverse lift.
        assert!(recorded < 1024, "{name}: recorded {recorded} tape nodes");
        let (val, grad, hess) = guard.stop().unwrap().value_grad_and_hessian(&y, &[sig_tv]);
        close(val, ad.val, 1e-13);
        close(grad[0], ad.d1[0], 1e-11);
        close(hess[0][0], ad.d2[0][0], 1e-9);
    }

    // Active T = 0 exact first and second derivatives (verifying no -2 * lam0^2 bug).
    let c1 = Dual2::<1>::from_value;
    let t0 = dsw_eval(
        c1(-2.4),
        c1(2.6),
        c1(2.2),
        c1(0.38),
        c1(0.45),
        c1(0.85),
        Dual2::variable(0.0, 0),
    );
    let x0 = -2.4_f64 - 0.85 * 2.6;
    let x_bar = -2.4_f64 - 0.85 * 2.2;
    let lam0 = x0.exp();
    let sig_x = 0.85 * 0.45;
    let expected_d2_pd = lam0 * (0.38 * (x_bar - x0) + 0.5 * sig_x * sig_x - lam0);
    close(t0.multi_period_default_probability.val, 0.0, 0.0);
    close(t0.multi_period_default_probability.d1[0], lam0, 1e-15);
    close(
        t0.multi_period_default_probability.d2[0][0],
        expected_d2_pd,
        1e-14,
    );
    // Also confirm against tiny T = 1e-4 finite difference, and verify tiny-T Dual2 curvature at 1e-14 and 1e-160.
    let ht = 1e-4;
    let p1 = dsw_eval(-2.4, 2.6, 2.2, 0.38, 0.45, 0.85, ht).multi_period_default_probability;
    let p2 = dsw_eval(-2.4, 2.6, 2.2, 0.38, 0.45, 0.85, 2.0 * ht).multi_period_default_probability;
    close(expected_d2_pd, (p2 - 2.0 * p1) / (ht * ht), 1e-7);
    for tiny_t in [1e-14, 1e-160] {
        let tt = dsw_eval(
            c1(-2.4),
            c1(2.6),
            c1(2.2),
            c1(0.38),
            c1(0.45),
            c1(0.85),
            Dual2::variable(tiny_t, 0),
        )
        .multi_period_default_probability;
        assert!(tt.all_lanes_finite());
        close(tt.val, lam0 * tiny_t, 1e-14 * (lam0 * tiny_t).max(1e-300));
        close(tt.d1[0], lam0 + expected_d2_pd * tiny_t, 1e-14);
        close(tt.d2[0][0], expected_d2_pd, 1e-12);
    }

    // Active sigma = 0 has d1 = 0 and smooth d2 matching finite differences.
    let s0 = dsw_eval(
        c1(-2.4),
        c1(2.6),
        c1(2.2),
        c1(0.38),
        Dual2::variable(0.0, 0),
        c1(0.85),
        c1(3.0),
    )
    .multi_period_default_probability;
    close(s0.d1[0], 0.0, 1e-14);
    let hs = 1e-3;
    let f0 = dsw_eval(-2.4, 2.6, 2.2, 0.38, 0.0, 0.85, 3.0).multi_period_default_probability;
    let fh = dsw_eval(-2.4, 2.6, 2.2, 0.38, hs, 0.85, 3.0).multi_period_default_probability;
    close(s0.d2[0][0], 2.0 * (fh - f0) / (hs * hs), 1e-6);

    // All 4 desk reference sensitivity pairs (d1, d2) in both Dual2 and TapeVar.
    let dsw_refs: [(usize, f64, f64, f64); 4] = [
        (3, 0.38, 0.006090163291135505, -0.008637508060645635),
        (4, 0.45, 0.009185704076477194, 0.02284747203466312),
        (0, -2.4, 0.03504702506942903, 0.033677148782625586),
        (6, 3.0, 0.013142690179718869, 0.0004452597056491135),
    ];
    for (idx, x0_val, exp_d1, exp_d2) in dsw_refs {
        let mut p = [
            c1(-2.4),
            c1(2.6),
            c1(2.2),
            c1(0.38),
            c1(0.45),
            c1(0.85),
            c1(3.0),
        ];
        p[idx] = Dual2::variable(x0_val, 0);
        let out =
            dsw_eval(p[0], p[1], p[2], p[3], p[4], p[5], p[6]).multi_period_default_probability;
        close(out.val, 0.035741689443240965, 1e-11);
        close(out.d1[0], exp_d1, 1e-9);
        close(out.d2[0][0], exp_d2, 1e-8);

        let guard = TapeScope::guard_with_hessian();
        let x_tv = TapeScope::with_active(|t| t.input(x0_val));
        let ct = ql_ad::TapeVar::from_f64;
        let mut pt = [
            ct(-2.4),
            ct(2.6),
            ct(2.2),
            ct(0.38),
            ct(0.45),
            ct(0.85),
            ct(3.0),
        ];
        pt[idx] = x_tv;
        let y = dsw_eval(pt[0], pt[1], pt[2], pt[3], pt[4], pt[5], pt[6])
            .multi_period_default_probability;
        let (val, grad, hess) = guard.stop().unwrap().value_grad_and_hessian(&y, &[x_tv]);
        close(val, out.val, 1e-14);
        close(grad[0], out.d1[0], 1e-12);
        close(hess[0][0], out.d2[0][0], 1e-10);
    }

    // Regime 1/2 (kt = 2.5 and vol_t = 0.85) and Regime 2/3 (std_t = 0.85) boundary continuity.
    let eps_b = 1e-6;
    // kt boundary: kap * 3.0 = 2.5 -> kap = 2.5 / 3.0
    let kap_b = 2.5 / 3.0;
    let r1_k =
        dsw_eval(-2.4, 2.6, 2.2, kap_b - eps_b, 0.45, 0.85, 3.0).multi_period_default_probability;
    let r2_k =
        dsw_eval(-2.4, 2.6, 2.2, kap_b + eps_b, 0.45, 0.85, 3.0).multi_period_default_probability;
    close(r1_k, r2_k, 1e-7);
    // std_t boundary between Regime 2 and Regime 3: 0.85 * sig * sqrt(3.0 * decay_ratio(2*0.38*3.0)) = 0.85
    let dr = -(-2.0 * 0.38 * 3.0_f64).exp_m1() / (2.0 * 0.38 * 3.0);
    let sig_b = 1.0 / (3.0 * dr).sqrt();
    let r2_s =
        dsw_eval(-2.4, 2.6, 2.2, 0.38, sig_b - eps_b, 0.85, 3.0).multi_period_default_probability;
    let r3_s =
        dsw_eval(-2.4, 2.6, 2.2, 0.38, sig_b + eps_b, 0.85, 3.0).multi_period_default_probability;
    close(r2_s, r3_s, 1e-7);

    // Extreme finite inputs exceeding work/grid caps return NaN cleanly without hanging or OOM.
    for (dd0, kap, sig, t_v) in [
        (2.6, 0.38, 1e6, 3.0),
        (1e6, 0.38, 1.0, 3.0),
        (2.6, 1e200, 0.45, 1e200),
    ] {
        let extreme = dsw_eval(-2.4, dd0, 2.2, kap, sig, 0.85, t_v);
        assert!(extreme.multi_period_default_probability.is_nan());
        assert!(extreme.multi_period_survival_probability.is_nan());
    }

    // Regime-3 ULP absorption (hx == 0) returns NaN cleanly without integer overflow panic.
    let ulp_collapse = dsw_eval(-2.4, 1e20, 1e20, 0.38, 1.0, 0.85, 3.0);
    assert!(ulp_collapse.multi_period_default_probability.is_nan());
    assert!(ulp_collapse.multi_period_survival_probability.is_nan());

    // Regime-3 off-grid OU drift (d_bar = ±1e25) saturates index bounds without panic or wrap.
    let drift_safe = dsw_eval(-2.4, 2.6, 1e25, 0.38, 1.0, 0.85, 3.0);
    assert!(drift_safe.multi_period_default_probability.is_finite());
    assert!(
        (0.0..1e-3).contains(&drift_safe.multi_period_default_probability),
        "expected finite PD near 0.0, got {}",
        drift_safe.multi_period_default_probability
    );
    close(
        drift_safe.multi_period_survival_probability + drift_safe.multi_period_default_probability,
        1.0,
        1e-15,
    );

    // As the initial mean-reversion slope grows, its hazard integral
    // approaches lambda0 divided by that slope.
    let brief = (-2.4_f64 - 2.6 * 0.85).exp() / (0.38 * 0.85 * 1e25);
    close(
        drift_safe.multi_period_default_probability / brief,
        1.,
        1e-13,
    );

    let drift_default = dsw_eval(-2.4, 2.6, -1e25, 0.38, 1.0, 0.85, 3.0);
    assert!(drift_default.multi_period_default_probability.is_finite());
    close(drift_default.multi_period_default_probability, 1.0, 1e-12);
    close(drift_default.multi_period_survival_probability, 0.0, 1e-12);

    // High baseline log-hazard with tiny T must not falsely trigger the tiny-T expansion or yield ±inf.
    let high_b0_tiny_t = dsw_eval(200.0, 0.0, 0.0, 0.38, 0.45, 0.85, 1e-28);
    assert!(
        high_b0_tiny_t.multi_period_survival_probability.is_nan()
            || (0.0..=1.0).contains(&high_b0_tiny_t.multi_period_survival_probability),
        "unexpected survival probability {}",
        high_b0_tiny_t.multi_period_survival_probability
    );
    assert!(
        high_b0_tiny_t.multi_period_default_probability.is_nan()
            || (0.0..=1.0).contains(&high_b0_tiny_t.multi_period_default_probability),
        "unexpected default probability {}",
        high_b0_tiny_t.multi_period_default_probability
    );
    assert!(
        !high_b0_tiny_t
            .multi_period_survival_probability
            .is_infinite()
    );
    assert!(
        !high_b0_tiny_t
            .multi_period_default_probability
            .is_infinite()
    );
    close(high_b0_tiny_t.multi_period_default_probability, 1.0, 1e-15);
    close(high_b0_tiny_t.multi_period_survival_probability, 0.0, 1e-15);

    // lambda0² overflows, but the integrated hazard and log-hazard
    // derivatives are finite. Its random correction is below one ulp.
    let tiny_t = dsw_eval(
        Dual2::variable(500., 0),
        c1(0.),
        c1(0.),
        c1(0.38),
        c1(0.45),
        c1(0.85),
        c1(1e-225),
    );
    let h = 500_f64.exp() * 1e-225;
    let pd = tiny_t.multi_period_default_probability;
    close(pd.val / -(-h).exp_m1(), 1., 1e-14);
    close(pd.d1[0] / (h * (-h).exp()), 1., 1e-14);
    close(pd.d2[0][0] / (h * (-h).exp() * (1. - h)), 1., 1e-14);

    // Invalid inputs return all-NaN without recording tape nodes.
    let _guard = TapeScope::guard_with_hessian();
    let active_t = TapeScope::with_active(|t| t.input(3.0));
    let ct = ql_ad::TapeVar::from_f64;
    let before = TapeScope::with_active(|t| t.len());
    for (kap, sig, t_v, b0) in [
        (ct(-0.1), ct(0.45), active_t, ct(-2.4)),
        (ct(0.38), ct(-0.45), active_t, ct(-2.4)),
        (ct(0.38), ct(0.45), ct(-1.0), ct(-2.4)),
        (ct(0.38), ct(0.45), active_t, ct(f64::NAN)),
        (ct(f64::INFINITY), ct(0.45), active_t, ct(-2.4)),
    ] {
        let out = dsw_eval(b0, ct(2.6), ct(2.2), kap, sig, ct(0.85), t_v);
        assert!(out.instantaneous_default_hazard.val().is_nan());
        assert!(out.expected_cumulative_hazard.val().is_nan());
        assert!(out.multi_period_survival_probability.val().is_nan());
        assert!(out.multi_period_default_probability.val().is_nan());
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
    }
    let bad_lane = Dual2 {
        val: 0.45,
        d1: [f64::NAN],
        d2: [[0.0]],
    };
    assert!(
        dsw_eval(
            c1(-2.4),
            c1(2.6),
            c1(2.2),
            c1(0.38),
            bad_lane,
            c1(0.85),
            c1(3.0)
        )
        .multi_period_default_probability
        .val
        .is_nan()
    );
}

#[test]
fn narrow_affine_layers_resolve_the_mean_reversion_scale() {
    // At lambda0 = theta the mean integrated hazard is 0.1. Independent
    // de Hoog inversion of the CIR bond transform for the loss shortfall.
    let center = 0.6 * (1. - (-0.1_f64).exp());
    let price = |k, sigma, a, b| {
        dg_desk(0.02, k, 0.02, sigma, 0., 0., 0., 0.6, a, b, 0., 5.).tranche_expected_loss_pv
    };
    for (k, expected) in [
        (5., 0.499_876_339_798_532_35),
        (50., 0.499_987_410_737_156_7),
    ] {
        close(
            price(k, 0.001, center - 1e-7, center + 1e-7),
            expected,
            5e-10,
        );
    }

    // Above-mean call <= Var(loss)/(4 * distance). The integrated
    // variance is at most sigma² theta T / k² and loss is LGD-Lipschitz.
    let a = center + 1e-4;
    let b = center + 1e-3;
    let upper = 0.6_f64.powi(2) * 1e-6 * 0.02 * 5. / (4. * 50_f64.powi(2) * (a - center) * (b - a));
    assert!((0. ..=upper).contains(&price(50., 0.001, a, b)));
    close(price(50., 0.01, a, b), 1.932_669_472_496_498_4e-5, 1e-10);
}

#[test]
fn affine_tranche_respects_a_deterministic_floor_and_a_jump_atom() {
    let a = -0.6 * (-0.1_f64).exp_m1();
    let b = a.next_up();
    for rate in [0., 0.25] {
        let v = dg_desk(0.02, 0.45, 0.02, 0., rate, 0.03, 0., 0.6, a, b, 0., 5.);
        close(v.tranche_expected_loss_pv, -(-5. * rate).exp_m1(), 5e-13);
    }
}

#[test]
fn full_layer_keeps_the_right_attachment_sensitivity() {
    let c = Dual2::<1>::from_value;
    let a = Dual2::variable(0., 0);
    let loss = dg_desk(
        c(0.015),
        c(0.45),
        c(0.018),
        c(0.09),
        c(0.25),
        c(0.03),
        c(0.012),
        c(0.6),
        a,
        c(1.),
        c(0.),
        c(5.),
    )
    .tranche_expected_loss_pv;
    // For small A the deterministic idiosyncratic loss already exceeds A.
    // The tranche therefore pays (pool loss - A)/(1 - A).
    close(loss.d1[0], loss.val - 1., 1e-14);
    close(loss.d2[0][0], 2. * (loss.val - 1.), 1e-14);
}

#[test]
fn cox_survival_and_its_risk_survive_a_rounded_unit_default_probability() {
    let c = Dual2::<1>::from_value;
    let sig = Dual2::variable(0., 0);
    let report = dsw_eval(c(3.), c(0.), c(0.), c(0.5), sig, c(1.), c(3.));
    let surv = report.multi_period_survival_probability;
    let lambda = 3_f64.exp();
    // At zero volatility integrate the OU variance and covariance kernel.
    let mean_var = 3. - (1. - (-3_f64).exp());
    let integral_var = 4. * (3. - 4. * (1. - (-1.5_f64).exp()) + (1. - (-3_f64).exp()));
    let relative_curvature = lambda * (lambda * integral_var - mean_var);
    assert_eq!(report.multi_period_default_probability.val, 1.);
    close(surv.val / (-3. * lambda).exp(), 1., 2e-12);
    close(surv.d1[0] / surv.val, 0., 3e-11);
    close(surv.d2[0][0] / surv.val, relative_curvature, 3e-8);

    // Independent Kontorovich–Lebedev integral of killed Brownian motion
    // with z = sqrt(8 exp(4))/sigma and kernel K_iu(z) cosh(pi*u/2).
    let brownian = dsw_eval(4., 0., 0., 0., 0.5, 1., 3.);
    close(
        brownian.multi_period_survival_probability / 8.115009580789333e-17,
        1.,
        2e-8,
    );
}

#[test]
fn cox_hazard_resolves_initial_and_terminal_transients() {
    // Integrate exp(-150*(1-exp(-t)) + 0.0025*(1-exp(-2t))) on [0,3].
    let transient = dsw_eval(0., 0., 150., 1., 0.1, 1., 3.);
    close(
        transient.expected_cumulative_hazard,
        0.006711939624141671,
        2e-16,
    );
    assert!(
        transient.multi_period_default_probability
            <= -(-transient.expected_cumulative_hazard).exp_m1()
    );
    // At kappa = 0 the integrand is exp(-200+50t), and its kappa
    // derivative is -50t² times the integrand.
    let c = Dual2::<1>::from_value;
    let out = dsw_eval(
        c(-200.),
        c(0.),
        c(0.),
        Dual2::variable(0., 0),
        c(10.),
        c(1.),
        c(1.),
    );
    let h = out.expected_cumulative_hazard;
    close(h.val / 1.435019194632882e-67, 1., 2e-13);
    close(h.d1[0] / -6.893832211016366e-66, 1., 2e-13);
    close(out.multi_period_default_probability.val / h.val, 1., 2e-14);
}
