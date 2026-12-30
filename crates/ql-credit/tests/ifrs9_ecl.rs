use ql_credit::ifrs9_ecl::*;

fn scenario(pd: Vec<f64>, lgd: f64, ead: f64) -> Ifrs9EclScenario<f64> {
    let n = pd.len();
    Ifrs9EclScenario {
        probability: 1.0,
        period_times: (1..=n).map(|x| x as f64 / 2.0).collect(),
        pd,
        lgd: vec![lgd; n],
        ead: vec![ead; n],
        discount_factors: Some(vec![1.0; n]),
        effective_interest_rate: 0.05,
    }
}

#[test]
fn stage_one_uses_twelve_month_horizon_and_stage_two_lifetime() {
    let spec = Ifrs9EclSpec {
        scenarios: vec![scenario(vec![0.1, 0.2, 0.3], 0.5, 100.0)],
        stage: 1,
        gross_carrying_amount: 100.0,
        existing_loss_allowance: 2.0,
    };
    let one = try_evaluate_ifrs9_ecl(&spec).unwrap();
    assert!((one.expected_credit_loss - 15.0).abs() < 1e-12);
    let two = try_evaluate_ifrs9_ecl(&Ifrs9EclSpec { stage: 2, ..spec }).unwrap();
    assert!((two.expected_credit_loss - 30.0).abs() < 1e-12);
    assert!(two.expected_credit_loss >= one.expected_credit_loss);
}

#[test]
fn lifetime_horizon_keeps_the_longest_scenario_time_sensitivity() {
    use ql_ad::Dual;
    let c = Dual::<2>::from_value;
    let scenario = |t| Ifrs9EclScenario {
        probability: c(0.5),
        period_times: vec![t],
        pd: vec![c(0.1)],
        lgd: vec![c(0.5)],
        ead: vec![c(100.)],
        discount_factors: None,
        effective_interest_rate: c(0.04),
    };
    let mut spec = Ifrs9EclSpec {
        scenarios: vec![
            scenario(Dual::variable(2., 0)),
            scenario(Dual::variable(1.5, 1)),
        ],
        stage: 2,
        gross_carrying_amount: c(100.),
        existing_loss_allowance: c(0.),
    };
    let lifetime = try_evaluate_ifrs9_ecl(&spec).unwrap();
    assert_eq!(lifetime.horizon_years.d, [1., 0.]);
    spec.stage = 1;
    assert_eq!(
        try_evaluate_ifrs9_ecl(&spec).unwrap().horizon_years.d,
        [0., 0.]
    );
}

#[test]
fn marginal_default_mass_cannot_exceed_one_per_scenario() {
    let mut spec = Ifrs9EclSpec {
        scenarios: vec![scenario(vec![0.8, 0.8], 1.0, 100.0)],
        stage: 2,
        gross_carrying_amount: 100.0,
        existing_loss_allowance: 0.0,
    };
    assert_eq!(try_evaluate_ifrs9_ecl(&spec), Err(Ifrs9EclError::InvalidPd));
    // Small rounding discrepancies do not change the supplied masses.
    spec.scenarios[0].pd = vec![0.5, 0.5 + 1e-12];
    spec.scenarios[0].probability = 0.5;
    spec.scenarios.push(spec.scenarios[0].clone());
    let loss = try_evaluate_ifrs9_ecl(&spec).unwrap().expected_credit_loss;
    assert_eq!(loss, 50.0 + (0.5 + 1e-12) * 100.0);
}

#[test]
fn stage_three_uses_net_carrying_amount_for_interest() {
    let spec = Ifrs9EclSpec {
        scenarios: vec![scenario(vec![0.01, 0.01], 0.4, 100.0)],
        stage: 3,
        gross_carrying_amount: 100.0,
        existing_loss_allowance: 20.0,
    };
    let report = try_evaluate_ifrs9_ecl(&spec).unwrap();
    assert!(report.interest_income_on_net_carrying_amount);
    assert_eq!(report.interest_income_base, 80.0);
    assert!((report.interest_income - 4.0).abs() < 1e-12);
}

#[test]
fn rejects_bad_weights_and_zero_loss_is_exact() {
    let mut s = scenario(vec![0.0, 0.0], 0.0, 0.0);
    s.probability = 0.7;
    let spec = Ifrs9EclSpec {
        scenarios: vec![s],
        stage: 2,
        gross_carrying_amount: 1.0,
        existing_loss_allowance: 0.0,
    };
    assert!(matches!(
        try_evaluate_ifrs9_ecl(&spec),
        Err(Ifrs9EclError::ScenarioProbabilitiesDoNotSumToOne(_))
    ));
    let mut valid = spec;
    valid.scenarios[0].probability = 1.0;
    assert_eq!(
        try_evaluate_ifrs9_ecl(&valid).unwrap().expected_credit_loss,
        0.0
    );
}

#[test]
fn significant_increase_trigger_supports_relative_or_absolute_thresholds() {
    assert!(!significant_increase_in_credit_risk(0.10, 0.11, 0.2, 0.02));
    assert!(significant_increase_in_credit_risk(0.10, 0.13, 0.2, 0.02));
    assert!(significant_increase_in_credit_risk(0.10, 0.115, 0.1, 0.02));
    assert!(try_significant_increase_in_credit_risk(0.1, 0.2, 0.2, 0.01).unwrap());
}

#[test]
fn rejects_overflowing_discounted_loss_result() {
    use ql_ad::{Real, TapeScope};
    fn check<T: Real>(rate: T) {
        let s = Ifrs9EclSpec {
            scenarios: vec![Ifrs9EclScenario {
                probability: T::one(),
                period_times: vec![T::from_f64(1000.0)],
                pd: vec![T::one()],
                lgd: vec![T::one()],
                ead: vec![T::one()],
                discount_factors: None,
                effective_interest_rate: rate,
            }],
            stage: 2,
            gross_carrying_amount: T::one(),
            existing_loss_allowance: T::zero(),
        };
        assert_eq!(
            try_evaluate_ifrs9_ecl(&s),
            Err(Ifrs9EclError::NonFiniteResult)
        );
    }
    check(-0.999);
    let _guard = TapeScope::guard();
    let rate = TapeScope::with_active(|t| t.input(-0.999));
    let before = TapeScope::with_active(|t| t.len());
    check(rate);
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn short_first_stage_uses_remaining_life_with_a_fixed_twelve_month_cap() {
    use ql_ad::Dual;
    let c = Dual::<1>::from_value;
    let run = |t| {
        try_evaluate_ifrs9_ecl(&Ifrs9EclSpec {
            scenarios: vec![Ifrs9EclScenario {
                probability: c(1.),
                period_times: vec![Dual::variable(t, 0)],
                pd: vec![c(0.1)],
                lgd: vec![c(0.5)],
                ead: vec![c(100.)],
                discount_factors: None,
                effective_interest_rate: c(0.),
            }],
            stage: 1,
            gross_carrying_amount: c(100.),
            existing_loss_allowance: c(0.),
        })
        .unwrap()
        .horizon_years
    };
    assert_eq!(run(0.5).into_parts(), Dual::variable(0.5, 0).into_parts());
    assert_eq!(run(1.).into_parts(), c(1.).into_parts());
    assert_eq!(run(1.5).into_parts(), c(1.).into_parts());
}

#[test]
fn scenario_weighting_and_discounting_keep_finite_cash_and_rate_sensitivity() {
    let tiny = f64::from_bits(1);
    let loss = |weight, pd, lgd, ead, df| {
        let mut s = scenario(vec![pd], lgd, ead);
        s.probability = weight;
        s.discount_factors = Some(vec![df]);
        s.effective_interest_rate = 0.5;
        let mut other = scenario(vec![0.], 0., 0.);
        other.probability = 1. - weight;
        other.effective_interest_rate = 0.;
        try_evaluate_ifrs9_ecl(&Ifrs9EclSpec {
            stage: 1,
            scenarios: vec![s, other],
            gross_carrying_amount: 1e300,
            existing_loss_allowance: 0.,
        })
        .unwrap()
    };
    assert_eq!(
        loss(1., tiny, 0.5, 1e300, 1.).expected_credit_loss,
        1e300 * tiny * 0.5
    );
    assert_eq!(loss(0.125, 1., 1., 1e308, 4.).expected_credit_loss, 5e307);
    assert_eq!(
        loss(tiny, 0., 0., 1., 1.).interest_income,
        1e300 * tiny * 0.5
    );

    use ql_ad::Dual2;
    let c = Dual2::<1>::from_value;
    for (rate, ead) in [(0.8, 1e300), (-0.8, 1e-300)] {
        let spec = Ifrs9EclSpec {
            stage: 2,
            scenarios: vec![Ifrs9EclScenario {
                probability: c(1.),
                period_times: vec![c(1000.)],
                pd: vec![c(1.)],
                lgd: vec![c(1.)],
                ead: vec![c(ead)],
                discount_factors: None,
                effective_interest_rate: Dual2::variable(rate, 0),
            }],
            gross_carrying_amount: c(1.),
            existing_loss_allowance: c(0.),
        };
        let observed = try_evaluate_ifrs9_ecl(&spec).unwrap().expected_credit_loss;
        let expected = (ead.ln() - 1000. * rate).exp();
        for (v, w) in [
            (observed.val, expected),
            (observed.d1[0], -1000. * expected),
            (observed.d2[0][0], 1e6 * expected),
        ] {
            assert!((v / w - 1.).abs() < 1e-13, "{v} vs {w}");
        }
    }
}

fn one_loss<T: ql_ad::Real>(rate: T, time: T, pd: T, ead: T) -> Result<T, Ifrs9EclError> {
    try_evaluate_ifrs9_ecl(&Ifrs9EclSpec {
        stage: 2,
        gross_carrying_amount: T::one(),
        existing_loss_allowance: T::zero(),
        scenarios: vec![Ifrs9EclScenario {
            probability: T::one(),
            period_times: vec![time],
            pd: vec![pd],
            lgd: vec![T::one()],
            ead: vec![ead],
            discount_factors: None,
            effective_interest_rate: rate,
        }],
    })
    .map(|r| r.expected_credit_loss)
}

#[test]
fn small_early_pd_preserves_later_interest_rate_risk_across_cash_units() {
    use ql_ad::{Dual2, Jet1, Real};
    let c = Jet1::<Dual2<1>>::from_f64;
    for face in [1., 1e8, 1e200] {
        for early in [0., 1e-80] {
            let report = try_evaluate_ifrs9_ecl(&Ifrs9EclSpec {
                stage: 2,
                gross_carrying_amount: c(face),
                existing_loss_allowance: c(0.),
                scenarios: vec![Ifrs9EclScenario {
                    probability: c(1.),
                    period_times: vec![c(1.), c(3.)],
                    pd: vec![c(early), c(0.02)],
                    lgd: vec![c(0.4); 2],
                    ead: vec![c(face); 2],
                    discount_factors: None,
                    effective_interest_rate: Jet1::variable(Dual2::variable(0.04, 0)),
                }],
            })
            .unwrap();
            let year = report.twelve_month_expected_credit_loss;
            let later = report.lifetime_expected_credit_loss - year;
            assert_eq!(year.dv.d2[0][0], -year.val());
            let value = 0.02 * 0.4 * (-0.12_f64).exp();
            for (lane, power) in [
                (later.val(), 1.),
                (later.dv.val, -3.),
                (later.dv.d1[0], 9.),
                (later.dv.d2[0][0], -27.),
            ] {
                assert!((lane / face / value - power).abs() < 2e-14);
            }
        }
    }
}

#[test]
fn scaled_discounts_contract_mixed_derivatives_before_rounding() {
    use ql_ad::{Dual2, Jet1, Real};
    type J = Jet1<Dual2<2>>;
    let c = J::from_f64;
    for (r, t, ead) in [
        (0.8, 1_000., 1e300),
        (0., 1e110, 1e-70),
        (0.1, 10., 1e8),
        (0.1, 20., 1e8),
        (0.1, 20., 1e60),
    ] {
        let rate = J::variable(Dual2::variable(r, 0));
        let time = J::constant(Dual2::variable(t, 1));
        let loss = one_loss(rate, time, c(1.), c(ead)).unwrap();
        let value = (ead.ln() - r * t).exp();
        for (got, expected) in [
            (loss.dv.d1[1], value * r.mul_add(t, -1.)),
            (loss.dv.d2[0][0], -value * t * t * t),
            (loss.dv.d2[0][1], value * t * (-r).mul_add(t, 2.)),
            (loss.dv.d2[1][1], value * r * (-r).mul_add(t, 2.)),
        ] {
            assert!(
                (got - expected).abs() <= 2e-13 * expected.abs(),
                "{got:e} vs {expected:e}"
            );
        }
    }
    let mut rate = c(0.05);
    rate.v.d1[0] = 1e130;
    rate.dv.val = 1e130;
    let loss = one_loss(rate, c(1.), c(1.), c(1e-180)).unwrap();
    assert!((loss.dv.d2[0][0] / 1e210 + (-0.05_f64).exp()).abs() < 1e-14);
}

#[test]
fn scaled_continuous_discounts_keep_rate_time_and_exposure_curvature() {
    use ql_ad::{Dual2, Real, TapeScope, TapeVar};
    let close = |got: f64, want: f64| {
        if want == 0. {
            assert_eq!(got, 0.);
        } else {
            assert!((got / want - 1.).abs() < 5e-13, "{got:e} vs {want:e}");
        }
    };
    for (r, t, ead) in [
        (0., 1e200, 1e-200),
        (8e-198, 1e200, 1.),
        (8e-198, 1e200, 1e150),
        (0.1, 10., 1e50),
        (0.125, 8., 1e50),
    ] {
        let c = Dual2::<2>::from_value;
        let v = one_loss(Dual2::variable(r, 0), Dual2::variable(t, 1), c(1.), c(ead)).unwrap();
        let log = ead.ln() - r * t;
        close(v.val, log.exp());
        close(v.d1[0], -(log + t.ln()).exp());
        close(v.d2[0][0], (log + 2. * t.ln()).exp());
        close(v.d2[0][1], r.mul_add(t, -1.) * log.exp());
        assert_eq!(v.d2[0][1], v.d2[1][0]);
        let _guard = TapeScope::guard_with_hessian();
        let (rate, time) = TapeScope::with_active(|a| (a.input(r), a.input(t)));
        let f = one_loss(rate, time, TapeVar::one(), TapeVar::from_f64(ead)).unwrap();
        let (price, g, h) = TapeScope::with_active(|a| a.value_grad_and_hessian(&f, &[rate, time]));
        close(price, v.val);
        close(g[0], v.d1[0]);
        close(h[0][0], v.d2[0][0]);
        close(h[0][1], v.d2[0][1]);
    }
}

#[test]
fn passive_zero_cash_short_circuits_only_inactive_credit_exposure() {
    use ql_ad::Dual;
    assert_eq!(one_loss(-0.5, 1e200, 0., 1.), Ok(0.));
    assert_eq!(one_loss(-0.5, 1e200, 1., 0.), Ok(0.));
    let c = Dual::<1>::from_value;
    let v = one_loss(c(0.8), c(1_000.), Dual::variable(0., 0), c(1e300)).unwrap();
    assert_eq!(v.val, 0.);
    let expected = (1e300_f64.ln() - 800.).exp();
    assert!((v.d[0] / expected - 1.).abs() < 1e-13);
    assert_eq!(
        one_loss(-0.5, 1e200, 1., 1.),
        Err(Ifrs9EclError::NonFiniteResult)
    );
}

#[test]
fn finite_discount_risk_survives_an_extreme_seed_on_ordinary_cash() {
    use ql_ad::{Dual, Dual2};
    let c = Dual::<1>::from_value;
    let mut rate = c(0.05);
    rate.d[0] = 1e308;
    let loss = one_loss(rate, c(10.), c(1.), c(0.05)).unwrap();
    assert!((loss.d[0] / 1e308 + 0.5 * (-0.5_f64).exp()).abs() < 1e-15);

    let c = Dual2::<1>::from_value;
    let mut rate = c(0.05);
    rate.d1[0] = 1e155;
    let loss = one_loss(rate, c(10.), c(1.), c(1e-10)).unwrap();
    assert!((loss.d2[0][0] / 1e302 - (-0.5_f64).exp()).abs() < 1e-15);
}
