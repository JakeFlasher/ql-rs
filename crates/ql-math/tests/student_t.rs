use ql_ad::{Dual2, TapeScope};
use ql_math::{MathError, student_t_copula_tail, student_t_quantile_active};
type D = Dual2<2>;
fn verify(got: D, expected: [f64; 6]) {
    for (x, y) in [
        got.val,
        got.d1[0],
        got.d1[1],
        got.d2[0][0],
        got.d2[0][1],
        got.d2[1][1],
    ]
    .into_iter()
    .zip(expected)
    {
        assert!(
            (x - y).abs() <= 3e-11 * y.abs(),
            "{x:e} vs {y:e} for {got:?}"
        );
    }
}

#[test]
fn quantile_and_first_two_derivatives_match_independent_beta_integrals() {
    // 95-decimal integration and differentiation, ordered x, n, xx, xn, nn after value.
    for (a, n, expected) in [
        (
            0.5,
            4.0,
            [0.0, 2.6666666666666665, 0.0, 0.0, -0.0404964073957014, 0.0],
        ),
        (
            1e-12,
            7.0,
            [
                -104.0218292626472,
                14868806035694.326,
                48.15448746513683,
                -1.699169995217545e+25,
                -8998033208474.252,
                -37.20728858481027,
            ],
        ),
        (
            0.25,
            0.5,
            [
                -1.5537739740300374,
                13.909795531533918,
                2.901652882829337,
                -154.7387979687409,
                -45.24409848475963,
                -18.35034935036017,
            ],
        ),
        (
            0.999,
            4.35,
            [
                6.617894339952767,
                1647.1919335881564,
                -1.3835254276985318,
                1995248.868064826,
                -638.5328604409735,
                1.0179540060475851,
            ],
        ),
        (
            0.55,
            1200.0,
            [
                0.12568794265110592,
                2.5270487660410765,
                -2.216562356188308e-08,
                0.8032984098394084,
                -4.595213738179145e-07,
                3.6946802397132095e-11,
            ],
        ),
        (
            0.5000000000000001,
            2.1,
            [
                3.123167170414061e-16,
                2.813098900978506,
                -1.6221274714393257e-17,
                3.6484435583847055e-15,
                -0.14610825351843185,
                1.5192561914048252e-17,
            ],
        ),
        (
            1e-75,
            10.0,
            [
                -81097423.89957133,
                8.109742389957143e+81,
                134681585.47329968,
                -8.920716628952857e+156,
                -1.4279132786325665e+82,
                -251049184.11101446,
            ],
        ),
    ] {
        let y = student_t_quantile_active(D::variable(a, 0), D::variable(n, 1)).unwrap();
        verify(y, expected);
    }
}

#[test]
fn tail_and_first_two_derivatives_match_independent_beta_integrals() {
    // 95-decimal integration and differentiation, ordered x, n, xx, xn, nn after value.
    for (a, n, expected) in [
        (
            0.0,
            0.25,
            [
                0.4338078234333207,
                0.33964272587371414,
                -0.24042278877625417,
                0.04245534073421427,
                0.06301542986030911,
                0.17713464824800504,
            ],
        ),
        (
            -0.95,
            4.0,
            [
                3.3856831443306174e-05,
                0.0016990124804172628,
                -6.548278689974572e-05,
                0.051406018638265855,
                -0.0029471510186865496,
                0.00012719241687087602,
            ],
        ),
        (
            0.35,
            6.1,
            [
                0.10634055014211756,
                0.3304072333536391,
                -0.026288242223782735,
                0.8782619621622372,
                -0.040040998136596825,
                0.007107090834816808,
            ],
        ),
        (
            0.9999999999999999,
            3.0,
            [
                0.9999999888241291,
                50331648.0,
                -1.5667023447162063e-09,
                2.2667359117774297e+23,
                7055800.095864388,
                2.12251248854334e-10,
            ],
        ),
        (
            -0.3,
            25.0,
            [
                2.232013213385916e-07,
                4.222325569698816e-06,
                -1.2122905511796786e-07,
                7.400669542494079e-05,
                -2.133586471937469e-06,
                6.599303498366197e-08,
            ],
        ),
        (
            0.875,
            1250.0,
            [
                2.6197859267028567e-19,
                8.841868233639537e-17,
                -8.556155856957579e-21,
                2.980299052618767e-14,
                -2.8178521735119103e-18,
                2.7952188565508853e-22,
            ],
        ),
    ] {
        let y = student_t_copula_tail(D::variable(a, 0), D::variable(n, 1)).unwrap();
        verify(y, expected);
    }
}
#[test]
fn endpoint_contracts_and_quantile_trials_leave_the_callers_tape_intact() {
    use ql_ad::{Real, TapeVar};
    let c = TapeVar::<f64>::from_f64;
    let guard = TapeScope::guard_with_hessian();
    let [p, n] = TapeScope::with_active(|t| [t.input(0.25), t.input(0.5)]);
    let len = || TapeScope::with_active(|t| t.len());
    for r in [-1., 1.] {
        let moving = TapeScope::with_active(|t| t.input(r));
        let before = len();
        assert_eq!(
            student_t_copula_tail(c(r), n).unwrap().val(),
            0.5 * (1. + r)
        );
        assert_eq!(
            student_t_copula_tail(moving, n).unwrap_err(),
            MathError::Singular
        );
        assert!(student_t_quantile_active(c(1e-260), c(0.1)).is_err());
        assert_eq!(
            student_t_quantile_active(c(0.), n).unwrap_err(),
            MathError::NotBracketed
        );
        assert!(student_t_copula_tail(p, c(f64::NAN)).is_err());
        assert!(student_t_copula_tail(p, c(0.)).is_err());
        assert_eq!(len(), before);
    }
    let before = len();
    let y = student_t_quantile_active(p, n).unwrap();
    assert_eq!(len(), before + 1);
    let (_, g, h) = guard.stop().unwrap().value_grad_and_hessian(&y, &[p, n]);
    let expected = student_t_quantile_active(D::variable(0.25, 0), D::variable(0.5, 1)).unwrap();
    assert_eq!(g.as_slice(), expected.d1.as_slice());
    for (a, b) in h.iter().zip(expected.d2) {
        assert_eq!(a.as_slice(), b.as_slice());
    }
}

#[test]
fn cauchy_extreme_probability_and_adjoint_use_the_same_scale() {
    let n = Dual2::<1>::from_value(1.);
    for p in [1e-50, 1e-200, 1e-290] {
        let x = student_t_quantile_active(Dual2::variable(1., 0) * p, n).unwrap();
        // cot(pi*p) differs from its leading term by O(p).
        let a = std::f64::consts::PI * p;
        for (u, y) in [(x.val, -1.), (x.d1[0], 1.), (x.d2[0][0], -2.)] {
            assert!((u * a - y).abs() < 2e-11, "p={p} {u} vs {y}");
        }
    }
    let r = 0.5;
    let lambda = student_t_copula_tail(Dual2::<1>::variable(r, 0), n).unwrap();
    // With nu=1 the beta CDF is 1-sqrt((1-rho)/2).
    assert!((lambda.val - 0.5).abs() < 2e-14);
    assert!((lambda.d1[0] - 0.5).abs() < 2e-14);
    assert!((lambda.d2[0][0] - 0.5).abs() < 2e-14);
}

#[test]
fn fixed_and_active_shape_inverses_agree_at_the_median_and_in_the_wings() {
    use ql_math::{student_t_cdf, student_t_pdf, student_t_quantile};
    for df in [0.1, 0.5, 1., 2., 2.01, 5., 15., 55., 1e3, 1e4, 1e6, 1e12] {
        for p in [
            1e-12,
            0.0007,
            0.027,
            0.35,
            0.5_f64.next_down(),
            0.5,
            0.8,
            1_f64.next_down(),
        ] {
            let input = D::variable(p, 0);
            let fixed = student_t_quantile(input, df).unwrap();
            let moving = student_t_quantile_active(input, D::variable(df, 1)).unwrap();
            for (a, b) in [
                (fixed.val, moving.val),
                (fixed.d1[0], moving.d1[0]),
                (fixed.d2[0][0], moving.d2[0][0]),
            ] {
                assert!((a - b).abs() <= 3e-11 * b.abs(), "{p} {df} {a:e} vs {b:e}");
            }
            let c = student_t_cdf(fixed.val, df).unwrap();
            assert!((c - p).abs() <= 1e-11 * p, "{p} {df} {c:e}");
            let f = student_t_pdf(D::variable(fixed.val, 0), df).unwrap();
            assert!((f.val * fixed.d1[0] - 1.).abs() < 1e-11);
            let radius = df.sqrt().hypot(fixed.val);
            let a = (df + 1.) / radius / radius;
            let target = a * ((df + 3.) * (fixed.val / radius).powi(2) - 1.) * f.val;
            assert!((f.d2[0][0] - target).abs() < 3e-12 * a * f.val + 1e-300);
        }
    }
}

#[test]
fn active_cdf_inverts_the_complete_jet_and_matches_beta_shape_gradients() {
    use ql_math::student_t_cdf_active;
    for (x, n, row) in [
        (0., 4., [0.5, 0.375, 0.0, 0.0, 0.005694807290020509, 0.0]),
        (
            -1e150,
            1e-50,
            [0.5, 5e-201, -201.57276922725896, 0.0, 5e-151, 2.5e49],
        ),
        (
            1.3,
            1e-5,
            [
                0.5000335587314837,
                3.845884323669463e-06,
                3.10577598996561,
                -2.9583846351598573e-06,
                0.38456340401284617,
                -25017.87832392317,
            ],
        ),
        (
            -1e-10,
            2.4,
            [
                0.4999999999639597,
                0.36040282347207636,
                -1.4582097324022504e-12,
                5.1057066658544156e-11,
                0.014582097324022504,
                1.0845775866099434e-12,
            ],
        ),
        (
            1.,
            1e5,
            [
                0.841343536217945,
                0.2419695146705618,
                1.2098475733124806e-11,
                -0.2419695146705618,
                1.2098435405275642e-11,
                -2.4196890973266023e-16,
            ],
        ),
        (
            1e76,
            2.5,
            [
                1.0,
                1.7983492977079302e-266,
                1.2530959676716715e-188,
                -0.0,
                -3.1255465219883468e-264,
                -2.1829220414112956e-186,
            ],
        ),
    ] {
        let y = student_t_cdf_active(D::variable(x, 0), D::variable(n, 1)).unwrap();
        verify(y, row);
    }
    for p in [0.01, 0.5, 0.87] {
        let d = D::variable(2.5, 1);
        let x = student_t_quantile_active(D::variable(p, 0), d).unwrap();
        let recovered = student_t_cdf_active(x, d).unwrap();
        assert!((recovered.val - p).abs() < 2e-15);
        assert!((recovered.d1[0] - 1.).abs() < 1e-13);
        assert!(recovered.d1[1].abs() < 1e-13);
        assert!(recovered.d2.into_iter().flatten().all(|v| v.abs() < 1e-11));
    }
}

#[test]
fn nested_student_derivatives_match_the_cauchy_limit_and_tail() {
    use ql_ad::{Jet1, Real};
    use ql_math::{student_t_cdf, student_t_pdf, student_t_quantile};
    type J = Jet1<Jet1<Dual2<1>>>;
    let t = J::variable(Jet1::variable(Dual2::variable(0., 0)));
    let c = J::from_f64;
    let pi = std::f64::consts::PI;
    let check = |a: J, b: J| {
        let d = a - b;
        for v in [d.v.dv.d2[0][0], d.dv.dv.d2[0][0]] {
            assert!(v.abs() < 2e-11, "{a:?} vs {b:?}");
        }
    };
    let x = t + 0.75;
    let p = t + 0.37;
    check(student_t_pdf(x, 1.).unwrap(), c(1. / pi) / (x * x + 1.));
    check(student_t_cdf(x, 1.).unwrap(), x.atan() / pi + 0.5);
    check(student_t_quantile(p, 1.).unwrap(), ((p - 0.5) * pi).tan());
    check(
        student_t_copula_tail(x, c(1.)).unwrap(),
        c(1.) - ((c(1.) - x) * 0.5).sqrt(),
    );
    let tail = (t + 1.) * 1e-250;
    // Q_1(p) = −cot(πp). At this scale its next term rounds away.
    check(
        student_t_quantile_active(tail, c(1.)).unwrap() * (pi * 1e-250),
        -c(1.) / (t + 1.),
    );
}

#[test]
fn nested_shape_and_observation_match_differentiated_incomplete_beta() {
    use ql_ad::{Jet1, Real};
    use ql_math::student_t_cdf_active;
    let t = Jet1::<Jet1<Dual2<1>>>::variable(Jet1::variable(Dual2::variable(0., 0)));
    let n = t * 1.71 + 5.7;
    let p = t * 0.075 + 0.25;
    let q = student_t_quantile_active(p, n).unwrap();
    // Independent 116-digit incomplete-beta derivatives along the full direction.
    for (out, d3, d4) in [
        (q, 0.08049679265382718, -0.10796158211069223),
        (
            student_t_cdf_active(t * 2.8 - 4., n).unwrap(),
            0.13859181409066212,
            0.611852504574064,
        ),
        (
            student_t_copula_tail(t * (-0.125) + 0.75, n).unwrap(),
            -0.0019734385215005993,
            0.0017039346082786248,
        ),
        (student_t_cdf_active(q, n).unwrap(), 0., 0.),
    ] {
        assert!(out.all_lanes_finite());
        assert!((out.v.dv.d2[0][0] - d3).abs() < 2e-12, "{out:?}");
        assert!((out.dv.dv.d2[0][0] - d4).abs() < 2e-12, "{out:?}");
    }
    // The rho curvature at zero is nu/2 times the slope.
    let r = Dual2::<1>::variable(0., 0);
    let tiny = student_t_copula_tail(r, Dual2::from_value(1e-50)).unwrap();
    assert!((tiny.d2[0][0] / tiny.d1[0] - 5e-51).abs() < 1e-64);
}

#[test]
fn nested_student_quantile_rolls_back_an_unrepresentable_sensitivity() {
    use ql_ad::{Jet1, Real, TapeVar};
    let guard = TapeScope::guard_with_hessian();
    let [p, n] = TapeScope::with_active(|g| [g.input(1e-200), g.input(1.)]);
    let len = || TapeScope::with_active(|g| g.len());
    let before = len();
    assert!(matches!(
        student_t_quantile_active(Jet1::<TapeVar>::variable(p), Jet1::constant(n)),
        Err(MathError::NonFiniteEvaluation)
    ));
    assert_eq!(len(), before);
    let root = student_t_quantile_active(
        Jet1::<TapeVar>::variable(TapeVar::from_f64(0.25)),
        Jet1::constant(n),
    )
    .unwrap();
    let (_, _, h) = guard.stop().unwrap().value_grad_and_hessian(&root.dv, &[n]);
    // Twice differentiate 1 / f(Q(.25, n), n) at n = 1.
    let expected = 13.845047185729446;
    assert!((h[0][0] - expected).abs() < 2e-12, "{h:?}");
}
