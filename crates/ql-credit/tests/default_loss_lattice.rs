use ql_ad::{Dual2, Real};
use ql_credit::{
    ConditionalCreditRegime as Regime, ConditionalSeverityName as Name,
    JointDefaultLossLattice as Lattice, TrancheError,
};

fn layers(book: usize) -> Lattice<f64> {
    let pd = [[0.025, 0.055, 0.1], [0.55, 0.65, 0.8]];
    let w = [0.8, 0.2];
    let regimes: Vec<_> = (0..2)
        .map(|h| Regime {
            weight: w[h],
            names: [2, 4, 4]
                .into_iter()
                .enumerate()
                .map(|(j, face)| {
                    let q = pd[h][j];
                    let lg = if book != 2 {
                        0.5
                    } else if h == 1 {
                        0.58
                    } else {
                        0.5 - 0.08 * w[1] * pd[1][j] / (w[0] * pd[0][j])
                    };
                    Name {
                        default_probability: q,
                        severity: if book == 0 {
                            vec![(face / 2, 1.)]
                        } else {
                            vec![(0, 1. - lg), (face, lg)]
                        },
                    }
                })
                .collect(),
        })
        .collect();
    Lattice::new(0.1, &regimes, 64).unwrap()
}
fn close(x: f64, y: f64) {
    assert!((x - y).abs() < 4e-15, "{x} vs {y}");
}
#[test]
fn the_number_of_defaults_is_not_the_amount_of_loss() {
    let count = layers(0).count_probabilities();
    for (book, p_one_zero, equity, senior) in [
        (0, 0., 0.033031, 0.),
        (1, 0.086965, 0.021141375, 0.012195),
        (2, 0.111801, 0.0194066998, 0.0159854),
    ] {
        let d = layers(book);
        assert_eq!(d.names(), 3);
        close(d.count_row(1).unwrap()[0], p_one_zero);
        for (c, &pc) in count.iter().enumerate() {
            close(d.count_probabilities()[c], pc);
        }
        close(d.expected_layer_loss(0., 1.).unwrap(), 0.0958);
        close(d.expected_layer_loss(0., 0.1).unwrap(), equity);
        close(d.expected_layer_loss(0.5, 1.).unwrap(), senior);
        let es: f64 = count
            .iter()
            .enumerate()
            .map(|(c, p)| p * d.layer_loss_given_count(c, 0.5, 1.).unwrap().unwrap())
            .sum();
        close(es, senior);
        close(d.loss_probabilities().iter().sum(), 1.);
    }
}
#[test]
fn rare_conditional_cash_and_differentiable_relative_weights() {
    let d = Lattice::new(
        1e-20,
        &[Regime {
            weight: f64::MAX,
            names: vec![Name {
                default_probability: 1e-310,
                severity: vec![(1, f64::MAX)],
            }],
        }],
        4,
    )
    .unwrap();
    assert_eq!(d.expected_layer_loss(0., 1.).unwrap(), 0.);
    assert_eq!(d.layer_loss_given_count(1, 0., 1.).unwrap(), Some(1e-20));
    type J = Dual2<2>;
    let a = J::variable(2., 0);
    let q = J::variable(0.75, 1);
    let x = J::from_value;
    let d = Lattice::new(
        0.2,
        &[Regime {
            weight: x(1.),
            names: vec![Name {
                default_probability: q,
                severity: vec![(0, x(3.)), (3, a)],
            }],
        }],
        8,
    )
    .unwrap();
    let v = d.expected_layer_loss(x(0.05), x(0.3)).unwrap();
    close(v.val, 0.75 * (2. / 5.) * 0.25);
    close(v.d1[0], 0.75 * 0.25 * 3. / 25.);
    close(v.d1[1], 0.25 * 2. / 5.);
    close(v.d2[0][1], 0.25 * 3. / 25.);
    close(v.d2[0][0], -0.75 * 0.25 * 6. / 125.);
    assert_eq!(d.count_row(2), None);
}
#[test]
fn support_is_not_silently_truncated_or_wrapped() {
    let regime = |pd, v| Regime {
        weight: 1.,
        names: vec![Name {
            default_probability: pd,
            severity: v,
        }],
    };
    for r in [
        regime(1.05, vec![(1, 1.)]),
        regime(0.1, vec![(1, f64::NAN)]),
        regime(0.1, vec![(1, 0.)]),
        regime(0.1, vec![(1, 1.), (1, 2.)]),
        regime(0.1, vec![(11, 1.)]),
    ] {
        assert!(Lattice::new(0.1, &[r], 50).is_err());
    }
    assert!(matches!(
        Lattice::new(0.1, &[regime(0.1, vec![(10, 1.)])], 21),
        Err(TrancheError::Shape)
    ));
    let d = Lattice::new(0.1, &[regime(0., vec![(10, 1.)])], 22).unwrap();
    assert_eq!(d.layer_loss_given_count(1, 0., 1.).unwrap(), None);
    let tight = Lattice::new(0.1, &[regime(1., vec![(3, 1.)])], 8).unwrap();
    let a = 0.3_f64;
    assert_eq!(
        tight.expected_layer_loss(a, a.next_up()).unwrap(),
        0.1_f64.mul_add(3., -a)
    );
    let empty = Lattice::<f64>::new(
        1.,
        &[Regime {
            weight: 1.,
            names: vec![],
        }],
        1,
    )
    .unwrap();
    assert_eq!(empty.count_row(0).unwrap(), [1.]);

    // Tape rollback on errors in JointDefaultLossLattice::new and layer queries.
    let guard = ql_ad::TapeScope::guard_with_capacity(4_096);
    let w_tv = ql_ad::TapeScope::with_active(|t| t.input(1.0));
    let pd_tv = ql_ad::TapeScope::with_active(|t| t.input(0.3));
    let before = ql_ad::TapeScope::with_active(|t| t.len());
    let bad_regime = Regime {
        weight: w_tv,
        names: vec![
            Name {
                default_probability: pd_tv,
                severity: vec![(1, w_tv)],
            },
            Name {
                default_probability: pd_tv,
                severity: vec![(1, ql_ad::TapeVar::from_f64(-1.0))],
            },
        ],
    };
    assert!(Lattice::new(0.2, &[bad_regime], 64).is_err());
    assert_eq!(ql_ad::TapeScope::with_active(|t| t.len()), before);

    let ok_lat = Lattice::new(
        0.2,
        &[Regime {
            weight: w_tv,
            names: vec![Name {
                default_probability: pd_tv,
                severity: vec![(1, w_tv)],
            }],
        }],
        64,
    )
    .unwrap();
    let before_q = ql_ad::TapeScope::with_active(|t| t.len());
    assert!(
        ok_lat
            .expected_layer_loss(ql_ad::TapeVar::from_f64(0.5), ql_ad::TapeVar::from_f64(0.2))
            .is_err()
    );
    assert_eq!(ql_ad::TapeScope::with_active(|t| t.len()), before_q);
    assert!(
        ok_lat
            .layer_loss_given_count(
                9,
                ql_ad::TapeVar::from_f64(0.0),
                ql_ad::TapeVar::from_f64(0.5)
            )
            .is_err()
    );
    assert_eq!(ql_ad::TapeScope::with_active(|t| t.len()), before_q);
    let _ = guard.stop();
}

#[test]
fn singleton_weights_are_constant_after_normalization_at_every_scale() {
    type J = Dual2<1>;
    let w = J::variable(1e-310, 0);
    for (weight, severity) in [(w, J::one()), (J::one(), w)] {
        let d = Lattice::new(
            0.5,
            &[Regime {
                weight,
                names: vec![Name {
                    default_probability: J::from_value(0.25),
                    severity: vec![(1, severity)],
                }],
            }],
            4,
        )
        .unwrap();
        let v = d.expected_layer_loss(J::zero(), J::one()).unwrap();
        assert_eq!((v.val, v.d1, v.d2), (0.125, [0.], [[0.]]));
    }
}

#[test]
fn combine_risk_before_rounding_the_last_loss_or_probability_unit() {
    let tiny = f64::from_bits(1);
    let at = |pd| {
        Lattice::new(
            0.25,
            &[Regime {
                weight: 1.,
                names: vec![Name {
                    default_probability: pd,
                    severity: vec![(1, 0.5), (2, 0.5)],
                }],
            }],
            6,
        )
        .unwrap()
    };
    // Both positive severities exhaust the layer, so its entire width is due.
    let hit = at(1.);
    assert_eq!(hit.expected_layer_loss(0., tiny).unwrap(), tiny);
    assert_eq!(hit.layer_loss_given_count(1, 0., tiny).unwrap(), Some(tiny));
    // Each default state has probability half the smallest subnormal.
    // The total default probability and conditional mean remain identifiable.
    let rare = at(tiny);
    assert_eq!(rare.count_row(1).unwrap(), [0.; 3]);
    assert_eq!(rare.count_probabilities()[1], tiny);
    assert_eq!(rare.layer_loss_given_count(1, 0., 1.).unwrap(), Some(0.375));
}

#[test]
fn rare_probability_scaling_keeps_a_large_representable_tangent() {
    type J = Dual2<1>;
    let mut pd = J::from_value(1e-310);
    pd.d1[0] = 1e300;
    let d = Lattice::new(
        0.25,
        &[Regime {
            weight: J::one(),
            names: vec![Name {
                default_probability: pd,
                severity: vec![(1, J::one())],
            }],
        }],
        4,
    )
    .unwrap();
    let loss = d.expected_layer_loss(J::zero(), J::one()).unwrap();
    assert_eq!(loss.val, pd.val * 0.25);
    assert_eq!(loss.d1, [2.5e299]);
    assert_eq!(loss.d2, [[0.]]);
}
