mod common;
use common::near;
use ql_rates::{
    ForwardDynamics as Law, ForwardScheme, ForwardStep, MarketExerciseKind as Kind,
    MarketExerciseRight as Right, MarketExerciseSwap as Swap, MarketExerciseTerms as Terms,
    MarketModelDriver as Driver, MarketModelPath as Path, MarketStoppingPolicy as Policy,
    MarketStoppingShock as Shock, TenorEvolutionGrid as Grid,
};

fn contract(
    kind: Kind,
    first: usize,
    n: f64,
    k: f64,
    fixed: f64,
    floating: f64,
    rs: &[Right],
) -> Swap {
    Swap::new(
        Terms {
            first_reset: first,
            kind,
            pay_fixed: true,
            notional: n,
            strike: k,
        },
        &[fixed],
        &[floating],
        rs,
    )
    .unwrap()
}

#[test]
fn three_policy_interpretations_match_independent_paired_cash_and_mark_sample() {
    let t = [0.35, 0.95, 1.52];
    let tau = [0.47, 0.62];
    let obs = [0.16, 0.35, 0.73, 0.95];
    let h = 0.00025;
    let grid = Grid::new(&t, &obs).unwrap();
    let steps = (0..4)
        .map(|i| {
            ForwardStep::new(
                &tau,
                Law::DisplacedLognormal(vec![0.05, 0.08]),
                1,
                &[0., [0.31, 0., 0., 0.44][i]],
                grid.first_alive()[i],
                [2, 1, 2, 1][i],
            )
            .unwrap()
        })
        .collect();
    let evo = grid.bind(steps).unwrap();
    let driver = Driver::Forward(&evo, ForwardScheme::Euler);
    let initial = [0., h, -h].map(|s| Path::new(&t, &tau, &[-0.007, 0.024 + s], 0.986).unwrap());
    for unit in [1., 1e175, 1e-175] {
        let c = contract(
            Kind::EnterPhysical,
            1,
            30. * unit,
            0.025,
            0.59,
            0.56,
            &[
                Right {
                    notice: 0,
                    effective: 1,
                    fee: 0.016 * unit,
                },
                Right {
                    notice: 1,
                    effective: 1,
                    fee: 0.18 * unit,
                },
            ],
        );
        let p = initial
            .each_ref()
            .map(|q| Policy::train_driver(q, driver, &c, 64, 101).unwrap());
        let r = p[0]
            .paired_risk(
                Shock::Retrained(&p[1]),
                Shock::Retrained(&p[2]),
                h,
                2048,
                51877,
            )
            .unwrap();
        assert_eq!(r.base, p[0].price(2048, 51877).unwrap());
        assert_eq!((r.reapplied_flips, r.retrained_flips), (17, Some(23)));
        assert_eq!(r.training_seeds, Some([101, 101]));
        // Direct held-out cash-state replay on 2048 common shocks, not separate
        // estimates of the plus and minus books. mark and physical are distinct.
        for (estimate, (mu, se)) in [
            (r.locked.mark, (9.884079801835, 0.2531511051473)),
            (r.reapplied.mark, (9.388766434898, 1.136492408094)),
            (r.retrained.unwrap().mark, (9.056508041551, 1.343056896757)),
            (r.locked.physical, (10.01137599769, 0.276167891514)),
            (r.reapplied.physical, (6.819451913706, 1.955271754932)),
            (r.boundary.mark, (-0.495313366937, 1.119971014126)),
            (
                r.training_effect.unwrap().physical,
                (-0.7484748765213, 0.999232763522),
            ),
        ] {
            near(estimate.mean / unit, mu, 2e-10);
            near(estimate.standard_error / unit, se, 2e-10);
        }
    }
}

#[test]
fn close_to_zero_time_uses_shocked_fee_and_forces_losses_only_for_locked_elections() {
    let t = [0., 0.5, 1.];
    let tau = [0.5, 0.5];
    let init = Path::new(&t, &tau, &[0.04, 0.02], 1.).unwrap();
    let grid = Grid::new(&t, &[0.5]).unwrap();
    let evo = grid
        .bind(vec![
            ForwardStep::new(&tau, Law::Normal, 1, &[0., 0.], 1, 2).unwrap(),
        ])
        .unwrap();
    let driver = Driver::Forward(&evo, ForwardScheme::Euler);
    let trades = [0.5, 1.5, 0.4].map(|fee| {
        contract(
            Kind::EnterCash,
            0,
            100.,
            0.02,
            0.5,
            0.5,
            &[Right {
                notice: 0,
                effective: 0,
                fee,
            }],
        )
    });
    let p = Policy::train_driver(&init, driver, &trades[0], 4, 17).unwrap();
    let raw = |c| Shock::Market {
        initial: &init,
        driver,
        contract: c,
    };
    let r = p
        .paired_risk(raw(&trades[1]), raw(&trades[2]), 0.01, 4, 91)
        .unwrap();
    near(r.locked.mark.mean, -55., 1e-12);
    near(r.reapplied.mark.mean, -(1. / 1.02 - 0.4) / 0.02, 1e-12);
    near(r.boundary.mark.mean, (1.5 - 1. / 1.02) / 0.02, 1e-12);
    assert_eq!(r.locked.mark, r.locked.physical);
    assert_eq!(r.boundary.physical.standard_error, 0.);
    assert_eq!(r.reapplied_flips, 4);
    assert!(r.retrained.is_none());
    assert!(
        p.paired_risk(raw(&trades[1]), raw(&trades[2]), 0.01, 4, 17)
            .is_err()
    );
    let other = Policy::train_driver(&init, driver, &trades[1], 4, 91).unwrap();
    assert!(
        p.paired_risk(Shock::Retrained(&other), Shock::Retrained(&p), 0.01, 4, 91)
            .is_err()
    );
    assert!(
        p.paired_risk(Shock::Retrained(&other), raw(&trades[2]), 0.01, 4, 92)
            .is_err()
    );
    let delayed = trades[1]
        .clone()
        .with_settlements(vec![ql_rates::MarketExerciseSettlement {
            cash: ql_rates::TenorPayment::Bond(1),
            fee: ql_rates::TenorPayment::AtNotice,
        }])
        .unwrap();
    assert!(
        p.paired_risk(raw(&delayed), raw(&trades[2]), 0.01, 4, 91)
            .is_err()
    );
    let other_model = Grid::new(&t, &[0.5])
        .unwrap()
        .bind(vec![
            ForwardStep::new(&tau, Law::Normal, 2, &[0.; 4], 1, 2).unwrap(),
        ])
        .unwrap();
    let wrong_axes = Shock::Market {
        initial: &init,
        driver: Driver::Forward(&other_model, ForwardScheme::Euler),
        contract: &trades[1],
    };
    assert!(
        p.paired_risk(wrong_axes, raw(&trades[2]), 0.01, 4, 91)
            .is_err()
    );
    let changed = contract(Kind::EnterCash, 0, 100., 0.02, 0.5, 0.5, &[]);
    assert!(
        p.paired_risk(raw(&trades[1]), raw(&changed), 0.01, 4, 92)
            .is_err()
    );
}

#[test]
fn empty_cancellation_keeps_base_delta_and_a_wide_bump_need_not_overflow() {
    let t = [0., 1., 2.];
    let tau = [1., 1.];
    let init = Path::new(&t, &tau, &[0., 0.], 1.).unwrap();
    let evo = Grid::new(&t, &[1.])
        .unwrap()
        .bind(vec![
            ForwardStep::new(&tau, Law::Normal, 1, &[0., 0.], 1, 1).unwrap(),
        ])
        .unwrap();
    let driver = Driver::Forward(&evo, ForwardScheme::Euler);
    for (h, shock, want) in [
        (f64::MAX, f64::MAX, 1.),
        (f64::from_bits(1), f64::from_bits(1), 1.),
        (f64::MAX, 5e-16, f64::from_bits(1)),
    ] {
        let trades = [0., -shock, shock].map(|k| contract(Kind::Cancel, 0, 1., k, 1., 1., &[]));
        let p = Policy::train_driver(&init, driver, &trades[0], 1, 31).unwrap();
        let raw = |c| Shock::Market {
            driver,
            initial: &init,
            contract: c,
        };
        let r = p
            .paired_risk(raw(&trades[1]), raw(&trades[2]), h, 2, 78)
            .unwrap();
        assert_eq!(r.locked.mark.mean, want);
        assert_eq!(r.locked.physical.mean, want);
        assert_eq!(r.reapplied, r.locked);
        assert_eq!(r.boundary.mark.mean, 0.);
        assert_eq!(r.reapplied_flips, 0);
    }
}

#[test]
fn one_right_forward_bump_has_a_closed_normal_caplet_control() {
    use ql_ad::Real;
    let t = [0.3, 0.8, 1.3];
    let tau = [0.51, 0.48];
    let f = 0.024;
    let k = 0.028;
    let h = 0.003;
    let grid = Grid::new(&t, &t[..2]).unwrap();
    let s = [0.013, 0.042];
    let steps = (0..2)
        .map(|i| ForwardStep::new(&tau, Law::Normal, 1, &[0., s[i]], i, 2).unwrap())
        .collect();
    let m = grid.bind(steps).unwrap();
    let driver = Driver::Forward(&m, ForwardScheme::Euler);
    let initial = [f, f + h, f - h].map(|x| Path::new(&t, &tau, &[-0.012, x], 0.97).unwrap());
    let c = contract(
        Kind::EnterPhysical,
        1,
        24.,
        k,
        tau[1],
        tau[1],
        &[Right {
            notice: 1,
            effective: 1,
            fee: 0.,
        }],
    );
    let p = Policy::train_driver(&initial[0], driver, &c, 2, 43).unwrap();
    let leg = |i: usize| Shock::Market {
        initial: &initial[i],
        driver,
        contract: &c,
    };
    let r = p.paired_risk(leg(1), leg(2), h, 8192, 772).unwrap();
    let sd = s[0].hypot(s[1]);
    let df = |x: f64| 0.97 / (1. - 0.012 * tau[0]) / (1. + x * tau[1]);
    let bac = |x: f64| {
        let z = (x - k) / sd;
        (x - k) * z.norm_cdf() + sd * z.norm_pdf()
    };
    let exact = 24. * tau[1] * (df(f + h) * bac(f + h) - df(f - h) * bac(f - h)) / (2. * h);
    let lock = 24.
        * tau[1]
        * ((df(f + h) - df(f - h)) / (2. * h) * bac(f)
            + 0.5 * (df(f + h) + df(f - h)) * ((f - k) / sd).norm_cdf());
    for (got, want) in [(r.locked.mark, lock), (r.reapplied.mark, exact)] {
        assert!(
            (got.mean - want).abs() < 4.5 * got.standard_error,
            "{got:?} expected {want}"
        );
    }
    assert!(r.reapplied_flips > 0);
    assert_eq!(r.locked.physical, r.locked.mark);
}

#[test]
fn a_common_enormous_delta_need_not_hide_a_paired_boundary_change() {
    let t = [0., 0.5, 1.];
    let tau = [0.5; 2];
    let path = Path::new(&t, &tau, &[0.; 2], 1.).unwrap();
    let evo = Grid::new(&t, &[0.5])
        .unwrap()
        .bind(vec![
            ForwardStep::new(&tau, Law::Normal, 1, &[0.; 2], 1, 2).unwrap(),
        ])
        .unwrap();
    let driver = Driver::Forward(&evo, ForwardScheme::Euler);
    let c = [-1., -1e175, 1.].map(|fee| {
        contract(
            Kind::EnterCash,
            0,
            1.,
            0.,
            1.,
            1.,
            &[Right {
                notice: 0,
                effective: 0,
                fee,
            }],
        )
    });
    let p = Policy::train_driver(&path, driver, &c[0], 2, 10).unwrap();
    let shock = |contract| Shock::Market {
        initial: &path,
        driver,
        contract,
    };
    let r = p.paired_risk(shock(&c[1]), shock(&c[2]), 1., 3, 7).unwrap();
    assert_eq!(r.locked.mark.mean, r.reapplied.mark.mean);
    // Both strategies receive the same huge rebate on the plus leg. Only a
    // locked election pays 1 on the minus leg. Difference strategies first.
    assert_eq!(r.boundary.mark.mean, -0.5);
    assert_eq!(r.boundary.physical.mean, -0.5);
    assert_eq!(r.reapplied_flips, 3);
}

#[test]
fn a_fee_remains_risky_below_one_ulp_of_the_common_underlying_mark() {
    let t = [0., 0.5, 1.];
    let tau = [0.5; 2];
    let path = Path::new(&t, &tau, &[0.04, 0.02], 1.).unwrap();
    let m = Grid::new(&t, &[0.5])
        .unwrap()
        .bind(vec![
            ForwardStep::new(&tau, Law::Normal, 1, &[0.; 2], 1, 2).unwrap(),
        ])
        .unwrap();
    let driver = Driver::Forward(&m, ForwardScheme::Euler);
    for kind in [Kind::EnterCash, Kind::EnterPhysical, Kind::Cancel] {
        let c = [1., 2., 0.].map(|fee| {
            Swap::new(
                Terms {
                    kind,
                    pay_fixed: kind != Kind::Cancel,
                    notional: 1e175,
                    strike: 0.02,
                    first_reset: 0,
                },
                &tau[..1],
                &tau[..1],
                &[Right {
                    notice: 0,
                    effective: 0,
                    fee,
                }],
            )
            .unwrap()
            .with_settlements(vec![ql_rates::MarketExerciseSettlement {
                cash: ql_rates::TenorPayment::AtNotice,
                fee: ql_rates::TenorPayment::Bond(1),
            }])
            .unwrap()
        });
        let p = Policy::train_driver(&path, driver, &c[0], 2, 10).unwrap();
        let shock = |contract| Shock::Market {
            initial: &path,
            driver,
            contract,
        };
        let r = p.paired_risk(shock(&c[1]), shock(&c[2]), 1., 3, 7).unwrap();
        for v in [
            r.reapplied.mark,
            r.reapplied.physical,
            r.locked.mark,
            r.locked.physical,
        ] {
            near(v.mean, -1. / 1.02, 1e-15);
            assert_eq!(v.standard_error, 0.);
        }
        assert_eq!(r.boundary.mark.mean, 0.);
    }
}

#[test]
fn the_deterministic_cancellation_base_differences_individual_coupons() {
    use ql_rates::ExerciseSwapCoupon as Coupon;
    let t = [0., 0.5, 1.];
    let tau = [0.5; 2];
    let path = Path::new(&t, &tau, &[0.; 2], 1.).unwrap();
    let m = Grid::new(&t, &[0.5])
        .unwrap()
        .bind(vec![
            ForwardStep::new(&tau, Law::Normal, 1, &[0.; 2], 1, 2).unwrap(),
        ])
        .unwrap();
    let driver = Driver::Forward(&m, ForwardScheme::Euler);
    let common = Coupon {
        notional: 1e175,
        fixed_rate: 1.,
        fixed_accrual: 1.,
        floating_accrual: 1.,
    };
    let c = [1., 2., 0.].map(|x| {
        Swap::from_coupons(
            Kind::Cancel,
            false,
            0,
            vec![
                common,
                Coupon {
                    notional: 1.,
                    fixed_rate: x,
                    ..common
                },
            ],
            &[],
        )
        .unwrap()
    });
    assert_eq!(c[1].base_pv(&path), c[2].base_pv(&path));
    let p = Policy::train_driver(&path, driver, &c[0], 1, 1).unwrap();
    let shock = |contract| Shock::Market {
        initial: &path,
        driver,
        contract,
    };
    let r = p.paired_risk(shock(&c[1]), shock(&c[2]), 1., 3, 8).unwrap();
    assert_eq!(r.reapplied.mark.mean, 1.);
    assert_eq!(r.reapplied.physical, r.reapplied.mark);
}

#[test]
fn the_fee_residual_drives_both_mark_and_delivery_sensitivities() {
    let t = [0., 0.5, 1.];
    let tau = [0.5; 2];
    let path = Path::new(&t, &tau, &[0.; 2], 1.).unwrap();
    let m = Grid::new(&t, &[0.5])
        .unwrap()
        .bind(vec![
            ForwardStep::new(&tau, Law::Normal, 1, &[0.; 2], 1, 2).unwrap(),
        ])
        .unwrap();
    let driver = Driver::Forward(&m, ForwardScheme::Euler);
    let tiny = 2f64.powi(-61);
    for kind in [Kind::EnterCash, Kind::EnterPhysical] {
        let c = [1., 1.5, 0.5].map(|scale| {
            let coupons =
                [-0.25, -2. * tiny * scale].map(|fixed_rate| ql_rates::ExerciseSwapCoupon {
                    notional: 1.,
                    fixed_rate,
                    fixed_accrual: 0.5,
                    floating_accrual: 0.5,
                });
            Swap::from_coupons(
                kind,
                true,
                0,
                coupons.to_vec(),
                &[Right {
                    notice: 0,
                    effective: 0,
                    fee: 0.125,
                }],
            )
            .unwrap()
        });
        let p = c
            .each_ref()
            .map(|trade| Policy::train_driver(&path, driver, trade, 2, 1234).unwrap());
        let r = p[0]
            .paired_risk(
                Shock::Retrained(&p[1]),
                Shock::Retrained(&p[2]),
                0.5 * tiny,
                2,
                2345,
            )
            .unwrap();
        for v in [r.locked, r.reapplied, r.retrained.unwrap()] {
            assert_eq!(v.mark.mean, 1.);
            assert_eq!(v.mark, v.physical);
            assert_eq!(v.mark.standard_error, 0.);
        }
        assert_eq!(r.boundary.mark.mean, 0.);
        assert_eq!(r.training_effect.unwrap().physical.mean, 0.);
    }
}

#[test]
fn cancellation_mark_delta_retains_a_small_pre_effective_coupon() {
    let t = [0., 0.5, 1.];
    let tau = [0.5; 2];
    let path = Path::new(&t, &tau, &[0.; 2], 1.).unwrap();
    let m = Grid::new(&t, &[0.5])
        .unwrap()
        .bind(vec![
            ForwardStep::new(&tau, Law::Normal, 1, &[0.; 2], 1, 2).unwrap(),
        ])
        .unwrap();
    let driver = Driver::Forward(&m, ForwardScheme::Euler);
    let tiny = 2f64.powi(-61);
    for effective in [1, 0] {
        let contracts = [1., 1.5, 0.5].map(|scale| {
            let coupons = [-2. * tiny, 0.25].map(|fixed_rate| ql_rates::ExerciseSwapCoupon {
                // With immediate cancellation vary only the small surrendered coupon.
                notional: if effective == 0 && fixed_rate > 0. {
                    1.
                } else {
                    scale
                },
                fixed_rate,
                fixed_accrual: 0.5,
                floating_accrual: 0.5,
            });
            Swap::from_coupons(
                Kind::Cancel,
                true,
                0,
                coupons.to_vec(),
                &[Right {
                    notice: 0,
                    effective,
                    fee: 0.,
                }],
            )
            .unwrap()
        });
        let policies = contracts
            .each_ref()
            .map(|trade| Policy::train_driver(&path, driver, trade, 2, 1).unwrap());
        let r = policies[0]
            .paired_risk(
                Shock::Retrained(&policies[1]),
                Shock::Retrained(&policies[2]),
                0.5 * tiny,
                3,
                2,
            )
            .unwrap();
        assert_eq!(r.base, policies[0].price(3, 2).unwrap());
        for estimate in [r.locked, r.reapplied, r.retrained.unwrap()] {
            assert_eq!(estimate.physical.mean, effective as f64);
            assert_eq!(estimate.mark, estimate.physical);
        }
    }
}
