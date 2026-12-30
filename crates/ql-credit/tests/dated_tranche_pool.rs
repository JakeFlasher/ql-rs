use ql_ad::{Dual2, Real};
use ql_credit::{
    DatedTranchePool as Pool, FactorCopulaFamily as Family, LossAggregationMethod as Method,
    SurvivalProbabilityCurve as Curve, TrancheError as E, TrancheLossLaw,
    TrancheNameStatus as Status, TranchePoolModel as Model, TranchePoolName as Name,
};
use ql_time::{Date, DayCounter as Clock};
fn origin() -> Date {
    Date::from_ymd(2025, 1, 2).unwrap()
}
fn day(d: i32) -> Date {
    origin().add_days(d)
}
fn near(x: f64, y: f64, tol: f64) {
    assert!((x - y).abs() <= tol, "{x:e} != {y:e}");
}
fn alive<'a, T: Real>(face: T, recovery: T, curve: &'a Curve<T>, clock: &'a Clock) -> Name<'a, T> {
    Name {
        original_face: face,
        recovery,
        status: Status::Alive { curve, clock },
    }
}
fn exact<T: Real>() -> Model<T> {
    Model::Independent { max_states: 1024 }
}
fn factor<T: Real>(copula: Family<T>) -> Model<T> {
    Model::Factor {
        copula,
        aggregation: Method::MeanPreservingBucketing { buckets: 100 },
    }
}

#[test]
fn three_name_etl_matches_physical_state_enumeration_at_actual_reference_dates() {
    let hs = [0.018, 0.041, 0.09];
    let curves = hs.map(|h| Curve::try_new(origin(), vec![1.], vec![h]).unwrap());
    let face = [20., 30., 50.];
    let names: [_; 3] =
        std::array::from_fn(|i| alive(face[i], 0.4, &curves[i], &Clock::Act365Fixed));
    let p = Pool::new(origin(), &names, exact()).unwrap();
    assert_eq!(p.history().pool_notional(), 100.);
    for days in [0, 153, 181, 300, 365] {
        let ps = hs.map(|h| -(-h * f64::from(days) / 365.).exp_m1());
        for (a, d) in [(0., 0.1), (0.1, 0.4), (0.4, 0.75), (0., 1.)] {
            let mut value = 0.;
            for state in 0..8 {
                let mut cash = 0.;
                let mut probability = 1.;
                for i in 0..3 {
                    if state & (1 << i) != 0 {
                        cash += face[i] * 0.6;
                        probability *= ps[i];
                    } else {
                        probability *= 1. - ps[i];
                    }
                }
                value += probability * (cash - 100. * a).max(0.).min(100. * (d - a));
            }
            near(
                100. * p.expected_layer_loss(day(days), a, d).unwrap(),
                value,
                2e-14,
            );
        }
    }
    // Real QL b6efb790 Basket + RecursiveGaussLossModel, currency amounts.
    near(
        100. * p.expected_layer_loss(day(153), 0.1, 0.4).unwrap(),
        0.896488687732819,
        6e-9,
    );
    near(
        100. * p.expected_layer_loss(day(365), 0.4, 0.75).unwrap(),
        0.03134720593072053,
        6e-9,
    );
    for settle in [75, 153] {
        let mut seasoned = names;
        seasoned[2].status = Status::Defaulted {
            event: day(61),
            order: 0,
            settlement: day(settle),
        };
        let p = Pool::new(day(117), &seasoned, exact()).unwrap();
        let h = p.history();
        assert_eq!(h.events()[0].settlement, day(settle));
        near(h.realized_loss(day(117)).unwrap(), 0.30, 1e-16);
        near(100. * h.event_allocation(0, 0.1, 0.4).unwrap(), 20., 4e-15);
        let (a, d) = h.residual_strikes(day(117), 0.1, 0.4).unwrap();
        // Either survivor alone consumes the remaining ten on the original pool.
        let prob = -(-0.059_f64 * (365. - 117.) / 365.).exp_m1();
        near(
            p.expected_layer_loss(day(365), a, d).unwrap() * 100.,
            10. * prob,
            2e-15,
        );
    }
}

#[test]
fn post_asof_hazard_integrals_survive_an_underflowed_earlier_survival() {
    let c = Curve::try_new(origin(), vec![1., 2.4, 2.7], vec![1000., 0.02, 0.08]).unwrap();
    let d = Curve::try_new(origin(), vec![1.], vec![0.06]).unwrap();
    assert_eq!(c.survival_probability(2.), 0.);
    let p = Pool::new(
        day(730),
        &[
            alive(20., 0.3, &c, &Clock::Act365Fixed),
            alive(30., 0.7, &d, &Clock::Act360),
        ],
        exact(),
    )
    .unwrap();
    let qs = p.survivor_probabilities(day(1095)).unwrap();
    near(qs[0], -(-0.056_f64).exp_m1(), 3e-16);
    near(qs[1], -(-0.06_f64 * 365. / 360.).exp_m1(), 3e-16);
    near(
        p.expected_layer_loss(day(1095), 0., 1.).unwrap(),
        0.28 * qs[0] + 0.18 * qs[1],
        3e-16,
    );
    assert_eq!(p.expected_layer_loss(day(729), 0., 1.), Err(E::Date));
    assert_eq!(p.expected_layer_loss(day(730), 0., 0.8), Ok(0.));
}

#[test]
fn mo_sectors_and_saturated_marginals_keep_source_name_order() {
    let curves = [0.22_f64, 0.8, 0.06]
        .map(|q| Curve::try_new(origin(), vec![1.], vec![-(-q).ln_1p()]).unwrap());
    let names = [
        alive(20., 0.5, &curves[0], &Clock::Act365Fixed),
        alive(10., 1., &curves[1], &Clock::Act365Fixed),
        Name {
            original_face: 30.,
            recovery: 0.5,
            status: Status::Defaulted {
                event: origin(),
                order: 0,
                settlement: day(3),
            },
        },
        alive(40., 0.25, &curves[2], &Clock::Act365Fixed),
    ];
    for sectors in [[1, 0, 1], [1, 1, 0]] {
        let p = Pool::new(
            origin(),
            &names,
            factor(Family::MarshallOlkin {
                systemic_intensity: 0.3,
                sector_intensities: vec![0.17, 0.82],
                sector_assignments: sectors.to_vec(),
            }),
        )
        .unwrap();
        assert_eq!(p.survivor_indices(), &[0, 1, 3]);
        let l = [0.17, 0.82];
        let a = -0.78_f64.ln() / (1.3 + l[sectors[0]]);
        let b = -0.94_f64.ln() / (1.3 + l[sectors[2]]);
        let mut hazard = a + b + 0.3 * a.max(b);
        for (g, lg) in l.into_iter().enumerate() {
            hazard += lg
                * (if sectors[0] == g { a } else { 0. }).max(if sectors[2] == g { b } else { 0. });
        }
        let none = (-hazard).exp();
        let both = 1. - 0.78 - 0.94 + none;
        near(
            p.expected_layer_loss(day(365), 0., 0.05).unwrap(),
            0.05 * (1. - none),
            3e-15,
        );
        near(
            p.expected_layer_loss(day(365), 0.31, 0.36).unwrap(),
            0.05 * both,
            3e-15,
        );
    }

    let sure = Curve::try_new(origin(), vec![1.], vec![1000.]).unwrap();
    let s = [
        alive(20., 0.5, &sure, &Clock::Act365Fixed),
        alive(40., 0.5, &curves[0], &Clock::Act365Fixed),
        alive(40., 1., &curves[1], &Clock::Act365Fixed),
    ];
    let p = Pool::new(
        origin(),
        &s,
        factor(Family::Gaussian {
            loadings: vec![0.45, 0.8, 0.1],
        }),
    )
    .unwrap();
    // A sure new loss is not a recorded cash settlement. Only one random
    // loss remains, so its marginal subsequent tranche PV is exact.
    assert!(p.history().events().is_empty());
    near(
        p.expected_layer_loss(day(365), 0.11, 0.16).unwrap(),
        0.22 * 0.05,
        4e-16,
    );
}

#[test]
fn independence_transports_hazard_jets_but_rejects_an_active_attachment_kink() {
    type D = Dual2<2>;
    let q0 = Curve::try_new(origin(), vec![1.], vec![D::variable(0.10, 0)]).unwrap();
    let q1 = Curve::try_new(origin(), vec![1.], vec![D::variable(0.20, 1)]).unwrap();
    let p = Pool::new(
        origin(),
        &[
            alive(D::one(), D::from_value(0.2), &q0, &Clock::Act365Fixed),
            alive(D::one(), D::from_value(0.7), &q1, &Clock::Act365Fixed),
        ],
        exact(),
    )
    .unwrap();
    let z = p
        .expected_layer_loss(day(365), D::from_value(0.45), D::from_value(0.5))
        .unwrap();
    near(
        z.val,
        0.05 * (-(-0.10_f64).exp_m1()) * (-(-0.20_f64).exp_m1()),
        3e-16,
    );
    near(z.d2[0][1], 0.05 * (-0.3_f64).exp(), 3e-15);
    assert!(matches!(
        p.expected_layer_loss(day(365), D::variable(0.4, 0), D::from_value(0.5)),
        Err(E::UndefinedRisk)
    ));
}

#[test]
fn tiny_excess_full_recovery_budget_and_invalid_inputs() {
    let c = Curve::try_new(origin(), vec![1.], vec![1000.]).unwrap();
    let n = [
        alive(0.5, 0., &c, &Clock::Act365Fixed),
        alive(0.25, 1.0_f64.next_down(), &c, &Clock::Act365Fixed),
        alive(0.25, 1., &c, &Clock::Act365Fixed),
    ];
    let p = Pool::new(origin(), &n, exact()).unwrap();
    assert_eq!(
        p.expected_layer_loss(day(365), 0.5, 0.5_f64.next_up())
            .unwrap(),
        2.0_f64.powi(-55)
    );
    let mut defaults = n;
    for (i, x) in defaults.iter_mut().enumerate() {
        x.original_face = [0.1, 0.2, 0.7][i];
        x.recovery = 0.;
        x.status = Status::Defaulted {
            event: origin(),
            order: i as u32,
            settlement: day(1),
        };
    }
    let empty = Pool::new(origin(), &defaults, exact()).unwrap();
    assert!(empty.survivor_indices().is_empty());
    assert_eq!(empty.history().realized_loss(origin()).unwrap(), 1.);
    assert_eq!(empty.expected_layer_loss(day(365), 0., 1.).unwrap(), 0.);
    assert!(
        Pool::new(
            origin(),
            &n,
            factor(Family::Gaussian {
                loadings: vec![0.1; 2]
            })
        )
        .is_err()
    );
    let moderate = Curve::try_new(origin(), vec![1.], vec![0.1]).unwrap();
    let p = Pool::new(
        origin(),
        &[alive(0.5, 0., &moderate, &Clock::Act365Fixed); 4],
        Model::Independent { max_states: 4 },
    )
    .unwrap();
    assert_eq!(p.expected_layer_loss(day(365), 0.2, 0.35), Err(E::Shape));
}

#[test]
fn elliptical_orthants_and_clayton_tail_reprice_with_both_aggregation_laws() {
    let c = Curve::try_new(origin(), vec![1.], vec![std::f64::consts::LN_2]).unwrap();
    let n = [
        alive(1., 0.6, &c, &Clock::Act365Fixed),
        alive(3., 0.6, &c, &Clock::Act365Fixed),
    ];
    let g = 0.25 + (-0.28_f64).asin() / std::f64::consts::TAU;
    for (family, prob) in [
        (
            Family::Gaussian {
                loadings: vec![0.4, -0.7],
            },
            g,
        ),
        (
            Family::StudentT {
                loadings: vec![0.4, -0.7],
                df_market: 6.,
            },
            g,
        ),
        (Family::Clayton { theta: 1. }, 1. / 3.),
    ] {
        for aggregation in [
            Method::MeanPreservingBucketing { buckets: 100 },
            Method::ExactLatticeFft { grid_power: 8 },
        ] {
            let p = Pool::new(
                origin(),
                &n,
                Model::Factor {
                    copula: family.clone(),
                    aggregation,
                },
            )
            .unwrap();
            // The interval is away from either individual loss (0.1 and 0.3)
            // and from the two-default amount (0.4), including lattice splits.
            near(
                p.expected_layer_loss(day(365), 0.31, 0.36).unwrap(),
                0.05 * prob,
                1e-8,
            );
            near(p.expected_layer_loss(day(365), 0., 1.).unwrap(), 0.2, 2e-16);
        }
    }
}

#[test]
fn failed_history_pool_and_surface_paths_restore_the_callers_tape() {
    use ql_ad::{TapeScope, TapeVar};
    use ql_credit::{DatedEtlSurface, EtlPillar, TrancheHistory, TrancheLossEvent};
    let _guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(0.5));
    let c = TapeVar::from_f64;
    let len = || TapeScope::with_active(|t| t.len());
    let event = |order, loss| TrancheLossEvent {
        event: origin(),
        order,
        settlement: origin(),
        loss,
    };
    let before = len();
    assert_eq!(
        TrancheHistory::new(origin(), c(1.), vec![event(0, x), event(1, c(0.6))]).unwrap_err(),
        E::InconsistentLoss,
    );
    assert_eq!(len(), before);
    let history = TrancheHistory::new(origin(), c(1.), vec![event(0, x)]).unwrap();
    let before = len();
    assert_eq!(
        history.event_allocation(0, c(0.5), c(0.6)),
        Err(E::UndefinedRisk)
    );
    assert_eq!(
        history.residual_strikes(origin(), c(0.5), c(0.6)),
        Err(E::UndefinedRisk)
    );
    assert_eq!(len(), before);

    let curve = Curve::try_new(origin(), vec![1.], vec![x]).unwrap();
    let names = [alive(x, c(0.), &curve, &Clock::Act365Fixed); 2];
    let before = len();
    assert_eq!(
        Pool::new(origin(), &names, Model::Independent { max_states: 0 }).unwrap_err(),
        E::Shape
    );
    assert_eq!(len(), before);
    let pool = Pool::new(origin(), &names, Model::Independent { max_states: 2 }).unwrap();
    let before = len();
    assert_eq!(
        pool.expected_layer_loss(day(365), c(0.1), c(0.9)),
        Err(E::Shape)
    );
    assert_eq!(len(), before);

    let row = |b| EtlPillar {
        date: day(365),
        detachments: vec![0.5],
        base_losses: vec![c(b)],
        index_loss: x,
    };
    assert_eq!(
        DatedEtlSurface::new(origin(), 1., vec![row(0.05)], &[]).unwrap_err(),
        E::InconsistentLoss
    );
    assert_eq!(len(), before);
    let surface = DatedEtlSurface::new(origin(), 1., vec![row(0.35)], &[]).unwrap();
    let before = len();
    assert_eq!(
        surface.expected_layer_loss(day(365), x, c(0.6)),
        Err(E::UndefinedRisk)
    );
    assert_eq!(len(), before);
    let v = surface
        .expected_layer_loss(day(365), c(0.5), c(1.))
        .unwrap();
    near(TapeScope::gradient_from(v).gradient(x), 1., 1e-14);
}
#[test]
fn full_and_senior_balance_keep_a_sub_ulp_recovery_and_its_risk() {
    type J = Dual2<1>;
    let z = J::from_value;
    let c = Curve::try_new(origin(), vec![1.], vec![z(1000.)]).unwrap();
    let r = J::variable(1e-18, 0);
    let p = Pool::new(
        origin(),
        &[alive(z(1e20), r, &c, &Clock::Act365Fixed)],
        exact(),
    )
    .unwrap();
    for a in [0., 1f64.next_down()] {
        let (loss, bal) = p
            .expected_layer_loss_and_balance(day(365), z(a), z(1.))
            .unwrap();
        assert_eq!(loss.val, (1. - a) - r.val);
        assert_eq!(bal.val, r.val);
        assert_eq!(bal.d1, [1.]);
        assert_eq!(loss.d1, [-1.]);
    }
}

#[test]
fn full_book_needs_only_marginals_when_normalized_weights_round_up() {
    let c = Curve::try_new(origin(), vec![1.], vec![40.]).unwrap();
    for r in [0., 1e-18] {
        let names = [4., 11.].map(|n| alive(n, r, &c, &Clock::Act365Fixed));
        let pool = Pool::new(origin(), &names, Model::Independent { max_states: 1 }).unwrap();
        let (loss, bal) = pool
            .expected_layer_loss_and_balance(day(365), 0., 1.)
            .unwrap();
        assert_eq!(loss, 1.);
        near(bal, r + (-40.0_f64).exp(), 2e-33);
    }
}

#[test]
fn recorded_tiny_recovery_keeps_the_senior_balance_and_event_allocation() {
    let a = 1f64.next_down();
    let r = 1e-18;
    let n = Name {
        original_face: 1e20,
        recovery: r,
        status: Status::Defaulted {
            event: day(0),
            order: 0,
            settlement: day(10),
        },
    };
    let p = Pool::new(origin(), &[n], exact()).unwrap();
    let h = p.history();
    assert_eq!(h.residual_strikes(origin(), a, 1.).unwrap(), (0., r));
    assert_eq!(h.event_allocation(0, a, 1.).unwrap(), (1. - a) - r);
}
