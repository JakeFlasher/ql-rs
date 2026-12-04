use ql_credit::{
    DatedSpotLossPool as Pool, GaussianSpotRecovery as Model, SpotRankTie as Tie,
    SurvivalProbabilityCurve as Curve, TrancheError as E, TrancheNameStatus as Status,
    TranchePoolName as Name,
};
use ql_time::{Date, DayCounter as DC};
fn day(n: i32) -> Date {
    Date::from_ymd(2025, 1, 2).unwrap().add_days(n)
}
fn curve(h: f64) -> Curve {
    Curve::new(day(0), vec![1.], vec![h])
}
fn live<'a>(c: &'a Curve, dc: &'a DC, face: f64, r: f64) -> Name<'a> {
    Name {
        original_face: face,
        recovery: r,
        status: Status::Alive {
            curve: c,
            clock: dc,
        },
    }
}
fn id(r: f64) -> Model {
    Model::new(&[], &[], r, 1.).unwrap()
}
fn close(x: f64, y: f64, tol: f64) {
    assert!((x - y).abs() <= tol, "{x:.17e} vs {y:.17e}");
}

#[test]
fn actual_order_history_and_unweighted_mark_survive_a_same_calendar_date() {
    let a = curve(730.);
    let b = curve(1460.);
    let dc = DC::Act365Fixed;
    let known = |order: u32, r, settled| Name {
        original_face: 100.,
        recovery: r,
        status: Status::Defaulted {
            event: day(-1),
            order,
            settlement: day(settled),
        },
    };
    // Original name 1 defaults sooner on its own curve despite its greater Y.
    // Name 2 has microscopic face, but the CDS claim is still 100% LGD.
    let names = [
        known(3, 0.3, 4),
        live(&b, &dc, 19., 1.),
        live(&a, &dc, 1e-300, 0.),
        known(1, 0.5, -1),
        live(&a, &dc, 22., 0.5),
    ];
    let d = Pool::from_paths(
        day(0),
        &names,
        &[id(1.), id(0.), id(0.5)],
        &[vec![0.13, 0., 0., 0., 0., 0.]],
    )
    .unwrap();
    let v = d.rank_panel(day(1)).unwrap();
    let e = v.path_events(0).unwrap();
    assert_eq!(
        v.observed()
            .iter()
            .map(|x| (x.issuer, x.order, x.settlement))
            .collect::<Vec<_>>(),
        [(3, 1, day(-1)), (0, 3, day(4))]
    );
    close(v.observed()[1].loss_given_default, 0.7, 0.);
    assert_eq!(
        e.iter()
            .map(|z| (z.issuer, z.date, z.tied_to_previous))
            .collect::<Vec<_>>(),
        [(1, day(1), false), (2, day(1), false), (4, day(1), true)]
    );
    close(e[1].day_fraction, std::f64::consts::LN_2 / 2., 1e-15);
    let loss = |k, tie| {
        v.additional_rank(k, tie)
            .unwrap()
            .cumulative(day(1))
            .unwrap()
    };
    assert_eq!(loss(1, Tie::Uniform).winner_losses, vec![0.; 5]); // real zero-severity default
    let s = loss(2, Tie::Uniform);
    assert_eq!(s.probability, 1.);
    assert_eq!(s.winner_probabilities, [0., 0., 0.5, 0., 0.5]);
    assert_eq!(s.winner_losses, [0., 0., 0.5, 0., 0.25]);
    assert_eq!(
        loss(3, Tie::IssuerOrder).winner_losses,
        [0., 0., 0., 0., 0.5]
    );
    assert_eq!(v.additional_rank(0, Tie::Uniform).unwrap_err(), E::Domain);
    assert_eq!(v.additional_rank(4, Tie::Uniform).unwrap_err(), E::Domain);
    assert_eq!(v.default_correlation(day(1), 3, 1), Err(E::Unidentified));
}

#[test]
fn within_day_hazard_knots_and_different_clocks_set_the_winner() {
    // A is dormant for the first quarter of day 1; interpolating only its
    // cumulative PD across the day would incorrectly put it ahead of B at .4.
    let a = Curve::new(day(0), vec![0.25 / 365., 1.], vec![0., 4. * 365.]);
    let b = curve(360. * std::f64::consts::LN_2 / 0.4);
    let ns = [
        live(&a, &DC::Act365Fixed, 1., 0.5),
        live(&b, &DC::Act360, 1., 0.5),
    ];
    let r = [vec![0.; 4]];
    let ms = [id(0.5), id(0.5)];
    for (names, ids) in [(ns, [1, 0]), ([ns[1], ns[0]], [0, 1])] {
        let d = Pool::from_paths(day(0), &names, &ms, &r)
            .unwrap()
            .rank_panel(day(1))
            .unwrap();
        let es = d.path_events(0).unwrap();
        assert_eq!([es[0].issuer, es[1].issuer], ids);
        close(es[0].day_fraction, 0.4, 1e-15);
        close(
            es[1].day_fraction,
            0.25 + std::f64::consts::LN_2 / 4.,
            1e-15,
        );
    }
    let start = Date::from_ymd(2024, 2, 28).unwrap();
    let c = Curve::new(start, vec![1.], vec![365.]);
    let v = Pool::from_paths(
        start,
        &[live(&c, &DC::Act365NoLeap, 1., 0.5)],
        &[id(0.5)],
        &[vec![0., 0.]],
    )
    .unwrap()
    .rank_panel(start.add_days(2))
    .unwrap();
    let e = v.path_events(0).unwrap()[0];
    assert_eq!(e.date, start.add_days(2));
    close(e.day_fraction, std::f64::consts::LN_2, 1e-15);
}

#[test]
fn sparse_event_masses_partition_dates_and_correlations_are_empirical() {
    let c = curve(365. * std::f64::consts::LN_2);
    let names = [
        live(&c, &DC::Act365Fixed, 1., 0.),
        live(&c, &DC::Act365Fixed, 1., 0.),
    ];
    // .0, .5 and .9 conditional PD produce cuts at 0,1, and >3 days.
    let rows = [
        vec![-1., 2., 0., 0.],
        vec![-1., 2., 0., 0.],
        vec![2., -1., 0., 0.],
        vec![0.3, 2., 0., 0.],
    ];
    let pool = Pool::from_paths(day(0), &names, &[id(0.), id(0.)], &rows).unwrap();
    let v = pool.rank_panel(day(3)).unwrap();
    close(
        v.default_correlation(day(1), 0, 1).unwrap(),
        -1. / 3_f64.sqrt(),
        2e-15,
    );
    assert_eq!(v.default_correlation(day(1), 0, 0), Ok(1.));
    assert_eq!(v.default_correlation(day(0), 0, 0), Err(E::Unidentified));
    let rank = v.additional_rank(1, Tie::Uniform).unwrap();
    assert_eq!(rank.cumulative(day(1)).unwrap().winner_losses, [0.5, 0.25]);
    assert_eq!(
        rank.interval(day(1), day(3)).unwrap().winner_probabilities,
        [0.25, 0.]
    );
    assert_eq!(rank.cumulative(day(3)).unwrap().probability, 1.);
    assert_eq!(rank.interval(day(1), day(1)).unwrap().probability, 0.);
    assert_eq!(rank.interval(day(3), day(1)), Err(E::Date));
    assert_eq!(rank.cumulative(day(4)), Err(E::Date));
    assert!(pool.rank_panel(day(-1)).is_err());
    assert!(v.path_events(4).is_err());
}

#[test]
fn extreme_hazards_and_close_latents_are_not_synthetic_ties() {
    let c = curve(44.);
    let dc = DC::Act365Fixed;
    let law =
        Pool::from_paths(day(0), &[live(&c, &dc, 1., 0.)], &[id(0.)], &[vec![9., 0.]]).unwrap();
    assert!(
        law.rank_panel(day(355))
            .unwrap()
            .path_events(0)
            .unwrap()
            .is_empty()
    );
    let v = law.rank_panel(day(365)).unwrap();
    let e = v.path_events(0).unwrap()[0];
    let days: f64 = 43.628149113332114 * 365. / 44.;
    assert_eq!(e.date, day(days.ceil() as i32));
    close(e.day_fraction, days - (days.ceil() - 1.), 3e-13);
    let h = 365. * f64::from_bits(1);
    let tiny = curve(h);
    let n = live(&tiny, &dc, 1., 0.);
    let p = Pool::from_paths(
        day(0),
        &[n, n],
        &[id(0.), id(0.)],
        &[vec![-38.46, -38.47, 0., 0.]],
    )
    .unwrap();
    let v = p.rank_panel(day(1)).unwrap();
    let e = v.path_events(0).unwrap();
    assert_eq!(e.len(), 1);
    assert_eq!(e[0].issuer, 1);
    close(e[0].day_fraction, 0.9049551508363, 4e-13);
    // Two distinct finite Gaussian draws can have indistinguishable hazard
    // thresholds. On the *same* clock the ordering is still the ordering of Y.
    let c = curve(1e308);
    let n = live(&c, &dc, 1., 0.);
    let p = Pool::from_paths(
        day(0),
        &[n, n],
        &[id(0.), id(0.)],
        &[vec![-1e300, -1e308, 0., 0.]],
    )
    .unwrap();
    let v = p.rank_panel(day(1)).unwrap();
    let e = v.path_events(0).unwrap();
    assert_eq!([e[0].issuer, e[1].issuer], [1, 0]);
    assert!(!e[1].tied_to_previous);
    let b = curve(5e307);
    let p = Pool::from_paths(
        day(0),
        &[n, live(&b, &dc, 1., 0.)],
        &[id(0.), id(0.)],
        &[vec![-1e300, -1e308, 0., 0.]],
    )
    .unwrap();
    assert!(matches!(p.rank_panel(day(1)), Err(E::Unidentified)));
}

#[test]
fn no_future_event_scenarios_preserve_path_count_and_history() {
    let n = Name {
        original_face: 1.,
        recovery: 0.,
        status: Status::Defaulted {
            event: day(-1),
            order: 0,
            settlement: day(4),
        },
    };
    // Fully known pool: no path-by-name marks or empty per-path allocations.
    let p = Pool::philox(day(0), &[n], &[], usize::MAX, 25)
        .unwrap()
        .rank_panel(day(30))
        .unwrap();
    assert_eq!(p.path_count(), usize::MAX);
    assert_eq!(p.observed()[0].issuer, 0);
    assert!(p.path_events(usize::MAX - 1).unwrap().is_empty());
    assert_eq!(p.default_correlation(day(30), 0, 0), Err(E::Unidentified));
    let c = curve(0.);
    let p = Pool::from_paths(
        day(0),
        &[live(&c, &DC::Act365Fixed, 1., 0.)],
        &[id(0.)],
        &[vec![-1e300, 0.]],
    )
    .unwrap();
    for end in [0, 20] {
        let v = p.rank_panel(day(end)).unwrap();
        assert!(v.path_events(0).unwrap().is_empty());
        assert_eq!(
            v.additional_rank(1, Tie::Uniform)
                .unwrap()
                .cumulative(day(end))
                .unwrap()
                .probability,
            0.
        );
    }
}

#[test]
fn post_hit_hazard_changes_cannot_reverse_a_proven_tie() {
    let rate = 365. * std::f64::consts::LN_2 / 0.61;
    let a = curve(rate);
    let b = Curve::new(day(0), vec![0.66 / 365., 2.], vec![rate, 320.]);
    let c = Curve::new(
        day(0),
        vec![0.66 / 365., 2.],
        vec![rate * (1. + 1e-8), 320.],
    );
    let dc = DC::Act365Fixed;
    for (names, tied) in [
        ([live(&a, &dc, 1., 0.), live(&b, &dc, 1., 1.)], true),
        ([live(&b, &dc, 1., 0.), live(&a, &dc, 1., 1.)], true),
        ([live(&a, &dc, 1., 0.), live(&c, &dc, 1., 1.)], false),
    ] {
        let v = Pool::from_paths(day(0), &names, &[id(0.), id(1.)], &[vec![0.; 4]])
            .unwrap()
            .rank_panel(day(1))
            .unwrap();
        let es = v.path_events(0).unwrap();
        assert_eq!(es[1].tied_to_previous, tied);
        assert_eq!(es[0].issuer, usize::from(!tied)); // known ties: original-order contract
        let stats = |tie| {
            v.additional_rank(1, tie)
                .unwrap()
                .cumulative(day(1))
                .unwrap()
        };
        if tied {
            assert_eq!(es[0].day_fraction, es[1].day_fraction);
            close(es[0].day_fraction, 0.61, 1e-15);
            assert_eq!(stats(Tie::IssuerOrder).winner_probabilities, [1., 0.]);
            assert_eq!(stats(Tie::Uniform).winner_losses, [0.5, 0.]);
        } else {
            assert_eq!(stats(Tie::Uniform).winner_probabilities, [0., 1.]);
        }
    }
}
