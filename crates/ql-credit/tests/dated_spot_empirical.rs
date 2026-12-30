use ql_credit::{
    DatedSpotLossPool as Pool, DatedSpotRankPanel as Panel, GaussianSpotRecovery as Model,
    LossTail, SpotLayerTie as Tie, SpotLossBasis as Basis, SpotLossBuildError as BuildError,
    SurvivalProbabilityCurve as Curve, TrancheError as E, TrancheNameStatus as Status,
    TranchePoolName as Name,
};
use ql_time::{Date, DayCounter as DC};
fn day(n: i32) -> Date {
    Date::from_ymd(2025, 1, 2).unwrap().add_days(n)
}
fn id(r: f64) -> Model {
    Model::new(&[], &[], r, 1.).unwrap()
}
fn hazard() -> Curve {
    Curve::new(day(0), vec![1.], vec![std::f64::consts::LN_2])
}
fn live(c: &Curve, x: f64, r: f64) -> Name<'_> {
    Name {
        original_face: x,
        recovery: r,
        status: Status::Alive {
            curve: c,
            clock: &DC::Act365Fixed,
        },
    }
}
fn marks(n: usize, hit: &[usize]) -> Vec<f64> {
    let mut r = vec![1.; n];
    for &i in hit {
        r[i] = -1.;
    }
    r.resize(n * 2, 0.);
    r
}
fn close(x: f64, y: f64) {
    assert!(
        (x - y).abs() <= 3e-14 * y.abs() + f64::from_bits(1),
        "{x:.17e} vs {y:.17e}"
    );
}
fn sum(x: &[f64]) -> f64 {
    x.iter().sum()
}
fn discrete(rows: &[Vec<f64>], scaled: f64) -> Panel {
    let cv = hazard();
    let n = [0.125, 0.25, 0.25, 0.375].map(|v| live(&cv, v * scaled, 0.));
    let m = n.map(|_| id(0.));
    Pool::from_paths(day(0), &n, &m, rows)
        .unwrap()
        .rank_panel(day(365))
        .unwrap()
}

#[test]
fn exact_loss_atoms_use_lower_quantiles_and_the_fraction_of_every_tied_scenario() {
    let rows = [
        marks(4, &[]),
        marks(4, &[0]),
        marks(4, &[1]),
        marks(4, &[2]),
    ];
    for scale in [1e-250, 1., 1e250] {
        let d = discrete(&rows, scale)
            .loss_distribution(day(365), 0., 1., Basis::Additional, Tie::IssuerOrder)
            .unwrap();
        assert_eq!(
            d.loss_atoms()
                .iter()
                .map(|a| (a.loss, a.paths))
                .collect::<Vec<_>>(),
            [(0., 1), (0.125, 1), (0.25, 2)]
        );
        assert_eq!(d.cdf(0.125), Ok(0.5));
        assert_eq!(d.tail_probability(0.125, LossTail::Inclusive), Ok(0.75));
        assert_eq!(d.tail_probability(0.125, LossTail::Strict), Ok(0.5));
        assert_eq!(d.quantile(0.5), Ok(0.125));
        assert_eq!(d.quantile(0.5_f64.next_up()), Ok(0.25));
        assert_eq!(d.quantile(0.), Ok(0.));
        assert_eq!(d.quantile(1.), Ok(0.25));
        let z = d.tail_report(0.).unwrap();
        assert_eq!(z.es_contributions, [0.03125, 0.0625, 0.0625, 0.]);
        assert_eq!(z.expected_shortfall, 0.15625);
        assert_eq!(z.var_contributions, [0.; 4]);
        for u in [0.75, 0.875, 1_f64.next_down(), 1.] {
            let z = d.tail_report(u).unwrap();
            assert_eq!(z.var_contributions, [0., 0.125, 0.125, 0.]);
            assert_eq!(z.es_contributions, z.var_contributions);
            assert_eq!(z.expected_shortfall, 0.25);
        }
        assert_eq!(d.contributions_at_loss(0.2), Err(E::Unidentified));
        assert_eq!(d.quantile(f64::NAN), Err(E::Domain));
    }
    // float arithmetic gives .1*10=1 exactly, but the submitted binary
    // confidence is strictly above one tenth.
    let mut r = vec![marks(4, &[0]); 10];
    r[7] = marks(4, &[]);
    let v = discrete(&r, 1.)
        .loss_distribution(day(365), 0., 1., Basis::Cumulative, Tie::IssuerOrder)
        .unwrap();
    assert_eq!(v.quantile(0.1_f64.next_down()), Ok(0.));
    assert_eq!(v.quantile(0.1), Ok(0.125));
}

#[test]
fn clipped_simultaneous_losses_have_distinct_ordered_proportional_and_uniform_allocations() {
    let c = hazard();
    let names = [live(&c, 0.5, 0.), live(&c, 0.2, 0.), live(&c, 0.3, 1.)];
    let ids = names.map(|n| id(n.recovery));
    let row = marks(3, &[0, 1, 2]);
    let v = Pool::from_paths(day(0), &names, &ids, &[row.clone(), row])
        .unwrap()
        .rank_panel(day(365))
        .unwrap();
    let get = |tie| v.loss_distribution(day(365), 0.3, 0.55, Basis::Cumulative, tie);
    for (tie, expected) in [
        (Tie::IssuerOrder, [0.2, 0.05, 0.]),
        (Tie::ProRata, [0.25 * 5. / 7., 0.25 * 2. / 7., 0.]),
        (Tie::Uniform { max_terms: 8 }, [0.225, 0.025, 0.]),
    ] {
        let p = get(tie).unwrap();
        assert_eq!(p.joint_atoms()[0].defaults, 3);
        let z = p.tail_report(0.9).unwrap();
        for (x, y) in z.var_contributions.iter().zip(expected) {
            close(*x, y);
        }
        close(sum(&z.es_contributions), z.expected_shortfall);
    }
    assert!(matches!(
        get(Tie::Uniform { max_terms: 7 }),
        Err(BuildError::TieBudget { max_terms: 7 })
    ));
    // A linear full pool and a fully capped block need no subset evaluations.
    for (a, d) in [(0., 1.), (0.9, 1.)] {
        let z = v
            .loss_distribution(
                day(365),
                a,
                d,
                Basis::Additional,
                Tie::Uniform { max_terms: 0 },
            )
            .unwrap();
        close(
            z.expected_shortfall(0.2).unwrap(),
            if a == 0. { 0.7 } else { 0. },
        );
    }
}

#[test]
fn future_write_down_is_not_the_difference_of_two_rounded_cumulative_tranche_marks() {
    let c = hazard();
    let eps = 2_f64.powi(-53);
    let small = 2_f64.powi(-54);
    let a = 0.125;
    let d = 0.5;
    let n = [
        Name {
            original_face: 0.5,
            recovery: eps,
            status: Status::Defaulted {
                event: day(-1),
                order: 0,
                settlement: day(4),
            },
        },
        live(&c, 0.125, 0.5),
        live(&c, 0.125, 1.),
        live(&c, 0.25, 0.),
    ];
    let m = [id(0.5), id(1.), id(0.)];
    let zr = -ql_math::inv_norm_cdf_f64(small);
    // Name 2 genuinely defaults on row 0 with LGD zero; row 3 has two
    // defaults with the tiny mark entering before the cap is exhausted.
    let mut rows = vec![
        marks(3, &[1]),
        marks(3, &[0]),
        marks(3, &[2]),
        marks(3, &[0, 2]),
    ];
    for x in &mut rows {
        x[3] = zr;
    }
    rows[3][0] = -1.5;
    let panel = Pool::from_paths(day(0), &n, &m, &rows)
        .unwrap()
        .rank_panel(day(365))
        .unwrap();
    let f = panel
        .loss_distribution(day(365), a, d, Basis::Additional, Tie::IssuerOrder)
        .unwrap();
    let hist = panel
        .loss_distribution(day(0), a, d, Basis::Cumulative, Tie::IssuerOrder)
        .unwrap();
    let cum = panel
        .loss_distribution(day(365), a, d, Basis::Cumulative, Tie::IssuerOrder)
        .unwrap();
    let tiny = f.loss_atoms()[1].loss;
    close(tiny, 0.125 * small);
    assert_eq!(hist.loss_atoms()[0].loss + tiny, hist.loss_atoms()[0].loss);
    assert_eq!(
        f.joint_atoms()
            .iter()
            .map(|x| (x.defaults, x.paths))
            .collect::<Vec<_>>(),
        [(1, 1), (1, 1), (1, 1), (2, 1)]
    );
    assert_eq!(hist.joint_atoms()[0].defaults, 1);
    assert_eq!(cum.joint_atoms().first().unwrap().defaults, 2);
    assert_eq!(cum.loss_atoms().len(), 2);
    assert_eq!(f.loss_atoms().len(), 3);
    let z = f.tail_report(0.625).unwrap();
    close(z.var, small);
    close(z.expected_shortfall, small);
    close(z.es_contributions[1], 0.5 * tiny);
    close(z.es_contributions[3], small - 0.5 * tiny);
    assert_eq!(z.es_contributions[0], 0.);
    let known = hist.tail_report(0.99).unwrap();
    assert_eq!(known.es_contributions, [known.var, 0., 0., 0.]);
}

#[test]
fn row_permutation_cannot_break_a_var_atom_and_invalid_dates_do_not_extend_horizon() {
    let rows = [
        marks(4, &[]),
        marks(4, &[0]),
        marks(4, &[1]),
        marks(4, &[2]),
    ];
    let r: Vec<_> = rows.iter().rev().cloned().collect();
    let p = discrete(&rows, 1.);
    let q = discrete(&r, 1.);
    let v = |p: &Panel| {
        p.loss_distribution(day(365), 0.03, 0.21, Basis::Additional, Tie::IssuerOrder)
            .unwrap()
            .tail_report(0.8625)
            .unwrap()
    };
    assert_eq!(v(&p), v(&q));
    assert!(
        p.loss_distribution(day(366), 0., 1., Basis::Additional, Tie::ProRata)
            .is_err()
    );
    assert!(
        p.loss_distribution(day(365), 0.6, 0.4, Basis::Cumulative, Tie::ProRata)
            .is_err()
    );
    let known = Name {
        original_face: 1.,
        recovery: 0.4,
        status: Status::Defaulted {
            event: day(-1),
            order: 0,
            settlement: day(3),
        },
    };
    let p = Pool::philox(day(0), &[known], &[], usize::MAX, 123)
        .unwrap()
        .rank_panel(day(90))
        .unwrap();
    let law = p
        .loss_distribution(day(90), 0., 1., Basis::Additional, Tie::ProRata)
        .unwrap();
    assert_eq!(law.path_count(), usize::MAX);
    assert_eq!(law.loss_atoms()[0].paths, usize::MAX);
    assert_eq!(law.quantile(1.), Ok(0.));
    assert_eq!(law.tail_report(0.5).unwrap().es_contributions, [0.]);
}

#[test]
fn thin_subnormal_losses_do_not_fabricate_an_attribution_rounding_unit() {
    let c = hazard();
    let n = [live(&c, 1., 0.5); 2];
    let m = [id(0.5), id(0.5)];
    for (shock, units) in [(38.47, 1u64), (38.45, 2)] {
        let d = Pool::from_paths(day(0), &n, &m, &[vec![-1., -1., shock, shock]])
            .unwrap()
            .rank_panel(day(365))
            .unwrap()
            .loss_distribution(
                day(365),
                0.,
                1.,
                Basis::Additional,
                Tie::Uniform { max_terms: 0 },
            )
            .unwrap();
        let q = f64::from_bits(units);
        assert_eq!(d.quantile(0.3), Ok(q));
        assert_eq!(d.expected_shortfall(0.75), Ok(q));
        if units == 1 {
            assert_eq!(d.tail_report(0.3), Err(E::Numerical));
            assert_eq!(d.contributions_at_loss(q), Err(E::Numerical));
        } else {
            assert_eq!(
                d.tail_report(0.3).unwrap().es_contributions,
                [f64::from_bits(1); 2]
            );
        }
    }
}

#[test]
fn subset_marginals_match_all_six_orders_and_comonotonic_layer_values_partition() {
    let c = hazard();
    let faces = [0.4, 0.3, 0.2, 0.1];
    let n = faces.map(|w| live(&c, w, 0.));
    let m = n.map(|_| id(0.));
    let r = [
        marks(4, &[0, 1, 2]),
        marks(4, &[0]),
        marks(4, &[1, 2]),
        marks(4, &[]),
    ];
    let p = Pool::from_paths(day(0), &n, &m, &r)
        .unwrap()
        .rank_panel(day(365))
        .unwrap();
    let law = |a, d| {
        p.loss_distribution(
            day(365),
            a,
            d,
            Basis::Cumulative,
            Tie::Uniform { max_terms: 16 },
        )
        .unwrap()
    };
    let (a, d) = (0.23, 0.67);
    let mid = law(a, d);
    let mut ev = [0.; 4];
    let f = |x: f64| (x - a).clamp(0., d - a);
    for o in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let mut g = 0.;
        for j in o {
            ev[j] += (f(g + faces[j]) - f(g)) / 6.;
            g += faces[j];
        }
    }
    let got = mid.contributions_at_loss(d - a).unwrap();
    for (v, w) in got.iter().zip(ev) {
        close(*v, w);
    }
    for u in [0., 0.25, 0.375, 0.8, 1.] {
        let v = law(0., 1.);
        let l = law(0., a);
        let h = law(d, 1.);
        close(
            l.expected_shortfall(u).unwrap()
                + mid.expected_shortfall(u).unwrap()
                + h.expected_shortfall(u).unwrap(),
            v.expected_shortfall(u).unwrap(),
        );
        close(
            l.quantile(u).unwrap() + mid.quantile(u).unwrap() + h.quantile(u).unwrap(),
            v.quantile(u).unwrap(),
        );
    }
    let size = usize::BITS as usize;
    let n: Vec<_> = (1..=size).map(|w| live(&c, w as f64, 0.)).collect();
    let m = vec![id(0.); size];
    let p = Pool::from_paths(day(0), &n, &m, &[vec![-1.; size * 2]])
        .unwrap()
        .rank_panel(day(365))
        .unwrap();
    assert!(matches!(
        p.loss_distribution(
            day(365),
            0.2,
            0.5,
            Basis::Additional,
            Tie::Uniform {
                max_terms: usize::MAX
            }
        ),
        Err(BuildError::TieBudget {
            max_terms: usize::MAX
        })
    ));
}

#[test]
fn the_low_product_of_an_observed_face_and_lgd_reduces_the_remaining_strikes() {
    let c = hazard();
    let ns = [
        Name {
            original_face: 5.,
            recovery: 0.6,
            status: Status::Defaulted {
                event: day(-1),
                order: 0,
                settlement: day(4),
            },
        },
        live(&c, 3., 0.),
    ];
    let a = 0.25_f64;
    let d = a.next_up();
    // The representable face and LGD multiply to *more* than attachment,
    // although a single rounded historical portfolio loss equals attachment.
    let known = (5_f64 / 8.).mul_add(1. - 0.6, -a);
    assert!(known > 0.);
    assert_eq!((5. / 8.) * (1. - 0.6), a);
    let p = Pool::from_paths(day(0), &ns, &[id(0.)], &[vec![-1., 0.]])
        .unwrap()
        .rank_panel(day(365))
        .unwrap();
    let v = |day_, basis| {
        p.loss_distribution(day(day_), a, d, basis, Tie::ProRata)
            .unwrap()
            .tail_report(0.9)
            .unwrap()
    };
    assert_eq!(v(0, Basis::Cumulative).es_contributions, [known, 0.]);
    let remaining = (d - a) - known;
    assert_eq!(v(365, Basis::Additional).es_contributions, [0., remaining]);
    assert_eq!(
        v(365, Basis::Cumulative).es_contributions,
        [known, remaining]
    );
}

#[test]
fn thin_senior_atom_keeps_the_recovery_when_lgd_rounds_to_one() {
    use ql_credit::{DatedSpotLossPool, TrancheLossLaw};
    let c = Curve::try_new(day(0), vec![1.], vec![1000.]).unwrap();
    let a = 1f64.next_down();
    let m = id(0.5);
    let r = m.sample(&[], 0., -9.).unwrap().recovery();
    let pool = DatedSpotLossPool::from_paths(day(0), &[live(&c, 1., 0.5)], &[m], &[vec![0., -9.]])
        .unwrap();
    let panel = pool.rank_panel(day(365)).unwrap();
    let law = panel
        .loss_distribution(
            day(365),
            a,
            1.,
            ql_credit::SpotLossBasis::Additional,
            ql_credit::SpotLayerTie::IssuerOrder,
        )
        .unwrap();
    let expected = (1. - a) - r;
    assert_eq!(law.loss_atoms()[0].loss, expected);
    assert_eq!(law.contributions_at_loss(expected).unwrap(), [expected]);
    assert_eq!(pool.expected_layer_loss(day(365), a, 1.).unwrap(), expected);
}
