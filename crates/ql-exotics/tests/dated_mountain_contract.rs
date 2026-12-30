use ql_exotics::{
    DatedMountain as Trade, HimalayaFloor as Floor, HimalayaReference as Ref,
    MountainAsset as Asset, MountainError as E, MountainPayoff as Pay, MountainToday as Today,
};
use ql_instruments::{DatedEquityIndex as Index, EquityFixings, EquityReturnType};
use ql_time::{BitsetCalendar, Date};
use std::sync::Arc;
fn d(n: i32) -> Date {
    Date::from_ymd(2025, 1, 2).unwrap().add_days(n)
}
fn asset(name: &str, unit: &str) -> Asset {
    Asset {
        index: Index::price_index(name, Arc::new(BitsetCalendar::null_calendar())).unwrap(),
        quote_unit: unit.into(),
    }
}
fn assets(n: usize) -> Vec<Asset> {
    (0..n)
        .map(|i| asset(&format!("stock-{i}"), "USD"))
        .collect()
}
fn trade(n: usize, steps: i32, p: Pay) -> Trade {
    Trade::new(
        assets(n),
        d(0),
        (1..=steps).map(d).collect(),
        d(steps + 1),
        p,
    )
    .unwrap()
}
fn h(k: f64) -> Pay {
    Pay::HimalayaPrice {
        strike: k,
        units: 1.,
    }
}
fn close(x: f64, y: f64) {
    assert!(
        (x - y).abs() <= 3e-14 * y.abs() + f64::from_bits(2),
        "{x:.17e} vs {y:.17e}"
    );
}

#[test]
fn absolute_locks_use_all_names_until_retired_and_never_let_the_leader_return() {
    let t = trade(2, 2, h(70.));
    let mut st = t.resolve(d(-1), false, Today::Path, &[]).unwrap();
    st.observe(d(0), &[100., 50.]).unwrap();
    st.observe(d(1), &[110., 55.]).unwrap();
    assert_eq!(st.locked_assets(), [1]);
    st.observe(d(2), &[130., f64::NAN]).unwrap();
    assert_eq!(st.locked_assets(), [1, 0]);
    assert_eq!(st.fixed_cash(), Some(22.5));
    // Both names are down at the first reset. The least-bad is still locked.
    let x = trade(2, 2, h(40.))
        .path_cash(&[vec![100., 50.], vec![70., 45.], vec![60., 10.]])
        .unwrap();
    assert_eq!(x, 12.5);
    let x = trade(3, 1, h(40.))
        .path_cash(&[vec![100., 50., 20.], vec![103., 55., 45.]])
        .unwrap();
    assert_eq!(x, 5.);
    let surplus = trade(2, 3, h(50.));
    let rows = [
        vec![40., 200.],
        vec![44., 218.],
        vec![55., 180.],
        vec![90., 300.],
    ];
    assert_eq!(surplus.path_cash(&rows), Ok(62.));
    let mut st = surplus.resolve(d(-2), true, Today::Published, &[]).unwrap();
    assert_eq!(st.remaining_dates(), [d(0), d(1), d(2)]);
    for (j, row) in rows[..3].iter().enumerate() {
        st.observe(d(j as i32), row).unwrap();
    }
    assert!(!st.is_paid());
    assert_eq!(st.fixed_cash(), Some(62.));
    assert!(st.remaining_dates().is_empty());
    assert_eq!(
        trade(2, 2, h(100.)).path_cash(&[vec![100., 100.], vec![200., 100.], vec![400., 100.]]),
        Ok(50.)
    );
}

#[test]
fn period_reset_inception_local_and_global_floor_are_different_hard_contracts() {
    let rows = [
        vec![100., 100., 100.],
        vec![150., 80., 95.],
        vec![90., 100., 110.],
        vec![90., 70., 100.],
    ];
    for (reference, floor, want, ids) in [
        (Ref::Inception, Floor::Global, 0.3, [0, 2, 1]),
        (Ref::Inception, Floor::Local, 0.6, [0, 2, 1]),
        (Ref::Previous, Floor::Global, 0.75 - 1. / 11., [0, 1, 2]),
        (Ref::Previous, Floor::Local, 0.75, [0, 1, 2]),
    ] {
        let t = trade(
            3,
            3,
            Pay::HimalayaReturn {
                notional: 250.,
                reference,
                floor,
            },
        );
        let mut st = t.resolve(d(-2), true, Today::Path, &[]).unwrap();
        for (i, x) in rows.iter().enumerate() {
            st.observe(d(i as i32), x).unwrap();
        }
        assert_eq!(st.locked_assets(), ids);
        close(st.fixed_cash().unwrap(), 250. * want);
    }
}

#[test]
fn seasoned_and_paid_contracts_do_not_reset_anchors_or_manufacture_missing_fixings() {
    let as_ = assets(3);
    let rows = [
        vec![100., 40., 70.],
        vec![120., 42., 63.],
        vec![75., 52.5, 73.5],
        vec![110., 59., 84.],
    ];
    let full: Vec<_> = as_
        .iter()
        .enumerate()
        .map(|(i, a)| {
            EquityFixings::try_new(
                &a.index,
                rows.iter()
                    .enumerate()
                    .map(|(j, x)| (d(j as i32), x[i]))
                    .collect(),
            )
            .unwrap()
        })
        .collect();
    for (pay, expected) in [
        (h(75.), 10.5),
        (
            Pay::Everest {
                notional: 100.,
                guarantee: 0.04,
            },
            114.,
        ),
        (
            Pay::Pagoda {
                roof: 50.,
                participation: 0.6,
            },
            11.914 / 0.98,
        ),
    ] {
        let dates = if matches!(pay, Pay::Everest { .. }) {
            vec![d(3)]
        } else {
            vec![d(1), d(2), d(3)]
        };
        let t = Trade::new(as_.clone(), d(0), dates, d(5), pay).unwrap();
        let mut st = t.resolve(d(1), true, Today::Published, &full).unwrap();
        let required = st.remaining_dates().to_vec();
        for q in required {
            st.observe(q, &rows[(q.days() - d(0).days()) as usize])
                .unwrap();
        }
        close(st.fixed_cash().unwrap(), expected);
        let pending = t.resolve(d(5), true, Today::Published, &full).unwrap();
        assert!(!pending.is_paid());
        close(pending.fixed_cash().unwrap(), expected);
        let paid = t.resolve(d(5), false, Today::Published, &[]).unwrap();
        assert!(paid.is_paid());
        assert_eq!(paid.fixed_cash(), Some(0.));
    }
    let h = trade(3, 3, h(75.));
    let mut sparse = full.clone();
    sparse[0] = EquityFixings::try_new(&as_[0].index, vec![(d(0), 100.), (d(1), 120.)]).unwrap();
    sparse[1] = EquityFixings::try_new(&as_[1].index, vec![(d(0), 40.), (d(1), 42.), (d(2), 52.5)])
        .unwrap();
    assert_eq!(
        h.resolve(d(3), true, Today::Published, &sparse)
            .unwrap()
            .fixed_cash(),
        Some(10.5)
    );
    sparse[2] = EquityFixings::try_new(&as_[2].index, vec![(d(0), 70.), (d(1), 63.)]).unwrap();
    assert!(
        matches!(h.resolve(d(3),true,Today::Published,&sparse),Err(E::MissingFixing{asset:2,date}) if date==d(2))
    );
    let mut pre = h.resolve(d(1), true, Today::Path, &sparse).unwrap();
    assert_eq!(pre.remaining_dates()[0], d(1));
    assert!(pre.locked_assets().is_empty());
    assert!(pre.observe(d(1), &[10., 0., 1.]).is_err());
    assert!(pre.locked_assets().is_empty());
    sparse.swap(0, 1);
    assert!(matches!(
        h.resolve(d(1), true, Today::Published, &sparse),
        Err(E::History)
    ));
}

#[test]
fn true_gross_ratios_absolute_cash_and_small_physical_returns_keep_their_units() {
    let x = 1_f64.next_up();
    let y = x.next_up();
    assert_eq!(x, y / x);
    let t = trade(2, 1, h(0.));
    let mut st = t.resolve(d(0), true, Today::Path, &[]).unwrap();
    st.observe(d(0), &[1., x]).unwrap();
    st.observe(d(1), &[x, y]).unwrap();
    // (1+ulp)^2 > 1+2*ulp: these are NOT equal returns.
    assert_eq!(st.locked_assets(), [0]);
    assert_eq!(st.fixed_cash(), Some(x));
    let k = 2_f64.powi(53);
    assert_eq!(
        trade(2, 2, h(k)).path_cash(&[vec![1., 1.], vec![k + 2., 1.], vec![1., k]]),
        Ok(1.)
    );
    let e = trade(
        2,
        1,
        Pay::Everest {
            notional: 1e20,
            guarantee: 0.,
        },
    );
    close(
        e.path_cash(&[vec![1., 50.], vec![1e-18, 55.]]).unwrap(),
        100.,
    );
    let e = trade(
        1,
        1,
        Pay::Everest {
            notional: 1e-300,
            guarantee: 0.,
        },
    );
    close(e.path_cash(&[vec![1e-300], vec![1e300]]).unwrap(), 1e300);
    let e = trade(
        1,
        1,
        Pay::Pagoda {
            roof: 1.,
            participation: 1.,
        },
    );
    assert_eq!(
        e.path_cash(&[vec![1.8], vec![1.8_f64.next_up()]]),
        Ok(1.8_f64.next_up() - 1.8)
    );
}
#[test]
fn invalid_units_duplicate_id_clock_and_publication_are_checked() {
    let f = |as_, ds, p| Trade::new(as_, d(0), ds, d(3), p);
    let mixed = vec![asset("A", "USD"), asset("B", "JPY")];
    assert!(f(mixed.clone(), vec![d(1)], h(1.)).is_err());
    assert!(
        f(
            mixed.clone(),
            vec![d(1)],
            Pay::Pagoda {
                roof: 2.,
                participation: 1.
            }
        )
        .is_err()
    );
    assert!(
        f(
            mixed,
            vec![d(1)],
            Pay::Everest {
                notional: 10.,
                guarantee: 0.1
            }
        )
        .is_ok()
    );
    assert!(f(vec![asset("A", "USD"); 2], vec![d(1)], h(0.)).is_err());
    assert!(f(assets(1), vec![d(0), d(0), d(1)], h(0.)).is_err());
    assert!(f(assets(1), vec![d(0)], h(0.)).is_err());
    assert!(f(assets(1), vec![d(4)], h(0.)).is_err());
    assert!(
        f(
            assets(1),
            vec![d(1)],
            Pay::Everest {
                notional: 0.,
                guarantee: 1.
            }
        )
        .is_err()
    );
    assert_eq!(
        f(assets(1), vec![d(0), d(1)], h(0.))
            .unwrap()
            .observation_dates(),
        [d(1)]
    );
    let a = Asset {
        index: Index::try_new(
            "T",
            Arc::new(BitsetCalendar::null_calendar()),
            EquityReturnType::TotalReturn,
        )
        .unwrap(),
        quote_unit: "USD".into(),
    };
    assert!(f(vec![a], vec![d(1)], h(0.)).is_err());
}

#[test]
fn log_projection_preserves_the_small_excess_over_a_rounded_reference() {
    // exp(1) minus the nearest binary64, evaluated to 60 decimal digits.
    let excess = 1.4456468917292501e-16;
    for payoff in [
        h(std::f64::consts::E),
        Pay::Everest {
            notional: 1.,
            guarantee: -std::f64::consts::E,
        },
    ] {
        let p = trade(1, 1, payoff);
        let mut s = p.resolve(d(0), true, Today::Path, &[]).unwrap();
        s.start_projection(&[1.]).unwrap();
        s.observe_log_step(d(0), &[0.]).unwrap();
        s.observe_log_step(d(1), &[1.]).unwrap();
        close(s.fixed_cash().unwrap(), excess);
    }

    // exp(x) + exp(-x) - 2 = x² + O(x⁴).
    let p = trade(
        1,
        2,
        Pay::Pagoda {
            roof: 1.,
            participation: 1e40,
        },
    );
    let mut s = p.resolve(d(0), true, Today::Path, &[]).unwrap();
    s.start_projection(&[1.]).unwrap();
    s.observe_log_step(d(0), &[0.]).unwrap();
    s.observe_log_step(d(1), &[1e-20]).unwrap();
    s.observe_log_step(d(2), &[-1e-20]).unwrap();
    close(s.fixed_cash().unwrap(), 1.);
}

#[test]
fn the_larger_seasoned_growth_wins_even_when_its_rounded_level_ties() {
    let p = Trade::new(assets(2), d(0), vec![d(2)], d(3), h(0.)).unwrap();
    let histories: Vec<_> = p
        .assets()
        .iter()
        .map(|a| EquityFixings::try_new(&a.index, vec![(d(0), 1.)]).unwrap())
        .collect();
    let mut s = p.resolve(d(1), true, Today::Published, &histories).unwrap();
    // The first quote exceeds exp(1.2000000000000002) by 4.6936e-17.
    s.start_projection(&[3.320116922736548, 1.]).unwrap();
    s.observe_log_step(d(2), &[0., 1.2000000000000002]).unwrap();
    assert_eq!(s.locked_assets(), [0]);
}

#[test]
fn log_projection_preserves_a_small_late_fixing_return_without_reskipping_history() {
    let p = trade(
        2,
        2,
        Pay::HimalayaReturn {
            notional: 1e20,
            reference: Ref::Previous,
            floor: Floor::Global,
        },
    );
    let mut s = p.resolve(d(0), true, Today::Path, &[]).unwrap();
    assert_eq!(s.as_of(), d(0));
    assert!(s.observe_log_step(d(0), &[0., 0.]).is_err());
    s.start_projection(&[100., 70.]).unwrap();
    assert!(s.start_projection(&[100., 70.]).is_err());
    assert!(s.observe(d(0), &[100., 70.]).is_err());
    assert!(s.observe_log_step(d(0), &[0., 1e-8]).is_err());
    assert_eq!(s.remaining_dates()[0], d(0));
    s.observe_log_step(d(0), &[0., 0.]).unwrap();
    // Name 1 halves at the first fixing. Its tiny second-period gain rounds
    // through zero in ordinary levels, even though its actual coupon is 1.
    s.observe_log_step(d(1), &[0., 0.5_f64.ln()]).unwrap();
    assert_eq!(s.locked_assets(), [0]);
    s.observe_log_step(d(2), &[f64::NAN, 1e-20]).unwrap();
    close(s.fixed_cash().unwrap(), 1.);
    let p = trade(
        2,
        2,
        Pay::Pagoda {
            roof: 2.,
            participation: 1e18,
        },
    );
    let mut s = p.resolve(d(0), true, Today::Path, &[]).unwrap();
    s.start_projection(&[2., 2.]).unwrap();
    s.observe_log_step(d(0), &[0., 0.]).unwrap();
    // First reset growths are +.5,−.5, cancelling. The second interval's
    // tiny cash cannot be obtained by dividing the rounded published levels.
    s.observe_log_step(d(1), &[1.5_f64.ln(), 0.5_f64.ln()])
        .unwrap();
    s.observe_log_step(d(2), &[1e-18, 0.]).unwrap();
    close(s.fixed_cash().unwrap(), 1.);
}
#[test]
fn projection_from_current_market_spots_is_not_a_contractual_reset() {
    let assets = assets(2);
    let rows = [vec![100., 80.], vec![100., 64.], vec![150., 96.]];
    let known: Vec<_> = assets
        .iter()
        .enumerate()
        .map(|(i, a)| {
            EquityFixings::try_new(&a.index, vec![(d(0), rows[0][i]), (d(1), rows[1][i])]).unwrap()
        })
        .collect();
    for payoff in [
        Pay::HimalayaReturn {
            notional: 2.,
            reference: Ref::Previous,
            floor: Floor::Global,
        },
        Pay::HimalayaReturn {
            notional: 2.,
            reference: Ref::Inception,
            floor: Floor::Local,
        },
        h(65.),
        Pay::Pagoda {
            roof: 100.,
            participation: 0.6,
        },
    ] {
        let t = Trade::new(assets.clone(), d(0), vec![d(1), d(3)], d(5), payoff).unwrap();
        let target = t.path_cash(&rows).unwrap();
        let mut s = t.resolve(d(2), true, Today::Published, &known).unwrap();
        s.start_projection(&[120., 80.]).unwrap();
        s.observe_log_step(d(3), &[1.25_f64.ln(), 1.2_f64.ln()])
            .unwrap();
        close(s.fixed_cash().unwrap(), target);
    }
    let p = trade(
        1,
        1,
        Pay::Everest {
            notional: 1.,
            guarantee: 0.,
        },
    );
    let mut s = p.resolve(d(-2), true, Today::Path, &[]).unwrap();
    s.observe(d(0), &[1.]).unwrap();
    assert!(s.start_projection(&[50.]).is_err());
}

#[test]
fn same_factor_projected_ties_do_not_depend_on_the_absolute_level_scale() {
    // Multiplication by different starting spots need not round the two
    // currency paths identically. Identical anchored growth is still a tie.
    let a = 101.52231;
    let b = 3.719241;
    let g = 0.0001332_f64;
    let t = trade(2, 1, h(0.));
    for (q, winner) in [(g, 1), (g.next_down(), 0), (g.next_up(), 1)] {
        let mut v = t.resolve(d(0), true, Today::Path, &[]).unwrap();
        v.start_projection(&[a, b]).unwrap();
        v.observe_log_step(d(0), &[0., 0.]).unwrap();
        v.observe_log_step(d(1), &[g, q]).unwrap();
        assert_eq!(v.locked_assets(), [winner]);
        let cash = if winner == 0 {
            a * g.exp()
        } else {
            b * q.exp()
        };
        close(v.fixed_cash().unwrap(), cash);
    }
}

#[test]
fn the_first_seasoned_simulated_period_uses_the_previously_published_denominator() {
    let assets = assets(2);
    let p = Trade::new(
        assets.clone(),
        d(0),
        vec![d(2)],
        d(3),
        Pay::HimalayaReturn {
            notional: 1.,
            reference: Ref::Previous,
            floor: Floor::Global,
        },
    )
    .unwrap();
    let x = [101.52231, 3.719241];
    let fix: Vec<_> = assets
        .iter()
        .zip(x)
        .map(|(a, v)| EquityFixings::try_new(&a.index, vec![(d(0), v)]).unwrap())
        .collect();
    let mut m = p.resolve(d(1), true, Today::Published, &fix).unwrap();
    m.start_projection(&[2. * x[0], 2. * x[1]]).unwrap();
    m.observe_log_step(d(2), &[0.0001332; 2]).unwrap();
    assert_eq!(m.locked_assets(), [1]);
    close(m.fixed_cash().unwrap(), 1. + 2. * 0.0001332_f64.exp_m1());
}
