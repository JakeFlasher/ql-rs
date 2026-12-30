use ql_ad::Dual;
use ql_credit::{
    BaseCorrelationInterpolation::{Bilinear, NaturalBicubic},
    BaseCorrelationMarket, TrancheError, TrancheHistory, TrancheLossEvent,
};
use ql_time::{BitsetCalendar, BusinessDayConvention::Following, Date, DayCounter, Period};
fn day(y: i32, m: u8, d: u8) -> Date {
    Date::from_ymd(y, m, d).unwrap()
}
fn market() -> BaseCorrelationMarket<f64> {
    BaseCorrelationMarket {
        settlement_days: 2,
        calendar: BitsetCalendar::target(),
        convention: Following,
        clock: DayCounter::Act365Fixed,
        tenors: vec![Period::Years(1), Period::Years(3), Period::Years(5)],
        detachments: vec![0.02, 0.06, 0.12, 0.30, 0.6],
        correlations: (0..5)
            .map(|j| {
                (0..3)
                    .map(|i| 0.08 + 0.06 * i as f64 + 0.055 * j as f64 + 0.012 * (i * j) as f64)
                    .collect()
            })
            .collect(),
        interpolation: Bilinear,
    }
}
#[test]
fn dated_quote_snapshots_match_rebuilt_quantlib_not_its_stale_spline_or_max_date() {
    let today = day(2024, 3, 27);
    let mut m = market();
    let s = m.surface(today).unwrap();
    let ds = [day(2025, 4, 2), day(2027, 4, 2), day(2029, 4, 3)];
    assert_eq!(s.reference_date(), day(2024, 4, 2));
    assert_eq!(s.pillar_dates(), ds);
    assert_eq!(s.detachments(), m.detachments);
    assert_eq!(s.correlation(ds[1], 0.12).unwrap(), m.correlations[2][1]);
    m.interpolation = NaturalBicubic;
    m.correlations[2][1] = 0.75;
    let bumped = m.surface(today).unwrap();
    assert!(
        (bumped.correlation(ds[1].add_days(97), 0.144).unwrap() - 0.883_682_523_597_600_7).abs()
            < 4e-15
    );
    assert!((s.correlation(ds[1], 0.12).unwrap() - 0.274).abs() < 1e-15);
    let rolled = m.surface(day(2024, 4, 29)).unwrap();
    assert_eq!(rolled.reference_date(), day(2024, 5, 2));
    assert_eq!(rolled.max_date(), day(2029, 5, 2));
    assert_eq!(bumped.max_date(), ds[2]);
    for (date, k) in [
        (today, 0.09),
        (s.reference_date(), 0.05),
        (ds[1], 0.9),
        (ds[1], 0.01),
    ] {
        assert!(s.correlation(date, k).is_err());
    }
    assert!(s.correlation_flat(today, 0.05).is_err());
    assert_eq!(
        s.correlation_flat(ds[1], 0.9).unwrap(),
        s.correlation(ds[1], 0.6).unwrap()
    );
    assert_eq!(
        s.correlation_flat(s.reference_date(), 0.12).unwrap(),
        s.correlation(ds[0], 0.12).unwrap()
    );
    m.correlations = vec![
        vec![0.20; 3],
        vec![0.91; 3],
        vec![0.98; 3],
        vec![0.15; 3],
        vec![0.12; 3],
    ];
    let overshoot = m.surface(today).unwrap();
    for k in [0.09, 0.45] {
        assert_eq!(overshoot.correlation(ds[0], k), Err(TrancheError::Domain));
    }
}
#[test]
fn matrix_orientation_single_quote_risk_and_invalid_rolled_axes() {
    let today = day(2024, 3, 27);
    let m = market();
    let mut j = BaseCorrelationMarket {
        settlement_days: m.settlement_days,
        calendar: m.calendar.clone(),
        convention: Following,
        clock: m.clock.clone(),
        interpolation: NaturalBicubic,
        tenors: vec![Period::Years(5)],
        detachments: vec![0.12],
        correlations: vec![vec![Dual::<1>::variable(0.42, 0)]],
    };
    let s = j.surface(today).unwrap();
    assert_eq!(
        s.correlation_flat(s.reference_date(), 0.99)
            .unwrap()
            .into_parts(),
        j.correlations[0][0].into_parts()
    );
    assert!(s.correlation(s.reference_date(), 0.12).is_err());
    j.tenors.push(Period::Years(7));
    assert!(matches!(j.surface(today), Err(TrancheError::Shape)));
    let mut m = m;
    m.tenors = vec![Period::Days(1), Period::Days(5), Period::Weeks(1)];
    assert!(matches!(m.surface(today), Err(TrancheError::Date)));
    m.tenors[1] = Period::Days(3);
    m.correlations[2][1] = f64::NAN;
    assert!(matches!(m.surface(today), Err(TrancheError::Domain)));
}
#[test]
fn allocate_in_event_order_without_disappearing_sub_ulp_cash() {
    let t = day(2025, 6, 6);
    let event = |order, loss, settle| TrancheLossEvent {
        event: t,
        order,
        loss,
        settlement: t.add_days(settle),
    };
    let u = 2f64.powi(-57);
    let h = TrancheHistory::new(
        t,
        100.,
        vec![
            event(4, u, 1),
            event(3, u, 2),
            event(1, 0.5, 20),
            event(2, u, 10),
        ],
    )
    .unwrap();
    let senior = 0.5 + f64::EPSILON / 2.;
    assert_eq!(h.realized_loss(t.add_days(-1)).unwrap(), 0.);
    assert_eq!(h.realized_loss(t).unwrap(), 0.5);
    assert_eq!(
        h.residual_strikes(t, 0.5, senior).unwrap(),
        (0., senior - 0.5 - 3. * u)
    );
    for (i, e) in h.events().iter().enumerate() {
        assert_eq!(
            h.event_allocation(i, 0.5, senior).unwrap(),
            if i == 0 { 0. } else { e.loss }
        );
    }
    assert!(h.event_allocation(4, 0., 1.).is_err());
    assert!(h.realized_loss(t.add_days(1)).is_err());
    for ev in [
        vec![event(1, 0.5, 1), event(1, 0., 2)],
        vec![event(0, 0.5, -1)],
        vec![event(0, 0.9, 0), event(1, 0.2, 0)],
    ] {
        assert!(TrancheHistory::new(t, 1., ev).is_err());
    }
    let h = TrancheHistory::new(
        t,
        Dual::<1>::from_value(1.),
        vec![TrancheLossEvent {
            event: t,
            order: 0,
            settlement: t,
            loss: Dual::variable(0.5, 0),
        }],
    )
    .unwrap();
    assert_eq!(
        h.event_allocation(0, Dual::from_value(0.5), Dual::from_value(0.7)),
        Err(TrancheError::UndefinedRisk)
    );
}

#[test]
fn admissible_loss_pillars_are_distinct_from_interpolated_correlation_risk() {
    use ql_credit::{SurvivalProbabilityCurve, vasicek_lhp_closed_form_base_tranche_loss as base};
    let mut m = market();
    let today = day(2024, 3, 27);
    let at = day(2024, 4, 2);
    let credit = SurvivalProbabilityCurve::new(today, vec![4.], vec![0.035]);
    let clock = DayCounter::Act365Fixed;
    let mid = day(2025, 8, 2);
    // Each pillar was independently implied from the same coupled mixture:
    // 64% deterministic index loss and 36% common-uniform default.
    m.correlations = vec![
        vec![0.16143482444165358, 0.4695718893834614, 0.5984076989225598],
        vec![0.4653002995438865, 0.20621098553034212, 0.39546108322627826],
        vec![0.6504613647157972, 0.4791776597295466, 0.33850717561347177],
        vec![0.8513543546425671, 0.7784336534915038, 0.7184651953635427],
        vec![0.26; 3],
    ];
    let q = m.surface(today).unwrap();
    // The independently quadrature-implied quotes agree in price to ~3e-15
    // but that is enough to reverse flat tail slopes. Re-imply the same
    // published losses on this kernel to test an actually admissible grid.
    use ql_credit::implied_gaussian_base_correlation as imply;
    for (i, &d) in q.pillar_dates().iter().enumerate() {
        let p = credit.conditional_default_probability(
            clock.year_fraction(today, at, None, None),
            clock.year_fraction(today, d, None, None),
        );
        for (j, &k) in m.detachments.iter().enumerate().filter(|(_, k)| **k < 0.6) {
            let want = 0.64 * (0.6 * p).min(k) + 0.36 * p * k;
            let rho = imply(p, 0.4, k, want).unwrap();
            assert!((rho - m.correlations[j][i]).abs() < 4e-12);
            m.correlations[j][i] = rho;
        }
    }
    let q = m.surface(today).unwrap();
    let law = q
        .gaussian_etl_surface(&credit, &clock, 0.4, &[at, q.pillar_dates()[0], mid])
        .unwrap();
    let date = q.pillar_dates()[0];
    let pd = -(-0.035f64).exp_m1();
    let raw = |k| base(pd, 0.4, k, q.correlation(date, k).unwrap());
    assert!(raw(0.06) - raw(0.058) < -7.8e-5);
    assert!(law.expected_layer_loss(date, 0.058, 0.06).unwrap() > 0.);
    assert!((law.expected_layer_loss(mid, 0., 0.04).unwrap() - 0.0158170053).abs() < 2e-10);
    for &d in q.pillar_dates() {
        let p = -(-0.035 * clock.year_fraction(at, d, None, None)).exp_m1();
        for &k in &m.detachments {
            let target = 0.64 * (0.6 * p).min(k) + 0.36 * p * k.min(0.6);
            assert!((target - law.expected_layer_loss(d, 0., k).unwrap()).abs() < 1e-13);
        }
    }
    for bad in [
        vec![vec![0.81, 0.10, 0.05]; 5],
        vec![
            vec![0.02; 3],
            vec![0.96; 3],
            vec![0.32; 3],
            vec![0.32; 3],
            vec![0.32; 3],
        ],
    ] {
        m.correlations = bad;
        assert!(matches!(
            m.surface(today)
                .unwrap()
                .gaussian_etl_surface(&credit, &clock, 0.4, &[]),
            Err(TrancheError::InconsistentLoss)
        ));
    }
}

#[test]
fn base_quote_inversion_distinguishes_unidentifiable_from_infeasible() {
    use ql_credit::implied_gaussian_base_correlation as solve;
    assert_eq!(solve(0.2, 0.5, 0.5, 0.1), Err(TrancheError::Unidentified));
    assert_eq!(solve(1., 0.4, 0.2, 0.2), Err(TrancheError::Unidentified));
    assert_eq!(
        solve(0.2, 0.5, 0.5, 0.09),
        Err(TrancheError::InconsistentLoss)
    );
    assert_eq!(solve(0.2, 0.5, 0.125, 0.025), Ok(1.));
    assert_eq!(solve(0.2, 0.5, 0.125, 0.1), Ok(0.));
}

#[test]
fn averaging_perfect_correlation_does_not_create_spurious_factor_noise() {
    let today = day(2024, 3, 27);
    let mut m = market();
    m.correlations.iter_mut().flatten().for_each(|c| *c = 1.);
    for method in [Bilinear, NaturalBicubic] {
        m.interpolation = method;
        let s = m.surface(today).unwrap();
        for day in [5, 131, 466, 729] {
            for k in [0.087113962711, 0.2123145, 0.1663723] {
                assert_eq!(s.correlation(s.pillar_dates()[0].add_days(day), k), Ok(1.));
            }
        }
    }
}

#[test]
fn inadmissible_interpolation_and_loss_surface_restore_the_active_tape() {
    use ql_ad::TapeScope;
    use ql_credit::SurvivalProbabilityCurve;
    let _guard = TapeScope::guard();
    let input = |x| TapeScope::with_active(|t| t.input(x));
    let date = day(2025, 1, 2);
    let market = BaseCorrelationMarket {
        settlement_days: 0,
        calendar: BitsetCalendar::null_calendar(),
        convention: Following,
        clock: DayCounter::Act365Fixed,
        tenors: vec![Period::Years(1)],
        detachments: vec![0.02, 0.06, 0.12, 0.3, 0.6],
        correlations: [0.2, 0.91, 0.98, 0.15, 0.12]
            .map(|x| vec![input(x)])
            .to_vec(),
        interpolation: NaturalBicubic,
    };
    let surface = market.surface(date).unwrap();
    let curve = SurvivalProbabilityCurve::try_new(date, vec![1.], vec![input(0.5)]).unwrap();
    let before = TapeScope::with_active(|t| t.len());
    assert_eq!(
        surface.correlation(surface.max_date(), 0.09),
        Err(TrancheError::Domain)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert_eq!(
        surface
            .gaussian_etl_surface(&curve, &market.clock, 0.4, &[])
            .unwrap_err(),
        TrancheError::InconsistentLoss
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}
