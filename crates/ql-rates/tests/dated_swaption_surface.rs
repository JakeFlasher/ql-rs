mod common;

use common::{close, d};
use ql_ad::{Dual, Real};
use ql_rates::{
    DatedSwaptionVolMatrix, OptionletModel, SwaptionMatrixError, SwaptionMatrixRegime,
    rounded_swap_length,
};
use ql_time::{BitsetCalendar, BusinessDayConvention::ModifiedFollowing, Date, DayCounter, Period};
fn reference() -> Date {
    d(2024, 2, 28)
}
fn matrix<T: Real>(
    normal: bool,
    flat: bool,
    vol_bump: T,
    shift_bump: T,
) -> DatedSwaptionVolMatrix<T> {
    let mut v = [[0.22, 0.28, 0.34], [0.19, 0.29, 0.25], [0.27, 0.20, 0.31]]
        .map(|row| row.map(T::from_f64).to_vec())
        .to_vec();
    v[1][1] += vol_bump;
    let regime = if normal {
        for x in v.iter_mut().flatten() {
            *x = *x * 0.05;
        }
        SwaptionMatrixRegime::Normal
    } else {
        let mut shifts = [
            [0.017, 0.024, 0.031],
            [0.023, 0.021, 0.035],
            [0.019, 0.033, 0.028],
        ]
        .map(|row| row.map(T::from_f64).to_vec())
        .to_vec();
        shifts[2][1] += shift_bump;
        SwaptionMatrixRegime::ShiftedLognormal { shifts }
    };
    DatedSwaptionVolMatrix::from_tenors(
        reference(),
        DayCounter::Act360,
        &BitsetCalendar::target(),
        ModifiedFollowing,
        &[Period::Months(1), Period::Months(7), Period::Years(2)],
        vec![Period::Months(6), Period::Years(2), Period::Years(7)],
        v,
        regime,
        flat,
    )
    .unwrap()
}
#[test]
fn flat_quotes_keep_their_level_and_parallel_risk_in_linear_extrapolation() {
    let level = Dual::<1>::variable(0.25, 0);
    let surface = DatedSwaptionVolMatrix::new(
        reference(),
        DayCounter::Act365Fixed,
        vec![reference().add_days(365), reference().add_days(730)],
        vec![Period::Years(1), Period::Years(2)],
        vec![vec![level; 2]; 2],
        SwaptionMatrixRegime::Normal,
        false,
    )
    .unwrap();
    for (t, l) in [(1e20, 1.), (1., 1e20), (1e20, 1e20)] {
        let quote = surface.quote_at_time(t, l, Dual::zero(), true).unwrap();
        assert_eq!(quote.volatility.into_parts(), level.into_parts());
    }
    let surface = DatedSwaptionVolMatrix::new(
        reference(),
        DayCounter::Act365Fixed,
        vec![reference().add_days(365), reference().add_days(730)],
        vec![Period::Years(1), Period::Years(2)],
        vec![vec![0.25; 2], vec![1e-20; 2]],
        SwaptionMatrixRegime::Normal,
        false,
    )
    .unwrap();
    assert_eq!(
        surface.quote_at_time(2., 3., 0., true).unwrap().volatility,
        1e-20
    );
}

#[test]
fn direct_ql_atm_queries_and_domain_policy_with_independently_shaped_displacements() {
    // QuantLib deb55dc: (option time, swap years, linear annual vol/shift, flat annual vol/shift).
    #[rustfmt::skip]
 let cases=[
    [0.0, 0.1, 0.21034050179211466, 0.013823655913978496, 0.22, 0.017],
    [0.04, 1.2, 0.2488896057347671, 0.020125376344086027, 0.248, 0.02026666666666667],
    [0.38, 1.25, 0.2442043010752688, 0.021369354838709678, 0.2442043010752688, 0.021369354838709678],
    [1.4, 3.5, 0.25274757281553395, 0.028735339805825245, 0.25274757281553395, 0.028735339805825245],
    [1.1, 8.0, 0.27363106796116504, 0.0340042718446602, 0.2710873786407767, 0.03253980582524272],
    [2.3, 1.75, 0.19993203883495148, 0.032442718446601945, 0.21166666666666667, 0.03066666666666667],
    [2.5, 8.0, 0.36170873786407765, 0.02343495145631068, 0.31, 0.028],
    [1.7, 0.11, 0.25974252427184474, 0.017229669902912616, 0.25166990291262137, 0.01991650485436893],
    [1.6, 70.0, 1.1128932038834953, 0.03868077669902914, 0.2920582524271845, 0.030093203883495144],
 ];
    for normal in [false, true] {
        for flat in [false, true] {
            let m = matrix(normal, flat, 0., 0.);
            assert_eq!(
                m.expiries(),
                [d(2024, 3, 28), d(2024, 9, 30), d(2026, 2, 27)]
            );
            assert_eq!(m.swap_lengths(), [0.5, 2., 7.]);
            for [t, y, v, s, vf, sf] in cases {
                let (v, s) = if flat { (vf, sf) } else { (v, s) };
                for k in [-0.03, 0.09] {
                    let q = m.quote_at_time(t, y, k, true).unwrap();
                    close(q.volatility, if normal { v * 0.05 } else { v }, 1e-14);
                    match q.model {
                        OptionletModel::Normal => assert!(normal),
                        OptionletModel::ShiftedLognormal { shift } => {
                            assert!(!normal);
                            close(shift, s, 1e-14);
                        }
                    }
                }
                assert_eq!(
                    m.quote_at_time(t, y, 0.03, false).is_ok(),
                    t <= m.times()[2] && y <= 7.
                );
            }
            close(
                m.quote(m.expiries()[1], 2., 0.03, false)
                    .unwrap()
                    .volatility,
                if normal { 0.29 * 0.05 } else { 0.29 },
                1e-14,
            );
            for (t, y, k) in [
                (-0.01, 1., 0.),
                (1., 0., 0.),
                (f64::NAN, 1., 0.),
                (1., 1., f64::INFINITY),
            ] {
                assert!(matches!(
                    m.quote_at_time(t, y, k, true),
                    Err(SwaptionMatrixError::OutOfRange)
                ));
            }
        }
    }
}

#[test]
fn vol_and_shift_node_derivatives_match_separate_compiled_market_bumps() {
    let seed = Dual::<2>::variable;
    let m = matrix(false, false, seed(0., 0), seed(0., 1));
    let q = m.quote_at_time(1.4, 3.5, seed(-0.02, 1), false).unwrap();
    let OptionletModel::ShiftedLognormal { shift } = q.model else {
        unreachable!()
    };
    // Strike has no direct effect on this matrix; market-node risk stays separate.
    assert_eq!(q.volatility.d[1], 0.);
    assert_eq!(shift.d[0], 0.);
    close(q.volatility.d[0], 0.30718446601940563, 2e-12);
    close(shift.d[1], 0.39281553398058666, 2e-12);
}
#[test]
fn actual_lengths_singular_axes_and_nonphysical_extrapolations_are_checked() {
    let refd = reference();
    for (days, months) in [
        (1, 0.),
        (7, 0.),
        (15, 0.),
        (16, 1.),
        (45, 1.),
        (46, 2.),
        (365, 12.),
        (366, 12.),
        (440, 14.),
    ] {
        assert_eq!(
            rounded_swap_length(refd, refd.add_days(days)).unwrap(),
            months / 12.
        );
    }
    assert!(rounded_swap_length(refd, refd).is_err());
    let build = |dates, tenors, vols, regime| {
        DatedSwaptionVolMatrix::new(
            refd,
            DayCounter::Act365Fixed,
            dates,
            tenors,
            vols,
            regime,
            false,
        )
    };
    let ds = vec![d(2025, 2, 28), d(2026, 2, 28)];
    let ts = vec![Period::Years(1), Period::Years(2)];
    let vols = vec![vec![0.02, 0.01]; 2];
    assert!(matches!(
        build(
            ds.clone(),
            vec![ts[0]],
            vec![vec![0.01]; 2],
            SwaptionMatrixRegime::Normal
        ),
        Err(SwaptionMatrixError::InvalidGrid)
    ));
    assert!(matches!(
        build(
            vec![ds[0]],
            ts.clone(),
            vec![vols[0].clone()],
            SwaptionMatrixRegime::Normal
        ),
        Err(SwaptionMatrixError::InvalidGrid)
    ));
    assert!(matches!(
        build(
            ds.clone(),
            vec![Period::Days(364), Period::Weeks(108)],
            vols.clone(),
            SwaptionMatrixRegime::Normal
        ),
        Err(SwaptionMatrixError::InvalidGrid)
    ));
    assert!(matches!(
        build(
            ds.clone(),
            ts.clone(),
            vols.clone(),
            SwaptionMatrixRegime::ShiftedLognormal {
                shifts: vec![vec![0.]; 2]
            }
        ),
        Err(SwaptionMatrixError::InvalidGrid)
    ));
    let m = build(ds, ts, vols, SwaptionMatrixRegime::Normal).unwrap();
    assert!(matches!(
        m.quote_at_time(1.5, 4., 0.02, true),
        Err(SwaptionMatrixError::InvalidValue)
    ));
}

#[test]
fn rolled_expiries_do_not_make_an_ambiguous_quote_tenor_order_valid() {
    let check = |expiries: &[ql_time::Period]| {
        ql_rates::DatedSwaptionVolMatrix::from_tenors(
            ql_time::Date::from_ymd(2024, 2, 28).unwrap(),
            ql_time::DayCounter::Act360,
            &ql_time::BitsetCalendar::target(),
            ql_time::BusinessDayConvention::ModifiedFollowing,
            expiries,
            vec![ql_time::Period::Years(1), ql_time::Period::Years(3)],
            vec![vec![0.2; 2]; 2],
            ql_rates::SwaptionMatrixRegime::Normal,
            false,
        )
    };
    use ql_time::Period::{Days, Months, Weeks};
    assert!(check(&[Weeks(4), Months(1)]).is_err());
    assert!(check(&[Months(1), Days(25)]).is_err());
    assert!(check(&[Weeks(2), Months(2)]).is_ok());
}
