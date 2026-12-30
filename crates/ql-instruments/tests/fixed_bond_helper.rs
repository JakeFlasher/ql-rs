use ql_ad::Dual;
use ql_curves::{
    Compounding, DiscountCurve, InterestRate, SingleCurveHelper, YieldTermStructure,
    bootstrap_piecewise_curve_helpers,
};
use ql_instruments::{
    DatedBondPrice, DatedFixedBond, DatedFixedBondError, FixedBondCurveHelper, FixedBondPayments,
};
use ql_time::{
    BitsetCalendar,
    BusinessDayConvention::{Following, Unadjusted},
    Date, DateGenerationRule, DayCounter, Period, ScheduleBuilder,
};
use std::sync::Arc;

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}
fn reference() -> Date {
    d(2024, 6, 4)
}
fn fixture() -> Vec<(DatedFixedBond, Date)> {
    let uk = Arc::new(BitsetCalendar::uk_settlement());
    [
        (d(2022, 12, 7), d(2024, 12, 7), 100., 0.048, 0, 4),
        (d(2022, 9, 12), d(2026, 9, 12), 1234., 0.035, 2, 0),
        (d(2022, 11, 18), d(2029, 11, 18), 250., 0.062, 3, 0),
    ]
    .into_iter()
    .map(|(issue, mat, face, rate, lag, ex)| {
        let tenor = Period::Months(6);
        let schedule = ScheduleBuilder::new(issue, mat, tenor, uk.clone())
            .convention(Unadjusted)
            .rule(DateGenerationRule::Backward)
            .try_build()
            .unwrap();
        let rate = InterestRate::try_new(rate, DayCounter::Act360, Compounding::Simple).unwrap();
        let bond = DatedFixedBond::from_schedule(
            &schedule,
            tenor,
            rate,
            face,
            FixedBondPayments {
                calendar: &uk,
                convention: Following,
                payment_lag_days: 0,
                ex_coupon_days: Some((&uk, ex)),
                redemption_per_100: 100.,
            },
        )
        .unwrap();
        (
            bond,
            uk.try_advance(reference(), Period::Days(lag), Following, false)
                .unwrap(),
        )
    })
    .collect()
}
fn close(got: f64, want: f64, tol: f64) {
    assert!((got - want).abs() <= tol, "{got:.16} vs {want:.16}");
}

#[test]
fn failed_discount_does_not_leave_quote_operations_on_the_tape() {
    use ql_ad::TapeScope;
    let _guard = TapeScope::guard();
    let (bond, settle) = &fixture()[1];
    let helper = FixedBondCurveHelper::try_new(
        bond,
        *settle,
        DayCounter::Act365Fixed,
        DatedBondPrice::Dirty(100.),
    )
    .unwrap();
    let curve =
        ql_curves::FlatForwardCurve::new(reference(), TapeScope::with_active(|t| t.input(1000.)));
    let before = TapeScope::with_active(|t| t.len());
    assert!(helper.residual(&curve).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn mixed_price_helpers_match_cpp_discount_nodes_and_rebootstrap_quote_shocks() {
    // QuantLib deb55dc: FixedRateBondHelper + PiecewiseYieldCurve<Discount,LogLinear>.
    // One cent per 100 on a single quoted bond, not one basis point of yield.
    let cases = fixture();
    let clock = DayCounter::Act365Fixed;
    let pillars = [d(2024, 12, 9), d(2026, 9, 14), d(2029, 11, 19)];
    let off = [d(2024, 7, 15), d(2025, 3, 3), d(2027, 11, 18)];
    let quotes = [99.10, 98.75, 107.25];
    let expected = [
        [
            0.9670050761421319,
            0.9035455085073053,
            0.7732085375769644,
            0.9927096148299194,
            0.9584814299809742,
            0.852932736749449,
        ],
        [
            0.9671026942600548,
            0.9035428406826755,
            0.7732042673570686,
            0.9927314689221981,
            0.958565197359963,
            0.8529294071628796,
        ],
        [
            0.9670050761421322,
            0.9036415041712363,
            0.7731956468233912,
            0.9927096148299194,
            0.9584947118332834,
            0.8529845580615687,
        ],
        [
            0.9670050761421322,
            0.9035455085070805,
            0.7732976460466139,
            0.9927096148299194,
            0.9584814299809433,
            0.8529691101319821,
        ],
    ];
    for (scenario, row) in expected.iter().enumerate() {
        let helpers: Vec<_> = cases
            .iter()
            .enumerate()
            .map(|(i, (b, settle))| {
                let q = quotes[i] + if scenario == i + 1 { 0.01 } else { 0.0 };
                let h = FixedBondCurveHelper::try_new(
                    b,
                    *settle,
                    clock.clone(),
                    if i == 1 {
                        DatedBondPrice::Dirty(q)
                    } else {
                        DatedBondPrice::Clean(q)
                    },
                )
                .unwrap();
                assert_eq!(h.latest_payment_date(), pillars[i]);
                h
            })
            .collect();
        let refs: Vec<&dyn SingleCurveHelper> = helpers.iter().map(|h| h as _).collect();
        let curve = bootstrap_piecewise_curve_helpers(reference(), &refs).unwrap();
        for ((pillar, expected), h) in pillars.iter().zip(row.iter()).zip(&helpers) {
            close(
                curve.discount_factor(clock.year_fraction(reference(), *pillar, None, None)),
                *expected,
                4e-12,
            );
            close(h.implied_quote(&curve).unwrap(), h.quote_value(), 1e-11);
        }
        for (date, df) in off.iter().zip(&row[3..]) {
            close(
                curve.discount_factor(clock.year_fraction(reference(), *date, None, None)),
                *df,
                4e-12,
            );
        }
    }
}

#[test]
fn residual_propagates_nonunit_node_seeds_and_rejects_unpriceable_settlement() {
    let bonds = fixture();
    let (bond, settle) = &bonds[1];
    let h = FixedBondCurveHelper::try_new(
        bond,
        *settle,
        DayCounter::Act365Fixed,
        DatedBondPrice::Dirty(98.75),
    )
    .unwrap();
    // A nonunit seed exposes replacement of the trait's finite-difference fallback.
    let dfs = [0.95, 0.9, 0.82];
    let v = [0.1, -0.2, 0.15];
    let times = vec![0.5, 2., 5.];
    let curve = |b: f64| {
        DiscountCurve::new(
            reference(),
            times.clone(),
            dfs.iter().zip(v).map(|(d, x)| d + b * x).collect(),
        )
    };
    let seeded = curve(0.).to_ad_curve(
        &(0..3)
            .map(|i| Dual {
                val: dfs[i],
                d: [v[i]],
            })
            .collect::<Vec<_>>(),
    );
    let result = h.residual_curve_dual(&seeded);
    close(result.val, h.residual_curve(&curve(0.)), 1e-12);
    close(
        result.d[0],
        (h.residual_curve(&curve(1e-5)) - h.residual_curve(&curve(-1e-5))) / 2e-5,
        2e-8,
    );
    assert!(
        FixedBondCurveHelper::try_new(
            bond,
            *settle,
            DayCounter::Act365Fixed,
            DatedBondPrice::Dirty(f64::NAN)
        )
        .is_err()
    );
    assert!(matches!(
        FixedBondCurveHelper::try_new(
            bond,
            h.latest_payment_date(),
            DayCounter::Act365Fixed,
            DatedBondPrice::Clean(99.)
        ),
        Err(DatedFixedBondError::NotTradable)
    ));
    let late = DiscountCurve::new(settle.add_days(1), vec![1.], vec![0.99]);
    assert_eq!(
        h.implied_quote(&late),
        Err(DatedFixedBondError::InvalidDates)
    );
}

#[test]
fn payment_at_settlement_curve_time_cannot_identify_a_discount_node() {
    let reference = d(2024, 1, 1);
    let settlement = d(2024, 2, 28);
    let pay = d(2024, 2, 29);
    for (amount, clock, quoted) in [
        (100., DayCounter::Act365NoLeap, 100.),
        (0., DayCounter::Act365Fixed, 0.),
    ] {
        let b = DatedFixedBond::try_new(
            reference,
            vec![],
            vec![ql_instruments::DatedPrincipal {
                payment_date: pay,
                face_repaid: 100.,
                amount,
            }],
        )
        .unwrap();
        let helper =
            FixedBondCurveHelper::try_new(&b, settlement, clock, DatedBondPrice::Dirty(quoted))
                .unwrap();
        for df in [0.75, 1., 1.5] {
            let c = DiscountCurve::new(reference, vec![helper.pillar_time(reference)], vec![df]);
            assert_eq!(helper.residual(&c), Ok(0.));
        }
        assert!(bootstrap_piecewise_curve_helpers(reference, &[&helper]).is_err());
    }
}
