use ql_credit::{
    DatedCds, DatedCdsBenchmark,
    DatedCdsQuote::{ParSpread, Upfront},
    IsdaDiscount, bootstrap_dated_cds,
};
use ql_curves::FlatForwardCurve;
use ql_time::{
    BitsetCalendar,
    BusinessDayConvention::{Following, Unadjusted},
    Date,
    DateGenerationRule::Cds2015,
    Period, ScheduleBuilder, cds_maturity,
};
use std::sync::Arc;

fn contracts(mode: usize) -> (Date, IsdaDiscount, Vec<DatedCdsBenchmark>) {
    let date = Date::from_ymd(2026, 8, 17).unwrap();
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let quotes = (0..3)
        .map(|i| {
            let quote = if mode == 1 || (mode == 2 && i == 1) {
                Upfront {
                    coupon: 0.01,
                    fraction: [0.005, 0.02, 0.04][i],
                }
            } else {
                ParSpread([0.009, 0.013, 0.017][i])
            };
            DatedCdsBenchmark::standard(date, Period::Years(2 * i as i32 + 1), cal.clone(), quote)
                .unwrap()
        })
        .collect();
    (
        date,
        IsdaDiscount::Flat(FlatForwardCurve::new(date, 0.03)),
        quotes,
    )
}

fn close(a: f64, b: f64, t: f64) {
    assert!((a - b).abs() < t, "{a} != {b}, tol {t}");
}

#[test]
fn market_curves_match_live_cpp_spread_upfront_and_mixed_helpers() {
    for (mode, hazards, survivals) in [
        (
            0,
            [
                0.01514708840372884,
                0.02495576280905373,
                0.03972735360334723,
            ],
            [0.9872587147534976, 0.9391926298799325, 0.8674569581325691],
        ),
        (
            1,
            [
                0.02697488383336736,
                0.03075007069485039,
                0.03795824054535934,
            ],
            [0.9774225025745416, 0.9191219995735808, 0.8519283141624538],
        ),
        (
            2,
            [0.01514708840372884, 0.03611600367432612, 0.0271506963000232],
            [0.9872587147534976, 0.9184616216701923, 0.8699178026571299],
        ),
    ] {
        let (date, discount, bs) = contracts(mode);
        let fit = bootstrap_dated_cds(&discount, 0.4, &bs).unwrap();
        for (i, d) in [309, 1039, 1769].into_iter().enumerate() {
            assert_eq!(fit.pillar_dates[i], date.add_days(d));
            let t = d as f64 / 365.;
            close(fit.curve.hazard_rate(t), hazards[i], 1e-12);
            close(fit.curve.survival_probability(t), survivals[i], 1e-12);
            close(
                fit.implied_quotes[i],
                match bs[i].quote {
                    ParSpread(s) => s,
                    Upfront { fraction, .. } => fraction,
                },
                1e-13,
            );
        }
    }
}

#[test]
fn native_quote_jacobian_matches_independent_bump_and_rebootstrap() {
    let (_, discount, bs) = contracts(2);
    let result = bootstrap_dated_cds(&discount, 0.4, &bs).unwrap();
    let jac = result.hazard_quote_jacobian.unwrap();
    // Central one-millionth fractional shocks applied to live QuantLib market
    // helpers (spread, upfront, spread), including rebootstrap of later nodes.
    let cpp = [
        [1.68304657683499, 0., 0.],
        [-0.7637282740287354, 0.9430457141960946, 0.],
        [-0.012129494676021979, -1.061745738474562, 4.462566539659152],
    ];
    for j in 0..3 {
        let bumped = |h| {
            let mut shifted = bs.clone();
            match &mut shifted[j].quote {
                ParSpread(s) => *s += h,
                Upfront { fraction, .. } => *fraction += h,
            }
            bootstrap_dated_cds(&discount, 0.4, &shifted)
                .unwrap()
                .curve
                .hazard_rates
        };
        let h = 1e-6;
        let (up, dn) = (bumped(h), bumped(-h));
        for i in 0..3 {
            close(jac[(i, j)], (up[i] - dn[i]) / (2. * h), 1e-8);
            close(jac[(i, j)], cpp[i][j], 1e-8);
            if i < j {
                assert_eq!(jac[(i, j)], 0.);
            }
        }
    }
}

#[test]
fn zero_boundary_inconsistent_quotes_and_invalid_order() {
    let (_, discount, mut bs) = contracts(0);
    bs[0].quote = ParSpread(0.);
    let fit = bootstrap_dated_cds(&discount, 0.4, &bs).unwrap();
    assert_eq!(fit.curve.hazard_rates[0], 0.);
    assert!(fit.hazard_quote_jacobian.is_none());
    bs[0].quote = ParSpread(1e-18);
    let tiny = bootstrap_dated_cds(&discount, 0.4, &bs[..1]).unwrap();
    assert!(tiny.curve.hazard_rates[0] > 0.);
    close(tiny.implied_quotes[0] / 1e-18, 1.0, 1e-13);
    bs[0].quote = ParSpread(0.10);
    bs[1].quote = ParSpread(0.0001);
    assert!(bootstrap_dated_cds(&discount, 0.4, &bs).is_err());
    bs.swap(0, 1);
    assert!(bootstrap_dated_cds(&discount, 0.4, &bs).is_err());
    assert!(bootstrap_dated_cds(&discount, 1., &bs).is_err());
}

#[test]
fn upfront_settled_today_is_a_quote_but_not_a_past_cash_payment() {
    let date = Date::from_ymd(2024, 9, 19).unwrap();
    let calendar = Arc::new(BitsetCalendar::weekend_only());
    let maturity = cds_maturity(date, Period::Years(1), Cds2015)
        .unwrap()
        .unwrap();
    let sched = ScheduleBuilder::new(date, maturity, Period::Months(3), calendar.clone())
        .convention(Following)
        .termination_convention(Unadjusted)
        .rule(Cds2015)
        .try_build()
        .unwrap();
    let b = DatedCdsBenchmark {
        cds: DatedCds::try_new(&sched, &calendar, Following, date, date, date, true, true).unwrap(),
        quote: Upfront {
            coupon: 0.01,
            fraction: 0.02,
        },
    };
    let discount = IsdaDiscount::Flat(FlatForwardCurve::new(date, 0.03));
    let fit = bootstrap_dated_cds(&discount, 0.4, std::slice::from_ref(&b)).unwrap();
    // Today is Thursday. Friday's coupon is at step-in and is
    // excluded, while the 2% upfront paid *today* is included by the helper.
    assert_eq!(b.cds.first_payment_date(), date.add_days(1));
    close(fit.curve.hazard_rates[0], 0.06280408850407226, 1e-12);
    close(fit.implied_quotes[0], 0.02, 1e-14);
    let d2 = IsdaDiscount::Flat(FlatForwardCurve::new(date.add_days(1), 0.03));
    assert!(bootstrap_dated_cds(&d2, 0.4, &[b]).is_err());
}

#[test]
fn inverted_curve_with_two_positive_hazard_solutions_is_not_certified() {
    // At r=-5%, loss can exceed 60% PV due to discounting after default.
    // Fair upfront crosses 65% before h=.1 and crosses *back* before h=.65.
    let eval = Date::from_ymd(2026, 8, 17).unwrap();
    let discount = IsdaDiscount::Flat(FlatForwardCurve::new(eval, -0.05));
    let b = DatedCdsBenchmark::standard(
        eval,
        Period::Years(20),
        Arc::new(BitsetCalendar::weekend_only()),
        Upfront {
            coupon: 0.,
            fraction: 0.65,
        },
    )
    .unwrap();
    use ql_credit::{ProtectionSide, SurvivalProbabilityCurve, price_dated_isda_cds};
    let pv = |h| {
        price_dated_isda_cds(
            &b.cds,
            ProtectionSide::Buyer,
            1.,
            0.,
            0.65,
            0.4,
            &discount,
            &SurvivalProbabilityCurve::new(eval, vec![20.], vec![h]),
        )
        .unwrap()
        .npv
    };
    assert!(pv(0.) < 0. && pv(0.1) > 0. && pv(0.65) < 0.);
    assert!(bootstrap_dated_cds(&discount, 0.4, &[b]).is_err());
}
