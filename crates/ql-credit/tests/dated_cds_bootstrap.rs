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

fn short_stub(days: i32, cash_days: i32) -> DatedCds {
    use ql_time::{DayCounter, Schedule};
    let d = Date::from_ymd(2026, 1, 1).unwrap();
    let cal = Arc::new(BitsetCalendar::null_calendar());
    let s = Schedule {
        dates: vec![d, d.add_days(days)].into(),
        is_regular: vec![false].into(),
        calendar: cal.clone(),
        convention: Unadjusted,
        end_of_month: false,
    };
    DatedCds::try_new_with_day_count(
        &s,
        &cal,
        Unadjusted,
        d,
        d,
        d.add_days(cash_days),
        false,
        false,
        DayCounter::Act365Fixed,
    )
    .unwrap()
}

#[test]
fn subnormal_par_spreads_bootstrap_and_reprice_on_short_stubs() {
    let d = Date::from_ymd(2026, 1, 1).unwrap();
    let discount = IsdaDiscount::Flat(FlatForwardCurve::new(d, 0.));
    for rr in [0., 0.4] {
        for n in [2, 30, 365] {
            for q in [1e-310, 1e-321, f64::from_bits(1)] {
                let b = DatedCdsBenchmark {
                    cds: short_stub(n, 3),
                    quote: ParSpread(q),
                };
                let fit = bootstrap_dated_cds(&discount, rr, &[b]).unwrap();
                let want_h = q / (1. - rr);
                assert_eq!(fit.implied_quotes[0], q);
                close(fit.curve.hazard_rates[0] / want_h, 1., 1e-12);
                let jac = fit.hazard_quote_jacobian.unwrap();
                close(jac[(0, 0)], 1. / (1. - rr), 1e-12);
            }
        }
    }
}

#[test]
fn unit_discount_high_upfront_branch_and_infinite_hazard_limit() {
    let d = Date::from_ymd(2026, 1, 1).unwrap();
    let discount = IsdaDiscount::Flat(FlatForwardCurve::new(d, 0.));
    let left = 366. / 365.;
    let width = 5. - left;
    for rr in [0.0_f64, 0.4] {
        let loss = 1. - rr;
        let h1 = -(1. - 0.1 / loss).ln();
        let dx = 1. / (loss - 0.1);
        let cross = -left * dx / width;
        for u in [loss.next_down().next_down(), loss.next_down()] {
            let bs = [
                DatedCdsBenchmark {
                    cds: short_stub(365, 3),
                    quote: Upfront {
                        coupon: 0.,
                        fraction: 0.1,
                    },
                },
                DatedCdsBenchmark {
                    cds: short_stub(1825, 3),
                    quote: Upfront {
                        coupon: 0.,
                        fraction: u,
                    },
                },
            ];
            let fit = bootstrap_dated_cds(&discount, rr, &bs).unwrap();
            let want_h2 = (-((loss - u) / loss).ln() - left * h1) / width;
            let want_diag = 1. / (width * (loss - u));
            close(fit.curve.hazard_rates[1] / want_h2, 1., 1e-13);
            let jac = fit.hazard_quote_jacobian.unwrap();
            close(jac[(1, 1)] / want_diag, 1., 1e-12);
            close(jac[(1, 0)] / cross, 1., 1e-12);
        }
        for bad_u in [loss, loss.next_up()] {
            let b = DatedCdsBenchmark {
                cds: short_stub(1825, 3),
                quote: Upfront {
                    coupon: 0.,
                    fraction: bad_u,
                },
            };
            assert!(bootstrap_dated_cds(&discount, rr, &[b]).is_err());
        }
    }
}

#[test]
fn high_upfront_resolves_the_unrounded_gap_to_loss() {
    let d = Date::from_ymd(2026, 1, 1).unwrap();
    let discount = IsdaDiscount::Flat(FlatForwardCurve::new(d, 0.));
    // Both pairs of binary64 inputs sum to exactly 1 − 2^−54. Rounding
    // the loss first would double the gap for one pair and erase the other.
    for (rr, fraction) in [(0.2, 0.8_f64.next_down()), (0.3, 0.7)] {
        let b = DatedCdsBenchmark {
            cds: short_stub(365, 3),
            quote: Upfront {
                coupon: 0.,
                fraction,
            },
        };
        let fit = bootstrap_dated_cds(&discount, rr, &[b]).unwrap();
        let gap = 2_f64.powi(-54);
        close(fit.curve.hazard_rates[0], -(gap / (1. - rr)).ln(), 1e-13);
        close(fit.hazard_quote_jacobian.unwrap()[(0, 0)] * gap, 1., 1e-13);
        assert_eq!(fit.implied_quotes, [fraction]);
    }
}

#[test]
fn zero_hazard_boundary_matches_rounded_native_quote() {
    use ql_credit::{ProtectionSide, SurvivalProbabilityCurve, price_dated_isda_cds};
    let (d, _, mut strip) = contracts(0);
    let discount = IsdaDiscount::Flat(FlatForwardCurve::new(d, -0.03));
    strip[0].quote = ParSpread(0.009);
    let first = bootstrap_dated_cds(&discount, 0.4, &strip[..1]).unwrap();
    let curve = SurvivalProbabilityCurve::new(
        d,
        vec![first.curve.pillar_times[0], 1039. / 365.],
        vec![first.curve.hazard_rates[0], 0.],
    );
    for coupon in [None, Some(0.01)] {
        let quote = price_dated_isda_cds(
            &strip[1].cds,
            ProtectionSide::Buyer,
            1.,
            coupon.unwrap_or(0.),
            0.,
            0.4,
            &discount,
            &curve,
        )
        .unwrap();
        let target = if coupon.is_none() {
            quote.fair_spread.unwrap()
        } else {
            quote.fair_upfront.unwrap()
        };
        let make = |v| match coupon {
            None => ParSpread(v),
            Some(c) => Upfront {
                coupon: c,
                fraction: v,
            },
        };
        strip[1].quote = make(target);
        let at_zero = bootstrap_dated_cds(&discount, 0.4, &strip[..2]).unwrap();
        assert_eq!(at_zero.curve.hazard_rates[1], 0.);
        assert!(at_zero.hazard_quote_jacobian.is_none());

        strip[1].quote = make(target.next_down());
        assert!(bootstrap_dated_cds(&discount, 0.4, &strip[..2]).is_err());

        strip[1].quote = make(target.next_up());
        let above = bootstrap_dated_cds(&discount, 0.4, &strip[..2]).unwrap();
        assert!(above.curve.hazard_rates[1] > 0.);
        assert!(above.hazard_quote_jacobian.is_some());
    }
}
