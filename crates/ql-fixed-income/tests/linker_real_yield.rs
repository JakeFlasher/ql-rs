use ql_ad::Dual2;
use ql_fixed_income::{
    LinkerRealMarket::{self, UkThreeMonth, UsTips},
    LinkerRealYield, LinkerRealYieldError, LinkerRealYieldTerms,
};
use ql_instruments::DatedBondPrice::{Clean, Dirty};
use ql_time::{BitsetCalendar, Date};
fn d(y: i32, m: u8, n: u8) -> Date {
    Date::from_ymd(y, m, n).unwrap()
}
fn near(x: f64, y: f64, t: f64) {
    assert!((x - y).abs() <= t, "{x} vs {y}");
}
fn gilt() -> LinkerRealYieldTerms {
    LinkerRealYieldTerms {
        dated_date: d(2024, 3, 14),
        issue_date: d(2024, 3, 14),
        first_coupon: d(2024, 5, 22),
        maturity: d(2054, 11, 22),
        annual_real_coupon: 0.0125,
    }
}
fn tips() -> LinkerRealYieldTerms {
    LinkerRealYieldTerms {
        dated_date: d(2024, 7, 15),
        issue_date: d(2024, 7, 31),
        first_coupon: d(2025, 1, 15),
        maturity: d(2034, 7, 15),
        annual_real_coupon: 0.01875,
    }
}
fn uk(c: &BitsetCalendar) -> LinkerRealMarket<'_> {
    UkThreeMonth {
        calendar: c,
        final_rpi_published: false,
    }
}

#[test]
fn initial_and_reopening_auction_real_prices_and_yields_round_trip() {
    // DMO GB00BPSNBG80 (Mar 2024/Jan 2025); US Treasury 91282CLE9 (Jul/Sep 2024).
    let cal = BitsetCalendar::uk_settlement();
    for (t, m, s, y, p, ratio, inflated, nominal_accrued, price_tol, yield_tol) in [
        (
            gilt(),
            uk(&cal),
            d(2024, 3, 14),
            0.012345,
            100.395,
            1.,
            100.395,
            0.,
            0.0005,
            5e-7,
        ),
        (
            gilt(),
            uk(&cal),
            d(2025, 1, 15),
            0.02126,
            80.714,
            1.03225,
            83.317027,
            0.192477555249,
            0.002,
            5e-6,
        ),
        (
            tips(),
            UsTips,
            d(2024, 7, 31),
            0.01883,
            99.926982,
            1.00086,
            100.012919,
            0.081592,
            5e-7,
            1e-9,
        ),
        (
            tips(),
            UsTips,
            d(2024, 9, 30),
            0.01592,
            102.554561,
            1.00237,
            102.797615,
            0.393253,
            5e-7,
            1e-9,
        ),
    ] {
        let q = LinkerRealYield::resolve(t, s, m).unwrap();
        let clean = q.price(y).unwrap().clean_per_100;
        near(clean, p, price_tol);
        let iy = q.yield_from_price(Clean(p), (-0.01, 0.12)).unwrap();
        near(iy, y, yield_tol);
        let indexed = q.price(iy).unwrap().to_indexed(ratio).unwrap();
        near(indexed.clean_per_100, inflated, 5.01e-7);
        near(indexed.accrued_per_100, nominal_accrued, 5.01e-7);
    }
    // Treasury 31 CFR 356 App B, Oct 15 1998 reopening: n=18, half of a 184-day coupon.
    let t = LinkerRealYieldTerms {
        dated_date: d(1998, 1, 15),
        issue_date: d(1998, 1, 15),
        first_coupon: d(1998, 7, 15),
        maturity: d(2008, 1, 15),
        annual_real_coupon: 0.03625,
    };
    let q = LinkerRealYield::resolve(t, d(1998, 10, 15), UsTips)
        .unwrap()
        .price(0.0365)
        .unwrap();
    near(q.clean_per_100, 99.797017, 5e-7);
    near(q.accrued_per_100, 0.90625, 1e-12);
}
#[test]
fn uk_last_cum_day_and_real_duration_convexity_are_not_us_broken_discount() {
    let cal = BitsetCalendar::uk_settlement();
    let at = |s| {
        LinkerRealYield::resolve(gilt(), d(2025, 5, s), uk(&cal))
            .unwrap()
            .price(0.02126)
            .unwrap()
    };
    near(at(13).accrued_per_100, 0.5939226519337016, 1e-14);
    near(at(14).accrued_per_100, -0.02762430939226519, 1e-14);
    near(at(13).dirty_per_100, 81.45816376740234, 1e-11);
    near(at(14).dirty_per_100, 80.83821466617994, 1e-11);
    assert_eq!(at(22).accrued_per_100, 0.);
    // Independent direct differentiation of each dated cashflow's discount.
    for (terms, market, settle, y, delta, gamma) in [
        (
            gilt(),
            uk(&cal),
            d(2025, 5, 14),
            -0.003,
            -3819.630484617952,
            109226.1306110368,
        ),
        (
            tips(),
            UsTips,
            d(2024, 9, 30),
            0.01592,
            -916.146013604709,
            9080.90175995361,
        ),
    ] {
        let q = LinkerRealYield::resolve(terms, settle, market).unwrap();
        let j = q.price(Dual2::<1>::variable(y, 0)).unwrap().dirty_per_100;
        near(j.d1[0], delta, 1e-9);
        near(j.d2[0][0], gamma, 2e-7);
        let iy = q
            .yield_from_price(Dirty(Dual2::<1>::variable(j.val, 0)), (-0.025, 0.1))
            .unwrap();
        near(iy.val, y, 2e-13);
        near(iy.d1[0], 1. / delta, 1e-13);
        near(iy.d2[0][0], -gamma / delta.powi(3), 1e-13);
    }
}
#[test]
fn known_final_cash_and_nonstandard_or_unidentifiable_quotes_are_explicit() {
    let cal = BitsetCalendar::uk_settlement();
    let s = d(2054, 10, 25);
    assert_eq!(
        LinkerRealYield::resolve(
            gilt(),
            s,
            UkThreeMonth {
                calendar: &cal,
                final_rpi_published: true
            }
        ),
        Err(LinkerRealYieldError::FinalIndexedCashKnown)
    );
    let q = LinkerRealYield::resolve(gilt(), s, uk(&cal)).unwrap();
    near(q.price(0.).unwrap().dirty_per_100, 100.625, 1e-13);
    let ex = LinkerRealYield::resolve(gilt(), d(2054, 11, 20), uk(&cal)).unwrap();
    near(ex.price(0.).unwrap().dirty_per_100, 100., 1e-13); // final detached coupon, still own par
    assert!(ex.price(-2.).is_err());
    assert!(ex.yield_from_price(Dirty(0.), (-0.001, 0.01)).is_err());
    assert!(q.price(0.02).unwrap().to_indexed(f64::NAN).is_err());
    assert!(LinkerRealYield::resolve(tips(), d(2024, 7, 17), UsTips).is_err());
    assert!(LinkerRealYield::resolve(tips(), tips().maturity, UsTips).is_err());
    let mut long = gilt();
    long.first_coupon = d(2024, 11, 22);
    assert!(LinkerRealYield::resolve(long, long.issue_date, uk(&cal)).is_err());
    let mut odd = tips();
    odd.maturity = d(2034, 8, 15);
    assert!(LinkerRealYield::resolve(odd, odd.issue_date, UsTips).is_err());

    use ql_ad::TapeScope;
    let guard = TapeScope::guard();
    let p_tv = TapeScope::with_active(|t| t.input(1e9));
    let before = TapeScope::with_active(|t| t.len());
    assert!(q.yield_from_price(Clean(p_tv), (-0.05, 0.2)).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();
}
