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
fn nested_real_yield_matches_twenty_half_year_discount_factors() {
    use ql_ad::{Jet1, Real};
    let mut terms = tips();
    terms.annual_real_coupon = 0.;
    terms.issue_date = terms.dated_date;
    let quote = LinkerRealYield::resolve(terms, terms.dated_date, UsTips).unwrap();
    let p = Jet1::<Dual2<1>>::variable(Dual2::variable(0.97, 0));
    let y = quote
        .yield_from_price(Dirty(p * 100.), (-0.01, 0.12))
        .unwrap();
    let exact = (p.powf(-0.05) - 1.) * 2.;
    near(y.val(), exact.val(), 1e-13);
    near(y.dv.val, exact.dv.val, 1e-12);
    near(y.dv.d1[0], exact.dv.d1[0], 1e-12);
    near(y.dv.d2[0][0], exact.dv.d2[0][0], 1e-11);
}

#[test]
fn sub_ulp_semiannual_rates_remain_visible_over_the_full_life() {
    let mut terms = tips();
    terms.annual_real_coupon = 0.;
    terms.issue_date = terms.dated_date;
    let quote = LinkerRealYield::resolve(terms, terms.dated_date, UsTips).unwrap();
    // Twenty complete half years, with principal as the only cashflow.
    for y in [-1e-16_f64, 1e-16] {
        let pv = quote
            .price(Dual2::<1>::variable(y, 0))
            .unwrap()
            .dirty_per_100;
        let expected = 100. * (-20. * (y * 0.5).ln_1p()).exp();
        near(pv.val, expected, 1.5e-14);
        near(pv.d1[0], -10. * expected, 3e-13);
        near(pv.d2[0][0], 105. * expected, 5e-12);
        assert_eq!(
            quote
                .yield_from_price(Dirty(expected), (-1e-16, 1e-16))
                .unwrap(),
            y
        );
    }
}

#[test]
fn failed_real_to_indexed_conversion_restores_the_callers_tape() {
    use ql_ad::{Real, TapeScope, TapeVar};
    let guard = TapeScope::guard_with_hessian();
    let quote = LinkerRealYield::resolve(tips(), tips().issue_date, UsTips).unwrap();
    let price = quote.price(TapeVar::from_f64(0.02)).unwrap();
    let ratio = TapeScope::with_active(|tx| tx.input(f64::MAX));
    let before = TapeScope::with_active(|tx| tx.len());
    assert_eq!(
        price.to_indexed(ratio),
        Err(LinkerRealYieldError::InvalidValue)
    );
    assert_eq!(guard.stop().unwrap().len(), before);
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

#[test]
fn one_period_yield_must_reprice_the_quote_above_the_compounding_pole() {
    let a = d(2025, 1, 15);
    let b = d(2025, 7, 15);
    let terms = LinkerRealYieldTerms {
        dated_date: a,
        issue_date: a,
        first_coupon: b,
        maturity: b,
        annual_real_coupon: 0.,
    };
    let bond = LinkerRealYield::resolve(terms, a, UsTips).unwrap();
    let bracket = ((-2_f64).next_up(), 0.05);
    for steps in [2., 6., 150., 2000.] {
        let y = -2. + steps * 2_f64.powi(-52);
        let price = bond.price(y).unwrap().dirty_per_100;
        let quote = Dirty(Dual2::<1>::variable(price, 0));
        let solved = bond.yield_from_price(quote, bracket).unwrap();
        assert_eq!(solved.val, y);
        near(solved.d1[0] * price * price, -200., 5e-11);
        near(solved.d2[0][0] * price.powi(3), 400., 2e-10);
    }
    // Between two adjacent rates there is no representable inverse.
    assert_eq!(
        bond.yield_from_price(Dirty(100. * 2_f64.powi(53) / 1.5), bracket),
        Err(LinkerRealYieldError::NoYield)
    );
}
