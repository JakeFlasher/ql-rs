use ql_ad::{Dual2, Real};
use ql_inflation::*;
use ql_time::{Date, DayCounter, Period};
fn near(x: f64, y: f64, t: f64) {
    assert!((x - y).abs() <= t, "{x} vs {y} tol={t}");
}
fn date(y: i32, m: u8, d: u8) -> Date {
    Date::from_ymd(y, m, d).unwrap()
}
fn basis(start: Date) -> CpiPremiumBasis {
    CpiPremiumBasis {
        reference_date: start,
        start_date: start,
        index: MonthlyCpiIndex::uk_rpi(),
        lag_months: 3,
        interpolation: CpiInterpolation::Linear,
        strike_clock: DayCounter::Act365Fixed,
    }
}
fn t<T: Real>(m: Date, f: T, df: T) -> CpiPremiumTerm<T> {
    CpiPremiumTerm {
        maturity: m,
        payment: m.add_days(2),
        forward_ratio: f,
        payment_discount: df,
    }
}
fn quote<T>(k: f64, c: bool, p: T) -> CpiPremiumQuote<T> {
    CpiPremiumQuote {
        annual_strike: k,
        is_cap: c,
        premium: p,
    }
}
#[test]
fn uk_rpi_three_year_premiums_not_inferred_from_period_length() {
    // Actual quoted cap/floor sides of QuantLib's UK June 2010 test book.
    // The 3Y node falls on June 3, 2013; the contractual fraction isn't 3.
    let mut b = basis(date(2010, 6, 1));
    b.strike_clock = DayCounter::ActActIsda;
    b.lag_months = 2;
    b.interpolation = CpiInterpolation::Flat;
    let t = CpiPremiumTerm {
        maturity: date(2013, 6, 3),
        payment: date(2013, 6, 3),
        forward_ratio: 1.0946058688343787,
        payment_discount: 0.943959685040035,
    };
    let qs = vec![
        quote(0.04, true, 0.010027),
        quote(-0.01, false, 0.001562),
        quote(0.03, true, 0.02276),
        quote(0.01, false, 0.005361),
        quote(0.02, false, 0.01046),
        quote(0.05, true, 0.00388),
        quote(0.06, true, 0.001494),
        quote(0., false, 0.002838),
    ];
    let s = CpiPremiumSurface::new(
        b,
        vec![CpiPremiumSlice {
            term: t,
            quotes: qs.clone(),
        }],
        CpiPremiumWings::Bounded,
    )
    .unwrap();
    for q in qs {
        let p = s.unit_premiums(t, q.annual_strike).unwrap();
        near(if q.is_cap { p.cap } else { p.floor }, q.premium, 3e-17);
        near(
            p.cap - p.floor,
            t.payment_discount
                * (t.forward_ratio - (1. + q.annual_strike).powf(3.0054794520547947)),
            3e-16,
        );
    }
    assert_eq!(
        s.unit_premiums(t, 0.08).unwrap_err(),
        CpiPremiumError::OutsideDomain
    );
}

fn book<T: Real>(curve: T, skew: T, w: CpiPremiumWings) -> CpiPremiumSurface<T> {
    let d = date(2024, 3, 15);
    let b = basis(d);
    let mut slices = vec![];
    for (p, f, df) in [
        (Period::Years(1), 1.019, 0.968),
        (Period::Months(24), 1.051, 0.933),
    ] {
        let m = d.add_period(p, false);
        let y = b.strike_clock.year_fraction(d, m, None, None);
        let mut quotes = vec![];
        // The sole .011 cap is inside the floor range; it must not disappear.
        for (k, c) in [
            (-0.01, false),
            (0.011, true),
            (0.02, false),
            (0.035, true),
            (0.05, true),
        ] {
            let cash = ql_vol::black76_price(f, (1.0f64 + k).powf(y), 0.055, y, df, c);
            let v = T::from_f64(cash) + if k == 0.011 { skew } else { T::zero() };
            quotes.push(quote(k, c, v));
        }
        slices.push(CpiPremiumSlice {
            term: t(m, T::from_f64(f) + curve, T::from_f64(df)),
            quotes,
        });
    }
    CpiPremiumSurface::new(b, slices, w).unwrap()
}
#[test]
fn transfer_has_query_cash_parity_live_skew_and_forward_risk() {
    fn f<T: Real>(z: T, skew: T, df: T) -> CpiUnitPremiums<T> {
        book(z, skew, CpiPremiumWings::Bounded)
            .unit_premiums(
                t(date(2025, 9, 15), T::from_f64(1.032) + z * 0.4, df),
                T::from_f64(0.0145),
            )
            .unwrap()
    }
    type D = Dual2<3>;
    let u = f(D::variable(0., 0), D::variable(0., 1), D::variable(0.95, 2));
    assert!(u.cap.d1[0].abs() > 0.1 && u.cap.d1[1] > 0.);
    for i in 0..3 {
        let h = 2e-6;
        let bump = |z| {
            let mut p = [0., 0., 0.95];
            p[i] += z;
            f(p[0], p[1], p[2]).cap
        };
        near(u.cap.d1[i], (bump(h) - bump(-h)) / (2. * h), 1e-8);
    }
    near(u.cap.d2[0][2], u.cap.d1[0] / 0.95, 3e-13);
    near((u.cap - u.floor).d1[0], 0.95 * 0.4, 2e-15);
    near((u.cap - u.floor).d1[1], 0., 1e-15);
    let base = date(2024, 3, 15);
    let s = book(0., 0., CpiPremiumWings::LinearToIntrinsic);
    let term = t(base.add_period(Period::Years(2), false), 1.051, 0.933);
    assert_eq!(term.maturity, base.add_period(Period::Months(24), false));
    let cap = s.unit_premiums(term, 0.011).unwrap().cap;
    let years = (term.maturity.days() - base.days()) as f64 / 365.;
    near(
        cap,
        ql_vol::black76_price(1.051, (1.011f64).powf(years), 0.055, years, 0.933, true),
        2e-16,
    );
    for k in [-0.5, 0.9] {
        let p = s.unit_premiums(term, k).unwrap();
        near(
            p.cap - p.floor,
            0.933 * (1.051 - (1. + k).powf(years)),
            9e-16,
        );
        assert_eq!(p.cap.min(p.floor), 0.);
    }
}

#[test]
fn incompatible_quotes_dates_shapes_and_unsupported_extrapolations_are_errors() {
    let start = date(2024, 3, 15);
    let b = basis(start);
    let term = t(date(2025, 3, 15), 1., 1.);
    let make = |qs: Vec<_>, w| {
        CpiPremiumSurface::new(b.clone(), vec![CpiPremiumSlice { term, quotes: qs }], w)
    };
    let bounded = CpiPremiumWings::Bounded;
    for (qs, e) in [
        (
            vec![quote(0., true, 0.05), quote(0., false, 0.051)],
            CpiPremiumError::Parity,
        ),
        (vec![quote(0., true, 0.05); 2], CpiPremiumError::Duplicate),
        (
            vec![quote(-0.05, true, 0.01)],
            CpiPremiumError::StaticArbitrage,
        ),
        (
            vec![
                quote(-0.1, true, 0.13),
                quote(0., true, 0.12),
                quote(0.1, true, 0.05),
            ],
            CpiPremiumError::StaticArbitrage,
        ),
    ] {
        assert_eq!(make(qs, bounded).unwrap_err(), e);
    }
    let s = make(vec![quote(0., true, 0.05), quote(0., false, 0.05)], bounded).unwrap();
    near(s.unit_premiums(term, 0.).unwrap().cap, 0.05, 0.);
    assert_eq!(
        s.unit_premiums(term, 0.001).unwrap_err(),
        CpiPremiumError::OutsideDomain
    );
    assert!(
        make(
            vec![quote(0., true, 0.05)],
            CpiPremiumWings::LinearToIntrinsic
        )
        .is_err()
    );
    for bad in [
        CpiPremiumTerm {
            payment: term.payment.add_days(1),
            ..term
        },
        CpiPremiumTerm {
            maturity: term.maturity.add_days(2),
            ..term
        },
        CpiPremiumTerm {
            payment: start,
            ..term
        },
    ] {
        assert!(s.unit_premiums(bad, 0.).is_err());
    }
    let late = t(date(2025, 3, 15), 1., 1.);
    let mut invalid = b;
    invalid.lag_months = 0;
    assert!(
        CpiPremiumSurface::new(
            invalid,
            vec![CpiPremiumSlice {
                term: late,
                quotes: vec![quote(0., true, 0.05)]
            }],
            bounded
        )
        .is_err()
    );
}
