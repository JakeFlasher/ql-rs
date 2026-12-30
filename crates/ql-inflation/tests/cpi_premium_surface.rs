mod common;
use common::{d as date, near};
use ql_ad::{Dual2, Real};
use ql_inflation::*;
use ql_time::{Date, DayCounter, Period};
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
#[test]
fn tiny_annual_cpi_strikes_keep_separate_prices_and_interpolation_risk() {
    type D = Dual2<1>;
    let c = D::from_value;
    let term = t(date(2026, 1, 1), c(1.), c(1.));
    let build = |quotes| {
        CpiPremiumSurface::new(
            basis(date(2025, 1, 1)),
            vec![CpiPremiumSlice { term, quotes }],
            CpiPremiumWings::Bounded,
        )
    };
    let at = quote(0., true, c(1e-20));
    let high = quote(1e-20, true, c(0.5e-20));
    let surface = build(vec![at, high]).unwrap();
    let prem = surface
        .unit_premiums(term, D::variable(0.25, 0) * 1e-20)
        .unwrap();
    near(prem.cap.val / 1e-20, 0.875, 1e-14);
    near(prem.floor.val / 1e-20, 1.125, 1e-14);
    near(prem.cap.d1[0] / 1e-20, -0.5, 1e-14);
    near(prem.floor.d1[0] / 1e-20, 0.5, 1e-14);
    let one = build(vec![at]).unwrap();
    assert_eq!(
        one.unit_premiums(term, c(1e-20)).unwrap_err(),
        CpiPremiumError::OutsideDomain
    );
}
#[test]
fn tiny_cpi_premiums_keep_distinct_strikes_away_from_a_unit_forward() {
    let term = t(date(2026, 1, 1), 1.02, 1.);
    let surface = CpiPremiumSurface::new(
        basis(date(2025, 1, 1)),
        vec![CpiPremiumSlice {
            term,
            quotes: vec![quote(0., false, 1e-20), quote(1e-20, false, 1.5e-20)],
        }],
        CpiPremiumWings::Bounded,
    )
    .unwrap();
    let prem = surface.unit_premiums(term, 0.25e-20).unwrap();
    near(prem.floor / 1e-20, 1.125, 1e-14);
}
#[test]
fn one_strike_surface_supports_its_own_taped_forward_but_no_moneyness_risk() {
    use ql_ad::{TapeScope, TapeVar};
    let _guard = TapeScope::guard();
    let m = date(2026, 1, 1);
    let [f, other, df, quote_value, k] =
        [1.02, 1.02, 0.95, 0.01, 0.03].map(|x| TapeScope::with_active(|t| t.input(x)));
    let c = TapeVar::from_f64;
    let term = t(m, f, df);
    let market = CpiPremiumSurface::new(
        basis(date(2025, 1, 1)),
        vec![CpiPremiumSlice {
            term,
            quotes: vec![quote(0.03, true, quote_value)],
        }],
        CpiPremiumWings::Bounded,
    )
    .unwrap();
    let state = || TapeScope::with_active(|t| (t.len(), t.mark()));
    TapeScope::set_mark();
    let before = state();
    for (forward, strike) in [(other, c(0.03)), (f, k)] {
        assert_eq!(
            market.unit_premiums(t(m, forward, df), strike).unwrap_err(),
            CpiPremiumError::OutsideDomain
        );
        assert_eq!(state(), before);
    }
    let check_price = |amount: TapeVar| {
        near(amount.val(), quote_value.val(), 1e-14);
        let adj = TapeScope::gradient_from(amount);
        near(adj.gradient(quote_value), 1., 1e-12);
        near(adj.gradient(f), 0., 1e-12);
        near(adj.gradient(df), 0., 1e-12);
    };
    check_price(market.unit_premiums(term, c(0.03)).unwrap().cap);
    for model in [
        CpiVolType::black(),
        CpiVolType::DisplacedBlack { shift: 1. },
        CpiVolType::Bachelier,
    ] {
        let surface = CpiCapFloorTermVolSurface::from_premium_surface(
            &market,
            &[(m, [0.03])],
            model,
            CpiVolSurfaceConfig::bounded(CpiVolSmileInterpolation::Linear),
        )
        .unwrap();
        let sigma = surface.volatility(m, f, c(0.03)).unwrap();
        let gross = surface.volatility_for_gross_strike(m, f, c(1.03)).unwrap();
        near(gross.val(), sigma.val(), 1e-15);
        assert!(TapeScope::gradient_from(sigma).gradient(f) < 0.);
        check_price(df * model.unit_price(f, c(1.03), 1., gross, true).unwrap());
        let before = state();
        for bad in [
            surface.volatility(m, other, c(0.03)),
            surface.volatility(m, f, k),
            surface.volatility_for_gross_strike(m, other, c(1.03)),
        ] {
            assert!(matches!(bad, Err(CpiVolSurfaceError::OutsideDomain)));
            assert_eq!(state(), before);
        }
    }
}

#[test]
fn cpi_and_yoy_tail_butterflies_are_checked_at_their_own_scale() {
    let b = basis(date(2025, 1, 1));
    let m = date(2026, 1, 1);
    let term = t(m, 1., 1.);
    let yoy = YoyTermPriceBasis {
        reference_date: b.reference_date,
        index: b.index.clone(),
        lag_months: b.lag_months,
        interpolation: b.interpolation,
        clock: b.strike_clock.clone(),
    };
    for is_cap in [true, false] {
        let strikes = if is_cap {
            [0.3, 0.2, 0.1]
        } else {
            [-0.3, -0.2, -0.1]
        };
        for (prices, valid) in [
            ([1., 1., 1.], false),
            ([1., 4., 5.], false),
            ([1., 2., 4.], true),
        ] {
            let quotes = strikes.into_iter().zip(prices.map(|q| q * 1e-20));
            let cpi = CpiPremiumSurface::new(
                b.clone(),
                vec![CpiPremiumSlice {
                    term,
                    quotes: quotes.clone().map(|(k, p)| quote(k, is_cap, p)).collect(),
                }],
                CpiPremiumWings::Bounded,
            );
            let strip = YoyCapFloorTermPriceSurface::new(
                yoy.clone(),
                vec![YoyTermPriceSlice {
                    maturity: m,
                    annuity: 1.,
                    atm_swap_rate: Some(0.),
                    quotes: quotes
                        .map(|(annual_strike, unit_price)| YoyTermPriceQuote {
                            annual_strike,
                            is_cap,
                            unit_price,
                        })
                        .collect(),
                }],
                YoyPriceInterpolation::Bilinear,
                YoyPriceWings::Bounded,
            );
            if valid {
                cpi.unwrap();
                strip.unwrap();
            } else {
                assert!(matches!(cpi, Err(CpiPremiumError::StaticArbitrage)));
                assert!(matches!(strip, Err(YoyTermPriceError::StaticArbitrage)));
            }
        }
    }
}

#[test]
fn cpi_implied_vol_uses_the_original_premium_for_bounds_and_time_value() {
    type D = Dual2<1>;
    let m = date(2026, 1, 1);
    let c = D::from_value;
    let (a, b) = (1.3_f64, 0.2_f64);
    let floor = a - b;
    // 116-digit inversion of the binary inputs. A price one step above
    // displayed intrinsic still has 5 * 2^-54 of time value on either side.
    let shifted = CpiVolType::DisplacedBlack { shift: 0.03125 };
    for (f, k, call) in [(a, b, true), (b, a, false)] {
        for (model, p, v, dv) in [
            (
                CpiVolType::Bachelier,
                floor.next_up(),
                0.144_776_617_850_596,
                8.602481323655746e12,
            ),
            (
                shifted,
                floor.next_up(),
                0.23087499888416178,
                1.377796781528677e13,
            ),
            (
                shifted,
                (a + 0.03125).next_down(),
                16.2756460236241,
                1.0910010061508956e15,
            ),
            (
                CpiVolType::DisplacedBlack { shift: 0.1 },
                (a + 0.1).next_down(),
                16.426750206515536,
                1.7299192694751645e15,
            ),
        ] {
            let iv = model
                .implied_vol_ift(m, k - 1., c(f), c(k), 1., D::variable(p, 0), call)
                .unwrap();
            near(iv.val / v, 1., 1e-12);
            near(iv.d1[0] / dv, 1., 1e-11);
            let invert = |price| model.implied_vol_ift(m, k - 1., f, k, 1., price, call);
            assert!(matches!(
                invert(floor.next_down()),
                Err(CpiVolSurfaceError::PriceOutOfBounds { .. })
            ));
            assert_eq!(invert(floor).unwrap(), 0.);
        }
    }
}

fn strip_cash<T: Real>(
    forward: T,
    discount: T,
    price: T,
    call: bool,
) -> Result<T, CpiVolSurfaceError> {
    let m = date(2026, 1, 1);
    let term = t(m, forward, discount);
    let market = CpiPremiumSurface::new(
        basis(date(2025, 1, 1)),
        vec![CpiPremiumSlice {
            term,
            quotes: vec![quote(0., call, price)],
        }],
        CpiPremiumWings::Bounded,
    )?;
    let surface = CpiCapFloorTermVolSurface::from_premium_surface(
        &market,
        &[(m, [0.])],
        CpiVolType::black(),
        Default::default(),
    )?;
    surface.volatility(m, forward, T::zero())
}

#[test]
fn cpi_strip_keeps_the_discounted_premium_and_its_vega() {
    type D = Dual2<1>;
    let c = D::from_f64;
    // Solve the original cash equation at 116 decimal digits. The ATM
    // premium is D * erf(sigma / sqrt(8)), before rounding to binary64.
    for (f, df, cap, p, v, dv, d2v) in [
        (
            1.,
            0.75,
            true,
            0.75_f64.next_down(),
            16.51616740643022,
            2.1507517569052485e15,
            1.909984564614944e31,
        ),
        (
            0.3,
            0.69,
            true,
            (0.3_f64 * 0.69).next_down(),
            16.83427671563964,
            1.6117067152244602e16,
            1.093138387390333e33,
        ),
        (
            0.9,
            0.6,
            false,
            ((1. - 0.9_f64) * 0.6).next_up(),
            0.013673651293709628,
            3.4391002666894684e13,
            -5.135604938723678e30,
        ),
    ] {
        let iv = strip_cash(c(f), c(df), D::variable(p, 0), cap).unwrap();
        near(iv.val / v, 1., 1e-12);
        near(iv.d1[0] / dv, 1., 1e-11);
        near(iv.d2[0][0] / d2v, 1., 1e-10);
    }
}

#[test]
fn cpi_strip_rejects_the_original_cap_and_rolls_back_earlier_solves() {
    use ql_ad::{TapeScope, TapeVar};
    let _guard = TapeScope::guard();
    let c = TapeVar::from_f64;
    let [p, f, df] = TapeScope::with_active(|t| [0.01, 0.975, 0.9].map(|x| t.input(x)));
    let m = date(2026, 1, 1);
    let n = date(2027, 1, 1);
    for cash in [df, c(df.val().next_up())] {
        let market = CpiPremiumSurface::new(
            basis(date(2025, 1, 1)),
            vec![
                CpiPremiumSlice {
                    term: t(m, f, df),
                    quotes: vec![quote(0., true, p)],
                },
                CpiPremiumSlice {
                    term: t(n, f, df),
                    quotes: vec![quote(0., false, cash)],
                },
            ],
            CpiPremiumWings::Bounded,
        )
        .unwrap();
        let state = || TapeScope::with_active(|t| (t.len(), t.mark()));
        TapeScope::set_mark();
        let before = state();
        let result = CpiCapFloorTermVolSurface::from_premium_surface(
            &market,
            &[(m, [0.]), (n, [0.])],
            CpiVolType::black(),
            Default::default(),
        );
        assert!(
            matches!(result,Err(CpiVolSurfaceError::PriceOutOfBounds{maturity,..}) if maturity==n)
        );
        assert_eq!(state(), before);
    }
}

#[test]
fn quoted_itm_premium_preserves_the_complement_before_normalization() {
    let m = date(2026, 1, 1);
    let term = t(m, 0.3, 1.);
    let p = 0.7_f64.next_up();
    let market = CpiPremiumSurface::new(
        basis(date(2025, 1, 1)),
        vec![CpiPremiumSlice {
            term,
            quotes: vec![quote(0., false, p)],
        }],
        CpiPremiumWings::Bounded,
    )
    .unwrap();
    let paid = market.unit_premiums(term, 0.).unwrap();
    assert_eq!(paid.floor, p);
    // p + 0.3 - 1 for the exact binary inputs.
    assert_eq!(paid.cap, 2_f64.powi(-54));
}

#[test]
fn cpi_equal_gross_strikes_retain_the_cap_quote_in_an_overlap() {
    type D = Dual2<2>;
    let c = D::from_f64;
    let m = date(2026, 1, 1);
    let term = t(m, c(1.02), c(0.96));
    let quotes = vec![
        quote(0.02, true, D::variable(0.01, 0)),
        quote(0.02, false, D::variable(0.01, 1)),
    ];
    let market = CpiPremiumSurface::new(
        basis(date(2025, 1, 1)),
        vec![CpiPremiumSlice { term, quotes }],
        CpiPremiumWings::Bounded,
    )
    .unwrap();
    // log1p(0.02) and log(1.02) can differ even at a contractual ATM tie.
    let p = market.unit_premiums(term, c(0.02)).unwrap();
    assert_eq!(p.cap.d1, [1., 0.]);
    assert_eq!(p.floor.d1, [1., 0.]);
    let s = CpiCapFloorTermVolSurface::from_premium_surface(
        &market,
        &[(m, [0.02])],
        CpiVolType::black(),
        Default::default(),
    )
    .unwrap();
    let v = s.slice_quotes(m).unwrap()[0].1;
    assert!(v.d1[0] > 0.);
    assert_eq!(v.d1[1], 0.);
}
