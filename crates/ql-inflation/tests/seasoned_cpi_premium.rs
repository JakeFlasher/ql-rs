use ql_ad::{Dual2, Real};
use ql_curves::{CashflowDiscount, FlatForwardCurve, SwapValuationDates, YieldTermStructure};
use ql_inflation::*;
use ql_time::{Date, DayCounter};
fn d(y: i32, m: u8, n: u8) -> Date {
    Date::from_ymd(y, m, n).unwrap()
}
fn ix() -> MonthlyCpiIndex {
    MonthlyCpiIndex::new("CPI", 1).unwrap()
}
fn near(a: f64, b: f64, e: f64) {
    assert!(
        (a - b).abs() <= e,
        "{a:.17e} vs {b:.17e}, abs tolerance {e:.3e}"
    );
}
fn options() -> CpiScaleOptions {
    CpiScaleOptions {
        max_scale: 4.,
        absolute_pv_tolerance: 2e-7,
        max_evaluations: 128,
    }
}
fn terms<T: Real>(k: T, b: T, cap: bool) -> DatedCpiOptionTerms<T> {
    DatedCpiOptionTerms {
        start: d(2022, 6, 16),
        maturity: d(2025, 6, 16),
        payment: d(2025, 6, 23),
        accrual_clock: DayCounter::Act365Fixed,
        lag_months: 2,
        interpolation: CpiInterpolation::Linear,
        base: CpiOptionBase::Explicit(b),
        annual_strike: k,
        notional: T::from_f64(2.5e6),
        is_cap: cap,
    }
}
fn trade<T: Real>(k: T, b: T, c: bool) -> DatedCpiOption<T> {
    DatedCpiOption::new(ix(), terms(k, b, c)).unwrap()
}
fn q<T: Real>(f: T, s: T) -> CpiMonthQuote<T> {
    CpiMonthQuote {
        forward: f,
        deviation: CpiMonthDeviation::Black(s),
    }
}
fn n<T: Real>(f: T, s: T) -> CpiMonthQuote<T> {
    CpiMonthQuote {
        forward: f,
        deviation: CpiMonthDeviation::Normal(s),
    }
}
const DC: DayCounter = DayCounter::Act360;

#[test]
fn original_cash_inverts_the_interpolated_cpi_law_with_and_without_its_first_print() {
    // Conditional Black formula integrated against the other independent normal,
    // from linked current QuantLib, in original 2.5 million notional PV units.
    for (fixed, cap, k, rho, pv) in [
        (false, true, 0.01, -0.4, 277905.4695133076),
        (false, false, 0.03, -0.4, 152110.7751775629),
        (false, false, 0.01, 0.65, 152888.1226749259),
        (true, false, 0.03, -0.4, 144024.2198912702),
        (true, false, 0.01, 0.65, 78540.7028170658),
        (true, false, 0.05, 0.65, 234778.0671150785),
    ] {
        let asof = if fixed {
            d(2025, 5, 15)
        } else {
            d(2025, 4, 15)
        };
        let h = MonthlyCpiHistory::try_new(
            &ix(),
            if fixed {
                vec![(d(2025, 4, 1), 205.3)]
            } else {
                vec![]
            },
        )
        .unwrap();
        let c = FlatForwardCurve::new(asof, 0.036);
        let t = trade(k, 190., cap);
        let mut reads = vec![];
        let fit = fit_seasoned_cpi_scale(
            &t,
            pv,
            &h,
            asof,
            SwapValuationDates::at(asof),
            &c,
            &DC,
            rho,
            |dt| {
                reads.push(dt);
                if dt == d(2025, 4, 1) {
                    assert!(!fixed);
                    Ok(q(198.5, 0.12))
                } else {
                    assert_eq!(dt, d(2025, 5, 1));
                    Ok(q(222.8, 0.25))
                }
            },
            options(),
        )
        .unwrap();
        let CpiScaleFit::Identified { scale, repriced_pv } = fit else {
            panic!("expected a live implied scale")
        };
        near(scale, 1.3, 1e-10);
        near(repriced_pv, pv, options().absolute_pv_tolerance);
        assert_eq!(reads.len(), if fixed { 1 } else { 2 });
    }
}

#[test]
fn inverse_preserves_target_forward_funding_and_mixed_risk_not_just_fitted_cash() {
    type J = Dual2<3>;
    let at = d(2025, 5, 15);
    let h = MonthlyCpiHistory::try_new(&ix(), vec![(d(2025, 4, 1), 205.3)]).unwrap();
    let x = J::variable(0., 0);
    let y = J::variable(0., 1);
    let z = J::variable(0., 2);
    let prem = J::from_value(144024.2198912702) + 10000. * x;
    let f = J::from_value(222.8) + 3. * y;
    let b = J::from_value(190.) + 0.3 * z;
    let c = FlatForwardCurve::new(at, J::from_value(0.036) + 0.01 * z);
    let t = trade(J::from_value(0.03), b, false);
    let s = J::from_value(0.25) + 0.012 * y;
    let CpiScaleFit::Identified { scale, repriced_pv } = fit_seasoned_cpi_scale(
        &t,
        prem,
        &h,
        at,
        SwapValuationDates::at(at),
        &c,
        &DC,
        J::from_value(-0.4),
        |m| {
            assert_eq!(m, d(2025, 5, 1));
            Ok(q(f, s))
        },
        options(),
    )
    .unwrap() else {
        panic!()
    };
    // First month known => a single shifted strike on May CPI, an independent exact inverse.
    let df = CashflowDiscount::new(&c, &DC, at)
        .unwrap()
        .at(t.payment())
        .unwrap();
    let strike = (t.annual_strike().ln_1p() * t.years()).exp() * b * 2. - 205.3;
    let input = prem * b * 2. / (df * t.notional());
    let expected = ql_vol::implied_black_vol(f, strike, J::one(), input, false).unwrap() / s;
    near(scale.val, expected.val, 8e-13);
    for i in 0..3 {
        near(scale.d1[i], expected.d1[i], 2e-12);
        near(repriced_pv.d1[i], prem.d1[i], 1e-8);
        for j in 0..3 {
            near(scale.d2[i][j], expected.d2[i][j], 8e-12);
            near(repriced_pv.d2[i][j], prem.d2[i][j], 1e-8);
        }
    }
}

#[test]
fn nested_seasoned_scale_risk_matches_the_inverse_atm_black_premium() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let c = J::from_f64;
    let at = d(2025, 5, 15);
    let h = MonthlyCpiHistory::try_new(&ix(), vec![(d(2025, 4, 1), 100.)]).unwrap();
    let mut contract = terms(c(0.), c(100.), true);
    contract.notional = c(2.);
    let trade = DatedCpiOption::new(ix(), contract).unwrap();
    // April has fixed at the strike. May carries half the face, so premium = erf(s / √8).
    let s = 0.325;
    let vega = Real::norm_pdf(0.5 * s);
    let premium = J::variable(Dual2::variable(Real::erf(s / 8_f64.sqrt()), 0));
    let CpiScaleFit::Identified { scale, repriced_pv } = fit_seasoned_cpi_scale(
        &trade,
        premium,
        &h,
        at,
        SwapValuationDates::at(at),
        &FlatForwardCurve::new(at, c(0.)),
        &DC,
        c(0.),
        |_| Ok(q(c(100.), c(0.25))),
        options(),
    )
    .unwrap() else {
        panic!("expected an interior scale");
    };
    near(scale.val(), 1.3, 1e-12);
    near(scale.dv.d2[0][0] * vega.powi(3), 1. + s * s / 2., 1e-11);
    near(repriced_pv.dv.val, 1., 1e-12);
    near(repriced_pv.dv.d1[0], 0., 1e-12);
    near(repriced_pv.dv.d2[0][0], 0., 1e-12);
}

#[test]
fn nested_seasoned_scale_risk_includes_the_shifted_black_third_derivative() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let c = J::from_f64;
    let at = d(2025, 5, 15);
    let h = MonthlyCpiHistory::try_new(&ix(), vec![(d(2025, 4, 1), 205.3)]).unwrap();
    let t = trade(c(0.03), c(190.), false);
    let premium = J::variable(Dual2::variable(144024.2198912702 / 1e4, 0)) * 1e4;
    let CpiScaleFit::Identified { scale, repriced_pv } = fit_seasoned_cpi_scale(
        &t,
        premium,
        &h,
        at,
        SwapValuationDates::at(at),
        &FlatForwardCurve::new(at, c(0.036)),
        &DC,
        c(-0.4),
        |_| Ok(q(c(222.8), c(0.25))),
        options(),
    )
    .unwrap() else {
        panic!("expected an interior scale");
    };
    // The April print shifts the strike on May. Differentiate the inverse
    // Black price with respect to a 10,000 cash bump, with s = 0.25 * scale.
    let s = 0.25 * 1.3;
    let strike = 380. * 1.03_f64.powf(t.years()) - 205.3;
    let d1 = (222.8 / strike).ln() / s + 0.5 * s;
    let d2 = d1 - s;
    let vega = 2.5e6 / 380. * (-0.036_f64 * 39. / 360.).exp() * 222.8 * Real::norm_pdf(d1);
    let shape = 2. * (d1 * d2).powi(2) + d1 * d1 + d2 * d2 + d1 * d2;
    near(
        scale.dv.d2[0][0],
        (1e4 / vega).powi(3) * shape / (0.25 * s * s),
        1e-14,
    );
    near(repriced_pv.dv.d2[0][0], 0., 1e-10);
}

#[test]
fn opposed_lognormal_components_have_a_positive_intrinsic_plateau() {
    let at = d(2025, 4, 15);
    let h = MonthlyCpiHistory::empty(&ix());
    let c = FlatForwardCurve::new(at, 0.);
    let mut tt = terms(0., 100., false);
    tt.notional = 1.;
    let y = tt
        .accrual_clock
        .year_fraction(tt.start, tt.maturity, None, None);
    tt.annual_strike = (0.9f64.ln() / y).exp_m1();
    let p = DatedCpiOption::new(ix(), tt).unwrap();
    let fit = |v, r: f64, max_scale| {
        fit_seasoned_cpi_scale(
            &p,
            v,
            &h,
            at,
            SwapValuationDates::at(at),
            &c,
            &DC,
            r,
            |_| Ok(q(100., 1.)),
            CpiScaleOptions {
                max_scale,
                ..options()
            },
        )
    };
    // Average = 100 exp(-s²/2) cosh(s Z): the floor at 90 is worthless
    // for a whole positive scale interval, not merely at s=0.
    let expected = (-2. * 0.9f64.ln()).sqrt();
    let CpiScaleFit::Unidentified {
        lower,
        upper,
        repriced_pv,
    } = fit(0., -1., 2.).unwrap()
    else {
        panic!()
    };
    assert_eq!((lower, repriced_pv), (0., 0.));
    near(upper, expected, 8e-15);
    assert!(matches!(
        fit(0., 0.3, 2.).unwrap(),
        CpiScaleFit::Boundary { scale: 0., .. }
    ));
    assert!(matches!(
        fit(0.001, -1., 0.2),
        Err(SeasonedCpiError::OutsideRange)
    ));
    assert!(matches!(
        fit(0.95, -1., 2.),
        Err(SeasonedCpiError::Unattainable)
    ));
}

#[test]
fn settled_missing_published_and_a_constant_normal_basket_do_not_invent_implied_volatility() {
    let ix = ix();
    let h = MonthlyCpiHistory::empty(&ix);
    let at = d(2025, 4, 15);
    let c = FlatForwardCurve::new(at, 0.);
    let mut ts = terms(0., 190., true);
    ts.notional = 1.;
    let t = DatedCpiOption::new(ix.clone(), ts.clone()).unwrap();
    let fit =
        |tr: &DatedCpiOption<f64>,
         target,
         when,
         correlation,
         shape: fn(Date) -> std::result::Result<CpiMonthQuote<f64>, DatedCpiOptionError>| {
            fit_seasoned_cpi_scale(
                tr,
                target,
                &h,
                when,
                SwapValuationDates::at(when),
                &c,
                &DC,
                correlation,
                shape,
                options(),
            )
        };
    let empty = |_| panic!("no forecast expected");
    assert!(matches!(
        fit(&t, 0., ts.payment, 0., empty).unwrap(),
        CpiScaleFit::Unidentified { upper: 4., .. }
    ));
    assert!(matches!(
        fit(&t, 0., d(2025, 6, 20), 0., empty),
        Err(SeasonedCpiError::Observation(DatedCpiError::MissingFixing(
            _
        )))
    ));
    let mut start = ts.clone();
    start.start = d(2025, 4, 15);
    start.lag_months = 0;
    start.base = CpiOptionBase::KnownStart;
    start.payment = d(2025, 8, 2);
    let undecided = DatedCpiOption::new(ix.clone(), start).unwrap();
    assert!(matches!(
        fit(&undecided, 0., at, 0., empty),
        Err(SeasonedCpiError::Trade(DatedCpiOptionError::UnknownBase))
    ));
    let shape = |_| Ok(n(190., 12.));
    assert!(matches!(
        fit(&t, 0., at, -1., shape).unwrap(),
        CpiScaleFit::Unidentified { upper: 4., .. }
    ));
    assert!(matches!(
        fit(&t, 0.01, at, -1., shape),
        Err(SeasonedCpiError::Unattainable)
    ));
    // A positive Normal variance gives a unique interior fit even at zero market rate.
    let target = t
        .price(&h, at, SwapValuationDates::at(at), &c, &DC, -0.3, |_| {
            Ok(n(190., 12. * 0.8))
        })
        .unwrap()
        .npv;
    let CpiScaleFit::Identified { scale, .. } = fit(&t, target, at, -0.3, shape).unwrap() else {
        panic!()
    };
    near(scale, 0.8, 3e-13);
    let small = CpiScaleOptions {
        max_evaluations: 1,
        ..options()
    };
    assert!(matches!(
        fit_seasoned_cpi_scale(
            &t,
            target,
            &h,
            at,
            SwapValuationDates::at(at),
            &c,
            &DC,
            -0.3,
            shape,
            small
        ),
        Err(SeasonedCpiError::WorkLimit)
    ));
}

fn market<T: Real>(
    basis: CpiPremiumBasis,
    mat: Date,
    pay: Date,
    curve: &FlatForwardCurve<T>,
) -> (CpiPremiumSurface<T>, CpiPremiumTerm<T>) {
    let c = T::from_f64(0.02764343956043951);
    let put = T::from_f64(0.023523759066619285);
    let years = basis
        .strike_clock
        .year_fraction(basis.start_date, mat, None, None);
    let df = CashflowDiscount::new(curve, &DC, basis.reference_date)
        .unwrap()
        .at(pay)
        .unwrap();
    let f = (T::from_f64(0.03).ln_1p() * years).exp() + (c - put) / df;
    let term = CpiPremiumTerm {
        maturity: mat,
        payment: pay,
        forward_ratio: f,
        payment_discount: df,
    };
    let vol = YoyVolModel::Black
        .implied_vol(
            f.val(),
            (0.03f64.ln_1p() * years).exp(),
            1.,
            c.val() / df.val(),
            true,
        )
        .unwrap();
    let mut quotes = vec![
        CpiPremiumQuote {
            annual_strike: 0.03,
            is_cap: true,
            premium: c,
        },
        CpiPremiumQuote {
            annual_strike: 0.03,
            is_cap: false,
            premium: put,
        },
    ];
    for k in [0.01_f64, 0.06] {
        let gross = T::from_f64((k.ln_1p() * years).exp());
        let call = k > 0.03;
        quotes.push(CpiPremiumQuote {
            annual_strike: k,
            is_cap: call,
            premium: df
                * YoyVolModel::Black
                    .unit_price(f, gross, 1., T::from_f64(vol), call)
                    .unwrap(),
        });
    }
    (
        CpiPremiumSurface::new(
            basis,
            vec![CpiPremiumSlice { term, quotes }],
            CpiPremiumWings::Bounded,
        )
        .unwrap(),
        term,
    )
}
fn basis(at: Date, start: Date) -> CpiPremiumBasis {
    CpiPremiumBasis {
        reference_date: at,
        start_date: start,
        index: ix(),
        lag_months: 2,
        interpolation: CpiInterpolation::Flat,
        strike_clock: DayCounter::Act365Fixed,
    }
}
#[test]
fn seasoned_unit_premium_needs_both_original_absolute_cpi_strike_and_base_face_multiplier() {
    let at = d(2010, 6, 1);
    let mat = d(2014, 4, 1);
    let start = d(2008, 6, 1);
    let c = FlatForwardCurve::new(at, 0.036);
    let (s, term) = market(basis(at, at), mat, mat, &c);
    let h = MonthlyCpiHistory::try_new(&ix(), vec![(d(2010, 4, 1), 222.8)]).unwrap();
    let ref_y = s.basis().strike_clock.year_fraction(at, mat, None, None);
    for mult in [1.037_f64, 0.96] {
        for call in [true, false] {
            let y = DayCounter::ActActIsda.year_fraction(start, mat, None, None);
            let k = ((0.03f64.ln_1p() * ref_y - mult.ln()) / y).exp_m1();
            let data = DatedCpiOptionTerms {
                start,
                maturity: mat,
                payment: mat,
                accrual_clock: DayCounter::ActActIsda,
                lag_months: 2,
                interpolation: CpiInterpolation::Linear,
                base: CpiOptionBase::Explicit(222.8 * mult),
                annual_strike: k,
                notional: 2.5e6,
                is_cap: call,
            };
            // Flat and linear at the month's first are literally the same observation.
            let t = DatedCpiOption::new(ix(), data.clone()).unwrap();
            let v = price_seasoned_cpi_from_pillar(
                &t,
                &s,
                mat,
                &h,
                SwapValuationDates::at(at),
                &c,
                &DC,
            )
            .unwrap();
            let quote = s.unit_premiums(term, 0.03).unwrap();
            let unit = if call { quote.cap } else { quote.floor };
            near(v, 2.5e6 / mult * unit, 4e-9);
            if mult == 1.037 && call {
                // Same absolute strike as the current linked UK market fixture: the
                // donor's 69,108.59890 before changing bases is NOT this booked PV.
                near(v, 66642.81475515793, 4e-9);
            }
            let report = d(2010, 8, 2);
            let dates = SwapValuationDates {
                npv_date: report,
                ..SwapValuationDates::at(at)
            };
            let rebased = price_seasoned_cpi_from_pillar(&t, &s, mat, &h, dates, &c, &DC).unwrap();
            near(
                rebased,
                v / c.discount_factor(DC.year_fraction(at, report, None, None)),
                3e-9,
            );
            let wrong = DatedCpiOption::new(
                ix(),
                DatedCpiOptionTerms {
                    maturity: d(2014, 4, 15),
                    ..data.clone()
                },
            )
            .unwrap();
            assert!(matches!(
                price_seasoned_cpi_from_pillar(&wrong, &s, mat, &h, dates, &c, &DC),
                Err(SeasonedCpiError::IncompatiblePillar)
            ));
            let wrong = DatedCpiOption::new(
                ix(),
                DatedCpiOptionTerms {
                    payment: d(2014, 4, 2),
                    ..data
                },
            )
            .unwrap();
            assert!(matches!(
                price_seasoned_cpi_from_pillar(&wrong, &s, mat, &h, dates, &c, &DC),
                Err(SeasonedCpiError::IncompatiblePillar)
            ));
        }
    }
}
#[test]
fn exact_transfer_keeps_base_and_reporting_discount_risk_and_rejects_a_different_snapshot() {
    type J = Dual2<2>;
    let at = d(2010, 6, 1);
    let mat = d(2014, 4, 1);
    let st = d(2008, 6, 1);
    let x = J::variable(0., 0);
    let r = J::variable(0.036, 1);
    let c = FlatForwardCurve::new(at, r);
    let (surf, term) = market(basis(at, at), mat, mat, &c);
    let h = MonthlyCpiHistory::try_new(&ix(), vec![(d(2010, 4, 1), 222.8)]).unwrap();
    let ys = DayCounter::Act365Fixed.year_fraction(at, mat, None, None);
    let yt = DayCounter::Act365Fixed.year_fraction(st, mat, None, None);
    let a = J::from_value(1.05) + x * 0.1;
    let strike = ((J::from_value(0.03).ln_1p() * ys - a.ln()) / yt).exp_m1();
    let trade = DatedCpiOption::new(
        ix(),
        DatedCpiOptionTerms {
            start: st,
            maturity: mat,
            payment: mat,
            accrual_clock: DayCounter::Act365Fixed,
            lag_months: 2,
            interpolation: CpiInterpolation::Flat,
            base: CpiOptionBase::Explicit(a * 222.8),
            annual_strike: strike,
            notional: J::from_value(2.5e6),
            is_cap: true,
        },
    )
    .unwrap();
    let report = d(2010, 10, 4);
    let dates = SwapValuationDates {
        npv_date: report,
        ..SwapValuationDates::at(at)
    };
    let v = price_seasoned_cpi_from_pillar(&trade, &surf, mat, &h, dates, &c, &DC).unwrap();
    let expected = surf.unit_premiums(term, J::from_value(0.03)).unwrap().cap * 2.5e6
        / a
        / c.discount_factor(DC.year_fraction(at, report, None, None));
    near(v.val, expected.val, 2e-8);
    for i in 0..2 {
        near(v.d1[i], expected.d1[i], 1e-8);
        for j in 0..2 {
            near(v.d2[i][j], expected.d2[i][j], 1e-8);
        }
    }
    let unrelated = FlatForwardCurve::new(at, J::from_value(0.07));
    assert!(matches!(
        price_seasoned_cpi_from_pillar(&trade, &surf, mat, &h, dates, &unrelated, &DC),
        Err(SeasonedCpiError::IncompatiblePillar)
    ));
}
#[test]
fn nested_cpi_reporting_discount_risk_cancels_when_rebased_to_today() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let c = J::from_f64;
    let at = d(2010, 6, 1);
    let end = d(2014, 4, 1);
    let report = d(2010, 10, 4);
    let quoted = FlatForwardCurve::new(at, c(0.036));
    let (surf, _) = market(basis(at, at), end, end, &quoted);
    let h = MonthlyCpiHistory::try_new(&ix(), vec![(d(2010, 4, 1), 222.8)]).unwrap();
    let option = DatedCpiOption::new(
        ix(),
        DatedCpiOptionTerms {
            start: at,
            maturity: end,
            payment: end,
            interpolation: CpiInterpolation::Flat,
            ..terms(c(0.03), c(222.8), true)
        },
    )
    .unwrap();
    let dates = SwapValuationDates {
        npv_date: report,
        ..SwapValuationDates::at(at)
    };
    let curve = FlatForwardCurve::new(at, J::variable(Dual2::variable(0.036, 0)));
    let mark = price_seasoned_cpi_from_pillar(&option, &surf, end, &h, dates, &curve, &DC).unwrap();
    let tau = DC.year_fraction(at, report, None, None);
    near(mark.dv.d2[0][0], mark.val() * tau.powi(3), 1e-10);
    let today = mark * curve.discount_factor(tau);
    near(today.val(), 2.5e6 * 0.02764343956043951, 1e-9);
    near(today.dv.d2[0][0], 0., 1e-10);
}

#[test]
fn excluded_dated_cash_is_lazy_and_published_cpi_is_not_a_stale_smile() {
    let at = d(2025, 5, 15);
    let base = d(2024, 6, 1);
    let mat = d(2025, 6, 1);
    let pay = d(2025, 6, 23);
    let c = FlatForwardCurve::new(at, 0.036);
    let (s, _) = market(
        CpiPremiumBasis {
            lag_months: 3,
            ..basis(at, base)
        },
        mat,
        pay,
        &c,
    );
    let t = DatedCpiOption::new(
        ix(),
        DatedCpiOptionTerms {
            start: base,
            maturity: mat,
            payment: pay,
            accrual_clock: DayCounter::Act365Fixed,
            lag_months: 3,
            interpolation: CpiInterpolation::Flat,
            base: CpiOptionBase::Explicit(100.),
            annual_strike: 0.,
            notional: 1000.,
            is_cap: true,
        },
    )
    .unwrap();
    let h = MonthlyCpiHistory::empty(&ix());
    let dates = SwapValuationDates {
        settlement: pay,
        npv_date: at,
        include_settlement_payments: false,
    };
    assert_eq!(
        price_seasoned_cpi_from_pillar(&t, &s, d(2027, 2, 1), &h, dates, &c, &DC).unwrap(),
        0.
    );
    assert!(matches!(
        price_seasoned_cpi_from_pillar(&t, &s, mat, &h, SwapValuationDates::at(at), &c, &DC),
        Err(SeasonedCpiError::Observation(DatedCpiError::MissingFixing(
            _
        )))
    ));
    let h = MonthlyCpiHistory::try_new(&ix(), vec![(d(2025, 3, 1), 110.)]).unwrap();
    near(
        price_seasoned_cpi_from_pillar(&t, &s, mat, &h, SwapValuationDates::at(at), &c, &DC)
            .unwrap(),
        100. * c.discount_factor(DC.year_fraction(at, pay, None, None)),
        3e-14,
    );
}

#[test]
fn the_cash_quote_can_identify_a_very_weak_but_nonzero_scale() {
    let at = d(2025, 4, 15);
    let c = FlatForwardCurve::new(at, 0.);
    let h = MonthlyCpiHistory::empty(&ix());
    let mut ts = terms(0., 100., true);
    ts.interpolation = CpiInterpolation::Flat;
    ts.notional = 1.;
    let t = DatedCpiOption::new(ix(), ts).unwrap();
    let target = t
        .price(&h, at, SwapValuationDates::at(at), &c, &DC, 0., |_| {
            Ok(q(100., 1.3e-18))
        })
        .unwrap()
        .npv;
    let bound = CpiScaleOptions {
        absolute_pv_tolerance: 1e-31,
        ..options()
    };
    let run = |p, o| {
        fit_seasoned_cpi_scale(
            &t,
            p,
            &h,
            at,
            SwapValuationDates::at(at),
            &c,
            &DC,
            0.,
            |_| Ok(q(100., 1e-18)),
            o,
        )
    };
    assert!(target > 0.);
    let CpiScaleFit::Identified { scale, repriced_pv } = run(target, bound).unwrap() else {
        panic!()
    };
    near(scale, 1.3, 2e-13);
    near(repriced_pv, target, bound.absolute_pv_tolerance);
    assert!(matches!(
        run(
            target,
            CpiScaleOptions {
                max_scale: 1.,
                ..bound
            }
        ),
        Err(SeasonedCpiError::OutsideRange)
    ));
    assert!(matches!(
        run(1., bound),
        Err(SeasonedCpiError::Unattainable)
    ));
}

#[test]
fn a_known_positive_component_can_make_a_black_floor_identically_worthless() {
    let at = d(2025, 5, 15);
    let c = FlatForwardCurve::new(at, 0.);
    let h = MonthlyCpiHistory::try_new(&ix(), vec![(d(2025, 4, 1), 400.)]).unwrap();
    let t = trade(0., 100., false);
    let fit = |pv| {
        fit_seasoned_cpi_scale(
            &t,
            pv,
            &h,
            at,
            SwapValuationDates::at(at),
            &c,
            &DC,
            f64::NAN,
            |m| {
                assert_eq!(m, d(2025, 5, 1));
                Ok(q(90., 0.2))
            },
            options(),
        )
    };
    assert!(matches!(
        fit(0.).unwrap(),
        CpiScaleFit::Unidentified {
            lower: 0.,
            upper: 4.,
            ..
        }
    ));
    assert!(matches!(fit(0.01), Err(SeasonedCpiError::Unattainable)));
}

#[test]
fn a_positive_small_gross_strike_is_not_zero_support() {
    let at = d(2025, 4, 15);
    let c = FlatForwardCurve::new(at, 0.);
    let h = MonthlyCpiHistory::empty(&ix());
    let mut ts = terms(0., 1., true);
    ts.interpolation = CpiInterpolation::Flat;
    ts.notional = 1.;
    let y = ts
        .accrual_clock
        .year_fraction(ts.start, ts.maturity, None, None);
    ts.annual_strike = (1e-20f64.ln() / y).exp_m1();
    let f = (ts.annual_strike.ln_1p() * y).exp();
    let t = DatedCpiOption::new(ix(), ts).unwrap();
    let target = t
        .price(&h, at, SwapValuationDates::at(at), &c, &DC, 0., |_| {
            Ok(q(f, 0.3 * 1.3))
        })
        .unwrap()
        .npv;
    let CpiScaleFit::Identified { scale, .. } = fit_seasoned_cpi_scale(
        &t,
        target,
        &h,
        at,
        SwapValuationDates::at(at),
        &c,
        &DC,
        0.,
        |_| Ok(q(f, 0.3)),
        CpiScaleOptions {
            absolute_pv_tolerance: 1e-31,
            ..options()
        },
    )
    .unwrap() else {
        panic!()
    };
    near(scale, 1.3, 1e-12);
}

#[test]
fn cash_remapping_keeps_finite_currency_even_if_the_base_adjusted_face_overflows() {
    let at = d(2010, 6, 1);
    let mat = d(2014, 4, 1);
    let c = FlatForwardCurve::new(at, 0.036);
    let (s, term) = market(basis(at, at), mat, mat, &c);
    let h = MonthlyCpiHistory::try_new(&ix(), vec![(d(2010, 4, 1), 222.8)]).unwrap();
    let y = DayCounter::Act365Fixed.year_fraction(at, mat, None, None);
    let k = ((0.03f64.ln_1p() * y - 0.1f64.ln()) / y).exp_m1();
    let t = DatedCpiOption::new(
        ix(),
        DatedCpiOptionTerms {
            start: at,
            maturity: mat,
            payment: mat,
            accrual_clock: DayCounter::Act365Fixed,
            lag_months: 2,
            interpolation: CpiInterpolation::Flat,
            base: CpiOptionBase::Explicit(22.28),
            annual_strike: k,
            notional: 5e307,
            is_cap: true,
        },
    )
    .unwrap();
    let v = price_seasoned_cpi_from_pillar(&t, &s, mat, &h, SwapValuationDates::at(at), &c, &DC)
        .unwrap();
    near(
        v / (s.unit_premiums(term, 0.03).unwrap().cap * 10. * 5e307),
        1.,
        2e-13,
    );
}

#[test]
fn the_two_live_month_inverse_carries_cross_vega_forward_and_correlation_lanes() {
    type J = Dual2<2>;
    let at = d(2025, 4, 15);
    let h = MonthlyCpiHistory::empty(&ix());
    let x = J::variable(0., 0);
    let y = J::variable(0., 1);
    let s = J::from_value(1.3) + 0.07 * x - 0.04 * y + 0.03 * x * y + 0.02 * x * x;
    let rho = J::from_value(-0.4) + 0.15 * y;
    let r = J::from_value(0.036) + 0.01 * x;
    let t = trade(
        J::from_value(0.025) + 0.008 * y,
        J::from_value(190.) + 3. * x,
        true,
    );
    let curve = FlatForwardCurve::new(at, r);
    let raw = |m| {
        if m == d(2025, 4, 1) {
            (
                J::from_value(198.5) + 3. * x,
                J::from_value(0.12) + 0.02 * y,
            )
        } else {
            (
                J::from_value(222.8) + 2. * y,
                J::from_value(0.25) + 0.01 * x,
            )
        }
    };
    let target = t
        .price(&h, at, SwapValuationDates::at(at), &curve, &DC, rho, |dt| {
            let (f, v) = raw(dt);
            Ok(q(f, v * s))
        })
        .unwrap()
        .npv;
    let CpiScaleFit::Identified { scale, .. } = fit_seasoned_cpi_scale(
        &t,
        target,
        &h,
        at,
        SwapValuationDates::at(at),
        &curve,
        &DC,
        rho,
        |dt| {
            let (f, v) = raw(dt);
            Ok(q(f, v))
        },
        options(),
    )
    .unwrap() else {
        panic!()
    };
    near(scale.val, s.val, 5e-12);
    for i in 0..2 {
        near(scale.d1[i], s.d1[i], 4e-11);
        for j in 0..2 {
            near(scale.d2[i][j], s.d2[i][j], 7e-10);
        }
    }
}

#[test]
fn recorded_and_forward_jets_agree_for_the_seasoned_mark_and_the_two_month_inverse() {
    use ql_ad::{TapeScope, TapeVar};
    fn marks<T: Real>([x, y, z]: [T; 3]) -> (T, T, T) {
        let at = d(2010, 6, 1);
        let end = d(2014, 4, 1);
        let report = d(2010, 10, 4);
        let curve = FlatForwardCurve::new(at, T::from_f64(0.036) + y * 0.01);
        let (surface, _) = market(basis(at, at), end, end, &curve);
        let hist = MonthlyCpiHistory::try_new(&ix(), vec![(d(2010, 4, 1), 222.8)]).unwrap();
        let data = DatedCpiOptionTerms {
            start: at,
            maturity: end,
            payment: end,
            accrual_clock: DayCounter::Act365Fixed,
            lag_months: 2,
            interpolation: CpiInterpolation::Flat,
            base: CpiOptionBase::Explicit(T::from_f64(222.8) + x * 3.),
            annual_strike: T::from_f64(0.035) + z * 0.004,
            notional: T::from_f64(2.5e6),
            is_cap: true,
        };
        let option = DatedCpiOption::new(ix(), data).unwrap();
        let dates = SwapValuationDates {
            npv_date: report,
            ..SwapValuationDates::at(at)
        };
        let mark =
            price_seasoned_cpi_from_pillar(&option, &surface, end, &hist, dates, &curve, &DC)
                .unwrap();
        // A separate quote tape may use different tangent coordinates for the same
        // scalar snapshot. Only the reporting numeraire changes the risk of this mark.
        let other = FlatForwardCurve::new(at, T::from_f64(0.036) + z * 0.02);
        let split =
            price_seasoned_cpi_from_pillar(&option, &surface, end, &hist, dates, &other, &DC)
                .unwrap();
        let tau = DC.year_fraction(at, report, None, None);
        let rebase_residual =
            split * other.discount_factor(tau) - mark * curve.discount_factor(tau);
        let different = FlatForwardCurve::new(at, T::from_f64(0.075) + y * 0.01);
        assert!(matches!(
            price_seasoned_cpi_from_pillar(&option, &surface, end, &hist, dates, &different, &DC),
            Err(SeasonedCpiError::IncompatiblePillar)
        ));

        let at = d(2025, 4, 15);
        let history = MonthlyCpiHistory::empty(&ix());
        let curve = FlatForwardCurve::new(at, T::from_f64(0.036) + y * 0.02);
        let deal = trade(T::from_f64(0.01), T::from_f64(190.) + x * 3., true);
        let target = T::from_f64(277905.4695133076) + z * 5000.;
        let CpiScaleFit::Identified { scale, .. } = fit_seasoned_cpi_scale(
            &deal,
            target,
            &history,
            at,
            SwapValuationDates::at(at),
            &curve,
            &DC,
            T::from_f64(-0.4) + z * 0.1,
            |m| {
                Ok(if m == d(2025, 4, 1) {
                    n(T::from_f64(198.5) + x * 2., T::from_f64(24.) + y * 1.5)
                } else {
                    n(T::from_f64(222.8), T::from_f64(50.))
                })
            },
            options(),
        )
        .unwrap() else {
            panic!()
        };
        (split, scale, rebase_residual)
    }
    let seed = std::array::from_fn(|i| Dual2::<3>::variable(0., i));
    let (a, b, delta) = marks(seed);
    let g = TapeScope::guard_with_hessian();
    let x: [TapeVar<f64>; 3] = TapeScope::with_active(|t| std::array::from_fn(|_| t.input(0.)));
    let (c, e, tape_delta) = marks(x);
    let t = g.stop().unwrap();
    for (out, expected, eps, cancels) in [
        (c, a, 2e-7, false),
        (e, b, 2e-10, false),
        (tape_delta, delta, 2e-7, true),
    ] {
        let (val, grad, hess) = t.value_grad_and_hessian(&out, &x);
        near(val, expected.val, eps);
        for i in 0..3 {
            if cancels {
                near(grad[i], 0., eps);
            } else {
                assert!(expected.d1[i].abs() > 1e-5);
            }
            near(grad[i], expected.d1[i], eps);
            for j in 0..3 {
                near(hess[i][j], expected.d2[i][j], eps);
                if cancels {
                    near(hess[i][j], 0., eps);
                }
            }
        }
    }
}
