use ql_ad::{Dual, Real};
use ql_curves::{FlatForwardCurve, SwapValuationDates as Dates};
use ql_inflation::{
    CpiInterpolation::{self, Flat, Linear},
    CpiMonthDeviation as Vol, CpiMonthQuote as Q, CpiOptionBase as Base, DatedCpiError,
    DatedCpiOption as OptionTrade, DatedCpiOptionError as E, DatedCpiOptionTerms as Terms,
    DatedZciis, DatedZciisTerms, MonthlyCpiHistory as History, MonthlyCpiIndex as Index, ZciisSide,
};
use ql_time::{Date, DayCounter as Dc};
fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}
fn asof() -> Date {
    d(2024, 3, 15)
}
fn near(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} vs {b} tolerance {tol}")
}
fn terms<T: Real>(
    start: Date,
    mat: Date,
    pay: Date,
    style: CpiInterpolation,
    base: Base<T>,
    strike: T,
    cap: bool,
) -> Terms<T> {
    Terms {
        start,
        maturity: mat,
        payment: pay,
        accrual_clock: Dc::Act365Fixed,
        lag_months: 3,
        interpolation: style,
        base,
        annual_strike: strike,
        notional: T::from_f64(1e6),
        is_cap: cap,
    }
}
fn published(month: Date) -> f64 {
    let (y, m, _) = month.ymd();
    let j = 12 * (y - 2022) + i32::from(m) - 1;
    100. + f64::from(j) + 0.06 * f64::from((j % 4).pow(2))
}
fn history(ix: &Index, optional: bool) -> History {
    let mut rows = (0..=24)
        .map(|i| {
            let m = d(2022 + i / 12, (1 + i % 12) as u8, 1);
            (m, published(m))
        })
        .collect::<Vec<_>>();
    if optional {
        rows.push((d(2024, 2, 27), 133.7));
    }
    rows.push((d(2024, 3, 1), 999.));
    History::try_new(ix, rows).unwrap()
}
// Contractual, unrolled reference months and interpolation weights for the 72 fixtures.
fn months(day: Date, style: CpiInterpolation) -> Vec<(Date, f64)> {
    let (a, b, w) = match day.ymd() {
        (2023, 12, 15) => (d(2023, 9, 1), d(2023, 10, 1), 14. / 31.),
        (2024, 3, 15) => (d(2023, 12, 1), d(2024, 1, 1), 14. / 31.),
        (2024, 5, 16) => (d(2024, 2, 1), d(2024, 3, 1), 15. / 31.),
        (2025, 6, 15) => (d(2025, 3, 1), d(2025, 4, 1), 14. / 30.),
        (2025, 6, 1) => (d(2025, 3, 1), d(2025, 4, 1), 0.),
        _ => unreachable!(),
    };
    if style == Flat || w == 0. {
        vec![(a, 1.)]
    } else {
        vec![(a, 1. - w), (b, w)]
    }
}
fn fwd<T: Real>(m: Date, z: T) -> T {
    (z.ln_1p() * (f64::from(m - d(2024, 1, 1)) / 365.)).exp() * 124.
}
fn independent_black<T: Real>(forward: T, strike: T, sd: T, cap: bool) -> T {
    let sign = if cap { 1. } else { -1. };
    let gap = (forward - strike) * sign;
    if strike.val() <= 0. || forward.val() == 0. || sd.val() == 0. {
        return gap.max_val(T::zero());
    }
    let z = (forward / strike).ln() / sd - sd * 0.5;
    (forward * ((z + sd) * sign).norm_cdf() - strike * (z * sign).norm_cdf()) * sign
}
#[test]
fn seventy_two_known_optional_and_future_month_books_match_replicating_cash_and_zciis() {
    type D = Dual<3>;
    let ix = Index::uk_rpi();
    let (z, r, v) = (
        D::variable(0.027, 0),
        D::variable(0.037, 1),
        D::variable(0.065, 2),
    );
    let yf = |a, b| f64::from(b - a) / 365.;
    let cv = FlatForwardCurve::new(asof(), r);
    let mut cases = 0;
    for style in [Flat, Linear] {
        for optional in [false, true] {
            let hist = history(&ix, optional);
            for (mat, pay) in [
                (d(2024, 5, 16), d(2024, 5, 16)),
                (d(2025, 6, 15), d(2025, 6, 16)),
                (d(2025, 6, 1), d(2025, 6, 2)),
            ] {
                for start in [d(2023, 12, 15), asof()] {
                    for strike in [-0.01f64, 0.021, 0.045] {
                        let base = months(start, style)
                            .into_iter()
                            .map(|(m, w)| published(m) * w)
                            .sum::<f64>();
                        let mut known = 0.;
                        let mut forward = D::zero();
                        let mut expected_months = vec![];
                        for (m, w) in months(mat, style) {
                            if m == d(2024, 2, 1) && optional {
                                known += 133.7 * w
                            } else {
                                forward += fwd(m, z) * w;
                                expected_months.push(m)
                            }
                        }
                        let gross = (strike.ln_1p() * yf(start, mat)).exp();
                        let dfs = (-r * yf(asof(), pay)).exp();
                        let mut out = [D::zero(); 2];
                        for (i, cap) in [true, false].into_iter().enumerate() {
                            let t = OptionTrade::new(
                                ix.clone(),
                                terms(
                                    start,
                                    mat,
                                    pay,
                                    style,
                                    Base::KnownStart,
                                    D::from_value(strike),
                                    cap,
                                ),
                            )
                            .unwrap();
                            let mut requested = vec![];
                            let price = t
                                .price(
                                    &hist,
                                    asof(),
                                    Dates::at(asof()),
                                    &cv,
                                    &Dc::Act365Fixed,
                                    D::one(),
                                    |m| {
                                        requested.push(m);
                                        Ok(Q {
                                            forward: fwd(m, z),
                                            deviation: Vol::Black(v),
                                        })
                                    },
                                )
                                .unwrap();
                            assert_eq!(requested, expected_months);
                            let pr = price.projection.unwrap();
                            near(pr.base.val, base, 3e-14);
                            near(pr.forward_cpi.val, (forward + known).val, 5e-14);
                            near(pr.gross_strike.val, gross, 2e-15);
                            // All unknown monthly log shocks coincide here, so the *unknown*
                            // weighted sum is one Black forward, not the sum of month options.
                            let truth =
                                dfs * independent_black(
                                    forward,
                                    D::from_value(base * gross - known),
                                    v,
                                    cap,
                                ) * (1e6 / base);
                            near(price.npv.val, truth.val, 2e-8);
                            for lane in 0..3 {
                                near(price.npv.d[lane], truth.d[lane], 3e-7)
                            }
                            out[i] = price.npv;
                        }
                        let swap = DatedZciis::resolve(
                            ix.clone(),
                            DatedZciisTerms {
                                side: ZciisSide::PayFixed,
                                notional: 1e6,
                                start,
                                maturity: mat,
                                fixed_payment: pay,
                                inflation_payment: pay,
                                day_counter: Dc::Act365Fixed,
                                observation_lag_months: 3,
                                interpolation: style,
                            },
                        )
                        .unwrap();
                        let par = swap
                            .price(
                                asof(),
                                &hist,
                                &cv,
                                &Dc::Act365Fixed,
                                Dates::at(asof()),
                                D::from_value(strike),
                                |m| Ok::<D, ql_inflation::DatedZciisError>(fwd(m, z)),
                            )
                            .unwrap()
                            .npv;
                        let err = out[0] - out[1] - par;
                        near(err.val, 0., 1e-7);
                        for x in err.d {
                            near(x, 0., 3e-7)
                        }
                        cases += 1;
                    }
                }
            }
        }
    }
    assert_eq!(cases, 72)
}
fn two<T: Real>(cap: bool, base: T, k: T) -> OptionTrade<T> {
    OptionTrade::new(
        Index::uk_rpi(),
        terms(
            d(2023, 12, 15),
            d(2025, 6, 16),
            d(2025, 6, 17),
            Linear,
            Base::Explicit(base),
            k,
            cap,
        ),
    )
    .unwrap()
}
#[test]
fn two_projected_months_in_payment_measure_match_rotated_gaussian_integration_and_revaluation_risk()
{
    let h = History::empty(&Index::uk_rpi());
    let cv = FlatForwardCurve::new(asof(), 0.037);
    for (rho, black, normal) in [
        (-1., 18602.97919339003, 4621.117059397781),
        (-0.47, 47650.16733301365, 27902.698084613724),
        (0.66, 82562.41007364992, 52033.337321299805),
        (1., 90741.3682267202, 57528.23249850231),
    ] {
        for (is_black, expected) in [(true, black), (false, normal)] {
            let v = two(true, 120., 0.025)
                .price(
                    &h,
                    asof(),
                    Dates::at(asof()),
                    &cv,
                    &Dc::Act365Fixed,
                    rho,
                    |m| {
                        let (f, b, n) = if m == d(2025, 3, 1) {
                            (129., 0.19, 17.)
                        } else {
                            assert_eq!(m, d(2025, 4, 1));
                            (117., 0.31, 23.)
                        };
                        Ok(Q {
                            forward: f,
                            deviation: if is_black {
                                Vol::Black(b)
                            } else {
                                Vol::Normal(n)
                            },
                        })
                    },
                )
                .unwrap();
            near(v.npv, expected, 3e-7);
        }
    }
    // Independent two-factor control rotates to common and difference normals,
    // finds the conditional exercise threshold of *both* positive CPI terms,
    // then integrates their truncated moments. Greeks are five-point bumps.
    type D = Dual<6>;
    let curve = FlatForwardCurve::new(asof(), D::variable(0.037, 5));
    let v = two(true, D::variable(120., 4), D::variable(0.025, 3))
        .price(
            &h,
            asof(),
            Dates::at(asof()),
            &curve,
            &Dc::Act365Fixed,
            D::variable(-0.47, 2),
            |m| {
                let (f, vol) = if m == d(2025, 3, 1) {
                    (D::variable(129., 0), D::from_value(0.19))
                } else {
                    (D::from_value(117.), D::variable(0.31, 1))
                };
                Ok(Q {
                    forward: f,
                    deviation: Vol::Black(vol),
                })
            },
        )
        .unwrap()
        .npv;
    for (x, y) in v.d.into_iter().zip([
        1766.62002973353,
        140949.114610036,
        40672.2383670058,
        -616166.303739192,
        -3896.22283329663,
        -59921.7172766657,
    ]) {
        near(x, y, 6e-5)
    }
}
#[test]
fn known_cash_waits_for_rolled_payment_and_valuation_uses_actual_discount_clock() {
    let ix = Index::uk_rpi();
    let h = History::try_new(&ix, vec![(d(2024, 12, 1), 144.4), (d(2025, 1, 1), 144.4)]).unwrap();
    let (mat, pay, today, npv_date) = (
        d(2025, 3, 15),
        d(2025, 3, 17),
        d(2025, 3, 16),
        d(2025, 3, 14),
    );
    let base = 123.74774194;
    let t = OptionTrade::new(
        ix.clone(),
        terms(asof(), mat, pay, Linear, Base::Explicit(base), 0.005, true),
    )
    .unwrap();
    let yc = FlatForwardCurve::new(d(2025, 1, 20), 0.047);
    let mut dates = Dates {
        settlement: today,
        npv_date,
        include_settlement_payments: false,
    };
    let rate = 144.4 / base - 1.005;
    let p = t
        .price(&h, today, dates, &yc, &Dc::Act360, f64::NAN, |_| {
            panic!("known CPI")
        })
        .unwrap();
    near(p.npv, 1e6 * rate * (-0.047f64 * 3. / 360.).exp(), 2e-9);
    dates.settlement = pay;
    let empty = History::empty(&Index::us_cpi());
    let paid = t
        .price(&empty, today, dates, &yc, &Dc::Act360, f64::NAN, |_| {
            panic!("detached")
        })
        .unwrap();
    assert!(paid.projection.is_none());
    assert_eq!(paid.npv, 0.);
    dates.include_settlement_payments = true;
    near(
        t.price(&h, today, dates, &yc, &Dc::Act360, f64::NAN, |_| {
            panic!("known CPI")
        })
        .unwrap()
        .npv,
        p.npv,
        0.,
    );
    let missing = History::empty(&ix);
    assert!(matches!(
        t.price(&missing, today, dates, &yc, &Dc::Act360, 0., |_| panic!(
            "required print cannot be forecast"
        )),
        Err(E::Cpi(DatedCpiError::MissingFixing(_)))
    ));
}
#[test]
fn positive_projection_mixed_units_optional_base_and_null_deviation() {
    let ix = Index::uk_rpi();
    let h = History::empty(&ix);
    let cv = FlatForwardCurve::new(asof(), 0.);
    let t = two(true, 120., 0.03);
    let p = |rho, a, b| {
        t.price(
            &h,
            asof(),
            Dates::at(asof()),
            &cv,
            &Dc::Act365Fixed,
            rho,
            |m| {
                let (f, dev) = if m == d(2025, 3, 1) {
                    (129., a)
                } else {
                    (117., b)
                };
                Ok(Q {
                    forward: f,
                    deviation: dev,
                })
            },
        )
    };
    assert!(matches!(
        p(0.5, Vol::Normal(20.), Vol::Black(0.2)),
        Err(E::MixedVolatility)
    ));
    for q in [Vol::Black(-0.1), Vol::Normal(f64::NAN)] {
        assert!(p(0., q, Vol::Black(0.2)).is_err())
    }
    assert!(p(1.1, Vol::Black(0.2), Vol::Black(0.2)).is_err());
    let x = p(f64::NAN, Vol::Normal(0.), Vol::Black(0.2)).unwrap();
    let strk = x.projection.unwrap().gross_strike;
    near(
        x.npv,
        independent_black(117. * 0.5, 120. * strk - 129. * 0.5, 0.2, true) * 1e6 / 120.,
        2e-9,
    );
    let later = OptionTrade::new(
        ix,
        terms(
            d(2024, 8, 15),
            d(2025, 4, 15),
            d(2025, 4, 15),
            Flat,
            Base::KnownStart,
            0.02,
            true,
        ),
    )
    .unwrap();
    assert!(matches!(
        later.price(
            &h,
            asof(),
            Dates::at(asof()),
            &cv,
            &Dc::Act365Fixed,
            0.,
            |_| panic!("random denominator unknown")
        ),
        Err(E::UnknownBase)
    ));
}

#[test]
fn near_unit_growth_and_a_single_log_shock_preserve_tiny_option_cash_and_delta() {
    use ql_ad::Dual2;
    type D = Dual2<1>;
    let ix = Index::uk_rpi();
    let hist = History::empty(&ix);
    let cv = FlatForwardCurve::new(asof(), D::zero());
    let sigma = 1e-18;
    for style in [Flat, Linear] {
        let t = OptionTrade::new(
            ix.clone(),
            terms(
                asof(),
                d(2025, 6, 16),
                d(2025, 6, 17),
                style,
                Base::Explicit(D::from_value(100.)),
                D::zero(),
                true,
            ),
        )
        .unwrap();
        let v = t
            .price(
                &hist,
                asof(),
                Dates::at(asof()),
                &cv,
                &Dc::Act365Fixed,
                D::one(),
                |_| {
                    Ok(Q {
                        forward: D::variable(100., 0),
                        deviation: Vol::Black(D::from_value(sigma)),
                    })
                },
            )
            .unwrap()
            .npv;
        // One forward CPI shock (also exactly the law with identical common
        // log deviations and correlation one). Delta is NOT zero at tiny sd.
        let phi = 1. / std::f64::consts::TAU.sqrt();
        near(v.val / (1e6 * sigma), phi, 1e-15);
        near(v.d1[0], 5000., 2e-12);
        near(v.d2[0][0] * sigma / 100., phi, 1e-15);
    }
    let known = History::try_new(&ix, vec![(d(2024, 12, 1), 100.)]).unwrap();
    let t = OptionTrade::new(
        ix.clone(),
        terms(
            asof(),
            d(2025, 3, 15),
            d(2025, 3, 17),
            Flat,
            Base::Explicit(100.),
            -1e-20,
            true,
        ),
    )
    .unwrap();
    let pv = t
        .price(
            &known,
            d(2025, 3, 16),
            Dates::at(d(2025, 3, 16)),
            &FlatForwardCurve::new(asof(), 0.),
            &Dc::Act365Fixed,
            f64::NAN,
            |_| panic!("known level"),
        )
        .unwrap()
        .npv;
    near(pv, 1e-14, 1e-29);
    let mat = d(2224, 3, 16);
    let t = OptionTrade::new(
        ix,
        terms(asof(), mat, mat, Flat, Base::Explicit(100.), -0.99, true),
    )
    .unwrap();
    assert!(matches!(
        t.price(
            &hist,
            asof(),
            Dates::at(asof()),
            &FlatForwardCurve::new(asof(), 0.),
            &Dc::Act365Fixed,
            0.,
            |_| panic!("unrepresentable strike")
        ),
        Err(E::InvalidTerms)
    ));
}
