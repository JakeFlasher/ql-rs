use ql_ad::{Dual2, Real};
use ql_curves::{CashflowDiscount, FlatForwardCurve, SwapValuationDates};
use ql_inflation::*;
use ql_time::{Date, DayCounter};
fn d(y: i32, m: u8, n: u8) -> Date {
    Date::from_ymd(y, m, n).unwrap()
}
fn at() -> Date {
    d(2025, 1, 16)
}
const DC: DayCounter = DayCounter::Act365Fixed;
fn ix() -> MonthlyCpiIndex {
    MonthlyCpiIndex::eu_hicp()
}
fn tpl<T: Real>(weights: &[f64]) -> DatedYoyCapFloor<T> {
    let rows = weights
        .iter()
        .enumerate()
        .map(|(i, &weight)| {
            let start = d(2025 + i as i32, 1, 16);
            let end = d(2026 + i as i32, 1, 16);
            let obs = YoyObservation::resolve(end, 3, CpiInterpolation::Flat).unwrap();
            DatedYoyOptionlet {
                payment_date: Date(end.days() + 2),
                accrual_start: start,
                accrual_end: end,
                accrual_fraction: 1.,
                observation: obs,
                vol_observation_date: obs.first_month(),
                notional: weight,
                gearing: T::one(),
                spread: T::zero(),
                strikes: DatedYoyStrike::Cap(T::zero()),
            }
        })
        .collect();
    DatedYoyCapFloor::from_optionlets(YoySwapIndex::Quoted(ix()), CpiInterpolation::Flat, rows)
        .unwrap()
}
fn q<T: Real>(strike: f64, is_cap: bool, pv: T) -> DatedYoyPremium<T> {
    DatedYoyPremium { strike, is_cap, pv }
}
fn fit<T: Real>(
    rows: &[DatedYoyQuoteSlice<'_, T>],
    model: YoyVolModel<T>,
    support: YoyRateSupport,
    tol: f64,
) -> Result<DatedYoyCalibration<T>, DatedYoyCalibrationError> {
    calibrate_dated_yoy(
        rows,
        at(),
        YoyHistory::Quoted(&MonthlyYoyHistory::empty(&ix())),
        &FlatForwardCurve::new(at(), T::zero()),
        &DC,
        SwapValuationDates::at(at()),
        model,
        at(),
        &DC,
        DatedYoyCalibrationOptions {
            support,
            pv_tolerance: tol,
        },
    )
}
fn single(
    quotes: &[DatedYoyPremium],
    selected: Option<f64>,
    support: YoyRateSupport,
) -> Result<DatedYoyCalibration, DatedYoyCalibrationError> {
    let t = tpl(&[1.]);
    fit(
        &[DatedYoyQuoteSlice {
            trade: &t,
            quotes,
            selected_forward: selected,
        }],
        YoyVolModel::Bachelier,
        support,
        1e-14,
    )
}
fn band(x: DatedYoyCalibration) -> YoyForwardBand {
    let DatedYoyCalibration::Unresolved {
        conditional_band,
        reason: YoyIdentificationLimit::Ambiguous,
        ..
    } = x
    else {
        panic!("expected a terminal ambiguous band")
    };
    conditional_band
}
fn near(a: f64, b: f64, e: f64) {
    assert!((a - b).abs() <= e, "{a:.17e} vs {b:.17e}, {e:e}");
}

#[test]
fn individually_valid_terms_can_imply_an_impossible_increment_even_after_all_original_sides_fit() {
    let ks = [0., 0.01, 0.02];
    let calls = [[0.030, 0.024, 0.021], [0.055, 0.048, 0.041]];
    let trades = [tpl(&[1.]), tpl(&[1., 1.])];
    let quotes: Vec<Vec<_>> = calls
        .iter()
        .enumerate()
        .map(|(j, c)| {
            let mut v = vec![];
            for (i, &k) in ks.iter().enumerate() {
                v.push(q(k, true, c[i]));
                v.push(q(k, false, c[i] - (j + 1) as f64 * (0.02 - k)));
            }
            v
        })
        .collect();
    let rows: Vec<_> = trades
        .iter()
        .zip(&quotes)
        .map(|(trade, quotes)| DatedYoyQuoteSlice {
            trade,
            quotes,
            selected_forward: None,
        })
        .collect();
    assert!(matches!(
        fit(
            &rows[..1],
            YoyVolModel::Bachelier,
            YoyRateSupport::Unbounded,
            1e-12
        )
        .unwrap(),
        DatedYoyCalibration::Fitted(_)
    ));
    // Marginal call is [.025,.024,.020], butterfly = -.003, although cumulative
    // calls increase everywhere and BOTH complete term smiles are convex.
    assert!(matches!(
        fit(
            &rows,
            YoyVolModel::Bachelier,
            YoyRateSupport::Unbounded,
            1e-10
        ),
        Err(DatedYoyCalibrationError::StaticArbitrage)
    ));
}

#[test]
fn disjoint_wings_identify_a_range_not_the_crossing_of_two_interpolants() {
    let quotes = [
        q(-0.02, false, 0.0015),
        q(-0.01, false, 0.0025),
        q(0.04, true, 0.0025),
        q(0.05, true, 0.0015),
    ];
    for support in [YoyRateSupport::Unbounded, YoyRateSupport::AtLeast(-1.)] {
        let b = band(single(&quotes, None, support).unwrap());
        near(b.lower, -0.005, 1e-15);
        near(b.upper, 0.035, 1e-15);
        assert!(b.lower_attained && b.upper_attained);
        // Same four prices for two distributions (mass .1 at -.035/.065, .8 inside).
        for f in [0.007, 0.031] {
            let DatedYoyCalibration::Fitted(v) = single(&quotes, Some(f), support).unwrap() else {
                panic!()
            };
            assert_eq!(v.fixings[0].source, YoyForwardSource::Selected);
            near(v.fixings[0].forward, f, 0.);
            for (&p, q) in v.rows[0].repriced_pvs.iter().zip(quotes) {
                near(p, q.pv, 3e-15);
            }
        }
    }
    assert!(matches!(
        single(&quotes, Some(0.06), YoyRateSupport::Unbounded),
        Err(DatedYoyCalibrationError::StaticArbitrage)
    ));
}
#[test]
fn an_atom_at_a_finite_bound_is_different_from_mass_escaping_to_infinity() {
    let qs = [q(0., false, 0.03125), q(0.125, true, 0.0625)];
    let b = band(single(&qs, None, YoyRateSupport::Unbounded).unwrap());
    assert_eq!((b.lower, b.upper), (0.03125, 0.15625));
    assert!(!b.lower_attained && !b.upper_attained);
    assert!(matches!(
        single(&qs, Some(0.03125), YoyRateSupport::Unbounded),
        Err(DatedYoyCalibrationError::StaticArbitrage)
    ));
    assert!(matches!(
        single(&qs, Some(0.15625), YoyRateSupport::Unbounded),
        Err(DatedYoyCalibrationError::StaticArbitrage)
    ));
    for is_cap in [true, false] {
        assert!(matches!(
            single(
                &[q(0., is_cap, 0.0125), q(0.125, is_cap, 0.0125)],
                None,
                YoyRateSupport::Unbounded
            ),
            Err(DatedYoyCalibrationError::StaticArbitrage)
        ));
    }
    let both = [q(0., true, 0.03125), q(0.125, true, 0.015625)];
    let closed = band(single(&both, None, YoyRateSupport::AtLeast(-1.)).unwrap());
    let open = band(single(&both, None, YoyRateSupport::Above(-1.)).unwrap());
    assert_eq!(closed.lower, open.lower);
    assert!(closed.lower_attained && !open.lower_attained);
}
#[test]
fn prefix_only_information_is_not_the_projection_of_later_cash_quotes() {
    let [a, b] = [tpl(&[1.]), tpl(&[1., 1.])];
    let one = [q(0., true, 0.02)];
    let two = [q(0., true, 0.05), q(0., false, 0.)];
    let mut rs = [
        DatedYoyQuoteSlice {
            trade: &a,
            quotes: &one,
            selected_forward: None,
        },
        DatedYoyQuoteSlice {
            trade: &b,
            quotes: &two,
            selected_forward: None,
        },
    ];
    assert!(matches!(
        fit(
            &rs,
            YoyVolModel::Bachelier,
            YoyRateSupport::Unbounded,
            1e-14
        )
        .unwrap(),
        DatedYoyCalibration::Unresolved {
            row: 0,
            reason: YoyIdentificationLimit::IncompletePrefix,
            ..
        }
    ));
    // The full ladder's zero last put eventually forces F1=.02, F2=.03;
    // v1 doesn't silently claim an unbounded interval for the full book.
    rs[0].selected_forward = Some(0.02);
    let DatedYoyCalibration::Fitted(f) = fit(
        &rs,
        YoyVolModel::Bachelier,
        YoyRateSupport::Unbounded,
        1e-14,
    )
    .unwrap() else {
        panic!()
    };
    near(f.fixings[1].forward, 0.03, 1e-17);
    assert!(matches!(f.fixings[0].vols[0], YoyVolNode::ZeroBoundary));
    let only = [DatedYoyQuoteSlice {
        trade: &b,
        quotes: &two,
        selected_forward: None,
    }];
    let DatedYoyCalibration::Unresolved {
        months,
        reason,
        conditional_band,
        ..
    } = fit(
        &only,
        YoyVolModel::Bachelier,
        YoyRateSupport::Unbounded,
        1e-14,
    )
    .unwrap()
    else {
        panic!()
    };
    assert_eq!(reason, YoyIdentificationLimit::AggregateOnly);
    assert_eq!(months.len(), 2);
    near(conditional_band.lower, 0.025, 0.);
}

#[test]
fn atm_raw_premium_pair_drives_the_forward_and_vols_with_real_discount_risk() {
    type J = Dual2<3>;
    let t = tpl::<J>(&[2500.]);
    let k = 0.025;
    let c = FlatForwardCurve::new(at(), J::from_value(0.034) + J::variable(0., 2) * 0.01);
    let date = SwapValuationDates::at(at());
    let row = t.optionlets()[0];
    let vc = DayCounter::Act365Fixed;
    let a = CashflowDiscount::new(&c, &DayCounter::Act360, date.npv_date)
        .unwrap()
        .at(row.payment_date)
        .unwrap()
        * 2500.;
    let exp = vc.year_fraction(at(), row.vol_observation_date, None, None);
    let m = a.val * 0.014 * exp.sqrt() / (2. * std::f64::consts::PI).sqrt();
    let cap = J::from_value(m) + J::variable(0., 0);
    let floor = J::from_value(m) + J::variable(0., 1);
    let qs = [q(k, true, cap), q(k, false, floor)];
    let calc = calibrate_dated_yoy(
        &[DatedYoyQuoteSlice {
            trade: &t,
            quotes: &qs,
            selected_forward: None,
        }],
        at(),
        YoyHistory::Quoted(&MonthlyYoyHistory::empty(&ix())),
        &c,
        &DayCounter::Act360,
        date,
        YoyVolModel::Bachelier,
        at(),
        &vc,
        DatedYoyCalibrationOptions {
            pv_tolerance: 2e-10,
            support: YoyRateSupport::Unbounded,
        },
    )
    .unwrap();
    let DatedYoyCalibration::Fitted(f) = calc else {
        panic!()
    };
    let node = &f.fixings[0];
    let YoyVolNode::Interior(v) = node.vols[0] else {
        panic!()
    };
    let ef = (cap - floor) / a + k;
    let ev = ql_vol::implied_normal_vol(ef, J::from_value(k), J::from_value(exp), cap / a, true)
        .unwrap();
    for (x, r) in [
        (node.forward, ef),
        (v, ev),
        (f.rows[0].repriced_pvs[0], cap),
        (f.rows[0].repriced_pvs[1], floor),
    ] {
        near(x.val, r.val, 8e-13);
        for i in 0..3 {
            near(x.d1[i], r.d1[i], 4e-13);
            for j in 0..3 {
                near(x.d2[i][j], r.d2[i][j], 8e-12);
            }
        }
    }
    assert!(v.d1[0] > 0. && v.d1[1] > 0.);
}

#[test]
fn seasoned_nested_originals_subtract_known_unpaid_cash_and_respect_distinct_clocks() {
    let i = YoySwapIndex::Quoted(ix());
    let at = at();
    let make = |start: Date, end: Date, pay: Date, face: f64| {
        let obs = YoyObservation::resolve(end, 3, CpiInterpolation::Flat).unwrap();
        DatedYoyOptionlet {
            payment_date: pay,
            accrual_start: start,
            accrual_end: end,
            accrual_fraction: DayCounter::Act360.year_fraction(start, end, None, None),
            observation: obs,
            vol_observation_date: obs.first_month(),
            notional: face,
            gearing: 1.,
            spread: 0.,
            strikes: DatedYoyStrike::Cap(0.),
        }
    };
    let cash = [
        make(d(2022, 11, 16), d(2023, 11, 16), d(2023, 11, 20), 2000.), // already paid: no old fixing needed
        make(d(2023, 11, 16), d(2024, 11, 16), d(2025, 2, 3), 2000.),   // published but still owed
        make(d(2024, 11, 16), d(2026, 1, 16), d(2026, 1, 20), 1550.),
        make(d(2026, 1, 16), d(2027, 1, 16), d(2027, 1, 20), 1100.),
    ];
    let h = MonthlyYoyHistory::try_new(&ix(), vec![(cash[1].observation.first_month(), -0.017)])
        .unwrap();
    let hv = YoyHistory::Quoted(&h);
    let dates = SwapValuationDates {
        settlement: at,
        npv_date: d(2025, 2, 15),
        include_settlement_payments: false,
    };
    let c = FlatForwardCurve::new(d(2024, 11, 1), -0.019);
    let known_or_forward = |month: Date| -> Result<f64, DatedYoyCapFloorError> {
        if month == cash[2].observation.first_month() {
            Ok(0.027)
        } else if month == cash[3].observation.first_month() {
            Ok(0.031)
        } else {
            panic!("an unentitled or fixed month was projected")
        }
    };
    let ts: Vec<_> = (2..=4)
        .map(|p| {
            DatedYoyCapFloor::from_optionlets(i.clone(), CpiInterpolation::Flat, cash[..p].to_vec())
                .unwrap()
        })
        .collect();
    let d0 = d(2024, 10, 1);
    for model in [YoyVolModel::Bachelier, YoyVolModel::unit_displaced_black()] {
        let mut quotes = vec![];
        for (j, t) in ts.iter().enumerate() {
            let mut row = vec![];
            for (p, k) in [0.03, 0., 0.015].into_iter().enumerate() {
                for call in [true, false] {
                    if j != 0 && k != 0.015 && call == (p == 0) {
                        continue;
                    }
                    let s = if call {
                        DatedYoyStrike::Cap(k)
                    } else {
                        DatedYoyStrike::Floor(k)
                    };
                    let t = DatedYoyCapFloor::from_optionlets(
                        i.clone(),
                        CpiInterpolation::Flat,
                        t.optionlets()
                            .iter()
                            .map(|x| DatedYoyOptionlet { strikes: s, ..*x })
                            .collect(),
                    )
                    .unwrap();
                    let quote = t
                        .price(
                            at,
                            hv,
                            &c,
                            &DayCounter::Act365Fixed,
                            dates,
                            model,
                            d0,
                            &DayCounter::Act360,
                            known_or_forward,
                            None,
                            |obs, _| {
                                Ok(if obs == cash[2].vol_observation_date {
                                    0.018
                                } else {
                                    0.021
                                })
                            },
                        )
                        .unwrap()
                        .npv;
                    row.push(q(k, call, quote));
                }
            }
            quotes.push(row);
        }
        let rows: Vec<_> = ts
            .iter()
            .zip(&quotes)
            .map(|(trade, quotes)| DatedYoyQuoteSlice {
                trade,
                quotes,
                selected_forward: None,
            })
            .collect();
        let solve = |history| {
            calibrate_dated_yoy(
                &rows,
                at,
                history,
                &c,
                &DayCounter::Act365Fixed,
                dates,
                model,
                d0,
                &DayCounter::Act360,
                DatedYoyCalibrationOptions {
                    pv_tolerance: 2e-10,
                    support: YoyRateSupport::Above(-1.),
                },
            )
        };
        let DatedYoyCalibration::Fitted(f) = solve(hv).unwrap() else {
            panic!()
        };
        assert_eq!(f.rows[0].new_live_annuity, 0.);
        near(f.rows[0].par_yoy_rate.unwrap(), -0.017, 1e-16);
        let disc = CashflowDiscount::new(&c, &DayCounter::Act365Fixed, dates.npv_date).unwrap();
        let mut afloat = 0.;
        let mut annuity = 0.;
        for j in 0..3 {
            let x = cash[j + 1];
            let w = disc.at(x.payment_date).unwrap() * x.notional * x.accrual_fraction;
            annuity += w;
            afloat += w * [-0.017, 0.027, 0.031][j];
            near(f.rows[j].cash_annuity, annuity, 2e-12);
            near(f.rows[j].par_yoy_rate.unwrap(), afloat / annuity, 3e-15);
            for (v, g) in f.rows[j].repriced_pvs.iter().zip(&quotes[j]) {
                near(*v, g.pv, 2e-10);
            }
        }
        for (j, fix) in f.fixings.iter().enumerate() {
            near(fix.forward, [0.027, 0.031][j], 2e-15);
            for v in &fix.vols {
                let YoyVolNode::Interior(v) = v else { panic!() };
                near(*v, [0.018, 0.021][j], 3e-13);
            }
        }
        let missing = MonthlyYoyHistory::empty(&ix());
        assert!(matches!(
            solve(YoyHistory::Quoted(&missing)),
            Err(DatedYoyCalibrationError::Observation(
                DatedYoyError::MissingFixing(_)
            ))
        ));
    }
}

#[test]
fn contradictory_pairs_invalid_shapes_and_malformed_suffixes_do_not_price() {
    let a = tpl(&[1.]);
    let b = tpl(&[1., 2.]);
    let plain = YoyRateSupport::Unbounded;
    assert!(matches!(
        single(
            &[
                q(0., true, 0.03),
                q(0., false, 0.01),
                q(0.015, true, 0.02),
                q(0.015, false, 0.016)
            ],
            None,
            plain
        ),
        Err(DatedYoyCalibrationError::Parity)
    ));
    assert!(matches!(
        single(&[q(0., true, 0.02), q(0., true, 0.03)], None, plain),
        Err(DatedYoyCalibrationError::QuoteGrid)
    ));
    assert!(matches!(
        single(&[q(0., false, -0.0001)], None, plain),
        Err(DatedYoyCalibrationError::InvalidInput)
    ));
    let q0 = [q(0., true, 0.02)];
    let other = [q(0.01, true, 0.03)];
    let bad = [
        DatedYoyQuoteSlice {
            trade: &a,
            quotes: &q0,
            selected_forward: None,
        },
        DatedYoyQuoteSlice {
            trade: &b,
            quotes: &other,
            selected_forward: None,
        },
    ];
    assert!(matches!(
        fit(&bad, YoyVolModel::Bachelier, plain, 1e-12),
        Err(DatedYoyCalibrationError::QuoteGrid)
    ));
    let badb = tpl(&[1.01, 2.]);
    let bad = [
        DatedYoyQuoteSlice {
            trade: &a,
            quotes: &q0,
            selected_forward: None,
        },
        DatedYoyQuoteSlice {
            trade: &badb,
            quotes: &q0,
            selected_forward: None,
        },
    ];
    assert!(matches!(
        fit(&bad, YoyVolModel::Bachelier, plain, 1e-12),
        Err(DatedYoyCalibrationError::NonNested)
    ));
}

#[test]
fn a_zero_displaced_strike_or_nonpositive_vol_time_identifies_no_volatility() {
    let f = 0.024;
    let t = tpl(&[1.]);
    let qs = [q(0., true, f), q(0., false, 0.)];
    let row = [DatedYoyQuoteSlice {
        trade: &t,
        quotes: &qs,
        selected_forward: None,
    }];
    let DatedYoyCalibration::Fitted(v) =
        fit(&row, YoyVolModel::Black, YoyRateSupport::Unbounded, 1e-15).unwrap()
    else {
        panic!()
    };
    assert_eq!(v.fixings[0].vols, [YoyVolNode::NotIdentified]);
    let run = |qs: &[DatedYoyPremium]| {
        calibrate_dated_yoy(
            &[DatedYoyQuoteSlice {
                trade: &t,
                quotes: qs,
                selected_forward: None,
            }],
            at(),
            YoyHistory::Quoted(&MonthlyYoyHistory::empty(&ix())),
            &FlatForwardCurve::new(at(), 0.),
            &DC,
            SwapValuationDates::at(at()),
            YoyVolModel::Bachelier,
            t.optionlets()[0].vol_observation_date,
            &DC,
            DatedYoyCalibrationOptions {
                pv_tolerance: 1e-15,
                support: YoyRateSupport::Unbounded,
            },
        )
    };
    let DatedYoyCalibration::Fitted(v) = run(&qs).unwrap() else {
        panic!()
    };
    assert_eq!(v.fixings[0].vols, [YoyVolNode::NotIdentified]);
    assert!(matches!(
        run(&[q(0., true, f + 0.001), q(0., false, 0.001)]),
        Err(DatedYoyCalibrationError::StaticArbitrage)
    ));
}

#[test]
fn rounded_market_chords_are_distinguished_from_a_real_butterfly_and_flat_positive_tail() {
    // Generated by a finite discrete law, then rounded to market doubles on 1.32 units.
    let quotes = [
        q(-0.08, false, 0.00450534500260305),
        q(-0.035, false, 0.024399700352695758),
        q(-0.01, false, 0.0356679930356226),
        q(0.005, false, 0.04242896864537869),
        q(0.028, true, 0.03980063285994061),
        q(0.057, true, 0.01811845647761199),
        q(0.086, true, 0.008693449708365159),
    ];
    let t = tpl(&[1.32]);
    let b = band(
        fit(
            &[DatedYoyQuoteSlice {
                trade: &t,
                quotes: &quotes,
                selected_forward: None,
            }],
            YoyVolModel::Bachelier,
            YoyRateSupport::AtLeast(-1.),
            2e-13,
        )
        .unwrap(),
    );
    near(b.lower, 0.01603626747690317, 3e-15);
    near(b.upper, 0.01815517798959789, 3e-15);
    assert!(b.lower_attained && b.upper_attained && b.roundoff_pv > 0. && b.roundoff_pv < 2e-16);
    assert!(matches!(
        single(
            &[q(0., true, 1e-19), q(0.02, true, 1e-19)],
            None,
            YoyRateSupport::Unbounded
        ),
        Err(DatedYoyCalibrationError::StaticArbitrage)
    ));
}
#[test]
fn actual_quantlib_book_reprices_both_term_sides_in_published_currency_units() {
    let now = Date(13840);
    let reference = Date(13843);
    let pay = Date(14207);
    let end = Date(14206);
    let tau = DC.year_fraction(reference, pay, None, None);
    let disc = FlatForwardCurve::new(reference, -0.957_687_968_972_779_5f64.ln() / tau);
    let ob = YoyObservation::resolve(end, 3, CpiInterpolation::Flat).unwrap();
    let t = DatedYoyCapFloor::from_optionlets(
        YoySwapIndex::Quoted(ix()),
        CpiInterpolation::Flat,
        vec![DatedYoyOptionlet {
            payment_date: pay,
            accrual_start: now,
            accrual_end: end,
            accrual_fraction: 366. / 365.,
            observation: ob,
            vol_observation_date: ob.first_month(),
            notional: 27831.5,
            gearing: 1.,
            spread: 0.,
            strikes: DatedYoyStrike::Cap(0.),
        }],
    )
    .unwrap();
    for (model, px) in [
        (
            YoyVolModel::Bachelier,
            [
                103.49658617431386,
                206.73990479405435,
                343.145_414_692_491_2,
                45.484_977_231_470_29,
            ],
        ),
        (
            YoyVolModel::unit_displaced_black(),
            [
                106.65395602694238,
                209.8972746466824,
                346.381_345_097_896_3,
                48.720_907_636_874_66,
            ],
        ),
    ] {
        let input = [
            q(0.02, false, px[0]),
            q(0.02, true, px[1]),
            q(0.035, false, px[2]),
            q(0.035, true, px[3]),
        ];
        let f = calibrate_dated_yoy(
            &[DatedYoyQuoteSlice {
                trade: &t,
                quotes: &input,
                selected_forward: None,
            }],
            now,
            YoyHistory::Quoted(&MonthlyYoyHistory::empty(&ix())),
            &disc,
            &DC,
            SwapValuationDates::at(reference),
            model,
            Date(13726),
            &DC,
            DatedYoyCalibrationOptions {
                pv_tolerance: 2e-10,
                support: YoyRateSupport::Above(-1.),
            },
        )
        .unwrap();
        let DatedYoyCalibration::Fitted(f) = f else {
            panic!()
        };
        near(f.fixings[0].forward, 0.023862896657381616, 2e-15);
        for v in &f.fixings[0].vols {
            let YoyVolNode::Interior(v) = v else { panic!() };
            near(*v, 0.014, 2e-14);
        }
        for (x, y) in f.rows[0].repriced_pvs.iter().zip(px) {
            near(*x, y, 2e-10);
        }
    }
}
