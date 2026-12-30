mod common;
use common::{d, near};
use ql_curves::{FlatForwardCurve, SwapPayment, SwapValuationDates};
use ql_inflation::*;
use ql_time::{
    BitsetCalendar, BusinessDayConvention as B, Date, DayCounter, Period, ScheduleBuilder,
};
use std::sync::Arc;
fn eval() -> Date {
    d(2024, 5, 15)
}
fn terms() -> MonthlyYoyTerms {
    MonthlyYoyTerms {
        base_rate: 0.0375,
        base_month: d(2024, 1, 1),
        reference_date: eval(),
        clock: DayCounter::Act365Fixed,
        extrapolation: MonthlyYoyExtrapolation::Linear,
    }
}
fn hist(idx: &MonthlyCpiIndex) -> (MonthlyCpiHistory, MonthlyYoyHistory) {
    let ds: Vec<_> = (0..29)
        .map(|i| d(2022, 1, 3).add_months(i, false))
        .collect();
    let levels = ds
        .iter()
        .enumerate()
        .map(|(i, &m)| (m, 100. + 0.22 * i as f64 + 0.07 * (i % 3) as f64))
        .collect();
    let y = ds
        .iter()
        .enumerate()
        .map(|(i, &m)| (m, 0.016 + 0.002 * (i % 4) as f64))
        .collect();
    (
        MonthlyCpiHistory::try_new(idx, levels).unwrap(),
        MonthlyYoyHistory::try_new(idx, y).unwrap(),
    )
}
fn swap(start: Date, end: Date, mode: YoySwapIndex, style: CpiInterpolation) -> DatedYoySwap {
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let sc = ScheduleBuilder::new(start, end, Period::Years(1), cal.clone())
        .convention(B::Unadjusted)
        .try_build()
        .unwrap();
    let pay = SwapPayment {
        calendar: &cal,
        convention: B::Following,
        lag_business_days: 0,
    };
    DatedYoySwap::from_schedules(
        &sc,
        &sc,
        DatedYoySwapTerms {
            index: mode,
            side: InflationSwapSide::PayFixed,
            notional: 1.,
            fixed_tenor: Period::Years(1),
            yoy_tenor: Period::Years(1),
            fixed_clock: DayCounter::Act365Fixed,
            yoy_clock: DayCounter::Act365Fixed,
            fixed_payment: pay,
            yoy_payment: pay,
            observation_lag_months: 3,
            interpolation: style,
        },
    )
    .unwrap()
}
fn ends() -> [Date; 3] {
    [d(2025, 6, 15), d(2026, 12, 1), d(2028, 9, 27)]
}
fn helpers(
    idx: &MonthlyCpiIndex,
    ratio: bool,
    style: CpiInterpolation,
    bump: i32,
) -> Vec<DatedYoyRateHelper> {
    let starts = [d(2023, 12, 15), d(2023, 12, 21), eval()];
    ends()
        .into_iter()
        .enumerate()
        .map(|(i, end)| {
            let mode = if ratio {
                YoySwapIndex::Ratio(idx.clone())
            } else {
                YoySwapIndex::Quoted(idx.clone())
            };
            DatedYoyRateHelper::new(
                swap(starts[i], end, mode, style),
                0.025 + 0.0035 * i as f64 + if i as i32 == bump { 0.0001 } else { 0. },
                MonthlyYoyPillar::DominantAt(if i == 2 { end } else { starts[i] }),
            )
            .unwrap()
        })
        .collect()
}

#[test]
fn cpp_actual_yoy_helpers_with_coupled_months_history_and_nominal_discounts() {
    let idx = MonthlyCpiIndex::uk_rpi();
    let (cpi, quoted) = hist(&idx);
    for (ratio, lin, bump, expected, off) in [
        (
            false,
            false,
            -1,
            [
                0.027588138885696577,
                0.02648058289728574,
                0.041134367833507116,
            ],
            0.031109764834543203,
        ),
        (
            false,
            true,
            -1,
            [
                0.02710973601000873,
                0.026920972023351645,
                0.04135754774038134,
            ],
            0.030801335686452685,
        ),
        (
            true,
            true,
            -1,
            [
                0.02458182598475737,
                0.029567817997232487,
                0.04035167100618775,
            ],
            0.029171577223114163,
        ),
        (
            true,
            true,
            3,
            [
                0.024579184557974778,
                0.029564954095428905,
                0.040520994267897494,
            ],
            0.02916987427972962,
        ),
        (
            true,
            true,
            4,
            [
                0.024639539544582447,
                0.02731565936074262,
                0.041895696621128894,
            ],
            0.0315181972593308,
        ),
    ] {
        let history = if ratio {
            YoyHistory::Ratio(&cpi)
        } else {
            YoyHistory::Quoted(&quoted)
        };
        let disc = FlatForwardCurve::new(eval(), if bump == 3 { 0.041 } else { 0.032 });
        let t = MonthlyYoyTerms {
            base_rate: if bump == 4 { 0.044 } else { 0.0375 },
            ..terms()
        };
        let m = MonthlyYoyMarket {
            as_of: eval(),
            history,
            discount: &disc,
            discount_clock: &DayCounter::Act365Fixed,
            dates: SwapValuationDates::at(eval()),
            forecast_cpi: None,
        };
        let style = if lin {
            CpiInterpolation::Linear
        } else {
            CpiInterpolation::Flat
        };
        let h = helpers(&idx, ratio, style, -1);
        let c = MonthlyYoyCalibration::fit(t.clone(), &m, &h).unwrap();
        assert_eq!(c.curve.rates()[0], t.base_rate);
        for (i, q) in h.iter().enumerate() {
            near(c.curve.rates()[i + 1], expected[i], 2e-12);
            near(q.implied_quote(&c.curve, &m).unwrap(), q.quote(), 1e-14);
        }
        near(c.curve.monthly_rate(d(2024, 10, 15)).unwrap(), off, 2e-12);
        if lin {
            assert_eq!(h[0].pillar_date(), d(2025, 3, 1));
            assert_eq!(
                (h[1].earliest_date(), h[1].pillar_date()),
                (d(2026, 9, 1), d(2026, 10, 1))
            );
            assert_eq!(h[2].pillar_date(), d(2028, 7, 1));
        }
        for j in 0..3 {
            let q = helpers(&idx, ratio, style, j as i32);
            let bumped = MonthlyYoyCalibration::fit(t.clone(), &m, &q).unwrap();
            for i in 0..3 {
                near(
                    c.quote_sensitivity[(i, j)],
                    (bumped.curve.rates()[i + 1] - c.curve.rates()[i + 1]) / 0.0001,
                    3e-12,
                );
            }
        }
    }
}

#[test]
fn observed_unpaid_coupon_cannot_calibrate_even_at_exact_quote() {
    let idx = MonthlyCpiIndex::uk_rpi();
    let (_, quoted) = hist(&idx);
    let trade = swap(
        d(2023, 5, 16),
        d(2024, 5, 16),
        YoySwapIndex::Quoted(idx),
        CpiInterpolation::Flat,
    );
    let disc = FlatForwardCurve::new(eval(), 0.02);
    let m = MonthlyYoyMarket {
        as_of: eval(),
        history: YoyHistory::Quoted(&quoted),
        discount: &disc,
        discount_clock: &DayCounter::Act365Fixed,
        dates: SwapValuationDates::at(eval()),
        forecast_cpi: None,
    };
    let make = |q| DatedYoyRateHelper::new(trade.clone(), q, MonthlyYoyPillar::LastUsed).unwrap();
    let helper = make(0.);
    let c = MonthlyYoyCurve::new(terms(), &[helper.pillar_date()], &[0.02]).unwrap();
    let par = helper.implied_quote(&c, &m).unwrap();
    for q in [par.next_down(), par, par.next_up()] {
        assert!(matches!(
            MonthlyYoyCalibration::fit(terms(), &m, &[make(q)]),
            Err(MonthlyYoyCurveError::InvalidLadder)
        ));
    }
    assert!(MonthlyYoyCurve::new(terms(), &[helper.pillar_date()], &[-1.]).is_err());
    let rejecting = MonthlyYoyCurve::new(
        MonthlyYoyTerms {
            extrapolation: MonthlyYoyExtrapolation::Reject,
            ..terms()
        },
        &[helper.pillar_date()],
        &[0.02],
    )
    .unwrap();
    assert!(rejecting.monthly_rate(d(2024, 3, 1)).is_err());
}

#[test]
fn two_identical_quotes_at_distinct_months_do_not_identify_two_rates() {
    let idx = MonthlyCpiIndex::uk_rpi();
    let (_, h) = hist(&idx);
    let dsc = FlatForwardCurve::new(eval(), 0.032);
    let m = MonthlyYoyMarket {
        as_of: eval(),
        history: YoyHistory::Quoted(&h),
        discount: &dsc,
        discount_clock: &DayCounter::Act365Fixed,
        dates: SwapValuationDates::at(eval()),
        forecast_cpi: None,
    };
    let trade = swap(
        d(2023, 12, 15),
        d(2025, 6, 15),
        YoySwapIndex::Quoted(idx),
        CpiInterpolation::Linear,
    );
    let left = MonthlyYoyPillar::DominantAt(d(2023, 12, 15));
    let right = MonthlyYoyPillar::LastUsed;
    let make = |q, mode| DatedYoyRateHelper::new(trade.clone(), q, mode).unwrap();
    let curve = MonthlyYoyCurve::new(
        terms(),
        &[d(2025, 3, 1), d(2025, 4, 1)],
        &[terms().base_rate; 2],
    )
    .unwrap();
    let q = make(0., left).implied_quote(&curve, &m).unwrap();
    let pair = [make(q, left), make(q, right)];
    assert!(pair[0].pillar_date() < pair[1].pillar_date());
    assert!(matches!(
        MonthlyYoyCalibration::fit(terms(), &m, &pair),
        Err(MonthlyYoyCurveError::InvalidLadder)
    ));
}

#[test]
fn monthly_yoy_curve_and_bootstrap_tape_rollback_on_err_zero_leak() {
    use ql_ad::{TapeScope, TapeVar};

    let guard = TapeScope::guard();
    let idx = MonthlyCpiIndex::uk_rpi();
    let (_, h) = hist(&idx);
    let r_tv = TapeScope::with_active(|t| t.input(0.032));
    let dsc = FlatForwardCurve::new(eval(), r_tv);
    let tr = swap(
        d(2023, 12, 15),
        d(2025, 6, 15),
        YoySwapIndex::Quoted(idx),
        CpiInterpolation::Linear,
    );
    let q0 = TapeScope::with_active(|t| t.input(0.025));
    let q1 = TapeScope::with_active(|t| t.input(0.025));
    let pair = [
        DatedYoyAdHelper::new(
            tr.clone(),
            q0,
            MonthlyYoyPillar::DominantAt(d(2023, 12, 15)),
        )
        .unwrap(),
        DatedYoyAdHelper::new(tr.clone(), q1, MonthlyYoyPillar::LastUsed).unwrap(),
    ];

    // 1. Failing bootstrap_monthly_yoy_curve rolls back all PrimalYieldCurve / forecast_cpi ops.
    let cpi_base = TapeScope::with_active(|t| t.input(110.0));
    let cpi_fn = |_: Date| -> Result<TapeVar<f64>, MonthlyYoyCurveError> { Ok(cpi_base * 1.02) };
    let before = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        bootstrap_monthly_yoy_curve(
            terms(),
            eval(),
            YoyHistory::Quoted(&h),
            &dsc,
            &DayCounter::Act365Fixed,
            SwapValuationDates::at(eval()),
            &pair,
            Some(&cpi_fn),
            None,
        ),
        Err(MonthlyYoyCurveError::InvalidLadder)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 2. Failing MonthlyYoyCurve::monthly_rate (extrapolated <= -1) rolls back interpolator ops.
    let k1 = TapeScope::with_active(|t| t.input(-0.90));
    let steep = MonthlyYoyCurve::new(terms(), &[d(2024, 7, 1)], &[k1]).unwrap();
    let before = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        steep.monthly_rate(d(2026, 1, 1)),
        Err(MonthlyYoyCurveError::InvalidCurve)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 3. Failing DatedYoyAdHelper::implied_quote rolls back all ops.
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        pair[0]
            .implied_quote(
                &steep,
                eval(),
                YoyHistory::Quoted(&h),
                &dsc,
                &DayCounter::Act365Fixed,
                SwapValuationDates::at(eval()),
                Some(&cpi_fn),
            )
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

#[test]
fn direct_yoy_quote_survives_a_much_larger_base_rate() {
    let as_of = d(2025, 1, 1);
    let idx = MonthlyCpiIndex::uk_rpi();
    let history = MonthlyYoyHistory::empty(&idx);
    let market = MonthlyYoyMarket {
        as_of,
        history: YoyHistory::Quoted(&history),
        discount: &FlatForwardCurve::new(as_of, 0.),
        discount_clock: &DayCounter::Act365Fixed,
        dates: SwapValuationDates::at(as_of),
        forecast_cpi: None,
    };
    let terms = MonthlyYoyTerms {
        reference_date: as_of,
        base_month: d(2024, 10, 1),
        base_rate: 0.03,
        clock: DayCounter::Act365Fixed,
        extrapolation: MonthlyYoyExtrapolation::Flat,
    };
    let trade = swap(
        as_of,
        d(2026, 1, 1),
        YoySwapIndex::Quoted(idx),
        CpiInterpolation::Flat,
    );
    for quote in [-1e-20, 1e-20] {
        let h =
            [DatedYoyRateHelper::new(trade.clone(), quote, MonthlyYoyPillar::LastUsed).unwrap()];
        let fit = MonthlyYoyCalibration::fit(terms.clone(), &market, &h).unwrap();
        near(fit.curve.rates()[1] / quote, 1., 1e-13);
        near(
            h[0].implied_quote(&fit.curve, &market).unwrap() / quote,
            1.,
            1e-13,
        );
        near(fit.quote_sensitivity[(0, 0)], 1., 1e-13);
    }
}

#[test]
fn short_dominant_yoy_helper_keeps_a_feasible_extrapolation_seed() {
    let as_of = d(2024, 11, 1);
    let idx = MonthlyCpiIndex::uk_rpi();
    let h = MonthlyYoyHistory::empty(&idx);
    let df = FlatForwardCurve::new(as_of, 0.);
    let dc = DayCounter::Act365Fixed;
    let trade = swap(
        d(2024, 2, 16),
        d(2025, 2, 16),
        YoySwapIndex::Quoted(idx),
        CpiInterpolation::Linear,
    );
    let market = MonthlyYoyMarket {
        as_of,
        history: YoyHistory::Quoted(&h),
        discount: &df,
        discount_clock: &dc,
        dates: SwapValuationDates::at(as_of),
        forecast_cpi: None,
    };
    let t = MonthlyYoyTerms {
        reference_date: as_of,
        base_month: d(2024, 10, 1),
        base_rate: 1.2,
        clock: dc.clone(),
        extrapolation: MonthlyYoyExtrapolation::Linear,
    };
    let helper =
        DatedYoyRateHelper::new(trade, 1.2, MonthlyYoyPillar::DominantAt(d(2025, 2, 1))).unwrap();
    let fit = MonthlyYoyCalibration::fit(t, &market, &[helper]).unwrap();
    near(fit.curve.monthly_rate(d(2024, 12, 1)).unwrap(), 1.2, 1e-14);
}
