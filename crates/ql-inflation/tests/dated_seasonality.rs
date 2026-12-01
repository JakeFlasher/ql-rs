use ql_ad::Dual2;
use ql_curves::{FlatForwardCurve, SwapPayment, SwapValuationDates};
use ql_inflation::*;
use ql_time::{
    BitsetCalendar, BusinessDayConvention as B, Date, DayCounter, Period, ScheduleBuilder,
};
use std::sync::Arc;

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}

fn near(actual: f64, expected: f64, tol: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= tol,
        "actual={actual} vs expected={expected} (diff={}, tol={tol})",
        (actual - expected).abs()
    );
}

#[test]
fn dated_seasonality_quantlib_normalization_step_equivalence_and_consistency() {
    // QuantLib test-suite/inflation.cpp checkSeasonality factors (Jan..Dec).
    let ql_factors = [
        1.003245, 1.000000, 0.999715, 1.000495, 1.000929, 0.998687, 0.995949, 0.994682, 0.995949,
        1.000519, 1.003705, 1.004186,
    ];
    // Raw product is ~0.998047 != 1, so strict `new` rejects while `from_unnormalized` normalizes.
    assert_eq!(
        DatedMultiplicativeSeasonality::new(d(2024, 1, 31), ql_factors),
        Err(DatedSeasonalityError::UnnormalizedProduct)
    );
    let seas = DatedMultiplicativeSeasonality::from_unnormalized(d(2024, 1, 31), ql_factors)
        .expect("normalized seasonality");
    near(seas.factors().iter().product::<f64>(), 1.0, 1e-15);

    let base = d(2024, 6, 1);
    near(seas.cpi_growth_ratio(base, base).unwrap(), 1.0, 0.0);
    for m in 1..=12u8 {
        let obs = d(2025, m, 14);
        let expected_ratio = ql_factors[(m - 1) as usize] / ql_factors[5];
        near(
            seas.cpi_growth_ratio(base, obs).unwrap(),
            expected_ratio,
            1e-15,
        );
        // Stationary 12-month price seasonality cancels in 1-year YoY ratios.
        near(seas.yoy_growth_ratio(base, obs).unwrap(), 1.0, 0.0);
    }

    // Kerkhof monthly step multipliers produce the exact same ratios S(obs)/S(base) = prod g_k.
    let mut steps = [1.0; 12];
    for (k, slot) in steps.iter_mut().enumerate() {
        *slot = seas.factors()[(k + 1) % 12] / seas.factors()[k];
    }
    let from_steps =
        DatedMultiplicativeSeasonality::from_monthly_steps(d(2024, 1, 1), steps).unwrap();
    for m in 1..=12u8 {
        let obs = d(2026, m, 1);
        near(
            from_steps.cpi_growth_ratio(base, obs).unwrap(),
            seas.cpi_growth_ratio(base, obs).unwrap(),
            1e-14,
        );
    }

    // Multi-year consistency check at whole-year multiples of curve base.
    let mut two_year = ql_factors.to_vec();
    two_year.extend_from_slice(&ql_factors);
    let consistent_multi =
        DatedMultiplicativeSeasonality::multi_year(d(2024, 1, 1), two_year.clone()).unwrap();
    assert!(consistent_multi.is_consistent_with_zero_base(base).unwrap());
    two_year[17] *= 1.01; // Shift June in year 2 relative to June in year 1.
    let inconsistent_multi =
        DatedMultiplicativeSeasonality::multi_year(d(2024, 1, 1), two_year).unwrap();
    assert!(
        !inconsistent_multi
            .is_consistent_with_zero_base(base)
            .unwrap()
    );
}

#[test]
fn seasonal_monthly_zero_bootstrap_reprices_zciis_and_lifts_dual2_ift_hessian() {
    let as_of = d(2024, 3, 15);
    let base_month = d(2024, 1, 1);
    let idx = MonthlyCpiIndex::uk_rpi();
    let history = MonthlyCpiHistory::try_new(
        &idx,
        (0..=26)
            .map(|i| {
                (
                    cpi_month_offset(d(2022, 1, 1), i).unwrap(),
                    118.0 + 0.25 * f64::from(i),
                )
            })
            .collect(),
    )
    .unwrap();
    let base_cpi = history
        .index()
        .historical_level(base_month, as_of, &history)
        .unwrap()
        .unwrap();

    let raw_factors = [
        1.0042, 1.0015, 0.9991, 1.0028, 1.0034, 0.9982, 0.9945, 0.9938, 0.9969, 1.0008, 1.0021,
        1.0028,
    ];
    let seas = DatedMultiplicativeSeasonality::from_unnormalized(base_month, raw_factors).unwrap();
    near(seas.factors().iter().product::<f64>(), 1.0, 1e-15);

    let terms = MonthlyZeroTerms {
        reference_date: as_of,
        base_month,
        base_cpi,
        clock: DayCounter::Act365Fixed,
        seasonality: None,
        extrapolation: MonthlyZeroExtrapolation::Linear,
    };

    let maturities = [d(2025, 7, 15), d(2026, 11, 15), d(2028, 3, 15)];
    let base_quotes = [0.0215, 0.0245, 0.0270];
    let disc_rate = 0.038;
    let clock = DayCounter::Act365Fixed;
    let val_dates = SwapValuationDates::at(as_of);

    let make_trades = || -> [DatedZciis; 3] {
        std::array::from_fn(|i| {
            DatedZciis::resolve(
                idx.clone(),
                DatedZciisTerms {
                    side: ZciisSide::PayFixed,
                    notional: 1e6,
                    start: as_of,
                    maturity: maturities[i],
                    fixed_payment: maturities[i].add_days(2),
                    inflation_payment: maturities[i],
                    day_counter: clock.clone(),
                    observation_lag_months: 3,
                    interpolation: CpiInterpolation::Linear,
                },
            )
            .unwrap()
        })
    };
    let trades = make_trades();

    // 1. Check scalar seasonal vs unseasonal calibration: both reprice every ZCIIS to < 3e-14,
    //    preserve base CPI, cancel seasonality at whole-year multiples of base_month, and shape
    //    intra-year months by S(m) / S(base).
    let disc_f64 = FlatForwardCurve::new(as_of, disc_rate);
    let mkt = MonthlyZciisMarket {
        as_of,
        history: &history,
        discount: &disc_f64,
        discount_clock: &clock,
        dates: val_dates,
    };
    let scalar_helpers: Vec<DatedZciisRateHelper> = (0..3)
        .map(|i| {
            DatedZciisRateHelper::new(
                trades[i].clone(),
                base_quotes[i],
                MonthlyZeroPillar::Dominant,
            )
            .unwrap()
        })
        .collect();

    let cal_seas = MonthlyZciisCalibration::fit_with_seasonality(
        terms.clone(),
        &mkt,
        &scalar_helpers,
        Some(seas.clone()),
    )
    .unwrap();
    for (i, h) in scalar_helpers.iter().enumerate() {
        near(
            h.implied_quote(&cal_seas.curve, &mkt).unwrap(),
            base_quotes[i],
            3e-14,
        );
    }
    near(
        cal_seas.curve.monthly_level(base_month).unwrap(),
        base_cpi,
        0.0,
    );

    // Build unseasonal curve with identical raw knots and verify exact seasonal CPI scaling.
    let same_raw_unseasonal = MonthlyZeroCurve::new(
        terms.clone(),
        cal_seas.curve.dates().to_vec(),
        cal_seas.curve.rates().to_vec(),
    )
    .unwrap();
    for offset in [0, 3, 7, 12, 19, 24, 33, 36] {
        let m = cpi_month_offset(base_month, offset).unwrap();
        let expected_mult = if offset % 12 == 0 {
            1.0
        } else {
            seas.cpi_growth_ratio(base_month, m).unwrap()
        };
        near(
            cal_seas.curve.monthly_level(m).unwrap()
                / same_raw_unseasonal.monthly_level(m).unwrap(),
            expected_mult,
            1e-14,
        );
    }

    // 2. Full Dual2<4> IFT bootstrap (3 ZCIIS quotes + 1 nominal discount rate):
    //    verify primal, gradient, and full 4x4 Hessian (including quote-discount cross terms)
    //    at an off-pillar seasonal CPI projection against central finite differences.
    let eval_scalar = |p: [f64; 4]| -> f64 {
        let d_curve = FlatForwardCurve::new(as_of, p[3]);
        let hs: Vec<DatedZciisAdHelper<f64>> = (0..3)
            .map(|i| {
                DatedZciisAdHelper::new(trades[i].clone(), p[i], MonthlyZeroPillar::Dominant)
                    .unwrap()
            })
            .collect();
        let c = bootstrap_monthly_zero_curve(
            terms.clone(),
            as_of,
            &history,
            &d_curve,
            &clock,
            val_dates,
            &hs,
            Some(seas.clone()),
        )
        .unwrap();
        c.monthly_level(d(2026, 2, 1)).unwrap()
    };

    type J = Dual2<4>;
    let params = [base_quotes[0], base_quotes[1], base_quotes[2], disc_rate];
    let d_ad = FlatForwardCurve::new(as_of, J::variable(params[3], 3));
    let hs_ad: Vec<DatedZciisAdHelper<J>> = (0..3)
        .map(|i| {
            DatedZciisAdHelper::new(
                trades[i].clone(),
                J::variable(params[i], i),
                MonthlyZeroPillar::Dominant,
            )
            .unwrap()
        })
        .collect();
    let c_ad = bootstrap_monthly_zero_curve(
        terms.clone(),
        as_of,
        &history,
        &d_ad,
        &clock,
        val_dates,
        &hs_ad,
        Some(seas.clone()),
    )
    .unwrap();

    // Every helper's implied quote residual must vanish in primal, d1, and d2!
    for h in &hs_ad {
        let res = h
            .implied_quote(&c_ad, as_of, &history, &d_ad, &clock, val_dates)
            .unwrap()
            - h.quote();
        near(res.val, 0.0, 3e-14);
        for a in 0..4 {
            near(res.d1[a], 0.0, 1e-13);
            for &v in &res.d2[a] {
                near(v, 0.0, 1e-11);
            }
        }
    }

    let cpi_jet = c_ad.monthly_level(d(2026, 2, 1)).unwrap();
    let f0 = eval_scalar(params);
    near(cpi_jet.val, f0, 1e-13);
    let h = 2e-5;
    for a in 0..4 {
        let mut p_up = params;
        let mut p_dn = params;
        p_up[a] += h;
        p_dn[a] -= h;
        let fd1 = (eval_scalar(p_up) - eval_scalar(p_dn)) / (2.0 * h);
        near(cpi_jet.d1[a], fd1, 1e-7);
        let fd2_diag = (eval_scalar(p_up) - 2.0 * f0 + eval_scalar(p_dn)) / (h * h);
        near(cpi_jet.d2[a][a], fd2_diag, 2e-4);
        for b in (a + 1)..4 {
            let (mut pp, mut pm, mut mp, mut mm) = (params, params, params, params);
            pp[a] += h;
            pp[b] += h;
            pm[a] += h;
            pm[b] -= h;
            mp[a] -= h;
            mp[b] += h;
            mm[a] -= h;
            mm[b] -= h;
            let fd2_cross = (eval_scalar(pp) - eval_scalar(pm) - eval_scalar(mp) + eval_scalar(mm))
                / (4.0 * h * h);
            near(cpi_jet.d2[a][b], fd2_cross, 2e-4);
        }
    }
}

#[test]
fn seasonal_monthly_yoy_bootstrap_reprices_helpers_and_lifts_dual2_ift() {
    let as_of = d(2024, 5, 15);
    let base_month = d(2024, 1, 1);
    let idx = MonthlyCpiIndex::eu_hicp();
    let quoted_hist = MonthlyYoyHistory::try_new(
        &idx,
        (0..29)
            .map(|i| {
                (
                    cpi_month_offset(d(2022, 1, 1), i).unwrap(),
                    0.019 + 0.0015 * f64::from(i % 4),
                )
            })
            .collect(),
    )
    .unwrap();
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let pay = SwapPayment {
        calendar: &cal,
        convention: B::Following,
        lag_business_days: 0,
    };
    let make_swap = |start: Date, end: Date| {
        let sc = ScheduleBuilder::new(start, end, Period::Months(6), cal.clone())
            .convention(B::Unadjusted)
            .try_build()
            .unwrap();
        DatedYoySwap::from_schedules(
            &sc,
            &sc,
            DatedYoySwapTerms {
                index: YoySwapIndex::Quoted(idx.clone()),
                side: InflationSwapSide::PayFixed,
                notional: 1.0,
                fixed_tenor: Period::Months(6),
                yoy_tenor: Period::Months(6),
                fixed_clock: DayCounter::Act365Fixed,
                yoy_clock: DayCounter::Act365Fixed,
                fixed_payment: pay,
                yoy_payment: pay,
                observation_lag_months: 3,
                interpolation: CpiInterpolation::Linear,
            },
        )
        .unwrap()
    };

    let swaps = [
        make_swap(as_of, d(2025, 11, 15)),
        make_swap(as_of, d(2027, 5, 15)),
        make_swap(as_of, d(2029, 5, 15)),
    ];
    let quotes = [0.0235, 0.0255, 0.0275];

    // Normalized 12-month YoY ratio seasonality anchored at base_month.
    let mut yoy_factors = [1.0; 12];
    yoy_factors[2] = 1.015;
    yoy_factors[5] = 1.010;
    yoy_factors[8] = 0.990;
    yoy_factors[11] = 1.0 / (1.015 * 1.010 * 0.990);
    let seas = DatedMultiplicativeSeasonality::yoy_monthly(base_month, yoy_factors).unwrap();
    near(seas.factors().iter().product::<f64>(), 1.0, 1e-15);

    let terms = MonthlyYoyTerms {
        reference_date: as_of,
        base_month,
        base_rate: 0.0220,
        clock: DayCounter::Act365Fixed,
        extrapolation: MonthlyYoyExtrapolation::Linear,
    };
    let clock = DayCounter::Act365Fixed;
    let val_dates = SwapValuationDates::at(as_of);

    let eval_scalar = |p: [f64; 4]| -> f64 {
        let d_curve = FlatForwardCurve::new(as_of, p[3]);
        let hs: Vec<DatedYoyAdHelper<f64>> = (0..3)
            .map(|i| {
                DatedYoyAdHelper::new(swaps[i].clone(), p[i], MonthlyYoyPillar::LastUsed).unwrap()
            })
            .collect();
        let c = bootstrap_monthly_yoy_curve(
            terms.clone(),
            as_of,
            YoyHistory::Quoted(&quoted_hist),
            &d_curve,
            &clock,
            val_dates,
            &hs,
            None,
            Some(seas.clone()),
        )
        .unwrap();
        c.monthly_rate(d(2026, 6, 1)).unwrap()
    };

    type J = Dual2<4>;
    let params = [quotes[0], quotes[1], quotes[2], 0.034];
    let d_ad = FlatForwardCurve::new(as_of, J::variable(params[3], 3));
    let hs_ad: Vec<DatedYoyAdHelper<J>> = (0..3)
        .map(|i| {
            DatedYoyAdHelper::new(
                swaps[i].clone(),
                J::variable(params[i], i),
                MonthlyYoyPillar::LastUsed,
            )
            .unwrap()
        })
        .collect();
    let c_ad = bootstrap_monthly_yoy_curve(
        terms.clone(),
        as_of,
        YoyHistory::Quoted(&quoted_hist),
        &d_ad,
        &clock,
        val_dates,
        &hs_ad,
        None,
        Some(seas.clone()),
    )
    .unwrap();

    // Base month rate is anchored at terms.base_rate with zero sensitivity.
    let base_r = c_ad.monthly_rate(base_month).unwrap();
    near(base_r.val, 0.0220, 1e-15);
    assert!(base_r.d1.iter().all(|x| x.abs() == 0.0));

    // Every YoY swap helper reprices to zero residual in primal, d1, and d2.
    for h in &hs_ad {
        let res = h
            .implied_quote(
                &c_ad,
                as_of,
                YoyHistory::Quoted(&quoted_hist),
                &d_ad,
                &clock,
                val_dates,
                None,
            )
            .unwrap()
            - h.quote();
        near(res.val, 0.0, 1e-13);
        for a in 0..4 {
            near(res.d1[a], 0.0, 1e-13);
            for &v in &res.d2[a] {
                near(v, 0.0, 1e-11);
            }
        }
    }

    let rate_jet = c_ad.monthly_rate(d(2026, 6, 1)).unwrap();
    let f0 = eval_scalar(params);
    near(rate_jet.val, f0, 1e-14);
    let h = 2e-5;
    for a in 0..4 {
        let mut p_up = params;
        let mut p_dn = params;
        p_up[a] += h;
        p_dn[a] -= h;
        near(
            rate_jet.d1[a],
            (eval_scalar(p_up) - eval_scalar(p_dn)) / (2.0 * h),
            1e-9,
        );
        for b in a..4 {
            let (mut pp, mut pm, mut mp, mut mm) = (params, params, params, params);
            pp[a] += h;
            pp[b] += h;
            pm[a] += h;
            pm[b] -= h;
            mp[a] -= h;
            mp[b] += h;
            mm[a] -= h;
            mm[b] -= h;
            let fd2 = (eval_scalar(pp) - eval_scalar(pm) - eval_scalar(mp) + eval_scalar(mm))
                / (4.0 * h * h);
            near(rate_jet.d2[a][b], fd2, 1e-6);
        }
    }
}
