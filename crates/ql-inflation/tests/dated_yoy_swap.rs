mod common;
use common::d as dt;
use ql_ad::{Dual, Real};
use ql_curves::{FlatForwardCurve, SwapPayment, SwapValuationDates};
use ql_inflation::*;
use ql_time::{
    BitsetCalendar, BusinessDayConvention as B, Date, DateGenerationRule, DayCounter, Period,
    ScheduleBuilder,
};
use std::sync::Arc;
fn books() -> (MonthlyCpiIndex, MonthlyCpiHistory, MonthlyYoyHistory) {
    let idx = MonthlyCpiIndex::uk_rpi();
    let levels = (0..72)
        .map(|i| {
            (
                dt(2021, 1, 1).add_period(Period::Months(i), false),
                100. + 0.9 * i as f64 + 0.13 * ((i % 4) * (i % 4)) as f64,
            )
        })
        .collect();
    let rates = (0..72)
        .map(|i| {
            (
                dt(2021, 1, 1).add_period(Period::Months(i), false),
                -0.002 + 0.00047 * i as f64 + 0.003 * (i % 3) as f64,
            )
        })
        .collect();
    (
        idx.clone(),
        MonthlyCpiHistory::try_new(&idx, levels).unwrap(),
        MonthlyYoyHistory::try_new(&idx, rates).unwrap(),
    )
}
fn trade(
    idx: &MonthlyCpiIndex,
    ratio: bool,
    style: CpiInterpolation,
    side: InflationSwapSide,
) -> Result<DatedYoySwap, DatedYoySwapError> {
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let sched = |p| {
        ScheduleBuilder::new(dt(2023, 11, 15), dt(2026, 11, 15), p, cal.clone())
            .rule(DateGenerationRule::Forward)
            .convention(B::Unadjusted)
            .try_build()
            .unwrap()
    };
    let ft = Period::Years(1);
    let yt = Period::Months(6);
    let pay = SwapPayment {
        calendar: &cal,
        convention: B::Unadjusted,
        lag_business_days: 0,
    };
    DatedYoySwap::from_schedules(
        &sched(ft),
        &sched(yt),
        DatedYoySwapTerms {
            side,
            index: if ratio {
                YoySwapIndex::Ratio(idx.clone())
            } else {
                YoySwapIndex::Quoted(idx.clone())
            },
            notional: 1e6,
            fixed_tenor: ft,
            yoy_tenor: yt,
            fixed_clock: DayCounter::Act365Fixed,
            yoy_clock: DayCounter::Act360,
            fixed_payment: pay,
            yoy_payment: SwapPayment {
                convention: B::Following,
                ..pay
            },
            observation_lag_months: 3,
            interpolation: style,
        },
    )
}
fn interpolated<T: Real>(m: Date, mid: T) -> T {
    let (a, b, c) = (dt(2022, 1, 1), dt(2025, 1, 1), dt(2028, 1, 1));
    if m <= b {
        T::from_f64(0.021) + (mid - 0.021) * (f64::from(m - a) / f64::from(b - a))
    } else {
        mid + (T::from_f64(0.026) - mid) * (f64::from(m - b) / f64::from(c - b))
    }
}
fn check(x: f64, y: f64, t: f64) {
    assert!((x - y).abs() <= t, "{x} vs {y}");
}
#[test]
fn payment_must_cover_the_latest_required_fixing_month() {
    let idx = MonthlyCpiIndex::new("Three-month release lag", 3).unwrap();
    for ratio in [false, true] {
        let swap = |style| trade(&idx, ratio, style, InflationSwapSide::PayFixed);
        assert!(swap(CpiInterpolation::Flat).is_ok());
        assert!(matches!(
            swap(CpiInterpolation::Linear),
            Err(DatedYoySwapError::InvalidTerms)
        ));
    }
}
#[test]
fn real_dated_yoy_swap_crosses_fixing_and_separate_payment_dates() {
    let (idx, h, _) = books();
    let sw = trade(
        &idx,
        true,
        CpiInterpolation::Linear,
        InflationSwapSide::PayFixed,
    )
    .unwrap();
    for (d, inc, expected, fair, spread) in [
        (
            dt(2024, 4, 15),
            false,
            54_226.304_730_002_26,
            Some(0.044962580935456964),
            Some(-0.017258517939549058),
        ),
        (
            dt(2025, 5, 15),
            false,
            -765.5110221105497,
            Some(0.025605190365766924),
            Some(0.0018178263298907287),
        ),
        (
            dt(2025, 5, 15),
            true,
            40407.613014767456,
            Some(0.046_840_085_189_900_84),
            Some(-0.019_096_616_544_059_79),
        ),
        (
            dt(2026, 11, 16),
            true,
            37_331.494_740_356_76,
            None,
            Some(-0.071_739_881_013_741_49),
        ),
        (dt(2026, 11, 16), false, 0., None, None),
    ] {
        let dc = FlatForwardCurve::new(d, 0.031);
        let dates = SwapValuationDates {
            include_settlement_payments: inc,
            ..SwapValuationDates::at(d)
        };
        let price = |k, s| {
            sw.price(
                d,
                YoyHistory::Ratio(&h),
                &dc,
                &DayCounter::Act365Fixed,
                dates,
                k,
                s,
                |m| Ok::<_, DatedYoySwapError>(interpolated(m, 0.036)),
                None,
            )
            .unwrap()
        };
        let v = price(0.026, 0.0013);
        check(v.npv, expected, 4e-8);
        assert_eq!(fair.is_none(), v.fair_fixed_rate.is_none());
        assert_eq!(spread.is_none(), v.fair_spread.is_none());
        if let Some(k) = fair {
            check(v.fair_fixed_rate.unwrap(), k, 3e-14);
            check(price(k, 0.0013).npv, 0., 2e-8)
        }
        if let Some(s) = spread {
            check(v.fair_spread.unwrap(), s, 3e-14);
            check(price(0.026, s).npv, 0., 2e-8)
        }
    }
}
#[test]
fn signed_yoy_projection_and_nominal_risk_match_independent_revaluations() {
    let (idx, _, h) = books();
    let sw = trade(
        &idx,
        false,
        CpiInterpolation::Linear,
        InflationSwapSide::PayInflation,
    )
    .unwrap();
    let d = dt(2024, 6, 15);
    let dates = SwapValuationDates::at(d);
    let hist = YoyHistory::Quoted(&h);
    let price = |r, f| {
        sw.price(
            d,
            hist,
            &FlatForwardCurve::new(d, r),
            &DayCounter::Act365Fixed,
            dates,
            0.026,
            0.0013,
            |m| Ok::<_, DatedYoySwapError>(interpolated(m, f)),
            None,
        )
        .unwrap()
        .npv
    };
    type J = Dual<2>;
    let dc = FlatForwardCurve::new(d, J::variable(0.031, 0));
    let v = sw
        .price(
            d,
            hist,
            &dc,
            &DayCounter::Act365Fixed,
            dates,
            J::from_value(0.026),
            J::from_value(0.0013),
            |m| Ok::<_, DatedYoySwapError>(interpolated(m, J::variable(0.036, 1))),
            None,
        )
        .unwrap();
    let eps = 1e-6;
    check(
        v.npv.d[0],
        (price(0.031 + eps, 0.036) - price(0.031 - eps, 0.036)) / (2. * eps),
        3e-5,
    );
    check(
        v.npv.d[1],
        (price(0.031, 0.036 + eps) - price(0.031, 0.036 - eps)) / (2. * eps),
        3e-5,
    );
}
