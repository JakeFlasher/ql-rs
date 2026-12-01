use ql_curves::{FlatForwardCurve, FrozenDiscount, SwapValuationDates};
use ql_fixed_income::{
    CpiBondDates, CpiBondPrincipal, DatedCpiBond, DatedCpiBondError, DatedCpiBondTerms,
};
use ql_inflation::*;
use ql_instruments::FixedBondPayments;
use ql_time::{
    BitsetCalendar, BusinessDayConvention as B, Date, DayCounter as Dc, Period, ScheduleBuilder,
};
use std::sync::Arc;
fn d(y: i32, m: u8, k: u8) -> Date {
    Date::from_ymd(y, m, k).unwrap()
}
fn near(a: f64, b: f64, t: f64) {
    assert!((a - b).abs() < t, "{a} vs {b}");
}
#[test]
fn three_zciis_quotes_reprice_and_hedge_a_separate_odd_first_linker() {
    let asof = d(2024, 3, 15);
    let base = d(2024, 1, 1);
    let dc = Dc::Act365Fixed;
    let nominal = FlatForwardCurve::new(asof, 0.037);
    let index = MonthlyCpiIndex::uk_rpi();
    let hist = MonthlyCpiHistory::try_new(
        &index,
        (0..=24)
            .map(|i| {
                (
                    cpi_month_offset(d(2022, 1, 1), i).unwrap(),
                    100. + f64::from(i) + 0.06 * f64::from((i % 4) * (i % 4)),
                )
            })
            .collect(),
    )
    .unwrap();
    let market = MonthlyZciisMarket {
        as_of: asof,
        history: &hist,
        discount: &nominal,
        discount_clock: &dc,
        dates: SwapValuationDates::at(asof),
    };
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let issue = d(2023, 12, 15);
    let sched = ScheduleBuilder::new(issue, d(2027, 8, 15), Period::Months(6), cal.clone())
        .convention(B::Unadjusted)
        .try_build()
        .unwrap();
    let data = [
        (
            CpiInterpolation::Flat,
            1_115_290.888_388_779,
            111.33150837407014,
            [53654.12123501301, 2201480.087125674, 1317281.8470047787],
        ),
        (
            CpiInterpolation::Linear,
            1_117_759.860_478_824,
            111.57798074826087,
            [53412.7342980355, 2209803.0623747036, 1336964.8144580424],
        ),
    ];
    for (style, pv, clean, dq) in data {
        let swaps = [d(2025, 6, 15), d(2026, 12, 1), d(2028, 9, 27)]
            .into_iter()
            .zip([0.018, 0.022, 0.026])
            .map(|(end, quote)| {
                let pay = cal.try_adjust(end, B::Following).unwrap();
                let trade = DatedZciis::resolve(
                    index.clone(),
                    DatedZciisTerms {
                        side: ZciisSide::PayFixed,
                        notional: 1.,
                        start: asof,
                        maturity: end,
                        fixed_payment: pay,
                        inflation_payment: pay,
                        day_counter: dc.clone(),
                        observation_lag_months: 3,
                        interpolation: style,
                    },
                )
                .unwrap();
                DatedZciisRateHelper::new(trade, quote, MonthlyZeroPillar::Dominant).unwrap()
            })
            .collect::<Vec<_>>();
        let fit = MonthlyZciisCalibration::fit(
            MonthlyZeroTerms {
                reference_date: asof,
                base_month: base,
                base_cpi: 124.,
                clock: dc.clone(),
                seasonality: None,
                extrapolation: MonthlyZeroExtrapolation::Linear,
            },
            &market,
            &swaps,
        )
        .unwrap();
        let c = fit
            .with_quote_seeds(&[[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
            .unwrap();
        assert_eq!(c.monthly_level(base).unwrap().d, [0.; 3]);
        let bond = DatedCpiBond::from_schedule(
            &sched,
            Period::Months(6),
            FixedBondPayments {
                calendar: &cal,
                convention: B::Following,
                payment_lag_days: 0,
                ex_coupon_days: Some((&cal, 7)),
                redemption_per_100: 100.,
            },
            DatedCpiBondTerms {
                index: index.clone(),
                issue_date: issue,
                face: 1e6,
                base_cpi: 115.,
                real_coupon_rate: 0.025,
                accrual_clock: dc.clone(),
                observation_lag_months: 3,
                interpolation: style,
                principal: CpiBondPrincipal::Full,
            },
        )
        .unwrap();
        let settle = bond.settlement_date(asof, &cal, 2).unwrap();
        let v = bond
            .price(
                asof,
                &hist,
                &FrozenDiscount(&nominal),
                &dc,
                CpiBondDates {
                    book: asof,
                    settlement: settle,
                    include_book_date_cash: false,
                },
                |m| {
                    c.monthly_level(m)
                        .map_err(|_| DatedCpiBondError::InvalidValue)
                },
            )
            .unwrap();
        near(v.book_npv.val, pv, 3e-8);
        near(v.nominal_quote.unwrap().clean_per_100.val, clean, 3e-11);
        for (s, oracle) in v.book_npv.d.into_iter().zip(dq) {
            near(s, oracle, 0.002);
        }
    }
}
