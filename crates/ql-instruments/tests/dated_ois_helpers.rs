use ql_ad::Dual;
use ql_curves::{
    DiscountCurve, FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex, SingleCurveHelper,
    YieldTermStructure, bootstrap_piecewise_curve_helpers,
};
use ql_instruments::{
    DatedOisRateHelper, DatedOisSwap, DatedOisTerms, OisPayment, OvernightConvention, SwapType,
};
use ql_time::{
    BitsetCalendar,
    BusinessDayConvention::{Following, ModifiedFollowing},
    Date,
    DateGenerationRule::Backward,
    DayCounter, Period, Schedule, ScheduleBuilder,
};
use std::sync::Arc;
fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}
fn reference() -> Date {
    d(2024, 6, 21)
}

fn helpers(shock: Option<usize>, external: bool) -> Vec<DatedOisRateHelper> {
    let origin = reference();
    let start = d(2024, 7, 1);
    let index = Arc::new(RateIndex::sofr());
    let cal = Arc::new(BitsetCalendar::us_sofr());
    let pay = OisPayment {
        calendar: &cal,
        convention: Following,
        lag_business_days: 2,
    };
    let discount = Arc::new(FlatForwardCurve::new(origin, 0.031));
    [Period::Months(3), Period::Years(1), Period::Years(2)]
        .into_iter()
        .enumerate()
        .map(|(i, mat)| {
            let end = cal
                .try_advance(start, mat, ModifiedFollowing, false)
                .unwrap();
            let schedule = |months| -> Schedule {
                ScheduleBuilder::new(start, end, Period::Months(months), cal.clone())
                    .convention(ModifiedFollowing)
                    .termination_convention(ModifiedFollowing)
                    .rule(Backward)
                    .try_build()
                    .unwrap()
            };
            let swap = DatedOisSwap::from_schedules(
                &schedule(6),
                &schedule(3),
                DatedOisTerms {
                    side: SwapType::Payer,
                    notional: 1.0,
                    index: index.clone(),
                    fixed_tenor: Period::Months(6),
                    overnight_tenor: Period::Months(3),
                    fixed_clock: DayCounter::Act360,
                    overnight_clock: DayCounter::Act360,
                    fixed_payment: pay,
                    overnight_payment: pay,
                    overnight_convention: OvernightConvention {
                        lookback_days: Some(2),
                        lockout_days: 1,
                        observation_shift: true,
                        ..Default::default()
                    },
                },
            )
            .unwrap();
            let q = [0.042, 0.0435, 0.039][i] + if shock == Some(i) { 0.0001 } else { 0. };
            let h = DatedOisRateHelper::try_new(
                swap,
                origin,
                IndexFixings::empty(&index),
                FixingPolicy::default(),
                DayCounter::Act365Fixed,
                0.0012,
                q,
            )
            .unwrap();
            if external {
                h.with_discount_curve(discount.clone(), DayCounter::Act365Fixed)
                    .unwrap()
            } else {
                h
            }
        })
        .collect()
}

fn fit(h: &[DatedOisRateHelper]) -> DiscountCurve<f64> {
    bootstrap_piecewise_curve_helpers(
        reference(),
        &h.iter()
            .map(|a| a as &dyn SingleCurveHelper)
            .collect::<Vec<_>>(),
    )
    .unwrap()
}
fn close(x: f64, y: f64, tol: f64) {
    assert!((x - y).abs() < tol, "{x} vs {y} (tol {tol})");
}

#[test]
fn dated_ois_helpers_reprice_cpp_native_quotes_at_the_last_relevant_date() {
    // Pinned QuantLib deb55dc, two-day payment lag, two-day shifted lookback and
    // one-day lockout. The reference is ACT/365F, the SOFR index ACT/360.
    for (external, shock, expected) in [
        (
            false,
            None,
            [
                0.988342834776729,
                0.957134825764923,
                0.925671793618149,
                0.996623316938584,
                0.98648604068137,
                0.946501428712919,
            ],
        ),
        (
            false,
            Some(0),
            [
                0.988314578043145,
                0.957134158165485,
                0.925670535080404,
                0.996615097584019,
                0.986459449646868,
                0.946500559070924,
            ],
        ),
        (
            false,
            Some(1),
            [
                0.988342834776729,
                0.957037379732432,
                0.925677435798518,
                0.996623316938584,
                0.986480154140878,
                0.946439200748786,
            ],
        ),
        (
            false,
            Some(2),
            [
                0.988342834776729,
                0.957134825764923,
                0.925479924894092,
                0.996623316938584,
                0.98648604068137,
                0.946435851086786,
            ],
        ),
        (
            true,
            None,
            [
                0.988342834776729,
                0.957072294334004,
                0.925583334161288,
                0.996623316938584,
                0.986482263334359,
                0.946430028215681,
            ],
        ),
        (
            true,
            Some(0),
            [
                0.988314578043145,
                0.957071667116851,
                0.925582150657174,
                0.996615097584019,
                0.986455674838433,
                0.946429210799499,
            ],
        ),
        (
            true,
            Some(1),
            [
                0.988342834776729,
                0.956974147128902,
                0.92558853886382,
                0.996623316938584,
                0.986476334070554,
                0.946367189794612,
            ],
        ),
        (
            true,
            Some(2),
            [
                0.988342834776729,
                0.957072294334004,
                0.925390346075238,
                0.996623316938584,
                0.986482263334359,
                0.946364066655076,
            ],
        ),
    ] {
        let h = helpers(shock, external);
        let c = fit(&h);
        for (i, pillar) in [d(2024, 10, 3), d(2025, 7, 3), d(2026, 7, 6)]
            .into_iter()
            .enumerate()
        {
            assert_eq!(h[i].latest_relevant_date(), pillar);
            close(c.discounts[i], expected[i], 2e-11);
            close(h[i].implied_quote(&c).unwrap(), h[i].quote_value(), 2e-12);
        }
        for (i, days) in [30., 120., 500.].into_iter().enumerate() {
            close(c.discount_factor(days / 365.), expected[i + 3], 2e-11);
        }
    }
}

#[test]
fn arbitrary_projection_seeds_match_recalculation_in_both_discounting_modes() {
    let seed = [0.12, -0.21, 0.08];
    for external in [false, true] {
        let h = helpers(None, external);
        let h = &h[2];
        let ts = vec![0.3, 1.1, 2.1];
        let node = [0.987, 0.95, 0.91];
        let eps = 1e-5;
        let reprice = |sign: f64| {
            h.residual_curve(&DiscountCurve::new(
                reference(),
                ts.clone(),
                node.iter()
                    .zip(seed)
                    .map(|(a, b)| a + sign * eps * b)
                    .collect(),
            ))
        };
        let jet = DiscountCurve::new(
            reference(),
            ts.clone(),
            node.into_iter()
                .zip(seed)
                .map(|(val, b)| Dual { val, d: [b] })
                .collect(),
        );
        let r = h.residual_curve_dual(&jet);
        close(r.val, reprice(0.), 2e-13);
        close(r.d[0], (reprice(1.) - reprice(-1.)) / (2. * eps), 2e-9);
        assert!(r.d[0].abs() > 1e-3);
    }
}

#[test]
fn fixed_but_unpaid_swap_is_not_a_projection_quote() {
    let cal = Arc::new(BitsetCalendar::us_sofr());
    let index = Arc::new(RateIndex::sofr());
    let end = d(2024, 7, 12);
    let asof = d(2024, 7, 15);
    let schedule = ScheduleBuilder::new(d(2024, 7, 1), end, Period::Months(1), cal.clone())
        .rule(Backward)
        .convention(Following)
        .try_build()
        .unwrap();
    let pay = OisPayment {
        calendar: &cal,
        convention: Following,
        lag_business_days: 2,
    };
    let history = IndexFixings::try_new(
        &index,
        (1..12)
            .filter(|i| cal.is_business_day(d(2024, 7, *i)))
            .map(|i| (d(2024, 7, i), 0.03 + f64::from(i) * 0.0001))
            .collect(),
    )
    .unwrap();
    let swap = DatedOisSwap::from_schedules(
        &schedule,
        &schedule,
        DatedOisTerms {
            side: SwapType::Payer,
            notional: 1e6,
            index: index.clone(),
            fixed_tenor: Period::Months(1),
            overnight_tenor: Period::Months(1),
            fixed_clock: DayCounter::Act360,
            overnight_clock: DayCounter::Act360,
            fixed_payment: pay,
            overnight_payment: pay,
            overnight_convention: OvernightConvention::default(),
        },
    )
    .unwrap();
    let helper = |q| {
        DatedOisRateHelper::try_new(
            swap.clone(),
            asof,
            history.clone(),
            FixingPolicy::default(),
            DayCounter::Act365Fixed,
            0.002,
            q,
        )
        .unwrap()
    };
    let t = helper(0.).pillar_time(asof);
    let curve = |x| DiscountCurve::new(asof, vec![t], vec![x]);
    let q = helper(0.).implied_quote(&curve(1.)).unwrap();
    for quote in [q.next_down(), q, q.next_up()] {
        let h = helper(quote);
        for df in [0.2, 1.2, 1e-300] {
            assert_eq!(h.implied_quote(&curve(df)).unwrap(), q);
        }
        assert!(bootstrap_piecewise_curve_helpers(asof, &[&h]).is_err());
    }
}
