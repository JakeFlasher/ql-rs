use ql_ad::Dual;
use ql_curves::{
    DiscountCurve, FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex, SingleCurveHelper,
    YieldTermStructure, bootstrap_piecewise_curve_helpers,
};
use ql_instruments::{
    DatedFraRateHelper, DatedIborSwap, DatedIborSwapRateHelper, DatedIborSwapTerms, FraForecast,
    IborCouponConvention, IborCouponForecast, SwapPayment, SwapType,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention::ModifiedFollowing, Date, DateGenerationRule::Backward,
    DayCounter, Period, ScheduleBuilder,
};
use std::sync::Arc;

fn d(y: i32, m: u8, dd: u8) -> Date {
    Date::from_ymd(y, m, dd).unwrap()
}
fn as_of() -> Date {
    d(2024, 5, 15)
}
fn index() -> Arc<RateIndex> {
    Arc::new(RateIndex::euribor(Period::Months(3)).unwrap())
}
fn swap(index: &Arc<RateIndex>, end: Date, indexed: bool) -> DatedIborSwap {
    let cal = Arc::new(BitsetCalendar::target());
    let sched = |months| {
        ScheduleBuilder::new(d(2024, 5, 17), end, Period::Months(months), cal.clone())
            .convention(ModifiedFollowing)
            .termination_convention(ModifiedFollowing)
            .rule(Backward)
            .try_build()
            .unwrap()
    };
    let pay = SwapPayment {
        calendar: &cal,
        convention: ModifiedFollowing,
        lag_business_days: 0,
    };
    DatedIborSwap::from_schedules(
        &sched(6),
        &sched(3),
        DatedIborSwapTerms {
            side: SwapType::Payer,
            notional: 1.0,
            index: index.clone(),
            fixed_tenor: Period::Months(6),
            float_tenor: Period::Months(3),
            fixed_clock: DayCounter::Act365Fixed,
            float_clock: DayCounter::Act360,
            fixed_payment: pay,
            float_payment: pay,
            coupon_convention: IborCouponConvention {
                forecast: if indexed {
                    IborCouponForecast::Indexed
                } else {
                    IborCouponForecast::AtPar
                },
                ..Default::default()
            },
        },
    )
    .unwrap()
}
fn swap_helper(
    swap: DatedIborSwap,
    quote: f64,
    spread: f64,
    external: bool,
) -> DatedIborSwapRateHelper {
    let h = DatedIborSwapRateHelper::try_new(
        swap,
        as_of(),
        IndexFixings::empty(&index()),
        FixingPolicy::default(),
        DayCounter::Act365Fixed,
        spread,
        quote,
    )
    .unwrap();
    if external {
        h.with_discount_curve(
            Arc::new(FlatForwardCurve::new(as_of(), 0.024)),
            DayCounter::Act365Fixed,
        )
        .unwrap()
    } else {
        h
    }
}

fn close(x: f64, expected: f64, tol: f64) {
    assert!((x - expected).abs() < tol, "got {x}, expected {expected}");
}

// QuantLib deb55dc: last-relevant DFs of two FRAs and two swaps, then a 500-day
// interpolated DF. Per book: base, followed by an independent +1bp per quote.
#[rustfmt::skip]
const DFS: [[[f64; 5]; 5]; 4] = [
    [ // own discount, at par
        [0.989967276114675, 0.980254047673155, 0.958842107529570, 0.917145961637290, 0.943622112326143],
        [0.989941137034852, 0.980228165061699, 0.958842108514899, 0.917145981633832, 0.943622120351158],
        [0.989967276114675, 0.980229512763129, 0.958842619106976, 0.917146469414496, 0.943622622613380],
        [0.989967276114675, 0.980254047673155, 0.958746617226988, 0.917148947846345, 0.943563062865670],
        [0.989967276114675, 0.980254047673155, 0.958842107529570, 0.916962018949050, 0.943553997763554],
    ],
    [ // own discount, indexed
        [0.989967276114675, 0.980148367578792, 0.958843389457845, 0.917148437192672, 0.943623836522857],
        [0.989941137034852, 0.980122487757707, 0.958843387367452, 0.917148454243774, 0.943623841519681],
        [0.989967276114675, 0.980123568409134, 0.958843897765837, 0.917148941837774, 0.943624343590769],
        [0.989967276114675, 0.980148367578792, 0.958747910555846, 0.917151428535626, 0.943564796114838],
        [0.989967276114675, 0.980148367578792, 0.958843389457845, 0.916964505444571, 0.943555726071099],
    ],
    [ // external discount, at par
        [0.989967276114675, 0.980254047673155, 0.958764664792148, 0.916996210302267, 0.943517876757290],
        [0.989941137034852, 0.980228165061699, 0.958764480931998, 0.916996034451960, 0.943517695820983],
        [0.989967276114675, 0.980229512763129, 0.958764851899120, 0.916996389257949, 0.943518060888788],
        [0.989967276114675, 0.980254047673155, 0.958669041034511, 0.916997863831176, 0.943458251613355],
        [0.989967276114675, 0.980254047673155, 0.958764664792148, 0.916812953279213, 0.943450012529488],
    ],
    [ // external discount, indexed
        [0.989967276114675, 0.980148367578792, 0.958765923611242, 0.916998666624940, 0.943519579299411],
        [0.989941137034852, 0.980122487757707, 0.958765737135402, 0.916998488272653, 0.943519395788921],
        [0.989967276114675, 0.980123568409134, 0.958766108708962, 0.916998843659146, 0.943519761453699],
        [0.989967276114675, 0.980148367578792, 0.958670309695420, 0.917000323999462, 0.943459961749158],
        [0.989967276114675, 0.980148367578792, 0.958765923611242, 0.916815420351585, 0.943451719112055],
    ],
];

#[test]
fn quantlib_mixed_fra_and_swap_books_reprice_after_each_market_quote_bump() {
    let index = index();
    for (case, book) in DFS.iter().enumerate() {
        let (indexed, external) = (case % 2 == 1, case >= 2);
        let mode = if indexed {
            FraForecast::Indexed
        } else {
            FraForecast::Par
        };
        let clock = DayCounter::Act365Fixed;
        for (scenario, expected) in book.iter().enumerate() {
            let base = [0.038, 0.0392, 0.042, 0.0435];
            let quote = |j: usize| base[j] + if scenario == j + 1 { 1e-4 } else { 0. };
            let fras = [0, 1].map(|j| {
                DatedFraRateHelper::months(
                    index.clone(),
                    as_of(),
                    3 * j as u32,
                    mode,
                    clock.clone(),
                    quote(j),
                )
                .unwrap()
            });
            let swaps = [2, 3].map(|j| {
                swap_helper(
                    swap(&index, d(2023 + j as i32, 5, 17), indexed),
                    quote(j),
                    0.,
                    external,
                )
            });
            let helpers: [&dyn SingleCurveHelper; 4] = [&fras[0], &fras[1], &swaps[0], &swaps[1]];
            let c = bootstrap_piecewise_curve_helpers(as_of(), &helpers).unwrap();
            assert_eq!(fras[0].earliest_date(), d(2024, 5, 17));
            assert_eq!(fras[1].earliest_date(), d(2024, 8, 19));
            assert_eq!(fras[0].maturity_date(), d(2024, 8, 19));
            assert_eq!(fras[1].maturity_date(), d(2024, 11, 18));
            let pillars = [
                d(2024, 8, 19),
                d(2024, 11, if indexed { 19 } else { 18 }),
                d(2025, 5, 19),
                d(2026, 5, 18),
            ];
            for (j, (h, date)) in helpers.into_iter().zip(pillars).enumerate() {
                let t = clock.year_fraction(as_of(), date, None, None);
                assert_eq!(h.pillar_time(as_of()), t);
                close(c.discount_factor(t), expected[j], 2e-11);
                close(h.residual_curve(&c) + h.quote_value(), quote(j), 2e-12);
            }
            close(c.discount_factor(500. / 365.), expected[4], 2e-11);
        }
    }
}

#[test]
fn swap_helper_node_delta_includes_only_the_live_curves() {
    let swap = swap(&index(), d(2026, 5, 17), true);
    let (times, nodes, seeds) = ([0.3, 1.1, 2.1], [0.984, 0.946, 0.911], [0.26, -0.62, 0.37]);
    let slope = [false, true].map(|external| {
        let h = swap_helper(swap.clone(), 0.036, 0.0023, external);
        let trial = |shift: f64| {
            DiscountCurve::new(
                as_of(),
                times.to_vec(),
                nodes
                    .iter()
                    .zip(seeds)
                    .map(|(value, seed)| value + shift * seed)
                    .collect(),
            )
        };
        let jet = DiscountCurve::new(
            as_of(),
            times.to_vec(),
            nodes
                .into_iter()
                .zip(seeds)
                .map(|(val, seed)| Dual { val, d: [seed] })
                .collect(),
        );
        let r = h.residual_curve_dual(&jet);
        let eps = 1e-5;
        close(r.val, h.residual_curve(&trial(0.)), 1e-13);
        close(
            r.d[0],
            (h.residual_curve(&trial(eps)) - h.residual_curve(&trial(-eps))) / (2. * eps),
            2e-9,
        );
        r.d[0]
    });
    assert!((slope[1] - slope[0]).abs() > 1e-3);
}

#[test]
fn known_coupon_alone_cannot_identify_a_projection_pillar() {
    let index = index();
    let trade = swap(&index, d(2024, 8, 17), true);
    let fixing = IndexFixings::try_new(&index, vec![(d(2024, 5, 15), 0.027)]).unwrap();
    let today = d(2024, 5, 20);
    let helper = |quote| {
        DatedIborSwapRateHelper::try_new(
            trade.clone(),
            today,
            fixing.clone(),
            FixingPolicy::default(),
            DayCounter::Act365Fixed,
            0.0012,
            quote,
        )
        .unwrap()
    };
    let t = helper(0.).pillar_time(today);
    let q = helper(0.)
        .implied_quote(&DiscountCurve::new(today, vec![t], vec![1.]))
        .unwrap();
    for quote in [q.next_down(), q, q.next_up()] {
        let h = helper(quote);
        for df in [0.2, 1.2, 1e-300] {
            let residual = h.residual_curve_dual(&DiscountCurve::new(
                today,
                vec![t],
                vec![Dual { val: df, d: [0.7] }],
            ));
            assert_eq!(residual.val, q - quote);
            assert_eq!(residual.d[0], 0.);
        }
        assert!(bootstrap_piecewise_curve_helpers(today, &[&h]).is_err());
    }
}

#[test]
fn spot_curve_helpers_use_separate_fixing_and_cash_cutoffs() {
    let index = index();
    let fwd_clock = DayCounter::Act365Fixed;
    let spot = d(2024, 5, 17);
    let spot_curve = FlatForwardCurve::new(spot, 0.047);
    let trade = swap(&index, d(2025, 5, 17), true);
    // QuantLib deb55dc: ACT/365F spot projection, external ACT/360 discount.
    // On the first fixed payment date, earlier coupons no longer enter the quote.
    for (known, own, external) in [
        (false, 0.047561288642466074, 0.04742536036602195),
        (true, 0.0407466897196072, 0.040686698523554846),
    ] {
        let observations = if known {
            vec![(as_of(), 0.021)]
        } else {
            vec![]
        };
        let h = DatedIborSwapRateHelper::try_new(
            trade.clone(),
            as_of(),
            IndexFixings::try_new(&index, observations).unwrap(),
            FixingPolicy::default(),
            fwd_clock.clone(),
            0.,
            0.04,
        )
        .unwrap();
        close(h.implied_quote(&spot_curve).unwrap(), own, 2e-14);
        for (settle, quote) in [(spot, external), (d(2024, 11, 18), 0.047421822553469765)] {
            let ext = h
                .clone()
                .with_discount_curve(
                    Arc::new(FlatForwardCurve::new(settle, 0.024)),
                    DayCounter::Act360,
                )
                .unwrap();
            close(ext.implied_quote(&spot_curve).unwrap(), quote, 2e-14);
        }
        // A trial curve starting after the first deposit's value date is usable
        // only when today's fixing makes that particular forecast unnecessary.
        let late = FlatForwardCurve::new(spot.add_days(3), 0.047);
        assert_eq!(h.implied_quote(&late).is_ok(), known);
        assert!(
            h.with_discount_curve(
                Arc::new(FlatForwardCurve::new(d(2025, 5, 19), 0.024)),
                DayCounter::Act360,
            )
            .is_err()
        );
    }
    let expired = swap(&index, d(2024, 7, 2), true);
    assert!(expired.latest_relevant_date() > d(2024, 7, 2));
    assert!(
        DatedIborSwapRateHelper::try_new(
            expired,
            d(2024, 7, 2),
            IndexFixings::empty(&index),
            FixingPolicy::default(),
            fwd_clock,
            0.,
            0.04,
        )
        .is_err()
    );
}
