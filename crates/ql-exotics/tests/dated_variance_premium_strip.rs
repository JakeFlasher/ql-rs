use ql_exotics::*;
use ql_instruments::*;
use ql_time::{BitsetCalendar, Date, DayCounter};
use std::sync::Arc;
fn a() -> Date {
    Date::from_ymd(2025, 1, 2).unwrap()
}
fn day(d: i32) -> Date {
    a().add_days(d)
}
fn idx() -> DatedEquityIndex {
    DatedEquityIndex::price_index("equity", Arc::new(BitsetCalendar::null_calendar())).unwrap()
}
fn cfg(t: f64) -> VarianceStripAccuracy {
    VarianceStripAccuracy {
        absolute_tolerance: t,
        ..Default::default()
    }
}
fn sheet(
    e: i32,
    f: f64,
    d: f64,
    quotes: &[(f64, bool, f64)],
    tol: f64,
) -> Result<DatedVariancePremiumStrip, VarianceStripError> {
    let payment = day(e + 2);
    let dc = EquityDiscountCurve::new(a(), DayCounter::Act365Fixed, vec![(payment, d)]).unwrap();
    let data: Vec<_> = quotes
        .iter()
        .map(|&(strike, is_call, pv)| EuropeanVariancePremium {
            strike,
            is_call,
            pv,
            notional: 1.,
        })
        .collect();
    DatedVariancePremiumStrip::new(
        VarianceStripBasis {
            index: idx(),
            as_of: a(),
            fixing: day(e),
            payment,
            premium_npv_date: a(),
            forward: f,
        },
        &data,
        VarianceStripSupport::default(),
        &dc,
        tol,
    )
}
fn covers(lo: f64, hi: f64, v: f64, e: f64) {
    assert!(
        lo <= v + e && v - e <= hi,
        "[{lo:.17e},{hi:.17e}] vs {v:.17e}"
    );
}
fn near(a: f64, b: f64, e: f64) {
    assert!((a - b).abs() <= e, "{a:.17e} vs {b:.17e}");
}
fn books(left: bool) -> DatedVariancePremiumStrip {
    let mut z = vec![
        (75., false, 5.),
        (80., false, 6.),
        (100., true, 10.),
        (110., true, 2.),
        (112.5, true, 0.),
    ];
    if left {
        z.push((25., false, 0.));
    }
    sheet(365, 100., 1., &z, 0.).unwrap()
}
#[test]
fn the_actual_finite_strip_is_not_a_fair_log_contract() {
    let s = books(false);
    let b = s.log_variation_bounds(None, cfg(2e-8)).unwrap();
    let min = -2. * (0.2 * 0.5_f64.ln() + 0.8 * 1.125_f64.ln());
    covers(b.minimum.outer, b.minimum.inner, min, 2e-16);
    assert!(b.minimum.outer > 0.088805 && b.minimum.inner - b.minimum.outer <= 2.01e-8);
    assert_eq!(b.maximum.attainment, StripAttainment::Unbounded);
    assert_eq!(b.maximum.outer, f64::INFINITY);
    let rich = b.minimum.witness.end.spread_left_tail(&s, 1e-40).unwrap();
    for (p, t) in rich.premiums(&s).unwrap().iter().zip([5., 6., 10., 2., 0.]) {
        near(*p, t, 1e-14);
    }
    let actual: f64 = rich
        .atoms()
        .unwrap()
        .iter()
        .map(|(x, p)| p * (-2. * x.ln()))
        .sum();
    assert!(actual > 1.);
    let h = b.minimum.hedge.as_ref().unwrap();
    near(h.original_cost(None, &s).unwrap(), b.minimum.outer, 2e-15);
    let floor = books(true);
    let r = floor.log_variation_bounds(None, cfg(1e-7)).unwrap();
    let max = -2. * (0.1 * 0.25_f64.ln() + 0.1 * 0.75_f64.ln() + 0.8 * 1.125_f64.ln());
    covers(r.maximum.inner, r.maximum.outer, max, 2e-16);
    assert_eq!(r.maximum.attainment, StripAttainment::Attained);
}
#[test]
fn finite_upper_can_be_an_unattained_price_in_original_currency() {
    let s = sheet(365, 120., 0.9, &[(60., false, 0.), (120., true, 27.)], 0.).unwrap();
    let r = s.log_variation_bounds(None, cfg(2e-8)).unwrap();
    covers(r.minimum.outer, r.minimum.inner, 0.2535933070127709, 4e-16);
    covers(r.maximum.inner, r.maximum.outer, 2_f64.ln(), 4e-16);
    assert_eq!(r.maximum.attainment, StripAttainment::OnlyLimit);
    assert!(r.maximum.inner < 2_f64.ln());
    assert_eq!(r.maximum.witness.end.premiums(&s).unwrap(), [0., 27.]);
    let (perm, fixed) = (day(10), day(365));
    let t = DatedVarianceSwap::from_quote(
        idx(),
        VarianceObservations::Continuous {
            start: day(-8),
            end: fixed,
        },
        day(372),
        VarianceAnnualization::Elapsed(DayCounter::Act365Fixed),
        VarianceTradeQuote::VolatilityVega {
            strike_vol_points: 20.,
            signed_vega: -2000.,
        },
    )
    .unwrap();
    let d = EquityDiscountCurve::new(
        a(),
        DayCounter::Act365Fixed,
        vec![(perm, 0.97), (day(367), 0.9), (day(372), 0.92)],
    )
    .unwrap();
    let dates = SwapValuationDates {
        npv_date: perm,
        ..SwapValuationDates::at(a())
    };
    let ix = idx();
    let hist = VarianceHistory::QuadraticVariation {
        from: day(-8),
        through: a(),
        variation: 0.012,
        index: &ix,
    };
    let mark = t
        .price_from_premium_strips(a(), dates, &d, hist, None, Some(&s), cfg(0.01))
        .unwrap();
    let mul = |x: f64| -(5000. * (0.012 + x) * 365. / 373. / 20. - 10.) * 2000. * (0.92 / 0.97);
    covers(
        mark.npv.lower,
        mark.npv.lower_witness,
        mul(2_f64.ln()),
        2e-10,
    );
    covers(
        mark.npv.upper_witness,
        mark.npv.upper,
        mul(0.2535933070127709),
        2e-10,
    );
    assert_eq!(mark.npv.lower_attainment, StripAttainment::OnlyLimit);
}
#[test]
fn forward_log_cash_needs_the_martingale_not_lower_minus_lower() {
    let early = sheet(90, 118., 0.95, &[(59., false, 0.), (177., true, 0.)], 0.).unwrap();
    let late = sheet(
        360,
        120.,
        0.9,
        &[(60., false, 0.), (180., true, 0.), (120., true, 27.)],
        1e-13,
    )
    .unwrap();
    let r = late.log_variation_bounds(Some(&early), cfg(1e-7)).unwrap();
    near(r.minimum.outer, 0., 0.);
    near(r.minimum.inner, 0., 0.);
    covers(r.maximum.inner, r.maximum.outer, (4_f64 / 3.).ln(), 1e-14);
    for e in [&r.minimum, &r.maximum] {
        let v = e.witness.coupling().unwrap();
        near(v.iter().map(|p| p.joint_probability).sum(), 1., 3e-15);
    }
    assert!(
        r.minimum
            .witness
            .coupling()
            .unwrap()
            .iter()
            .all(|p| p.start_ratio == p.terminal_ratio)
    );
}
#[test]
fn different_quoted_strikes_imply_two_coupled_nontrivial_endpoints() {
    // Early: [5/8,11/8] and P(7/8)=5/128. Late: exactly [.5,1,1.5]
    // with probabilities [1/8,3/4,1/8]. Independent marginal bounds admit zero.
    let early = sheet(
        90,
        128.,
        1.,
        &[(80., false, 0.), (112., false, 5.), (176., true, 0.)],
        0.,
    )
    .unwrap();
    let late = sheet(
        360,
        128.,
        1.,
        &[
            (64., false, 0.),
            (96., false, 4.),
            (128., true, 8.),
            (160., true, 4.),
            (192., true, 0.),
        ],
        0.,
    )
    .unwrap();
    let r = late.log_variation_bounds(Some(&early), cfg(3e-8)).unwrap();
    let early_quotes = [(80., false, 0.), (112., false, 5.), (176., true, 0.)];
    let wrong_start = sheet(89, 128., 1., &early_quotes, 0.).unwrap();
    let missing_strike = sheet(90, 128., 1., &[early_quotes[0], early_quotes[2]], 0.).unwrap();
    let collapsed = sheet(90, 128., 1., &[(128., false, 0.)], 0.).unwrap();
    let other_calendar = DatedVariancePremiumStrip::new(
        VarianceStripBasis {
            index: DatedEquityIndex::price_index(
                "equity",
                Arc::new(BitsetCalendar::weekend_only()),
            )
            .unwrap(),
            ..early.basis().clone()
        },
        &early_quotes.map(|(strike, is_call, pv)| EuropeanVariancePremium {
            strike,
            is_call,
            pv,
            notional: 1.,
        }),
        VarianceStripSupport::default(),
        &EquityDiscountCurve::new(a(), DayCounter::Act365Fixed, vec![(day(92), 1.)]).unwrap(),
        0.,
    )
    .unwrap();
    for x in [&r.minimum, &r.maximum] {
        let hedge = x.hedge.as_ref().unwrap();
        for start in [
            None,
            Some(&wrong_start),
            Some(&missing_strike),
            Some(&collapsed),
            Some(&other_calendar),
        ] {
            assert!(matches!(
                hedge.original_cost(start, &late),
                Err(VarianceStripError::Window)
            ));
        }
        assert!(matches!(
            hedge.holdings(&wrong_start, true),
            Err(VarianceStripError::Window)
        ));
        assert!(matches!(
            hedge.reset_strategy_at_price(&wrong_start, 112.),
            Err(VarianceStripError::Window)
        ));
        let reset = hedge.reset_strategy_at_price(&early, 112.).unwrap();
        assert_eq!(reset, hedge.reset_strategy(0.875).unwrap());
    }
    covers(
        r.minimum.outer,
        r.minimum.inner,
        0.022849915640798413,
        4e-15,
    );
    covers(r.maximum.inner, r.maximum.outer, 0.04029655732218164, 4e-15);
    assert!(r.minimum.outer > 0.02284);
    assert_eq!(r.maximum.attainment, StripAttainment::Attained);
    for e in [&r.minimum, &r.maximum] {
        let p = e.witness.coupling().unwrap();
        for (x, w) in e.witness.start.as_ref().unwrap().atoms().unwrap() {
            near(
                p.iter()
                    .filter(|v| v.start_ratio == x)
                    .map(|p| p.terminal_ratio * p.joint_probability)
                    .sum(),
                x * w,
                2e-14,
            );
        }
        near(
            e.hedge
                .as_ref()
                .unwrap()
                .original_cost(Some(&early), &late)
                .unwrap(),
            e.outer,
            4e-15,
        );
    }
}
#[test]
fn an_unreachable_tail_is_not_a_feasible_global_market() {
    let early = sheet(90, 128., 0.5, &[(160., true, 8.)], 0.).unwrap();
    let later = |c| sheet(360, 256., 0.25, &[(256., true, c)], 0.).unwrap();
    assert!(matches!(
        later(8.).log_variation_bounds(Some(&early), cfg(1e-6)),
        Err(VarianceStripError::CalendarArbitrage)
    ));
    let v = later(8_f64.next_up())
        .log_variation_bounds(Some(&early), cfg(1e-6))
        .unwrap();
    near(v.minimum.outer, 0., 0.);
    assert_eq!(v.maximum.outer, f64::INFINITY);
    let e = sheet(90, 128., 0.5, &[(64., false, 8.)], 0.).unwrap();
    let l = sheet(360, 256., 0.25, &[(256., false, 16.)], 0.).unwrap();
    assert!(matches!(
        l.log_variation_bounds(Some(&e), cfg(1e-6)),
        Err(VarianceStripError::CalendarArbitrage)
    ));
}
#[test]
fn contradictory_premiums_are_not_a_numerical_price_fit() {
    assert!(matches!(
        sheet(
            365,
            100.,
            1.,
            &[(90., true, 12.), (100., true, 12.), (110., true, 12.)],
            0.
        ),
        Err(VarianceStripError::InconsistentPremiums)
    ));
    let x = books(false);
    assert!(matches!(
        x.log_variation_bounds(
            None,
            VarianceStripAccuracy {
                max_nodes: 2,
                ..cfg(1e-10)
            }
        ),
        Err(VarianceStripError::Resolution)
    ));
    let t = DatedVarianceSwap::new(
        idx(),
        VarianceObservations::Sampled(vec![day(1), day(2)]),
        day(3),
        VarianceAnnualization::ReturnsPerYear(252.),
        0.04,
        100.,
    )
    .unwrap();
    let d = EquityDiscountCurve::new(a(), DayCounter::Act365Fixed, vec![(day(3), 1.)]).unwrap();
    assert!(matches!(
        t.price_from_premium_strips(
            a(),
            SwapValuationDates::at(a()),
            &d,
            VarianceHistory::None,
            None,
            Some(&x),
            cfg(1e-5)
        ),
        Err(VarianceStripError::Window)
    ));
    assert_eq!(
        t.price_from_premium_strips(
            day(3),
            SwapValuationDates::at(day(3)),
            &d,
            VarianceHistory::None,
            None,
            None,
            cfg(1e-5)
        )
        .unwrap()
        .npv
        .lower,
        0.
    );
}

#[test]
fn the_issued_hedge_reprices_raw_lots_and_changes_holder_at_the_first_exit() {
    let a_sheet = sheet(
        90,
        128.,
        1.,
        &[(80., false, 0.), (112., false, 5.), (176., true, 0.)],
        0.,
    )
    .unwrap();
    let b_sheet = sheet(
        360,
        128.,
        1.,
        &[
            (64., false, 0.),
            (96., false, 4.),
            (128., true, 8.),
            (160., true, 4.),
            (192., true, 0.),
        ],
        0.,
    )
    .unwrap();
    let discount = EquityDiscountCurve::new(
        a(),
        DayCounter::Act365Fixed,
        vec![(day(92), 1.), (day(362), 1.), (day(370), 0.875)],
    )
    .unwrap();
    let signed = 10000.;
    let t = DatedVarianceSwap::new(
        idx(),
        VarianceObservations::Continuous {
            start: day(90),
            end: day(360),
        },
        day(370),
        VarianceAnnualization::Elapsed(DayCounter::Act360),
        0.03125,
        signed,
    )
    .unwrap();
    let z = t
        .price_from_premium_strips(
            a(),
            SwapValuationDates::at(a()),
            &discount,
            VarianceHistory::None,
            Some(&a_sheet),
            Some(&b_sheet),
            cfg(0.0007),
        )
        .unwrap();
    covers(z.npv.lower, z.npv.lower_witness, -6.855150859, 1e-8);
    covers(z.npv.upper_witness, z.npv.upper, 196.68900209, 1e-8);
    let eval = |book: &DatedStripHoldings, x: f64, q: &[(f64, bool, f64)]| {
        book.cash
            + book.index_units * 128. * x
            + book
                .option_positions
                .iter()
                .zip(q)
                .map(|(n, (k, c, _))| n * ((if *c { 1. } else { -1. }) * (x * 128. - k)).max(0.))
                .sum::<f64>()
    };
    let aa = [(80., false, 0.), (112., false, 5.), (176., true, 0.)];
    let bb = [
        (64., false, 0.),
        (96., false, 4.),
        (128., true, 8.),
        (160., true, 4.),
        (192., true, 0.),
    ];
    for (low, h, price) in [
        (true, z.lower_hedge.as_ref().unwrap(), z.npv.lower),
        (false, z.upper_hedge.as_ref().unwrap(), z.npv.upper),
    ] {
        near(h.original_npv, price, 3e-10);
        let b1 = h.first.as_ref().unwrap();
        let reprice = |v: &DatedStripHoldings, q: &[(f64, bool, f64)]| {
            v.cash
                + v.index_units * 128.
                + v.option_positions
                    .iter()
                    .zip(q)
                    .map(|(n, t)| n * t.2)
                    .sum::<f64>()
        };
        near(
            reprice(b1, &aa) + reprice(&h.last, &bb) + 0.875 * h.fixed_cash_at_swap_payment,
            price,
            2e-10,
        );
        for x in [0.625, 0.77, 0.875, 1.005, 1.17, 1.375] {
            let strategy = h.reset_strategy(x).unwrap();
            near(
                h.log_replication_holding(x).unwrap(),
                2. * signed / 0.75 / x,
                2e-10,
            );
            for y in [0.5, 0.62, 0.87, 1.08, 1.23, 1.39, 1.5] {
                let hit = if y > x {
                    strategy.upper_exit.filter(|(v, _)| *v <= y)
                } else {
                    strategy.lower_exit.filter(|(v, _)| *v >= y)
                };
                let gain = hit.map_or_else(
                    || strategy.initial_stock * (y - x),
                    |(k, n)| strategy.initial_stock * (k - x) + n * (y - k),
                );
                let cash = (eval(b1, x, &aa) + eval(&h.last, y, &bb)) / 0.875
                    + h.fixed_cash_at_swap_payment
                    + gain;
                let target = signed * (-2. * (y / x).ln() / 0.75 - 0.03125);
                assert!(
                    if low {
                        cash <= target + 1e-8
                    } else {
                        cash >= target - 1e-8
                    },
                    "hedge {low} {x} {y} {cash} {target}"
                );
            }
        }
    }
    let different =
        EquityDiscountCurve::new(a(), DayCounter::Act365Fixed, vec![(day(370), 0.8)]).unwrap();
    assert!(matches!(
        t.price_from_premium_strips(
            a(),
            SwapValuationDates::at(a()),
            &different,
            VarianceHistory::None,
            Some(&a_sheet),
            Some(&b_sheet),
            cfg(0.1)
        ),
        Err(VarianceStripError::Window)
    ));
}
#[test]
fn an_exactly_identified_tiny_variance_keeps_its_monetary_scale() {
    let u = 2_f64.powi(-45);
    let s = sheet(
        365,
        1.,
        1.,
        &[(1. - u, false, 0.), (1., true, u / 2.), (1. + u, true, 0.)],
        0.,
    )
    .unwrap();
    let truth = -(-u * u).ln_1p();
    let r = s.log_variation_bounds(None, cfg(1e-40)).unwrap();
    near(r.minimum.outer / truth, 1., 5e-16);
    near(r.maximum.outer / truth, 1., 5e-16);
    let n = 2_f64.powi(99);
    let swap = DatedVarianceSwap::new(
        idx(),
        VarianceObservations::Continuous {
            start: a(),
            end: day(365),
        },
        day(367),
        VarianceAnnualization::Elapsed(DayCounter::Act365Fixed),
        u * u,
        n,
    )
    .unwrap();
    let d = EquityDiscountCurve::new(a(), DayCounter::Act365Fixed, vec![(day(367), 1.)]).unwrap();
    let v = swap
        .price_from_premium_strips(
            a(),
            SwapValuationDates::at(a()),
            &d,
            VarianceHistory::None,
            None,
            Some(&s),
            cfg(1e-28),
        )
        .unwrap();
    let expected = (u * u).powi(2) * n / 2.;
    assert!(v.npv.lower > 0.);
    near(v.npv.lower / expected, 1., 5e-15);
    near(v.npv.upper / expected, 1., 5e-15);
}

#[test]
fn premium_roundoff_is_reported_without_erasing_a_proven_support_bound() {
    let q = [
        (25., false, 0.),
        (75., false, 5.),
        (80., false, 6.),
        (100., true, 10.),
        (100., false, 10_f64.next_up()),
        (110., true, 2.),
        (112.5, true, 0.),
    ];
    assert!(matches!(
        sheet(365, 100., 1., &q, 0.),
        Err(VarianceStripError::InconsistentPremiums)
    ));
    let m = sheet(365, 100., 1., &q, 2e-13).unwrap();
    assert!(m.maximum_premium_adjustment() > 0. && m.maximum_premium_adjustment() <= 2e-13);
    let r = m.log_variation_bounds(None, cfg(1e-8)).unwrap();
    assert_eq!(r.maximum.attainment, StripAttainment::Attained);
    let px = m.fitted_premiums().unwrap();
    near(px[0], 0., 0.);
    near(px[6], 0., 0.);
    for ((x, y), z) in r
        .minimum
        .witness
        .end
        .premiums(&m)
        .unwrap()
        .iter()
        .zip(px)
        .zip(q)
    {
        near(*x, y, 1e-14);
        near(*x, z.2, 2e-13);
    }
}
#[test]
fn a_forward_supremum_can_require_escape_to_infinity() {
    let e = sheet(90, 100., 1., &[(50., false, 0.)], 0.).unwrap();
    let b = sheet(365, 120., 0.9, &[(60., false, 0.), (120., true, 27.)], 0.).unwrap();
    let v = b.log_variation_bounds(Some(&e), cfg(1e-9)).unwrap();
    near(v.minimum.inner, 0., 0.);
    covers(v.maximum.inner, v.maximum.outer, 2_f64.ln(), 4e-16);
    assert_eq!(v.maximum.attainment, StripAttainment::OnlyLimit);
    assert!(
        v.maximum
            .witness
            .end
            .dominates(v.maximum.witness.start.as_ref().unwrap())
    );
    let e = sheet(90, 128., 0.5, &[(64., false, 8_f64.next_down())], 0.).unwrap();
    let l = sheet(360, 256., 0.25, &[(256., false, 16.)], 0.).unwrap();
    let g = l.log_variation_bounds(Some(&e), cfg(1e-8)).unwrap();
    near(g.minimum.inner, 0., 0.);
    assert_eq!(g.maximum.outer, f64::INFINITY);
}

#[test]
fn raw_reset_on_a_traded_barrier_owns_the_exit_position_immediately() {
    // At 60 / 100 the binary displayed ratio rounds below the traded barrier.
    let early = sheet(
        90,
        100.,
        1.,
        &[(60., false, 0.), (85., false, 3.), (140., true, 0.)],
        0.,
    )
    .unwrap();
    let late = sheet(
        360,
        100.,
        1.,
        &[
            (50., false, 0.),
            (75., false, 5.),
            (100., true, 10.),
            (125., true, 5.),
            (150., true, 0.),
        ],
        0.,
    )
    .unwrap();
    let collateral =
        EquityDiscountCurve::new(a(), DayCounter::Act365Fixed, vec![(day(370), 1.)]).unwrap();
    for signed in [10_000., -10_000.] {
        let trade = DatedVarianceSwap::new(
            idx(),
            VarianceObservations::Continuous {
                start: day(90),
                end: day(360),
            },
            day(370),
            VarianceAnnualization::Elapsed(DayCounter::Act360),
            0.03125,
            signed,
        )
        .unwrap();
        let value = trade
            .price_from_premium_strips(
                a(),
                SwapValuationDates::at(a()),
                &collateral,
                VarianceHistory::None,
                Some(&early),
                Some(&late),
                cfg(1.5e-7),
            )
            .unwrap();
        let h = if signed > 0. {
            value.lower_hedge
        } else {
            value.upper_hedge
        }
        .unwrap();
        let rule = h.reset_strategy_at_price(60.).unwrap();
        assert_eq!((rule.lower_exit, rule.upper_exit), (None, None));
        let legs = |v: &DatedStripHoldings, fixing: f64, options: &[(f64, f64)]| {
            v.cash
                + v.index_units * fixing
                + options
                    .iter()
                    .zip(&v.option_positions)
                    .map(|((k, s), q)| q * (s * (fixing - k)).max(0.))
                    .sum::<f64>()
        };
        let cash = h.fixed_cash_at_swap_payment
            + legs(
                h.first.as_ref().unwrap(),
                60.,
                &[(60., -1.), (85., -1.), (140., 1.)],
            )
            + legs(
                &h.last,
                50.,
                &[(50., -1.), (75., -1.), (100., 1.), (125., 1.), (150., 1.)],
            )
            + rule.initial_stock * (0.5 - 0.6);
        let claim = signed * (-2. * (50_f64 / 60.).ln() / 0.75 - 0.03125);
        assert!(
            signed.signum() * (cash - claim) <= 1e-8,
            "{cash} vs {claim}"
        );
    }
}
