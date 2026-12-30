#[macro_use]
mod common;

use common::assert_close;
use ql_ad::{ArenaTape, Dual, Real, TapeScope};
use ql_exotics::{
    AccumulatorFixing, AccumulatorGridConfig, AccumulatorKind, AccumulatorMcConfig,
    AccumulatorPosition, AccumulatorTarfError, DatedAccumulator, DatedTarf,
    KnockOutSettlementTiming, TarfDirection, TarfFixing, TarfGridConfig, TarfMcConfig,
    TarfPeriodBarrier, TarfPosition, TargetRedemptionCapMode,
};
use ql_instruments::{DatedEquityMarket, EquityDiscountCurve, EquityVarianceCurve};
use ql_math::norm_cdf;
use ql_time::{Date, DayCounter};
use ql_vol::black76_price;

fn flat_market<T: Real>(
    d0: Date,
    d_max: Date,
    rate: T,
    carry_yield: T,
    vol: T,
) -> DatedEquityMarket<T> {
    let dc = DayCounter::Act365Fixed;
    let t = dc.year_fraction(d0, d_max, None, None);
    let rf =
        EquityDiscountCurve::from_log_discounts(d0, dc.clone(), vec![(d_max, -rate * t)]).unwrap();
    let carry =
        EquityDiscountCurve::from_log_discounts(d0, dc.clone(), vec![(d_max, -carry_yield * t)])
            .unwrap();
    let var = EquityVarianceCurve::new(d0, dc, vec![(d_max, vol * vol * t)]).unwrap();
    DatedEquityMarket {
        risk_free: rf,
        carry,
        variance: var,
    }
}

fn deterministic_prefix() -> (Date, [(Date, Date); 3], DatedEquityMarket<f64>) {
    let d0 = Date::from_ymd(2025, 1, 2).unwrap();
    let d1 = d0.add_days(30);
    let d2 = d0.add_days(90);
    let mut m = flat_market(d0, d2, 0., 0., 0.);
    m.variance =
        EquityVarianceCurve::new(d0, DayCounter::Act365Fixed, vec![(d1, 0.), (d2, 0.04)]).unwrap();
    (d0, [(d0.add_days(15), d2), (d1, d2), (d2, d2)], m)
}

#[test]
fn deterministic_accumulator_barrier_tie_stops_before_a_stochastic_fixing() {
    let (d0, schedule, m) = deterministic_prefix();
    let mc = AccumulatorMcConfig {
        num_paths: 3,
        ..Default::default()
    };
    for (kind, strike) in [
        (AccumulatorKind::Accumulator, 90.),
        (AccumulatorKind::Decumulator, 110.),
    ] {
        for (timing, final_cash) in [
            (KnockOutSettlementTiming::PeriodEnd, 0.),
            (
                KnockOutSettlementTiming::ImmediateAtKnockOut {
                    include_ko_fixing: true,
                },
                10.,
            ),
        ] {
            for guaranteed in [0, 1] {
                let a = DatedAccumulator::uniform(
                    kind,
                    AccumulatorPosition::Long,
                    &schedule[1 - guaranteed..],
                    strike,
                    1.,
                    1.,
                    Some(100.),
                    guaranteed,
                    timing,
                )
                .unwrap();
                let expected = 10. * guaranteed as f64 + final_cash;
                let grid = a
                    .price_markov_grid(d0, 100., &[], &m, &Default::default())
                    .unwrap();
                let paths = a.price_mc(d0, 100., &[], &m, &mc).unwrap();
                assert_close(paths.price, expected, 1e-12, "single KO cashflow");
                assert_close(grid, expected, 1e-12, "single KO cashflow");
            }
        }
    }
}

#[test]
fn deterministic_tarf_gain_at_target_is_paid_exactly_once() {
    let (d0, schedule, m) = deterministic_prefix();
    let mc = TarfMcConfig {
        num_paths: 3,
        ..Default::default()
    };
    for (mode, final_cash) in [
        (TargetRedemptionCapMode::ExactCap, 10.),
        (TargetRedemptionCapMode::FullFinalCoupon, 10.),
        (TargetRedemptionCapMode::KnockOutNoFinalPay, 0.),
    ] {
        for (direction, strike) in [(TarfDirection::Buy, 90.), (TarfDirection::Sell, 110.)] {
            for (dates, target) in [(&schedule[1..], 10.), (&schedule[..], 20.)] {
                let t = DatedTarf::uniform(
                    direction,
                    TarfPosition::Long,
                    dates,
                    strike,
                    1.,
                    1.,
                    1.,
                    target,
                    mode,
                )
                .unwrap();
                let expected = target - 10. + final_cash;
                let grid = t
                    .price_markov_grid(d0, 100., &[], &m, &Default::default())
                    .unwrap();
                let paths = t.price_mc(d0, 100., &[], &m, &mc).unwrap();
                assert_close(paths.price, expected, 1e-12, "TARF redemption");
                assert_close(grid, expected, 1e-12, "TARF redemption");
            }
        }
    }
}

#[test]
fn cumulative_tarf_redemption_survives_replay_and_one_ulp_misses() {
    let d0 = Date::from_ymd(2026, 1, 2).unwrap();
    let end = d0.add_days(11);
    let market = flat_market(d0, end, 0., 0., 0.);
    let mc = TarfMcConfig {
        num_paths: 2,
        ..Default::default()
    };
    let history: Vec<_> = (1..=6).map(|i| (d0.add_days(i), 101.)).collect();
    let fixings: Vec<_> = (1..=11)
        .map(|i| {
            TarfFixing::new(
                d0.add_days(i),
                end,
                if i == 11 { 200. } else { 100. },
                1.,
                0.1,
                2.,
            )
        })
        .collect();
    for (mode, redeemed) in [
        (TargetRedemptionCapMode::ExactCap, 1.),
        (TargetRedemptionCapMode::FullFinalCoupon, 1.),
        (TargetRedemptionCapMode::KnockOutNoFinalPay, 0.9),
    ] {
        // Ten 0.1 gains redeem before the 198 loss. One ulp more target keeps it live.
        for (target, expected) in [(1., redeemed), (1_f64.next_up(), -197.)] {
            let trade = DatedTarf::new(
                TarfDirection::Buy,
                TarfPosition::Long,
                fixings.clone(),
                target,
                mode,
            )
            .unwrap();
            for (as_of, past) in [(d0, &[][..]), (d0.add_days(7), history.as_slice())] {
                let grid = trade
                    .price_markov_grid(as_of, 101., past, &market, &Default::default())
                    .unwrap();
                let paths = trade.price_mc(as_of, 101., past, &market, &mc).unwrap();
                assert_close(grid, expected, 1e-13, "TARF grid");
                assert_close(paths.price, expected, 1e-13, "TARF path");
            }
        }
        // The rounded sum is 0.7. Subtracting the initial 0.2 from the
        // next higher target rounds the remaining budget down to 0.5.
        let tie = if mode == TargetRedemptionCapMode::KnockOutNoFinalPay {
            0.
        } else {
            0.5
        };
        for (target, expected) in [
            (0.7_f64.next_down(), tie),
            (0.7, tie),
            (0.7_f64.next_up(), -197.5),
        ] {
            let trade = DatedTarf::new(
                TarfDirection::Buy,
                TarfPosition::Long,
                vec![
                    TarfFixing::new(d0.add_days(1), end, 100., 1., 0.5, 2.),
                    fixings[10],
                ],
                target,
                mode,
            )
            .unwrap()
            .with_initial_accrued_gain(0.2)
            .unwrap();
            let grid = trade
                .price_markov_grid(d0, 101., &[], &market, &Default::default())
                .unwrap();
            let paths = trade.price_mc(d0, 101., &[], &market, &mc).unwrap();
            assert_close(grid, expected, 1e-13, "seasoned TARF grid");
            assert_close(paths.price, expected, 1e-13, "seasoned TARF path");
        }
    }
}

#[test]
fn deterministic_tarf_uses_cash_units_to_decide_redemption() {
    let d0 = Date::from_ymd(2025, 1, 2).unwrap();
    let d1 = d0.add_days(30);
    let d2 = d0.add_days(90);
    let m = flat_market(d0, d2, 0., 0., 0.);
    // The first gain is exactly 49 but multiplying by 1/49 rounds it below one.
    for (mode, expected) in [
        (TargetRedemptionCapMode::ExactCap, 49.),
        (TargetRedemptionCapMode::FullFinalCoupon, 49.),
        (TargetRedemptionCapMode::KnockOutNoFinalPay, 0.),
    ] {
        let t = DatedTarf::new(
            TarfDirection::Buy,
            TarfPosition::Long,
            vec![
                TarfFixing::new(d1, d1, 51., 1., 1., 1.),
                TarfFixing::new(d2, d2, 150., 1., 1., 1.),
            ],
            50.,
            mode,
        )
        .unwrap()
        .with_initial_accrued_gain(1.)
        .unwrap();
        let mc = t
            .price_mc(
                d0,
                100.,
                &[],
                &m,
                &TarfMcConfig {
                    num_paths: 3,
                    ..Default::default()
                },
            )
            .unwrap();
        let replay = t
            .price_markov_grid(d1, 100., &[], &m, &Default::default())
            .unwrap();
        assert_eq!(replay, expected);
        assert_eq!(mc.price, replay);
    }
}

fn independent_black76_accumulator_strip(
    kind: AccumulatorKind,
    as_of: Date,
    spot: f64,
    fixings: &[AccumulatorFixing<f64>],
    market: &DatedEquityMarket<f64>,
) -> f64 {
    let mut sum = 0.0;
    for fix in fixings {
        let df_pay = market
            .risk_free
            .relative_discount(as_of, fix.settlement_date)
            .unwrap();
        let df_r = market
            .risk_free
            .relative_discount(as_of, fix.fixing_date)
            .unwrap();
        let df_q = market
            .carry
            .relative_discount(as_of, fix.fixing_date)
            .unwrap();
        let var = market
            .variance
            .variance_increment(as_of, fix.fixing_date)
            .unwrap();
        let fwd = spot * (df_q / df_r);
        let call = black76_price(fwd, fix.strike, var.sqrt(), 1.0, df_pay, true);
        let put = black76_price(fwd, fix.strike, var.sqrt(), 1.0, df_pay, false);
        let leg = match kind {
            // Q_base * (S - K)^+ - Q_geared * (K - S)^+ == Q_base * (S - K) - (Q_geared - Q_base) * (K - S)^+
            AccumulatorKind::Accumulator => fix.base_qty * call - fix.geared_qty * put,
            // Q_base * (K - S)^+ - Q_geared * (S - K)^+ == Q_base * (K - S) - (Q_geared - Q_base) * (S - K)^+
            AccumulatorKind::Decumulator => fix.base_qty * put - fix.geared_qty * call,
        };
        sum += leg;
    }
    sum
}

// =============================================================================
// 1. Accumulator & Decumulator: Exact Barrier-Free Limit & Strip Replication
// =============================================================================

#[test]
fn accumulator_and_decumulator_barrier_infinity_equals_exact_vanilla_strip() {
    let d0 = Date::from_ymd(2025, 3, 1).unwrap();
    let d_max = d0.add_days(400);
    let mkt = flat_market(d0, d_max, 0.045, 0.018, 0.24);
    let spot = 100.0;

    let schedule: Vec<(Date, Date)> = (1..=6)
        .map(|k| (d0.add_days(30 * k), d0.add_days(30 * k + 3)))
        .collect();
    let fixings_acc: Vec<AccumulatorFixing<f64>> = schedule
        .iter()
        .enumerate()
        .map(|(i, &(fd, sd))| {
            AccumulatorFixing::new(fd, sd, 94.0 + i as f64, 1.0, 2.0)
                .with_ko_settlement_date(fd.add_days(1))
        })
        .collect();

    let expected_acc = independent_black76_accumulator_strip(
        AccumulatorKind::Accumulator,
        d0,
        spot,
        &fixings_acc,
        &mkt,
    );

    let grid_cfg = AccumulatorGridConfig::default();

    // 1) No barrier (`None`)
    let acc_none = DatedAccumulator::new(
        AccumulatorKind::Accumulator,
        AccumulatorPosition::Long,
        fixings_acc.clone(),
        None,
        0,
        KnockOutSettlementTiming::PeriodEnd,
    )
    .unwrap();
    assert_close(
        acc_none
            .price_no_knockout_strip(d0, spot, &[], &mkt)
            .unwrap(),
        expected_acc,
        1e-11,
        "Accumulator no-barrier strip vs Black-76",
    );
    assert_close(
        acc_none
            .price_markov_grid(d0, spot, &[], &mkt, &grid_cfg)
            .unwrap(),
        expected_acc,
        1e-11,
        "Accumulator grid (None barrier) vs Black-76",
    );

    // 2) Huge barrier (`H = 1e6 -> infinity`)
    let acc_huge = DatedAccumulator::new(
        AccumulatorKind::Accumulator,
        AccumulatorPosition::Long,
        fixings_acc.clone(),
        Some(1e6),
        0,
        KnockOutSettlementTiming::PeriodEnd,
    )
    .unwrap();
    assert_close(
        acc_huge
            .price_markov_grid(d0, spot, &[], &mkt, &grid_cfg)
            .unwrap(),
        expected_acc,
        1e-9,
        "Accumulator grid (H -> inf) vs Black-76",
    );

    // 3) All fixings guaranteed (`guaranteed_fixings == M`) even with tight active barrier level
    let acc_all_guar = DatedAccumulator::new(
        AccumulatorKind::Accumulator,
        AccumulatorPosition::Long,
        fixings_acc.clone(),
        Some(105.0),
        fixings_acc.len(),
        KnockOutSettlementTiming::PeriodEnd,
    )
    .unwrap();
    assert_close(
        acc_all_guar
            .price_markov_grid(d0, spot, &[], &mkt, &grid_cfg)
            .unwrap(),
        expected_acc,
        1e-11,
        "Accumulator grid (all guaranteed) vs Black-76",
    );

    // 4) Long + Short == 0
    let acc_short = DatedAccumulator::new(
        AccumulatorKind::Accumulator,
        AccumulatorPosition::Short,
        fixings_acc,
        Some(108.0),
        1,
        KnockOutSettlementTiming::PeriodEnd,
    )
    .unwrap();
    let acc_long = DatedAccumulator {
        position: AccumulatorPosition::Long,
        ..acc_short.clone()
    };
    assert_close(
        acc_long
            .price_markov_grid(d0, spot, &[], &mkt, &grid_cfg)
            .unwrap()
            + acc_short
                .price_markov_grid(d0, spot, &[], &mkt, &grid_cfg)
                .unwrap(),
        0.0,
        1e-12,
        "Accumulator Long + Short == 0",
    );

    // 5) Decumulator: barrier -> 0+ equals exact Black-76 put/call strip
    let fixings_dec: Vec<AccumulatorFixing<f64>> = schedule
        .iter()
        .map(|&(fd, sd)| AccumulatorFixing::new(fd, sd, 106.0, 1.0, 2.0))
        .collect();
    let expected_dec = independent_black76_accumulator_strip(
        AccumulatorKind::Decumulator,
        d0,
        spot,
        &fixings_dec,
        &mkt,
    );
    let dec_tiny = DatedAccumulator::new(
        AccumulatorKind::Decumulator,
        AccumulatorPosition::Long,
        fixings_dec,
        Some(1e-6),
        0,
        KnockOutSettlementTiming::PeriodEnd,
    )
    .unwrap();
    assert_close(
        dec_tiny
            .price_markov_grid(d0, spot, &[], &mkt, &grid_cfg)
            .unwrap(),
        expected_dec,
        1e-9,
        "Decumulator grid (H -> 0+) vs Black-76",
    );
}

// =============================================================================
// 2. Accumulator & Decumulator: Markov Grid vs CRN Monte Carlo Parity & Timings
// =============================================================================

#[test]
fn finite_cash_survives_overflowing_pair_and_path_totals() {
    let d0 = Date::from_ymd(2025, 1, 2).unwrap();
    let d1 = d0.add_days(365);
    let market = flat_market(d0, d1, 0., 0., 0.);
    let acc = DatedAccumulator::new(
        AccumulatorKind::Accumulator,
        AccumulatorPosition::Long,
        vec![AccumulatorFixing::new(d1, d1, 1., 1e308, 0.)],
        None,
        0,
        KnockOutSettlementTiming::PeriodEnd,
    )
    .unwrap();
    let tarf = DatedTarf::new(
        TarfDirection::Buy,
        TarfPosition::Long,
        vec![TarfFixing::new(d1, d1, 1., 1e308, 1., 0.)],
        1e308,
        TargetRedemptionCapMode::FullFinalCoupon,
    )
    .unwrap();
    for antithetic in [true, false] {
        for num_paths in [2, 3, 5] {
            let ac = AccumulatorMcConfig {
                num_paths,
                antithetic,
                ..Default::default()
            };
            let tc = TarfMcConfig {
                num_paths,
                antithetic,
                ..Default::default()
            };
            for result in [
                acc.price_mc(d0, 2., &[], &market, &ac).unwrap(),
                tarf.price_mc(d0, 2., &[], &market, &tc).unwrap(),
            ] {
                assert_eq!(result.price, 1e308);
                assert_eq!(result.std_error, 0.);
            }
        }
    }
}

#[test]
fn smoothed_tarf_cap_and_accumulator_keep_the_small_surviving_cash_and_risk() {
    let d0 = Date::from_ymd(2025, 1, 2).unwrap();
    let d1 = d0.add_days(365);
    let c = Dual::<1>::from_value;
    let market = flat_market(d0, d1, c(0.), c(0.), c(0.));
    let ac = AccumulatorMcConfig {
        num_paths: 2,
        barrier_smoothing_eps: 0.25,
        ..Default::default()
    };
    let tc = TarfMcConfig {
        num_paths: 2,
        target_smoothing_eps: 0.25,
        ..Default::default()
    };
    let acc = DatedAccumulator::new(
        AccumulatorKind::Accumulator,
        AccumulatorPosition::Long,
        vec![AccumulatorFixing::new(d1, d1, c(0.25), c(1.), c(1.))],
        Some(c(1.)),
        0,
        KnockOutSettlementTiming::PeriodEnd,
    )
    .unwrap();
    let tarf = |mode, unit| {
        DatedTarf::new(
            TarfDirection::Buy,
            TarfPosition::Long,
            vec![TarfFixing::new(d1, d1, c(1.), c(unit), c(1.), c(0.))],
            c(unit),
            mode,
        )
        .unwrap()
    };
    let u = 1.25 - 2f64.powi(-30);
    let t = (1.25 - u) * 2.;
    let p = t.powi(3) * (10. - 15. * t + 6. * t * t);
    let dp = -60. * t.powi(2) * (1. - t).powi(2);
    let a = acc
        .price_mc(d0, Dual::variable(u, 0), &[], &market, &ac)
        .unwrap()
        .price;
    let b = tarf(TargetRedemptionCapMode::KnockOutNoFinalPay, 1.)
        .price_mc(d0, Dual::variable(1. + u, 0), &[], &market, &tc)
        .unwrap()
        .price;
    for (v, cash) in [(a, u - 0.25), (b, u)] {
        assert_close(v.val / (cash * p), 1., 1e-13, "surviving cash");
        assert_close(v.d[0] / (p + cash * dp), 1., 1e-13, "surviving risk");
    }
    // The derivative of the integrated exact cap is the survival probability.
    let exact = TargetRedemptionCapMode::ExactCap;
    let y = tarf(exact, 1.)
        .price_mc(d0, Dual::variable(1. + u, 0), &[], &market, &tc)
        .unwrap()
        .price;
    assert_close(y.d[0] / p, 1., 1e-13, "exact cap slope");
    for unit in [1., 1e-310] {
        let y = tarf(exact, unit)
            .price_mc(d0, Dual::variable(2., 0), &[], &market, &tc)
            .unwrap()
            .price;
        assert_close(y.val / unit, 1. - 5. / 128., 1e-12, "cap center");
        assert_close(y.d[0] / unit, 0.5, 1e-12, "cap center slope");
    }
}

#[test]
fn positive_variance_keeps_small_option_cash_and_the_barrier_side() {
    let d0 = Date::from_ymd(2025, 1, 2).unwrap();
    let d1 = d0.add_days(365);
    let seed = 41;
    let num_paths = 32;
    let ac = AccumulatorMcConfig {
        num_paths,
        seed,
        ..Default::default()
    };
    let tc = TarfMcConfig {
        num_paths,
        seed,
        ..Default::default()
    };
    let rng = ql_math::PhiloxRng::new(seed);
    let mc = (0..num_paths / 2)
        .map(|pair| rng.normal4(pair as u64, 0)[0].abs())
        .sum::<f64>()
        / num_paths as f64;
    let limit = 1. / (2. * std::f64::consts::PI).sqrt();
    for spot in [1., 100., 1e150] {
        let mut acc = DatedAccumulator::new(
            AccumulatorKind::Accumulator,
            AccumulatorPosition::Long,
            vec![AccumulatorFixing::new(d1, d1, spot, 1., 0.)],
            None,
            0,
            KnockOutSettlementTiming::PeriodEnd,
        )
        .unwrap();
        let tarf = DatedTarf::new(
            TarfDirection::Buy,
            TarfPosition::Long,
            vec![TarfFixing::new(d1, d1, spot, 1., 1., 0.)],
            spot * 5.,
            TargetRedemptionCapMode::FullFinalCoupon,
        )
        .unwrap();
        for sigma in [1e-12, 1e-20] {
            let market = flat_market(d0, d1, 0., 0., sigma);
            let unit = spot * sigma;
            for value in [
                acc.price_no_knockout_strip(d0, spot, &[], &market).unwrap(),
                tarf.price_uncapped_strip(d0, spot, &[], &market).unwrap(),
                acc.price_markov_grid(d0, spot, &[], &market, &Default::default())
                    .unwrap(),
                tarf.price_markov_grid(d0, spot, &[], &market, &Default::default())
                    .unwrap(),
            ] {
                assert_close(value / unit, limit, 1e-13, "ATM call");
            }
            for out in [
                acc.price_mc(d0, spot, &[], &market, &ac).unwrap(),
                tarf.price_mc(d0, spot, &[], &market, &tc).unwrap(),
            ] {
                assert_close(out.price / unit, mc, 1e-12, "seeded ATM call");
                assert!(out.std_error > 0.);
            }
        }
        // A knock-out at the strike leaves exactly the short put.
        acc.knock_out_barrier = Some(spot);
        acc.fixings[0].geared_qty = 1.;
        let market = flat_market(d0, d1, 0., 0., 1e-20);
        let grid = acc
            .price_markov_grid(d0, spot, &[], &market, &Default::default())
            .unwrap();
        let paths = acc.price_mc(d0, spot, &[], &market, &ac).unwrap();
        assert_close(grid / (spot * 1e-20), -limit, 1e-13, "ATM short put");
        assert_close(
            paths.price / (spot * 1e-20),
            -mc,
            1e-13,
            "seeded ATM short put",
        );
    }
}

#[test]
fn accumulator_and_tarf_use_the_requested_philox_path_prefix() {
    let d0 = Date::from_ymd(2025, 1, 2).unwrap();
    let d1 = d0.add_days(365);
    let c = Dual::<1>::from_value;
    let spot = Dual::variable(100.0, 0);
    let market = flat_market(d0, d1, c(0.0), c(0.0), c(0.2));
    // Both one-period contracts pay the same forward payoff.
    let acc = DatedAccumulator::new(
        AccumulatorKind::Accumulator,
        AccumulatorPosition::Long,
        vec![AccumulatorFixing::new(d1, d1, c(99.0), c(1.0), c(1.0))],
        None,
        0,
        KnockOutSettlementTiming::PeriodEnd,
    )
    .unwrap();
    let tarf = DatedTarf::new(
        TarfDirection::Buy,
        TarfPosition::Long,
        vec![TarfFixing::new(d1, d1, c(99.0), c(1.0), c(1.0), c(1.0))],
        c(10.0),
        TargetRedemptionCapMode::FullFinalCoupon,
    )
    .unwrap();
    let seed = 41;
    let rng = ql_math::PhiloxRng::new(seed);
    for num_paths in 1..=5 {
        let mut stats = ql_math::sample_moments::AntitheticStats::new(true);
        for i in 0..num_paths {
            let z = rng.normal4((i / 2) as u64, 0)[0];
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            stats
                .push(100.0 * (-0.02 + 0.2 * sign * z).exp() - 99.0)
                .unwrap();
        }
        let (price, se) = stats.finish().unwrap();
        let ac = AccumulatorMcConfig {
            num_paths,
            seed,
            ..Default::default()
        };
        let tc = TarfMcConfig {
            num_paths,
            seed,
            ..Default::default()
        };
        for out in [
            acc.price_mc(d0, spot, &[], &market, &ac).unwrap(),
            tarf.price_mc(d0, spot, &[], &market, &tc).unwrap(),
        ] {
            assert_eq!(out.num_paths, num_paths);
            assert_close(out.price.val, price, 1e-12, "forward");
            assert_close(out.price.d[0], (price + 99.0) / 100.0, 1e-14, "delta");
            assert_close(out.std_error, se, 1e-12, "sampling error");
        }
    }
}

#[test]
fn accumulator_and_decumulator_grid_vs_mc_parity_and_timings() {
    let d0 = Date::from_ymd(2025, 4, 1).unwrap();
    let d_max = d0.add_days(400);
    let mkt = flat_market(d0, d_max, 0.06, 0.015, 0.25);
    let spot = 100.0;

    // 3 settlement periods x 3 fixings per period (9 fixings total) sharing period-end settlement
    // so PeriodEnd vs ImmediateAtKnockOut{false} vs ImmediateAtKnockOut{true} all differ cleanly!
    let mut fixings = Vec::new();
    for p in 0..3 {
        let period_end = d0.add_days(90 * (p + 1));
        let settle = period_end.add_days(5);
        for sub in 0..3 {
            let fd = d0.add_days(90 * p + 30 * (sub + 1));
            fixings.push(
                AccumulatorFixing::new(fd, settle, 94.0, 1.0, 2.0).with_ko_settlement_date(fd),
            );
        }
    }

    let grid_cfg = AccumulatorGridConfig {
        num_spot_nodes: 96,
        quad_points: 16,
        num_std_devs: 8.0,
    };
    let mc_cfg = AccumulatorMcConfig {
        num_paths: 80_000,
        seed: 202504,
        antithetic: true,
        barrier_smoothing_eps: 0.0,
    };

    let timings = [
        KnockOutSettlementTiming::PeriodEnd,
        KnockOutSettlementTiming::ImmediateAtKnockOut {
            include_ko_fixing: false,
        },
        KnockOutSettlementTiming::ImmediateAtKnockOut {
            include_ko_fixing: true,
        },
    ];

    // Equity Accumulator with guaranteed_fixings = 2 and UpAndOut barrier H = 108
    let mut acc_grid_vals = [0.0; 3];
    for (ti, &timing) in timings.iter().enumerate() {
        let acc = DatedAccumulator::new(
            AccumulatorKind::Accumulator,
            AccumulatorPosition::Long,
            fixings.clone(),
            Some(108.0),
            2,
            timing,
        )
        .unwrap();
        let pv_grid = acc
            .price_markov_grid(d0, spot, &[], &mkt, &grid_cfg)
            .unwrap();
        let mc = acc.price_mc(d0, spot, &[], &mkt, &mc_cfg).unwrap();
        acc_grid_vals[ti] = pv_grid;
        assert!(
            (pv_grid - mc.price).abs() <= 2.0 * mc.std_error,
            "Accumulator timing={timing:?}: grid={pv_grid:.6}, mc={:.6}, se={:.6}, z={:.2}",
            mc.price,
            mc.std_error,
            (pv_grid - mc.price).abs() / mc.std_error
        );
    }
    // At H = 108 > K = 94, KO fixing has positive client payoff (+14 or more), so include_ko_fixing: true
    // strictly dominates include_ko_fixing: false.
    assert!(
        acc_grid_vals[2] > acc_grid_vals[1] + 1.0,
        "ImmediateAtKnockOut(include=true) should exceed include=false when H > K: {:?}",
        acc_grid_vals
    );
    // PeriodEnd and ImmediateAtKnockOut{false} differ because accrued mid-period payoffs accelerate to fd < settle.
    assert!(
        (acc_grid_vals[0] - acc_grid_vals[1]).abs() > 1e-4,
        "PeriodEnd vs ImmediateAtKnockOut(false) should reflect early settlement discounting: {:?}",
        acc_grid_vals
    );

    // FX Garman-Kohlhagen Decumulator with DownAndOut barrier H = 0.96, K = 1.04, S0 = 1.02
    let fx_mkt = flat_market(d0, d_max, 0.045, 0.025, 0.14);
    let fx_fixings: Vec<AccumulatorFixing<f64>> = fixings
        .iter()
        .map(|f| {
            AccumulatorFixing::new(f.fixing_date, f.settlement_date, 1.04, 100.0, 200.0)
                .with_ko_settlement_date(f.ko_settlement_date)
        })
        .collect();

    for &timing in &timings {
        let dec = DatedAccumulator::new(
            AccumulatorKind::Decumulator,
            AccumulatorPosition::Long,
            fx_fixings.clone(),
            Some(0.96),
            1,
            timing,
        )
        .unwrap();
        let pv_grid = dec
            .price_markov_grid(d0, 1.02, &[], &fx_mkt, &grid_cfg)
            .unwrap();
        let mc = dec.price_mc(d0, 1.02, &[], &fx_mkt, &mc_cfg).unwrap();
        assert!(
            (pv_grid - mc.price).abs() <= 2.0 * mc.std_error,
            "Decumulator timing={timing:?}: grid={pv_grid:.6}, mc={:.6}, se={:.6}",
            mc.price,
            mc.std_error,
        );
    }
}

// =============================================================================
// 3. Accumulator: Seasoned Historical Fixings & Deterministic Zero-Vol Check
// =============================================================================

#[test]
fn accumulator_seasoned_fixings_and_zero_vol_exactness() {
    let d_start = Date::from_ymd(2025, 1, 1).unwrap();
    let d1 = d_start.add_days(30);
    let d2 = d_start.add_days(60);
    let d3 = d_start.add_days(90);
    let d4 = d_start.add_days(120);
    let settle_p1 = d2.add_days(5);
    let settle_p2 = d4.add_days(5);

    let fixings = vec![
        AccumulatorFixing::new(d1, settle_p1, 95.0, 1.0, 2.0).with_ko_settlement_date(d1),
        AccumulatorFixing::new(d2, settle_p1, 95.0, 1.0, 2.0).with_ko_settlement_date(d2),
        AccumulatorFixing::new(d3, settle_p2, 95.0, 1.0, 2.0).with_ko_settlement_date(d3),
        AccumulatorFixing::new(d4, settle_p2, 95.0, 1.0, 2.0).with_ko_settlement_date(d4),
    ];

    // Case A: Mid-period seasoned at `as_of = d1 + 10 days` (`d1` fixed at 112 >= H=108,
    // but `guaranteed_fixings = 1` so `d1` is immune to early KO!).
    let as_of = d1.add_days(10);
    let mkt = flat_market(as_of, settle_p2.add_days(30), 0.05, 0.01, 0.22);
    let hist = [(d1, 112.0)];

    for timing in [
        KnockOutSettlementTiming::PeriodEnd,
        KnockOutSettlementTiming::ImmediateAtKnockOut {
            include_ko_fixing: false,
        },
        KnockOutSettlementTiming::ImmediateAtKnockOut {
            include_ko_fixing: true,
        },
    ] {
        let acc = DatedAccumulator::new(
            AccumulatorKind::Accumulator,
            AccumulatorPosition::Long,
            fixings.clone(),
            Some(108.0),
            1,
            timing,
        )
        .unwrap();
        let pv_grid = acc
            .price_markov_grid(as_of, 102.0, &hist, &mkt, &AccumulatorGridConfig::default())
            .unwrap();
        let mc = acc
            .price_mc(
                as_of,
                102.0,
                &hist,
                &mkt,
                &AccumulatorMcConfig {
                    num_paths: 80_000,
                    seed: 77,
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(
            (pv_grid - mc.price).abs() <= 2.0 * mc.std_error,
            "Seasoned mid-period accumulator ({timing:?}): grid={pv_grid:.6}, mc={:.6}, se={:.6}",
            mc.price,
            mc.std_error
        );
    }

    // Case B: Historically knocked out on d2 (`guaranteed_fixings = 1`, `S_2 = 110 >= 108`),
    // valued after `settle_p1` -> remaining value must be identically zero.
    let as_of_post = settle_p1.add_days(1);
    let mkt_post = flat_market(as_of_post, settle_p2.add_days(30), 0.05, 0.01, 0.22);
    let acc_ko = DatedAccumulator::new(
        AccumulatorKind::Accumulator,
        AccumulatorPosition::Long,
        fixings.clone(),
        Some(108.0),
        1,
        KnockOutSettlementTiming::PeriodEnd,
    )
    .unwrap();
    let hist_ko = [(d1, 100.0), (d2, 110.0)];
    assert_close(
        acc_ko
            .price_markov_grid(
                as_of_post,
                100.0,
                &hist_ko,
                &mkt_post,
                &AccumulatorGridConfig::default(),
            )
            .unwrap(),
        0.0,
        1e-14,
        "Historically knocked-out accumulator post-settlement == 0",
    );

    // Case C: Missing historical fixing returns `MissingFixing(d1)`
    let err = acc_ko.price_markov_grid(as_of, 102.0, &[], &mkt, &AccumulatorGridConfig::default());
    assert_eq!(err, Err(AccumulatorTarfError::MissingFixing(d1)));

    // Case D: Zero-vol deterministic check (r = 0.08, q = 0.0, vol = 0.0, spot = 100):
    // Forward rises monotonically, hitting barrier H = 102.0 on d4 (or d3).
    let mkt_zero = flat_market(d_start, settle_p2.add_days(30), 0.12, 0.0, 0.0);
    let acc_det = DatedAccumulator::new(
        AccumulatorKind::Accumulator,
        AccumulatorPosition::Long,
        fixings.clone(),
        Some(102.5),
        0,
        KnockOutSettlementTiming::ImmediateAtKnockOut {
            include_ko_fixing: true,
        },
    )
    .unwrap();
    let pv_grid_det = acc_det
        .price_markov_grid(
            d_start,
            100.0,
            &[],
            &mkt_zero,
            &AccumulatorGridConfig::default(),
        )
        .unwrap();
    let pv_mc_det = acc_det
        .price_mc(
            d_start,
            100.0,
            &[],
            &mkt_zero,
            &AccumulatorMcConfig {
                num_paths: 64,
                ..Default::default()
            },
        )
        .unwrap();
    assert_close(
        pv_grid_det,
        pv_mc_det.price,
        1e-12,
        "Zero-vol deterministic accumulator grid vs MC",
    );
    // Manual check: S(30d) = 100 * exp(0.12*30/365) = 100.9912 < 102.5; S(60d) = 101.9921 < 102.5;
    // S(90d) = 103.0029 >= 102.5 (KO on d3, include_ko_fixing=true settles at d3!).
    let s1 = 100.0 * (0.12 * 30.0 / 365.0_f64).exp();
    let s2 = 100.0 * (0.12 * 60.0 / 365.0_f64).exp();
    let s3 = 100.0 * (0.12 * 90.0 / 365.0_f64).exp();
    let df_p1 = (-0.12 * 65.0 / 365.0_f64).exp();
    let df_d3 = (-0.12 * 90.0 / 365.0_f64).exp();
    let exact_det = ((s1 - 95.0) + (s2 - 95.0)) * df_p1 + (s3 - 95.0) * df_d3;
    assert_close(
        pv_grid_det,
        exact_det,
        1e-12,
        "Zero-vol deterministic accumulator vs exact hand formula",
    );
}

// =============================================================================
// 4. TARF: Uncapped Limit (T_cap -> inf), Strict Dominance & Grid vs MC Parity
// =============================================================================

#[test]
fn tarf_uncapped_limit_strict_dominance_and_grid_vs_mc_parity() {
    let d0 = Date::from_ymd(2025, 5, 1).unwrap();
    let d_max = d0.add_days(400);
    let mkt = flat_market(d0, d_max, 0.04, 0.02, 0.14);
    let spot = 1.10;

    let schedule: Vec<(Date, Date)> = (1..=6)
        .map(|k| (d0.add_days(45 * k), d0.add_days(45 * k + 2)))
        .collect();
    let fixings: Vec<TarfFixing<f64>> = schedule
        .iter()
        .enumerate()
        .map(|(i, &(fd, sd))| TarfFixing::new(fd, sd, 1.08 + 0.005 * i as f64, 100.0, 1.0, 2.0))
        .collect();

    // 1) T_cap -> infinity equals exact leveraged Black-76 forward strip!
    let mut exact_strip = 0.0;
    for fix in &fixings {
        let df_pay = mkt
            .risk_free
            .relative_discount(d0, fix.settlement_date)
            .unwrap();
        let df_r = mkt
            .risk_free
            .relative_discount(d0, fix.fixing_date)
            .unwrap();
        let df_q = mkt.carry.relative_discount(d0, fix.fixing_date).unwrap();
        let var = mkt
            .variance
            .variance_increment(d0, fix.fixing_date)
            .unwrap();
        let fwd = spot * (df_q / df_r);
        let call = black76_price(fwd, fix.strike, var.sqrt(), 1.0, df_pay, true);
        let put = black76_price(fwd, fix.strike, var.sqrt(), 1.0, df_pay, false);
        exact_strip += fix.notional * (fix.upside_leverage * call - fix.downside_leverage * put);
    }

    let tarf_huge = DatedTarf::new(
        TarfDirection::Buy,
        TarfPosition::Long,
        fixings.clone(),
        1e6,
        TargetRedemptionCapMode::ExactCap,
    )
    .unwrap();
    assert_close(
        tarf_huge.price_uncapped_strip(d0, spot, &[], &mkt).unwrap(),
        exact_strip,
        1e-11,
        "TARF uncapped strip vs Black-76",
    );
    assert_close(
        tarf_huge
            .price_markov_grid(d0, spot, &[], &mkt, &TarfGridConfig::default())
            .unwrap(),
        exact_strip,
        1e-10,
        "TARF 2D grid (T_cap -> inf) vs Black-76",
    );

    // 2) Active target cap: strict dominance KnockOutNoFinalPay < ExactCap < FullFinalCoupon
    //    AND 2D Markov Grid vs CRN Monte Carlo parity within 2 MC SE for all 3 cap modes!
    let target_cap = 8.0; // ~8% of notional in FX points
    let grid_cfg = TarfGridConfig {
        num_spot_nodes: 60,
        num_accrual_nodes: 29,
        quad_points: 16,
        num_std_devs: 8.0,
    };
    let mc_cfg = TarfMcConfig {
        num_paths: 80_000,
        seed: 202505,
        antithetic: true,
        target_smoothing_eps: 0.0,
        barrier_smoothing_eps: 0.0,
    };

    let modes = [
        TargetRedemptionCapMode::KnockOutNoFinalPay,
        TargetRedemptionCapMode::ExactCap,
        TargetRedemptionCapMode::FullFinalCoupon,
    ];
    let mut grid_prices = [0.0; 3];
    let mut mc_prices = [0.0; 3];
    let mut mc_smooth_prices = [0.0; 3];

    for (idx, &mode) in modes.iter().enumerate() {
        let tarf = DatedTarf::new(
            TarfDirection::Buy,
            TarfPosition::Long,
            fixings.clone(),
            target_cap,
            mode,
        )
        .unwrap();
        let pv_grid = tarf
            .price_markov_grid(d0, spot, &[], &mkt, &grid_cfg)
            .unwrap();
        let mc = tarf.price_mc(d0, spot, &[], &mkt, &mc_cfg).unwrap();
        let mc_sm = tarf
            .price_mc(
                d0,
                spot,
                &[],
                &mkt,
                &TarfMcConfig {
                    target_smoothing_eps: 0.05,
                    ..mc_cfg
                },
            )
            .unwrap();
        grid_prices[idx] = pv_grid;
        mc_prices[idx] = mc.price;
        mc_smooth_prices[idx] = mc_sm.price;
        assert!(
            (pv_grid - mc.price).abs() <= 2.0 * mc.std_error,
            "Buy TARF ({mode:?}): grid={pv_grid:.6}, mc={:.6}, se={:.6}, z={:.2}",
            mc.price,
            mc.std_error,
            (pv_grid - mc.price).abs() / mc.std_error
        );
    }

    assert!(
        grid_prices[0] < grid_prices[1] && grid_prices[1] < grid_prices[2],
        "Strict dominance failed on 2D grid: {grid_prices:?}"
    );
    assert!(
        mc_prices[0] < mc_prices[1] && mc_prices[1] < mc_prices[2],
        "Strict dominance failed on exact MC: {mc_prices:?}"
    );
    assert!(
        mc_smooth_prices[0] < mc_smooth_prices[1] && mc_smooth_prices[1] < mc_smooth_prices[2],
        "Strict dominance failed on smoothed MC: {mc_smooth_prices:?}"
    );
}

// =============================================================================
// 5. TARF: Sell Direction, EKI & Range Per-Period Barriers, and Seasoned Fixings
// =============================================================================

#[test]
fn tarf_sell_barriers_and_seasoned_lifecycle() {
    let d0 = Date::from_ymd(2025, 2, 1).unwrap();
    let d_max = d0.add_days(400);
    let mkt = flat_market(d0, d_max, 0.05, 0.02, 0.22);
    let spot = 100.0;

    let schedule: Vec<(Date, Date)> = (1..=5)
        .map(|k| (d0.add_days(45 * k), d0.add_days(45 * k + 2)))
        .collect();
    let grid_cfg = TarfGridConfig {
        num_spot_nodes: 60,
        num_accrual_nodes: 25,
        quad_points: 16,
        num_std_devs: 8.0,
    };
    let mc_cfg = TarfMcConfig {
        num_paths: 80_000,
        seed: 9911,
        antithetic: true,
        target_smoothing_eps: 0.0,
        barrier_smoothing_eps: 0.0,
    };

    // 1) Sell TARF with per-period DownsideKnockIn (EKI at 108 >= strike 102)
    let eki_fixings: Vec<TarfFixing<f64>> = schedule
        .iter()
        .map(|&(fd, sd)| {
            TarfFixing::new(fd, sd, 102.0, 1.0, 1.0, 2.0)
                .with_barrier(TarfPeriodBarrier::DownsideKnockIn { level: 108.0 })
        })
        .collect();
    for mode in [
        TargetRedemptionCapMode::KnockOutNoFinalPay,
        TargetRedemptionCapMode::ExactCap,
        TargetRedemptionCapMode::FullFinalCoupon,
    ] {
        let tarf = DatedTarf::new(
            TarfDirection::Sell,
            TarfPosition::Long,
            eki_fixings.clone(),
            14.0,
            mode,
        )
        .unwrap();
        let pv_grid = tarf
            .price_markov_grid(d0, spot, &[], &mkt, &grid_cfg)
            .unwrap();
        let mc = tarf.price_mc(d0, spot, &[], &mkt, &mc_cfg).unwrap();
        assert!(
            (pv_grid - mc.price).abs() <= 2.0 * mc.std_error,
            "Sell EKI TARF ({mode:?}): grid={pv_grid:.6}, mc={:.6}, se={:.6}",
            mc.price,
            mc.std_error
        );
    }

    // 2) Buy TARF with per-period Range corridor [88, 122]
    let range_fixings: Vec<TarfFixing<f64>> = schedule
        .iter()
        .map(|&(fd, sd)| {
            TarfFixing::new(fd, sd, 98.0, 1.0, 1.0, 2.0).with_barrier(TarfPeriodBarrier::Range {
                lower: 88.0,
                upper: 122.0,
            })
        })
        .collect();
    let tarf_range = DatedTarf::new(
        TarfDirection::Buy,
        TarfPosition::Long,
        range_fixings,
        15.0,
        TargetRedemptionCapMode::ExactCap,
    )
    .unwrap();
    let pv_rng_grid = tarf_range
        .price_markov_grid(d0, spot, &[], &mkt, &grid_cfg)
        .unwrap();
    let pv_rng_mc = tarf_range.price_mc(d0, spot, &[], &mkt, &mc_cfg).unwrap();
    assert!(
        (pv_rng_grid - pv_rng_mc.price).abs() <= 2.0 * pv_rng_mc.std_error,
        "Buy Range TARF: grid={pv_rng_grid:.6}, mc={:.6}, se={:.6}",
        pv_rng_mc.price,
        pv_rng_mc.std_error
    );

    // 3) Seasoned TARF: initial_accrued_gain >= target_cap short-circuits immediately to 0.0!
    let tarf_done = DatedTarf::new(
        TarfDirection::Sell,
        TarfPosition::Long,
        eki_fixings.clone(),
        14.0,
        TargetRedemptionCapMode::ExactCap,
    )
    .unwrap()
    .with_initial_accrued_gain(14.0)
    .unwrap();
    assert_close(
        tarf_done
            .price_markov_grid(d0, spot, &[], &mkt, &grid_cfg)
            .unwrap(),
        0.0,
        1e-15,
        "TARF with A0 >= T_cap short-circuits to 0 (grid)",
    );
    let mc_done = tarf_done.price_mc(d0, spot, &[], &mkt, &mc_cfg).unwrap();
    assert_close(
        mc_done.price,
        0.0,
        1e-15,
        "TARF with A0 >= T_cap short-circuits to 0 (MC)",
    );
    assert_eq!(mc_done.num_paths, 0);

    // 4) Seasoned TARF with historical fixing before `as_of` partially accruing toward target_cap
    let as_of_mid = schedule[0].1.add_days(5);
    let mkt_mid = flat_market(as_of_mid, d_max, 0.05, 0.02, 0.22);
    // Fixing 0 was at S = 96.0 -> Sell gain = 102 - 96 = 6.0 < 14.0, already settled before as_of_mid.
    let hist = [(schedule[0].0, 96.0)];
    let tarf_seasoned = DatedTarf::new(
        TarfDirection::Sell,
        TarfPosition::Long,
        eki_fixings.clone(),
        14.0,
        TargetRedemptionCapMode::ExactCap,
    )
    .unwrap();
    let pv_seas_grid = tarf_seasoned
        .price_markov_grid(as_of_mid, 100.0, &hist, &mkt_mid, &grid_cfg)
        .unwrap();
    let pv_seas_mc = tarf_seasoned
        .price_mc(as_of_mid, 100.0, &hist, &mkt_mid, &mc_cfg)
        .unwrap();
    assert!(
        (pv_seas_grid - pv_seas_mc.price).abs() <= 2.0 * pv_seas_mc.std_error,
        "Seasoned TARF grid={pv_seas_grid:.6}, mc={:.6}, se={:.6}",
        pv_seas_mc.price,
        pv_seas_mc.std_error
    );

    // Equivalently, passing `initial_accrued_gain = 6.0` on only the remaining future fixings
    // must match the seasoned historical replay to machine precision!
    let tarf_equiv = DatedTarf::new(
        TarfDirection::Sell,
        TarfPosition::Long,
        eki_fixings[1..].to_vec(),
        14.0,
        TargetRedemptionCapMode::ExactCap,
    )
    .unwrap()
    .with_initial_accrued_gain(6.0)
    .unwrap();
    assert_close(
        tarf_equiv
            .price_markov_grid(as_of_mid, 100.0, &[], &mkt_mid, &grid_cfg)
            .unwrap(),
        pv_seas_grid,
        1e-13,
        "Seasoned historical replay == future schedule with equivalent A0",
    );

    // 5) Historical fixing that already hit target cap (S = 80 -> gain = 22 >= 14) with settlement < as_of_mid -> 0
    assert_close(
        tarf_seasoned
            .price_markov_grid(
                as_of_mid,
                100.0,
                &[(schedule[0].0, 80.0)],
                &mkt_mid,
                &grid_cfg,
            )
            .unwrap(),
        0.0,
        1e-14,
        "Historically redeemed TARF post-settlement == 0",
    );
}

// =============================================================================
// 6. Full AD Verification (Dual, Dual2, ArenaTape) & Zero-Tape-Leak on Err(...)
// =============================================================================

#[test]
fn accumulator_and_tarf_dual_dual2_and_arena_tape_ad_vs_fd() {
    let d0 = Date::from_ymd(2025, 6, 1).unwrap();
    let d_max = d0.add_days(300);

    // --- 6a) DatedAccumulator 1D Markov Grid: Dual & Dual2 Hessian vs central FD ---
    let acc_sched: Vec<(Date, Date)> = vec![
        (d0.add_days(30), d0.add_days(62)),
        (d0.add_days(60), d0.add_days(62)),
        (d0.add_days(90), d0.add_days(122)),
        (d0.add_days(120), d0.add_days(122)),
    ];
    let acc_grid_cfg = AccumulatorGridConfig {
        num_spot_nodes: 72,
        quad_points: 16,
        num_std_devs: 7.5,
    };

    check_ad_vs_fd!(
        [100.0, 94.0, 109.0, 0.05, 0.015, 0.24],
        [1e-3, 1e-3, 1e-3, 1e-5, 1e-5, 1e-4],
        |p| {
            let m = flat_market(d0, d_max, p[3], p[4], p[5]);
            let fixings = acc_sched
                .iter()
                .map(|&(fd, sd)| {
                    AccumulatorFixing::new(fd, sd, p[1], Real::one(), Real::from_f64(2.0))
                        .with_ko_settlement_date(fd)
                })
                .collect();
            DatedAccumulator::new(
                AccumulatorKind::Accumulator,
                AccumulatorPosition::Long,
                fixings,
                Some(p[2]),
                1,
                KnockOutSettlementTiming::ImmediateAtKnockOut {
                    include_ko_fixing: true,
                },
            )
            .unwrap()
            .price_markov_grid(d0, p[0], &[], &m, &acc_grid_cfg)
            .unwrap()
        },
        1e-5,
        2e-4,
        "DatedAccumulator Markov Grid (ImmediateAtKnockOut) Dual & Dual2 AD",
    );

    // --- 6b) DatedAccumulator CRN Monte Carlo (smoothed C^2 barrier): Dual vs CRN central FD ---
    let acc_mc_cfg = AccumulatorMcConfig {
        num_paths: 4_000,
        seed: 1357,
        antithetic: true,
        barrier_smoothing_eps: 0.02,
    };
    let acc_x0 = [100.0, 94.0, 109.0, 0.05, 0.015, 0.24];
    let acc_steps = [1e-4, 1e-4, 1e-4, 1e-5, 1e-5, 1e-4];
    let eval_acc_mc = |p: [f64; 6]| -> f64 {
        let m = flat_market(d0, d_max, p[3], p[4], p[5]);
        let fixings = acc_sched
            .iter()
            .map(|&(fd, sd)| {
                AccumulatorFixing::new(fd, sd, p[1], 1.0, 2.0).with_ko_settlement_date(fd)
            })
            .collect();
        DatedAccumulator::new(
            AccumulatorKind::Accumulator,
            AccumulatorPosition::Long,
            fixings,
            Some(p[2]),
            1,
            KnockOutSettlementTiming::PeriodEnd,
        )
        .unwrap()
        .price_mc(d0, p[0], &[], &m, &acc_mc_cfg)
        .unwrap()
        .price
    };
    let acc_d_in: [Dual<6>; 6] = core::array::from_fn(|i| Dual::variable(acc_x0[i], i));
    let acc_d_out = {
        let m = flat_market(d0, d_max, acc_d_in[3], acc_d_in[4], acc_d_in[5]);
        let fixings = acc_sched
            .iter()
            .map(|&(fd, sd)| {
                AccumulatorFixing::new(fd, sd, acc_d_in[1], Real::one(), Real::from_f64(2.0))
                    .with_ko_settlement_date(fd)
            })
            .collect();
        DatedAccumulator::new(
            AccumulatorKind::Accumulator,
            AccumulatorPosition::Long,
            fixings,
            Some(acc_d_in[2]),
            1,
            KnockOutSettlementTiming::PeriodEnd,
        )
        .unwrap()
        .price_mc(d0, acc_d_in[0], &[], &m, &acc_mc_cfg)
        .unwrap()
        .price
    };
    for i in 0..6 {
        let mut xp = acc_x0;
        let mut xm = acc_x0;
        xp[i] += acc_steps[i];
        xm[i] -= acc_steps[i];
        let fd = (eval_acc_mc(xp) - eval_acc_mc(xm)) / (2.0 * acc_steps[i]);
        assert_close(
            acc_d_out.d[i],
            fd,
            1e-4 * fd.abs().max(1.0),
            &format!("DatedAccumulator MC C^2 smoothed Dual grad[{i}] vs CRN FD"),
        );
    }

    // --- 6c) DatedTarf 2D Markov Grid: Dual & Dual2 Hessian vs central FD ---
    let tarf_sched: Vec<(Date, Date)> = (1..=4)
        .map(|k| (d0.add_days(45 * k), d0.add_days(45 * k + 2)))
        .collect();
    let tarf_grid_cfg = TarfGridConfig {
        num_spot_nodes: 44,
        num_accrual_nodes: 19,
        quad_points: 12,
        num_std_devs: 7.5,
    };

    for mode in [
        TargetRedemptionCapMode::ExactCap,
        TargetRedemptionCapMode::FullFinalCoupon,
        TargetRedemptionCapMode::KnockOutNoFinalPay,
    ] {
        check_ad_vs_fd!(
            [100.0, 98.0, 18.0, 0.05, 0.02, 0.22],
            [1e-3, 1e-3, 1e-3, 1e-5, 1e-5, 1e-4],
            |p| {
                let m = flat_market(d0, d_max, p[3], p[4], p[5]);
                let fixings = tarf_sched
                    .iter()
                    .map(|&(fd, sd)| {
                        TarfFixing::new(fd, sd, p[1], Real::one(), Real::one(), Real::from_f64(2.0))
                    })
                    .collect();
                DatedTarf::new(TarfDirection::Buy, TarfPosition::Long, fixings, p[2], mode)
                    .unwrap()
                    .price_markov_grid(d0, p[0], &[], &m, &tarf_grid_cfg)
                    .unwrap()
            },
            2e-5,
            5e-4,
            &format!("DatedTarf 2D Markov Grid ({mode:?}) Dual & Dual2 AD"),
        );
    }

    // --- 6d) DatedTarf CRN Monte Carlo (smoothed C^2 target): Dual vs CRN central FD ---
    let tarf_mc_cfg = TarfMcConfig {
        num_paths: 4_000,
        seed: 2468,
        antithetic: true,
        target_smoothing_eps: 0.04,
        barrier_smoothing_eps: 0.02,
    };
    let tarf_x0 = [100.0, 98.0, 18.0, 0.05, 0.02, 0.22];
    let tarf_steps = [1e-4, 1e-4, 1e-4, 1e-5, 1e-5, 1e-4];
    for mode in [
        TargetRedemptionCapMode::ExactCap,
        TargetRedemptionCapMode::FullFinalCoupon,
        TargetRedemptionCapMode::KnockOutNoFinalPay,
    ] {
        let eval_mc = |p: [f64; 6]| -> f64 {
            let m = flat_market(d0, d_max, p[3], p[4], p[5]);
            let fixings = tarf_sched
                .iter()
                .map(|&(fd, sd)| {
                    TarfFixing::new(fd, sd, p[1], 1.0, 1.0, 2.0)
                        .with_barrier(TarfPeriodBarrier::DownsideKnockIn { level: 92.0 })
                })
                .collect();
            DatedTarf::new(TarfDirection::Buy, TarfPosition::Long, fixings, p[2], mode)
                .unwrap()
                .price_mc(d0, p[0], &[], &m, &tarf_mc_cfg)
                .unwrap()
                .price
        };
        let d_in: [Dual<6>; 6] = core::array::from_fn(|i| Dual::variable(tarf_x0[i], i));
        let d_out = {
            let m = flat_market(d0, d_max, d_in[3], d_in[4], d_in[5]);
            let fixings = tarf_sched
                .iter()
                .map(|&(fd, sd)| {
                    TarfFixing::new(
                        fd,
                        sd,
                        d_in[1],
                        Real::one(),
                        Real::one(),
                        Real::from_f64(2.0),
                    )
                    .with_barrier(TarfPeriodBarrier::DownsideKnockIn {
                        level: Real::from_f64(92.0),
                    })
                })
                .collect();
            DatedTarf::new(
                TarfDirection::Buy,
                TarfPosition::Long,
                fixings,
                d_in[2],
                mode,
            )
            .unwrap()
            .price_mc(d0, d_in[0], &[], &m, &tarf_mc_cfg)
            .unwrap()
            .price
        };
        for i in 0..6 {
            let mut xp = tarf_x0;
            let mut xm = tarf_x0;
            xp[i] += tarf_steps[i];
            xm[i] -= tarf_steps[i];
            let fd = (eval_mc(xp) - eval_mc(xm)) / (2.0 * tarf_steps[i]);
            assert_close(
                d_out.d[i],
                fd,
                2e-4 * fd.abs().max(1.0),
                &format!("DatedTarf MC ({mode:?}) Dual grad[{i}] vs CRN FD"),
            );
        }
    }

    // --- 6e) ArenaTape Reverse-Mode AD + TapeScope::rollback_on_err Zero-Leak Audit ---
    let guard_6e = TapeScope::guard_with_capacity(16_384);
    let s_tv = TapeScope::with_active(|t| t.variable(100.0));
    let k_tv = TapeScope::with_active(|t| t.variable(94.0));
    let h_tv = TapeScope::with_active(|t| t.variable(109.0));
    let cap_tv = TapeScope::with_active(|t| t.variable(18.0));
    let r_tv = TapeScope::with_active(|t| t.variable(0.05));
    let q_tv = TapeScope::with_active(|t| t.variable(0.015));
    let v_tv = TapeScope::with_active(|t| t.variable(0.24));
    let mkt_tv = flat_market(d0, d_max, r_tv, q_tv, v_tv);

    let acc_fix_tv: Vec<_> = acc_sched
        .iter()
        .map(|&(fd, sd)| {
            AccumulatorFixing::new(fd, sd, k_tv, Real::one(), Real::from_f64(2.0))
                .with_ko_settlement_date(fd)
        })
        .collect();
    let acc_tv = DatedAccumulator::new(
        AccumulatorKind::Accumulator,
        AccumulatorPosition::Long,
        acc_fix_tv,
        Some(h_tv),
        1,
        KnockOutSettlementTiming::PeriodEnd,
    )
    .unwrap();

    let tarf_fix_tv: Vec<_> = tarf_sched
        .iter()
        .map(|&(fd, sd)| {
            TarfFixing::new(fd, sd, k_tv, Real::one(), Real::one(), Real::from_f64(2.0))
        })
        .collect();
    let tarf_tv = DatedTarf::new(
        TarfDirection::Buy,
        TarfPosition::Long,
        tarf_fix_tv,
        cap_tv,
        TargetRedemptionCapMode::ExactCap,
    )
    .unwrap();

    // Verify zero tape leak on every error path!
    let bad_neg = -s_tv;
    let tape_len_before_errs = TapeScope::with_active(|t| t.len());
    assert!(
        acc_tv
            .price_markov_grid(d0, bad_neg, &[], &mkt_tv, &acc_grid_cfg)
            .is_err()
    );
    assert!(
        acc_tv
            .price_mc(
                d0,
                s_tv,
                &[],
                &mkt_tv,
                &AccumulatorMcConfig {
                    num_paths: 0,
                    ..Default::default()
                }
            )
            .is_err()
    );
    assert!(
        acc_tv
            .price_markov_grid(d0.add_days(40), s_tv, &[], &mkt_tv, &acc_grid_cfg)
            .is_err()
    );
    assert!(
        tarf_tv
            .price_markov_grid(d0, bad_neg, &[], &mkt_tv, &tarf_grid_cfg)
            .is_err()
    );
    assert!(
        tarf_tv
            .price_mc(
                d0,
                s_tv,
                &[],
                &mkt_tv,
                &TarfMcConfig {
                    target_smoothing_eps: 1.5,
                    ..Default::default()
                }
            )
            .is_err()
    );
    assert!(
        DatedTarf::new(
            TarfDirection::Buy,
            TarfPosition::Long,
            vec![],
            cap_tv,
            TargetRedemptionCapMode::ExactCap
        )
        .is_err()
    );
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        tape_len_before_errs,
        "TapeScope::rollback_on_err must leave ArenaTape length unchanged on Err(...)"
    );

    // Record both Accumulator 1D Markov Grid and TARF 2D Markov Grid on ArenaTape
    let acc_out_tv = acc_tv
        .price_markov_grid(d0, s_tv, &[], &mkt_tv, &acc_grid_cfg)
        .unwrap();
    let tarf_out_tv = tarf_tv
        .price_markov_grid(
            d0,
            s_tv,
            &[],
            &mkt_tv,
            &TarfGridConfig {
                num_spot_nodes: 32,
                num_accrual_nodes: 15,
                quad_points: 12,
                num_std_devs: 7.5,
            },
        )
        .unwrap();

    let mut tape: ArenaTape = guard_6e.stop().unwrap();

    // Check Accumulator reverse-mode gradient against Dual primal gradient
    let adj_acc = tape.gradient_from(acc_out_tv);
    let eps = 1e-4;
    let eval_acc_f64 = |s: f64, k: f64, h: f64, r: f64, q: f64, v: f64| -> f64 {
        let m = flat_market(d0, d_max, r, q, v);
        let fx = acc_sched
            .iter()
            .map(|&(fd, sd)| {
                AccumulatorFixing::new(fd, sd, k, 1.0, 2.0).with_ko_settlement_date(fd)
            })
            .collect();
        DatedAccumulator::new(
            AccumulatorKind::Accumulator,
            AccumulatorPosition::Long,
            fx,
            Some(h),
            1,
            KnockOutSettlementTiming::PeriodEnd,
        )
        .unwrap()
        .price_markov_grid(d0, s, &[], &m, &acc_grid_cfg)
        .unwrap()
    };
    let fd_acc_s = (eval_acc_f64(100.0 + eps, 94.0, 109.0, 0.05, 0.015, 0.24)
        - eval_acc_f64(100.0 - eps, 94.0, 109.0, 0.05, 0.015, 0.24))
        / (2.0 * eps);
    let fd_acc_h = (eval_acc_f64(100.0, 94.0, 109.0 + eps, 0.05, 0.015, 0.24)
        - eval_acc_f64(100.0, 94.0, 109.0 - eps, 0.05, 0.015, 0.24))
        / (2.0 * eps);
    let fd_acc_v = (eval_acc_f64(100.0, 94.0, 109.0, 0.05, 0.015, 0.24 + eps)
        - eval_acc_f64(100.0, 94.0, 109.0, 0.05, 0.015, 0.24 - eps))
        / (2.0 * eps);
    assert_close(
        adj_acc.gradient(s_tv),
        fd_acc_s,
        1e-5,
        "Accumulator TapeVar delta",
    );
    assert_close(
        adj_acc.gradient(h_tv),
        fd_acc_h,
        1e-5,
        "Accumulator TapeVar barrier delta",
    );
    assert_close(
        adj_acc.gradient(v_tv),
        fd_acc_v,
        1e-4,
        "Accumulator TapeVar vega",
    );

    // Check TARF reverse-mode gradient against FD
    let adj_tarf = tape.gradient_from(tarf_out_tv);
    let tarf_small_cfg = TarfGridConfig {
        num_spot_nodes: 32,
        num_accrual_nodes: 15,
        quad_points: 12,
        num_std_devs: 7.5,
    };
    let eval_tarf_f64 = |s: f64, k: f64, cap: f64, r: f64, q: f64, v: f64| -> f64 {
        let m = flat_market(d0, d_max, r, q, v);
        let fx = tarf_sched
            .iter()
            .map(|&(fd, sd)| TarfFixing::new(fd, sd, k, 1.0, 1.0, 2.0))
            .collect();
        DatedTarf::new(
            TarfDirection::Buy,
            TarfPosition::Long,
            fx,
            cap,
            TargetRedemptionCapMode::ExactCap,
        )
        .unwrap()
        .price_markov_grid(d0, s, &[], &m, &tarf_small_cfg)
        .unwrap()
    };
    let fd_tarf_s = (eval_tarf_f64(100.0 + eps, 94.0, 18.0, 0.05, 0.015, 0.24)
        - eval_tarf_f64(100.0 - eps, 94.0, 18.0, 0.05, 0.015, 0.24))
        / (2.0 * eps);
    let fd_tarf_cap = (eval_tarf_f64(100.0, 94.0, 18.0 + eps, 0.05, 0.015, 0.24)
        - eval_tarf_f64(100.0, 94.0, 18.0 - eps, 0.05, 0.015, 0.24))
        / (2.0 * eps);
    let fd_tarf_v = (eval_tarf_f64(100.0, 94.0, 18.0, 0.05, 0.015, 0.24 + eps)
        - eval_tarf_f64(100.0, 94.0, 18.0, 0.05, 0.015, 0.24 - eps))
        / (2.0 * eps);
    assert_close(
        adj_tarf.gradient(s_tv),
        fd_tarf_s,
        1e-5,
        "TARF TapeVar delta",
    );
    assert_close(
        adj_tarf.gradient(cap_tv),
        fd_tarf_cap,
        1e-5,
        "TARF TapeVar target_cap delta",
    );
    assert_close(
        adj_tarf.gradient(v_tv),
        fd_tarf_v,
        1e-4,
        "TARF TapeVar vega",
    );

    tape.clear();
}

// =============================================================================
// 7. Single-Period Exact Analytic TARF, Zero-Vol TARF, Uniform & On-Fixing-Date
// =============================================================================

#[test]
fn tarf_single_period_closed_form_and_zero_vol_exactness() {
    let d0 = Date::from_ymd(2025, 7, 1).unwrap();
    let d1 = d0.add_days(90);
    let s1 = d1.add_days(2);
    let d_max = d0.add_days(400);
    let mkt = flat_market(d0, d_max, 0.045, 0.015, 0.22);

    let spot = 100.0;
    let strike = 96.0;
    let notional = 2.0;
    let l_pos = 1.0;
    let l_neg = 2.5;
    let target_cap = 26.0;
    let a0 = 6.0;
    let rem_cap = target_cap - a0; // 20.0 -> k_cap = 96 + 20 / 2 = 106.0
    let k_cap = strike + rem_cap / (notional * l_pos);

    let df_pay = mkt.risk_free.relative_discount(d0, s1).unwrap();
    let df_r = mkt.risk_free.relative_discount(d0, d1).unwrap();
    let df_q = mkt.carry.relative_discount(d0, d1).unwrap();
    let sig = mkt.variance.variance_increment(d0, d1).unwrap().sqrt();
    let fwd = spot * (df_q / df_r);

    let call_k = black76_price(fwd, strike, sig, 1.0, df_pay, true);
    let call_cap = black76_price(fwd, k_cap, sig, 1.0, df_pay, true);
    let put_k = black76_price(fwd, strike, sig, 1.0, df_pay, false);
    let d2_cap = ((fwd / k_cap).ln() - 0.5 * sig * sig) / sig;
    let digital_cap = df_pay * norm_cdf(d2_cap);

    let exact_full = notional * (l_pos * call_k - l_neg * put_k);
    let exact_cap = notional * (l_pos * (call_k - call_cap) - l_neg * put_k);
    let exact_no_pay = exact_cap - rem_cap * digital_cap;

    let grid_cfg = TarfGridConfig::default();
    for (mode, expected) in [
        (TargetRedemptionCapMode::FullFinalCoupon, exact_full),
        (TargetRedemptionCapMode::ExactCap, exact_cap),
        (TargetRedemptionCapMode::KnockOutNoFinalPay, exact_no_pay),
    ] {
        let tarf = DatedTarf::uniform(
            TarfDirection::Buy,
            TarfPosition::Long,
            &[(d1, s1)],
            strike,
            notional,
            l_pos,
            l_neg,
            target_cap,
            mode,
        )
        .unwrap()
        .with_initial_accrued_gain(a0)
        .unwrap();
        let pv = tarf
            .price_markov_grid(d0, spot, &[], &mkt, &grid_cfg)
            .unwrap();
        assert_close(pv, expected, 1e-11, &format!("M=1 TARF {mode:?} exact"));

        // Long + Short == 0
        let short_tarf = DatedTarf {
            position: TarfPosition::Short,
            ..tarf.clone()
        };
        assert_close(
            pv + short_tarf
                .price_markov_grid(d0, spot, &[], &mkt, &grid_cfg)
                .unwrap(),
            0.0,
            1e-12,
            "TARF Long + Short == 0",
        );
    }

    // Zero-vol deterministic multi-period TARF across all 3 cap modes
    let mkt_z = flat_market(d0, d_max, 0.12, 0.0, 0.0);
    let sched: Vec<(Date, Date)> = (1..=4)
        .map(|k| (d0.add_days(60 * k), d0.add_days(60 * k + 2)))
        .collect();
    // S(60d)=101.9921 (gain 1.9921), S(120d)=104.0240 (cum 6.0161 >= cap 5.0 -> hits on fixing 2!)
    let s_1 = 100.0 * (0.12 * 60.0 / 365.0_f64).exp();
    let s_2 = 100.0 * (0.12 * 120.0 / 365.0_f64).exp();
    let g1 = s_1 - 100.0;
    let g2 = s_2 - 100.0;
    let df1 = (-0.12 * 62.0 / 365.0_f64).exp();
    let df2 = (-0.12 * 122.0 / 365.0_f64).exp();
    let cap = 5.0;
    for (mode, expected) in [
        (
            TargetRedemptionCapMode::ExactCap,
            g1 * df1 + (cap - g1) * df2,
        ),
        (
            TargetRedemptionCapMode::FullFinalCoupon,
            g1 * df1 + g2 * df2,
        ),
        (TargetRedemptionCapMode::KnockOutNoFinalPay, g1 * df1),
    ] {
        let tarf = DatedTarf::uniform(
            TarfDirection::Buy,
            TarfPosition::Long,
            &sched,
            100.0,
            1.0,
            1.0,
            2.0,
            cap,
            mode,
        )
        .unwrap();
        let pv_g = tarf
            .price_markov_grid(d0, 100.0, &[], &mkt_z, &grid_cfg)
            .unwrap();
        let pv_m = tarf
            .price_mc(
                d0,
                100.0,
                &[],
                &mkt_z,
                &TarfMcConfig {
                    num_paths: 32,
                    ..Default::default()
                },
            )
            .unwrap()
            .price;
        assert_close(
            pv_g,
            expected,
            1e-12,
            &format!("Zero-vol TARF grid {mode:?}"),
        );
        assert_close(pv_m, expected, 1e-12, &format!("Zero-vol TARF MC {mode:?}"));
    }

    // Valuation right on a fixing date (`as_of == sched[0].0`) defaulting to `spot` vs explicit fixing
    let as_of_fix = sched[0].0;
    let mkt_f = flat_market(as_of_fix, d_max, 0.05, 0.01, 0.20);
    let acc_u = DatedAccumulator::uniform(
        AccumulatorKind::Accumulator,
        AccumulatorPosition::Long,
        &sched,
        96.0,
        1.0,
        2.0,
        Some(112.0),
        0,
        KnockOutSettlementTiming::PeriodEnd,
    )
    .unwrap();
    let pv_default = acc_u
        .price_markov_grid(
            as_of_fix,
            101.0,
            &[],
            &mkt_f,
            &AccumulatorGridConfig::default(),
        )
        .unwrap();
    let pv_explicit = acc_u
        .price_markov_grid(
            as_of_fix,
            101.0,
            &[(as_of_fix, 101.0)],
            &mkt_f,
            &AccumulatorGridConfig::default(),
        )
        .unwrap();
    assert_close(
        pv_default,
        pv_explicit,
        1e-13,
        "On-fixing-date valuation defaults to spot",
    );
}

// =============================================================================
// 8. Non-Flat Term-Structure Curves, Validation Guards & Mid-Replay Rollback
// =============================================================================

#[test]
fn non_flat_term_structure_and_validation_guards() {
    let d0 = Date::from_ymd(2025, 1, 15).unwrap();
    let dc = DayCounter::Act365Fixed;
    let knots = [
        d0.add_days(60),
        d0.add_days(150),
        d0.add_days(270),
        d0.add_days(390),
    ];
    let ts: Vec<f64> = knots
        .iter()
        .map(|&d| dc.year_fraction(d0, d, None, None))
        .collect();
    // Non-flat rates (3% -> 6%), carry (1% -> 2.5%), and piecewise-varying vol (18% -> 30%)
    let rf = EquityDiscountCurve::from_log_discounts(
        d0,
        dc.clone(),
        vec![
            (knots[0], -0.03 * ts[0]),
            (knots[1], -0.042 * ts[1]),
            (knots[2], -0.052 * ts[2]),
            (knots[3], -0.060 * ts[3]),
        ],
    )
    .unwrap();
    let carry = EquityDiscountCurve::from_log_discounts(
        d0,
        dc.clone(),
        vec![
            (knots[0], -0.010 * ts[0]),
            (knots[1], -0.015 * ts[1]),
            (knots[2], -0.020 * ts[2]),
            (knots[3], -0.025 * ts[3]),
        ],
    )
    .unwrap();
    let var = EquityVarianceCurve::new(
        d0,
        dc,
        vec![
            (knots[0], 0.18_f64.powi(2) * ts[0]),
            (knots[1], 0.22_f64.powi(2) * ts[1]),
            (knots[2], 0.26_f64.powi(2) * ts[2]),
            (knots[3], 0.29_f64.powi(2) * ts[3]),
        ],
    )
    .unwrap();
    let mkt = DatedEquityMarket {
        risk_free: rf,
        carry,
        variance: var,
    };

    let sched: Vec<(Date, Date)> = (1..=6)
        .map(|k| (d0.add_days(55 * k), d0.add_days(55 * k + 3)))
        .collect();
    let acc = DatedAccumulator::uniform(
        AccumulatorKind::Accumulator,
        AccumulatorPosition::Long,
        &sched,
        96.0,
        1.0,
        2.0,
        Some(112.0),
        1,
        KnockOutSettlementTiming::ImmediateAtKnockOut {
            include_ko_fixing: true,
        },
    )
    .unwrap();
    let invalid_grid = AccumulatorGridConfig {
        num_spot_nodes: usize::MAX,
        ..Default::default()
    };
    assert!(matches!(
        acc.price_markov_grid(d0, 100., &[], &mkt, &invalid_grid),
        Err(AccumulatorTarfError::InvalidInput(_))
    ));
    let acc_g = acc
        .price_markov_grid(d0, 100.0, &[], &mkt, &AccumulatorGridConfig::default())
        .unwrap();
    let acc_m = acc
        .price_mc(
            d0,
            100.0,
            &[],
            &mkt,
            &AccumulatorMcConfig {
                num_paths: 80_000,
                seed: 5511,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(
        (acc_g - acc_m.price).abs() <= 2.0 * acc_m.std_error,
        "Non-flat Accumulator grid={acc_g:.6}, mc={:.6}, se={:.6}",
        acc_m.price,
        acc_m.std_error
    );

    let tarf = DatedTarf::uniform(
        TarfDirection::Buy,
        TarfPosition::Long,
        &sched,
        98.0,
        1.0,
        1.0,
        2.0,
        22.0,
        TargetRedemptionCapMode::ExactCap,
    )
    .unwrap();
    let invalid_grid = TarfGridConfig {
        num_accrual_nodes: usize::MAX,
        ..Default::default()
    };
    assert!(matches!(
        tarf.price_markov_grid(d0, 100., &[], &mkt, &invalid_grid),
        Err(AccumulatorTarfError::InvalidInput(_))
    ));
    let tarf_g = tarf
        .price_markov_grid(d0, 100.0, &[], &mkt, &TarfGridConfig::default())
        .unwrap();
    let tarf_m = tarf
        .price_mc(
            d0,
            100.0,
            &[],
            &mkt,
            &TarfMcConfig {
                num_paths: 80_000,
                seed: 5522,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(
        (tarf_g - tarf_m.price).abs() <= 2.0 * tarf_m.std_error,
        "Non-flat TARF grid={tarf_g:.6}, mc={:.6}, se={:.6}",
        tarf_m.price,
        tarf_m.std_error
    );

    // Validation & error guards
    assert!(matches!(
        DatedAccumulator::uniform(
            AccumulatorKind::Accumulator,
            AccumulatorPosition::Long,
            &sched,
            96.0,
            1.0,
            2.0,
            Some(110.0),
            sched.len() + 1,
            KnockOutSettlementTiming::PeriodEnd,
        ),
        Err(AccumulatorTarfError::InvalidInput(_))
    ));
    assert!(matches!(
        DatedAccumulator::new(
            AccumulatorKind::Accumulator,
            AccumulatorPosition::Long,
            vec![
                AccumulatorFixing::new(sched[0].0, sched[0].1, 96.0, 1.0, 2.0)
                    .with_ko_settlement_date(sched[0].1.add_days(1))
            ],
            Some(110.0),
            0,
            KnockOutSettlementTiming::PeriodEnd,
        ),
        Err(AccumulatorTarfError::InvalidInput(_))
    ));
    assert!(matches!(
        DatedTarf::new(
            TarfDirection::Buy,
            TarfPosition::Long,
            vec![
                TarfFixing::new(sched[0].0, sched[0].1, 100.0, 1.0, 1.0, 2.0)
                    .with_barrier(TarfPeriodBarrier::DownsideKnockIn { level: 105.0 })
            ],
            10.0,
            TargetRedemptionCapMode::ExactCap,
        ),
        Err(AccumulatorTarfError::InvalidInput(_))
    ));
    assert!(matches!(
        DatedTarf::new(
            TarfDirection::Sell,
            TarfPosition::Long,
            vec![
                TarfFixing::new(sched[0].0, sched[0].1, 100.0, 1.0, 1.0, 2.0)
                    .with_barrier(TarfPeriodBarrier::DownsideKnockIn { level: 95.0 })
            ],
            10.0,
            TargetRedemptionCapMode::ExactCap,
        ),
        Err(AccumulatorTarfError::InvalidInput(_))
    ));
    assert!(matches!(
        DatedTarf::new(
            TarfDirection::Buy,
            TarfPosition::Long,
            vec![
                TarfFixing::new(sched[0].0, sched[0].1, 100.0, 1.0, 1.0, 2.0).with_barrier(
                    TarfPeriodBarrier::Range {
                        lower: 110.0,
                        upper: 105.0
                    }
                )
            ],
            10.0,
            TargetRedemptionCapMode::ExactCap,
        ),
        Err(AccumulatorTarfError::InvalidInput(_))
    ));
    assert!(matches!(
        acc.price_markov_grid(
            d0,
            100.0,
            &[(sched[0].0, 100.0), (sched[0].0, 101.0)],
            &mkt,
            &AccumulatorGridConfig::default(),
        ),
        Err(AccumulatorTarfError::InvalidInput(_))
    ));

    // Mid-replay TapeScope::rollback_on_err check: fixing 0 pushes TapeVar nodes, fixing 1 is missing -> 0 tape leak!
    let as_of_late = sched[1].0.add_days(5);
    let guard_late = TapeScope::guard_with_capacity(4_096);
    let s_tv = TapeScope::with_active(|t| t.variable(100.0));
    let k_tv = TapeScope::with_active(|t| t.variable(96.0));
    let h_tv = TapeScope::with_active(|t| t.variable(112.0));
    let cap_tv = TapeScope::with_active(|t| t.variable(22.0));
    let r_tv = TapeScope::with_active(|t| t.variable(0.05));
    let q_tv = TapeScope::with_active(|t| t.variable(0.01));
    let v_tv = TapeScope::with_active(|t| t.variable(0.22));
    let f0_tv = TapeScope::with_active(|t| t.variable(99.0));
    let mkt_tv = flat_market(as_of_late, d0.add_days(400), r_tv, q_tv, v_tv);
    let acc_tv = DatedAccumulator::uniform(
        AccumulatorKind::Accumulator,
        AccumulatorPosition::Long,
        &sched,
        k_tv,
        Real::one(),
        Real::from_f64(2.0),
        Some(h_tv),
        0,
        KnockOutSettlementTiming::PeriodEnd,
    )
    .unwrap();
    let tarf_tv = DatedTarf::uniform(
        TarfDirection::Buy,
        TarfPosition::Long,
        &sched,
        k_tv,
        Real::one(),
        Real::one(),
        Real::from_f64(2.0),
        cap_tv,
        TargetRedemptionCapMode::ExactCap,
    )
    .unwrap();

    let len_before = TapeScope::with_active(|t| t.len());
    assert_eq!(
        acc_tv.price_markov_grid(
            as_of_late,
            s_tv,
            &[(sched[0].0, f0_tv)],
            &mkt_tv,
            &AccumulatorGridConfig::default(),
        ),
        Err(AccumulatorTarfError::MissingFixing(sched[1].0))
    );
    assert_eq!(
        tarf_tv.price_markov_grid(
            as_of_late,
            s_tv,
            &[(sched[0].0, f0_tv)],
            &mkt_tv,
            &TarfGridConfig::default(),
        ),
        Err(AccumulatorTarfError::MissingFixing(sched[1].0))
    );
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        len_before,
        "Mid-replay MissingFixing must roll back all TapeVar nodes"
    );
    let mut tape: ArenaTape = guard_late.stop().unwrap();
    tape.clear();
}

// =============================================================================
// 9. Decumulator & Seasoned EKI TARF Dual2 AD + ExactCap eps=0 & MC ArenaTape AD
// =============================================================================

#[test]
fn decumulator_and_seasoned_eki_tarf_ad_and_exactcap_mc_ad() {
    let d0 = Date::from_ymd(2025, 8, 1).unwrap();
    let d_max = d0.add_days(300);
    let sched: Vec<(Date, Date)> = (1..=4)
        .map(|k| (d0.add_days(45 * k), d0.add_days(45 * k + 2)))
        .collect();

    // 9a) Decumulator 1D Markov Grid: Dual & Dual2 Hessian vs central FD
    let dec_cfg = AccumulatorGridConfig {
        num_spot_nodes: 72,
        quad_points: 16,
        num_std_devs: 7.5,
    };
    check_ad_vs_fd!(
        [100.0, 105.0, 91.0, 0.045, 0.018, 0.22],
        [1e-3, 1e-3, 1e-3, 1e-5, 1e-5, 1e-4],
        |p| {
            let m = flat_market(d0, d_max, p[3], p[4], p[5]);
            DatedAccumulator::uniform(
                AccumulatorKind::Decumulator,
                AccumulatorPosition::Long,
                &sched,
                p[1],
                Real::one(),
                Real::from_f64(2.0),
                Some(p[2]),
                1,
                KnockOutSettlementTiming::PeriodEnd,
            )
            .unwrap()
            .price_markov_grid(d0, p[0], &[], &m, &dec_cfg)
            .unwrap()
        },
        2e-5,
        3e-4,
        "Decumulator Markov Grid Dual & Dual2 AD",
    );

    // 9b) Seasoned EKI Buy TARF 2D Markov Grid: Dual & Dual2 w.r.t. [S, K, T_cap, A0, EKI, vol]
    let tarf_cfg = TarfGridConfig {
        num_spot_nodes: 44,
        num_accrual_nodes: 19,
        quad_points: 12,
        num_std_devs: 7.5,
    };
    check_ad_vs_fd!(
        [100.0, 98.0, 22.0, 4.0, 91.0, 0.24],
        [1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 1e-4],
        |p| {
            let m = flat_market(d0, d_max, Real::from_f64(0.05), Real::from_f64(0.02), p[5]);
            let fx = sched
                .iter()
                .map(|&(fd, sd)| {
                    TarfFixing::new(fd, sd, p[1], Real::one(), Real::one(), Real::from_f64(2.0))
                        .with_barrier(TarfPeriodBarrier::DownsideKnockIn { level: p[4] })
                })
                .collect();
            DatedTarf::new(
                TarfDirection::Buy,
                TarfPosition::Long,
                fx,
                p[2],
                TargetRedemptionCapMode::ExactCap,
            )
            .unwrap()
            .with_initial_accrued_gain(p[3])
            .unwrap()
            .price_markov_grid(d0, p[0], &[], &m, &tarf_cfg)
            .unwrap()
        },
        3e-5,
        8e-4,
        "Seasoned EKI Buy TARF 2D Grid Dual & Dual2 AD",
    );

    // 9c) ExactCap MC with eps = 0.0 (exact piecewise-smooth min-clipping, downside_leverage = 0):
    //     pathwise Dual gradient vs CRN central FD!
    let mc_exact_cfg = TarfMcConfig {
        num_paths: 4_000,
        seed: 7777,
        antithetic: true,
        target_smoothing_eps: 0.0,
        barrier_smoothing_eps: 0.0,
    };
    let x0 = [100.0, 98.0, 16.0, 0.05, 0.02, 0.22];
    let steps = [1e-6, 1e-6, 1e-6, 1e-7, 1e-7, 1e-7];
    let eval_exact_mc = |p: [f64; 6]| -> f64 {
        let m = flat_market(d0, d_max, p[3], p[4], p[5]);
        DatedTarf::uniform(
            TarfDirection::Buy,
            TarfPosition::Long,
            &sched,
            p[1],
            1.0,
            1.0,
            0.0,
            p[2],
            TargetRedemptionCapMode::ExactCap,
        )
        .unwrap()
        .price_mc(d0, p[0], &[], &m, &mc_exact_cfg)
        .unwrap()
        .price
    };
    let d_in: [Dual<6>; 6] = core::array::from_fn(|i| Dual::variable(x0[i], i));
    let d_out = {
        let m = flat_market(d0, d_max, d_in[3], d_in[4], d_in[5]);
        DatedTarf::uniform(
            TarfDirection::Buy,
            TarfPosition::Long,
            &sched,
            d_in[1],
            Real::one(),
            Real::one(),
            Real::zero(),
            d_in[2],
            TargetRedemptionCapMode::ExactCap,
        )
        .unwrap()
        .price_mc(d0, d_in[0], &[], &m, &mc_exact_cfg)
        .unwrap()
        .price
    };
    for i in 0..6 {
        let (mut xp, mut xm) = (x0, x0);
        xp[i] += steps[i];
        xm[i] -= steps[i];
        let fd = (eval_exact_mc(xp) - eval_exact_mc(xm)) / (2.0 * steps[i]);
        assert_close(
            d_out.d[i],
            fd,
            1e-5 * fd.abs().max(1.0),
            &format!("ExactCap MC (eps=0) pathwise Dual grad[{i}] vs CRN FD"),
        );
    }

    // 9d) ArenaTape reverse-mode AD on smoothed CRN Monte Carlo for Accumulator & TARF
    let acc_mc_cfg = AccumulatorMcConfig {
        num_paths: 1_000,
        seed: 8888,
        antithetic: true,
        barrier_smoothing_eps: 0.025,
    };
    let tarf_mc_cfg = TarfMcConfig {
        num_paths: 1_000,
        seed: 9999,
        antithetic: true,
        target_smoothing_eps: 0.04,
        barrier_smoothing_eps: 0.0,
    };
    let guard_mc = TapeScope::guard_with_capacity(16_384);
    let s_tv = TapeScope::with_active(|t| t.variable(100.0));
    let k_tv = TapeScope::with_active(|t| t.variable(96.0));
    let h_tv = TapeScope::with_active(|t| t.variable(110.0));
    let cap_tv = TapeScope::with_active(|t| t.variable(16.0));
    let r_tv = TapeScope::with_active(|t| t.variable(0.05));
    let q_tv = TapeScope::with_active(|t| t.variable(0.02));
    let v_tv = TapeScope::with_active(|t| t.variable(0.22));
    let mkt_tv = flat_market(d0, d_max, r_tv, q_tv, v_tv);

    let acc_mc_tv = DatedAccumulator::uniform(
        AccumulatorKind::Accumulator,
        AccumulatorPosition::Long,
        &sched,
        k_tv,
        Real::one(),
        Real::from_f64(2.0),
        Some(h_tv),
        1,
        KnockOutSettlementTiming::ImmediateAtKnockOut {
            include_ko_fixing: false,
        },
    )
    .unwrap()
    .price_mc(d0, s_tv, &[], &mkt_tv, &acc_mc_cfg)
    .unwrap()
    .price;
    let tarf_mc_tv = DatedTarf::uniform(
        TarfDirection::Buy,
        TarfPosition::Long,
        &sched,
        k_tv,
        Real::one(),
        Real::one(),
        Real::from_f64(2.0),
        cap_tv,
        TargetRedemptionCapMode::FullFinalCoupon,
    )
    .unwrap()
    .price_mc(d0, s_tv, &[], &mkt_tv, &tarf_mc_cfg)
    .unwrap()
    .price;
    let mut tape: ArenaTape = guard_mc.stop().unwrap();

    let adj_acc_mc = tape.gradient_from(acc_mc_tv);
    let adj_tarf_mc = tape.gradient_from(tarf_mc_tv);
    let h_fd = 1e-4;
    let eval_acc_mc = |s: f64, h: f64| {
        let m = flat_market(d0, d_max, 0.05, 0.02, 0.22);
        DatedAccumulator::uniform(
            AccumulatorKind::Accumulator,
            AccumulatorPosition::Long,
            &sched,
            96.0,
            1.0,
            2.0,
            Some(h),
            1,
            KnockOutSettlementTiming::ImmediateAtKnockOut {
                include_ko_fixing: false,
            },
        )
        .unwrap()
        .price_mc(d0, s, &[], &m, &acc_mc_cfg)
        .unwrap()
        .price
    };
    let eval_tarf_mc = |s: f64, cap: f64| {
        let m = flat_market(d0, d_max, 0.05, 0.02, 0.22);
        DatedTarf::uniform(
            TarfDirection::Buy,
            TarfPosition::Long,
            &sched,
            96.0,
            1.0,
            1.0,
            2.0,
            cap,
            TargetRedemptionCapMode::FullFinalCoupon,
        )
        .unwrap()
        .price_mc(d0, s, &[], &m, &tarf_mc_cfg)
        .unwrap()
        .price
    };
    assert_close(
        adj_acc_mc.gradient(s_tv),
        (eval_acc_mc(100.0 + h_fd, 110.0) - eval_acc_mc(100.0 - h_fd, 110.0)) / (2.0 * h_fd),
        1e-4,
        "Accumulator MC TapeVar delta vs CRN FD",
    );
    assert_close(
        adj_acc_mc.gradient(h_tv),
        (eval_acc_mc(100.0, 110.0 + h_fd) - eval_acc_mc(100.0, 110.0 - h_fd)) / (2.0 * h_fd),
        1e-4,
        "Accumulator MC TapeVar barrier delta vs CRN FD",
    );
    assert_close(
        adj_tarf_mc.gradient(s_tv),
        (eval_tarf_mc(100.0 + h_fd, 16.0) - eval_tarf_mc(100.0 - h_fd, 16.0)) / (2.0 * h_fd),
        2e-4,
        "TARF MC TapeVar delta vs CRN FD",
    );
    assert_close(
        adj_tarf_mc.gradient(cap_tv),
        (eval_tarf_mc(100.0, 16.0 + h_fd) - eval_tarf_mc(100.0, 16.0 - h_fd)) / (2.0 * h_fd),
        2e-4,
        "TARF MC TapeVar target_cap delta vs CRN FD",
    );
    tape.clear();
}

#[test]
fn forward_strips_and_projected_fixings_retain_the_carry_and_barrier_side() {
    let d0 = Date::from_ymd(2025, 1, 2).unwrap();
    let t = d0.add_days(365);
    let c = Dual::<2>::from_value;
    let spot = c(1.);
    let rate = Dual::variable(-1e-20, 0);
    let mut acc = DatedAccumulator::uniform(
        AccumulatorKind::Accumulator,
        AccumulatorPosition::Long,
        &[(t, t)],
        spot,
        Dual::variable(1., 1),
        c(1.),
        None,
        0,
        KnockOutSettlementTiming::PeriodEnd,
    )
    .unwrap();
    let tarf = DatedTarf::uniform(
        TarfDirection::Buy,
        TarfPosition::Long,
        &[(t, t)],
        spot,
        c(1.),
        Dual::variable(1., 1),
        c(1.),
        c(1.),
        TargetRedemptionCapMode::FullFinalCoupon,
    )
    .unwrap();
    for vol in [0., 0.2] {
        let market = flat_market(d0, t, rate, c(0.), c(vol));
        if vol == 0. {
            // The fixing is just below the up barrier even though exp(rate) rounds to 1.
            acc.knock_out_barrier = Some(spot);
        } else {
            acc.knock_out_barrier = None;
        }
        let call = ql_vol::black76_price(1., 1., vol, 1., 1., true);
        for price in [
            acc.price_no_knockout_strip(d0, spot, &[], &market).unwrap(),
            acc.price_markov_grid(d0, spot, &[], &market, &Default::default())
                .unwrap(),
            tarf.price_uncapped_strip(d0, spot, &[], &market).unwrap(),
            tarf.price_markov_grid(d0, spot, &[], &market, &Default::default())
                .unwrap(),
        ] {
            assert_close(price.val / rate.val, 1., 1e-14, "net forward");
            assert_close(price.d[0], 1., 1e-13, "carry risk");
            assert_close(price.d[1], call, 1e-13, "separate upside exposure");
        }
    }
}

#[test]
fn tiny_target_and_short_final_coupon_retain_their_own_cash_units() {
    let d = Date::from_ymd(2025, 1, 2).unwrap();
    let t = d.add_days(365);
    for (vol, cap, short, exact) in [
        // E[Z 1{0<Z<1}] and E[min(Z+,1)], in units of sigma.
        (1e-20, 1e-20, 1.5697155588228935e-21, 3.1562680981374637e-21),
        // The narrow interval below the cap integrates the density at strike.
        (0.2, 1e-20, 9.923813686925293e-41, 1e-20 * norm_cdf(-0.1)),
    ] {
        let m = flat_market(d, t, 0., 0., vol);
        for (mode, expected) in [
            (TargetRedemptionCapMode::KnockOutNoFinalPay, short),
            (TargetRedemptionCapMode::ExactCap, exact),
        ] {
            let trade = DatedTarf::uniform(
                TarfDirection::Buy,
                TarfPosition::Long,
                &[(t, t)],
                1.,
                1.,
                1.,
                0.,
                cap,
                mode,
            )
            .unwrap();
            let price = trade
                .price_markov_grid(d, 1., &[], &m, &Default::default())
                .unwrap();
            assert_close(price / expected, 1., 2e-13, "tiny cap");
        }
    }
    let m = flat_market(d, t, 0., 0., 0.);
    let trade = DatedTarf::new(
        TarfDirection::Buy,
        TarfPosition::Long,
        vec![
            TarfFixing::new(d.add_days(1), t, 1., 1., 0.5_f64.next_down(), 1.),
            TarfFixing::new(t, t, 3., 1., 1., 1.),
        ],
        1.,
        TargetRedemptionCapMode::ExactCap,
    )
    .unwrap()
    .with_initial_accrued_gain(0.5)
    .unwrap();
    // The true gain is below target by 2^-54, so the subsequent loss is payable.
    let mc = TarfMcConfig {
        num_paths: 3,
        ..Default::default()
    };
    assert_eq!(
        trade
            .price_markov_grid(d, 2., &[], &m, &Default::default())
            .unwrap(),
        -0.5
    );
    assert_eq!(trade.price_mc(d, 2., &[], &m, &mc).unwrap().price, -0.5);
}

#[test]
fn settlement_preserves_cash_between_offsetting_legs_across_replay() {
    let d = Date::from_ymd(2025, 1, 2).unwrap();
    let t = d.add_days(365);
    let m = flat_market(d, t, 0., 0., 0.);
    let ac = AccumulatorMcConfig {
        num_paths: 3,
        ..Default::default()
    };
    let tc = TarfMcConfig {
        num_paths: 3,
        ..Default::default()
    };
    let mut af = vec![];
    let mut tf = vec![];
    let mut history = vec![];
    for (i, q, k) in [(1, 1e30, 1.), (2, 1., 1.), (3, 1e30, 3.)] {
        let fd = d.add_days(i);
        af.push(AccumulatorFixing::new(fd, t, k, q, q));
        tf.push(TarfFixing::new(fd, t, k, q, 1., 1.));
        history.push((fd, 2.));
    }
    let a = DatedAccumulator::new(
        AccumulatorKind::Accumulator,
        AccumulatorPosition::Long,
        af,
        None,
        0,
        KnockOutSettlementTiming::PeriodEnd,
    )
    .unwrap();
    let u = DatedTarf::new(
        TarfDirection::Buy,
        TarfPosition::Long,
        tf,
        2e30,
        TargetRedemptionCapMode::ExactCap,
    )
    .unwrap();
    for n in [0, 1, 2, 3] {
        let day = d.add_days(n as i32 + 1);
        let hist = &history[..n];
        for price in [
            a.price_no_knockout_strip(day, 2., hist, &m).unwrap(),
            a.price_markov_grid(day, 2., hist, &m, &Default::default())
                .unwrap(),
            a.price_mc(day, 2., hist, &m, &ac).unwrap().price,
            u.price_uncapped_strip(day, 2., hist, &m).unwrap(),
            u.price_markov_grid(day, 2., hist, &m, &Default::default())
                .unwrap(),
            u.price_mc(day, 2., hist, &m, &tc).unwrap().price,
            u.price_mc(
                day,
                2.,
                hist,
                &m,
                &TarfMcConfig {
                    target_smoothing_eps: 0.1,
                    ..tc
                },
            )
            .unwrap()
            .price,
        ] {
            assert_eq!(price, 1.);
        }
    }
    // The final forward may also be random. Preserve today's one unit
    // through the transition from historical cash to conditional value.
    let day = d.add_days(2);
    let market = flat_market(d, t, 0., 0., 0.2);
    let hist = &history[..1];
    let price = |trade: &DatedAccumulator| {
        trade
            .price_markov_grid(day, 2., hist, &market, &Default::default())
            .unwrap()
    };
    assert_eq!(price(&a), 1.);
    let mut immediate = a;
    immediate.ko_settlement_timing = KnockOutSettlementTiming::ImmediateAtKnockOut {
        include_ko_fixing: false,
    };
    assert_eq!(price(&immediate), 1.);
    assert_eq!(
        u.price_markov_grid(day, 2., hist, &market, &Default::default())
            .unwrap(),
        1.
    );
}

#[test]
fn smoothed_tarf_range_uses_one_relative_move_for_both_bounds() {
    type D = Dual<4>;
    let c = D::from_value;
    let a = Date::from_ymd(2025, 1, 2).unwrap();
    let t = a.add_days(365);
    let market = flat_market(a, t, c(0.), c(0.), c(0.));
    let trade = |spot, lower, upper, scale, eps| {
        let f = TarfFixing::new(t, t, scale * 0.5, c(2.) / scale, c(1.), c(1.))
            .with_barrier(TarfPeriodBarrier::Range { lower, upper });
        DatedTarf::new(
            TarfDirection::Buy,
            TarfPosition::Long,
            vec![f],
            c(10.),
            TargetRedemptionCapMode::ExactCap,
        )
        .unwrap()
        .price_mc(
            a,
            spot,
            &[],
            &market,
            &TarfMcConfig {
                num_paths: 3,
                barrier_smoothing_eps: eps,
                ..Default::default()
            },
        )
        .unwrap()
        .price
    };
    for (lo, hi) in [(1., 1.05), (0.99, 1.)] {
        assert_eq!(trade(c(1.), c(lo), c(hi), c(1.), 0.).val, 1.);
    }
    let eps = 0.1;
    let scale = D::variable(1., 3);
    for width in [0.01, 1e-5, f64::EPSILON] {
        let (lo, hi) = (1. - width, 1. + width);
        let p = trade(
            D::variable(1., 0) * scale,
            D::variable(lo, 1) * scale,
            D::variable(hi, 2) * scale,
            scale,
            eps,
        );
        let x = |b: f64| (1. - b) / b / eps;
        let h = |z: f64| z * (15. / 16. + z * z * (-5. / 8. + 3. / 16. * z * z));
        let density = |z: f64| 15. / 16. * (1. - z * z).powi(2) / eps;
        let expected = h(x(lo)) - h(x(hi));
        assert_close(p.val / expected, 1., 2e-14, "one smoothed range");
        assert_close(
            p.d[0],
            expected * 2. + density(x(lo)) / lo - density(x(hi)) / hi,
            2e-14,
            "spot sensitivity",
        );
        assert_close(
            p.d[1],
            -density(x(lo)) / (lo * lo),
            2e-14,
            "lower sensitivity",
        );
        assert_close(
            p.d[2],
            density(x(hi)) / (hi * hi),
            2e-14,
            "upper sensitivity",
        );
        assert_close(p.d[3], 0., 2e-14, "common rescaling");
    }
}

#[test]
fn two_fixing_grids_follow_the_gaussian_limit_and_the_cash_unit() {
    let a = Date::from_ymd(2025, 1, 2).unwrap();
    let t = a.add_days(365);
    let e = t.add_days(365);
    let dates = [(t, e), (e, e)];
    let c = Dual::<1>::from_value;
    let vol = 1e-20;
    let m = flat_market(a, e, c(0.), c(0.), c(vol));
    let ac = AccumulatorGridConfig {
        num_spot_nodes: 224,
        ..Default::default()
    };
    let tc = TarfGridConfig {
        num_spot_nodes: 224,
        quad_points: 24,
        ..Default::default()
    };
    for s in [1., 100.] {
        let spot = Dual::variable(s, 0);
        let acc = DatedAccumulator::uniform(
            AccumulatorKind::Accumulator,
            AccumulatorPosition::Long,
            &dates,
            spot,
            c(1.),
            c(1.),
            Some(spot),
            0,
            KnockOutSettlementTiming::PeriodEnd,
        )
        .unwrap();
        let tarf = DatedTarf::uniform(
            TarfDirection::Buy,
            TarfPosition::Long,
            &dates,
            spot,
            c(1.),
            c(1.),
            c(0.),
            spot * vol,
            TargetRedemptionCapMode::ExactCap,
        )
        .unwrap();
        // X,Y iid standard normal. Accumulate X and X+Y while negative,
        // or cap the sum of their positive parts at one. Condition on X.
        let p = acc.price_markov_grid(a, spot, &[], &m, &ac).unwrap();
        let q = tarf.price_markov_grid(a, spot, &[], &m, &tc).unwrap();
        for (price, reference) in [(p, -0.880508212376027), (q, 0.47496627492315024)] {
            assert_close(
                price.val / s / vol,
                reference,
                5e-7,
                "two-step Gaussian value",
            );
            assert_close(
                price.d[0] / vol,
                price.val / s / vol,
                1e-13,
                "common cash scale",
            );
        }
    }
    let m = flat_market(a, e, 0., 0., 0.2);
    let value = |unit| {
        DatedTarf::uniform(
            TarfDirection::Buy,
            TarfPosition::Long,
            &dates,
            1.,
            unit,
            1.,
            0.,
            unit * 0.2,
            TargetRedemptionCapMode::ExactCap,
        )
        .unwrap()
        .price_markov_grid(a, 1., &[], &m, &Default::default())
        .unwrap()
            / unit
    };
    assert_close(value(1e-310), value(1.), 1e-11, "subnormal accrual units");
}

#[test]
fn rare_knockouts_preserve_the_cash_and_asset_tails() {
    type D = ql_ad::Dual2<1>;
    let c = D::from_value;
    let d = Date::from_ymd(2025, 1, 2).unwrap();
    let t = d.add_days(365);
    for sigma in [0.2, 18.] {
        let market = flat_market(d, t, c(0.), c(0.), c(sigma));
        let h = D::variable((8.6_f64 * sigma).exp(), 0);
        let price = DatedAccumulator::uniform(
            AccumulatorKind::Accumulator,
            AccumulatorPosition::Long,
            &[(t, t)],
            c(1.),
            c(1.),
            c(1.),
            Some(h),
            0,
            KnockOutSettlementTiming::PeriodEnd,
        )
        .unwrap()
        .price_markov_grid(d, c(1.), &[], &market, &Default::default())
        .unwrap();
        let capped = DatedTarf::uniform(
            TarfDirection::Buy,
            TarfPosition::Long,
            &[(t, t)],
            c(1.),
            c(1.),
            c(1.),
            c(1.),
            h - 1.,
            TargetRedemptionCapMode::ExactCap,
        )
        .unwrap();
        let tarf = |mode| {
            capped
                .clone()
                .with_cap_mode(mode)
                .price_markov_grid(d, c(1.), &[], &market, &Default::default())
                .unwrap()
        };
        // Removing the final coupon subtracts a call plus a cash digital
        // from the par forward. Capping it subtracts only the call.
        let z = -h.val.ln() / sigma - 0.5 * sigma;
        let probability = norm_cdf(z);
        let density = ql_math::norm_pdf(z) / (sigma * h.val);
        let call = black76_price(1., h.val, sigma, 1., 1., true);
        let no_final = -call - (h.val - 1.) * probability;
        for pv in [price, tarf(TargetRedemptionCapMode::KnockOutNoFinalPay)] {
            assert_close(pv.val / no_final, 1., 2e-12, "excluded tail");
            assert_close(
                pv.d1[0] / ((h.val - 1.) * density),
                1.,
                2e-12,
                "tail sensitivity",
            );
        }
        let pv = tarf(TargetRedemptionCapMode::ExactCap);
        assert_close(-pv.val / call, 1., 2e-12, "cap");
        assert_close(pv.d1[0] / probability, 1., 2e-12, "cap digital");
        assert_close(-pv.d2[0][0] / density, 1., 2e-12, "cap density");
    }
}

#[test]
fn flat_variance_keeps_both_coupons_on_one_random_move() {
    use TargetRedemptionCapMode::*;
    let d = Date::from_ymd(2025, 1, 2).unwrap();
    let (t, u) = (d.add_days(365), d.add_days(730));
    let mut market = flat_market(d, u, 0., 0., 0.2);
    market.variance =
        EquityVarianceCurve::new(d, DayCounter::Act365Fixed, vec![(t, 0.04), (u, 0.04)]).unwrap();
    // Inserting an earlier zero-cash date forces the same jump through a
    // second stochastic integration. Only the latter needs interpolation.
    for insert in [false, true] {
        let mut dates = vec![(t, t), (u, u)];
        if insert {
            dates.insert(0, (d.add_days(180), t));
        }
        let tolerance = if insert { 1e-3 } else { 1e-12 };
        for (dir, kind, k) in [
            (TarfDirection::Buy, AccumulatorKind::Accumulator, 90.),
            (TarfDirection::Sell, AccumulatorKind::Decumulator, 110.),
        ] {
            let buy = dir == TarfDirection::Buy;
            let h = |cash| k + dir.sign() * cash;
            let option = |cash| black76_price(100., h(cash), 0.2, 1., 1., buy);
            let tail = |cash| {
                option(cash) + cash * norm_cdf(dir.sign() * ((100. / h(cash)).ln() / 0.2 - 0.1))
            };
            let mut a = DatedAccumulator::uniform(
                kind,
                AccumulatorPosition::Long,
                &dates,
                k,
                1.,
                1.,
                Some(h(35.)),
                dates.len() - 1,
                KnockOutSettlementTiming::PeriodEnd,
            )
            .unwrap();
            let mut p = DatedTarf::uniform(
                dir,
                TarfPosition::Long,
                &dates,
                k,
                1.,
                1.,
                1.,
                35.,
                ExactCap,
            )
            .unwrap();
            if insert {
                a.fixings[0].base_qty = 0.;
                a.fixings[0].geared_qty = 0.;
                p.fixings[0].upside_leverage = 0.;
                p.fixings[0].downside_leverage = 0.;
            }
            let pv = a
                .price_markov_grid(d, 100., &[], &market, &Default::default())
                .unwrap();
            assert_close(pv, 20. - tail(35.), tolerance, "guaranteed first coupon");
            // A gain of 35 redeems on the first observation. A gain of
            // 17.5 repeated twice redeems on the second.
            for (mode, loss) in [
                (KnockOutNoFinalPay, tail(35.) + tail(17.5)),
                (ExactCap, 2. * option(17.5)),
                (FullFinalCoupon, tail(35.)),
            ] {
                p.cap_mode = mode;
                let pv = p
                    .price_markov_grid(
                        d,
                        100.,
                        &[],
                        &market,
                        &TarfGridConfig {
                            num_spot_nodes: 128,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                assert_close(pv, 20. - loss, tolerance, "two target tests on one draw");
            }
        }
    }
}

#[test]
fn accumulator_risk_follows_the_moving_barrier_grid() {
    type D = ql_ad::Dual2<1>;
    let c = D::from_value;
    let d = Date::from_ymd(2025, 1, 2).unwrap();
    let (t, u) = (d.add_days(365), d.add_days(730));
    let m = flat_market(d, u, c(0.), c(0.), c(0.002));
    let grid = AccumulatorGridConfig {
        num_spot_nodes: 16,
        ..Default::default()
    };
    for (kind, k, h) in [
        (AccumulatorKind::Accumulator, 120., 100.6),
        (AccumulatorKind::Decumulator, 85., 99.4),
    ] {
        let price = |level| {
            DatedAccumulator::uniform(
                kind,
                AccumulatorPosition::Long,
                &[(t, u), (u, u)],
                c(k),
                c(1.),
                c(1.7),
                Some(D::variable(level, 0)),
                0,
                KnockOutSettlementTiming::PeriodEnd,
            )
            .unwrap()
            .price_markov_grid(d, c(100.), &[], &m, &grid)
            .unwrap()
        };
        let eps = 1e-5;
        let (lo, pv, hi) = (price(h - eps), price(h), price(h + eps));
        assert_close(
            pv.d1[0],
            (hi.val - lo.val) / (2. * eps),
            2e-7,
            "barrier gradient",
        );
        assert_close(
            pv.d2[0][0],
            (hi.d1[0] - lo.d1[0]) / (2. * eps),
            2e-6,
            "barrier curvature",
        );
    }
}

#[test]
fn adjacent_corridor_quotes_retain_their_probability_and_target_delta() {
    let c = Dual::<1>::from_value;
    let d = Date::from_ymd(2025, 1, 2).unwrap();
    let t = d.add_days(365);
    let market = flat_market(d, t, c(0.), c(0.), c(0.2));
    let f = TarfFixing::new(t, t, c(0.01), c(1.), c(1.), c(1.)).with_barrier(
        TarfPeriodBarrier::Range {
            lower: c(1.),
            upper: c(1_f64.next_up()),
        },
    );
    let pv = DatedTarf::new(
        TarfDirection::Buy,
        TarfPosition::Long,
        vec![f],
        Dual::variable(1e-16, 0),
        TargetRedemptionCapMode::ExactCap,
    )
    .unwrap()
    .price_markov_grid(d, c(1.), &[], &market, &Default::default())
    .unwrap();
    let mass = f64::EPSILON * ql_math::norm_pdf(0.1) / 0.2;
    assert_close(pv.val / (mass * 1e-16), 1., 2e-14, "narrow digital");
    assert_close(pv.d[0] / mass, 1., 2e-14, "narrow digital sensitivity");
}

#[test]
fn excluded_overflowing_cash_cannot_contaminate_the_live_claim() {
    let d = Date::from_ymd(2025, 1, 2).unwrap();
    let (t, u) = (d.add_days(365), d.add_days(730));
    let market = flat_market(d, u, 0., 0., 0.);
    let dates = [(d, u), (t, u), (u, u)];
    let mut a = DatedAccumulator::uniform(
        AccumulatorKind::Accumulator,
        AccumulatorPosition::Long,
        &dates,
        90.,
        1.,
        1.,
        Some(98.),
        1,
        KnockOutSettlementTiming::ImmediateAtKnockOut {
            include_ko_fixing: false,
        },
    )
    .unwrap();
    a.fixings[1].base_qty = f64::MAX;
    let mut p = DatedTarf::uniform(
        TarfDirection::Buy,
        TarfPosition::Long,
        &dates,
        90.,
        1.,
        1.,
        1.,
        13.,
        TargetRedemptionCapMode::ExactCap,
    )
    .unwrap();
    p.fixings[1].upside_leverage = f64::MAX;
    for eps in [0., 1e-3] {
        let ac = AccumulatorMcConfig {
            num_paths: 5,
            barrier_smoothing_eps: eps,
            ..Default::default()
        };
        let tc = TarfMcConfig {
            num_paths: 5,
            target_smoothing_eps: eps,
            ..Default::default()
        };
        assert_eq!(a.price_mc(d, 100., &[], &market, &ac).unwrap().price, 10.);
        for (mode, due) in [
            (TargetRedemptionCapMode::ExactCap, 13.),
            (TargetRedemptionCapMode::KnockOutNoFinalPay, 10.),
        ] {
            p.cap_mode = mode;
            assert_eq!(p.price_mc(d, 100., &[], &market, &tc).unwrap().price, due);
            assert_eq!(
                p.price_markov_grid(d, 100., &[], &market, &Default::default())
                    .unwrap(),
                due
            );
        }
        p.cap_mode = TargetRedemptionCapMode::FullFinalCoupon;
        assert!(matches!(
            p.price_mc(d, 100., &[], &market, &tc),
            Err(AccumulatorTarfError::Numerical)
        ));
    }
    // The cash is finite even if notional times leverage overflows or
    // the spot/strike ratio lies outside the floating point range.
    for (dir, spot, strike, n, lev, cap, expected) in [
        (
            TarfDirection::Sell,
            1.,
            1_f64.next_up(),
            1e200,
            1e120,
            1e308,
            f64::EPSILON * 1e120 * 1e200,
        ),
        (TarfDirection::Buy, 1e200, 1e-200, 1., 1., 1., 1.),
    ] {
        let p = DatedTarf::uniform(
            dir,
            TarfPosition::Long,
            &[(t, t)],
            strike,
            n,
            lev,
            lev,
            cap,
            TargetRedemptionCapMode::ExactCap,
        )
        .unwrap();
        for vol in [0., 1e-16] {
            let m = flat_market(d, t, 0., 0., vol);
            let pv = p
                .price_markov_grid(d, spot, &[], &m, &Default::default())
                .unwrap();
            assert_close(pv / expected, 1., 1e-15, "cash before cap");
        }
    }
}
